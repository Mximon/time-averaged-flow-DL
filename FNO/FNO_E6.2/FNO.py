import torch
import torch.nn.functional as F
from torch import nn


class TuckerSpectralConv2d(nn.Module):
    """
    Tucker-factorized Spectral Convolution (TFNO) from Kossaifi et al. (2023).
    Factorizes the 4D weight tensor (C_in, C_out, modes1, modes2) into a core
    tensor and 4 factor matrices at a given rank ratio.
    """

    def __init__(
        self,
        channels: int,
        modes1: int,
        modes2: int,
        rank_ratio: float = 0.25,
    ):
        super().__init__()
        self.channels = channels
        self.modes1 = modes1
        self.modes2 = modes2

        # Compute Tucker ranks (R_c, R_c, R_m1, R_m2)
        r_c = max(4, round(channels * rank_ratio))
        r_m1 = max(4, round(modes1 * rank_ratio))
        r_m2 = max(4, round(modes2 * rank_ratio))

        # Scale so total variance after 4 contractions + sum over C_in is O(1)
        scale = (1.0 / (channels * r_c * r_c * r_m1 * r_m2)) ** 0.1

        # Branch 1 (positive k1 frequencies): Core + 4 factor matrices
        self.core1 = nn.Parameter(
            scale * torch.randn(r_c, r_c, r_m1, r_m2, dtype=torch.cfloat)
        )
        self.u_in1 = nn.Parameter(
            scale * torch.randn(channels, r_c, dtype=torch.cfloat)
        )
        self.u_out1 = nn.Parameter(
            scale * torch.randn(channels, r_c, dtype=torch.cfloat)
        )
        self.u_m1_1 = nn.Parameter(
            scale * torch.randn(modes1, r_m1, dtype=torch.cfloat)
        )
        self.u_m2_1 = nn.Parameter(
            scale * torch.randn(modes2, r_m2, dtype=torch.cfloat)
        )

        # Branch 2 (negative k1 frequencies): Core + 4 factor matrices
        self.core2 = nn.Parameter(
            scale * torch.randn(r_c, r_c, r_m1, r_m2, dtype=torch.cfloat)
        )
        self.u_in2 = nn.Parameter(
            scale * torch.randn(channels, r_c, dtype=torch.cfloat)
        )
        self.u_out2 = nn.Parameter(
            scale * torch.randn(channels, r_c, dtype=torch.cfloat)
        )
        self.u_m1_2 = nn.Parameter(
            scale * torch.randn(modes1, r_m1, dtype=torch.cfloat)
        )
        self.u_m2_2 = nn.Parameter(
            scale * torch.randn(modes2, r_m2, dtype=torch.cfloat)
        )

    def _contract_tucker(self, x_slice, core, u_in, u_out, u_m1, u_m2):
        # Contract directly in low-rank space without materializing the full 4D tensor:
        # x_slice: (B, C_in, m1, m2)
        return torch.einsum(
            "bixy,ir,os,xp,yq,rspq->boxy", x_slice, u_in, u_out, u_m1, u_m2, core
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batchsize, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        out_ft = torch.zeros(
            batchsize, self.channels, h, w // 2 + 1, dtype=torch.cfloat, device=x.device
        )

        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, w // 2 + 1)

        out_ft[:, :, :m1, :m2] = self._contract_tucker(
            x_ft[:, :, :m1, :m2],
            self.core1,
            self.u_in1,
            self.u_out1,
            self.u_m1_1[:m1],
            self.u_m2_1[:m2],
        )
        out_ft[:, :, -m1:, :m2] = self._contract_tucker(
            x_ft[:, :, -m1:, :m2],
            self.core2,
            self.u_in2,
            self.u_out2,
            self.u_m1_2[:m1],
            self.u_m2_2[:m2],
        )

        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNO2d(nn.Module):
    """
    Fourier Neural Operator 2D Architecture.
    """

    def __init__(
        self,
        modes1: int = 12,
        modes2: int = 12,
        hidden_channels: int = 32,
        in_channels: int = 3,
        out_channels: int = 1,
        num_layers: int = 4,
        domain_padding: float = 0,
    ):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.hidden_channels = hidden_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.domain_padding = domain_padding

        # Project input channels to n hidden channels
        self.fc0 = nn.Conv2d(in_channels, self.hidden_channels, kernel_size=1)

        # Build Fourier Layers (Spectral Conv + Residual 1x1 Spatial Conv)
        self.spectral_convs = nn.ModuleList(
            [
                TuckerSpectralConv2d(
                    self.hidden_channels,
                    self.modes1,
                    self.modes2,
                )
                for _ in range(num_layers)
            ]
        )
        self.w_convs1 = nn.ModuleList(
            [
                nn.Conv2d(self.hidden_channels, self.hidden_channels, 1)
                for _ in range(num_layers)
            ]
        )
        self.w_convs2 = nn.ModuleList(
            [
                nn.Conv2d(self.hidden_channels, self.hidden_channels, 1)
                for _ in range(num_layers)
            ]
        )
        # Separate normalization instance per layer
        self.norms1 = nn.ModuleList(
            [
                nn.GroupNorm(num_groups=1, num_channels=hidden_channels)
                for _ in range(num_layers)
            ]
        )

        mlp_hidden = int(hidden_channels * 0.5)
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_channels, mlp_hidden, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(mlp_hidden, hidden_channels, kernel_size=1),
                )
                for _ in range(num_layers)
            ]
        )
        self.norms2 = nn.ModuleList(
            [
                nn.GroupNorm(num_groups=1, num_channels=hidden_channels)
                for _ in range(num_layers)
            ]
        )

        # Projection back to target output dimensions
        self.fc1 = nn.Conv2d(self.hidden_channels, 256, kernel_size=1)
        self.fc2 = nn.Conv2d(256, out_channels, kernel_size=1)

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        w, h = x.shape[-1], x.shape[-2]

        # Calculate padding for each side
        pad_h = round(h * self.domain_padding)
        pad_w = round(w * self.domain_padding)

        # Pad left, right, top, bottom using replication
        x = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
        return x, (pad_h, pad_w)

    def unpad(self, x: torch.Tensor, pad_sizes: tuple[int, int]) -> torch.Tensor:
        pad_h, pad_w = pad_sizes
        if pad_h == 0 and pad_w == 0:
            return x

        # Slice off padded pixels from all 4 sides
        return x[..., pad_h:-pad_h, pad_w:-pad_w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x shape: (batch_size, in_channels, height, width)

        # Lift channels (in_channels -> hidden_channels)
        x = self.fc0(x)

        if self.domain_padding != 0:
            x, pad_sizes = self.pad(x)

        # Apply Fourier Blocks
        for spec_conv, w_conv1, w_conv2, mlp, norm1, norm2 in zip(
            self.spectral_convs,
            self.w_convs1,
            self.w_convs2,
            self.mlps,
            self.norms1,
            self.norms2,
        ):
            x1 = norm1(spec_conv(x))
            x2 = F.gelu(x1 + w_conv1(x))
            x3 = norm2(mlp(x2))
            x = F.gelu(x3 + w_conv2(x))

        if self.domain_padding != 0:
            x = self.unpad(x, pad_sizes)

        # Project back to output channels
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)

        return x
