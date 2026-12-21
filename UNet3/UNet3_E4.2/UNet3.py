import torch
from torch import nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid_channels = max(channels // reduction, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class DoubleConv(nn.Module):
    """Residual DoubleConv: (Conv 5x5 => GroupNorm => GELU) => (Conv 5x5 => GroupNorm => SE) + Shortcut => GELU"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=5,
                padding=2,
                bias=False,
            ),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=5,
                padding=2,
                bias=False,
            ),
            nn.GroupNorm(1, out_channels),
            SEBlock(out_channels, reduction=4),
        )

        # Match channel dimensions on the skip path when in_channels != out_channels
        if in_channels != out_channels:
            # Skip GroupNorm on the shortcut if this is the raw input layer (e.g., in_channels <= 4)
            if in_channels <= 4:
                self.shortcut = nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, bias=True
                )
            else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.GroupNorm(1, out_channels),
                )
        else:
            self.shortcut = nn.Identity()

        self.out_act = nn.GELU()

    def forward(self, x):
        return self.out_act(
            self.double_conv(x) + self.shortcut(x)
        )  # skip-connection inside the doubleConv


class DecoderBranch(nn.Module):
    def __init__(self, filter_sizes):
        super().__init__()

        self.upLayers = nn.ModuleList(
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bicubic", align_corners=False),
                nn.Conv2d(
                    filter_sizes[i - 1],
                    filter_sizes[i - 2],
                    kernel_size=1,
                    bias=True,
                ),
            )
            for i in range(len(filter_sizes), 1, -1)
        )
        # each doubleConv layers receives as input 2x as many channels because of the skip connection concat
        self.doubleConvLayers = nn.ModuleList(
            DoubleConv(
                2 * filter_sizes[i - 2], filter_sizes[i - 2]
            )  # Fixed output channels
            for i in range(len(filter_sizes), 1, -1)
        )
        self.outc = nn.Conv2d(filter_sizes[0], 1, kernel_size=1)  # Avoid hardcoding 8

    def forward(self, d, skips):
        for up, convUp, x in zip(self.upLayers, self.doubleConvLayers, skips):
            d = up(d)
            d = torch.cat([x, d], dim=1)
            d = convUp(d)
        return self.outc(d)


class CFDUNet_3(nn.Module):
    def __init__(self, filter_sizes, in_channels=1):
        """DeepCFD UNet-3 Architecture for 128x512 grid resolution.

        filter_sizes : list
            list of filter sizes for ex. [8, 16, 32, 32]
        in_channels : int
            Number of input channels
        """
        super().__init__()

        # --- ENCODER ---
        # Input: (B, in_channels, 128, 512)

        self.inc = DoubleConv(in_channels, filter_sizes[0])  # -> (B, 8, 128, 512)
        self.doubleConvLayers = nn.ModuleList(
            DoubleConv(filter_sizes[i], filter_sizes[i + 1])
            for i in range(len(filter_sizes) - 1)
        )
        self.maxPoolLayers = nn.ModuleList(
            nn.MaxPool2d(2) for _ in range(1, len(filter_sizes))
        )

        # --- 3 PARALLEL DECODERS ---
        self.decoder_ux = DecoderBranch(filter_sizes)
        self.decoder_uy = DecoderBranch(filter_sizes)
        self.decoder_p = DecoderBranch(filter_sizes)

    def forward(self, x):
        # --- Shared Encoder ---
        skips = []
        x = self.inc(x)
        for down, pool in zip(self.doubleConvLayers, self.maxPoolLayers):
            skips.append(x)
            x = down(pool(x))
        skips.reverse()

        # --- Decoders ---
        ux = self.decoder_ux(x, skips)  # -> (B, 1, 128, 512)
        uy = self.decoder_uy(x, skips)  # -> (B, 1, 128, 512)
        p = self.decoder_p(x, skips)  # -> (B, 1, 128, 512)

        # Concatenate outputs
        out = torch.cat([ux, uy, p], dim=1)
        return out


# --- Test Verification ---
if __name__ == "__main__":
    model = CFDUNet_3(filter_sizes=[8, 16, 32, 32], in_channels=2)
    x = torch.randn(2, 2, 128, 512)  # Batch of 2, 2 channel, 128x512
    output = model(x)
    n_trainable = sum(
        p.numel() * (2 if p.is_complex() else 1)
        for p in model.parameters()
        if p.requires_grad
    )
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")  # Should be [2, 3, 128, 512]
    print(f"Trainable parameters: {n_trainable:,}\n")
