import torch
from torch.utils.data import Dataset


class openFOAMDataset(Dataset):
    def __init__(self, container_path):

        container = torch.load(container_path, weights_only=False)

        self.data_list = container["Data"]
        self.mask = container["Mask"]
        self.sdf = container["SDF"]
        self.spatial_w = container["Spatial_W"]
        self.coords = container["Coords"]
        self.norm_values = container["Norm"]
        self.metadata = container["Metadata"]

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        u_inlet = item["x"]
        umin, umax = self.norm_values[0], self.norm_values[1]
        u_norm = 0.1 + 0.9 * (u_inlet - umin) / (umax - umin)
        return torch.cat((u_norm, self.sdf)), item["y"]

    def get_spatial_weights(self, alpha=19.0, delta=0.01):
        weight_mask = (
            1.0 + alpha * torch.exp(-self.spatial_w / delta)
        ) * self.mask  # set to 0 inside pin

        return weight_mask


def df_dx(u, delta_x):
    """1st-order derivative along X-axis (Width)."""
    interior = (u[..., :, 2:] - u[..., :, :-2]) / (2.0 * delta_x)
    left = (
        -11 * u[..., :, 0:1]
        + 18 * u[..., :, 1:2]
        - 9 * u[..., :, 2:3]
        + 2 * u[..., :, 3:4]
    ) / (6.0 * delta_x)
    right = (
        -2 * u[..., :, -4:-3]
        + 9 * u[..., :, -3:-2]
        - 18 * u[..., :, -2:-1]
        + 11 * u[..., :, -1:]
    ) / (6.0 * delta_x)
    return torch.cat([left, interior, right], dim=-1)


def df_dy(u, delta_y):
    """1st-order derivative along Y-axis (Height)."""
    interior = (u[..., 2:, :] - u[..., :-2, :]) / (2.0 * delta_y)
    top = (
        -11 * u[..., 0:1, :]
        + 18 * u[..., 1:2, :]
        - 9 * u[..., 2:3, :]
        + 2 * u[..., 3:4, :]
    ) / (6.0 * delta_y)
    bottom = (
        -2 * u[..., -4:-3, :]
        + 9 * u[..., -3:-2, :]
        - 18 * u[..., -2:-1, :]
        + 11 * u[..., -1:, :]
    ) / (6.0 * delta_y)
    return torch.cat([top, interior, bottom], dim=-2)


def H1Loss(
    pred: torch.Tensor,
    gtruth: torch.Tensor,
    spatial_weights: torch.Tensor,
    lambda_grad: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    # Spatial derivatives
    pred_dx, pred_dy = df_dx(pred, delta_x=1), df_dy(pred, delta_y=1)
    with torch.no_grad():
        gtruth_dx, gtruth_dy = df_dx(gtruth, delta_x=1), df_dy(gtruth, delta_y=1)

    # Squared differences: shape (Batch, 3, H, W)
    diff_sq = (pred - gtruth) ** 2 + lambda_grad * (
        (pred_dx - gtruth_dx) ** 2 + (pred_dy - gtruth_dy) ** 2
    )
    diff_sq = diff_sq * spatial_weights

    # Squared ground truth norms: shape (Batch, 3, H, W)
    norm_sq = gtruth**2 + lambda_grad * (gtruth_dx**2 + gtruth_dy**2)

    # Integrate over space (H, W) -> shape: (Batch, 3)
    diff_per_sample_channel = torch.sum(diff_sq, dim=(-2, -1))
    norm_per_sample_channel = torch.sum(norm_sq, dim=(-2, -1))

    # Sum over batch: shape (Batch, 3) -> (3,)
    batch_diff = torch.sum(torch.sqrt(diff_per_sample_channel), dim=0)
    batch_norm = torch.sum(torch.sqrt(norm_per_sample_channel), dim=0)

    # Relative error per channel: shape (3,)
    uvp_error = batch_diff / (batch_norm + eps)

    h1_loss = torch.mean(uvp_error)  # (3,) -> (1,)

    return (
        h1_loss,
        uvp_error.detach(),
    )
