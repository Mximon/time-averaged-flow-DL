import numpy as np
import torch
import torch.nn.functional as F


def sdf_axis_aligned_rectangle(
    points_2d, x_obstacle_min, x_obstacle_max, y_obstacle_min, y_obstacle_max
):
    """Computes signed distance from 2D points to an axis-aligned rectangle."""

    # Center and half-extents of the rectangle
    center = np.array(
        [
            (x_obstacle_min + x_obstacle_max) / 2.0,
            (y_obstacle_min + y_obstacle_max) / 2.0,
        ]
    )
    half_extents = np.array(
        [
            (x_obstacle_max - x_obstacle_min) / 2.0,
            (y_obstacle_max - y_obstacle_min) / 2.0,
        ]
    )

    p_rel = np.abs(points_2d - center[:, None, None])
    d = p_rel - half_extents[:, None, None]

    d_exterior = np.linalg.norm(np.maximum(d, 0.0), axis=0)
    d_interior = np.minimum(np.maximum(d[0, :, :], d[1, :, :]), 0.0)
    return torch.tensor(d_exterior + d_interior, dtype=torch.float32)


def mask(
    x_coords,
    y_coords,
    x_obstacle_min,
    x_obstacle_max,
    y_obstacle_min,
    y_obstacle_max,
):

    #  obstacle mask
    X_mesh, Y_mesh = np.meshgrid(x_coords, y_coords)
    is_obstacle = (
        (X_mesh >= x_obstacle_min)
        & (X_mesh <= x_obstacle_max)
        & (Y_mesh >= y_obstacle_min)
        & (Y_mesh <= y_obstacle_max)
    )
    return torch.tensor(~is_obstacle, dtype=torch.float32)


def create_region_tensor(nx=512, ny=128):
    """
    Creates a (1, 1, NY, NX) categorical region tensor for DeepCFD-style inputs.
    Values: 0=Obstacle, 1=Fluid, 2=5-cell BL, 3=Inlet, 4=Outlet.
    """
    region_tensor = torch.ones((ny, nx), dtype=torch.int64)

    # Inlet (3) and Outlet (4)
    region_tensor[:, 0] = 3
    region_tensor[:, -1] = 4

    #  Boundary Layers (2)
    region_tensor[0:1, :] = 2  # Bottom domain wall
    region_tensor[0:20, 49:50] = 2  # Obstacle front
    region_tensor[0:20, 84:85] = 2  # Obstacle rear
    region_tensor[20:21, 45:89] = 2  # Obstacle top + corners

    # Obstacle Interior (0) - Overwrites overlaps
    region_tensor[0:20, 50:84] = 0
    return region_tensor.unsqueeze(0)


def create_ohe_region_tensor(nx=512, ny=128):
    """
    Creates a (1, 5, NY, NX) One-Hot Encoded tensor.
    Channels:
      0: Obstacle Interior
      1: Free Fluid
      2: 5-cell No-Slip Boundary Layer
      3: Inlet
      4: Outlet
    """
    base_tensor = torch.ones((ny, nx), dtype=torch.int64)

    # Inlet (3) and Outlet (4)
    base_tensor[:, 0] = 3
    base_tensor[:, -1] = 4

    #  Boundary Layers (2)
    base_tensor[0:1, :] = 2  # Bottom domain wall
    base_tensor[0:20, 49:50] = 2  # Obstacle front
    base_tensor[0:20, 84:85] = 2  # Obstacle rear
    base_tensor[20:21, 45:89] = 2  # Obstacle top + corners

    # Obstacle Interior (0) - Overwrites overlaps
    base_tensor[0:20, 50:84] = 0

    # 5. Apply One-Hot Encoding
    # F.one_hot outputs shape (H, W, Channels).
    # We permute to PyTorch standard (Channels, H, W) and cast to float
    ohe_tensor = F.one_hot(base_tensor, num_classes=5).permute(2, 0, 1).float()

    return ohe_tensor
