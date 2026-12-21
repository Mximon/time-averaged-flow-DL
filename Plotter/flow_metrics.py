"""Flow-topology and continuity diagnostics for 2D pin-wake fields."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from aerodynamics import (
    D_HEIGHT,
    DX,
    DY,
    I_LEFT_SOLID,
    I_RIGHT_SOLID,
    J_TOP_SOLID,
)
from utils import df_dx, df_dy


def finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _find_contiguous_true_runs(cond: np.ndarray) -> list[tuple[int, int]]:
    """Returns inclusive (start, end) index pairs for contiguous True segments."""
    if cond.size == 0:
        return []
    padded = np.concatenate(([False], cond, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _gaussian_smooth_1d(signal: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Applies reflect-padded 1D Gaussian smoothing without scipy."""
    if sigma_cells <= 0.0 or signal.size < 3:
        return signal
    radius = max(1, int(round(3.0 * sigma_cells)))
    radius = min(radius, signal.size - 1)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_cells) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(signal, pad_width=radius, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def _bridge_short_gaps(
    runs: list[tuple[int, int]], max_gap_cells: int
) -> list[tuple[int, int]]:
    """Merges consecutive reverse-flow segments separated by <= max_gap_cells."""
    if not runs or max_gap_cells <= 0:
        return runs
    merged = [runs[0]]
    for start, end in runs[1:]:
        prev_start, prev_end = merged[-1]
        if (start - prev_end - 1) <= max_gap_cells:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _empty_lr_result(status: str, corner_eddy_skipped: bool = False) -> dict[str, Any]:
    return {
        "Lr_m": None,
        "Lr_over_H": None,
        "x_reattach_m": None,
        "reattached_in_domain": False,
        "corner_eddy_skipped": corner_eddy_skipped,
        "status": status,
    }


def compute_recirculation_length(
    u: torch.Tensor | np.ndarray,
    method: str = "streamfunction",
    min_neg_cells: int = 3,
    max_start_offset_H: float = 2.0,
    smooth_sigma_H: float = 0.2,
    max_gap_H: float = 1.0,
) -> dict[str, Any]:
    """
    Computes primary downstream recirculation length L_r and L_r / H_pin
    behind the pin rear face (x_rear = I_RIGHT_SOLID * DX).

    Parameters
    ----------
    u : (H, W) array or tensor
        Time-averaged streamwise velocity field.
    method : {"streamfunction", "wall_shear", "first_cell"}
        - "streamfunction": min_{0 <= y <= 2*H_pin} integral_0^y u dy' (dividing
          streamline; robust to near-wall FNO ringing in long bubbles).
        - "wall_shear": 2nd-order one-sided bottom-wall gradient
          (9*u[0] - u[1]) / (3*DY).
        - "first_cell": u[0].
    max_gap_H : float
        Positive gaps shorter than max_gap_H * H_pin are bridged so transient
        noise blips inside a long bubble do not trigger premature reattachment.
    """
    u_np = (
        u.detach().cpu().numpy().astype(np.float64)
        if torch.is_tensor(u)
        else np.asarray(u, dtype=np.float64)
    )
    if u_np.ndim != 2:
        raise ValueError(f"Expected 2D u field (H, W), got shape {u_np.shape}")
    H, W = u_np.shape
    if W <= I_RIGHT_SOLID:
        raise ValueError(f"Field width W={W} must exceed I_RIGHT_SOLID={I_RIGHT_SOLID}")

    x_rear = I_RIGHT_SOLID * DX
    x_centers = (np.arange(I_RIGHT_SOLID, W) + 0.5) * DX

    if method == "streamfunction":
        j_max = min(H, max(4, 2 * J_TOP_SOLID))
        psi = np.cumsum(u_np[:j_max, I_RIGHT_SOLID:], axis=0) * DY
        raw_signal = np.min(psi, axis=0)
    elif method == "wall_shear":
        if H < 2:
            raise ValueError(f"wall_shear method requires H >= 2, got H={H}")
        raw_signal = (9.0 * u_np[0, I_RIGHT_SOLID:] - u_np[1, I_RIGHT_SOLID:]) / (
            3.0 * DY
        )
    elif method == "first_cell":
        raw_signal = u_np[0, I_RIGHT_SOLID:]
    else:
        raise ValueError(f"Unknown reattachment method: {method}")

    if not np.all(np.isfinite(raw_signal)):
        return _empty_lr_result("non_finite_field")

    # 1. Light smoothing to suppress near-wall spectral ringing
    sigma_cells = (smooth_sigma_H * D_HEIGHT) / DX
    signal = _gaussian_smooth_1d(raw_signal, sigma_cells=sigma_cells)

    # 2. Detect reverse-flow runs and bridge transient positive noise blips
    runs = _find_contiguous_true_runs(signal < 0.0)
    max_gap_cells = int(round((max_gap_H * D_HEIGHT) / DX))
    merged_runs = _bridge_short_gaps(runs, max_gap_cells=max_gap_cells)
    valid_runs = [(s, e) for s, e in merged_runs if (e - s + 1) >= min_neg_cells]

    if not valid_runs:
        return _empty_lr_result("no_recirculation")

    # 3. Require the primary bubble to originate near the pin rear face
    max_start_idx = int(round((max_start_offset_H * D_HEIGHT) / DX))
    near_runs = [(s, e) for s, e in valid_runs if s <= max_start_idx]
    if not near_runs:
        return _empty_lr_result("detached_only")

    start_idx, end_idx = max(near_runs, key=lambda r: r[1] - r[0])
    corner_eddy_skipped = start_idx > 0

    if end_idx >= len(signal) - 1:
        return _empty_lr_result(
            "unreattached_within_domain", corner_eddy_skipped=corner_eddy_skipped
        )

    # 4. Linear interpolation of the zero-crossing between end_idx and end_idx + 1
    g_neg = float(signal[end_idx])
    g_pos = float(signal[end_idx + 1])
    denom = g_pos - g_neg
    frac = float(np.clip(-g_neg / denom, 0.0, 1.0)) if abs(denom) > 1e-15 else 0.0

    x_r = float(
        x_centers[end_idx] + frac * (x_centers[end_idx + 1] - x_centers[end_idx])
    )
    lr_m = x_r - x_rear

    return {
        "Lr_m": lr_m,
        "Lr_over_H": lr_m / D_HEIGHT,
        "x_reattach_m": x_r,
        "reattached_in_domain": True,
        "corner_eddy_skipped": corner_eddy_skipped,
        "status": "ok",
    }


def build_interior_div_mask(fluid_mask: torch.Tensor) -> torch.Tensor:
    """Boolean mask (H, W) of interior fluid cells with a full 5-point fluid stencil."""
    m = fluid_mask.to(torch.bool)
    div_mask = torch.zeros_like(m)
    div_mask[1:-1, 1:-1] = (
        m[1:-1, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:] & m[:-2, 1:-1] & m[2:, 1:-1]
    )
    return div_mask


def compute_dimless_div_stats(
    pred_u: torch.Tensor,
    pred_v: torch.Tensor,
    inlet_u: float,
    div_mask: torch.Tensor,
) -> tuple[float | None, float | None]:
    """Computes (rms, mae) of (du/dx + dv/dy) * (H_pin / U_inlet) on interior fluid cells."""
    div_phys = df_dx(pred_u, delta_x=DX) + df_dy(pred_v, delta_y=DY)
    div_dimless = div_phys * (D_HEIGHT / max(abs(inlet_u), 1e-12))
    vals = div_dimless[div_mask]
    rms = finite_or_none(torch.sqrt(torch.mean(vals * vals)).item())
    mae = finite_or_none(torch.mean(torch.abs(vals)).item())
    return rms, mae


def check_stencil_mask(mask: torch.Tensor) -> None:
    """Warns if any fluid cell accessed by the Cd or Lr stencils is masked out."""
    checks = {
        "pin_front": mask[0:J_TOP_SOLID, I_LEFT_SOLID - 2 : I_LEFT_SOLID],
        "pin_top": mask[J_TOP_SOLID : J_TOP_SOLID + 2, I_LEFT_SOLID:I_RIGHT_SOLID],
        "pin_rear": mask[0:J_TOP_SOLID, I_RIGHT_SOLID : I_RIGHT_SOLID + 2],
        "wake_bottom_wall": mask[0:2, I_RIGHT_SOLID:],
    }
    for region, submask in checks.items():
        if not bool(submask.all().item()):
            print(
                f"WARNING: train mask is False on some '{region}' stencil cells. "
                "Verify solid/fluid indices in aerodynamics.py."
            )
