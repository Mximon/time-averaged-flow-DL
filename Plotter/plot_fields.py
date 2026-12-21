"""
Plots a side by side comparison of the prediction and the ground truth and the abs error for 1 sample in 1 dataset for one FNO and
one UNet3
Requires 1 .pt file of each model in the directory
"""

import argparse
import copy
import os

from FNO import FNO2d
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import torch
from UNet3 import CFDUNet_3
from utils import openFOAMDataset, openFOAMFNODataset

# --- Domain & Obstacle Geometry (in mm) ---
DX = 0.5
NX, NY = 512, 128
DOMAIN_X, DOMAIN_Y = NX * DX, NY * DX  # 256.0 mm x 64.0 mm

OBS_X_START = 25.0
OBS_LENGTH = 17.0
OBS_X_REAR = OBS_X_START + OBS_LENGTH  # 42.0 mm
OBS_Y_MIN = 0.0
OBS_Y_MAX = 10.0  # Characteristic height D = 10.0 mm

# Cell-center coordinate arrays
X_1D = (np.arange(NX) + 0.5) * DX  # 0.25, 0.75, ..., 255.75 mm
Y_1D = (np.arange(NY) + 0.5) * DX  # 0.25, 0.75, ..., 63.75 mm

# Shared downstream wake stations (+0.5D, +1.5D, +3D, +6D behind trailing edge)
WAKE_OFFSETS_D = [0.5, 1.5, 3.0, 6.0]
PROBE_X_MM = [OBS_X_REAR + d * OBS_Y_MAX for d in WAKE_OFFSETS_D]
PROBE_X_IDX = [int(np.argmin(np.abs(X_1D - px))) for px in PROBE_X_MM]


def set_publication_style():
    """Configures clean, publication-ready matplotlib defaults for LaTeX papers."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 12,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def run_model_inference(
    model_name: str,
    model_type: str,
    sample_idx: int,
    dataset_split: str,
    device: torch.device,
):
    """Loads the appropriate dataset and model checkpoint, then runs inference on one sample."""
    dataset_path = os.path.join(
        "..", "..", "Datasets", "dataset", f"{dataset_split}_dataset.pt"
    )

    saved_model = torch.load(
        f"{model_name}.pt", map_location=device, weights_only=False
    )

    if model_type == "fno":
        data = openFOAMFNODataset(dataset_path, num_frequencies=2)
        model = FNO2d(**saved_model["model_config"]).to(device)
    elif model_type == "unet3":
        data = openFOAMDataset(dataset_path)
        model = CFDUNet_3(**saved_model["model_config"]).to(device)
    else:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Choose 'fno' or 'unet3'."
        )

    model.load_state_dict(saved_model["model_state_dict"])
    model.eval()

    fluid_mask = data.mask.squeeze().to(torch.bool).cpu().numpy()
    obstacle_mask = ~fluid_mask

    x, y_true = data[sample_idx]
    inlet_u = float(data.data_list[sample_idx]["inlet_u"].item())
    Re = float(data.data_list[sample_idx]["Re"].item())

    with torch.inference_mode():
        y_pred = model(x.unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
    y_true = y_true.cpu().numpy()

    return y_true, y_pred, fluid_mask, obstacle_mask, inlet_u, Re


def plot_contours(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fluid_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    inlet_u: float,
    Re: float,
    model_name: str,
    model_label: str,
    sample_idx: int,
    dataset_split: str,
):
    """Generates the compact 2+1 contour plot for a single model."""
    scales = [inlet_u, inlet_u, inlet_u**2]
    field_meta = [
        {"name": r"$\bar{u}$", "unit": "m/s", "cmap": "turbo"},
        {"name": r"$\bar{v}$", "unit": "m/s", "cmap": "turbo"},
        {"name": r"$\bar{\tilde{p}}$", "unit": "m²/s²", "cmap": "viridis"},
    ]
    extent = [0, DOMAIN_X, 0, DOMAIN_Y]

    # Pre-extract masked velocities for streamlines
    gt_u = np.where(obstacle_mask, np.nan, y_true[0] * inlet_u)
    gt_v = np.where(obstacle_mask, np.nan, y_true[1] * inlet_u)
    pred_u = np.where(obstacle_mask, np.nan, y_pred[0] * inlet_u)
    pred_v = np.where(obstacle_mask, np.nan, y_pred[1] * inlet_u)

    fig = plt.figure(figsize=(9.6, 10.6))
    outer_gs = gridspec.GridSpec(nrows=3, ncols=1, height_ratios=[1, 1, 1], hspace=0.30)

    for row, (scale, meta) in enumerate(zip(scales, field_meta)):
        gt = y_true[row] * scale
        pred = y_pred[row] * scale
        err = np.abs(pred - gt)

        vmin = min(gt[fluid_mask].min(), pred[fluid_mask].min())
        vmax = max(gt[fluid_mask].max(), pred[fluid_mask].max())
        if row == 1:  # Center Uy around 0
            v_abs = max(abs(vmin), abs(vmax))
            vmin, vmax = -v_abs, v_abs

        cmap_field = copy.copy(plt.get_cmap(meta["cmap"]))
        cmap_field.set_bad(color="#2b2b2b")
        cmap_err = copy.copy(plt.get_cmap("RdBu_r"))
        cmap_err.set_bad(color="#2b2b2b")

        inner_gs = outer_gs[row].subgridspec(nrows=2, ncols=4, hspace=0.55, wspace=0.14)
        ax_gt = fig.add_subplot(inner_gs[0, 0:2])
        ax_pred = fig.add_subplot(inner_gs[0, 2:4], sharey=ax_gt)
        ax_err = fig.add_subplot(inner_gs[1, 1:3])

        panel_specs = [
            (
                ax_gt,
                np.where(obstacle_mask, np.nan, gt),
                cmap_field,
                vmin,
                vmax,
                f"{meta["name"]} - Ground Truth (OpenFOAM)",
            ),
            (
                ax_pred,
                np.where(obstacle_mask, np.nan, pred),
                cmap_field,
                vmin,
                vmax,
                f"{meta["name"]} - {model_label} Prediction",
            ),
            (
                ax_err,
                np.where(obstacle_mask, np.nan, err),
                cmap_err,
                0.0,
                err[fluid_mask].max(),
                f"{meta["name"]} - Absolute Error",
            ),
        ]

        for idx, (ax, data_2d, cmap, cmin, cmax, title) in enumerate(panel_specs):
            im = ax.imshow(
                data_2d,
                extent=extent,
                origin="lower",
                cmap=cmap,
                vmin=cmin,
                vmax=cmax,
                aspect="equal",
                interpolation="bilinear",
            )

            rect = plt.Rectangle(
                (OBS_X_START, OBS_Y_MIN),
                OBS_LENGTH,
                OBS_Y_MAX,
                linewidth=0.8,
                edgecolor="black",
                facecolor="none",
            )
            ax.add_patch(rect)

            if row == 0 and idx in (0, 1):
                u_st, v_st = (gt_u, gt_v) if idx == 0 else (pred_u, pred_v)
                ax.streamplot(
                    X_1D,
                    Y_1D,
                    u_st,
                    v_st,
                    density=(1.8, 0.9),
                    color=(1.0, 1.0, 1.0, 0.45),
                    linewidth=0.65,
                    arrowsize=0.6,
                )
            if row == 0 and idx in (0, 1):
                u_st, v_st = (gt_u, gt_v) if idx == 0 else (pred_u, pred_v)
                ax.streamplot(
                    X_1D,
                    Y_1D,
                    u_st,
                    v_st,
                    density=(1.8, 0.9),
                    color=(1.0, 1.0, 1.0, 0.45),
                    linewidth=0.65,
                    arrowsize=0.6,
                )
                ax.set_xlim(0, DOMAIN_X)
                ax.set_ylim(0, DOMAIN_Y)

            if idx in (0, 1):
                for px in PROBE_X_MM:
                    ax.axvline(
                        px, color="white", linestyle="--", linewidth=0.8, alpha=0.75
                    )

            ax.set_title(title, pad=4)
            ax.tick_params(labelsize=8.5)

            if idx == 0:
                ax.set_ylabel(f"y (mm)")
            elif idx == 1:
                ax.tick_params(axis="y", labelleft=False)
            else:
                ax.set_ylabel("y (mm)")
                ax.set_xlabel("x (mm)")

            if idx == 1:
                cax = make_axes_locatable(ax).append_axes(
                    "right", size="3.5%", pad=0.06
                )
                cbar = fig.colorbar(im, cax=cax)
                cbar.set_label(f"{meta['name']} [{meta['unit']}]")
                cbar.ax.tick_params(labelsize=8)
            elif idx == 2:
                cax = make_axes_locatable(ax).append_axes(
                    "right", size="3.5%", pad=0.06
                )
                cbar = fig.colorbar(im, cax=cax)
                cbar.set_label(f"[{meta['unit']}]")
                cbar.ax.tick_params(labelsize=8)

    out_file = os.path.join(
        "Figures",
        f"{model_name}_{dataset_split}_sample{sample_idx}_Re{int(Re)}_contours.pdf",
    )
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    print(f"Saved high-resolution contour plot to: {out_file}")
    plt.close(fig)


def plot_fused_wake_profiles(
    y_true: np.ndarray,
    y_pred_fno: np.ndarray,
    y_pred_unet: np.ndarray,
    obstacle_mask: np.ndarray,
    inlet_u: float,
    Re: float,
    fno_name: str,
    unet_name: str,
    sample_idx: int,
    dataset_split: str = "val",
):
    """Plots transposed 4x3 1D vertical wake profiles comparing OpenFOAM, FNO, and UNet-3."""
    scales = [inlet_u, inlet_u, inlet_u**2]
    row_meta = [
        (r"$\bar{u}$ (m/s)", "Horizontal Velocity Deficit"),
        (r"$\bar{v}$ (m/s)", "Vertical Wake Deflection"),
        (r"$\bar{\tilde{p}}$ (m²/s²)", "Kinematic Pressure Recovery"),
    ]

    fig, axes = plt.subplots(
        nrows=len(PROBE_X_IDX), ncols=3, figsize=(9.5, 11.5), sharey=True
    )

    for row, (scale, (unit_label, row_desc)) in enumerate(zip(scales, row_meta)):
        gt_field = np.where(obstacle_mask, np.nan, y_true[row] * scale)
        fno_field = np.where(obstacle_mask, np.nan, y_pred_fno[row] * scale)
        unet_field = np.where(obstacle_mask, np.nan, y_pred_unet[row] * scale)

        # Shared x-axis limits across all 4 stations for this physical variable
        valid_vals = np.concatenate(
            [
                gt_field[:, PROBE_X_IDX][~np.isnan(gt_field[:, PROBE_X_IDX])],
                fno_field[:, PROBE_X_IDX][~np.isnan(fno_field[:, PROBE_X_IDX])],
                unet_field[:, PROBE_X_IDX][~np.isnan(unet_field[:, PROBE_X_IDX])],
            ]
        )
        pad = 0.08 * (valid_vals.max() - valid_vals.min() + 1e-6)
        xmin, xmax = valid_vals.min() - pad, valid_vals.max() + pad

        for col, (x_idx, d_mult) in enumerate(zip(PROBE_X_IDX, WAKE_OFFSETS_D)):
            ax = axes[col, row]
            gt_slice = gt_field[:, x_idx]
            fno_slice = fno_field[:, x_idx]
            unet_slice = unet_field[:, x_idx]

            if col == len(PROBE_X_IDX) - 1:
                ax.set_xlabel(unit_label)

            ax.axhspan(
                OBS_Y_MIN,
                OBS_Y_MAX,
                color="#e0e0e0",
                alpha=0.5,
                label="Obstacle Shadow",
            )
            if row in (0, 1):
                ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.9)

            ax.plot(gt_slice, Y_1D, color="#1f77b4", linewidth=2.2, label="OpenFOAM")
            ax.plot(
                fno_slice,
                Y_1D,
                color="#d62728",
                linestyle="--",
                linewidth=1.8,
                label="FNO",
            )
            ax.plot(
                unet_slice,
                Y_1D,
                color="#2ca02c",
                linestyle="-.",
                linewidth=1.8,
                label="UNet-3",
            )

            # Local 1D Relative L2 errors for both models
            valid = ~np.isnan(gt_slice)
            denom = np.linalg.norm(gt_slice[valid]) + 1e-8
            fno_l2 = np.linalg.norm(fno_slice[valid] - gt_slice[valid]) / denom * 100.0
            unet_l2 = (
                np.linalg.norm(unet_slice[valid] - gt_slice[valid]) / denom * 100.0
            )

            ax.set_xlim(xmin, xmax)
            ax.set_ylim(0, DOMAIN_Y)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.text(
                0.04,
                0.83,
                f"FNO $L_2$: {fno_l2:.2f}%\nUNet-3 $L_2$: {unet_l2:.2f}%",
                transform=ax.transAxes,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "alpha": 0.85,
                },
            )

            if col == 0:
                ax.set_title(
                    row_desc,
                )
            if row == 0:
                ax.set_ylabel(
                    f"$x = {X_1D[x_idx]:.2f}$ mm ($+{d_mult:.1f} H_{{\\text{{pin}}}}$)\ny"
                    " (mm)"
                )
            if col == 0 and row == 2:
                ax.legend(loc="lower right", framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_file = os.path.join(
        "Figures",
        f"{fno_name}_vs_{unet_name}_{dataset_split}_sample{sample_idx}_Re{int(Re)}_profiles.pdf",
    )
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    print(f"Saved fused 1D wake profile comparison to: {out_file}")
    plt.close(fig)


def compare_models(
    fno_name: str, unet_name: str, sample_idx: int, dataset_split: str = "val"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("Figures", exist_ok=True)

    # Run inference for FNO
    y_true_fno, y_pred_fno, mask_fno, obs_fno, u_in_fno, Re_fno = run_model_inference(
        fno_name, "fno", sample_idx, dataset_split, device
    )

    # Run inference for UNet-3
    y_true_unet, y_pred_unet, mask_unet, obs_unet, u_in_unet, Re_unet = (
        run_model_inference(unet_name, "unet3", sample_idx, dataset_split, device)
    )

    # Generate individual 2+1 contour plots
    plot_contours(
        y_true_fno,
        y_pred_fno,
        mask_fno,
        obs_fno,
        u_in_fno,
        Re_fno,
        fno_name,
        "FNO",
        sample_idx,
        dataset_split,
    )
    plot_contours(
        y_true_unet,
        y_pred_unet,
        mask_unet,
        obs_unet,
        u_in_unet,
        Re_unet,
        unet_name,
        "UNet-3",
        sample_idx,
        dataset_split,
    )

    # Generate fused 4x3 wake profiles plot
    plot_fused_wake_profiles(
        y_true_fno,
        y_pred_fno,
        y_pred_unet,
        obs_fno,
        u_in_fno,
        Re_fno,
        fno_name,
        unet_name,
        sample_idx,
        dataset_split,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot 2D contours for FNO & UNet-3 and a fused wake profile comparison."
    )
    parser.add_argument(
        "--fno_name",
        type=str,
        required=True,
        help="FNO checkpoint name (without .pt)",
    )
    parser.add_argument(
        "--unet_name",
        type=str,
        required=True,
        help="UNet-3 checkpoint name (without .pt)",
    )
    parser.add_argument(
        "--sample_idx", type=int, default=0, help="Index of sample in dataset"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="id_test",
        choices=["train", "val", "ood_test", "id_test"],
    )
    args = parser.parse_args()

    compare_models(args.fno_name, args.unet_name, args.sample_idx, args.split)
