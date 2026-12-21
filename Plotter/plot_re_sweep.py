"""
Publication-quality plots of time-averaged Cd(Re) and Lr/H(Re) comparing
two synthetic model sweeps against OpenFOAM ground truth.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from sweep_utils import HOPF_RE_END, HOPF_RE_START

# Okabe-Ito colorblind-safe palette
COLOR_MODEL_1 = "#0072B2"  # Blue
COLOR_MODEL_2 = "#009E73"  # Bluish green (replaces neon #0FB200)
COLOR_GT = "#111111"
COLOR_HOPF = "#D55E00"  # Vermilion
COLOR_OOD = "#E5E7EB"


def apply_paper_style() -> None:
    """Configures matplotlib for clean, LaTeX-friendly academic figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.45,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def load_sweep_json(path: str) -> dict[str, Any] | list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_gt_records(
    gt_raw: dict[str, Any] | list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(gt_raw, list):
        return gt_raw
    for key in ("ground_truth_sweep", "synthetic_sweep"):
        if key in gt_raw:
            return gt_raw[key]
    raise KeyError(
        "Ground-truth JSON must be a list or contain 'ground_truth_sweep' / 'synthetic_sweep'."
    )


def extract_series(
    records: list[dict[str, Any]],
    key: str,
    keep_gaps: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts sorted (Re, y) arrays.
    When keep_gaps=True, None/non-finite entries become np.nan so lines break cleanly.
    """
    sorted_recs = sorted(records, key=lambda r: float(r["Re"]))
    re_list: list[float] = []
    y_list: list[float] = []

    for r in sorted_recs:
        val = r.get(key)
        is_valid = val is not None and np.isfinite(val)
        if is_valid:
            re_list.append(float(r["Re"]))
            y_list.append(float(val))
        elif keep_gaps:
            re_list.append(float(r["Re"]))
            y_list.append(np.nan)

    return np.asarray(re_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)


def _add_regime_annotations(
    ax: plt.Axes,
    re_range: tuple[float, float],
    train_re_range: tuple[float, float] | None,
) -> None:
    """Shades OOD extrapolation zones and the Hopf bifurcation window."""
    re_min, re_max = re_range

    if train_re_range is not None:
        tr_min, tr_max = train_re_range
        ood_labeled = False
        if re_min < tr_min:
            ax.axvspan(
                re_min,
                tr_min,
                color=COLOR_OOD,
                alpha=0.75,
                zorder=0,
                label="OOD region",
            )
            ax.axvline(tr_min, color="#9CA3AF", linestyle=":", linewidth=0.9, zorder=1)
            ood_labeled = True
        if re_max > tr_max:
            ax.axvspan(
                tr_max,
                re_max,
                color=COLOR_OOD,
                alpha=0.75,
                zorder=0,
                label=None if ood_labeled else "OOD region",
            )
            ax.axvline(tr_max, color="#9CA3AF", linestyle=":", linewidth=0.9, zorder=1)

    if re_min <= HOPF_RE_END and re_max >= HOPF_RE_START:
        ax.axvspan(
            HOPF_RE_START,
            HOPF_RE_END,
            color=COLOR_HOPF,
            alpha=0.16,
            zorder=0,
            label=rf"Hopf transition ($\mathrm{{Re}}\in[{int(HOPF_RE_START)},{int(HOPF_RE_END)}]$)",
        )


def plot_metric_vs_re(
    re_model_1: np.ndarray,
    y_model_1: np.ndarray,
    re_model_2: np.ndarray,
    y_model_2: np.ndarray,
    ylabel: str,
    out_path: str,
    train_re_range: tuple[float, float] | None = None,
    gt_data: tuple[np.ndarray, np.ndarray] | None = None,
    re_crit_est: float | None = None,
    figsize: tuple[float, float] = (5.2, 3.4),
) -> None:
    """Creates and saves a publication-ready comparison of metric vs Re."""
    fig, ax = plt.subplots(figsize=figsize)

    if (
        re_model_1.size == 0
        and re_model_2.size == 0
        and (gt_data is None or gt_data[0].size == 0)
    ):
        raise ValueError(f"No valid data points found for '{ylabel}'.")

    re_bounds = []
    if re_model_1.size > 0:
        re_bounds.extend([float(re_model_1.min()), float(re_model_1.max())])
    if re_model_2.size > 0:
        re_bounds.extend([float(re_model_2.min()), float(re_model_2.max())])
    if gt_data is not None and gt_data[0].size > 0:
        re_bounds.extend([float(gt_data[0].min()), float(gt_data[0].max())])
    re_min, re_max = min(re_bounds), max(re_bounds)

    re_min, re_max = min(re_bounds), max(re_bounds)
    x_pad = 0.025 * (re_max - re_min)
    x_min = max(0.0, re_min - x_pad)
    x_max = re_max + x_pad
    _add_regime_annotations(ax, (x_min, x_max), train_re_range)

    # OpenFOAM ground truth: continuous line (breaks automatically at NaN gaps)
    if gt_data is not None and gt_data[0].size > 0:
        ax.plot(
            gt_data[0],
            gt_data[1],
            color=COLOR_GT,
            linewidth=1.5,
            linestyle="-",
            label="OpenFOAM (GT)",
            zorder=3,
        )

    # Model 1: filled triangles
    if re_model_1.size > 0:
        ax.scatter(
            re_model_1,
            y_model_1,
            color=COLOR_MODEL_1,
            marker="^",
            s=22,
            edgecolors="white",
            linewidths=0.4,
            label="UNet-3",
            zorder=4,
        )

    # Model 2: slightly larger hollow circles so overlapping points stay visible
    if re_model_2.size > 0:
        ax.scatter(
            re_model_2,
            y_model_2,
            facecolors="none",
            edgecolors=COLOR_MODEL_2,
            marker="o",
            s=38,
            linewidths=1.25,
            label="FNO",
            zorder=5,
        )

    if re_crit_est is not None:
        ax.axvline(
            re_crit_est,
            color=COLOR_HOPF,
            linestyle="--",
            linewidth=1.0,
            alpha=0.85,
            label=rf"GT $\mathrm{{Re}}_{{\mathrm{{crit}}}} \approx {re_crit_est:.1f}$",
            zorder=2,
        )
    ax.set_xlabel(r"Reynolds number, $\mathrm{Re}$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(x_min, x_max)
    ax.grid(True, which="major")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="#D1D5DB")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main(args: argparse.Namespace) -> None:
    apply_paper_style()

    data_1 = load_sweep_json(args.sweep_json_1)
    assert isinstance(data_1, dict)
    meta_1 = data_1.get("metadata", {})
    records_1 = data_1["synthetic_sweep"]

    data_2 = load_sweep_json(args.sweep_json_2)
    assert isinstance(data_2, dict)
    meta_2 = data_2.get("metadata", {})
    records_2 = data_2["synthetic_sweep"]

    train_range = meta_1.get("train_Re_range") or meta_2.get("train_Re_range")
    train_re_range = (
        (float(train_range[0]), float(train_range[1]))
        if train_range is not None
        else None
    )

    gt_cd = gt_lr = None
    bif: dict[str, Any] = {}
    if args.gt_json:
        gt_raw = load_sweep_json(args.gt_json)
        if isinstance(gt_raw, dict):
            bif = gt_raw.get("bifurcation_analysis", {})
        gt_records = _extract_gt_records(gt_raw)
        gt_cd = extract_series(gt_records, "Cd", keep_gaps=True)
        gt_lr = extract_series(gt_records, "Lr_over_H", keep_gaps=True)

    # 1. Time-averaged drag coefficient Cd vs Re
    re_cd_1, cd_vals_1 = extract_series(records_1, "Cd", keep_gaps=False)
    re_cd_2, cd_vals_2 = extract_series(records_2, "Cd", keep_gaps=False)
    cd_re_crit = (
        bif.get("Cd_jump", {}).get("Re_crit_est") if args.show_re_crit else None
    )
    plot_metric_vs_re(
        re_model_1=re_cd_1,
        y_model_1=cd_vals_1,
        re_model_2=re_cd_2,
        y_model_2=cd_vals_2,
        ylabel=r"Time-averaged drag coefficient, $\overline{C}_d$",
        out_path=os.path.join(args.out_dir, f"cd_vs_re.{args.fmt}"),
        train_re_range=train_re_range,
        gt_data=gt_cd,
        re_crit_est=cd_re_crit,
    )

    # 2. Non-dimensional recirculation length Lr / H vs Re
    re_lr_1, lr_vals_1 = extract_series(records_1, "Lr_over_H", keep_gaps=False)
    re_lr_2, lr_vals_2 = extract_series(records_2, "Lr_over_H", keep_gaps=False)
    lr_re_crit = (
        bif.get("Lr_over_H_jump", {}).get("Re_crit_est") if args.show_re_crit else None
    )
    plot_metric_vs_re(
        re_model_1=re_lr_1,
        y_model_1=lr_vals_1,
        re_model_2=re_lr_2,
        y_model_2=lr_vals_2,
        ylabel=r"Recirculation length, $\bar{L_r} / H_{\mathrm{pin}}$",
        out_path=os.path.join(args.out_dir, f"lr_vs_re.{args.fmt}"),
        train_re_range=train_re_range,
        gt_data=gt_lr,
        re_crit_est=lr_re_crit,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot publication-ready Cd(Re) and Lr/H(Re) curves from sweep JSONs."
    )
    parser.add_argument(
        "--sweep_json_1",
        type=str,
        default=os.path.join("sweep_metrics", "synthetic_re_sweep_unet3.json"),
    )
    parser.add_argument(
        "--sweep_json_2",
        type=str,
        default=os.path.join("sweep_metrics", "synthetic_re_sweep_fno.json"),
    )
    parser.add_argument(
        "--gt_json",
        type=str,
        default=os.path.join("sweep_metrics", "gt_re_sweep_all.json"),
    )
    parser.add_argument(
        "--show_re_crit",
        action="store_true",
        help="Overlay a vertical dashed line at the GT estimated Re_crit.",
    )
    parser.add_argument("--out_dir", type=str, default="figures")
    parser.add_argument(
        "--fmt",
        choices=("pdf", "png", "svg", "eps"),
        default="pdf",
    )
    main(parser.parse_args())
