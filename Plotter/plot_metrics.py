"""
Generates comparison plots for two models with an equal-spacing (ordinal) Re axis.
Performance are loaded from json files produced by the aggregate_metrics.py script in the main model directories
"""

import argparse
import json
import os

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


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
            "xtick.labelsize": 9.5,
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


def _format_log_y_axis(ax, data_arrays: list[np.ndarray]):
    """Applies a clean log y-scale bounded to the plotted means with readable ticks."""
    ax.set_yscale("log")

    mean_curves = [np.mean(arr, axis=0) for arr in data_arrays]
    positive_vals = np.concatenate(
        [m[m > 0].ravel() for m in mean_curves if np.any(m > 0)]
    )
    if positive_vals.size > 0:
        ymin = np.min(positive_vals) * 0.8
        ymax = np.max(positive_vals) * 1.5
        ax.set_ylim(ymin, ymax)

    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    minor_subs = (
        0.12,
        0.14,
        0.16,
        0.18,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    )
    ax.yaxis.set_minor_locator(
        mticker.LogLocator(base=10.0, subs=minor_subs, numticks=100)
    )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.grid(True, which="minor", axis="y", linestyle=":", linewidth=0.45, alpha=0.22)


def _format_ordinal_x_axis(ax, re_vals, re_min=65, re_max=2250):
    """Labels evenly spaced ticks with actual Re values and marks OOD boundaries."""
    x_idx = np.arange(len(re_vals))
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{r:g}" for r in re_vals], rotation=35, ha="right")
    ax.set_xlim(-0.5, len(re_vals) - 0.5)
    ax.set_xlabel(r"Reynolds number ($\mathrm{Re}$, equally spaced)")

    # Place boundary lines halfway between the last OOD point and first ID point
    low_idx = np.searchsorted(re_vals, re_min, side="left")
    high_idx = np.searchsorted(re_vals, re_max, side="left")

    x_left, x_right = ax.get_xlim()
    if 0 < low_idx < len(re_vals):
        x_low = low_idx
        ax.axvline(x_low, color="#4D4D4D", linestyle=":", linewidth=1.1, zorder=1)
        ax.axvspan(x_left, x_low, color="#808080", alpha=0.06, zorder=0, linewidth=0)

    if 0 < high_idx < len(re_vals):
        x_high = high_idx
        ax.axvline(x_high, color="#4D4D4D", linestyle=":", linewidth=1.1, zorder=1)
        ax.axvspan(x_high, x_right, color="#808080", alpha=0.06, zorder=0, linewidth=0)


def load_metrics(filepath: str) -> dict:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Metrics file '{filepath}' not found.")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_data(
    base_name: str,
    seed_names: list[str],
    splits: list[str],
    metrics_dir: str = "metrics",
) -> dict:
    """Loads and combines metrics across one or more splits for every seed of a model."""
    samples_by_seed = []

    for s in seed_names:
        model_full_name = f"{base_name}{s}"
        combined_samples = []

        for split in splits:
            filepath = os.path.join(
                metrics_dir, f"{split}_metrics_{model_full_name}.json"
            )
            metrics = load_metrics(filepath)
            combined_samples.extend(metrics.get("sample_records", []))

        samples_by_seed.append(sorted(combined_samples, key=lambda r: r["Re"]))

    return {
        "re_vals": np.array([rec["Re"] for rec in samples_by_seed[0]]),
        "ux_l2": np.array(
            [[rec["rel_l2"][0] for rec in seed] for seed in samples_by_seed]
        ),
        "uy_l2": np.array(
            [[rec["rel_l2"][1] for rec in seed] for seed in samples_by_seed]
        ),
        "p_l2": np.array(
            [[rec["rel_l2"][2] for rec in seed] for seed in samples_by_seed]
        ),
        "cd_rel": np.array(
            [[rec["Cd_rel"] for rec in seed] for seed in samples_by_seed]
        ),
        "cl_rel": np.array(
            [[rec["Cl_rel"] for rec in seed] for seed in samples_by_seed]
        ),
        "cf_global_rel": np.array(
            [[rec["Cf_global_rel"] for rec in seed] for seed in samples_by_seed]
        ),
    }


def generate_comparison_plots(
    model_labels: list[str],
    model_data_list: list[dict],
    output_dir: str,
    prefix: str,
    show_std: bool = False,
):
    """Generates publication-ready comparison figures on an equal-spacing Re axis."""
    set_publication_style()
    os.makedirs(output_dir, exist_ok=True)
    eps = 1e-6

    colors = {
        "ux": "#56B4E9",
        "uy": "#009E73",
        "p": "#E69F00",
        "cd": "#0072B2",
        "cl": "#CC79A7",
        "cf_global": "#D55E00",
    }

    model_styles = [
        {"linestyle": "-", "hollow": False},
        {"linestyle": "--", "hollow": True},
    ]

    def plot_curve(ax, x, data_2d, color, marker, style):
        mean = np.maximum(np.mean(data_2d, axis=0), eps)
        mfc = "white" if style["hollow"] else color
        mec = color if style["hollow"] else "white"
        mew = 1.1 if style["hollow"] else 0.4

        ax.plot(
            x,
            mean,
            color=color,
            marker=marker,
            linestyle=style["linestyle"],
            linewidth=1.6,
            markersize=5.0,
            markerfacecolor=mfc,
            markeredgecolor=mec,
            markeredgewidth=mew,
            zorder=3,
        )

        if show_std and data_2d.shape[0] > 1:
            std = np.std(data_2d, axis=0, ddof=1)
            lower = np.maximum(mean - std, eps)
            upper = mean + std
            ax.fill_between(
                x, lower, upper, color=color, alpha=0.12, linewidth=0, zorder=2
            )

    def add_legends(fig, ax, quantity_handles):
        """Places both quantity (color/marker) and model (line style) legends cleanly above the plot."""
        bounds_handle = Line2D(
            [0],
            [0],
            color="#4D4D4D",
            linestyle=":",
            linewidth=1.1,
            label="Training bounds",
        )
        all_qty_handles = quantity_handles + [bounds_handle]

        leg_qty = ax.legend(
            handles=all_qty_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.11),
            ncol=len(all_qty_handles),
            frameon=False,
            handlelength=2.0,
            columnspacing=1.2,
        )
        ax.add_artist(leg_qty)

        model_handles = [
            Line2D(
                [0],
                [0],
                color="#333333",
                linestyle=model_styles[i]["linestyle"],
                linewidth=1.6,
                marker="o",
                markersize=5.0,
                markerfacecolor="white" if model_styles[i]["hollow"] else "#333333",
                markeredgecolor="#333333",
                markeredgewidth=1.1 if model_styles[i]["hollow"] else 0.4,
                label=model_labels[i],
            )
            for i in range(len(model_labels))
        ]
        leg_models = ax.legend(
            handles=model_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(model_handles),
            frameon=False,
            handlelength=2.6,
            columnspacing=1.8,
        )
        fig.subplots_adjust(top=0.80)
        return (leg_qty, leg_models)

    # Map all unique sorted Re values to integer positions
    unique_re = np.unique(np.concatenate([d["re_vals"] for d in model_data_list]))
    re_to_idx = {r: i for i, r in enumerate(unique_re)}

    # =========================================================================
    # FIGURE 1: Bulk Fluid Field Error Scaling vs. Reynolds Number (Ordinal)
    # =========================================================================
    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    fig1_specs = [
        ("ux_l2", r"Velocity-$x$ ($\bar{u}$)", colors["ux"], "s"),
        ("uy_l2", r"Velocity-$y$ ($\bar{v}$)", colors["uy"], "^"),
        ("p_l2", r"Pressure ($\bar{\tilde{p}}$)", colors["p"], "D"),
    ]

    all_fig1_arrays = []
    for i, data in enumerate(model_data_list):
        x_pos = np.array([re_to_idx[r] for r in data["re_vals"]])
        for key, _, color, marker in fig1_specs:
            plot_curve(ax1, x_pos, data[key], color, marker, model_styles[i])
            all_fig1_arrays.append(data[key])

    ax1.set_ylabel(r"Relative $L^2$ error (%)")
    _format_log_y_axis(ax1, all_fig1_arrays)
    _format_ordinal_x_axis(ax1, unique_re, re_min=65, re_max=2250)

    fig1_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=1.6,
            markersize=5.0,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=label,
        )
        for _, label, color, marker in fig1_specs
    ]
    extra_artists = add_legends(fig, ax1, fig1_handles)

    fig.savefig(
        os.path.join(output_dir, f"{prefix}_field_error_vs_Re_ordinal.pdf"),
        bbox_inches="tight",
        bbox_extra_artists=extra_artists,
    )
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Aerodynamic Coefficients vs. Reynolds Number (Ordinal)
    # =========================================================================
    fig, ax2 = plt.subplots(figsize=(10, 4.6))
    fig2_specs = [
        ("cd_rel", r"Drag coeff. ($\bar{C}_d$)", colors["cd"], "o"),
        ("cl_rel", r"Lift coeff. ($\bar{C}_l$)", colors["cl"], "s"),
        (
            "cf_global_rel",
            r"Global skin friction ($\bar{C}_f$)",
            colors["cf_global"],
            "^",
        ),
    ]

    all_fig2_arrays = []
    for i, data in enumerate(model_data_list):
        x_pos = np.array([re_to_idx[r] for r in data["re_vals"]])
        for key, _, color, marker in fig2_specs:
            plot_curve(ax2, x_pos, data[key], color, marker, model_styles[i])
            all_fig2_arrays.append(data[key])

    ax2.set_ylabel(r"Relative error (%)")
    _format_log_y_axis(ax2, all_fig2_arrays)
    _format_ordinal_x_axis(ax2, unique_re, re_min=65, re_max=2250)

    fig2_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=1.6,
            markersize=5.0,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=label,
        )
        for _, label, color, marker in fig2_specs
    ]
    extra_artists = add_legends(fig, ax2, fig2_handles)

    fig.savefig(
        os.path.join(output_dir, f"{prefix}_forces_error_vs_Re_ordinal.pdf"),
        bbox_inches="tight",
        bbox_extra_artists=extra_artists,
    )
    plt.close(fig)

    print(
        f"Ordinal plots saved to '{output_dir}/' with prefix '{prefix}' (.png and .pdf)."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare two models across one or more dataset splits (ordinal Re axis)."
    )
    parser.add_argument(
        "--models",
        nargs=2,
        required=True,
        help="Two model base names, e.g., --models FNO_E6.1 UNet3_E4.1",
    )
    parser.add_argument(
        "--labels",
        nargs=2,
        default=None,
        help="Optional legend labels for the two models (defaults to --models).",
    )
    parser.add_argument(
        "--seeds",
        type=list,
        required=True,
        help="Seed suffixes (e.g., --seeds a b c)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["id_test", "ood_test"],
        help="One or more dataset splits to combine (e.g., --splits id_test ood_test)",
    )
    parser.add_argument(
        "--metrics_dir",
        type=str,
        default="metrics",
        help="Directory containing the JSON metrics files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (defaults to '<splits>_plots').",
    )
    parser.add_argument(
        "--show_std",
        action="store_true",
        help="Overlay ±1 std shaded bands across seeds.",
    )

    args = parser.parse_args()
    labels = args.labels if args.labels else args.models
    splits_tag = "_".join(args.splits)
    output_dir = args.output_dir or f"{splits_tag}_plots"
    prefix = f"{args.models[0]}_vs_{args.models[1]}"

    model_data = [
        load_model_data(name, args.seeds, args.splits, args.metrics_dir)
        for name in args.models
    ]

    generate_comparison_plots(
        model_labels=labels,
        model_data_list=model_data,
        output_dir=output_dir,
        prefix=prefix,
        show_std=args.show_std,
    )
