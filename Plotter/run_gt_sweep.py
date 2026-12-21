"""
Ground-truth Reynolds-number sweep across multiple OpenFOAM dataset splits (.pt).

Evaluates train_b, val, id_test_b, and ood_test with the exact same aerodynamic,
recirculation-length, continuity, and bifurcation diagnostics as run_re_sweep.py.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import torch

from aerodynamics import compute_exact_pin_forces_and_cf
from flow_metrics import (
    build_interior_div_mask,
    check_stencil_mask,
    compute_dimless_div_stats,
    compute_recirculation_length,
    finite_or_none,
)
from sweep_utils import (
    classify_regime,
    compute_bifurcation_analysis,
    compute_regime_summary,
)
from utils import openFOAMFNODataset


def _print_summary(
    regime_summary: dict[str, Any], bif_analysis: dict[str, Any]
) -> None:
    print("\n--- GROUND TRUTH REGIME SUMMARY ---")
    for regime, stats in regime_summary.items():
        cd_s = stats["Cd"]
        lr_s = stats["Lr_over_H"]
        cd_rng = (
            f"[{cd_s['min']:.4f}, {cd_s['max']:.4f}]"
            if cd_s["min"] is not None
            else "N/A"
        )
        lr_rng = (
            f"[{lr_s['min']:.3f}, {lr_s['max']:.3f}]"
            if lr_s["min"] is not None
            else "N/A"
        )
        div_mean = stats["div_dimless_rms"]["mean"]
        div_str = f"{div_mean:.4e}" if div_mean is not None else "N/A"
        print(
            f"[{regime:>18}] n={stats['num_points']:>3} | Cd={cd_rng:<20} "
            f"| Lr/H={lr_rng:<18} | div_rms_mean={div_str}"
        )
    if "Cd_jump" in bif_analysis:
        print(
            f"\nGround truth bifurcation (window {bif_analysis['window_Re']}): "
            f"Re_crit(Cd)={bif_analysis['Cd_jump']['Re_crit_est']} | "
            f"Re_crit(Lr/H)={bif_analysis['Lr_over_H_jump']['Re_crit_est']}"
        )


def run_gt_sweep(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    loaded_splits: list[tuple[str, str, openFOAMFNODataset]] = []
    for split in args.splits:
        filename = f"{split}{args.suffix}"
        path = os.path.join(args.dataset_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset split not found: {path}")
        ds = openFOAMFNODataset(path, num_frequencies=args.num_frequencies)
        loaded_splits.append((split, filename, ds))

    # Build divergence mask from the first split (shared static geometry)
    mask = loaded_splits[0][2].mask.squeeze().to(torch.bool).to(device)
    check_stencil_mask(mask)
    div_mask = build_interior_div_mask(mask)
    if int(div_mask.sum().item()) == 0:
        raise RuntimeError("Interior fluid divergence mask is empty.")

    # Derive interpolation/OOD bounds from train_b (or first split if not present)
    train_ds = next(
        (ds for split, _, ds in loaded_splits if split == "train_b"),
        loaded_splits[0][2],
    )
    train_res = np.asarray(
        [float(item["Re"].item()) for item in train_ds.data_list], dtype=np.float64
    )
    re_min_bound = (
        args.train_re_min if args.train_re_min is not None else float(train_res.min())
    )
    re_max_bound = (
        args.train_re_max if args.train_re_max is not None else float(train_res.max())
    )

    sweep_records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for split, filename, dataset in loaded_splits:
            n_samples = len(dataset.data_list)
            print(f"Evaluating {n_samples:>3} samples from {filename} ({split})...")
            for idx in range(n_samples):
                item = dataset.data_list[idx]
                re_val = float(item["Re"].item())
                u_val = float(item["inlet_u"].item())

                _, y = dataset[idx]  # (3, H, W) normalized (u/U, v/U, p/U^2)
                y = y.to(device)
                gt_u = y[0] * u_val
                gt_v = y[1] * u_val
                gt_p = y[2] * (u_val**2)

                _, _, _, cf_global, cd, cl = compute_exact_pin_forces_and_cf(
                    gt_u, gt_v, gt_p, u_val, re_val
                )
                primary_res = compute_recirculation_length(
                    gt_u,
                    method=args.reattach_method,
                    min_neg_cells=args.min_neg_cells,
                    max_start_offset_H=args.max_start_offset_H,
                    smooth_sigma_H=args.smooth_sigma_H,
                    max_gap_H=args.max_gap_H,
                )
                lr_u0 = compute_recirculation_length(
                    gt_u,
                    method="first_cell",
                    min_neg_cells=args.min_neg_cells,
                    max_start_offset_H=args.max_start_offset_H,
                    smooth_sigma_H=args.smooth_sigma_H,
                    max_gap_H=args.max_gap_H,
                )
                div_rms, div_mae = compute_dimless_div_stats(
                    gt_u, gt_v, u_val, div_mask
                )

                sweep_records.append(
                    {
                        "Re": re_val,
                        "split": split,
                        "flow_regime": classify_regime(
                            re_val, re_min_bound, re_max_bound
                        ),
                        "Cd": finite_or_none(cd),
                        "Cl": finite_or_none(cl),
                        "Cf_global": finite_or_none(cf_global),
                        "Lr_over_H": finite_or_none(primary_res["Lr_over_H"]),
                        "Lr_over_H_u0": finite_or_none(lr_u0["Lr_over_H"]),
                        "Lr_status": primary_res["status"],
                        "div_dimless_rms": div_rms,
                        "div_dimless_mae": div_mae,
                    }
                )

    # Sort globally by ascending Re for valid finite-difference slopes
    sweep_records.sort(key=lambda r: r["Re"])

    regime_summary = compute_regime_summary(sweep_records)
    bif_analysis = compute_bifurcation_analysis(sweep_records)
    _print_summary(regime_summary, bif_analysis)

    output = {
        "metadata": {
            "sources": [filename for _, filename, _ in loaded_splits],
            "num_points": len(sweep_records),
            "re_range": [float(sweep_records[0]["Re"]), float(sweep_records[-1]["Re"])],
            "train_Re_range": [re_min_bound, re_max_bound],
            "reattach_method": args.reattach_method,
            "smooth_sigma_H": args.smooth_sigma_H,
        },
        "bifurcation_analysis": bif_analysis,
        "regime_summary": regime_summary,
        "ground_truth_sweep": sweep_records,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(f"\nSaved combined ground-truth sweep to: {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Cd and Lr/H sweep across OpenFOAM ground-truth dataset splits."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=os.path.join("..", "..", "Datasets", "dataset_3"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train_b", "val", "id_test_b", "ood_test"],
        help="Dataset split prefixes to include.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_dataset.pt",
        help="Common filename suffix appended to each split name.",
    )
    parser.add_argument("--num_frequencies", type=int, default=2)
    parser.add_argument("--train_re_min", type=float, default=None)
    parser.add_argument("--train_re_max", type=float, default=None)
    parser.add_argument(
        "--reattach_method",
        choices=("streamfunction", "wall_shear", "first_cell"),
        default="streamfunction",
    )
    parser.add_argument("--min_neg_cells", type=int, default=3)
    parser.add_argument("--max_start_offset_H", type=float, default=2.0)
    parser.add_argument("--smooth_sigma_H", type=float, default=0.2)
    parser.add_argument("--max_gap_H", type=float, default=1.0)
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("metrics", "gt_re_sweep_all.json"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_gt_sweep(parse_args())
