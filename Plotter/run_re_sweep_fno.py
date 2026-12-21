"""
Synthetic Reynolds-number sweep for a trained FNO2d checkpoint.

Constructs inputs strictly from scalar inlet velocities using the static
geometric tensors (Coords, SDF, Mask, Norm) in train_dataset.pt.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import torch

from FNO import FNO2d
from aerodynamics import D_HEIGHT, compute_exact_pin_forces_and_cf
from flow_metrics import (
    build_interior_div_mask,
    check_stencil_mask,
    compute_dimless_div_stats,
    compute_recirculation_length,
    finite_or_none,
)
from sweep_utils import (
    NU,
    build_synthetic_re_grid,
    classify_regime,
    compute_bifurcation_analysis,
    compute_regime_summary,
)
from utils import SpatialFrequencyModulation, openFOAMFNODataset


def load_model(pt_path: str, device: torch.device) -> tuple[FNO2d, dict[str, Any]]:
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"Checkpoint not found: {pt_path}")
    ckpt = torch.load(pt_path, map_location=device, weights_only=False)
    model = FNO2d(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "label": os.path.splitext(os.path.basename(pt_path))[0],
        "path": pt_path,
        "best_epoch": ckpt.get("best_epoch"),
        "in_channels": int(model.in_channels),
        "out_channels": int(model.out_channels),
    }
    return model, meta


def encode_batch(
    inlet_u_batch: list[float],
    spatial_encoder: SpatialFrequencyModulation,
    coords: torch.Tensor,
    sdf: torch.Tensor,
    norm_values: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    xs = []
    for u_val in inlet_u_batch:
        u_scalar = torch.tensor(u_val, dtype=coords.dtype, device=device)
        encoded_u = spatial_encoder(u_scalar, coords, norm_values)
        xs.append(torch.cat((encoded_u, sdf, coords), dim=0))
    return torch.stack(xs, dim=0)


def _print_summary(
    regime_summary: dict[str, Any], bif_analysis: dict[str, Any]
) -> None:
    print("\n--- REGIME SUMMARY ---")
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
            f"[{regime:>18}] n={stats['num_points']:>2} | Cd={cd_rng:<20} "
            f"| Lr/H={lr_rng:<18} | div_rms_mean={div_str}"
        )
    if "Cd_jump" in bif_analysis:
        print(
            f"\nPredicted bifurcation (window {bif_analysis['window_Re']}): "
            f"Re_crit(Cd)={bif_analysis['Cd_jump']['Re_crit_est']} | "
            f"Re_crit(Lr/H)={bif_analysis['Lr_over_H_jump']['Re_crit_est']}"
        )


def run_synthetic_sweep(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1, got {args.batch_size}.")
    if not os.path.exists(args.train_dataset):
        raise FileNotFoundError(f"train_dataset not found: {args.train_dataset}")

    # Load static tensors and normalization bounds from train_dataset.pt only
    train_ds = openFOAMFNODataset(
        args.train_dataset, num_frequencies=args.num_frequencies
    )
    coords = train_ds.coords.to(device)
    sdf = train_ds.sdf.to(device)
    mask = train_ds.mask.squeeze().to(torch.bool).to(device)
    check_stencil_mask(mask)

    norm_raw = train_ds.norm_values
    umin = float(norm_raw[0].item() if torch.is_tensor(norm_raw[0]) else norm_raw[0])
    umax = float(norm_raw[1].item() if torch.is_tensor(norm_raw[1]) else norm_raw[1])
    norm_values = torch.tensor([umin, umax], dtype=coords.dtype, device=device)

    spatial_encoder = SpatialFrequencyModulation(L=args.num_frequencies).to(device)
    spatial_encoder.eval()

    # Parity check against dataset.__getitem__(0)
    ref_x_ds, _ = train_ds[0]
    ref_u0 = float(train_ds.data_list[0]["inlet_u"].item())
    ref_x_syn = encode_batch(
        [ref_u0], spatial_encoder, coords, sdf, norm_values, device
    )[0].cpu()
    if not torch.allclose(ref_x_ds, ref_x_syn, atol=1e-6, rtol=1e-5):
        max_diff = float(torch.max(torch.abs(ref_x_ds - ref_x_syn)).item())
        raise RuntimeError(f"Encoder parity check FAILED (max diff={max_diff:.3e}).")

    train_res = np.asarray(
        [float(item["Re"].item()) for item in train_ds.data_list], dtype=np.float64
    )
    re_train_min, re_train_max = float(train_res.min()), float(train_res.max())

    # Load model and validate channel dimensions
    pt_path = (
        args.model_name if args.model_name.endswith(".pt") else f"{args.model_name}.pt"
    )
    model, model_meta = load_model(pt_path, device)

    expected_in_ch = int(ref_x_syn.shape[0])
    if model_meta["in_channels"] != expected_in_ch:
        raise ValueError(
            f"Checkpoint expects in_channels={model_meta['in_channels']}, "
            f"but num_frequencies={args.num_frequencies} yields {expected_in_ch}."
        )
    if model_meta["out_channels"] != 3:
        raise ValueError(
            f"Checkpoint has out_channels={model_meta['out_channels']}, expected 3."
        )

    div_mask = build_interior_div_mask(mask)
    if int(div_mask.sum().item()) == 0:
        raise RuntimeError("Interior fluid divergence mask is empty.")

    re_grid = build_synthetic_re_grid(
        re_min=args.re_min,
        re_max=args.re_max,
        re_train_min=re_train_min,
        re_train_max=re_train_max,
        num_points=args.num_points,
    )
    inlet_u_grid = [float(re_val * NU / D_HEIGHT) for re_val in re_grid]
    print(
        f"Running {len(re_grid)}-point sweep in [{re_grid[0]:.2f}, {re_grid[-1]:.2f}] "
        f"(model={model_meta['label']}, batch_size={args.batch_size})..."
    )

    sweep_records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(re_grid), args.batch_size):
            end = min(start + args.batch_size, len(re_grid))
            batch_res = re_grid[start:end]
            batch_us = inlet_u_grid[start:end]
            x_batch = encode_batch(
                batch_us, spatial_encoder, coords, sdf, norm_values, device
            )
            y_batch = model(x_batch)  # (B, 3, H, W)

            for b_i, (re_val, u_val) in enumerate(zip(batch_res, batch_us)):
                pred_u = y_batch[b_i, 0] * u_val
                pred_v = y_batch[b_i, 1] * u_val
                pred_p = y_batch[b_i, 2] * (u_val**2)

                _, _, _, cf_global, cd, cl = compute_exact_pin_forces_and_cf(
                    pred_u, pred_v, pred_p, u_val, re_val
                )
                primary_res = compute_recirculation_length(
                    pred_u,  # use gt_u in run_gt_sweep.py
                    method=args.reattach_method,
                    min_neg_cells=args.min_neg_cells,
                    max_start_offset_H=args.max_start_offset_H,
                    smooth_sigma_H=args.smooth_sigma_H,
                    max_gap_H=args.max_gap_H,
                )
                lr_u0 = compute_recirculation_length(
                    pred_u,  # use gt_u in run_gt_sweep.py
                    method="first_cell",
                    min_neg_cells=args.min_neg_cells,
                    max_start_offset_H=args.max_start_offset_H,
                    smooth_sigma_H=args.smooth_sigma_H,
                    max_gap_H=args.max_gap_H,
                )
                div_rms, div_mae = compute_dimless_div_stats(
                    pred_u, pred_v, u_val, div_mask
                )

                sweep_records.append(
                    {
                        "Re": float(re_val),
                        "flow_regime": classify_regime(
                            re_val, re_train_min, re_train_max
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

    regime_summary = compute_regime_summary(sweep_records)
    bif_analysis = compute_bifurcation_analysis(sweep_records)
    _print_summary(regime_summary, bif_analysis)

    output = {
        "metadata": {
            "model": {
                "label": model_meta["label"],
                "best_epoch": model_meta["best_epoch"],
            },
            "num_points": len(re_grid),
            "re_range": [float(re_grid[0]), float(re_grid[-1])],
            "train_Re_range": [re_train_min, re_train_max],
            "reattach_method": args.reattach_method,
            "smooth_sigma_H": args.smooth_sigma_H,
        },
        "bifurcation_analysis": bif_analysis,
        "regime_summary": regime_summary,
        "synthetic_sweep": sweep_records,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(f"\nSaved sweep results to: {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a 50-point synthetic Re sweep for a trained FNO2d checkpoint."
    )
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--train_dataset",
        type=str,
        default=os.path.join("..", "..", "Datasets", "dataset_3", "train_b_dataset.pt"),
    )
    parser.add_argument("--num_frequencies", type=int, default=2)
    parser.add_argument("--re_min", type=float, default=50.0)
    parser.add_argument("--re_max", type=float, default=2300.0)
    parser.add_argument("--num_points", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument(
        "--reattach_method",
        choices=("streamfunction", "wall_shear", "first_cell"),
        default="streamfunction",
    )
    parser.add_argument("--min_neg_cells", type=int, default=3)
    parser.add_argument("--max_start_offset_H", type=float, default=2.0)
    parser.add_argument("--smooth_sigma_H", type=float, default=0.0)
    parser.add_argument("--max_gap_H", type=float, default=0.0)
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("metrics", "synthetic_re_sweep_fno.json"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_synthetic_sweep(parse_args())
