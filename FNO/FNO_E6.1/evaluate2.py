import argparse
import json
import os
import time

from FNO import FNO2d
from aerodynamics import compute_exact_pin_forces_and_cf
import torch
from utils import openFOAMFNODataset


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Returns (mean, population std) for a list of floats."""
    if not values:
        return 0.0, 0.0
    t = torch.tensor(values, dtype=torch.float64)
    return t.mean().item(), t.std(unbiased=False).item()


def evaluate(model_name: str, split: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = openFOAMFNODataset(
        os.path.join("..", "..", "Datasets", "dataset", f"{split}_dataset.pt"),
        num_frequencies=2,
    )
    mask = data.mask.squeeze().to(torch.bool).to(device)

    saved_model = torch.load(
        f"{model_name}.pt", map_location=device, weights_only=False
    )
    model_config = saved_model["model_config"]
    model = FNO2d(**model_config).to(device)
    model.load_state_dict(saved_model["model_state_dict"])
    model.eval()

    training_time = float(saved_model.get("training_time", 0.0))
    best_epoch = saved_model.get("best_epoch", "N/A")

    # Bulk field accumulators: [Ux, Uy, p]
    MAE = [0.0, 0.0, 0.0]
    MRE = [0.0, 0.0, 0.0]
    MAX_AE = [0.0, 0.0, 0.0]
    CVVrelL2 = 0.0

    # Per-sample error lists for aerodynamic coefficients (for mean & std)
    aero_keys = ["Cf_front", "Cf_top", "Cf_rear", "Cf_global", "Cd", "Cl"]
    abs_errs = {k: [] for k in aero_keys}
    rel_errs = {k: [] for k in aero_keys}

    total_inference_time = 0.0
    sample_records = []
    num_samples = len(data.data_list)

    with torch.inference_mode():
        for i in range(num_samples):
            x, y_true = data[i]
            x = x.unsqueeze(0).to(device)
            y_true = y_true.to(device)

            inlet_u = float(data.data_list[i]["inlet_u"].item())
            Re = float(data.data_list[i]["Re"].item())

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            y_pred = model(x).squeeze(0)  # (3, 128, 512)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            total_inference_time += t1 - t0

            # Un-normalize to physical units
            pred_u = y_pred[0] * inlet_u
            pred_v = y_pred[1] * inlet_u
            pred_p = y_pred[2] * (inlet_u**2)

            true_u = y_true[0] * inlet_u
            true_v = y_true[1] * inlet_u
            true_p = y_true[2] * (inlet_u**2)

            # 1. Bulk Fluid Field Errors
            diff_u = pred_u[mask] - true_u[mask]
            diff_v = pred_v[mask] - true_v[mask]
            diff_p = pred_p[mask] - true_p[mask]

            mae_u = torch.mean(torch.abs(diff_u)).item()
            mae_v = torch.mean(torch.abs(diff_v)).item()
            mae_p = torch.mean(torch.abs(diff_p)).item()

            max_u = torch.max(torch.abs(diff_u)).item()
            max_v = torch.max(torch.abs(diff_v)).item()
            max_p = torch.max(torch.abs(diff_p)).item()

            l2_u = torch.linalg.norm(diff_u).item()
            l2_v = torch.linalg.norm(diff_v).item()
            l2_p = torch.linalg.norm(diff_p).item()

            norm_u = torch.linalg.norm(true_u[mask]).item()
            norm_v = torch.linalg.norm(true_v[mask]).item()
            norm_p = torch.linalg.norm(true_p[mask]).item()

            rel_l2_u = l2_u / norm_u
            rel_l2_v = l2_v / norm_v
            rel_l2_p = l2_p / norm_p

            combined_vel_rel_l2 = ((l2_u**2 + l2_v**2) ** 0.5) / (
                (norm_u**2 + norm_v**2) ** 0.5
            )

            # Accumulate bulk field averages
            metrics_tuple = [
                (mae_u, rel_l2_u, max_u),
                (mae_v, rel_l2_v, max_v),
                (mae_p, rel_l2_p, max_p),
            ]
            for idx, (m_ae, r_l2, mx_ae) in enumerate(metrics_tuple):
                MAE[idx] += m_ae / num_samples
                MRE[idx] += r_l2 / num_samples
                MAX_AE[idx] += mx_ae / num_samples

            CVVrelL2 += combined_vel_rel_l2 / num_samples

            # 2. Exact Rectangular Obstacle Cf (3 faces + global) & Force Coefficients (Cd, Cl)
            (
                cf_front_true,
                cf_top_true,
                cf_rear_true,
                cf_global_true,
                Cd_true,
                Cl_true,
            ) = compute_exact_pin_forces_and_cf(true_u, true_v, true_p, inlet_u, Re)
            (
                cf_front_pred,
                cf_top_pred,
                cf_rear_pred,
                cf_global_pred,
                Cd_pred,
                Cl_pred,
            ) = compute_exact_pin_forces_and_cf(pred_u, pred_v, pred_p, inlet_u, Re)

            # Face-wise Cf distributions: MAE and relative L2 error
            for name, pred_t, true_t in [
                ("Cf_front", cf_front_pred, cf_front_true),
                ("Cf_top", cf_top_pred, cf_top_true),
                ("Cf_rear", cf_rear_pred, cf_rear_true),
            ]:
                diff_t = pred_t - true_t
                abs_errs[name].append(torch.mean(torch.abs(diff_t)).item())
                rel_errs[name].append(
                    (
                        torch.linalg.norm(diff_t) / (torch.linalg.norm(true_t) + 1e-12)
                    ).item()
                )

            # Scalar global coefficients: absolute error and relative error
            for name, pred_s, true_s in [
                ("Cf_global", cf_global_pred, cf_global_true),
                ("Cd", Cd_pred, Cd_true),
                ("Cl", Cl_pred, Cl_true),
            ]:
                a_err = abs(pred_s - true_s)
                r_err = a_err / (abs(true_s) + 1e-8)
                abs_errs[name].append(a_err)
                rel_errs[name].append(r_err)

            sample_records.append(
                {
                    "Re": Re,
                    "inlet_u": inlet_u,
                    "rel_l2": (
                        rel_l2_u * 100,
                        rel_l2_v * 100,
                        rel_l2_p * 100,
                    ),
                    "comb_l2": combined_vel_rel_l2 * 100,
                    "Cf_front_rel": rel_errs["Cf_front"][-1] * 100,
                    "Cf_top_rel": rel_errs["Cf_top"][-1] * 100,
                    "Cf_rear_rel": rel_errs["Cf_rear"][-1] * 100,
                    "Cf_global_rel": rel_errs["Cf_global"][-1] * 100,
                    "Cd_rel": rel_errs["Cd"][-1] * 100,
                    "Cl_rel": rel_errs["Cl"][-1] * 100,
                }
            )

    # Sort per-sample breakdown by Reynolds number ascending
    sample_records.sort(key=lambda r: r["Re"])
    n_trainable = sum(
        p.numel() * (2 if p.is_complex() else 1)
        for p in model.parameters()
        if p.requires_grad
    )

    mean_inference_time = total_inference_time / num_samples if num_samples > 0 else 0.0

    metrics = {
        "num_samples": num_samples,
        "n_trainable": n_trainable,
        "training_time": training_time,
        "best_epoch": best_epoch,
        "mean_inference_time_sec": mean_inference_time,
        "MAE": MAE,
        "MRE": MRE,
        "MAX_AE": MAX_AE,
        "CVVrelL2": CVVrelL2,
    }

    # Add mean/std summary stats for Cf_front, Cf_top, Cf_rear, Cf_global, Cd, Cl
    for name in aero_keys:
        abs_mean, abs_std = _mean_std(abs_errs[name])
        rel_mean, rel_std = _mean_std(rel_errs[name])
        metrics[f"{name}_abs_err_mean"] = abs_mean
        metrics[f"{name}_abs_err_std"] = abs_std
        metrics[f"{name}_rel_err_mean"] = rel_mean
        metrics[f"{name}_rel_err_std"] = rel_std

    metrics["sample_records"] = sample_records

    os.makedirs("metrics", exist_ok=True)
    filepath = os.path.join("metrics", f"{split}_metrics_{model_name}.json")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
    )
    args = parser.parse_args()
    evaluate(args.model_name, args.split)
