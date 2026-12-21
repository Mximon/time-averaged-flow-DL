"""Averages the performances of a model (architecture, loss function, training strategy...)
over multiple seeds to get statistically significant results
"""

import argparse
import json
import os

import numpy as np
from evaluate2 import evaluate
from plot_metrics import generate_report_plots


def compute_agregate_metrics(base_name: str, seed_names: list, split: str):
    num_models = len(seed_names)
    if num_models == 0:
        print("Error: No seeds provided.")
        return

    aero_keys = ["Cf_front", "Cf_top", "Cf_rear", "Cf_global", "Cd", "Cl"]
    aero_labels = {
        "Cf_front": "Front Skin Friction (Cf_front)",
        "Cf_top": "Top Skin Friction (Cf_top)",
        "Cf_rear": "Rear Skin Friction (Cf_rear)",
        "Cf_global": "Global Skin Friction (Cf_global)",
        "Cd": "Drag Coefficient (Cd)",
        "Cl": "Lift Coefficient (Cl)",
    }

    # Containers for aggregate calculations
    best_epochs = []
    training_times = []
    mean_inference_times = []
    maes = []
    mres = []
    max_aes = []
    cvv_rel_l2s = []
    aero_abs_errs = {k: [] for k in aero_keys}
    aero_rel_errs = {k: [] for k in aero_keys}
    samples_by_seed = []

    num_samples = None
    n_trainable = None

    for i, s in enumerate(seed_names):
        model_full_name = f"{base_name}{s!s}"
        os.makedirs("metrics", exist_ok=True)

        filepath = os.path.join("metrics", f"{split}_metrics_{model_full_name}.json")

        if not os.path.exists(filepath):
            print(
                f"Metrics file '{filepath}' not found. Running evaluate('{model_full_name}')..."
            )
            evaluate(model_full_name, split)

        with open(filepath, "r", encoding="utf-8") as read_content:
            metrics = json.load(read_content)

        # Consistency checks
        if i == 0:
            num_samples = metrics["num_samples"]
            n_trainable = metrics["n_trainable"]
        else:
            if num_samples != metrics.get("num_samples"):
                print(
                    f"Warning: Model {base_name}{s} was evaluated on {metrics.get('num_samples')} "
                    f"samples, while other models were evaluated on {num_samples} samples."
                )
            if n_trainable != metrics.get("n_trainable"):
                print(
                    f"Warning: Model {base_name}{s} has {metrics.get('n_trainable')} trainable "
                    f"parameters, while other models have {n_trainable}."
                )

        best_epochs.append(metrics["best_epoch"])
        training_times.append(metrics["training_time"])
        mean_inference_times.append(metrics["mean_inference_time_sec"])
        maes.append(metrics["MAE"])
        mres.append(metrics["MRE"])
        max_aes.append(metrics["MAX_AE"])
        cvv_rel_l2s.append(metrics["CVVrelL2"])

        for k in aero_keys:
            aero_abs_errs[k].append(metrics[f"{k}_abs_err_mean"])
            aero_rel_errs[k].append(metrics[f"{k}_rel_err_mean"])

        # Sort sample records by Re for alignment
        sorted_samples = sorted(
            metrics.get("sample_records", []), key=lambda r: r["Re"]
        )
        samples_by_seed.append(sorted_samples)

    ddof = 1 if num_models > 1 else 0

    # Field/quantity setup (bulk fluid fields only)
    field_names = [
        "Velocity-x (Ux)",
        "Velocity-y (Uy)",
        "Pressure (p)",
    ]
    field_keys = ["Ux", "Uy", "p"]
    units = ["m/s", "m/s", "m^2/s^2"]

    # Calculate overall stats
    best_epoch_mean = np.mean(best_epochs)
    best_epoch_std = np.std(best_epochs, ddof=ddof)

    tt_mean = np.mean(training_times)
    tt_std = np.std(training_times, ddof=ddof)

    it_mean = np.mean(mean_inference_times)
    it_std = np.std(mean_inference_times, ddof=ddof)

    mae_mean = np.mean(maes, axis=0)
    mae_std = np.std(maes, axis=0, ddof=ddof)

    mre_mean = np.mean(mres, axis=0) * 100
    mre_std = np.std(mres, axis=0, ddof=ddof) * 100

    max_ae_mean = np.mean(max_aes, axis=0)
    max_ae_std = np.std(max_aes, axis=0, ddof=ddof)

    cvv_mean = np.mean(cvv_rel_l2s) * 100
    cvv_std = np.std(cvv_rel_l2s, ddof=ddof) * 100

    aero_stats = {}
    for k in aero_keys:
        aero_stats[k] = {
            "mae_mean": float(np.mean(aero_abs_errs[k])),
            "mae_std": float(np.std(aero_abs_errs[k], ddof=ddof)),
            "mre_mean": float(np.mean(aero_rel_errs[k]) * 100),
            "mre_std": float(np.std(aero_rel_errs[k], ddof=ddof) * 100),
        }

    # Build formatted report
    sep = "=" * 150
    thin_sep = "-" * 150
    lines = [
        sep,
        (
            f" AGGREGATE EVALUATION REPORT: {base_name} "
            f"({num_models} seeds: {', '.join(map(str, seed_names))} | {split} set: {num_samples} simulations)"
        ),
        sep,
        f" Best Checkpoint Epoch : {best_epoch_mean:.1f} ± {best_epoch_std:.1f}",
        f" Trainable Parameters  : {n_trainable:,}",
        f" Training Time         : {tt_mean:.0f} ± {tt_std:.0f}s ({tt_mean / 60:.2f} ± {tt_std / 60:.2f} min)",
        f" Inference Time        : {it_mean:.4f} ± {it_std:.6f}s",
        thin_sep,
        " 1. BULK FLUID FIELD METRICS",
        thin_sep,
        f" {'Quantity':<18} | {'Overall MAE':<26} | {'Rel L2 Error (%)':<20} | {'Avg Max Abs Error':<26}",
        thin_sep,
    ]

    for i in range(3):
        mae_str = f"{mae_mean[i]:.5f} ± {mae_std[i]:.5f} {units[i]}"
        mre_str = f"{mre_mean[i]:.2f} ± {mre_std[i]:.2f}%"
        max_ae_str = f"{max_ae_mean[i]:.5f} ± {max_ae_std[i]:.5f} {units[i]}"
        lines.append(
            f" {field_names[i]:<18} | {mae_str:<26} | {mre_str:<20} | {max_ae_str:<26}"
        )

    lines.extend(
        [
            thin_sep,
            f" Combined Velocity Vector (Ux, Uy) Relative L2 Error : {cvv_mean:.2f} ± {cvv_std:.2f}%",
            thin_sep,
            " 2. AERODYNAMIC FORCE & SKIN FRICTION COEFFICIENTS",
            thin_sep,
        ]
    )

    for k in aero_keys:
        st = aero_stats[k]
        lines.append(
            f" {aero_labels[k]:<32} | Mean Abs Error: {st['mae_mean']:.4f} ± {st['mae_std']:.4f} "
            f"| Mean Rel Error: {st['mre_mean']:.2f} ± {st['mre_std']:.2f}%"
        )

    lines.extend(
        [
            sep,
            " 3. PER-SAMPLE BREAKDOWN (Sorted by Reynolds Number, mean ± std across seeds)",
            thin_sep,
            (
                f" {'Re':>6} | {'|U| L2 (%)':>16} | {'p L2 (%)':>16} | "
                f"{'Cf_f (%)':>16} | {'Cf_t (%)':>16} | {'Cf_r (%)':>16} | "
                f"{'Cf_g (%)':>16} | {'Cd (%)':>16} | {'Cl (%)':>16}"
            ),
            thin_sep,
        ]
    )

    # Compute per-sample aggregate statistics across seeds
    per_sample_summary = []
    n_records = len(samples_by_seed[0])
    for idx in range(n_records):
        re_val = samples_by_seed[0][idx]["Re"]

        comb_l2_all = [s[idx]["comb_l2"] for s in samples_by_seed]
        p_l2_all = [s[idx]["rel_l2"][2] for s in samples_by_seed]

        comb_mean, comb_std = float(np.mean(comb_l2_all)), float(
            np.std(comb_l2_all, ddof=ddof)
        )
        p_mean, p_std = float(np.mean(p_l2_all)), float(np.std(p_l2_all, ddof=ddof))

        aero_sample_stats = {}
        aero_strs = []
        for k in aero_keys:
            vals = [s[idx][f"{k}_rel"] for s in samples_by_seed]
            m, sd = float(np.mean(vals)), float(np.std(vals, ddof=ddof))
            aero_sample_stats[f"{k}_rel_pct"] = {"mean": m, "std": sd}
            aero_strs.append(f"{m:.2f} ± {sd:.2f}%")

        comb_str = f"{comb_mean:.2f} ± {comb_std:.2f}%"
        p_str = f"{p_mean:.2f} ± {p_std:.2f}%"

        lines.append(
            f" {re_val:>6.1f} | {comb_str:>16} | {p_str:>16} | "
            + " | ".join(f"{val:>16}" for val in aero_strs)
        )

        record = {
            "Re": float(re_val),
            "comb_l2_pct": {"mean": comb_mean, "std": comb_std},
            "p_l2_pct": {"mean": p_mean, "std": p_std},
            **aero_sample_stats,
        }
        per_sample_summary.append(record)

    lines.append(sep + "\n")
    result_str = "\n".join(lines)

    print(result_str)
    output_filename = f"{base_name}_{split}_aggregate_evaluation.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(result_str)
    print(f"Aggregated report saved to {output_filename}")

    # Save structured aggregate metrics as JSON (for LaTeX table export)
    aggregate_data = {
        "model_name": base_name,
        "split": split,
        "num_seeds": num_models,
        "seeds": list(seed_names),
        "num_samples": num_samples,
        "n_trainable": n_trainable,
        "best_epoch": {"mean": float(best_epoch_mean), "std": float(best_epoch_std)},
        "training_time_sec": {"mean": float(tt_mean), "std": float(tt_std)},
        "mean_inference_time_sec": {"mean": float(it_mean), "std": float(it_std)},
        "fields": {
            field_keys[i]: {
                "unit": units[i],
                "mae_mean": float(mae_mean[i]),
                "mae_std": float(mae_std[i]),
                "mre_mean": float(mre_mean[i]),
                "mre_std": float(mre_std[i]),
                "max_ae_mean": float(max_ae_mean[i]),
                "max_ae_std": float(max_ae_std[i]),
            }
            for i in range(3)
        },
        "integral": aero_stats,
        "combined_velocity_l2_pct": {"mean": float(cvv_mean), "std": float(cvv_std)},
        "per_sample": per_sample_summary,
    }

    json_filename = f"{base_name}_{split}_aggregate_metrics.json"
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(aggregate_data, f, indent=2)
    print(f"Aggregated JSON saved to {json_filename}")

    generate_report_plots(
        base_name=base_name,
        seed_names=seed_names,
        mres=mres,
        cd_rel_errs=aero_rel_errs["Cd"],
        cl_rel_errs=aero_rel_errs["Cl"],
        samples_by_seed=samples_by_seed,
        output_dir=f"{split}_plots",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate model metrics over seeds.")
    parser.add_argument(
        "--base_name",
        type=str,
        required=True,
        help="Base prefix of the metrics files, e.g., FNO_C1.5",
    )
    parser.add_argument(
        "--seeds",
        type=list,
        required=True,
        help="List of seed suffixes (e.g. --seeds a b c or --seeds a,b,c)",
    )
    parser.add_argument(
        "--split", type=str, default="val", help="val or ood_test or id_test dataset"
    )
    args = parser.parse_args()
    compute_agregate_metrics(args.base_name, args.seeds, args.split)
