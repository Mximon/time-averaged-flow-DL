"""Reynolds-number grid construction, regime classification, and curve summaries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

NU = 1.5e-5  # Kinematic viscosity (m^2/s)
FLAPPING_RE_START = 550.0
HOPF_RE_START = 775.0
HOPF_RE_END = 795.0

REGIME_ORDER = (
    "ood_low",
    "steady_subcritical",
    "weak_flapping",
    "hopf_transition",
    "developed_shedding",
    "ood_high",
)


def build_synthetic_re_grid(
    re_min: float,
    re_max: float,
    re_train_min: float,
    re_train_max: float,
    num_points: int = 50,
) -> list[float]:
    """
    Constructs an exact `num_points`-long regime-adaptive Reynolds-number grid
    with higher sampling density across the Hopf bifurcation (770..795) and OOD tails.
    """
    if re_max <= re_min:
        raise ValueError(f"re_max ({re_max}) must be greater than re_min ({re_min}).")
    if num_points < 2:
        raise ValueError(f"num_points must be >= 2, got {num_points}.")

    re_fine = np.linspace(re_min, re_max, 20001)
    weights = np.ones_like(re_fine)

    # Higher sampling weights in transition and OOD regions
    weights[(re_fine < re_train_min) | (re_fine > re_train_max)] = 2.0
    weights[(re_fine >= re_train_min) & (re_fine < 750.0)] = 1.5
    weights[(re_fine >= 750.0) & (re_fine < 770.0)] = 3.0
    weights[(re_fine >= 770.0) & (re_fine <= 795.0)] = 15.0
    weights[(re_fine > 795.0) & (re_fine <= 825.0)] = 3.0

    cdf = np.zeros_like(re_fine)
    cdf[1:] = np.cumsum(0.5 * (weights[:-1] + weights[1:]) * np.diff(re_fine))
    cdf /= cdf[-1]

    targets = np.linspace(0.0, 1.0, num_points)
    re_pts = np.interp(targets, cdf, re_fine)
    return [round(float(p), 4) for p in re_pts]


def classify_regime(re_val: float, re_train_min: float, re_train_max: float) -> str:
    if re_val < re_train_min - 1e-6:
        return "ood_low"
    if re_val > re_train_max + 1e-6:
        return "ood_high"
    if re_val < FLAPPING_RE_START:
        return "steady_subcritical"
    if re_val < HOPF_RE_START:
        return "weak_flapping"
    if re_val <= HOPF_RE_END:
        return "hopf_transition"
    return "developed_shedding"


def _curve_stats(values: list[float | None]) -> dict[str, float | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"mean": None, "min": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _max_abs_gradient_info(
    re_vals: list[float], y_vals: list[float | None]
) -> dict[str, float | None]:
    best_abs = None
    best_signed = None
    best_re = None
    for i in range(len(re_vals) - 1):
        y0, y1 = y_vals[i], y_vals[i + 1]
        if y0 is None or y1 is None or not (math.isfinite(y0) and math.isfinite(y1)):
            continue
        d_re = re_vals[i + 1] - re_vals[i]
        if d_re <= 0.0:
            continue
        slope = (y1 - y0) / d_re
        abs_slope = abs(slope)
        if best_abs is None or abs_slope > best_abs:
            best_abs = abs_slope
            best_signed = slope
            best_re = 0.5 * (re_vals[i] + re_vals[i + 1])
    return {
        "Re_crit_est": float(best_re) if best_re is not None else None,
        "max_abs_slope": float(best_abs) if best_abs is not None else None,
        "signed_slope": float(best_signed) if best_signed is not None else None,
    }


def compute_regime_summary(sweep_records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for regime in REGIME_ORDER:
        recs = [r for r in sweep_records if r["flow_regime"] == regime]
        if not recs:
            continue
        r_res = [r["Re"] for r in recs]
        r_cd = [r["Cd"] for r in recs]
        r_lr = [r["Lr_over_H"] for r in recs]
        r_div = [r["div_dimless_rms"] for r in recs if r["div_dimless_rms"] is not None]

        summary[regime] = {
            "num_points": len(recs),
            "re_range": [float(min(r_res)), float(max(r_res))],
            "Cd": {
                **_curve_stats(r_cd),
                **_max_abs_gradient_info(r_res, r_cd),
            },
            "Lr_over_H": {
                "valid_points": sum(v is not None for v in r_lr),
                **_curve_stats(r_lr),
                **_max_abs_gradient_info(r_res, r_lr),
            },
            "div_dimless_rms": {
                "mean": float(np.mean(r_div)) if r_div else None,
                "max": float(np.max(r_div)) if r_div else None,
            },
        }
    return summary


def compute_bifurcation_analysis(
    sweep_records: list[dict[str, Any]],
    re_window: tuple[float, float] = (700.0, 850.0),
) -> dict[str, Any]:
    lo, hi = re_window
    recs = [r for r in sweep_records if lo <= r["Re"] <= hi]
    analysis: dict[str, Any] = {"window_Re": [lo, hi]}
    if len(recs) >= 2:
        r_res = [r["Re"] for r in recs]
        analysis["Cd_jump"] = _max_abs_gradient_info(r_res, [r["Cd"] for r in recs])
        analysis["Lr_over_H_jump"] = _max_abs_gradient_info(
            r_res, [r["Lr_over_H"] for r in recs]
        )
    return analysis
