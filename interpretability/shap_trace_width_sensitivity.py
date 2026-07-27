"""
shap_trace_width_sensitivity.py -- SHAP feature hierarchy under varying trace width.

Reviewer Comment 5 response: The SHAP analysis on the 55-sample HF dataset has
r1 and r2 as top features because the outer trace width (w1 = r1 - r2 = 2.0 mm)
is constant across ALL 55 records, making r1 and r2 perfectly collinear. This
experiment asks: is the SHAP hierarchy a dataset artifact of the fixed trace
width, or does it reflect genuine CeSRR physics?

Method (zero additional CST simulations):
  - Use the analytical LC-circuit oracle to generate 50 geometries per
    trace-width condition: w1 in {1.0, 1.5, 2.0, 2.5, 3.0} mm
  - For each condition, sample other parameters uniformly from their bounds
    while enforcing r1 > r2 > r3 > r4
  - Fit a Random Forest surrogate for each condition
  - Compute SHAP values and compare feature hierarchies

Output:
  - results/shap_trace_width_sensitivity.json  -- rank table per condition
  - figures/fig_shap_trace_width.png           -- heatmap of rank shifts

Reference:
  Lundberg & Lee (2017) NeurIPS 30:4768-4777
"""

import sys
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

_code_dir = next(p for p in Path(__file__).resolve().parents if p.name == "code")
sys.path.insert(0, str(_code_dir))

from utils.config import UNIT_CELL_FEATURES, TARGET_COL, RESULTS_DIR, FIGURES_DIR
from analytical.cesrr_lc_model import cesrr_resonant_frequency

log = logging.getLogger(__name__)

# ── Experiment parameters ──────────────────────────────────────────────────────
TRACE_WIDTHS_MM  = [1.0, 1.5, 2.0, 2.5, 3.0]   # w1 = r1 - r2 to sweep
N_SAMPLES        = 50                             # geometries per condition
RANDOM_SEED      = 42
RF_N_ESTIMATORS  = 200
RF_MAX_DEPTH     = 8

# Parameter bounds (from config / methodology)
PARAM_BOUNDS = {
    "r1": (5.0,  50.0),   # mm -- outer ring outer radius
    "r2": (3.0,  48.0),   # mm -- outer ring inner radius (= r1 - w1)
    "r3": (1.5,  40.0),   # mm
    "r4": (0.5,  30.0),   # mm
    "t":  (1.0,   1.0),   # mm -- fixed (substrate thickness)
    "d1": (1.0,   3.0),   # mm -- inter-ring gap
    "d2": (2.0,   2.0),   # mm -- fixed (inter-ring gap 2)
    "h":  (0.0,   6.0),   # mm -- via height
    "p":  (4.0,  40.0),   # mm -- period
}
FREQ_BOUNDS = (0.5, 13.0)  # GHz -- valid resonance range


# ── Geometry sampling ──────────────────────────────────────────────────────────

def _sample_geometries(trace_width_mm: float, n: int, seed: int) -> pd.DataFrame:
    """
    Sample n valid geometries for a fixed outer trace width w1 = r1 - r2.

    Enforces:
      - r1 > r2 > r3 > r4  (ordering constraint)
      - r1 - r2 = trace_width_mm  (fixed trace width for this condition)
      - All parameters within PARAM_BOUNDS

    Parameters
    ----------
    trace_width_mm : fixed value of r1 - r2 (mm)
    n              : number of valid samples to generate
    seed           : random seed

    Returns
    -------
    DataFrame with UNIT_CELL_FEATURES + TARGET_COL columns
    """
    rng      = np.random.default_rng(seed)
    records  = []
    max_iter = n * 200   # try at most this many candidates

    for _ in range(max_iter):
        if len(records) >= n:
            break

        # Sample r1 uniformly, derive r2 from fixed trace width
        r1 = rng.uniform(*PARAM_BOUNDS["r1"])
        r2 = r1 - trace_width_mm
        if r2 < PARAM_BOUNDS["r2"][0] or r2 > PARAM_BOUNDS["r2"][1]:
            continue

        # Sample r3, r4 respecting r2 > r3 > r4
        r3_lo = PARAM_BOUNDS["r3"][0]
        r3_hi = min(PARAM_BOUNDS["r3"][1], r2 - 0.1)
        if r3_lo >= r3_hi:
            continue
        r3 = rng.uniform(r3_lo, r3_hi)

        r4_lo = PARAM_BOUNDS["r4"][0]
        r4_hi = min(PARAM_BOUNDS["r4"][1], r3 - 0.1)
        if r4_lo >= r4_hi:
            continue
        r4 = rng.uniform(r4_lo, r4_hi)

        # Fixed parameters
        t  = 1.0
        d2 = 2.0

        # Random parameters
        d1 = rng.uniform(*PARAM_BOUNDS["d1"])
        h  = rng.uniform(*PARAM_BOUNDS["h"])
        p  = rng.uniform(*PARAM_BOUNDS["p"])

        # Query LF oracle
        try:
            freq = cesrr_resonant_frequency(r1=r1, r2=r2, r3=r3, r4=r4,
                                            t=t, d1=d1, d2=d2, h=h, p=p)
        except Exception:
            continue

        if not (FREQ_BOUNDS[0] <= freq <= FREQ_BOUNDS[1]):
            continue

        records.append({
            "r1": r1, "r2": r2, "r3": r3, "r4": r4,
            "t": t, "d1": d1, "d2": d2, "h": h, "p": p,
            "freq_ghz": freq,
        })

    if len(records) < n:
        log.warning(
            "trace_width=%.1f mm: only %d/%d valid geometries generated.",
            trace_width_mm, len(records), n,
        )
    return pd.DataFrame(records)


# ── RF + SHAP pipeline ─────────────────────────────────────────────────────────

def _fit_rf_and_shap(df: pd.DataFrame) -> dict:
    """
    Fit a Random Forest surrogate on df and compute SHAP feature importance.

    Returns
    -------
    dict {feature: {mean_abs_shap, rank}}
    """
    from sklearn.ensemble import RandomForestRegressor
    import shap

    X = df[UNIT_CELL_FEATURES].values
    y = df[TARGET_COL].values

    rf = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X, y)

    explainer  = shap.TreeExplainer(rf)
    shap_vals  = explainer.shap_values(X)    # (N, D)

    mean_abs   = np.abs(shap_vals).mean(axis=0)   # (D,)
    order      = np.argsort(mean_abs)[::-1]
    ranks      = np.empty(len(UNIT_CELL_FEATURES), dtype=int)
    ranks[order] = np.arange(1, len(UNIT_CELL_FEATURES) + 1)

    return {
        UNIT_CELL_FEATURES[i]: {
            "mean_abs_shap": float(mean_abs[i]),
            "rank": int(ranks[i]),
        }
        for i in range(len(UNIT_CELL_FEATURES))
    }


# ── Plotting ───────────────────────────────────────────────────────────────────

def _plot_rank_heatmap(results: dict, out_path: Path):
    """
    Heatmap of feature SHAP rank across trace-width conditions.

    Rows = features, Columns = trace-width conditions.
    Low rank value (rank=1) = most important.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features    = UNIT_CELL_FEATURES
    conditions  = sorted(results.keys())
    rank_matrix = np.array([
        [results[tw][feat]["rank"] for feat in features]
        for tw in conditions
    ])   # (n_conditions, n_features)

    fig, ax = plt.subplots(figsize=(11.6, 5.2))
    im = ax.imshow(rank_matrix.T, cmap="RdYlGn_r", aspect="auto",
                   vmin=1, vmax=len(features))

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([f"$w_1={tw}$ mm" for tw in conditions], fontsize=13)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([f"${f}$" for f in features], fontsize=13)
    ax.set_xlabel("Outer trace width ($w_1 = r_1 - r_2$)", fontsize=15)
    ax.set_ylabel("Feature", fontsize=15)
    ax.set_title(
        "SHAP Feature Rank vs. Trace Width\n"
        "(rank 1 = most important; green = high importance, red = low)",
        fontsize=16,
    )

    # Annotate cells with rank values
    for i, tw in enumerate(conditions):
        for j, feat in enumerate(features):
            rank_val = rank_matrix[i, j]
            ax.text(i, j, str(rank_val), ha="center", va="center",
                    color="white" if rank_val <= 3 else "black", fontsize=13)

    cbar = plt.colorbar(im, ax=ax, label="Rank (1 = most important)")
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label("Rank (1 = most important)", fontsize=14)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Rank heatmap saved: %s", out_path)


# ── Main experiment ────────────────────────────────────────────────────────────

def run_trace_width_sensitivity(save: bool = True) -> dict:
    """
    Run the full trace-width SHAP sensitivity experiment.

    For each trace width in TRACE_WIDTHS_MM:
      1. Sample N_SAMPLES valid geometries (LF oracle labels)
      2. Fit RF surrogate
      3. Compute SHAP feature importance

    Returns
    -------
    dict keyed by trace width (float) -> SHAP importance dict
    """
    results = {}

    for tw in TRACE_WIDTHS_MM:
        log.info("── Trace width w1 = %.1f mm ──────────────────────", tw)
        df = _sample_geometries(tw, N_SAMPLES, seed=RANDOM_SEED)
        if len(df) < 10:
            log.warning("Skipping w1=%.1f mm: insufficient samples.", tw)
            continue

        importance = _fit_rf_and_shap(df)
        results[tw] = importance

        # Log rank table
        log.info("  %-4s  %4s  %10s", "Feat", "Rank", "|SHAP|")
        for feat, info in sorted(importance.items(), key=lambda x: x[1]["rank"]):
            log.info("  %-4s  %4d  %10.4f", feat, info["rank"], info["mean_abs_shap"])

    if not results:
        log.error("No valid results produced -- check LF oracle.")
        return {}

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "shap_trace_width_sensitivity.json"
        # JSON keys must be strings
        with open(out_json, "w") as f:
            json.dump({str(k): v for k, v in results.items()}, f, indent=2)
        log.info("Sensitivity results saved: %s", out_json)

        _plot_rank_heatmap(results, FIGURES_DIR / "fig_shap_trace_width.png")

    # Print summary: how does r1/r2 rank change with trace width?
    print("\n-- Trace Width SHAP Sensitivity --")
    print(f"{'w1 (mm)':<10} {'r1 rank':<10} {'r2 rank':<10} {'r3 rank':<10} {'r4 rank':<10}")
    for tw in sorted(results.keys()):
        imp = results[tw]
        print(
            f"{tw:<10.1f} "
            f"{imp['r1']['rank']:<10} "
            f"{imp['r2']['rank']:<10} "
            f"{imp['r3']['rank']:<10} "
            f"{imp['r4']['rank']:<10}"
        )

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    results = run_trace_width_sensitivity(save=True)
    print(json.dumps({str(k): v for k, v in results.items()}, indent=2))
