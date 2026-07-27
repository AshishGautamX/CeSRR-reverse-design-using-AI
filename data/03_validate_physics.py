"""
03_validate_physics.py -- Audit the clean dataset for CeSRR structural constraints.

Checks:
  1. Ordering constraint: r1 > r2 > r3 > r4
  2. Dimensional bounds
  3. Frequency bounds

Produces:
  - D1_validated.csv    : physics-valid records only
  - validation_report.csv : per-row pass/fail flags (paper Figure 3 data)

Usage:
    python code/data/03_validate_physics.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

_code_dir = next(p for p in Path(__file__).resolve().parents if p.name == "code")
sys.path.insert(0, str(_code_dir))
from utils.config import (
    DATA_PROC_DIR, FIGURES_DIR,
    UNIT_CELL_FEATURES, TARGET_COL,
    ORDERING_COLS, PARAM_BOUNDS, FREQ_BOUNDS
)


# -----------------------------------------------------------------------------
# Per-record physics checks
# -----------------------------------------------------------------------------

def check_ordering_series(row: pd.Series) -> bool:
    """r1 > r2 > r3 > r4"""
    try:
        return (row["r1"] > row["r2"] > row["r3"] > row["r4"])
    except Exception:
        return False


def check_bounds_series(row: pd.Series) -> dict:
    """Return dict of {param: pass/fail} for each bounded parameter."""
    results = {}
    for col, (lo, hi) in PARAM_BOUNDS.items():
        if col in row.index:
            results[col] = bool(lo <= row[col] <= hi)
    return results


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append validation flag columns to df.

    New columns:
        valid_ordering  : bool -- r1>r2>r3>r4
        valid_bounds    : bool -- all params within PARAM_BOUNDS
        valid_freq      : bool -- freq within FREQ_BOUNDS
        valid_all       : bool -- all three checks pass
    """
    df = df.copy()

    df["valid_ordering"] = df.apply(check_ordering_series, axis=1)

    bounds_checks = df.apply(check_bounds_series, axis=1).apply(pd.Series)
    df["valid_bounds"] = bounds_checks.all(axis=1)

    df["valid_freq"] = df[TARGET_COL].between(*FREQ_BOUNDS)

    df["valid_all"] = df["valid_ordering"] & df["valid_bounds"] & df["valid_freq"]

    return df


def print_validation_report(df_val: pd.DataFrame):
    total = len(df_val)
    for col in ["valid_ordering", "valid_bounds", "valid_freq", "valid_all"]:
        n_pass = df_val[col].sum()
        pct = 100 * n_pass / total
        log.info(f"  {col:20s}: {n_pass}/{total} pass ({pct:.1f}%)")



def plot_violation_rates(df_val: pd.DataFrame, out_path: Path):
    """
    Bar chart of violation rates per check (paper Figure 3).
    """
    checks = [
        ("Ordering\n($r_1 > r_2 > r_3 > r_4$)", "valid_ordering", "#e07b54"),
        ("Bounds", "valid_bounds", "#5b8db8"),
        ("Freq.\nrange", "valid_freq", "#6dbf67"),
        ("All\ncombined", "valid_all", "#9966cc"),
    ]
    violation_rates = [100 * (1 - df_val[col].mean()) for _, col, _ in checks]

    # Split the figure into two halves so each panel can carry larger text.
    panel_groups = [checks[:2], checks[2:]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    ymax = max(violation_rates) * 1.3 + 1

    for ax, panel_checks, panel_title in zip(
        axes,
        panel_groups,
        ["Structural constraints", "Frequency and combined"],
    ):
        labels = [label for label, _, _ in panel_checks]
        values = [100 * (1 - df_val[col].mean()) for _, col, _ in panel_checks]
        colors = [color for _, _, color in panel_checks]
        bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_title(panel_title, fontsize=14)
        ax.set_ylim(0, ymax)
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", alpha=0.2)
        for bar, rate in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontsize=11,
            )

    axes[0].set_ylabel("Violation rate (%)", fontsize=13)
    fig.suptitle("CeSRR Dataset -- Physics Constraint Violation Rates", fontsize=15, y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"Figure 3 saved: {out_path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    src = DATA_PROC_DIR / "D0_clean.csv"
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run 02_clean_normalize.py first.")

    df = pd.read_csv(src)
    log.info(f"Loaded {len(df)} clean records.")

    df_val = validate_dataframe(df)

    # Save full report (with flags)
    report_path = DATA_PROC_DIR / "validation_report.csv"
    df_val.to_csv(report_path, index=False)
    log.info(f"Validation report saved: {report_path}")

    print("\n-- Validation Summary --")
    print_validation_report(df_val)

    # Save D1: only fully valid records
    df_d1 = df_val[df_val["valid_all"]].drop(
        columns=["valid_ordering", "valid_bounds", "valid_freq", "valid_all"]
    ).reset_index(drop=True)

    out = DATA_PROC_DIR / "D1_validated.csv"
    df_d1.to_csv(out, index=False)
    log.info(f"D1 (valid only): {len(df_d1)} records -> {out}")

    # Plot Figure 3
    plot_violation_rates(df_val, FIGURES_DIR / "fig03_violation_rates.png")

    print(f"\n[OK] Step 03 complete. {len(df_d1)} valid records -> {out}")


if __name__ == "__main__":
    main()
