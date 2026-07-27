"""
al_metrics.py -- Tracker and plotter for AL efficiency curves (paper Figure 5).

Tracks per-round metrics and produces:
  - MAE / feasibility rate vs. #oracle_queries
  - Comparison: AL vs. random sampling (control)
"""

import sys
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List

import numpy as np

_code_dir = next(p for p in Path(__file__).resolve().parents if p.name == "code")
sys.path.insert(0, str(_code_dir))

from utils.config import FIGURES_DIR, RESULTS_DIR

log = logging.getLogger(__name__)


@dataclass
class ALRoundRecord:
    round_idx: int
    n_oracle_queries: int
    n_labelled: int
    feasibility_rate: float
    reconstruction_mae_ghz: float = float("nan")   # GP-oracle best-of-50 MAE (Reviewer Comment 4)
    geometry_diversity_std: float = float("nan")   # mean per-feature std of generated geometries
    extra: dict = field(default_factory=dict)


class ALMetricsTracker:
    """Collects per-round AL metrics and provides summary/export."""

    def __init__(self, name: str = "AL"):
        self.name    = name
        self.records: List[ALRoundRecord] = []

    def record(
        self,
        round_idx: int,
        n_oracle_queries: int,
        n_labelled: int,
        feasibility_rate: float,
        reconstruction_mae_ghz: float = float("nan"),
        geometry_diversity_std: float = float("nan"),
        extra: dict = None,
    ):
        rec = ALRoundRecord(
            round_idx=round_idx,
            n_oracle_queries=n_oracle_queries,
            n_labelled=n_labelled,
            feasibility_rate=feasibility_rate,
            reconstruction_mae_ghz=reconstruction_mae_ghz,
            geometry_diversity_std=geometry_diversity_std,
            extra=extra or {},
        )
        self.records.append(rec)

    def summary(self) -> str:
        lines = [f"\n-- {self.name} AL Efficiency --"]
        lines.append(
            f"{'Round':>6} {'Queries':>8} {'Labelled':>9} "
            f"{'Feasibility':>12} {'Recon MAE':>10} {'Diversity':>10}"
        )
        for r in self.records:
            mae_str = f"{r.reconstruction_mae_ghz:.4f}" if not _isnan(r.reconstruction_mae_ghz) else "    ---"
            div_str = f"{r.geometry_diversity_std:.3f}" if not _isnan(r.geometry_diversity_std) else "   ---"
            lines.append(
                f"{r.round_idx:6d} {r.n_oracle_queries:8d} "
                f"{r.n_labelled:9d} {r.feasibility_rate:12.4f} "
                f"{mae_str:>10} {div_str:>10}"
            )
        return "\n".join(lines)

    def mae_array(self) -> np.ndarray:
        return np.array([r.reconstruction_mae_ghz for r in self.records])

    def diversity_array(self) -> np.ndarray:
        return np.array([r.geometry_diversity_std for r in self.records])

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "records": [asdict(r) for r in self.records],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ALMetricsTracker":
        t = cls(name=d["name"])
        for rec in d["records"]:
            t.records.append(ALRoundRecord(**rec))
        return t

    def queries_array(self) -> np.ndarray:
        return np.array([r.n_oracle_queries for r in self.records])

    def feasibility_array(self) -> np.ndarray:
        return np.array([r.feasibility_rate for r in self.records])


def _isnan(v) -> bool:
    try:
        import math
        return math.isnan(v)
    except (TypeError, ValueError):
        return False


def plot_al_curve(
    trackers: list,
    out_path: Path = None,
    title: str = "Active Learning Efficiency",
):
    """
    Plot both reconstruction MAE and feasibility rate vs. #oracle_queries.

    Generates a two-panel figure (Reviewer Comment 4):
      - Top panel: GP-oracle reconstruction MAE vs. cumulative oracle queries
      - Bottom panel: Geometric feasibility rate vs. cumulative oracle queries

    Parameters
    ----------
    trackers : list of ALMetricsTracker instances (one per strategy)
    out_path : save path for the figure
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = out_path or (FIGURES_DIR / "fig05_al_curve.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    colors = ["#e07b54", "#5b8db8", "#6dbf67", "#9966cc", "#f0c040"]

    # Check if any tracker has MAE data
    has_mae = any(
        not all(_isnan(r.reconstruction_mae_ghz) for r in t.records)
        for t in trackers
    )

    if has_mae:
        fig, (ax_mae, ax_feas) = plt.subplots(2, 1, figsize=(8.6, 8.8), sharex=True)
    else:
        fig, ax_feas = plt.subplots(figsize=(8.6, 5.4))
        ax_mae = None

    for tracker, color in zip(trackers, colors):
        q = tracker.queries_array()

        if ax_mae is not None:
            mae_arr = tracker.mae_array()
            valid   = ~np.isnan(mae_arr)
            if valid.any():
                ax_mae.plot(q[valid], mae_arr[valid], "s--", color=color,
                            linewidth=2, markersize=5, label=tracker.name)

        f = tracker.feasibility_array() * 100
        ax_feas.plot(q, f, "o-", color=color, linewidth=2,
                     markersize=5, label=tracker.name)

    if ax_mae is not None:
        ax_mae.set_ylabel("Reconstruction MAE (GHz)", fontsize=15)
        ax_mae.set_title(f"{title} — Accuracy (top) & Feasibility (bottom)", fontsize=16)
        ax_mae.legend(fontsize=13)
        ax_mae.tick_params(axis="both", labelsize=13)
        ax_mae.grid(True, alpha=0.3)
        ax_mae.set_ylim(bottom=0)

    ax_feas.set_xlabel("Cumulative oracle queries", fontsize=15)
    ax_feas.set_ylabel("Geometry feasibility rate (%)", fontsize=15)
    if ax_mae is None:
        ax_feas.set_title(title, fontsize=16)
    ax_feas.legend(fontsize=13)
    ax_feas.tick_params(axis="both", labelsize=13)
    ax_feas.grid(True, alpha=0.3)
    ax_feas.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Figure saved: %s", out_path)



def compare_al_vs_random(
    al_tracker: ALMetricsTracker,
    random_tracker: ALMetricsTracker,
    out_path: Path = None,
):
    """Compare BALD AL vs. random sampling side-by-side."""
    al_tracker.name    = "BALD (AL)"
    random_tracker.name = "Random sampling"
    plot_al_curve([al_tracker, random_tracker], out_path=out_path)
