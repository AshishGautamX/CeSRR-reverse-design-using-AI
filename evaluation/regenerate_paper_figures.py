"""
regenerate_paper_figures.py -- Rebuild manuscript figures with larger typography.

This script regenerates the figures currently used in the IEEE manuscript from
saved result files, avoiding manual raster scaling of existing PNGs.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "paper ieee"


def _find_results_dir() -> Path:
    candidates = [
        ROOT / "results" / "results",
        ROOT / "results",
        ROOT / "hpmresults" / "results" / "results",
        ROOT / "results-202" / "results",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No results directory found in expected locations.")


RESULTS_DIR = _find_results_dir()


def _load_json(name: str):
    with open(RESULTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _apply_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.size": 20,
        "axes.titlesize": 22,
        "axes.labelsize": 21,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 18,
        "figure.titlesize": 22,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_reconstruction_mae():
    _apply_style()
    results = _load_json("ablation_results.json")
    order = [
        "B2_RIGID",
        "B3_Tandem_MLP",
        "B4_cVAE_noPhysics",
        "M2_PIcVAE_soft",
        "M3_PIcVAE_hard",
        "M4_M3_MF",
    ]
    labels = {
        "B2_RIGID": "B2",
        "B3_Tandem_MLP": "B3",
        "B4_cVAE_noPhysics": "B4",
        "M2_PIcVAE_soft": "M2",
        "M3_PIcVAE_hard": "M3",
        "M4_M3_MF": "M4",
    }
    colors = ["#f4a261", "#8ecae6", "#e76f51", "#84a98c", "#2a9d8f", "#cdb4db"]
    maes = []
    plot_labels = []
    plot_colors = []
    for model, color in zip(order, colors):
        for row in results:
            if row.get("model") == model:
                mae = row.get("reconstruction_mae_ghz")
                if mae is not None:
                    maes.append(float(mae))
                    plot_labels.append(labels[model])
                    plot_colors.append(color)
                break

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    y = np.arange(len(plot_labels))
    bars = ax.barh(y, maes, color=plot_colors, edgecolor="white", linewidth=1.2, height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Reconstruction MAE (GHz)")
    ax.set_ylabel("Model")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, max(maes) * 1.18)
    for bar, val in zip(bars, maes):
        ax.text(
            val + max(maes) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            ha="left",
            va="center",
            fontsize=16,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig09_reconstruction_mae.png", bbox_inches="tight")
    plt.close(fig)


def plot_al_panels():
    _apply_style()
    al = _load_json("al_results.json")
    records = al["records"]
    queries = [r["n_oracle_queries"] for r in records]
    mae = [r["reconstruction_mae_ghz"] for r in records]
    feas = [r["feasibility_rate"] * 100 for r in records]

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot(queries, mae, marker="o", linewidth=3.2, markersize=9, color="#d95f02")
    ax.set_xlabel("Cumulative oracle queries")
    ax.set_ylabel("Reconstruction MAE (GHz)")
    ax.set_xticks(queries)
    ax.grid(True, alpha=0.25)
    for x, y in zip(queries, mae):
        ax.text(x, y + max(mae) * 0.04, f"{y:.2f}", ha="center", va="bottom", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig03a_al_mae.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot(queries, feas, marker="s", linewidth=3.2, markersize=9, color="#1f78b4")
    ax.axhline(100, color="#2a9d8f", linestyle="--", linewidth=1.8, alpha=0.8)
    ax.set_xlabel("Cumulative oracle queries")
    ax.set_ylabel("Geometry feasibility (%)")
    ax.set_xticks(queries)
    ax.set_ylim(99.0, 100.2)
    ax.set_yticks([99.0, 99.5, 100.0])
    ax.grid(True, alpha=0.25)
    for x, y in zip(queries, feas):
        ax.text(x, y + 0.03, f"{y:.0f}", ha="center", va="bottom", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig03b_al_feasibility.png", bbox_inches="tight")
    plt.close(fig)


def plot_shap_trace_width():
    _apply_style()
    results = _load_json("shap_trace_width_sensitivity.json")
    features = ["r1", "r2", "r3", "r4"]
    conditions = sorted(results.keys(), key=float)
    rank_matrix = np.array([
        [results[cond][feat]["rank"] for feat in features]
        for cond in conditions
    ], dtype=float)

    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    im = ax.imshow(rank_matrix.T, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=4)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([f"{cond} mm" for cond in conditions])
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([f"${feat}$" for feat in features])
    ax.set_xlabel("Outer trace width")
    ax.set_ylabel("Feature")
    for i in range(rank_matrix.shape[0]):
        for j in range(rank_matrix.shape[1]):
            val = int(rank_matrix[i, j])
            ax.text(i, j, str(val), ha="center", va="center",
                    color="white" if val <= 2 else "black", fontsize=17, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Rank")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_shap_trace_width.png", bbox_inches="tight")
    plt.close(fig)


def plot_global_shap():
    _apply_style()
    data = _load_json("shap_full_importance.json")
    features = []
    values = []
    for feat, info in sorted(data.items(), key=lambda item: item[1]["rank"]):
        if feat in {"r1", "r2", "r3", "r4", "p", "h", "d1", "d2", "t"}:
            features.append(feat)
            values.append(float(info["mean_abs_shap"]))

    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    y = np.arange(len(features))
    ax.barh(y, values, color="#5b8db8", edgecolor="white", linewidth=1.2, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([f"${feat}$" for feat in features])
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(axis="x", alpha=0.25)
    for yi, val in zip(y, values):
        ax.text(val + max(values) * 0.02, yi, f"{val:.3f}",
                va="center", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig06a_shap_global.png", bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_reconstruction_mae()
    plot_al_panels()
    plot_shap_trace_width()
    plot_global_shap()
    print(f"Regenerated paper figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
