"""
shap_rotation_compare.py -- Global SHAP analysis (single-configuration).

Previously compared 0deg vs 180deg SHAP importance rankings.
The pipeline is now single-configuration (180deg only), so this file
runs the global SHAP analysis and saves the importance table + beeswarm.
"""

import sys
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

_code_dir = next(p for p in Path(__file__).resolve().parents if p.name == "code")
sys.path.insert(0, str(_code_dir))

from utils.config import (
    UNIT_CELL_FEATURES, TARGET_COL,
    RESULTS_DIR, FIGURES_DIR
)
from utils.data_utils import load_processed
from interpretability.shap_global import (
    compute_shap_rf, shap_feature_importance, plot_shap_beeswarm
)

log = logging.getLogger(__name__)


def run_rotation_shap(save: bool = True) -> pd.DataFrame:
    """
    Run global SHAP analysis on the single-configuration HF dataset.
    Returns a DataFrame with feature importance ranking.
    """
    from models.baselines.rigid_inverse import RIGIDInverse
    from utils.data_utils import train_test_split_stratified

    df = load_processed("hf")
    model = RIGIDInverse()
    model.fit(df)  # fit on full HF dataset for SHAP

    X = df[UNIT_CELL_FEATURES].values
    shap_vals = compute_shap_rf(model._rf, X)
    importance = shap_feature_importance(shap_vals)

    rows = []
    for feat, info in importance.items():
        rows.append({
            "Feature":       feat,
            "Rank":          info["rank"],
            "mean_abs_shap": info["mean_abs_shap"],
        })
    comp_df = pd.DataFrame(rows).sort_values("Rank").reset_index(drop=True)

    if save:
        # Use a distinct filename so we don't overwrite shap_global.py's output
        out = RESULTS_DIR / "shap_full_importance.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(importance, f, indent=2)
        log.info("SHAP importance saved: %s", out)

        csv_out = RESULTS_DIR / "shap_importance_table.csv"
        comp_df.to_csv(csv_out, index=False)
        log.info("SHAP table saved: %s", csv_out)

        plot_shap_beeswarm(
            shap_vals,
            X,
            feature_names=UNIT_CELL_FEATURES,
            title="Global SHAP -- CeSRR Geometry Features (180 deg)",
            out_path=FIGURES_DIR / "fig06_shap_global.png",
        )

    print("\n-- SHAP Feature Importance --")
    print(comp_df.to_string(index=False))
    return comp_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_rotation_shap()


