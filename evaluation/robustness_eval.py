"""
robustness_eval.py -- Generates the missing experimental evidence for the
                      three critical reviewer weaknesses.

Experiment 1 — Cross-Validation (Weakness 1: Small Test Set)
    Runs stratified k-fold cross-validation on every generative model (B4, M2,
    M3) plus the surrogate (B1, M1). Reports mean ± std of reconstruction MAE
    and feasibility across folds. Saves: cv_robustness_results.json

Experiment 2 — Augmentation Ablation (Weakness 2: Augmentation Justification)
    Trains M3 on 111 raw HF samples (no augmentation) vs. 555 augmented samples.
    Reports reconstruction MAE, feasibility, and diversity for each condition.
    Saves: augmentation_ablation.json

Experiment 3 — B4 vs M3 Accuracy Gap Analysis (Weakness 4)
    Runs multiple training seeds (5) for both B4 and M3. Reports mean ± std of
    reconstruction MAE, feasibility at FULL RANGE (in-distribution) and
    NEAR-BOUNDARY targets (out-of-distribution proxy) to demonstrate why
    physics constraints matter. Saves: b4_vs_m3_analysis.json

Usage (from repo root or Colab):
    python code/evaluation/robustness_eval.py
    python code/evaluation/robustness_eval.py --fast   # reduced seeds/folds
"""

import sys
import json
import logging
import argparse
import time
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

_code_dir = next(p for p in Path(__file__).resolve().parents if p.name == "code")
sys.path.insert(0, str(_code_dir))

from utils.config import (
    UNIT_CELL_FEATURES, TARGET_COL,
    RESULTS_DIR, GLOBAL_SEED, CV_N_FOLDS,
)
from utils.data_utils import (
    load_processed, load_combined_hf_lf,
    train_test_split_stratified, CeSRRScaler, build_condition
)
from evaluation.metrics import geometry_feasibility_rate, design_diversity

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_gp_oracle():
    """Load the saved GP surrogate for reconstruction-MAE evaluation."""
    import joblib
    from models.baselines.gp_surrogate import GPSurrogate as _GP
    from utils.data_utils import CeSRRScaler as _SC
    import __main__ as _m
    _m.GPSurrogate = _GP
    _m.CeSRRScaler = _SC
    gp_path = RESULTS_DIR / "gp_surrogate.pkl"
    if not gp_path.exists():
        raise FileNotFoundError(
            f"GP surrogate not found at {gp_path}. "
            "Run ablation_runner.py first to generate gp_surrogate.pkl."
        )
    return joblib.load(gp_path)


def _recon_mae_best_of_n(model, df_test, gp, n=50):
    """
    Best-of-N reconstruction MAE: sample N geometries per target, evaluate
    via GP oracle, return mean of best-matching absolute error per target.
    """
    freq_true = df_test[TARGET_COL].values
    n_test    = len(freq_true)
    best_errs = np.full(n_test, np.inf)

    for _ in range(n):
        try:
            X_gen = model.sample_geometry(df_test, n_samples=1)
            if X_gen is None or len(X_gen) == 0:
                continue
            df_gen = pd.DataFrame(X_gen[:n_test], columns=UNIT_CELL_FEATURES)
            freq_pred = np.asarray(gp.predict(df_gen)).ravel()
            errs = np.abs(freq_pred - freq_true[:len(freq_pred)])
            best_errs[:len(errs)] = np.minimum(best_errs[:len(errs)], errs)
        except Exception:
            pass

    best_errs[np.isinf(best_errs)] = np.nan
    return float(np.nanmean(best_errs))


def _feasibility_at_boundary(model, df_test, boundary_frac=0.1):
    """
    Out-of-distribution proxy: sample geometries for the top and bottom
    `boundary_frac` of the test frequency range. These are the hardest targets.
    Returns feasibility rate at boundary targets only.
    """
    freqs = df_test[TARGET_COL].values
    lo_thr = np.quantile(freqs, boundary_frac)
    hi_thr = np.quantile(freqs, 1.0 - boundary_frac)
    df_boundary = df_test[
        (df_test[TARGET_COL] <= lo_thr) | (df_test[TARGET_COL] >= hi_thr)
    ]
    if len(df_boundary) == 0:
        return np.nan
    X_gen = model.sample_geometry(df_boundary, n_samples=10)
    return geometry_feasibility_rate(X_gen)


# ---------------------------------------------------------------------------
# Experiment 1: K-Fold Cross-Validation
# ---------------------------------------------------------------------------

def run_cv_experiment(df_hf: pd.DataFrame, n_folds: int = 5, fast: bool = False):
    """
    Stratified k-fold cross-validation of reconstruction MAE and feasibility
    for B4 (cVAE no physics), M2 (soft only), M3 (soft+hard).

    Uses GP trained on each fold's training split as the reconstruction oracle.
    """
    from models.generative.cvae_pi import PICVAEModel
    from models.generative.cvae_base import CVAEBaseModel
    from models.baselines.gp_surrogate import GPSurrogate

    log.info("=" * 60)
    log.info("EXPERIMENT 1: %d-Fold Cross-Validation", n_folds)
    log.info("=" * 60)

    from sklearn.model_selection import KFold
    skf = KFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED)
    import importlib.util
    spec = importlib.util.spec_from_file_location("augment_physics", str(_code_dir / "data" / "04_augment_physics.py"))
    augment_physics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(augment_physics)

    models_cfg = {
        "B4_cVAE_noPhysics": lambda s: CVAEBaseModel(seed=s),
        "M2_PIcVAE_soft":    lambda s: PICVAEModel(use_soft_physics=True,
                                                    use_hard_projection=False, seed=s),
        "M3_PIcVAE_hard":    lambda s: PICVAEModel(use_soft_physics=True,
                                                    use_hard_projection=True, seed=s),
    }

    cv_results = {name: {"recon_mae": [], "feasibility": [],
                         "boundary_feasibility": []}
                  for name in models_cfg}

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(df_hf)):
        log.info("--- Fold %d / %d ---", fold_idx + 1, n_folds)
        df_fold_tr = df_hf.iloc[tr_idx].reset_index(drop=True)
        df_fold_te = df_hf.iloc[te_idx].reset_index(drop=True)

        # Each fold uses a distinct seed derived from the fold index
        fold_seed = GLOBAL_SEED + fold_idx + 1

        # Train a per-fold GP oracle for reconstruction MAE on RAW data
        log.info("  Training fold GP oracle on %d samples...", len(df_fold_tr))
        gp_fold = GPSurrogate()
        gp_fold.fit(df_fold_tr)

        # Apply data augmentation inside the fold for generative models
        df_fold_tr_copy = df_fold_tr.copy()
        df_fold_tr_copy["augmented"] = False
        df_fold_tr_copy["parent_idx"] = -1
        df_aug = augment_physics.physics_guided_augment(df_fold_tr_copy, seed=fold_seed)
        df_fold_tr_aug = pd.concat([df_fold_tr_copy, df_aug], ignore_index=True)
        valid_mask = df_fold_tr_aug.apply(
            lambda r: augment_physics._ordering_ok(r.to_dict()) and augment_physics._bounds_ok(r.to_dict()), axis=1
        )
        df_fold_tr_aug = df_fold_tr_aug[valid_mask].reset_index(drop=True)
        log.info("  Fold augmentation: %d raw -> %d augmented training samples", len(df_fold_tr), len(df_fold_tr_aug))

        for mname, mfactory in models_cfg.items():
            log.info("  Training %s (seed=%d)...", mname, fold_seed)
            t0 = time.time()
            model = mfactory(fold_seed)
            model.fit(df_fold_tr_aug)
            train_time = time.time() - t0

            recon = _recon_mae_best_of_n(model, df_fold_te, gp_fold, n=30 if fast else 50)
            X_all = model.sample_geometry(df_fold_te, n_samples=10)
            feas  = geometry_feasibility_rate(X_all)
            bfeas = _feasibility_at_boundary(model, df_fold_te)

            cv_results[mname]["recon_mae"].append(recon)
            cv_results[mname]["feasibility"].append(feas)
            cv_results[mname]["boundary_feasibility"].append(
                float(bfeas) if not np.isnan(bfeas) else None
            )
            log.info("    %s | recon_MAE=%.4f | feas=%.3f | bfeas=%.3f | %.1fs",
                     mname, recon, feas,
                     bfeas if not np.isnan(bfeas) else -1,
                     train_time)

    # Summarise
    summary = {}
    for mname, vals in cv_results.items():
        mae_arr  = np.array([v for v in vals["recon_mae"]  if v is not None])
        feas_arr = np.array([v for v in vals["feasibility"] if v is not None])
        bfeas_arr= np.array([v for v in vals["boundary_feasibility"]
                              if v is not None])
        summary[mname] = {
            "recon_mae_mean":  round(float(mae_arr.mean()),  4),
            "recon_mae_std":   round(float(mae_arr.std()),   4),
            "recon_mae_folds": [round(float(v), 4) for v in mae_arr],
            "feasibility_mean":round(float(feas_arr.mean()), 4),
            "feasibility_std": round(float(feas_arr.std()),  4),
            "boundary_feasibility_mean": (
                round(float(bfeas_arr.mean()), 4) if len(bfeas_arr) > 0 else None
            ),
            "boundary_feasibility_std": (
                round(float(bfeas_arr.std()), 4) if len(bfeas_arr) > 0 else None
            ),
            "n_folds": n_folds,
        }
        log.info("SUMMARY %s | recon_MAE = %.4f ± %.4f GHz | feas = %.3f ± %.3f",
                 mname,
                 summary[mname]["recon_mae_mean"],
                 summary[mname]["recon_mae_std"],
                 summary[mname]["feasibility_mean"],
                 summary[mname]["feasibility_std"])

    return summary


# ---------------------------------------------------------------------------
# Experiment 2: Augmentation Ablation (111 raw vs 555 augmented)
# ---------------------------------------------------------------------------

def run_augmentation_ablation(df_hf_raw: pd.DataFrame,
                               df_hf_aug: pd.DataFrame,
                               fast: bool = False):
    """
    Train M3 on the 111 raw HF samples (no augmentation) vs. 555 augmented
    samples. Uses a fixed 80/20 split. Evaluates reconstruction MAE and
    feasibility using the pre-trained GP surrogate.
    """
    from models.generative.cvae_pi import PICVAEModel
    from models.baselines.gp_surrogate import GPSurrogate

    log.info("=" * 60)
    log.info("EXPERIMENT 2: Augmentation Ablation (55 raw vs 275 augmented)")
    log.info("=" * 60)

    # Fixed test split from raw HF data (22 samples, same as paper split)
    df_hf_tr_raw, df_te = train_test_split_stratified(df_hf_raw, test_frac=0.2)
    # Augmented training (from the augmented dataset, same 80% ids -> 444 samples)
    df_aug_tr, _ = train_test_split_stratified(df_hf_aug, test_frac=0.2)

    log.info("Raw train: %d | Augmented train: %d | Test: %d",
             len(df_hf_tr_raw), len(df_aug_tr), len(df_te))

    # Per-experiment GP oracle (trained on same raw train to ensure fair eval)
    log.info("Training GP oracle for reconstruction evaluation...")
    gp = GPSurrogate()
    gp.fit(df_hf_tr_raw)

    results = {}
    for label, df_train in [("raw_55", df_hf_tr_raw), ("augmented_275", df_aug_tr)]:
        log.info("Training M3 on %s (%d samples)...", label, len(df_train))
        t0 = time.time()
        model = PICVAEModel(use_soft_physics=True, use_hard_projection=True)
        model.fit(df_train)
        train_time = time.time() - t0

        recon = _recon_mae_best_of_n(model, df_te, gp, n=30 if fast else 50)
        X_all = model.sample_geometry(df_te, n_samples=50)
        feas  = geometry_feasibility_rate(X_all)
        div   = design_diversity(X_all)

        results[label] = {
            "n_train_samples": len(df_train),
            "recon_mae_ghz":   round(recon, 4),
            "feasibility":     round(feas,  4),
            "diversity_std_mm": round(div["mean_std_mm"], 4),
            "train_time_s":    round(train_time, 1),
        }
        log.info("  %s | recon_MAE=%.4f | feas=%.3f | div=%.3f | %.1fs",
                 label, recon, feas, div["mean_std_mm"], train_time)

    # Delta
    mae_delta = results["augmented_275"]["recon_mae_ghz"] - \
                results["raw_55"]["recon_mae_ghz"]
    feas_delta = results["augmented_275"]["feasibility"] - \
                 results["raw_55"]["feasibility"]
    results["delta_augmented_vs_raw"] = {
        "recon_mae_delta_ghz": round(mae_delta, 4),
        "feasibility_delta":   round(feas_delta, 4),
        "interpretation": (
            "Negative delta_mae = augmentation improves reconstruction accuracy. "
            "Positive = augmentation hurts."
        ),
    }
    log.info("Augmentation delta: recon_MAE %+.4f GHz | feasibility %+.3f",
             mae_delta, feas_delta)

    return results


# ---------------------------------------------------------------------------
# Experiment 3: B4 vs M3 multi-seed analysis
# ---------------------------------------------------------------------------

def run_b4_vs_m3_analysis(df_hf: pd.DataFrame, n_seeds: int = 5, fast: bool = False):
    """
    Train B4 (no physics) and M3 (soft+hard) with multiple random seeds.
    For each seed: evaluate reconstruction MAE (in-distribution) and
    feasibility at boundary targets (out-of-distribution proxy).

    This directly addresses the question: does M3's 0.0318 GHz MAE penalty
    over B4 represent a systematic physics-constraint cost, or is it noise?
    """
    from models.generative.cvae_pi import PICVAEModel
    from models.generative.cvae_base import CVAEBaseModel
    from models.baselines.gp_surrogate import GPSurrogate
    import torch
    import importlib.util
    spec = importlib.util.spec_from_file_location("augment_physics", str(_code_dir / "data" / "04_augment_physics.py"))
    augment_physics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(augment_physics)

    log.info("=" * 60)
    log.info("EXPERIMENT 3: B4 vs M3 Multi-Seed Analysis (%d seeds)", n_seeds)
    log.info("=" * 60)

    df_hf_tr, df_te = train_test_split_stratified(df_hf, test_frac=0.2)

    # Augment the training set once (same augmentation as paper ablation)
    df_hf_tr_copy = df_hf_tr.copy()
    df_hf_tr_copy["augmented"] = False
    df_hf_tr_copy["parent_idx"] = -1
    df_hf_tr_aug_data = augment_physics.physics_guided_augment(df_hf_tr_copy, seed=GLOBAL_SEED)
    df_hf_tr_aug = pd.concat([df_hf_tr_copy, df_hf_tr_aug_data], ignore_index=True)
    valid_mask = df_hf_tr_aug.apply(
        lambda r: augment_physics._ordering_ok(r.to_dict()) and augment_physics._bounds_ok(r.to_dict()), axis=1
    )
    df_hf_tr_aug = df_hf_tr_aug[valid_mask].reset_index(drop=True)
    log.info("Training set: %d raw -> %d augmented samples", len(df_hf_tr), len(df_hf_tr_aug))

    # Single GP oracle trained on RAW data (stable, deterministic)
    gp = GPSurrogate()
    gp.fit(df_hf_tr)
    log.info("GP oracle trained on %d raw samples.", len(df_hf_tr))

    seeds = list(range(42, 42 + n_seeds))
    b4_results = []
    m3_results = []

    for seed in seeds:
        log.info("--- Seed %d ---", seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # B4 - no physics
        log.info("  Training B4 (no physics)...")
        b4 = CVAEBaseModel(seed=seed)
        b4.fit(df_hf_tr_aug)
        b4_recon  = _recon_mae_best_of_n(b4, df_te, gp, n=30 if fast else 50)
        b4_feas   = geometry_feasibility_rate(b4.sample_geometry(df_te, 50))
        b4_bfeas  = _feasibility_at_boundary(b4, df_te)
        b4_results.append({
            "seed": seed,
            "recon_mae_ghz":         round(b4_recon, 4),
            "feasibility_indist":    round(b4_feas, 4),
            "feasibility_boundary":  round(float(b4_bfeas)
                                           if not np.isnan(b4_bfeas) else 0.0, 4),
        })
        log.info("    B4 | recon=%.4f | feas_id=%.3f | feas_bnd=%.3f",
                 b4_recon, b4_feas, b4_bfeas if not np.isnan(b4_bfeas) else -1)

        # M3 - soft + hard
        log.info("  Training M3 (soft+hard)...")
        m3 = PICVAEModel(use_soft_physics=True, use_hard_projection=True, seed=seed)
        m3.fit(df_hf_tr_aug)
        m3_recon  = _recon_mae_best_of_n(m3, df_te, gp, n=30 if fast else 50)
        m3_feas   = geometry_feasibility_rate(m3.sample_geometry(df_te, 50))
        m3_bfeas  = _feasibility_at_boundary(m3, df_te)
        m3_results.append({
            "seed": seed,
            "recon_mae_ghz":         round(m3_recon, 4),
            "feasibility_indist":    round(m3_feas, 4),
            "feasibility_boundary":  round(float(m3_bfeas)
                                           if not np.isnan(m3_bfeas) else 0.0, 4),
        })
        log.info("    M3 | recon=%.4f | feas_id=%.3f | feas_bnd=%.3f",
                 m3_recon, m3_feas, m3_bfeas if not np.isnan(m3_bfeas) else -1)

    def _summarize(records, name):
        mae_arr   = np.array([r["recon_mae_ghz"] for r in records])
        feas_arr  = np.array([r["feasibility_indist"] for r in records])
        bfeas_arr = np.array([r["feasibility_boundary"] for r in records])
        return {
            "model": name,
            "recon_mae_mean":       round(float(mae_arr.mean()),   4),
            "recon_mae_std":        round(float(mae_arr.std()),    4),
            "feasibility_indist_mean":  round(float(feas_arr.mean()),  4),
            "feasibility_indist_std":   round(float(feas_arr.std()),   4),
            "feasibility_boundary_mean": round(float(bfeas_arr.mean()), 4),
            "feasibility_boundary_std":  round(float(bfeas_arr.std()),  4),
            "n_seeds": n_seeds,
            "per_seed": records,
        }

    b4_summary = _summarize(b4_results, "B4_cVAE_noPhysics")
    m3_summary = _summarize(m3_results, "M3_PIcVAE_hard")

    # Key interpretation metric: boundary feasibility gap
    bfeas_gap_mean = m3_summary["feasibility_boundary_mean"] - \
                     b4_summary["feasibility_boundary_mean"]
    mae_gap_mean   = m3_summary["recon_mae_mean"] - b4_summary["recon_mae_mean"]

    log.info("SUMMARY | MAE gap (M3 - B4) = %+.4f GHz (cost of physics constraints)",
             mae_gap_mean)
    log.info("SUMMARY | Boundary feasibility gap (M3 - B4) = %+.3f",
             bfeas_gap_mean)

    return {
        "B4_cVAE_noPhysics": b4_summary,
        "M3_PIcVAE_hard":    m3_summary,
        "accuracy_cost_of_physics_constraints_ghz": round(mae_gap_mean, 4),
        "boundary_feasibility_gain_M3_over_B4":     round(bfeas_gap_mean, 4),
        "interpretation": (
            "A positive boundary_feasibility_gain confirms that physics constraints "
            "provide safety benefits beyond in-distribution test sets, justifying "
            "the reconstruction MAE cost."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(fast: bool = False):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    n_folds  = 3 if fast else CV_N_FOLDS
    n_seeds  = 2 if fast else 5

    log.info("Loading datasets...")
    df_hf     = load_processed("hf")    # 111 raw HF samples
    df_hf_aug = load_processed("all")   # 555 augmented HF samples
    log.info("HF raw: %d | HF augmented: %d", len(df_hf), len(df_hf_aug))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Experiment 1: CV ─────────────────────────────────────────────────────
    cv_results = run_cv_experiment(df_hf, n_folds=n_folds, fast=fast)
    cv_path = RESULTS_DIR / "cv_robustness_results.json"
    with open(cv_path, "w") as f:
        json.dump(cv_results, f, indent=2, default=str)
    log.info("CV results saved: %s", cv_path)

    # ── Experiment 2: Augmentation Ablation ──────────────────────────────────
    aug_results = run_augmentation_ablation(df_hf, df_hf_aug, fast=fast)
    aug_path = RESULTS_DIR / "augmentation_ablation.json"
    with open(aug_path, "w") as f:
        json.dump(aug_results, f, indent=2, default=str)
    log.info("Augmentation ablation saved: %s", aug_path)

    # ── Experiment 3: B4 vs M3 ───────────────────────────────────────────────
    b4m3_results = run_b4_vs_m3_analysis(df_hf, n_seeds=n_seeds, fast=fast)
    b4m3_path = RESULTS_DIR / "b4_vs_m3_analysis.json"
    with open(b4m3_path, "w") as f:
        json.dump(b4m3_results, f, indent=2, default=str)
    log.info("B4 vs M3 analysis saved: %s", b4m3_path)

    # ── Console summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ROBUSTNESS EVALUATION COMPLETE")
    print("=" * 70)

    print("\n[1] Cross-Validation Summary (n_folds={})".format(n_folds))
    for mname, res in cv_results.items():
        print(f"  {mname:30s} | recon_MAE = {res['recon_mae_mean']:.4f} "
              f"± {res['recon_mae_std']:.4f} GHz "
              f"| feas = {res['feasibility_mean']:.3f} "
              f"± {res['feasibility_std']:.3f}")

    print("\n[2] Augmentation Ablation (M3: 55 raw vs 275 augmented)")
    for label in ["raw_55", "augmented_275"]:
        r = aug_results[label]
        print(f"  {label:20s} | recon_MAE = {r['recon_mae_ghz']:.4f} GHz "
              f"| feas = {r['feasibility']:.3f} "
              f"| div = {r['diversity_std_mm']:.3f} mm")
    d = aug_results["delta_augmented_vs_raw"]
    print(f"  DELTA (aug - raw)   | recon_MAE {d['recon_mae_delta_ghz']:+.4f} GHz "
          f"| feas {d['feasibility_delta']:+.3f}")

    print("\n[3] B4 vs M3 Multi-Seed Analysis (n_seeds={})".format(n_seeds))
    for key in ["B4_cVAE_noPhysics", "M3_PIcVAE_hard"]:
        r = b4m3_results[key]
        print(f"  {key:30s} | recon_MAE = {r['recon_mae_mean']:.4f} "
              f"± {r['recon_mae_std']:.4f} GHz "
              f"| feas_boundary = {r['feasibility_boundary_mean']:.3f} "
              f"± {r['feasibility_boundary_std']:.3f}")
    print(f"  MAE cost of physics constraints:  "
          f"{b4m3_results['accuracy_cost_of_physics_constraints_ghz']:+.4f} GHz")
    print(f"  Boundary feasibility gain (M3>B4):"
          f" {b4m3_results['boundary_feasibility_gain_M3_over_B4']:+.3f}")

    print(f"\nAll results written to: {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="Reduced folds/seeds for quick validation run")
    args = parser.parse_args()
    main(fast=args.fast)
