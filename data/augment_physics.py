"""
augment_physics.py -- Importable shim for the physics-guided augmentation module.

This module re-exports physics_guided_augment from 04_augment_physics.py so that
other modules (e.g. ablation_runner.py, cross-validation scripts) can import it
cleanly:

    from data.augment_physics import physics_guided_augment

CRITICAL USAGE NOTE (Reviewer response — Comment 1):
  Always call physics_guided_augment on the TRAINING FOLD ONLY.
  Augmenting before splitting causes data leakage: augmented children of
  test-set parents can appear in training, producing optimistically biased
  MAE estimates (inflate accuracy by removing the distributional gap between
  train and test).

  Correct protocol:
    df_hf_tr, df_hf_te = split(df_hf, test_frac=0.2)   # 44 / 11
    df_aug_synthetic   = physics_guided_augment(df_hf_tr) # ~176 synthetic
    df_aug_tr          = concat([df_hf_tr, df_aug_synthetic])   # ~220 total
"""

import importlib.util
from pathlib import Path

# Dynamically load the numerically-prefixed module file
_this_dir = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "augment_physics_impl",
    _this_dir / "04_augment_physics.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Re-export the public API
physics_guided_augment = _mod.physics_guided_augment
augment_record         = _mod.augment_record

__all__ = ["physics_guided_augment", "augment_record"]
