"""
smoke_test.py
End-to-end smoke test using 100% synthetic data.
Verifies the full pipeline runs without errors and produces outputs.
Designed for CI — no real datasets required.
"""

import sys
import os
import tempfile
import numpy as np
import pandas as pd

# ── Path setup ────────────────────────────────────────────────────────────────
TEST_DIR  = os.path.dirname(os.path.abspath(__file__))
SRC_DIR   = os.path.join(TEST_DIR, "../src")
sys.path.insert(0, SRC_DIR)

# Override config paths to use temp dirs
import config as cfg
_tmpdir = tempfile.mkdtemp()
cfg.FIGURES_DIR = os.path.join(_tmpdir, "figures")
cfg.MODELS_DIR  = os.path.join(_tmpdir, "models")
cfg.REPORTS_DIR = os.path.join(_tmpdir, "reports")
cfg.OUTPUT_ROOT = _tmpdir
for d in [cfg.FIGURES_DIR, cfg.MODELS_DIR, cfg.REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

from models import (
    train_all_models, personalisation_experiment,
    _aggregate_folds, _metrics,
)
from visualisations import (
    plot_model_comparison_bar, plot_all_confusion_matrices,
    plot_latency_comparison, plot_radar_chart,
    plot_signal_distributions, plot_class_distribution,
    plot_correlation_heatmap, plot_personalisation_results,
    plot_pca_scatter, plot_summary_results_table,
    plot_roc_curves,
)
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from models import make_lr_pipeline, make_rf_pipeline


# ── Synthetic WESAD-like data ────────────────────────────────────────────────

N_SUBJECTS = 8
N_WINDOWS  = 40      # windows per subject
N_FEATURES = 22

RNG = np.random.RandomState(99)

# Features
X_all = RNG.randn(N_SUBJECTS * N_WINDOWS, N_FEATURES)
# Labels: slightly separable
y_all = ((X_all[:, 0] + X_all[:, 2] * 0.5 + RNG.randn(len(X_all)) * 0.8) > 0).astype(int)
groups_all = np.repeat(np.arange(N_SUBJECTS), N_WINDOWS)

FEATURE_NAMES = [f"feat_{i:02d}" for i in range(N_FEATURES)]

# Build synthetic DataFrame
df_synthetic = pd.DataFrame(X_all, columns=FEATURE_NAMES)
df_synthetic["label"]   = y_all
df_synthetic["subject"] = [f"S{g+1}" for g in groups_all]


# ── Run tests ─────────────────────────────────────────────────────────────────

def test_train_all_models():
    print("  → train_all_models (stratified, synthetic data) …")
    results = train_all_models(X_all, y_all, groups_all,
                                cv_type="stratified",
                                dataset_tag="smoke")
    assert len(results) == 4
    for name, r in results.items():
        assert "f1_mean"      in r, f"Missing f1_mean in {name}"
        assert "auc_roc_mean" in r, f"Missing auc_roc_mean in {name}"
        assert "latency_ms"   in r, f"Missing latency_ms in {name}"
    print("    ✓ PASS")
    return results


def test_visualisations(results: dict):
    print("  → Generating visualisation PNGs …")
    plot_model_comparison_bar(results, "smoke")
    plot_all_confusion_matrices(results, "smoke")
    plot_latency_comparison(results, "smoke")
    plot_radar_chart(results, "smoke")
    plot_class_distribution(df_synthetic, "smoke")
    plot_correlation_heatmap(df_synthetic, "smoke")
    plot_signal_distributions(df_synthetic, "smoke")
    plot_pca_scatter(X_all, y_all, "smoke")

    # Check at least some PNGs were created
    pngs = [f for f in os.listdir(cfg.FIGURES_DIR) if f.endswith(".png")]
    assert len(pngs) >= 5, f"Expected ≥5 PNGs, got {len(pngs)}"
    print(f"    ✓ PASS — {len(pngs)} figures saved")


def test_roc_curves(results: dict):
    print("  → ROC curves …")
    roc_data = {}
    for name, pipe in [("Logistic Regression", make_lr_pipeline()),
                       ("Random Forest",       make_rf_pipeline())]:
        skf   = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        probs = cross_val_predict(pipe, X_all, y_all, cv=skf, method="predict_proba")[:, 1]
        fpr, tpr, _ = roc_curve(y_all, probs)
        from sklearn.metrics import auc as sk_auc
        roc_data[name] = (fpr, tpr, sk_auc(fpr, tpr))
    plot_roc_curves(roc_data, "smoke")
    print("    ✓ PASS")


def test_personalisation():
    print("  → personalisation_experiment …")
    pers_df = personalisation_experiment(X_all, y_all, groups_all)
    assert "pop_f1"        in pers_df.columns
    assert "pers_f1"       in pers_df.columns
    assert "f1_improvement" in pers_df.columns
    plot_personalisation_results(pers_df, "smoke")
    print(f"    ✓ PASS — {len(pers_df)} subjects evaluated")


def test_models_saved():
    print("  → Checking saved models …")
    model_files = os.listdir(cfg.MODELS_DIR)
    assert len(model_files) >= 2, f"Expected model files, got {model_files}"
    print(f"    ✓ PASS — {len(model_files)} model files saved")


def test_summary_table(results):
    print("  → Summary results table …")
    df = plot_summary_results_table(results)
    assert len(df) == 4
    print("    ✓ PASS")


def main():
    print("\n" + "=" * 60)
    print("  SMOKE TEST — Full Pipeline (Synthetic Data)")
    print("=" * 60)

    results = test_train_all_models()
    test_visualisations(results)
    test_roc_curves(results)
    test_personalisation()
    test_models_saved()
    test_summary_table(results)

    print("\n" + "=" * 60)
    print("  ALL SMOKE TESTS PASSED ✓")
    print(f"  Outputs saved to: {_tmpdir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
