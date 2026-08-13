"""
tests/test_models.py
Unit tests for model training and evaluation functions.
Uses synthetic data.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
import numpy as np
import torch

from models import (
    _metrics, make_lr_pipeline, make_rf_pipeline,
    LSTMClassifier, TransformerClassifier,
    _train_torch, _predict_torch,
    _run_sklearn_cv, _aggregate_folds,
    personalisation_experiment, DEVICE,
)

RNG = np.random.RandomState(42)


def _synthetic_dataset(n=300, p=20, seed=42):
    """Binary classification dataset."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    y = (X[:, 0] + rng.randn(n) * 0.5 > 0).astype(int)
    return X, y


def _synthetic_groups(n=300, n_subjects=10):
    return np.repeat(np.arange(n_subjects), n // n_subjects)[:n]


# ─── _metrics ─────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_perfect_predictions(self):
        y = np.array([0, 0, 1, 1, 1])
        m = _metrics(y, y)
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["f1"]       == pytest.approx(1.0)

    def test_all_wrong(self):
        y    = np.array([0, 0, 1, 1])
        pred = np.array([1, 1, 0, 0])
        m = _metrics(y, pred)
        assert m["accuracy"] == pytest.approx(0.0)

    def test_with_probs(self):
        y    = np.array([0, 1, 0, 1])
        pred = np.array([0, 1, 0, 1])
        prob = np.array([0.1, 0.9, 0.2, 0.8])
        m = _metrics(y, pred, prob)
        assert "auc_roc" in m
        assert m["auc_roc"] > 0.9

    def test_confusion_matrix_shape(self):
        y = np.array([0, 0, 1, 1])
        m = _metrics(y, y)
        cm = np.array(m["confusion_matrix"])
        assert cm.shape == (2, 2)


# ─── sklearn pipelines ────────────────────────────────────────────────────────

class TestSklearnPipelines:
    def test_lr_pipeline_fit_predict(self):
        X, y = _synthetic_dataset()
        pipe = make_lr_pipeline()
        pipe.fit(X, y)
        pred = pipe.predict(X)
        assert len(pred) == len(y)
        assert set(np.unique(pred)).issubset({0, 1})

    def test_rf_pipeline_fit_predict(self):
        X, y = _synthetic_dataset()
        pipe = make_rf_pipeline()
        pipe.fit(X, y)
        pred = pipe.predict(X)
        assert len(pred) == len(y)

    def test_rf_predict_proba(self):
        X, y = _synthetic_dataset()
        pipe = make_rf_pipeline()
        pipe.fit(X, y)
        proba = pipe.predict_proba(X)
        assert proba.shape == (len(y), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)


# ─── Cross-validation ─────────────────────────────────────────────────────────

class TestCrossValidation:
    def test_stratified_kfold_returns_correct_folds(self):
        X, y = _synthetic_dataset(n=200)
        pipe = make_lr_pipeline()
        folds = _run_sklearn_cv(pipe, X, y, cv_type="stratified", n_folds=3)
        assert len(folds) == 3

    def test_loso_cv_runs(self):
        X, y = _synthetic_dataset(n=200)
        groups = _synthetic_groups(n=200, n_subjects=5)
        pipe = make_lr_pipeline()
        folds = _run_sklearn_cv(pipe, X, y, groups, cv_type="loso")
        assert len(folds) == 5

    def test_aggregate_folds(self):
        folds = [{"f1": 0.7, "accuracy": 0.8, "auc_roc": 0.85,
                  "precision": 0.75, "recall": 0.65,
                  "confusion_matrix": [[40, 10], [5, 45]]}] * 3
        agg = _aggregate_folds(folds)
        assert agg["f1_mean"] == pytest.approx(0.7)
        assert agg["n_folds"] == 3


# ─── PyTorch models ───────────────────────────────────────────────────────────

class TestLSTMClassifier:
    def test_forward_pass(self):
        model = LSTMClassifier(input_size=20, hidden_size=32)
        x = torch.randn(8, 20)
        out = model(x)
        assert out.shape == (8, 2)

    def test_output_is_logits(self):
        model = LSTMClassifier(input_size=10)
        x = torch.randn(4, 10)
        out = model(x)
        # Logits can be any value; after softmax should sum to 1
        probs = torch.softmax(out, dim=1)
        assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)


class TestTransformerClassifier:
    def test_forward_pass(self):
        model = TransformerClassifier(input_size=20, d_model=32, nhead=4)
        x = torch.randn(8, 20)
        out = model(x)
        assert out.shape == (8, 2)

    def test_different_batch_sizes(self):
        model = TransformerClassifier(input_size=15, d_model=32, nhead=4)
        for bs in [1, 4, 16]:
            x   = torch.randn(bs, 15)
            out = model(x)
            assert out.shape == (bs, 2)


class TestTorchTraining:
    def test_train_and_predict(self):
        X, y = _synthetic_dataset(n=200, p=15)
        from sklearn.preprocessing import StandardScaler
        sc   = StandardScaler()
        X_sc = sc.fit_transform(X)
        model = LSTMClassifier(input_size=15, hidden_size=32, num_layers=1)
        model = _train_torch(model, X_sc[:160], y[:160],
                              X_sc[160:], y[160:],
                              epochs=5, batch_size=32, patience=3)
        preds, probs = _predict_torch(model, X_sc[160:])
        assert len(preds) == 40
        assert np.all((probs >= 0) & (probs <= 1))


# ─── Personalisation ──────────────────────────────────────────────────────────

class TestPersonalisation:
    def test_output_dataframe(self):
        X, y = _synthetic_dataset(n=300, p=10)
        groups = _synthetic_groups(n=300, n_subjects=10)
        df = personalisation_experiment(X, y, groups)
        assert "pop_f1"        in df.columns
        assert "pers_f1"       in df.columns
        assert "f1_improvement" in df.columns

    def test_no_exception_with_small_groups(self):
        X, y = _synthetic_dataset(n=100, p=10)
        groups = np.repeat(np.arange(5), 20)
        df = personalisation_experiment(X, y, groups)
        assert isinstance(df, object)
