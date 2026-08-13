"""
models.py
Defines, trains and evaluates all four classifiers:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. LSTM (PyTorch)
  4. Transformer (PyTorch)

Supports:
  - Stratified k-fold cross-validation
  - Leave-one-subject-out (LOSO) cross-validation
  - Model serialisation (joblib for sklearn, .pt for PyTorch)
"""

import os
import time
import pickle
import warnings
import logging
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List

# ─── Suppress all warnings ────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
os.environ["PYTHONWARNINGS"] = "ignore"

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics         import (accuracy_score, f1_score, roc_auc_score,
                                     precision_score, recall_score,
                                     confusion_matrix)
from sklearn.pipeline        import Pipeline

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import CV_FOLDS, RANDOM_STATE, MODELS_DIR


# ─── Utility ──────────────────────────────────────────────────────────────────

def _metrics(y_true, y_pred, y_prob=None) -> dict:
    m = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        try:
            m["auc_roc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            m["auc_roc"] = np.nan
    else:
        m["auc_roc"] = np.nan
    m["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return m


def _measure_latency(model_fn, X_sample: np.ndarray, n=200) -> float:
    """Return mean inference time in ms per sample."""
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model_fn(X_sample)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))


# ─── Sklearn baselines ────────────────────────────────────────────────────────

def make_lr_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, C=1.0,
                                      random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def make_rf_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(n_estimators=200, max_depth=None,
                                           n_jobs=-1, random_state=RANDOM_STATE)),
    ])


# ─── PyTorch helpers ──────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensors(X_tr, y_tr, X_val, y_val):
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.long)
    return Xt, yt, Xv, yv


def _train_torch(model: nn.Module, X_tr, y_tr, X_val, y_val,
                 epochs=30, batch_size=64, lr=1e-3,
                 patience=5) -> nn.Module:
    """Train a PyTorch model with early stopping."""
    Xt, yt, Xv, yv = _to_tensors(X_tr, y_tr, X_val, y_val)
    # drop_last=True: avoids any single-sample last-batch edge case in norm layers
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True,
                        drop_last=True)

    opt       = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
    model.to(DEVICE)

    best_val_loss = float("inf")
    best_state    = None
    wait          = 0

    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_out  = model(Xv.to(DEVICE))
            val_loss = criterion(val_out, yv.to(DEVICE)).item()
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model


def _predict_torch(model: nn.Module, X: np.ndarray):
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        logits = model(Xt)
        probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()
    return preds, probs


# ─── LSTM model ───────────────────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    """Bidirectional LSTM for tabular time-step features (treat features as steps)."""
    def __init__(self, input_size: int, hidden_size=64, num_layers=2,
                 dropout=0.3, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                             batch_first=True, dropout=dropout if num_layers > 1 else 0,
                             bidirectional=True)
        # LayerNorm works with any batch size (incl. 1), unlike BatchNorm1d
        self.ln   = nn.LayerNorm(hidden_size * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, features) → reshape to (batch, 1, features) = single time-step
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]          # last time-step
        out = self.ln(out)
        return self.head(out)


# ─── Transformer model ────────────────────────────────────────────────────────

class TransformerClassifier(nn.Module):
    """Lightweight 1-layer Transformer encoder for tabular features."""
    def __init__(self, input_size: int, d_model=64, nhead=4,
                 num_layers=2, dropout=0.1, num_classes=2):
        super().__init__()
        self.embed = nn.Linear(input_size, d_model)
        enc_layer  = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                 dim_feedforward=128,
                                                 dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head    = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)           # (batch, 1, features)
        x = self.embed(x)
        x = self.encoder(x)
        x = x.mean(dim=1)               # global average pooling
        return self.head(x)


# ─── Cross-validation engine ──────────────────────────────────────────────────

def _run_sklearn_cv(pipeline, X, y, groups=None,
                    cv_type="stratified", n_folds=CV_FOLDS):
    """
    Run either stratified k-fold or LOSO CV for sklearn pipelines.
    Returns list of per-fold metric dicts.
    """
    fold_results = []

    if cv_type == "loso" and groups is not None:
        unique_groups = np.unique(groups)
        for g in unique_groups:
            mask_val = groups == g
            mask_tr  = ~mask_val
            if mask_tr.sum() < 10 or mask_val.sum() < 2:
                continue
            pipeline.fit(X[mask_tr], y[mask_tr])
            y_pred = pipeline.predict(X[mask_val])
            y_prob = pipeline.predict_proba(X[mask_val])[:, 1] \
                     if hasattr(pipeline, "predict_proba") else None
            fold_results.append(_metrics(y[mask_val], y_pred, y_prob))
    else:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
        for tr_idx, val_idx in skf.split(X, y):
            pipeline.fit(X[tr_idx], y[tr_idx])
            y_pred = pipeline.predict(X[val_idx])
            y_prob = pipeline.predict_proba(X[val_idx])[:, 1] \
                     if hasattr(pipeline, "predict_proba") else None
            fold_results.append(_metrics(y[val_idx], y_pred, y_prob))

    return fold_results


def _run_torch_cv(ModelClass, model_kwargs, X, y, groups=None,
                  cv_type="stratified", n_folds=CV_FOLDS,
                  train_kwargs=None):
    """Run CV for PyTorch models."""
    if train_kwargs is None:
        train_kwargs = {}
    fold_results = []
    scaler = StandardScaler()

    if cv_type == "loso" and groups is not None:
        unique_groups = np.unique(groups)
        for g in unique_groups:
            mask_val = groups == g
            mask_tr  = ~mask_val
            if mask_tr.sum() < 10 or mask_val.sum() < 2:
                continue
            X_tr = scaler.fit_transform(X[mask_tr])
            X_val = scaler.transform(X[mask_val])
            model = ModelClass(**model_kwargs)
            model = _train_torch(model, X_tr, y[mask_tr], X_val, y[mask_val],
                                  **train_kwargs)
            y_pred, y_prob = _predict_torch(model, X_val)
            fold_results.append(_metrics(y[mask_val], y_pred, y_prob))
    else:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
        for tr_idx, val_idx in skf.split(X, y):
            X_tr  = scaler.fit_transform(X[tr_idx])
            X_val = scaler.transform(X[val_idx])
            model = ModelClass(**model_kwargs)
            model = _train_torch(model, X_tr, y[tr_idx], X_val, y[val_idx],
                                  **train_kwargs)
            y_pred, y_prob = _predict_torch(model, X_val)
            fold_results.append(_metrics(y[val_idx], y_pred, y_prob))

    return fold_results


def _aggregate_folds(fold_results: List[dict]) -> dict:
    """Aggregate per-fold metrics → mean ± std."""
    keys = [k for k in fold_results[0] if k != "confusion_matrix"]
    agg  = {}
    for k in keys:
        vals = [f[k] for f in fold_results if not np.isnan(f.get(k, np.nan))]
        agg[f"{k}_mean"] = float(np.mean(vals)) if vals else np.nan
        agg[f"{k}_std"]  = float(np.std(vals))  if vals else np.nan
    # Sum confusion matrices
    cms = [np.array(f["confusion_matrix"]) for f in fold_results]
    agg["confusion_matrix"] = np.sum(cms, axis=0).tolist()
    agg["n_folds"] = len(fold_results)
    return agg


# ─── Full training run ────────────────────────────────────────────────────────

def train_all_models(X: np.ndarray, y: np.ndarray,
                     groups: np.ndarray = None,
                     cv_type: str = "stratified",
                     dataset_tag: str = "wesad") -> Dict[str, dict]:
    """
    Train all four classifiers with CV and return aggregated results.
    Also saves trained models to MODELS_DIR.

    cv_type: 'stratified' or 'loso'
    dataset_tag: appended to saved model filenames
    """
    input_size = X.shape[1]
    results    = {}

    # ── 1. Logistic Regression ────────────────────────────────────────────
    print(f"\n[Models] Training Logistic Regression ({cv_type} CV) …")
    t0 = time.perf_counter()
    lr_pipe  = make_lr_pipeline()
    lr_folds = _run_sklearn_cv(lr_pipe, X, y, groups, cv_type)
    lr_time  = time.perf_counter() - t0
    # Re-fit on all data and save
    lr_pipe.fit(X, y)
    latency = _measure_latency(lambda x: lr_pipe.predict(x), X[:1])
    joblib.dump(lr_pipe, os.path.join(MODELS_DIR, f"lr_{dataset_tag}.joblib"))
    results["Logistic Regression"] = _aggregate_folds(lr_folds)
    results["Logistic Regression"]["train_time_s"] = lr_time
    results["Logistic Regression"]["latency_ms"]   = latency
    print(f"   F1={results['Logistic Regression']['f1_mean']:.3f}, "
          f"AUC={results['Logistic Regression']['auc_roc_mean']:.3f}, "
          f"Latency={latency:.3f}ms")

    # ── 2. Random Forest ─────────────────────────────────────────────────
    print(f"[Models] Training Random Forest ({cv_type} CV) …")
    t0 = time.perf_counter()
    rf_pipe  = make_rf_pipeline()
    rf_folds = _run_sklearn_cv(rf_pipe, X, y, groups, cv_type)
    rf_time  = time.perf_counter() - t0
    rf_pipe.fit(X, y)
    latency = _measure_latency(lambda x: rf_pipe.predict(x), X[:1])
    joblib.dump(rf_pipe, os.path.join(MODELS_DIR, f"rf_{dataset_tag}.joblib"))
    results["Random Forest"] = _aggregate_folds(rf_folds)
    results["Random Forest"]["train_time_s"] = rf_time
    results["Random Forest"]["latency_ms"]   = latency
    print(f"   F1={results['Random Forest']['f1_mean']:.3f}, "
          f"AUC={results['Random Forest']['auc_roc_mean']:.3f}, "
          f"Latency={latency:.3f}ms")

    # ── 3. LSTM ───────────────────────────────────────────────────────────
    print(f"[Models] Training LSTM ({cv_type} CV) …")
    t0 = time.perf_counter()
    lstm_kwargs = {"input_size": input_size, "hidden_size": 64,
                   "num_layers": 2, "dropout": 0.3}
    lstm_folds  = _run_torch_cv(LSTMClassifier, lstm_kwargs, X, y, groups, cv_type,
                                 train_kwargs={"epochs": 50, "batch_size": 64,
                                               "patience": 7})
    lstm_time = time.perf_counter() - t0
    # Final model on all data
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    lstm_final = LSTMClassifier(**lstm_kwargs)
    lstm_final = _train_torch(lstm_final, X_sc, y, X_sc, y,
                               epochs=50, batch_size=64, patience=7)
    latency = _measure_latency(
        lambda x: _predict_torch(lstm_final, x), X_sc[:1])
    torch.save({"model_state": lstm_final.state_dict(),
                "model_kwargs": lstm_kwargs,
                "scaler": scaler},
               os.path.join(MODELS_DIR, f"lstm_{dataset_tag}.pt"))
    results["LSTM"] = _aggregate_folds(lstm_folds)
    results["LSTM"]["train_time_s"] = lstm_time
    results["LSTM"]["latency_ms"]   = latency
    print(f"   F1={results['LSTM']['f1_mean']:.3f}, "
          f"AUC={results['LSTM']['auc_roc_mean']:.3f}, "
          f"Latency={latency:.3f}ms")

    # ── 4. Transformer ───────────────────────────────────────────────────
    print(f"[Models] Training Transformer ({cv_type} CV) …")
    t0 = time.perf_counter()
    tf_kwargs  = {"input_size": input_size, "d_model": 64, "nhead": 4,
                  "num_layers": 2, "dropout": 0.1}
    tf_folds   = _run_torch_cv(TransformerClassifier, tf_kwargs, X, y, groups, cv_type,
                                 train_kwargs={"epochs": 50, "batch_size": 64,
                                               "patience": 7})
    tf_time = time.perf_counter() - t0
    tf_final = TransformerClassifier(**tf_kwargs)
    tf_final = _train_torch(tf_final, X_sc, y, X_sc, y,
                             epochs=50, batch_size=64, patience=7)
    latency = _measure_latency(
        lambda x: _predict_torch(tf_final, x), X_sc[:1])
    torch.save({"model_state": tf_final.state_dict(),
                "model_kwargs": tf_kwargs,
                "scaler": scaler},
               os.path.join(MODELS_DIR, f"transformer_{dataset_tag}.pt"))
    results["Transformer"] = _aggregate_folds(tf_folds)
    results["Transformer"]["train_time_s"] = tf_time
    results["Transformer"]["latency_ms"]   = latency
    print(f"   F1={results['Transformer']['f1_mean']:.3f}, "
          f"AUC={results['Transformer']['auc_roc_mean']:.3f}, "
          f"Latency={latency:.3f}ms")

    return results


# ─── Personalisation experiment ───────────────────────────────────────────────

def personalisation_experiment(X: np.ndarray, y: np.ndarray,
                                 groups: np.ndarray) -> pd.DataFrame:
    """
    Compare population-level vs. personalised models using LOSO CV.
    Returns a DataFrame with per-subject metrics for both settings.
    """
    from sklearn.metrics import f1_score as _f1, roc_auc_score as _auc

    scaler_pop = StandardScaler()
    X_sc       = scaler_pop.fit_transform(X)

    rows = []
    unique_subjects = np.unique(groups)

    for subj in unique_subjects:
        mask_val = groups == subj
        mask_tr  = ~mask_val
        if mask_tr.sum() < 10 or mask_val.sum() < 2:
            continue

        # ── Population model (trained on all others) ─────────────────────
        scaler_p = StandardScaler()
        Xp_tr    = scaler_p.fit_transform(X[mask_tr])
        Xp_val   = scaler_p.transform(X[mask_val])
        rf_pop   = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE,
                                          n_jobs=-1)
        rf_pop.fit(Xp_tr, y[mask_tr])
        pred_pop = rf_pop.predict(Xp_val)
        prob_pop = rf_pop.predict_proba(Xp_val)[:, 1]

        # ── Personalised model (fine-tuned on subject's first half) ───────
        n_half = max(2, mask_val.sum() // 2)
        subj_idx = np.where(mask_val)[0]
        personal_tr_idx  = subj_idx[:n_half]
        personal_val_idx = subj_idx[n_half:]

        if len(personal_val_idx) < 2:
            personal_val_idx = subj_idx  # use all if too few

        scaler_ps  = StandardScaler()
        # Combine other-subject train + this subject's first half
        X_combined = np.vstack([X[mask_tr], X[personal_tr_idx]])
        y_combined = np.concatenate([y[mask_tr], y[personal_tr_idx]])
        Xps_tr     = scaler_ps.fit_transform(X_combined)
        Xps_val    = scaler_ps.transform(X[personal_val_idx])

        rf_pers = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE,
                                         n_jobs=-1)
        rf_pers.fit(Xps_tr, y_combined)
        pred_pers = rf_pers.predict(Xps_val)
        prob_pers = rf_pers.predict_proba(Xps_val)[:, 1]

        y_val_pop  = y[mask_val]
        y_val_pers = y[personal_val_idx]

        def safe_auc(yt, yp):
            try:
                if len(np.unique(yt)) < 2:
                    return np.nan
                return float(_auc(yt, yp))
            except Exception:
                return np.nan

        rows.append({
            "subject":       subj,
            "pop_f1":        float(_f1(y_val_pop,  pred_pop,  zero_division=0)),
            "pop_auc":       safe_auc(y_val_pop,  prob_pop),
            "pers_f1":       float(_f1(y_val_pers, pred_pers, zero_division=0)),
            "pers_auc":      safe_auc(y_val_pers, prob_pers),
            "n_val_samples": int(mask_val.sum()),
        })

    df = pd.DataFrame(rows)
    df["f1_improvement"] = df["pers_f1"] - df["pop_f1"]
    return df
