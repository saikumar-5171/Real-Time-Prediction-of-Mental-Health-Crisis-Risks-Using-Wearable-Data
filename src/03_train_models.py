"""
03_train_models.py
Trains 4 classifiers on WESAD features:
  - Logistic Regression (LR)
  - Random Forest (RF)
  - LSTM (PyTorch)
  - Transformer (PyTorch)
Validation: Stratified 5-fold CV + Leave-One-Subject-Out (LOSO)
Saves all models and results to outputs/
"""
import numpy as np
import pandas as pd
import pickle, os, time, json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                              recall_score, confusion_matrix, accuracy_score)
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA_PATH   = "/home/claude/dissertation/data/wesad_features.csv"
MODEL_DIR   = "/home/claude/dissertation/outputs/models"
RESULTS_DIR = "/home/claude/dissertation/outputs"
os.makedirs(MODEL_DIR, exist_ok=True)
np.random.seed(42)
torch.manual_seed(42)

# ─── Load data ────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
FEATURE_COLS = [c for c in df.columns if c not in ['subject','label_raw','label']]
X = df[FEATURE_COLS].values.astype(np.float32)
y = df['label'].values.astype(np.int64)
subjects = df['subject'].values
print(f"Data: {X.shape}, classes: {np.bincount(y)}")

# ─── PyTorch Models ──────────────────────────────────────────────────────────
class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, layers, batch_first=True,
                            dropout=dropout, bidirectional=False)
        self.fc   = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(),
                                   nn.Dropout(0.2), nn.Linear(32, 2))
    def forward(self, x):
        # x: (batch, seq=1, features)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, nhead=4, nlayers=2, dim_ff=128, dropout=0.2):
        super().__init__()
        self.embed = nn.Linear(input_dim, 64)
        enc_layer  = nn.TransformerEncoderLayer(64, nhead, dim_ff, dropout,
                                                 batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, nlayers)
        self.fc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
    def forward(self, x):
        x = self.embed(x)
        x = self.transformer(x)
        return self.fc(x[:, -1, :])

def train_torch(model, X_tr, y_tr, X_val, y_val, epochs=60, lr=1e-3, batch=32):
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.5)
    crit  = nn.CrossEntropyLoss()
    # class weight for imbalance
    w = torch.tensor([1.0, y_tr.shape[0]/max(y_tr.sum(),1)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w)

    # reshape to (N, seq=1, features)
    Xt = torch.tensor(X_tr).unsqueeze(1)
    yt = torch.tensor(y_tr)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch, shuffle=True)

    model.train()
    for ep in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    # eval
    model.eval()
    with torch.no_grad():
        Xv = torch.tensor(X_val).unsqueeze(1)
        logits = model(Xv)
        probs  = torch.softmax(logits, dim=1)[:,1].numpy()
        preds  = logits.argmax(dim=1).numpy()
    return preds, probs

def eval_metrics(y_true, y_pred, y_prob):
    return {
        'accuracy':  float(accuracy_score(y_true, y_pred)),
        'f1':        float(f1_score(y_true, y_pred, zero_division=0)),
        'auc_roc':   float(roc_auc_score(y_true, y_prob)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall':    float(recall_score(y_true, y_pred, zero_division=0)),
        'cm':        confusion_matrix(y_true, y_pred).tolist(),
    }

# ─── Stratified 5-fold CV ─────────────────────────────────────────────────────
print("\n=== Stratified 5-fold Cross-Validation ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models_cv = {
    'Logistic Regression': None,
    'Random Forest': None,
    'LSTM': None,
    'Transformer': None,
}
cv_results = {name: {'accuracy':[],'f1':[],'auc_roc':[],'precision':[],'recall':[],'latency_ms':[]}
              for name in models_cv}
cv_cms = {name: [] for name in models_cv}

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    # ── LR
    lr_clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42)
    lr_clf.fit(X_tr_s, y_tr)
    t0 = time.perf_counter()
    lr_pred = lr_clf.predict(X_val_s)
    lat_lr  = (time.perf_counter()-t0)/len(X_val_s)*1000
    lr_prob  = lr_clf.predict_proba(X_val_s)[:,1]
    m = eval_metrics(y_val, lr_pred, lr_prob)
    for k in cv_results['Logistic Regression']:
        if k != 'latency_ms': cv_results['Logistic Regression'][k].append(m[k])
    cv_results['Logistic Regression']['latency_ms'].append(lat_lr)
    cv_cms['Logistic Regression'].append(m['cm'])

    # ── RF
    rf_clf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                    random_state=42, n_jobs=-1)
    rf_clf.fit(X_tr_s, y_tr)
    t0 = time.perf_counter()
    rf_pred = rf_clf.predict(X_val_s)
    lat_rf  = (time.perf_counter()-t0)/len(X_val_s)*1000
    rf_prob  = rf_clf.predict_proba(X_val_s)[:,1]
    m = eval_metrics(y_val, rf_pred, rf_prob)
    for k in cv_results['Random Forest']:
        if k != 'latency_ms': cv_results['Random Forest'][k].append(m[k])
    cv_results['Random Forest']['latency_ms'].append(lat_rf)
    cv_cms['Random Forest'].append(m['cm'])

    # ── LSTM
    input_dim = X_tr_s.shape[1]
    lstm_model = LSTMClassifier(input_dim)
    t0 = time.perf_counter()
    train_torch(lstm_model, X_tr_s, y_tr, X_val_s, y_val, epochs=60)
    t1 = time.perf_counter()
    lstm_model.eval()
    with torch.no_grad():
        Xv = torch.tensor(X_val_s).unsqueeze(1)
        logits = lstm_model(Xv)
        lstm_prob = torch.softmax(logits,dim=1)[:,1].numpy()
        lstm_pred = logits.argmax(dim=1).numpy()
    lat_lstm = (time.perf_counter()-t1)/len(X_val_s)*1000
    m = eval_metrics(y_val, lstm_pred, lstm_prob)
    for k in cv_results['LSTM']:
        if k != 'latency_ms': cv_results['LSTM'][k].append(m[k])
    cv_results['LSTM']['latency_ms'].append(lat_lstm)
    cv_cms['LSTM'].append(m['cm'])

    # ── Transformer
    trans_model = TransformerClassifier(input_dim)
    t0 = time.perf_counter()
    train_torch(trans_model, X_tr_s, y_tr, X_val_s, y_val, epochs=60)
    t1 = time.perf_counter()
    trans_model.eval()
    with torch.no_grad():
        Xv = torch.tensor(X_val_s).unsqueeze(1)
        logits = trans_model(Xv)
        trans_prob = torch.softmax(logits,dim=1)[:,1].numpy()
        trans_pred = logits.argmax(dim=1).numpy()
    lat_trans = (time.perf_counter()-t1)/len(X_val_s)*1000
    m = eval_metrics(y_val, trans_pred, trans_prob)
    for k in cv_results['Transformer']:
        if k != 'latency_ms': cv_results['Transformer'][k].append(m[k])
    cv_results['Transformer']['latency_ms'].append(lat_trans)
    cv_cms['Transformer'].append(m['cm'])

    print(f"  Fold {fold+1}/5 done")

# Summarise CV results
print("\n--- CV Summary ---")
cv_summary = {}
for name, res in cv_results.items():
    row = {k: {'mean': np.mean(v), 'std': np.std(v)} for k,v in res.items()}
    cv_summary[name] = row
    print(f"  {name}: F1={np.mean(res['f1']):.3f}±{np.std(res['f1']):.3f} "
          f"AUC={np.mean(res['auc_roc']):.3f}±{np.std(res['auc_roc']):.3f} "
          f"lat={np.mean(res['latency_ms']):.3f}ms")

# ─── Train final models on all data + LOSO ────────────────────────────────────
print("\n=== LOSO Validation ===")
unique_subjects = sorted(df['subject'].unique())
loso_results = {name: {'f1':[],'auc_roc':[],'accuracy':[]} for name in models_cv}

for sid in unique_subjects:
    mask_test = subjects == sid
    mask_tr   = ~mask_test
    X_tr, X_val = X[mask_tr], X[mask_test]
    y_tr, y_val = y[mask_tr], y[mask_test]

    scaler = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    lr_clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42)
    lr_clf.fit(X_tr_s, y_tr)
    lr_pred = lr_clf.predict(X_val_s)
    lr_prob = lr_clf.predict_proba(X_val_s)[:,1]
    loso_results['Logistic Regression']['f1'].append(f1_score(y_val,lr_pred,zero_division=0))
    loso_results['Logistic Regression']['auc_roc'].append(roc_auc_score(y_val,lr_prob) if len(np.unique(y_val))>1 else 0.5)
    loso_results['Logistic Regression']['accuracy'].append(accuracy_score(y_val,lr_pred))

    rf_clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_clf.fit(X_tr_s, y_tr)
    rf_pred = rf_clf.predict(X_val_s)
    rf_prob = rf_clf.predict_proba(X_val_s)[:,1]
    loso_results['Random Forest']['f1'].append(f1_score(y_val,rf_pred,zero_division=0))
    loso_results['Random Forest']['auc_roc'].append(roc_auc_score(y_val,rf_prob) if len(np.unique(y_val))>1 else 0.5)
    loso_results['Random Forest']['accuracy'].append(accuracy_score(y_val,rf_pred))

    input_dim = X_tr_s.shape[1]
    lstm_m = LSTMClassifier(input_dim)
    train_torch(lstm_m, X_tr_s, y_tr, X_val_s, y_val, epochs=40)
    lstm_m.eval()
    with torch.no_grad():
        logits = lstm_m(torch.tensor(X_val_s).unsqueeze(1))
        lp = torch.softmax(logits,dim=1)[:,1].numpy()
        lpr = logits.argmax(dim=1).numpy()
    loso_results['LSTM']['f1'].append(f1_score(y_val,lpr,zero_division=0))
    loso_results['LSTM']['auc_roc'].append(roc_auc_score(y_val,lp) if len(np.unique(y_val))>1 else 0.5)
    loso_results['LSTM']['accuracy'].append(accuracy_score(y_val,lpr))

    tr_m = TransformerClassifier(input_dim)
    train_torch(tr_m, X_tr_s, y_tr, X_val_s, y_val, epochs=40)
    tr_m.eval()
    with torch.no_grad():
        logits = tr_m(torch.tensor(X_val_s).unsqueeze(1))
        tp = torch.softmax(logits,dim=1)[:,1].numpy()
        tpr = logits.argmax(dim=1).numpy()
    loso_results['Transformer']['f1'].append(f1_score(y_val,tpr,zero_division=0))
    loso_results['Transformer']['auc_roc'].append(roc_auc_score(y_val,tp) if len(np.unique(y_val))>1 else 0.5)
    loso_results['Transformer']['accuracy'].append(accuracy_score(y_val,tpr))

print("\n--- LOSO Summary ---")
loso_summary = {}
for name, res in loso_results.items():
    loso_summary[name] = {k: {'mean': np.mean(v), 'std': np.std(v)} for k,v in res.items()}
    print(f"  {name}: F1={np.mean(res['f1']):.3f}±{np.std(res['f1']):.3f} "
          f"AUC={np.mean(res['auc_roc']):.3f}±{np.std(res['auc_roc']):.3f}")

# ─── Train & save final models on all data ───────────────────────────────────
print("\n=== Training final models on all data ===")
scaler_final = StandardScaler()
X_all = scaler_final.fit_transform(X)
input_dim = X_all.shape[1]

# LR
lr_final = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42)
lr_final.fit(X_all, y)
with open(os.path.join(MODEL_DIR,'lr_final.pkl'),'wb') as f:
    pickle.dump({'model': lr_final, 'scaler': scaler_final, 'features': FEATURE_COLS}, f)

# RF
rf_final = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
rf_final.fit(X_all, y)
with open(os.path.join(MODEL_DIR,'rf_final.pkl'),'wb') as f:
    pickle.dump({'model': rf_final, 'scaler': scaler_final, 'features': FEATURE_COLS}, f)

# LSTM
lstm_final = LSTMClassifier(input_dim)
train_torch(lstm_final, X_all, y, X_all[:10], y[:10], epochs=80)
torch.save({'model_state': lstm_final.state_dict(), 'input_dim': input_dim,
            'features': FEATURE_COLS},
           os.path.join(MODEL_DIR, 'lstm_final.pt'))

# Transformer
trans_final = TransformerClassifier(input_dim)
train_torch(trans_final, X_all, y, X_all[:10], y[:10], epochs=80)
torch.save({'model_state': trans_final.state_dict(), 'input_dim': input_dim,
            'features': FEATURE_COLS},
           os.path.join(MODEL_DIR, 'transformer_final.pt'))

# RF feature importances
fi = pd.DataFrame({'feature': FEATURE_COLS,
                   'importance': rf_final.feature_importances_}).sort_values('importance', ascending=False)
fi.to_csv(os.path.join(RESULTS_DIR, 'feature_importances.csv'), index=False)

# Save scaler
with open(os.path.join(MODEL_DIR,'scaler_final.pkl'),'wb') as f:
    pickle.dump(scaler_final, f)

# ─── Save all results ────────────────────────────────────────────────────────
results_pkg = {
    'cv_summary': cv_summary,
    'loso_summary': loso_summary,
    'cv_raw': cv_results,
    'loso_raw': loso_results,
    'cv_cms': cv_cms,
    'feature_cols': FEATURE_COLS,
}
with open(os.path.join(RESULTS_DIR,'model_results.pkl'),'wb') as f:
    pickle.dump(results_pkg, f)

# Also save readable CSV
rows = []
for name in models_cv:
    cv_r = cv_results[name]
    loso_r = loso_results[name]
    rows.append({
        'Model': name,
        'CV_Accuracy_mean': np.mean(cv_r['accuracy']),
        'CV_F1_mean':       np.mean(cv_r['f1']),
        'CV_AUC_mean':      np.mean(cv_r['auc_roc']),
        'CV_Precision_mean':np.mean(cv_r['precision']),
        'CV_Recall_mean':   np.mean(cv_r['recall']),
        'CV_Latency_ms':    np.mean(cv_r['latency_ms']),
        'CV_F1_std':        np.std(cv_r['f1']),
        'LOSO_F1_mean':     np.mean(loso_r['f1']),
        'LOSO_AUC_mean':    np.mean(loso_r['auc_roc']),
    })
results_df = pd.DataFrame(rows)
results_df.to_csv(os.path.join(RESULTS_DIR,'benchmark_table.csv'), index=False)
print("\nSaved all models and results.")
print(results_df[['Model','CV_F1_mean','CV_AUC_mean','LOSO_F1_mean','CV_Latency_ms']].to_string(index=False))
