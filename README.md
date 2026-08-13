# Real-Time Prediction of Mental Health Crisis Risks Using Wearable Data

**Coventry University | Module 7005SCN | Student: Saikumar Kammari (16490996)**  
**Supervisor: Syed Naqvi | Ethics Reference: P194771**

---

## Project Overview

This project investigates whether physiological and behavioural signals from consumer-grade wearables can predict imminent mental health crisis episodes. It addresses four research questions:

| RQ | Focus | Dataset | Method |
|----|-------|---------|--------|
| RQ1 | Which wearable features best predict crisis within 4–24 hrs? | WESAD | Feature importance, signal distributions |
| RQ2 | How do LSTM/Transformer compare to RF/LR in accuracy & edge latency? | WESAD | 5-fold stratified CV + LOSO |
| RQ3 | Do personalised models outperform population-level models? | WESAD + StudentLife | LOSO + leave-half personalisation |
| RQ4 | What demographic biases exist in model performance? | StudentLife | Equalised Odds difference |

---

## Datasets

| Dataset | Source | Role |
|---------|--------|------|
| **WESAD** | University of Siegen | Multimodal stress detection (ECG, EDA, BVP, RESP, ACC) — RQ1, RQ2 |
| **StudentLife / CES** | Dartmouth College | Longitudinal depression (PHQ-9, sensing, EMA) — RQ3, RQ4 |

Place datasets at:
```
/media/mypc/Projects/SAIKUMAR_DISSERTATION/Code/Datasets/
├── WESAD/
│   ├── S2/S2.pkl
│   ├── S3/S3.pkl
│   └── …  (S2–S17, skip S1 and S12)
└── dataset_rds/
    ├── EMA/Sleep.Rds, Stress.Rds, Mood.Rds …
    ├── sensing/activity.Rds, bluetooth.Rds …
    └── survey/PHQ-9.Rds
```

> **Note:** The path is configurable in `src/config.py → DATASET_ROOT`.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/sai-dissertation.git
cd sai-dissertation

# Create virtual environment (recommended)
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

### Full run (both datasets)
```bash
cd src
python run_pipeline.py
```

### WESAD only (RQ1 + RQ2)
```bash
python run_pipeline.py --wesad-only
```

### StudentLife only (RQ3 + RQ4)
```bash
python run_pipeline.py --studentlife-only
```

### Debug mode (3 subjects, fast)
```bash
python run_pipeline.py --wesad-only --debug
```

### Force re-extraction (skip cache)
```bash
python run_pipeline.py --skip-cache
```

---

## Output Structure

```
outputs/
├── figures/                         # All PNG visualisations
│   ├── feature_importance_wesad.png
│   ├── signal_distributions_wesad.png
│   ├── correlation_heatmap_wesad.png
│   ├── class_distribution_wesad.png
│   ├── pca_scatter_wesad.png
│   ├── model_comparison_bar_wesad.png
│   ├── latency_comparison_wesad.png
│   ├── radar_chart_wesad.png
│   ├── confusion_matrices_wesad.png
│   ├── cm_logistic_regression_wesad.png
│   ├── cm_random_forest_wesad.png
│   ├── cm_lstm_wesad.png
│   ├── cm_transformer_wesad.png
│   ├── roc_curves_wesad.png
│   ├── personalisation_wesad.png
│   ├── sample_efficiency_wesad.png
│   ├── phq9_distribution_studentlife.png
│   ├── weekly_phq9_trends_studentlife.png
│   ├── fairness_subgroups_studentlife.png
│   └── summary_results_table.png
│
├── models/                          # Saved trained models
│   ├── lr_wesad_kfold.joblib
│   ├── rf_wesad_kfold.joblib
│   ├── lstm_wesad_kfold.pt
│   ├── transformer_wesad_kfold.pt
│   ├── lr_studentlife.joblib
│   └── …
│
├── reports/                         # JSON + CSV result summaries
│   ├── results_summary.json
│   ├── results_summary.csv
│   ├── wesad_loso_results.json
│   ├── personalisation_results.csv
│   └── fairness_results.csv
│
├── wesad_features.parquet           # Cached feature extraction
└── studentlife_features.parquet
```

---

## Source Code

| File | Purpose |
|------|---------|
| `src/config.py` | Dataset paths, hyperparameters, output dirs |
| `src/wesad_loader.py` | WESAD pkl loading + HRV/EDA/RESP feature extraction |
| `src/studentlife_loader.py` | StudentLife Rds loading + weekly behavioural features |
| `src/models.py` | LR, RF, LSTM, Transformer definitions + CV training |
| `src/visualisations.py` | All PNG figure generation |
| `src/run_pipeline.py` | Master orchestration script |

---

## Testing & CI

```bash
# Unit tests (no datasets needed)
pytest tests/ -v

# Smoke test (full pipeline, synthetic data, no datasets needed)
python tests/smoke_test.py

# With coverage
pytest tests/ --cov=src --cov-report=html
```

CI runs automatically on push via `.github/workflows/ci.yml`:
1. **Lint** — flake8 + black
2. **Unit tests** — 32 tests covering features, models, CV, personalisation
3. **Integration** — smoke test with synthetic data

---

## Models

### Architectures
| Model | Type | Rationale |
|-------|------|-----------|
| Logistic Regression | Sklearn Pipeline | Interpretable linear baseline |
| Random Forest | Sklearn Pipeline | Ensemble, handles non-linearity |
| LSTM | Bidirectional 2-layer PyTorch | Long-range temporal dependencies |
| Transformer | 2-layer encoder PyTorch | State-of-the-art time-series |

### Evaluation
- **Stratified 5-Fold CV** — primary comparison (RQ2)
- **LOSO CV** — subject-independent generalisation
- **Metrics:** F1, AUC-ROC, Accuracy, Precision, Recall, Inference Latency
- **Fairness:** Equalised Odds difference across demographic subgroups

---

## Legal & Ethical

- Ethics approved: **P194771** (13 Jun 2026, Low Risk)
- Both datasets are publicly available under open/credentialed licences
- No primary data collection; no human participant involvement
- All data anonymised; no re-identification risk

---

## References

- Schmidt et al. (2018). WESAD. *ICMI 2018*.
- Kroenke et al. (2001). PHQ-9. *JGIM*.
- Hochreiter & Schmidhuber (1997). LSTM. *Neural Computation*.
- Zerveas et al. (2021). Transformer for time-series. *KDD 2021*.
- Mohr et al. (2017). Personal sensing. *ARCP*.

---

*CW2 submission deadline: 17 August 2026*
