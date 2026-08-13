"""
config.py — Central configuration for the dissertation pipeline.
Adjust DATASET_ROOT to point to your local dataset directory.
"""

import os

# ─── Dataset paths ────────────────────────────────────────────────────────────
DATASET_ROOT = "/media/mypc/Projects/SAIKUMAR_DISSERTATION/Code/Datasets"

WESAD_ROOT   = os.path.join(DATASET_ROOT, "WESAD")
STUDENTLIFE_ROOT = os.path.join(DATASET_ROOT, "dataset_rds")   # StudentLife / CES

# ─── Output paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT  = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR  = os.path.join(OUTPUT_ROOT, "figures")
MODELS_DIR   = os.path.join(OUTPUT_ROOT, "models")
REPORTS_DIR  = os.path.join(OUTPUT_ROOT, "reports")

for _d in [FIGURES_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ─── WESAD subjects ───────────────────────────────────────────────────────────
WESAD_SUBJECTS = ["S2","S3","S4","S5","S6","S7","S8","S9","S10",
                  "S11","S13","S14","S15","S16","S17"]

# Condition labels in WESAD pkl: 0=not defined, 1=baseline, 2=stress, 3=amusement, 4=meditation
WESAD_LABEL_MAP = {1: 0, 2: 1, 3: 0, 4: 0}   # binary: stress vs non-stress

# ─── Feature engineering ─────────────────────────────────────────────────────
WINDOW_SIZE_SEC  = 60      # sliding window in seconds
STEP_SIZE_SEC    = 30      # step/overlap in seconds
CHEST_FS         = 700     # Hz — chest sensor (ECG, EDA, respiration, EMG, Temp, ACC)
WRIST_FS_BVP     = 64      # Hz — E4 BVP
WRIST_FS_EDA     = 4       # Hz — E4 EDA
WRIST_FS_TEMP    = 4       # Hz — E4 TEMP
WRIST_FS_ACC     = 32      # Hz — E4 ACC

# ─── ML settings ─────────────────────────────────────────────────────────────
CV_FOLDS         = 5
RANDOM_STATE     = 42
TEST_SIZE        = 0.2

# ─── StudentLife / CES PHQ-9 threshold ───────────────────────────────────────
# PHQ-9 >= 10 → moderate-to-severe depression (binary label)
PHQ9_THRESHOLD   = 10

# ─── Plot style ───────────────────────────────────────────────────────────────
PLOT_DPI         = 150
PLOT_STYLE       = "seaborn-v0_8-whitegrid"
FIGURE_SIZE      = (10, 6)
