"""
wesad_loader.py
Loads WESAD .pkl files and extracts time-domain / frequency-domain features
from ECG (HRV), EDA, respiration, BVP, and accelerometer signals.
"""

import os
import pickle
import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis
from config import (WESAD_ROOT, WESAD_SUBJECTS, WESAD_LABEL_MAP,
                    WINDOW_SIZE_SEC, STEP_SIZE_SEC,
                    CHEST_FS, WRIST_FS_BVP, WRIST_FS_EDA)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _load_pkl(subject_id: str) -> dict:
    pkl_path = os.path.join(WESAD_ROOT, subject_id, f"{subject_id}.pkl")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    return data


def _sliding_windows(arr: np.ndarray, fs: int,
                     win_sec: int = WINDOW_SIZE_SEC,
                     step_sec: int = STEP_SIZE_SEC):
    """Yield (start_sample, end_sample) index pairs."""
    win_samples  = win_sec  * fs
    step_samples = step_sec * fs
    n = len(arr)
    start = 0
    while start + win_samples <= n:
        yield start, start + win_samples
        start += step_samples


# ─── Per-window feature extractors ────────────────────────────────────────────

def _hrv_features(ecg_window: np.ndarray, fs: int) -> dict:
    """Time-domain and frequency-domain HRV from ECG."""
    feats = {}
    try:
        _, info = nk.ecg_process(ecg_window, sampling_rate=fs)
        rpeaks = info["ECG_R_Peaks"]
        if len(rpeaks) < 4:
            raise ValueError("Too few R-peaks")
        rr = np.diff(rpeaks) / fs * 1000  # ms
        feats["hrv_rmssd"]  = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
        feats["hrv_sdnn"]   = float(np.std(rr))
        feats["hrv_pnn50"]  = float(np.sum(np.abs(np.diff(rr)) > 50) / len(rr))
        feats["hrv_mean_rr"] = float(np.mean(rr))
        # LF/HF ratio via Welch PSD on RR intervals interpolated to 4 Hz
        rr_interp_fs = 4
        t_rr = np.cumsum(rr) / 1000
        t_uniform = np.arange(t_rr[0], t_rr[-1], 1 / rr_interp_fs)
        rr_uniform = np.interp(t_uniform, t_rr, rr)
        freqs, psd = sp_signal.welch(rr_uniform, fs=rr_interp_fs, nperseg=min(256, len(rr_uniform)))
        lf = np.trapz(psd[(freqs >= 0.04) & (freqs < 0.15)],
                      freqs[(freqs >= 0.04) & (freqs < 0.15)])
        hf = np.trapz(psd[(freqs >= 0.15) & (freqs < 0.40)],
                      freqs[(freqs >= 0.15) & (freqs < 0.40)])
        feats["hrv_lf"]     = float(lf)
        feats["hrv_hf"]     = float(hf)
        feats["hrv_lf_hf"]  = float(lf / (hf + 1e-9))
    except Exception:
        for k in ["hrv_rmssd","hrv_sdnn","hrv_pnn50","hrv_mean_rr",
                  "hrv_lf","hrv_hf","hrv_lf_hf"]:
            feats[k] = np.nan
    return feats


def _eda_features(eda_window: np.ndarray, fs: int) -> dict:
    """Tonic (SCL) and phasic (SCR) EDA features."""
    feats = {}
    try:
        eda_signals, _ = nk.eda_process(eda_window, sampling_rate=fs)
        tonic  = eda_signals["EDA_Tonic"].values
        phasic = eda_signals["EDA_Phasic"].values
        feats["eda_tonic_mean"]  = float(np.mean(tonic))
        feats["eda_tonic_std"]   = float(np.std(tonic))
        feats["eda_phasic_mean"] = float(np.mean(phasic))
        feats["eda_phasic_max"]  = float(np.max(phasic))
        feats["eda_phasic_peaks"]= float(np.sum(np.diff((phasic > 0.02).astype(int)) == 1))
        feats["eda_mean"]        = float(np.mean(eda_window))
        feats["eda_std"]         = float(np.std(eda_window))
    except Exception:
        for k in ["eda_tonic_mean","eda_tonic_std","eda_phasic_mean",
                  "eda_phasic_max","eda_phasic_peaks","eda_mean","eda_std"]:
            feats[k] = np.nan
    return feats


def _resp_features(resp_window: np.ndarray, fs: int) -> dict:
    """Respiration rate and variability."""
    feats = {}
    try:
        rsp_signals, _ = nk.rsp_process(resp_window, sampling_rate=fs)
        rate = rsp_signals["RSP_Rate"].dropna().values
        feats["resp_rate_mean"] = float(np.mean(rate))
        feats["resp_rate_std"]  = float(np.std(rate))
        amp   = rsp_signals["RSP_Amplitude"].dropna().values
        feats["resp_amp_mean"]  = float(np.mean(amp)) if len(amp) > 0 else np.nan
    except Exception:
        feats["resp_rate_mean"] = np.nan
        feats["resp_rate_std"]  = np.nan
        feats["resp_amp_mean"]  = np.nan
    return feats


def _acc_features(acc_window: np.ndarray) -> dict:
    """Activity magnitude statistics from 3-axis accelerometer."""
    mag = np.sqrt(np.sum(acc_window ** 2, axis=1))
    return {
        "acc_mean": float(np.mean(mag)),
        "acc_std":  float(np.std(mag)),
        "acc_max":  float(np.max(mag)),
        "acc_skew": float(skew(mag)),
        "acc_kurt": float(kurtosis(mag)),
    }


def _stat_features(arr: np.ndarray, prefix: str) -> dict:
    """Generic statistical features for any 1-D signal."""
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std":  float(np.std(arr)),
        f"{prefix}_min":  float(np.min(arr)),
        f"{prefix}_max":  float(np.max(arr)),
        f"{prefix}_skew": float(skew(arr)),
        f"{prefix}_kurt": float(kurtosis(arr)),
    }


# ─── Subject-level extraction ─────────────────────────────────────────────────

def extract_features_for_subject(subject_id: str) -> pd.DataFrame:
    """Load one subject's pkl and return a windowed feature DataFrame."""
    data = _load_pkl(subject_id)
    chest  = data["signal"]["chest"]
    labels = data["label"].flatten()

    ecg  = chest["ECG"].flatten()
    eda_c= chest["EDA"].flatten()
    resp = chest["Resp"].flatten()
    acc_c= chest["ACC"]          # shape (N,3)
    temp = chest["Temp"].flatten()

    rows = []
    fs = CHEST_FS

    for s, e in _sliding_windows(ecg, fs):
        # majority label in window
        win_labels = labels[s:e]
        valid = [WESAD_LABEL_MAP[l] for l in win_labels if l in WESAD_LABEL_MAP]
        if not valid:
            continue
        majority_label = int(np.bincount(valid).argmax())

        feats = {"subject": subject_id, "label": majority_label}
        feats.update(_hrv_features(ecg[s:e], fs))
        feats.update(_eda_features(eda_c[s:e], fs))
        feats.update(_resp_features(resp[s:e], fs))
        feats.update(_acc_features(acc_c[s:e]))
        feats.update(_stat_features(temp[s:e], "temp"))
        rows.append(feats)

    return pd.DataFrame(rows)


# ─── Full dataset extraction ───────────────────────────────────────────────────

def build_wesad_features(subjects=None, cache_path=None) -> pd.DataFrame:
    """
    Extract features for all (or given) subjects.
    If cache_path is set and the file exists, load from cache instead.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"[WESAD] Loading cached features from {cache_path}")
        return pd.read_parquet(cache_path)

    if subjects is None:
        subjects = WESAD_SUBJECTS

    dfs = []
    for sid in subjects:
        pkl_path = os.path.join(WESAD_ROOT, sid, f"{sid}.pkl")
        if not os.path.exists(pkl_path):
            print(f"[WESAD] WARNING: {pkl_path} not found, skipping.")
            continue
        print(f"[WESAD] Processing {sid} …")
        df = extract_features_for_subject(sid)
        dfs.append(df)
        print(f"         → {len(df)} windows, {df['label'].mean()*100:.1f}% stress")

    full = pd.concat(dfs, ignore_index=True)
    print(f"[WESAD] Total windows: {len(full)}  |  Stress rate: {full['label'].mean()*100:.1f}%")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        full.to_parquet(cache_path, index=False)
        print(f"[WESAD] Cached to {cache_path}")

    return full
