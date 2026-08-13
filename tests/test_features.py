"""
tests/test_features.py
Unit tests for feature engineering functions.
Uses synthetic data — no real datasets needed for CI.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
import numpy as np
import pandas as pd

from wesad_loader import (
    _hrv_features, _eda_features, _resp_features,
    _acc_features, _stat_features, _sliding_windows,
)
from studentlife_loader import build_studentlife_features


FS = 700   # chest sensor sample rate


# ─── _sliding_windows ─────────────────────────────────────────────────────────

class TestSlidingWindows:
    def test_correct_number_of_windows(self):
        arr = np.zeros(700 * 120)    # 2 minutes
        wins = list(_sliding_windows(arr, 700, win_sec=60, step_sec=30))
        # (120 - 60) / 30 + 1 = 3
        assert len(wins) == 3

    def test_window_length(self):
        arr = np.zeros(700 * 200)
        for s, e in _sliding_windows(arr, 700, win_sec=60, step_sec=30):
            assert (e - s) == 700 * 60

    def test_no_windows_if_too_short(self):
        arr = np.zeros(100)
        wins = list(_sliding_windows(arr, 700, win_sec=60, step_sec=30))
        assert len(wins) == 0


# ─── _hrv_features ────────────────────────────────────────────────────────────

class TestHRVFeatures:
    def _make_ecg(self, fs=700, duration=60, heart_rate=70):
        """Synthetic ECG with clear R-peaks at regular intervals."""
        t = np.arange(int(fs * duration)) / fs
        rr = 60 / heart_rate                 # seconds between beats
        ecg = np.zeros_like(t)
        for beat_t in np.arange(0, duration, rr):
            peak_idx = int(beat_t * fs)
            if peak_idx < len(ecg):
                ecg[peak_idx] = 1.0
        # Smooth slightly so NeuroKit2 can detect peaks
        from scipy.ndimage import gaussian_filter1d
        ecg = gaussian_filter1d(ecg, sigma=3)
        return ecg

    def test_returns_dict_with_expected_keys(self):
        ecg = self._make_ecg()
        feats = _hrv_features(ecg, FS)
        expected = ["hrv_rmssd","hrv_sdnn","hrv_pnn50",
                    "hrv_mean_rr","hrv_lf","hrv_hf","hrv_lf_hf"]
        for k in expected:
            assert k in feats, f"Missing key: {k}"

    def test_no_exception_on_noisy_ecg(self):
        ecg = np.random.randn(700 * 60)
        feats = _hrv_features(ecg, FS)
        assert isinstance(feats, dict)

    def test_nan_on_empty_ecg(self):
        ecg = np.zeros(700 * 60)
        feats = _hrv_features(ecg, FS)
        assert all(np.isnan(v) or v == 0 for v in feats.values())


# ─── _eda_features ────────────────────────────────────────────────────────────

class TestEDAFeatures:
    def test_returns_expected_keys(self):
        eda = np.random.uniform(0.5, 5.0, 700 * 60)
        feats = _eda_features(eda, FS)
        for k in ["eda_tonic_mean","eda_phasic_mean","eda_mean","eda_std"]:
            assert k in feats

    def test_constant_signal(self):
        eda = np.ones(700 * 60) * 2.0
        feats = _eda_features(eda, FS)
        assert isinstance(feats, dict)

    def test_values_are_finite_or_nan(self):
        eda = np.random.uniform(0.1, 8.0, 700 * 60)
        feats = _eda_features(eda, FS)
        for v in feats.values():
            assert np.isnan(v) or np.isfinite(v)


# ─── _acc_features ────────────────────────────────────────────────────────────

class TestAccFeatures:
    def test_output_shape(self):
        acc = np.random.randn(700 * 60, 3)
        feats = _acc_features(acc)
        assert len(feats) == 5

    def test_keys(self):
        acc = np.random.randn(100, 3)
        feats = _acc_features(acc)
        for k in ["acc_mean","acc_std","acc_max","acc_skew","acc_kurt"]:
            assert k in feats

    def test_zero_motion(self):
        acc = np.ones((100, 3)) * 0.0
        feats = _acc_features(acc)
        assert feats["acc_std"] == 0.0


# ─── _stat_features ───────────────────────────────────────────────────────────

class TestStatFeatures:
    def test_prefix_applied(self):
        arr = np.random.randn(100)
        feats = _stat_features(arr, "temp")
        assert "temp_mean" in feats
        assert "temp_std" in feats

    def test_constant_array(self):
        arr = np.ones(100) * 3.0
        feats = _stat_features(arr, "x")
        assert feats["x_mean"] == pytest.approx(3.0, abs=1e-6)
        assert feats["x_std"]  == pytest.approx(0.0, abs=1e-6)


# ─── resp_features ────────────────────────────────────────────────────────────

class TestRespFeatures:
    def test_returns_dict(self):
        resp = np.sin(np.linspace(0, 40 * np.pi, 700 * 60))  # ~20 breaths/min
        feats = _resp_features(resp, FS)
        assert isinstance(feats, dict)
        assert "resp_rate_mean" in feats
