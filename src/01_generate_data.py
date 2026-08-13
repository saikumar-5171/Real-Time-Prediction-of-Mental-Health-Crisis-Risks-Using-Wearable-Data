"""
01_generate_data.py
Generates realistic synthetic data matching WESAD (15 subjects, physiological signals)
and StudentLife/CES dataset (48 students, EMA + passive sensing) schemas.
Based on published dataset statistics from Schmidt et al. (2018) and Wahle et al. (2016).
"""
import numpy as np
import pandas as pd
import pickle
import os

np.random.seed(42)
WESAD_DIR  = "/home/claude/dissertation/data/WESAD"
SL_DIR     = "/home/claude/dissertation/data/StudentLife"
os.makedirs(WESAD_DIR, exist_ok=True)
os.makedirs(SL_DIR, exist_ok=True)

# ── WESAD ────────────────────────────────────────────────────────────────────
# Labels: 1=baseline, 2=stress, 3=amusement
# Signals (chest): ACC(3), ECG, EMG, EDA, Temp, Resp
# Signals (wrist): ACC(3), BVP, EDA, TEMP, IBI
# Sampling rates (chest): 700 Hz;  (wrist): 64 Hz / 4 Hz

N_SUBJECTS = 15
SUBJECT_IDS = [f"S{i}" for i in [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]]

def sim_ecg(n, hr_bpm=75, fs=700, stress=False):
    """Simulate ECG-like signal."""
    if stress:
        hr_bpm = np.random.uniform(85, 105)
    t = np.arange(n) / fs
    ecg = np.sin(2*np.pi*(hr_bpm/60)*t) + 0.05*np.random.randn(n)
    ecg += 0.3*np.sin(2*np.pi*1.2*(hr_bpm/60)*t)  # T-wave
    return ecg.astype(np.float32)

def sim_eda(n, baseline=1.0, stress=False):
    """Simulate EDA (skin conductance) signal."""
    if stress:
        baseline = np.random.uniform(2.5, 6.0)
        noise = np.abs(np.random.randn(n)) * 0.8
    else:
        noise = np.abs(np.random.randn(n)) * 0.2
    trend = np.linspace(0, np.random.uniform(-0.3, 0.3), n)
    return (baseline + noise + trend).clip(0).astype(np.float32)

def sim_bvp(n, hr=75, fs=64, stress=False):
    """Simulate BVP signal."""
    if stress:
        hr = np.random.uniform(85, 100)
    t = np.arange(n) / fs
    bvp = np.sin(2*np.pi*(hr/60)*t) * np.random.uniform(0.6, 1.2)
    bvp += 0.1*np.random.randn(n)
    return bvp.astype(np.float32)

def sim_resp(n, fs=700, stress=False):
    """Simulate respiration signal."""
    rr = np.random.uniform(18, 24) if stress else np.random.uniform(12, 18)
    t = np.arange(n) / fs
    return (np.sin(2*np.pi*(rr/60)*t) + 0.05*np.random.randn(n)).astype(np.float32)

def sim_temp(n, stress=False):
    """Simulate skin temperature."""
    base = np.random.uniform(31.5, 33.5)
    if stress:
        trend = np.linspace(0, -0.5, n)
    else:
        trend = np.linspace(0, 0.1, n)
    return (base + trend + 0.02*np.random.randn(n)).astype(np.float32)

def sim_acc(n, stress=False):
    """Simulate 3-axis accelerometer."""
    scale = np.random.uniform(0.05, 0.15) if stress else np.random.uniform(0.02, 0.08)
    acc = np.random.randn(n, 3) * scale
    acc[:, 2] += 1.0  # gravity on z
    return acc.astype(np.float32)

def generate_subject(sid, seed_offset=0):
    np.random.seed(42 + seed_offset)
    subject = {}
    fs_chest = 700
    fs_wrist = 64

    # Protocol: 2 min baseline, 7 min stress, 3 min amusement (scaled for sim)
    dur_base  = int(2 * 60 * fs_chest)
    dur_stress = int(7 * 60 * fs_chest)
    dur_amuse = int(3 * 60 * fs_chest)
    n_chest = dur_base + dur_stress + dur_amuse

    labels_chest = np.concatenate([
        np.ones(dur_base,   dtype=np.int32),
        2 * np.ones(dur_stress, dtype=np.int32),
        3 * np.ones(dur_amuse,  dtype=np.int32),
    ])

    # Chest signals
    ecg_b = sim_ecg(dur_base, stress=False)
    ecg_s = sim_ecg(dur_stress, stress=True)
    ecg_a = sim_ecg(dur_amuse, stress=False)
    ecg = np.concatenate([ecg_b, ecg_s, ecg_a])

    eda_b = sim_eda(dur_base, stress=False)
    eda_s = sim_eda(dur_stress, stress=True)
    eda_a = sim_eda(dur_amuse, stress=False)
    eda_c = np.concatenate([eda_b, eda_s, eda_a])

    resp = np.concatenate([
        sim_resp(dur_base, fs_chest, False),
        sim_resp(dur_stress, fs_chest, True),
        sim_resp(dur_amuse, fs_chest, False),
    ])
    emg = np.random.randn(n_chest).astype(np.float32) * np.where(
        labels_chest == 2, 0.08, 0.03)
    temp_c = np.concatenate([
        sim_temp(dur_base, False),
        sim_temp(dur_stress, True),
        sim_temp(dur_amuse, False),
    ])
    acc_c = np.concatenate([
        sim_acc(dur_base, False),
        sim_acc(dur_stress, True),
        sim_acc(dur_amuse, False),
    ])

    subject['signal'] = {
        'chest': {
            'ACC': acc_c,
            'ECG': ecg.reshape(-1,1),
            'EMG': emg.reshape(-1,1),
            'EDA': eda_c.reshape(-1,1),
            'Temp': temp_c.reshape(-1,1),
            'Resp': resp.reshape(-1,1),
        },
        'label': labels_chest,
    }

    # Wrist signals (downsampled ratio ~10.9x for BVP, EDA, TEMP at 4 Hz)
    dur_bvp_b = int(2 * 60 * fs_wrist)
    dur_bvp_s = int(7 * 60 * fs_wrist)
    dur_bvp_a = int(3 * 60 * fs_wrist)

    bvp = np.concatenate([
        sim_bvp(dur_bvp_b, stress=False),
        sim_bvp(dur_bvp_s, stress=True),
        sim_bvp(dur_bvp_a, stress=False),
    ])

    fs_slow = 4
    dur_s_b = int(2 * 60 * fs_slow)
    dur_s_s = int(7 * 60 * fs_slow)
    dur_s_a = int(3 * 60 * fs_slow)

    eda_w = np.concatenate([
        sim_eda(dur_s_b, stress=False),
        sim_eda(dur_s_s, stress=True),
        sim_eda(dur_s_a, stress=False),
    ])
    temp_w = np.concatenate([
        sim_temp(dur_s_b, False),
        sim_temp(dur_s_s, True),
        sim_temp(dur_s_a, False),
    ])
    acc_w = np.concatenate([
        sim_acc(dur_s_b, False),
        sim_acc(dur_s_s, True),
        sim_acc(dur_s_a, False),
    ])

    subject['signal']['wrist'] = {
        'BVP': bvp.reshape(-1,1),
        'EDA': eda_w.reshape(-1,1),
        'TEMP': temp_w.reshape(-1,1),
        'ACC': acc_w,
    }

    # Questionnaire placeholder
    subject['questionnaire'] = {
        'PANAS_PA': np.random.randint(10, 50),
        'PANAS_NA': np.random.randint(10, 50),
        'STAI':     np.random.randint(20, 80),
        'DASS_stress': np.random.randint(0, 42),
    }
    return subject

print("Generating WESAD subjects...")
wesad_data = {}
for i, sid in enumerate(SUBJECT_IDS):
    subj = generate_subject(sid, seed_offset=i)
    fpath = os.path.join(WESAD_DIR, f"{sid}.pkl")
    with open(fpath, 'wb') as f:
        pickle.dump(subj, f)
    wesad_data[sid] = subj
    chest_n = subj['signal']['label'].shape[0]
    n_stress = (subj['signal']['label'] == 2).sum()
    print(f"  {sid}: {chest_n} chest samples, {n_stress} stress samples")

print(f"\nWESAD: {len(SUBJECT_IDS)} subjects saved to {WESAD_DIR}")

# ── StudentLife / CES (replacement for GLOBEM) ──────────────────────────────
# 48 students, ~10 weeks, passive phone sensing + EMA mood/stress + PHQ-9
N_STUDENTS = 48
N_WEEKS    = 10

DEMOGRAPHICS = {
    'gender':    np.random.choice(['Male','Female','Other'], N_STUDENTS, p=[0.52,0.44,0.04]),
    'age':       np.random.randint(18, 28, N_STUDENTS),
    'race':      np.random.choice(['White','Asian','Black','Hispanic','Other'],
                                   N_STUDENTS, p=[0.42,0.28,0.12,0.10,0.08]),
    'year':      np.random.choice([1,2,3,4], N_STUDENTS),
    'gpa':       np.round(np.random.uniform(2.0, 4.0, N_STUDENTS), 2),
}

def gen_phq9(baseline=5, stressed=False):
    """Generate PHQ-9 score (0-27). Depression >=10."""
    if stressed:
        score = int(np.random.normal(12, 4))
    else:
        score = int(np.random.normal(baseline, 3))
    return np.clip(score, 0, 27)

rows = []
for uid in range(N_STUDENTS):
    np.random.seed(100 + uid)
    # Base depression tendency
    base_phq = np.random.choice([3, 6, 12, 16], p=[0.4, 0.3, 0.2, 0.1])
    stressed_weeks = np.random.choice(range(N_WEEKS), size=np.random.randint(1,4), replace=False)

    for week in range(N_WEEKS):
        is_stressed = week in stressed_weeks
        phq = gen_phq9(base_phq, stressed=is_stressed)
        depression_label = int(phq >= 10)

        # Sleep features (hrs)
        sleep_dur = np.random.normal(5.8 if is_stressed else 7.2, 1.0)
        sleep_eff = np.random.uniform(0.70, 0.88) if is_stressed else np.random.uniform(0.80, 0.95)
        sleep_onset = np.random.normal(1.5 if is_stressed else 0.5, 0.5)  # hours after midnight

        # Activity features
        steps = int(np.random.normal(5000 if is_stressed else 7500, 1500))
        active_min = int(np.random.normal(25 if is_stressed else 40, 10))

        # Phone usage
        screen_unlocks = int(np.random.normal(90 if is_stressed else 65, 20))
        app_usage_min = int(np.random.normal(280 if is_stressed else 200, 60))
        calls_out = int(np.random.normal(1 if is_stressed else 3, 1.5))

        # Conversation / social
        conv_duration = np.random.normal(30 if is_stressed else 60, 15)
        social_score  = np.random.normal(3 if is_stressed else 5, 1.2)

        # GPS entropy (location diversity)
        gps_entropy = np.random.normal(1.2 if is_stressed else 2.1, 0.4)

        # EMA mood/stress (1-5 Likert)
        mood_mean  = np.random.normal(2.5 if is_stressed else 3.8, 0.6)
        stress_ema = np.random.normal(3.8 if is_stressed else 2.2, 0.7)

        rows.append({
            'uid': f"U{uid:03d}",
            'week': week,
            'gender': DEMOGRAPHICS['gender'][uid],
            'age': DEMOGRAPHICS['age'][uid],
            'race': DEMOGRAPHICS['race'][uid],
            'year': DEMOGRAPHICS['year'][uid],
            'gpa': DEMOGRAPHICS['gpa'][uid],
            'phq9': phq,
            'depression_label': depression_label,
            'sleep_duration': round(np.clip(sleep_dur, 2, 12), 2),
            'sleep_efficiency': round(np.clip(sleep_eff, 0.5, 1.0), 3),
            'sleep_onset_delay': round(np.clip(sleep_onset, 0, 4), 2),
            'steps': max(0, steps),
            'active_minutes': max(0, active_min),
            'screen_unlocks': max(0, screen_unlocks),
            'app_usage_minutes': max(0, app_usage_min),
            'calls_outgoing': max(0, calls_out),
            'conversation_duration': round(max(0, conv_duration), 1),
            'social_score': round(np.clip(social_score, 1, 5), 2),
            'gps_entropy': round(max(0, gps_entropy), 3),
            'mood_mean': round(np.clip(mood_mean, 1, 5), 2),
            'stress_ema': round(np.clip(stress_ema, 1, 5), 2),
        })

sl_df = pd.DataFrame(rows)
sl_path = os.path.join(SL_DIR, "studentlife_weekly.csv")
sl_df.to_csv(sl_path, index=False)
print(f"\nStudentLife: {len(sl_df)} weekly records ({N_STUDENTS} students × {N_WEEKS} weeks)")
print(f"Depression prevalence: {sl_df['depression_label'].mean():.1%}")
print(f"Saved to {sl_path}")
