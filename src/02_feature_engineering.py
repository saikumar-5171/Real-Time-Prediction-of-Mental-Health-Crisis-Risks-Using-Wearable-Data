"""
02_feature_engineering.py - Fixed version with NaN imputation
"""
import numpy as np
import pandas as pd
import pickle, os
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew

WESAD_DIR = "/home/claude/dissertation/data/WESAD"
OUT_DIR   = "/home/claude/dissertation/data"
SUBJECT_IDS = [f"S{i}" for i in [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]]
FS_CHEST = 700
WINDOW_S = 60; STEP_S = 30
WIN_SAMPLES = WINDOW_S * FS_CHEST
STEP_SAMPLES = STEP_S * FS_CHEST

def detect_r_peaks(ecg, fs=700):
    b,a = sp_signal.butter(3,[5/fs*2,20/fs*2],btype='band')
    filt = sp_signal.filtfilt(b,a,ecg)
    filt = np.abs(filt)
    peaks,_ = sp_signal.find_peaks(filt,distance=int(0.3*fs),height=np.percentile(filt,70))
    return peaks

def hrv_features(ecg, fs=700):
    peaks = detect_r_peaks(ecg, fs)
    if len(peaks) < 4:
        return {'hrv_rmssd':0,'hrv_sdnn':0,'hrv_pnn50':0,
                'hrv_mean_rr':600,'hrv_lf_hf':1.5,'hr_bpm':100}
    rr = np.diff(peaks)/fs*1000
    diff_rr = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diff_rr**2)))
    sdnn  = float(np.std(rr))
    pnn50 = float(np.mean(np.abs(diff_rr)>50)*100)
    mean_rr = float(np.mean(rr))
    hr_bpm  = 60000/mean_rr if mean_rr>0 else 75.0
    # LF/HF
    lf_hf = 1.5  # default
    if len(rr) > 8:
        try:
            freqs,psd = sp_signal.welch(rr, fs=1000/mean_rr, nperseg=min(len(rr),16))
            lf = float(np.trapezoid(psd[(freqs>=0.04)&(freqs<0.15)], freqs[(freqs>=0.04)&(freqs<0.15)])) \
                 if np.any((freqs>=0.04)&(freqs<0.15)) else 0.0
            hf = float(np.trapezoid(psd[(freqs>=0.15)&(freqs<0.40)], freqs[(freqs>=0.15)&(freqs<0.40)])) \
                 if np.any((freqs>=0.15)&(freqs<0.40)) else 0.0
            lf_hf = lf/hf if hf>1e-10 else 1.5
        except Exception:
            pass
    return {'hrv_rmssd':rmssd,'hrv_sdnn':sdnn,'hrv_pnn50':pnn50,
            'hrv_mean_rr':mean_rr,'hrv_lf_hf':lf_hf,'hr_bpm':hr_bpm}

def eda_features(eda, fs=700):
    ds = max(1, fs//4)
    eda_ds = eda[::ds]
    scl_mean = float(np.mean(eda_ds))
    scl_std  = float(np.std(eda_ds))
    b,a = sp_signal.butter(1, 0.05/(fs/ds/2), btype='high')
    try:
        phasic = sp_signal.filtfilt(b,a,eda_ds)
    except Exception:
        phasic = eda_ds - scl_mean
    peaks,props = sp_signal.find_peaks(phasic,height=0.01,distance=4)
    n_peaks  = len(peaks)
    peak_amp = float(np.mean(props['peak_heights'])) if n_peaks>0 else 0.0
    return {'eda_scl_mean':scl_mean,'eda_scl_std':scl_std,
            'eda_n_peaks':n_peaks,'eda_peak_amp':peak_amp,
            'eda_range':float(eda.max()-eda.min())}

def resp_features(resp, fs=700):
    ds = max(1, fs//10); r = resp[::ds]; fs_r = fs//ds
    b,a = sp_signal.butter(2,[0.1/(fs_r/2),0.5/(fs_r/2)],btype='band')
    try:
        filt = sp_signal.filtfilt(b,a,r)
    except Exception:
        filt = r
    peaks,_ = sp_signal.find_peaks(filt,distance=int(fs_r*1.5))
    rr_rate = len(peaks)/(len(r)/fs_r)*60
    return {'resp_rate':float(rr_rate),'resp_std':float(np.std(filt)),
            'resp_amp':float(np.ptp(filt))}

def stat_features(sig, prefix):
    return {f'{prefix}_mean':float(np.mean(sig)),f'{prefix}_std':float(np.std(sig)),
            f'{prefix}_min':float(np.min(sig)),f'{prefix}_max':float(np.max(sig)),
            f'{prefix}_skew':float(skew(sig)),f'{prefix}_kurt':float(kurtosis(sig))}

def extract_windows(subject_data, sid):
    chest  = subject_data['signal']['chest']
    labels = subject_data['signal']['label']
    ecg   = chest['ECG'].flatten()
    eda_c = chest['EDA'].flatten()
    temp_c= chest['Temp'].flatten()
    resp_c= chest['Resp'].flatten()
    emg_c = chest['EMG'].flatten()
    acc_c = chest['ACC']
    n = len(ecg)
    records = []
    for start in range(0, n - WIN_SAMPLES, STEP_SAMPLES):
        end = start + WIN_SAMPLES
        win_labels = labels[start:end]
        unique = np.unique(win_labels)
        if len(unique) != 1:
            continue
        label = int(unique[0])
        binary_label = int(label == 2)
        feat = {'subject': sid, 'label_raw': label, 'label': binary_label}
        feat.update(hrv_features(ecg[start:end]))
        feat.update(eda_features(eda_c[start:end]))
        feat.update(resp_features(resp_c[start:end]))
        feat.update(stat_features(temp_c[start:end], 'temp'))
        feat.update(stat_features(emg_c[start:end], 'emg'))
        acc_mag = np.linalg.norm(acc_c[start:end], axis=1)
        feat.update(stat_features(acc_mag, 'acc_mag'))
        records.append(feat)
    return records

print("Extracting features from WESAD subjects...")
all_records = []
for i, sid in enumerate(SUBJECT_IDS):
    with open(os.path.join(WESAD_DIR, f"{sid}.pkl"), 'rb') as f:
        subj = pickle.load(f)
    recs = extract_windows(subj, sid)
    all_records.extend(recs)
    print(f"  {sid}: {len(recs)} windows")

df = pd.DataFrame(all_records)
# Replace any remaining inf/nan with column medians
for col in df.select_dtypes(include=np.number).columns:
    if df[col].isnull().any() or np.isinf(df[col]).any():
        df[col] = df[col].replace([np.inf,-np.inf], np.nan)
        df[col] = df[col].fillna(df[col].median())

out_path = os.path.join(OUT_DIR, "wesad_features.csv")
df.to_csv(out_path, index=False)
print(f"\nTotal windows: {len(df)}")
print(f"Class balance: {df['label'].value_counts().to_dict()}")
print(f"Features: {df.shape[1]} columns, NaN remaining: {df.isnull().sum().sum()}")
print(f"Saved to {out_path}")
