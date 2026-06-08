"""
Generate 90 minutes of synthetic multimodal physiological data.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
rng = np.random.default_rng(SEED)

DURATION_SEC = 90 * 60
TRAIN_CUTOFF_SEC = 60 * 60

HR_BASELINE = 68.0
EDA_BASELINE = 2.0
TEMP_BASELINE = 33.0

STRESS_PERIODS = [
    (3 * 60,  10 * 60),
    (15 * 60, 22 * 60),
    (28 * 60, 33 * 60),
    (40 * 60, 48 * 60),
    (63 * 60, 71 * 60),
    (78 * 60, 85 * 60),
]


def is_stress(t_sec):
    for start, end in STRESS_PERIODS:
        if start <= t_sec < end:
            return True
    return False


def stress_fraction(t_sec):
    activation = 0.0
    for start, end in STRESS_PERIODS:
        onset = 1.0 / (1.0 + np.exp(-(t_sec - start) / 15.0))
        offset = 1.0 / (1.0 + np.exp((t_sec - end) / 30.0))
        activation = max(activation, onset * offset)
    return activation


hr_times = np.arange(0, DURATION_SEC, 1.0)
hr_stress = np.array([stress_fraction(t) for t in hr_times])
hr_signal = (
    HR_BASELINE
    + 15.0 * hr_stress
    + rng.normal(0, 1.2, size=len(hr_times))
    + 1.5 * np.sin(2 * np.pi * hr_times / (4 * 60))
)
hr_signal = np.clip(hr_signal, 45, 130)
hr_df = pd.DataFrame({
    "timestamp": [f"{int(t)//3600:02d}:{(int(t)%3600)//60:02d}:{int(t)%60:02d}" for t in hr_times],
    "hr_bpm": np.round(hr_signal, 2),
})

eda_times = np.arange(0, DURATION_SEC, 0.25)
eda_stress_raw = np.array([stress_fraction(max(0.0, t - 2.0)) for t in eda_times])
eda_smoothed = np.zeros_like(eda_stress_raw)
alpha = 0.25 / 10.0
eda_smoothed[0] = eda_stress_raw[0]
for i in range(1, len(eda_smoothed)):
    eda_smoothed[i] = eda_smoothed[i-1] + alpha * (eda_stress_raw[i] - eda_smoothed[i-1])
eda_signal = (
    EDA_BASELINE
    + (EDA_BASELINE * 2.5) * eda_smoothed
    + rng.normal(0, 0.08, size=len(eda_times))
    + 0.1 * np.sin(2 * np.pi * eda_times / (8 * 60))
)
eda_signal = np.clip(eda_signal, 0.1, 30.0)
eda_df = pd.DataFrame({
    "timestamp": [f"{int(t)//3600:02d}:{(int(t)%3600)//60:02d}:{t%60:06.3f}" for t in eda_times],
    "eda_microsiemens": np.round(eda_signal, 4),
})

temp_times = np.arange(0, DURATION_SEC, 4.0)
temp_stress = np.array([stress_fraction(t) for t in temp_times])
temp_signal = (
    TEMP_BASELINE
    - 0.5 * temp_stress
    + rng.normal(0, 0.05, size=len(temp_times))
    + 0.08 * np.sin(2 * np.pi * temp_times / (15 * 60))
)
temp_signal = np.clip(temp_signal, 29.0, 37.0)
temp_df = pd.DataFrame({
    "timestamp": [f"{int(t)//3600:02d}:{(int(t)%3600)//60:02d}:{int(t)%60:02d}" for t in temp_times],
    "temp_celsius": np.round(temp_signal, 3),
})


def make_labels(start_sec, end_sec, include_label):
    rows = []
    t = start_sec
    while t + 60 <= end_sec:
        ws, we = t, t + 60
        mid = (ws + we) / 2
        label = 1 if is_stress(mid) else 0
        def fmt(s): return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"
        row = {"window_start": fmt(ws), "window_end": fmt(we)}
        if include_label:
            row["label"] = label
        rows.append(row)
        t += 60
    return pd.DataFrame(rows)


train_labels = make_labels(0, TRAIN_CUTOFF_SEC, True)
test_labels_no_gt = make_labels(TRAIN_CUTOFF_SEC, DURATION_SEC, False)
test_labels_gt = make_labels(TRAIN_CUTOFF_SEC, DURATION_SEC, True)

os.makedirs("/data", exist_ok=True)
hr_df.to_csv("/data/heart_rate.csv", index=False)
eda_df.to_csv("/data/eda.csv", index=False)
temp_df.to_csv("/data/skin_temp.csv", index=False)
train_labels.to_csv("/data/labels_train.csv", index=False)
test_labels_no_gt.to_csv("/data/labels_test.csv", index=False)
test_labels_gt.to_csv("/data/labels_test_ground_truth.csv", index=False)

print("Data generation complete.")
print(f"  labels_train.csv: {len(train_labels)} windows")
print(f"  labels_test.csv: {len(test_labels_no_gt)} windows")
