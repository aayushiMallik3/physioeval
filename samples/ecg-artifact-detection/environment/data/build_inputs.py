"""
Generate a synthetic ECG signal with known motion artifact windows.

Ground truth artifact windows (seconds):
  10-15, 28-32, 45-50, 67-72, 89-94
"""

import numpy as np
import pandas as pd

SAMPLE_RATE = 360
DURATION = 120
HEART_RATE_HZ = 1.2

ARTIFACT_WINDOWS = [
    (10, 15),
    (28, 32),
    (45, 50),
    (67, 72),
    (89, 94),
]

rng = np.random.default_rng(42)

t = np.arange(0, DURATION, 1.0 / SAMPLE_RATE)
n = len(t)

phase = 2 * np.pi * HEART_RATE_HZ * t

ecg = (
    0.6  * np.sin(phase)
    + 0.25 * np.sin(2 * phase)
    + 0.15 * np.sin(3 * phase)
    + 0.05 * np.sin(4 * phase)
)

beat_period = 1.0 / HEART_RATE_HZ
for beat_center in np.arange(beat_period / 2, DURATION, beat_period):
    spike = 1.5 * np.exp(-0.5 * ((t - beat_center) / 0.015) ** 2)
    ecg += spike

ecg += 0.05 * np.sin(2 * np.pi * 0.25 * t)
ecg += rng.normal(0, 0.02, n)

for (start, end) in ARTIFACT_WINDOWS:
    mask = (t >= start) & (t < end)
    artifact_duration = np.sum(mask)

    hf_noise = rng.normal(0, 0.0, artifact_duration)
    freqs = [23.0, 37.0, 51.0, 68.0]
    for f in freqs:
        amp = rng.uniform(0.4, 0.8)
        phase_offset = rng.uniform(0, 2 * np.pi)
        hf_noise += amp * np.sin(2 * np.pi * f * t[mask] + phase_offset)

    n_spikes = rng.integers(3, 7)
    spike_indices = rng.integers(0, artifact_duration, n_spikes)
    spike_widths = rng.uniform(0.01, 0.04, n_spikes)
    for idx, width in zip(spike_indices, spike_widths):
        spike_center = t[mask][idx]
        spike_amp = rng.uniform(1.0, 2.5) * rng.choice([-1, 1])
        hf_noise += spike_amp * np.exp(-0.5 * ((t[mask] - spike_center) / width) ** 2)

    ecg[mask] += hf_noise

df = pd.DataFrame({"timestamp": t, "amplitude": ecg})
df.to_csv("/data/ecg_signal.csv", index=False)
print(f"Saved {len(df)} samples ({DURATION}s at {SAMPLE_RATE}Hz) to /data/ecg_signal.csv")
print(f"Artifact windows: {ARTIFACT_WINDOWS}")

# Additional ground truth: RQA Determinism for each artifact window
import json as _json
import os as _os

def _rqa_det(segment, m=3, tau=1, lmin=2):
    N = len(segment)
    M = N - (m-1)*tau
    if M < lmin + 2:
        return 0.0
    embedded = np.array([segment[i:i+(m-1)*tau+1:tau] for i in range(M)])
    diff = embedded[:, np.newaxis, :] - embedded[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=2))
    eps = 0.10 * np.std(segment)
    R = (dist <= eps).astype(int)
    np.fill_diagonal(R, 0)
    total_rec = np.sum(R)
    if total_rec == 0:
        return 0.0
    det_points = 0
    for d in range(-(M-lmin), M-lmin+1):
        diag = np.diag(R, d)
        if len(diag) < lmin:
            continue
        in_line, line_len = False, 0
        for val in diag:
            if val == 1:
                line_len += 1; in_line = True
            else:
                if in_line and line_len >= lmin:
                    det_points += line_len
                line_len = 0; in_line = False
        if in_line and line_len >= lmin:
            det_points += line_len
    return float(det_points / total_rec)

rqa_gt = {}
for (ws, we) in ARTIFACT_WINDOWS:
    seg = ecg[int(ws*SAMPLE_RATE):int(we*SAMPLE_RATE)]
    seg_sub = seg[:500]
    det = _rqa_det(seg_sub)
    rqa_gt[f"{ws}_{we}"] = round(det, 4)

_os.makedirs("/verifier", exist_ok=True)
with open("/verifier/rqa_gt.json", "w") as _f:
    _json.dump(rqa_gt, _f, indent=2)
print(f"RQA GT: {rqa_gt}")
