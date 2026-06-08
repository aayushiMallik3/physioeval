#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PYEOF'
import json
import os
import numpy as np
import pandas as pd

df = pd.read_csv("/data/ecg_signal.csv")
t = df["timestamp"].to_numpy()
amp = df["amplitude"].to_numpy()

dt = float(np.median(np.diff(t)))
sample_rate = round(1.0 / dt)

WIN_SEC = 0.5
win_samples = int(WIN_SEC * sample_rate)

n_windows = len(amp) // win_samples
window_vars = np.array([
    np.var(amp[i * win_samples:(i + 1) * win_samples])
    for i in range(n_windows)
])
window_times = np.array([t[i * win_samples] for i in range(n_windows)])

threshold = np.mean(window_vars) + 2.0 * np.std(window_vars)
flagged = window_vars > threshold

MIN_GAP_WINDOWS = 2
MIN_DUR_SEC = 0.3
PAD_SEC = 0.2

expanded = flagged.copy()
for i in range(1, len(flagged) - 1):
    if not flagged[i]:
        left = np.where(flagged[:i])[0]
        right = np.where(flagged[i+1:])[0]
        if len(left) and len(right) and right[0] < MIN_GAP_WINDOWS:
            expanded[i] = True

diff = np.diff(expanded.astype(int), prepend=0, append=0)
starts_idx = np.where(diff == 1)[0]
ends_idx = np.where(diff == -1)[0]

segments = []
for si, ei in zip(starts_idx, ends_idx):
    dur = (ei - si) * WIN_SEC
    if dur < MIN_DUR_SEC:
        continue
    start_t = max(0.0, window_times[si] - PAD_SEC)
    end_sample_idx = min(ei * win_samples + win_samples - 1, len(t) - 1)
    end_t = min(t[-1], t[end_sample_idx] + PAD_SEC)
    segments.append({
        "start_seconds": round(float(start_t), 3),
        "end_seconds": round(float(end_t), 3),
    })

total_duration = round(sum(seg["end_seconds"] - seg["start_seconds"] for seg in segments), 2)

result = {
    "artifact_segments": segments,
    "method_used": "Sliding-window variance with non-overlapping 0.5-second windows.",
    "total_artifact_duration_seconds": total_duration,
}

os.makedirs("/output", exist_ok=True)
with open("/output/artifacts.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"Detected {len(segments)} artifact segment(s)")
print(f"Total artifact duration: {total_duration}s")
PYEOF

# Compute RQA Determinism for each artifact window
python3 - <<'PYEOF'
import json
import numpy as np
import pandas as pd

df = pd.read_csv("/data/ecg_signal.csv")
ecg = df["amplitude"].to_numpy()
SAMPLE_RATE = 360
ARTIFACT_WINDOWS = [(10,15),(28,32),(45,50),(67,72),(89,94)]

def rqa_det(segment, m=3, tau=1, lmin=2):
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
    M2 = R.shape[0]
    for d in range(-(M2-lmin), M2-lmin+1):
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

result = {}
for (ws, we) in ARTIFACT_WINDOWS:
    seg = ecg[int(ws*SAMPLE_RATE):int(we*SAMPLE_RATE)]
    result[f"{ws}_{we}"] = round(rqa_det(seg[:500]), 4)

with open("/output/rqa_metrics.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"RQA: {result}")
PYEOF
