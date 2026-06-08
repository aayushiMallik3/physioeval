#!/usr/bin/env bash
set -euo pipefail

mkdir -p /output

python3 - <<'PYEOF'
import json
import numpy as np
import pandas as pd
from scipy.signal import lombscargle

df = pd.read_csv("/data/rr_intervals.csv")
rr = df["rr_ms"].to_numpy(dtype=float)

sdnn = float(np.std(rr, ddof=1))
diffs = np.diff(rr)
rmssd = float(np.sqrt(np.mean(diffs ** 2)))
pnn50 = float(100.0 * np.sum(np.abs(diffs) > 50) / len(diffs))
mean_hr = float(60000.0 / np.mean(rr))

t = np.cumsum(rr) / 1000.0
t = t - t[0]
rr_centred = rr - np.mean(rr)
freqs = np.arange(0.001, 0.41, 0.001)
ang_freqs = 2.0 * np.pi * freqs
pgram = lombscargle(t, rr_centred, ang_freqs, normalize=False)

lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
lf_power = float(_trapz(pgram[lf_mask], freqs[lf_mask]))
hf_power = float(_trapz(pgram[hf_mask], freqs[hf_mask]))
lf_hf_ratio = float(lf_power / hf_power) if hf_power != 0 else float("inf")

metrics = {
    "sdnn_ms": round(sdnn, 4),
    "rmssd_ms": round(rmssd, 4),
    "pnn50_percent": round(pnn50, 4),
    "mean_hr_bpm": round(mean_hr, 4),
    "lf_power": round(lf_power, 4),
    "hf_power": round(hf_power, 4),
    "lf_hf_ratio": round(lf_hf_ratio, 4),
}

with open("/output/hrv_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Wrote /output/hrv_metrics.json")
for k, v in metrics.items():
    print(f"  {k}: {v}")
PYEOF
