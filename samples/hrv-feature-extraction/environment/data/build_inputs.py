"""
Generate deterministic, physiologically realistic RR interval data.
"""
import numpy as np
import pandas as pd
import os

SEED = 42
N = 300
MEAN_RR = 850.0
ECTOPIC_COUNT = 5

rng = np.random.default_rng(SEED)

phi = 0.3
sigma_innov = 36.0

rr = np.empty(N)
rr[0] = MEAN_RR
for i in range(1, N):
    rr[i] = MEAN_RR + phi * (rr[i - 1] - MEAN_RR) + rng.normal(0, sigma_innov)

rr = np.clip(rr, 500.0, 1400.0)

ectopic_positions = rng.choice(range(10, N - 10), size=ECTOPIC_COUNT, replace=False)
for pos in ectopic_positions:
    delta = rng.uniform(150, 250)
    rr[pos] -= delta
    rr[pos + 1] += delta
    rr[pos] = max(rr[pos], 400.0)

os.makedirs("/data", exist_ok=True)
df = pd.DataFrame({"rr_ms": rr})
df.to_csv("/data/rr_intervals.csv", index=False)
print(f"Generated {N} RR intervals -> /data/rr_intervals.csv")
print(f"  mean={rr.mean():.1f} ms  SDNN={rr.std(ddof=1):.1f} ms")
diffs = np.diff(rr)
rmssd = np.sqrt(np.mean(diffs ** 2))
pnn50 = 100.0 * np.sum(np.abs(diffs) > 50) / len(diffs)
print(f"  RMSSD={rmssd:.1f} ms  pNN50={pnn50:.1f}%")
