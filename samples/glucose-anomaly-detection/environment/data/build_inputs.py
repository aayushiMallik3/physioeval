"""
Generate 7 days of synthetic CGM data (5-minute intervals).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)

START    = datetime(2024, 1, 15, 0, 0, 0)
IMIN     = 5
N_DAYS   = 7
N        = N_DAYS * 24 * 60 // IMIN

ts = [START + timedelta(minutes=i * IMIN) for i in range(N)]
g  = np.full(N, np.nan)


def ri(day, hour, minute=0):
    return (day * 24 * 60 + hour * 60 + minute) // IMIN


def fill(lo, hi, v0, v1):
    g[lo:hi + 1] = np.linspace(v0, v1, hi - lo + 1)


fill(ri(0, 0, 0),  ri(0, 2, 10),  108, 116)
fill(ri(0, 2, 10), ri(0, 2, 15),  116, 116)
fill(ri(0, 2, 15), ri(0, 2, 30),  116, 36)
fill(ri(0, 2, 30), ri(0, 2, 50),  52, 68)
fill(ri(0, 2, 50), ri(0, 4, 0),   72, 100)
fill(ri(0, 4, 0),  ri(0, 7, 5),   100, 110)
fill(ri(0, 7, 5),  ri(0, 7, 20),  110, 190)
fill(ri(0, 7, 20), ri(0, 7, 35),  190, 195)
fill(ri(0, 7, 35), ri(0, 8, 45),  195, 187)
fill(ri(0, 8, 45), ri(0, 10, 30), 187, 120)
fill(ri(0, 10, 30), ri(0, 12, 0), 120, 115)
fill(ri(0, 12, 0),  ri(0, 12, 40), 115, 165)
fill(ri(0, 12, 40), ri(0, 14, 0),  165, 122)
fill(ri(0, 14, 0),  ri(0, 18, 0),  122, 112)
fill(ri(0, 18, 0),  ri(0, 18, 40), 112, 168)
fill(ri(0, 18, 40), ri(0, 20, 0),  168, 128)
fill(ri(0, 20, 0),  ri(0, 23, 55), 128, 107)

fill(ri(1, 0, 0),  ri(1, 6, 0),   107, 105)
fill(ri(1, 6, 0),  ri(1, 7, 0),   105, 112)
fill(ri(1, 7, 0),  ri(1, 7, 40),  112, 168)
fill(ri(1, 7, 40), ri(1, 8, 30),  168, 125)
fill(ri(1, 8, 30), ri(1, 12, 0),  125, 113)
g[ri(1, 12, 0)]  = 113
fill(ri(1, 12, 5),  ri(1, 12, 20), 113, 193)
fill(ri(1, 12, 20), ri(1, 12, 50), 193, 175)
fill(ri(1, 12, 50), ri(1, 14, 0),  175, 122)
fill(ri(1, 14, 0),  ri(1, 18, 0),  122, 112)
fill(ri(1, 18, 0),  ri(1, 18, 40), 112, 168)
fill(ri(1, 18, 40), ri(1, 20, 0),  168, 128)
fill(ri(1, 20, 0),  ri(1, 23, 55), 128, 106)

fill(ri(2, 0, 0),  ri(2, 6, 0),   106, 104)
fill(ri(2, 6, 0),  ri(2, 7, 0),   104, 110)
fill(ri(2, 7, 0),  ri(2, 7, 40),  110, 168)
fill(ri(2, 7, 40), ri(2, 8, 30),  168, 124)
fill(ri(2, 8, 30), ri(2, 12, 0),  124, 113)
fill(ri(2, 12, 0),  ri(2, 12, 25), 113, 182)
fill(ri(2, 12, 25), ri(2, 13, 15), 182, 196)
fill(ri(2, 13, 15), ri(2, 14, 30), 196, 118)
fill(ri(2, 14, 30), ri(2, 18, 0),  118, 112)
fill(ri(2, 18, 0),  ri(2, 18, 40), 112, 168)
fill(ri(2, 18, 40), ri(2, 20, 0),  168, 128)
fill(ri(2, 20, 0),  ri(2, 23, 55), 128, 105)

fill(ri(3, 0, 0),  ri(3, 6, 0),   105, 104)
fill(ri(3, 6, 0),  ri(3, 7, 0),   104, 110)
fill(ri(3, 7, 0),  ri(3, 7, 40),  110, 168)
fill(ri(3, 7, 40), ri(3, 8, 30),  168, 125)
fill(ri(3, 8, 30), ri(3, 12, 0),  125, 115)
fill(ri(3, 12, 0),  ri(3, 12, 45), 115, 165)
fill(ri(3, 12, 45), ri(3, 14, 15), 165, 176)
fill(ri(3, 14, 15), ri(3, 14, 30), 176, 96)
fill(ri(3, 14, 30), ri(3, 18, 0),  96, 112)
fill(ri(3, 18, 0),  ri(3, 18, 40), 112, 168)
fill(ri(3, 18, 40), ri(3, 20, 0),  168, 128)
fill(ri(3, 20, 0),  ri(3, 23, 55), 128, 105)

fill(ri(4, 0, 0),  ri(4, 6, 0),   105, 104)
fill(ri(4, 6, 0),  ri(4, 7, 0),   104, 110)
fill(ri(4, 7, 0),  ri(4, 7, 40),  110, 166)
fill(ri(4, 7, 40), ri(4, 8, 30),  166, 124)
fill(ri(4, 8, 30), ri(4, 12, 0),  124, 114)
fill(ri(4, 12, 0),  ri(4, 12, 45), 114, 166)
fill(ri(4, 12, 45), ri(4, 14, 0),  166, 122)
fill(ri(4, 14, 0),  ri(4, 18, 0),  122, 112)
fill(ri(4, 18, 0),  ri(4, 18, 30), 112, 182)
fill(ri(4, 18, 30), ri(4, 19, 15), 182, 197)
fill(ri(4, 19, 15), ri(4, 20, 30), 197, 122)
fill(ri(4, 20, 30), ri(4, 23, 55), 122, 105)

fill(ri(5, 0, 0),  ri(5, 6, 0),   105, 104)
fill(ri(5, 6, 0),  ri(5, 7, 0),   104, 110)
fill(ri(5, 7, 0),  ri(5, 7, 40),  110, 166)
fill(ri(5, 7, 40), ri(5, 8, 30),  166, 124)
fill(ri(5, 8, 30), ri(5, 12, 0),  124, 113)
fill(ri(5, 12, 0),  ri(5, 12, 45), 113, 164)
fill(ri(5, 12, 45), ri(5, 14, 0),  164, 120)
fill(ri(5, 14, 0),  ri(5, 18, 0),  120, 108)
g[ri(5, 18, 0)]  = 108
fill(ri(5, 18, 5),  ri(5, 18, 20), 108, 188)
fill(ri(5, 18, 20), ri(5, 18, 50), 188, 172)
fill(ri(5, 18, 50), ri(5, 20, 0),  172, 128)
fill(ri(5, 20, 0),  ri(5, 23, 55), 128, 106)

fill(ri(6, 0, 0),  ri(6, 6, 0),   106, 104)
fill(ri(6, 6, 0),  ri(6, 7, 0),   104, 112)
fill(ri(6, 7, 0),  ri(6, 7, 45),  112, 168)
fill(ri(6, 7, 45), ri(6, 8, 30),  168, 126)
fill(ri(6, 8, 30), ri(6, 12, 0),  126, 114)
fill(ri(6, 12, 0),  ri(6, 12, 45), 114, 166)
fill(ri(6, 12, 45), ri(6, 14, 0),  166, 120)
fill(ri(6, 14, 0),  ri(6, 18, 0),  120, 112)
fill(ri(6, 18, 0),  ri(6, 18, 45), 112, 168)
fill(ri(6, 18, 45), ri(6, 20, 0),  168, 128)
fill(ri(6, 20, 0),  ri(6, 23, 55), 128, 108)

s = pd.Series(g)
if s.isna().any():
    s = s.interpolate(method="linear")
    g = s.values

noise = RNG.normal(0, 2.0, N)
g = g + noise
g = np.clip(g, 40, 400)

df = pd.DataFrame({
    "timestamp": [t.strftime("%Y-%m-%dT%H:%M:%S") for t in ts],
    "glucose_mgdl": np.round(g, 1),
})
df.to_csv("/data/glucose.csv", index=False)

tir    = ((g >= 70) & (g <= 180)).mean() * 100
print(f"Generated {N} readings over {N_DAYS} days")
print(f"Time in range: {tir:.1f}%")
print("Done: /data/glucose.csv")

# Additional ground truth: M-value (Service 1970)
# M-value = mean(|10 * log10(G / 120)|^3) where log is base-10
import json as _json

valid_glucose = g[g > 0]  # reuse existing filtered glucose array
m_value = float(np.mean(np.abs(10 * np.log10(valid_glucose / 120.0))**3))

spectral_gt = {
    "m_value": round(m_value, 4),
}

import os; os.makedirs("/verifier", exist_ok=True)
with open("/verifier/glucose_advanced_gt.json", "w") as f:
    _json.dump(spectral_gt, f, indent=2)
print(f"M-value GT: {spectral_gt}")
