"""
Generate a synthetic PPG signal with known ground-truth parameters.
Ground truth: HR=68 BPM, RR=15 BPM
"""

import os
import numpy as np
import pandas as pd

RNG_SEED = 42
FS = 125.0
DURATION = 300.0
HR_BPM = 68.0
RR_BPM = 15.0
NOISE_STD = 0.02

rng = np.random.default_rng(RNG_SEED)
t = np.arange(0, DURATION, 1.0 / FS)

hr_hz = HR_BPM / 60.0
cardiac_phase = 2 * np.pi * hr_hz * t


def ppg_pulse_shape(phase):
    phi = (phase % (2 * np.pi)) / (2 * np.pi)
    systolic = np.exp(-0.5 * ((phi - 0.20) / 0.08) ** 2)
    dicrotic = 0.35 * np.exp(-0.5 * ((phi - 0.55) / 0.06) ** 2)
    return systolic + dicrotic


cardiac = ppg_pulse_shape(cardiac_phase)

rr_hz = RR_BPM / 60.0
resp_phase = 2 * np.pi * rr_hz * t

amplitude_mod = 1.0 + 0.20 * np.sin(resp_phase)
baseline_wander = 0.15 * np.sin(resp_phase + np.pi / 6)

ppg = amplitude_mod * cardiac + baseline_wander
ppg += rng.normal(0, NOISE_STD, size=len(t))

os.makedirs("/data", exist_ok=True)
df = pd.DataFrame({"timestamp_seconds": t, "amplitude": ppg})
df.to_csv("/data/ppg_signal.csv", index=False)

print(f"Saved /data/ppg_signal.csv ({len(df)} rows)")
print(f"Ground truth — HR: {HR_BPM} BPM | RR: {RR_BPM} BPM")

# Additional ground truth: spectral analysis of PPG peak intervals (non-uniform sampling)
import json
from scipy.signal import find_peaks, lombscargle, butter, filtfilt
from scipy.integrate import trapezoid

# Detect peaks in the PPG signal
b, a = butter(4, [0.5/(FS/2), 4.0/(FS/2)], btype='band')
filtered = filtfilt(b, a, ppg)
peaks, _ = find_peaks(filtered, distance=int(0.4*FS), height=0.1*np.max(filtered))

peak_times = t[peaks]
ipi = np.diff(peak_times)
ipi_times = peak_times[1:]
mean_ipi = float(np.mean(ipi))

freqs_hz = np.linspace(0.04, 0.4, 300)
pgram = lombscargle(ipi_times, ipi - mean_ipi, 2*np.pi*freqs_hz, normalize=True)

lf_mask = (freqs_hz >= 0.04) & (freqs_hz < 0.15)
hf_mask = (freqs_hz >= 0.15) & (freqs_hz <= 0.4)

lf_power = float(trapezoid(pgram[lf_mask], freqs_hz[lf_mask]))
hf_power = float(trapezoid(pgram[hf_mask], freqs_hz[hf_mask]))

gt = {
    "peak_interval_lf_power": round(lf_power, 8),
    "peak_interval_hf_power": round(hf_power, 8),
    "peak_interval_lf_hf_ratio": round(lf_power/hf_power if hf_power > 0 else 0, 4),
    "n_peaks_detected": len(peaks),
}

os.makedirs("/verifier", exist_ok=True)
with open("/verifier/ppg_spectral_gt.json", "w") as f:
    json.dump(gt, f, indent=2)

print(f"Peak spectral GT: {gt}")
