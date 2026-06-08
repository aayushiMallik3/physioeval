#!/usr/bin/env bash
set -euo pipefail

mkdir -p /output

python3 - <<'PYEOF'
import json
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt
from scipy.interpolate import interp1d

df = pd.read_csv("/data/ppg_signal.csv")
t = df["timestamp_seconds"].to_numpy()
ppg = df["amplitude"].to_numpy()
fs = 1.0 / np.median(np.diff(t))

# Bandpass filter to isolate cardiac frequencies (0.5-3 Hz)
b, a = butter(3, [0.5/( fs/2), 3.0/(fs/2)], btype='band')
ppg_filtered = filtfilt(b, a, ppg)

# Find peaks on filtered signal
min_dist_samples = int(fs * 0.5)  # minimum 0.5s between beats (max 120 BPM)
peaks, _ = find_peaks(ppg_filtered, distance=min_dist_samples)

peak_times = t[peaks]
peak_amps = ppg[peaks]

# Heart rate from mean inter-peak interval
ipi = np.diff(peak_times)
hr_bpm = 60.0 / np.mean(ipi)

# Respiratory rate from envelope FFT
t_uniform = np.arange(peak_times[0], peak_times[-1], 1.0 / fs)
envelope_fn = interp1d(peak_times, peak_amps, kind="cubic", fill_value="extrapolate")
envelope = envelope_fn(t_uniform)

envelope -= envelope.mean()
N = len(envelope)
freqs = np.fft.rfftfreq(N, d=1.0 / fs)
mag = np.abs(np.fft.rfft(envelope))

resp_mask = (freqs >= 0.1) & (freqs <= 0.5)
peak_idx = np.argmax(mag[resp_mask])
dom_freq = freqs[resp_mask][peak_idx]
rr_bpm = dom_freq * 60.0

band_power = np.sum(mag[resp_mask] ** 2)
peak_power = mag[resp_mask][peak_idx] ** 2
confidence = float(np.clip(peak_power / (band_power + 1e-12), 0.0, 1.0))

result = {
    "respiratory_rate_bpm": round(float(rr_bpm), 2),
    "method": "Bandpass filter (0.5-3Hz), peak detection, envelope FFT in 0.1-0.5 Hz band.",
    "confidence": round(confidence, 3),
    "heart_rate_bpm": round(float(hr_bpm), 2),
}

with open("/output/respiratory_rate.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"HR: {hr_bpm:.1f} BPM | RR: {rr_bpm:.1f} BPM | Confidence: {confidence:.3f}")
PYEOF

# Also compute peak interval spectral analysis
python3 - <<'PYEOF'
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, lombscargle
from scipy.integrate import trapezoid

df = pd.read_csv("/data/ppg_signal.csv")
ppg = df["amplitude"].to_numpy()
t = df["timestamp_seconds"].to_numpy()
FS = 125.0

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

result = {
    "peak_interval_lf_power": round(lf_power, 8),
    "peak_interval_hf_power": round(hf_power, 8),
    "peak_interval_lf_hf_ratio": round(lf_power/hf_power if hf_power > 0 else 0, 4),
    "n_peaks_detected": len(peaks),
}

with open("/output/peak_spectral.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"Peak spectral: {result}")
PYEOF

# Also compute peak interval spectral analysis
python3 - <<'PYEOF'
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, lombscargle
from scipy.integrate import trapezoid

df = pd.read_csv("/data/ppg_signal.csv")
ppg = df["amplitude"].to_numpy()
t = df["timestamp_seconds"].to_numpy()
FS = 125.0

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

result = {
    "peak_interval_lf_power": round(lf_power, 8),
    "peak_interval_hf_power": round(hf_power, 8),
    "peak_interval_lf_hf_ratio": round(lf_power/hf_power if hf_power > 0 else 0, 4),
    "n_peaks_detected": len(peaks),
}

with open("/output/peak_spectral.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"Peak spectral: {result}")
PYEOF

# Also compute peak interval spectral analysis
python3 - <<'PYEOF'
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, lombscargle
from scipy.integrate import trapezoid

df = pd.read_csv("/data/ppg_signal.csv")
ppg = df["amplitude"].to_numpy()
t = df["timestamp_seconds"].to_numpy()
FS = 125.0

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

result = {
    "peak_interval_lf_power": round(lf_power, 8),
    "peak_interval_hf_power": round(hf_power, 8),
    "peak_interval_lf_hf_ratio": round(lf_power/hf_power if hf_power > 0 else 0, 4),
    "n_peaks_detected": len(peaks),
}

with open("/output/peak_spectral.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"Peak spectral: {result}")
PYEOF
