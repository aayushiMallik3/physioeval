# HRV Feature Extraction

You are given a CSV file of RR intervals (time between consecutive heartbeats, in milliseconds) at `/data/rr_intervals.csv`. The file has one column: `rr_ms`.

Compute the following heart rate variability (HRV) metrics and write them to `/output/hrv_metrics.json`.

## Required Metrics

| Key | Description |
|-----|-------------|
| `sdnn_ms` | Standard deviation of all RR intervals (ms) |
| `rmssd_ms` | Root mean square of successive differences between consecutive RR intervals (ms) |
| `pnn50_percent` | Percentage of successive RR interval differences greater than 50 ms |
| `mean_hr_bpm` | Mean heart rate in BPM: `60000 / mean(rr_ms)` |
| `lf_power` | Power in the low-frequency band (0.04–0.15 Hz) |
| `hf_power` | Power in the high-frequency band (0.15–0.40 Hz) |
| `lf_hf_ratio` | Ratio of LF power to HF power |

## Frequency Domain Notes

- RR interval series are **not evenly sampled in time**. Do **not** use a standard FFT.
- Use the **Lomb-Scargle periodogram** (`scipy.signal.lombscargle`) on the cumulative time axis (in seconds) to estimate spectral power.
- Integrate power within each frequency band to obtain LF and HF power values.

## Output Format

Write a single JSON file to `/output/hrv_metrics.json` with exactly this structure (values are illustrative):

```json
{
  "sdnn_ms": 45.2,
  "rmssd_ms": 38.1,
  "pnn50_percent": 23.4,
  "mean_hr_bpm": 68.2,
  "lf_power": 1205.3,
  "hf_power": 891.2,
  "lf_hf_ratio": 1.35
}
```

All values must be plain JSON numbers (float or int). Do not include units or strings.

## Environment

- Python 3.11 with `pandas`, `numpy`, and `scipy` available.
- Input: `/data/rr_intervals.csv`
- Output: `/output/hrv_metrics.json`
