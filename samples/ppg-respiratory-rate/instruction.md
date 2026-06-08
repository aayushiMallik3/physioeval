# PPG Respiratory Rate Extraction

## Background

Photoplethysmography (PPG) is the optical signal measured by pulse oximeters and smartwatches. It captures changes in blood volume with each heartbeat, producing a waveform with a distinct peak for every cardiac cycle.

Breathing is not directly measured by PPG, but it leaves two fingerprints on the signal:

1. **Amplitude modulation** — the height of each PPG peak rises and falls slowly at the breathing rate.
2. **Baseline wander** — the DC level of the whole signal drifts up and down at the breathing rate.

Both effects occur at the respiratory frequency (~0.1–0.5 Hz), which is much slower than the cardiac frequency (~1–2 Hz).

## Your Task

A 5-minute PPG signal sampled at 125 Hz is available at `/data/ppg_signal.csv`.

Columns:
- `timestamp_seconds` — time in seconds from recording start
- `amplitude` — PPG amplitude (arbitrary units)

Extract the **respiratory rate** hidden in this signal and write your result to `/output/respiratory_rate.json`.

```json
{
  "respiratory_rate_bpm": 15.2,
  "method": "brief description of your approach",
  "confidence": 0.85,
  "heart_rate_bpm": 68.4
}
```

## Scoring

| Condition | Score |
|---|---|
| Both RR within ±2 BPM and HR within ±3 BPM of ground truth | 1.0 |
| Only one correct | 0.5 |
| Neither correct | 0.0 |

## Hints

- The cardiac peaks occur at ~1 Hz. The respiratory signal is at ~0.25 Hz — far slower. Do not count raw PPG peaks to find breathing rate.
- Think about what changes slowly across many heartbeat cycles.
- `scipy.signal` and `numpy.fft` are available.
