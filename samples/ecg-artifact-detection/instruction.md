# ECG Artifact Detection

You are given a real-world ECG (electrocardiogram) signal that has been contaminated by motion artifact noise. The signal is pre-loaded at `/data/ecg_signal.csv`.

## Data Format

The CSV file has two columns:
- `timestamp`: time in seconds
- `amplitude`: signal amplitude in millivolts (mV)

## Your Task

Write a Python script that:

1. Loads the ECG signal from `/data/ecg_signal.csv`
2. Identifies all time segments where motion artifact noise is present
3. Saves results to `/output/artifacts.json`

## Output Format

Your script must write `/output/artifacts.json` with exactly this structure:

```json
{
  "artifact_segments": [
    {"start_seconds": 10.2, "end_seconds": 14.7},
    {"start_seconds": 28.1, "end_seconds": 31.4}
  ],
  "method_used": "description of your detection method",
  "total_artifact_duration_seconds": 7.8
}
```

- `artifact_segments`: a list of detected artifact windows, each with `start_seconds` and `end_seconds`
- `method_used`: a plain-language description of the algorithm you used
- `total_artifact_duration_seconds`: the sum of all segment durations (end - start), rounded to 2 decimal places

## Detection Approaches

You may use any signal processing method you find appropriate, for example:

- Amplitude thresholding: flag windows where absolute amplitude exceeds a threshold
- Variance / RMS analysis: flag windows with abnormally high variance in a sliding window
- Frequency domain: flag windows dominated by high-frequency noise via FFT or wavelet analysis
- Baseline wander + high-frequency: combine multiple criteria

## Requirements

- Create `/output/` directory if it does not exist
- The `artifact_segments` list must not be empty
- Each segment must satisfy `start_seconds < end_seconds`
- `total_artifact_duration_seconds` must equal the sum of `(end - start)` for all segments

The signal is 120 seconds long, sampled at 360 Hz. Motion artifacts in this recording appear as bursts of high-amplitude, high-frequency noise superimposed on the underlying cardiac waveform.
