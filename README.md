# PhysioEval

PhysioEval is a physiological time-series evaluation suite designed to measure whether frontier models can correctly execute domain-specific biomedical data science workflows.

The benchmark contains five Harbor-format tasks spanning ECG analysis, heart rate variability (HRV), glucose analytics, photoplethysmography (PPG), and multimodal physiological state estimation.

## Motivation

Many frontier models can write functional Python code, load datasets, and produce structured outputs. However, physiological analysis often requires selecting the correct scientific methodology rather than simply implementing a pipeline.

PhysioEval evaluates whether models can apply domain-specific physiological reasoning under deterministic verification.

## Benchmark Overview

| Task                            | Capability                              |
| ------------------------------- | --------------------------------------- |
| ECG Artifact Detection          | Signal quality assessment               |
| HRV Feature Extraction          | Frequency-domain physiological analysis |
| Glucose Anomaly Detection       | Clinical metric computation             |
| PPG Respiratory Rate Estimation | Physiological signal processing         |
| Multimodal Stress Detection     | Physiological state classification      |

## Results

Gemini-3.5-Flash results:

| Task                            | pass@3 |
| ------------------------------- | ------ |
| ECG Artifact Detection          | 0%     |
| HRV Feature Extraction          | 0%     |
| Glucose Anomaly Detection       | 0%     |
| PPG Respiratory Rate Estimation | 0%     |
| Multimodal Stress Detection     | 100%   |

Aggregate pass@3: **20%**

## Key Findings

Three recurring failure modes emerged:

1. Incorrect spectral estimation on unevenly sampled physiological signals.
2. Misapplication of domain-specific physiological scoring formulas.
3. Incorrect parameterization of nonlinear physiological metrics.

These failures suggest that model weaknesses arise primarily from methodology selection rather than coding ability.

## Repository Structure

```text
logs/
├── model trajectories
├── benchmark runs
└── evaluation outputs

samples/
├── ecg-artifact-detection
├── hrv-feature-extraction
├── glucose-anomaly-detection
├── ppg-respiratory-rate
└── multimodal-stress-detection

report/
└── final_report.pdf
```

## Validation

All tasks were validated using:

* Oracle = 1.0
* Nop = 0.0
* Deterministic pytest verifiers
* Fixed random seeds
* Three Gemini trials per task

## Report

See `report/final_report.pdf` for benchmark design decisions, failure analysis, calibration process, and scaling plan.
