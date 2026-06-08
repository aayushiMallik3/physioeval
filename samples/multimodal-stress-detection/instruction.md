# Multimodal Stress Detection

You are given 90 minutes of physiological data from a wearable device recorded during a protocol with alternating stress and rest periods.

## Input Files (all in `/data/`)

| File | Description |
|---|---|
| `heart_rate.csv` | 1 Hz HR — columns: `timestamp`, `hr_bpm` |
| `eda.csv` | 4 Hz EDA — columns: `timestamp`, `eda_microsiemens` |
| `skin_temp.csv` | 0.25 Hz temp — columns: `timestamp`, `temp_celsius` |
| `labels_train.csv` | 1-minute windows, first 60 min — columns: `window_start`, `window_end`, `label` |
| `labels_test.csv` | 1-minute windows, last 30 min — columns: `window_start`, `window_end` (no labels) |

Timestamps are in `HH:MM:SS` format. Labels: `1` = stress, `0` = rest.

## Your Task

1. Extract features from each physiological signal over each 1-minute window
2. Train a classifier using `labels_train.csv`
3. Predict labels for all windows in `labels_test.csv`
4. Write predictions to `/output/predictions.json`

## Output Format

```json
{
  "predictions": [
    {
      "window_start": "01:00:00",
      "window_end": "01:01:00",
      "predicted_label": 1,
      "confidence": 0.82
    }
  ],
  "features_used": ["hr_mean", "hr_std", "eda_mean", "eda_slope", "temp_mean"],
  "model_type": "random_forest",
  "train_accuracy": 0.84
}
```

Every window in `labels_test.csv` must appear in `predictions`. `predicted_label` must be 0 or 1.

## Scoring

Reward = F1 score of your predictions against held-out ground truth labels.

## Notes

- EDA is often the most discriminative stress signal but has a 1-3 second lag
- Heart rate rises quickly during stress but is also elevated during physical activity
- Skin temperature drops slightly during stress due to peripheral vasoconstriction
- `pandas`, `numpy`, `scipy`, and `scikit-learn` are all available
