#!/usr/bin/env bash
set -euo pipefail

mkdir -p /output

python3 - <<'PYEOF'
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

HR_PATH = "/data/heart_rate.csv"
EDA_PATH = "/data/eda.csv"
TEMP_PATH = "/data/skin_temp.csv"
TRAIN_LABELS = "/data/labels_train.csv"
TEST_WINDOWS = "/data/labels_test.csv"
OUTPUT_PATH = "/output/predictions.json"


def parse_timestamp(ts):
    parts = str(ts).split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def load_signal(path, time_col, value_col):
    df = pd.read_csv(path)
    df["t_sec"] = df[time_col].apply(parse_timestamp)
    return df[["t_sec", value_col]].sort_values("t_sec").reset_index(drop=True)


def slope(values):
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    return float(linregress(x, values).slope)


def extract_features(ws, we, hr, eda, temp):
    def window(df, col, t0, t1):
        return df.loc[(df["t_sec"] >= t0) & (df["t_sec"] < t1), col].values

    def stats(vals, prefix):
        if len(vals) == 0:
            return {f"{prefix}_{k}": np.nan for k in ["mean","std","min","max","slope"]}
        return {
            f"{prefix}_mean": float(np.mean(vals)),
            f"{prefix}_std": float(np.std(vals)),
            f"{prefix}_min": float(np.min(vals)),
            f"{prefix}_max": float(np.max(vals)),
            f"{prefix}_slope": slope(vals),
        }

    hr_vals = window(hr, "hr_bpm", ws, we)
    eda_vals = window(eda, "eda_microsiemens", ws - 3.0, we + 3.0)
    temp_vals = window(temp, "temp_celsius", ws, we)

    feats = {}
    feats.update(stats(hr_vals, "hr"))
    feats.update(stats(eda_vals, "eda"))
    feats.update(stats(temp_vals, "temp"))
    feats["eda_hr_ratio"] = feats["eda_mean"] / max(feats.get("hr_mean", 1.0) or 1.0, 1.0)
    return feats


FEATURE_NAMES = [
    "hr_mean","hr_std","hr_min","hr_max","hr_slope",
    "eda_mean","eda_std","eda_min","eda_max","eda_slope",
    "temp_mean","temp_std","temp_min","temp_max","temp_slope",
    "eda_hr_ratio",
]


def build_matrix(windows_df, hr, eda, temp):
    rows = []
    for _, row in windows_df.iterrows():
        ws = parse_timestamp(row["window_start"])
        we = parse_timestamp(row["window_end"])
        feats = extract_features(ws, we, hr, eda, temp)
        rows.append([feats.get(f, np.nan) for f in FEATURE_NAMES])
    X = np.array(rows, dtype=float)
    for i in range(X.shape[1]):
        col = X[:, i]
        mask = np.isnan(col)
        if mask.any():
            col[mask] = np.nanmedian(col) or 0.0
        X[:, i] = col
    return X


hr = load_signal(HR_PATH, "timestamp", "hr_bpm")
eda = load_signal(EDA_PATH, "timestamp", "eda_microsiemens")
temp = load_signal(TEMP_PATH, "timestamp", "temp_celsius")
train_df = pd.read_csv(TRAIN_LABELS)
test_df = pd.read_csv(TEST_WINDOWS)

X_train = build_matrix(train_df, hr, eda, temp)
y_train = train_df["label"].values

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)),
])
clf.fit(X_train, y_train)
train_acc = float(accuracy_score(y_train, clf.predict(X_train)))

X_test = build_matrix(test_df, hr, eda, temp)
test_preds = clf.predict(X_test)
test_proba = clf.predict_proba(X_test)
confidences = test_proba[np.arange(len(test_preds)), test_preds]

predictions = []
for i, (_, row) in enumerate(test_df.iterrows()):
    predictions.append({
        "window_start": str(row["window_start"]),
        "window_end": str(row["window_end"]),
        "predicted_label": int(test_preds[i]),
        "confidence": round(float(confidences[i]), 4),
    })

output = {
    "predictions": predictions,
    "features_used": FEATURE_NAMES,
    "model_type": "random_forest",
    "train_accuracy": round(train_acc, 4),
}

os.makedirs("/output", exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)
print(f"Wrote {len(predictions)} predictions. Train accuracy: {train_acc:.4f}")
PYEOF
