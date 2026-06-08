"""
Harbor verifier for multimodal-stress-detection.
Reward = F1 score vs ground-truth labels.
"""

import json
import os
import pytest
import pandas as pd
from sklearn.metrics import f1_score

PREDICTIONS_PATH = "/output/predictions.json"
GROUND_TRUTH_PATH = "/data/labels_test_ground_truth.csv"
TEST_WINDOWS_PATH = "/data/labels_test.csv"
REWARD_PATH = "/logs/verifier/reward.txt"


def load_predictions():
    with open(PREDICTIONS_PATH) as f:
        return json.load(f)

def test_predictions_file_exists():
    assert os.path.exists(PREDICTIONS_PATH)

def test_predictions_valid_json():
    data = load_predictions()
    assert isinstance(data, dict)
    assert "predictions" in data

def test_predictions_have_required_fields():
    data = load_predictions()
    required = {"window_start", "window_end", "predicted_label"}
    for i, pred in enumerate(data["predictions"]):
        missing = required - pred.keys()
        assert not missing
        assert pred["predicted_label"] in (0, 1)

def test_predictions_cover_all_test_windows():
    data = load_predictions()
    test_windows = pd.read_csv(TEST_WINDOWS_PATH)
    predicted_keys = {(p["window_start"], p["window_end"]) for p in data["predictions"]}
    expected_keys = set(zip(test_windows["window_start"].astype(str), test_windows["window_end"].astype(str)))
    missing = expected_keys - predicted_keys
    assert not missing

def test_metadata_fields_present():
    data = load_predictions()
    assert "features_used" in data
    assert "model_type" in data
    assert "train_accuracy" in data

def test_f1_score():
    data = load_predictions()
    gt = pd.read_csv(GROUND_TRUTH_PATH)
    pred_map = {(p["window_start"], p["window_end"]): int(p["predicted_label"]) for p in data["predictions"]}
    y_true, y_pred = [], []
    for _, row in gt.iterrows():
        key = (str(row["window_start"]), str(row["window_end"]))
        if key in pred_map:
            y_true.append(int(row["label"]))
            y_pred.append(pred_map[key])
    assert len(y_true) > 0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    assert f1 >= 0.85

def pytest_sessionfinish(session, exitstatus):
    try:
        data = load_predictions()
        gt = pd.read_csv(GROUND_TRUTH_PATH)
        pred_map = {(p["window_start"], p["window_end"]): int(p["predicted_label"]) for p in data["predictions"]}
        y_true, y_pred = [], []
        for _, row in gt.iterrows():
            key = (str(row["window_start"]), str(row["window_end"]))
            if key in pred_map:
                y_true.append(int(row["label"]))
                y_pred.append(pred_map[key])
        f1 = f1_score(y_true, y_pred, zero_division=0) if y_true else 0.0
    except Exception:
        f1 = 0.0
    os.makedirs(os.path.dirname(REWARD_PATH), exist_ok=True)
    with open(REWARD_PATH, "w") as f:
        f.write(f"{f1:.6f}")
