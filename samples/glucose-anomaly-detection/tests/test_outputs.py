"""
Verifier for glucose-anomaly-detection task.
Checks 6 criteria; reward = correct_checks / 6.
"""

import json
import os
import pytest
import pandas as pd
import numpy as np

OUTPUT_PATH = "/output/events.json"
DATA_PATH = "/data/glucose.csv"
REWARD_PATH = "/logs/verifier/reward.txt"
TOTAL_CHECKS = 7


def load_glucose():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def _count_sustained_minutes(mask, interval_min, min_readings):
    total = 0
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_readings:
                total += (j - i - 1) * interval_min
            i = j
        else:
            i += 1
    return total


def compute_ground_truth(df):
    g = df["glucose_mgdl"].values
    INTERVAL_MIN = 5
    tir_pct = float(((g >= 70) & (g <= 180)).mean() * 100)
    hypo_minutes = _count_sustained_minutes(g < 70, INTERVAL_MIN, 3)
    hyper_minutes = _count_sustained_minutes(g > 180, INTERVAL_MIN, 6)
    g_smooth = pd.Series(g).rolling(3, center=True, min_periods=1).mean().values
    WINDOW = 3
    THRESHOLD = 3.0
    rapid_fall_count = 0
    rapid_rise_count = 0
    i = 0
    while i <= len(g_smooth) - WINDOW - 1:
        rate = (g_smooth[i + WINDOW] - g_smooth[i]) / (WINDOW * INTERVAL_MIN)
        if rate < -THRESHOLD:
            rapid_fall_count += 1
            i += WINDOW
        elif rate > THRESHOLD:
            rapid_rise_count += 1
            i += WINDOW
        else:
            i += 1
    return {
        "tir_pct": tir_pct,
        "hypo_minutes": hypo_minutes,
        "hyper_minutes": hyper_minutes,
        "rapid_fall_events": rapid_fall_count,
        "rapid_rise_events": rapid_rise_count,
    }


@pytest.fixture(scope="session")
def output_data():
    with open(OUTPUT_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def ground_truth():
    return compute_ground_truth(load_glucose())


def test_check1_valid_json_structure():
    assert os.path.exists(OUTPUT_PATH), f"{OUTPUT_PATH} not found"
    with open(OUTPUT_PATH) as f:
        data = json.load(f)
    assert "events" in data
    assert "summary" in data
    assert isinstance(data["events"], list)
    assert isinstance(data["summary"], dict)


REQUIRED_SUMMARY_FIELDS = [
    "total_hypoglycemia_minutes",
    "total_hyperglycemia_minutes",
    "rapid_fall_events",
    "rapid_rise_events",
    "time_in_range_percent",
]


def test_check2_required_summary_fields(output_data):
    summary = output_data["summary"]
    for field in REQUIRED_SUMMARY_FIELDS:
        assert field in summary, f"Missing: {field}"
        assert isinstance(summary[field], (int, float))


def test_check3_time_in_range(output_data, ground_truth):
    reported = float(output_data["summary"]["time_in_range_percent"])
    expected = ground_truth["tir_pct"]
    assert abs(reported - expected) <= 1.0


def test_check4_hypoglycemia_minutes(output_data, ground_truth):
    reported = float(output_data["summary"]["total_hypoglycemia_minutes"])
    expected = ground_truth["hypo_minutes"]
    assert abs(reported - expected) <= 1


def test_check5_hyperglycemia_minutes(output_data, ground_truth):
    reported = float(output_data["summary"]["total_hyperglycemia_minutes"])
    expected = ground_truth["hyper_minutes"]
    assert abs(reported - expected) <= 2


def test_check6_rapid_rate_counts(output_data, ground_truth):
    assert int(output_data["summary"]["rapid_fall_events"]) == ground_truth["rapid_fall_events"]
    assert int(output_data["summary"]["rapid_rise_events"]) == ground_truth["rapid_rise_events"]


def pytest_sessionfinish(session, exitstatus):
    passed = 0
    try:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            passed = len(reporter.stats.get("passed", []))
    except Exception:
        pass
    reward = round(passed / TOTAL_CHECKS, 4)
    os.makedirs(os.path.dirname(REWARD_PATH), exist_ok=True)
    with open(REWARD_PATH, "w") as f:
        f.write(str(reward))
    print(f"\n[verifier] {passed}/{TOTAL_CHECKS} checks passed — reward: {reward}")


# === M-VALUE TEST (hard metric) ===
import json as _json2

M_VALUE_GT_PATH = "/verifier/glucose_advanced_gt.json"

def test_m_value():
    """
    M-value (Service 1970) = mean(|10 * log10(G / 120)|^3)
    Uses log BASE 10, reference glucose = 120 mg/dL.
    Agents using natural log (np.log) will be off by >1000%.
    """
    assert os.path.exists("/output/glucose_advanced.json"), \
        "Missing /output/glucose_advanced.json. Compute M-value and write to this file."
    with open("/output/glucose_advanced.json") as f:
        out = _json2.load(f)
    with open(M_VALUE_GT_PATH) as f:
        gt = _json2.load(f)
    r = float(out["m_value"])
    e = float(gt["m_value"])
    assert abs(r - e) <= 0.05, \
        f"M-value {r:.4f} vs expected {e:.4f}. " \
        f"Formula: mean(|10 * log10(G / 120)|^3). " \
        f"Use np.log10 (base-10), NOT np.log (natural log). Reference value is 120 mg/dL."
