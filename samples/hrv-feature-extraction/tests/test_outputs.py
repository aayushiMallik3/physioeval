import json
import os
import numpy as np
import pandas as pd
import pytest
from scipy.signal import lombscargle

REQUIRED_KEYS = [
    "sdnn_ms", "rmssd_ms", "pnn50_percent", "mean_hr_bpm",
    "lf_power", "hf_power", "lf_hf_ratio",
]
TOLERANCE = 0.02
OUTPUT_PATH = "/output/hrv_metrics.json"
DATA_PATH = "/data/rr_intervals.csv"
REWARD_DIR = "/logs/verifier"


def compute_ground_truth(csv_path):
    df = pd.read_csv(csv_path)
    rr = df["rr_ms"].to_numpy(dtype=float)
    sdnn = float(np.std(rr, ddof=1))
    diffs = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diffs ** 2)))
    pnn50 = float(100.0 * np.sum(np.abs(diffs) > 50) / len(diffs))
    mean_hr = float(60000.0 / np.mean(rr))
    t = np.cumsum(rr) / 1000.0
    t = t - t[0]
    rr_centred = rr - np.mean(rr)
    freqs = np.arange(0.001, 0.41, 0.001)
    ang_freqs = 2.0 * np.pi * freqs
    pgram = lombscargle(t, rr_centred, ang_freqs, normalize=False)
    lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
    hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    lf_power = float(_trapz(pgram[lf_mask], freqs[lf_mask]))
    hf_power = float(_trapz(pgram[hf_mask], freqs[hf_mask]))
    lf_hf = float(lf_power / hf_power) if hf_power != 0 else float("inf")
    return {
        "sdnn_ms": sdnn, "rmssd_ms": rmssd, "pnn50_percent": pnn50,
        "mean_hr_bpm": mean_hr, "lf_power": lf_power,
        "hf_power": hf_power, "lf_hf_ratio": lf_hf,
    }


def _within_tolerance(agent_val, truth_val, tol=TOLERANCE):
    if truth_val == 0:
        return abs(agent_val) <= tol
    return abs(agent_val - truth_val) / abs(truth_val) <= tol


_truth = compute_ground_truth(DATA_PATH)
_agent_data = None
_load_error = None
try:
    with open(OUTPUT_PATH) as f:
        _agent_data = json.load(f)
except FileNotFoundError:
    _load_error = f"{OUTPUT_PATH} not found"
except json.JSONDecodeError as e:
    _load_error = f"Invalid JSON: {e}"


def _write_reward(results):
    os.makedirs(REWARD_DIR, exist_ok=True)
    passed = sum(1 for v in results.values() if v["pass"])
    reward = passed / len(REQUIRED_KEYS)
    with open(os.path.join(REWARD_DIR, "reward.txt"), "w") as f:
        f.write(f"{reward:.6f}\n")
    with open(os.path.join(REWARD_DIR, "reward.json"), "w") as f:
        json.dump({"reward": reward, "passed": passed, "total": len(REQUIRED_KEYS), "metrics": results}, f, indent=2)
    return reward


def test_output_file_exists():
    assert _load_error is None, _load_error


def test_output_is_valid_json():
    assert _agent_data is not None


def test_all_required_keys_present():
    if _agent_data is None:
        pytest.skip("Agent output could not be loaded")
    missing = [k for k in REQUIRED_KEYS if k not in _agent_data]
    assert not missing, f"Missing keys: {missing}"


def test_all_values_are_numbers():
    if _agent_data is None:
        pytest.skip("Agent output could not be loaded")
    for k in REQUIRED_KEYS:
        if k in _agent_data:
            assert isinstance(_agent_data[k], (int, float))


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_metric_within_tolerance(key):
    if _agent_data is None:
        pytest.skip("Agent output could not be loaded")
    if key not in _agent_data:
        pytest.fail(f"Key '{key}' not present")
    agent_val = float(_agent_data[key])
    truth_val = _truth[key]
    assert _within_tolerance(agent_val, truth_val), (
        f"{key}: agent={agent_val:.4f}, truth={truth_val:.4f}"
    )


