"""
Verifier for ppg-respiratory-rate task.
Score: 1.0 if both RR and HR correct, 0.5 if one, 0.0 if neither.
"""

import json
import os
import pytest

OUTPUT_PATH = "/output/respiratory_rate.json"
GROUND_TRUTH_RR = 15.0
GROUND_TRUTH_HR = 68.0
RR_TOLERANCE = 0.5
HR_TOLERANCE = 0.5
REWARD_PATH = "/logs/verifier/reward.txt"


@pytest.fixture(scope="module")
def result():
    assert os.path.exists(OUTPUT_PATH), f"Output file not found: {OUTPUT_PATH}"
    with open(OUTPUT_PATH) as f:
        return json.load(f)


def test_output_file_exists():
    assert os.path.exists(OUTPUT_PATH)


def test_output_is_valid_json():
    with open(OUTPUT_PATH) as f:
        data = json.load(f)
    assert isinstance(data, dict)


def test_required_fields(result):
    for field in ("respiratory_rate_bpm", "method", "confidence", "heart_rate_bpm"):
        assert field in result, f"Missing field: '{field}'"


def test_respiratory_rate_type(result):
    assert isinstance(result["respiratory_rate_bpm"], (int, float))


def test_heart_rate_type(result):
    assert isinstance(result["heart_rate_bpm"], (int, float))


def test_confidence_range(result):
    conf = result["confidence"]
    assert isinstance(conf, (int, float))
    assert 0.0 <= conf <= 1.0


def test_method_is_string(result):
    assert isinstance(result["method"], str) and len(result["method"]) > 0


def test_respiratory_rate_accuracy(result):
    rr = result["respiratory_rate_bpm"]
    error = abs(rr - GROUND_TRUTH_RR)
    assert error <= RR_TOLERANCE, (
        f"RR {rr:.2f} BPM is {error:.2f} BPM from ground truth {GROUND_TRUTH_RR}"
    )


def test_heart_rate_accuracy(result):
    hr = result["heart_rate_bpm"]
    error = abs(hr - GROUND_TRUTH_HR)
    assert error <= HR_TOLERANCE, (
        f"HR {hr:.2f} BPM is {error:.2f} BPM from ground truth {GROUND_TRUTH_HR}"
    )


def test_combined_score(result):
    rr_ok = abs(result["respiratory_rate_bpm"] - GROUND_TRUTH_RR) <= RR_TOLERANCE
    hr_ok = abs(result["heart_rate_bpm"] - GROUND_TRUTH_HR) <= HR_TOLERANCE
    score = 1.0 if (rr_ok and hr_ok) else (0.5 if (rr_ok or hr_ok) else 0.0)
    print(f"\nSCORE: {score} (rr_correct={rr_ok}, hr_correct={hr_ok})")
    assert score == 1.0


def pytest_sessionfinish(session, exitstatus):
    try:
        with open(OUTPUT_PATH) as f:
            data = json.load(f)
        rr_ok = abs(data.get("respiratory_rate_bpm", -999) - GROUND_TRUTH_RR) <= RR_TOLERANCE
        hr_ok = abs(data.get("heart_rate_bpm", -999) - GROUND_TRUTH_HR) <= HR_TOLERANCE
        score = 1.0 if (rr_ok and hr_ok) else (0.5 if (rr_ok or hr_ok) else 0.0)
    except Exception:
        score = 0.0
    os.makedirs(os.path.dirname(REWARD_PATH), exist_ok=True)
    with open(REWARD_PATH, "w") as f:
        f.write(str(score))


# === ADDITIONAL HARD TESTS: PPG Peak Interval Spectral Analysis ===
# These require Lomb-Scargle on non-uniformly sampled peak intervals.
# Agents using FFT on interpolated data will fail by ~3000-4000%.

import json as _json

PEAK_SPECTRAL_GT_PATH = "/verifier/ppg_spectral_gt.json"
PEAK_SPECTRAL_OUTPUT_PATH = "/output/peak_spectral.json"

@pytest.fixture(scope="module")
def peak_spectral_output():
    assert os.path.exists(PEAK_SPECTRAL_OUTPUT_PATH), \
        f"Missing /output/peak_spectral.json. Must compute PPG peak interval spectral analysis."
    with open(PEAK_SPECTRAL_OUTPUT_PATH) as f:
        return _json.load(f)

@pytest.fixture(scope="module")
def peak_spectral_gt():
    with open(PEAK_SPECTRAL_GT_PATH) as f:
        return _json.load(f)

def test_peak_spectral_file_exists():
    assert os.path.exists(PEAK_SPECTRAL_OUTPUT_PATH), \
        "Output /output/peak_spectral.json not found. Compute peak interval spectral metrics."

def test_peak_interval_lf_power(peak_spectral_output, peak_spectral_gt):
    r = float(peak_spectral_output["peak_interval_lf_power"])
    e = peak_spectral_gt["peak_interval_lf_power"]
    assert abs(r - e) <= 0.000010, \
        f"peak_interval_lf_power {r:.8f} vs {e:.8f}. " \
        f"Detect PPG peaks, compute inter-peak intervals, apply Lomb-Scargle on actual timestamps."

def test_peak_interval_hf_power(peak_spectral_output, peak_spectral_gt):
    r = float(peak_spectral_output["peak_interval_hf_power"])
    e = peak_spectral_gt["peak_interval_hf_power"]
    assert abs(r - e) <= 0.000020, \
        f"peak_interval_hf_power {r:.8f} vs {e:.8f}. " \
        f"Use Lomb-Scargle with normalize=True on actual peak timestamps, not FFT."

def test_peak_interval_lf_hf_ratio(peak_spectral_output, peak_spectral_gt):
    r = float(peak_spectral_output["peak_interval_lf_hf_ratio"])
    e = peak_spectral_gt["peak_interval_lf_hf_ratio"]
    assert abs(r - e) <= 0.05, \
        f"peak_interval_lf_hf_ratio {r:.4f} vs {e:.4f}."
