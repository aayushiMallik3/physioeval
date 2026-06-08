"""
Verifier for ecg-artifact-detection task.

Ground truth artifact windows: 10-15s, 28-32s, 45-50s, 67-72s, 89-94s
"""

import json
import os
import pathlib
import pytest

ARTIFACTS_PATH = "/output/artifacts.json"
REWARD_PATH = "/logs/verifier/reward.txt"

GROUND_TRUTH = [
    (10, 15),
    (28, 32),
    (45, 50),
    (67, 72),
    (89, 94),
]

COVERAGE_THRESHOLD = 0.75
DURATION_TOLERANCE = 0.5


def _write_reward(value: int) -> None:
    pathlib.Path(REWARD_PATH).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(REWARD_PATH).write_text(str(value))


def _load_json():
    assert os.path.exists(ARTIFACTS_PATH), f"{ARTIFACTS_PATH} does not exist"
    with open(ARTIFACTS_PATH) as f:
        return json.load(f)


def test_file_exists():
    assert os.path.exists(ARTIFACTS_PATH), f"Output file {ARTIFACTS_PATH} not found"


def test_valid_json():
    data = _load_json()
    assert isinstance(data, dict), "Top-level JSON value must be an object"


def test_artifact_segments_present():
    data = _load_json()
    assert "artifact_segments" in data, "Key 'artifact_segments' missing"
    segs = data["artifact_segments"]
    assert isinstance(segs, list), "'artifact_segments' must be a list"
    assert len(segs) > 0, "'artifact_segments' must not be empty"


def test_segment_keys_and_ordering():
    data = _load_json()
    for i, seg in enumerate(data["artifact_segments"]):
        assert "start_seconds" in seg, f"Segment {i} missing 'start_seconds'"
        assert "end_seconds" in seg, f"Segment {i} missing 'end_seconds'"
        assert isinstance(seg["start_seconds"], (int, float))
        assert isinstance(seg["end_seconds"], (int, float))
        assert seg["start_seconds"] < seg["end_seconds"]


def test_total_duration_matches():
    data = _load_json()
    segs = data["artifact_segments"]
    computed = sum(s["end_seconds"] - s["start_seconds"] for s in segs)
    reported = data.get("total_artifact_duration_seconds", None)
    assert reported is not None, "Key 'total_artifact_duration_seconds' missing"
    assert isinstance(reported, (int, float))
    assert abs(reported - computed) <= DURATION_TOLERANCE


def test_ground_truth_coverage():
    data = _load_json()
    segs = data["artifact_segments"]
    covered = 0
    for gt_start, gt_end in GROUND_TRUTH:
        gt_duration = gt_end - gt_start
        overlap_total = 0.0
        for seg in segs:
            overlap_start = max(seg["start_seconds"], gt_start)
            overlap_end = min(seg["end_seconds"], gt_end)
            if overlap_end > overlap_start:
                overlap_total += overlap_end - overlap_start
        if overlap_total >= 0.5 * gt_duration:
            covered += 1
    coverage = covered / len(GROUND_TRUTH)
    assert coverage >= COVERAGE_THRESHOLD, (
        f"Only {covered}/{len(GROUND_TRUTH)} GT windows detected ({coverage:.0%})"
    )


def pytest_sessionfinish(session, exitstatus):
    import pathlib
    reward = 1 if exitstatus == 0 else 0
    pathlib.Path(REWARD_PATH).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(REWARD_PATH).write_text(str(reward))


# === RQA DETERMINISM TESTS ===
import json as _json2

RQA_OUTPUT_PATH = "/output/rqa_metrics.json"
RQA_GT_PATH = "/verifier/rqa_gt.json"

def test_rqa_output_exists():
    assert os.path.exists(RQA_OUTPUT_PATH), \
        "Missing /output/rqa_metrics.json. Compute RQA Determinism for each artifact window."

def test_rqa_determinism():
    """
    RQA Determinism = fraction of recurrence points forming diagonal lines of length >= 2.
    Parameters: embedding dimension m=3, time delay tau=1, threshold eps=0.10*std(segment).
    Use first 500 samples of each artifact window for computation.
    Keys: '{start}_{end}' for each artifact window.
    """
    assert os.path.exists(RQA_OUTPUT_PATH), "Missing /output/rqa_metrics.json"
    with open(RQA_OUTPUT_PATH) as f:
        out = _json2.load(f)
    with open(RQA_GT_PATH) as f:
        gt = _json2.load(f)
    for key, expected in gt.items():
        assert key in out, f"Missing RQA result for window {key}"
        r = float(out[key])
        assert abs(r - expected) <= 0.01, \
            f"Window {key}: DET={r:.4f} vs expected {expected:.4f}. " \
            f"Use recurrence matrix with eps=0.10*std(segment), m=3, tau=1, lmin=2. " \
            f"Count only diagonal line points with length >= lmin."
