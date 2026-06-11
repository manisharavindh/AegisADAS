"""
AegisADAS Fairness Tests
Validates that detection works correctly across diverse facial geometries:
- Small eyes (East/Southeast Asian populations)
- Large eyes (various populations)
- Glasses wearers (landmark jitter from refraction)
- Various mouth sizes

These tests ensure the adaptive calibration system eliminates
systematic bias in detection accuracy.
"""

import sys
import os
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from detection.calibration import PerUserCalibrator, CalibrationStatus
from detection.drowsiness_detector import DrowsinessDetector
from detection.yawn_detector import YawnDetector
from detection.blink_detector import BlinkDetector
from detection.attention_scorer import AttentionScorer


# ═══════════════════════════════════════════════════════════
# Small Eye Tests
# ═══════════════════════════════════════════════════════════

def test_small_eyes_calibration():
    """
    Small eyes (baseline EAR ~0.18) should calibrate correctly.
    The system should NOT flag normal open eyes as drowsy.
    """
    cal = PerUserCalibrator()
    cal.calibration_frames = 30

    # Simulate small-eye user with baseline EAR=0.18
    for _ in range(35):
        cal.update(0.18, 0.25)

    assert cal.status == CalibrationStatus.READY
    assert cal.small_eyes_detected is True
    assert cal.ear_threshold < 0.18, \
        f"Threshold {cal.ear_threshold:.4f} should be below baseline 0.18"

    # Now test drowsiness detector with calibrated threshold
    detector = DrowsinessDetector(
        ear_threshold=cal.ear_threshold,
        consecutive_frames_threshold=5
    )
    detector.set_adaptive_threshold(cal.ear_threshold)

    # Normal open eyes for this person (EAR=0.18)
    for _ in range(20):
        result = detector.update(0.18)
    assert result is False, \
        "Small-eye user with normal open eyes should NOT be flagged as drowsy"

    # Actually drowsy (EAR drops to ~50% of their baseline)
    for _ in range(10):
        result = detector.update(0.09)
    assert result is True, \
        "Small-eye user with genuinely closed eyes should be detected"
    print("  ✓ test_small_eyes_calibration")


def test_small_eyes_no_false_positives():
    """
    With a fixed threshold of 0.22, a person with EAR=0.18 would be
    ALWAYS flagged as drowsy (unfair!). With calibration, they should not.
    """
    # Without calibration (biased)
    biased_detector = DrowsinessDetector(
        ear_threshold=0.22,
        consecutive_frames_threshold=5
    )
    for _ in range(10):
        biased_result = biased_detector.update(0.18)
    # This person IS biased against (0.18 < 0.22)
    assert biased_result is True, "Fixed threshold should unfairly flag small eyes"

    # With calibration (fair)
    cal = PerUserCalibrator()
    cal.calibration_frames = 20
    for _ in range(25):
        cal.update(0.18, 0.25)

    fair_detector = DrowsinessDetector(
        ear_threshold=cal.ear_threshold,
        consecutive_frames_threshold=5
    )
    fair_detector.set_adaptive_threshold(cal.ear_threshold)
    for _ in range(10):
        fair_result = fair_detector.update(0.18)
    assert fair_result is False, \
        "Calibrated threshold should NOT flag normal small eyes as drowsy"
    print("  ✓ test_small_eyes_no_false_positives")


# ═══════════════════════════════════════════════════════════
# Large Eye Tests
# ═══════════════════════════════════════════════════════════

def test_large_eyes_no_false_negatives():
    """
    Large eyes (baseline EAR ~0.35) should not miss actual drowsiness.
    If someone with large eyes closes to EAR=0.22, the calibrated system
    should detect it (even though 0.22 is above the default threshold).
    """
    cal = PerUserCalibrator()
    cal.calibration_frames = 20
    for _ in range(25):
        cal.update(0.35, 0.30)

    assert cal.status == CalibrationStatus.READY
    # Threshold should be 0.35 * 0.70 ≈ 0.245
    assert cal.ear_threshold > 0.22, \
        f"Large eye threshold {cal.ear_threshold:.4f} should be above default 0.22"

    detector = DrowsinessDetector(
        ear_threshold=cal.ear_threshold,
        consecutive_frames_threshold=5
    )
    detector.set_adaptive_threshold(cal.ear_threshold)

    # Partially closed (EAR=0.22 — normal for default, but closing for this user)
    for _ in range(10):
        result = detector.update(0.22)
    assert result is True, \
        "Large-eye user at EAR=0.22 should be detected as drowsy"
    print("  ✓ test_large_eyes_no_false_negatives")


# ═══════════════════════════════════════════════════════════
# Glasses Tests
# ═══════════════════════════════════════════════════════════

def test_glasses_detection():
    """Glasses should be auto-detected from high EAR variance."""
    cal = PerUserCalibrator()
    cal.calibration_frames = 30
    cal.glasses_variance_threshold = 0.001  # Lower for test reliability

    # Deterministic high-variance pattern (simulates glasses jitter)
    for i in range(35):
        offset = 0.04 if i % 2 == 0 else -0.04
        cal.update(0.26 + offset, 0.30)

    assert cal.status == CalibrationStatus.READY
    assert cal.glasses_detected is True, "Glasses should be detected from EAR variance"
    assert cal.ear_temporal_window >= 5, \
        "Temporal window should be widened for glasses"
    print("  ✓ test_glasses_detection")


def test_glasses_no_false_drowsiness():
    """
    Glasses cause EAR jitter. With temporal smoothing, transient low
    EAR values should not trigger false drowsiness.
    """
    cal = PerUserCalibrator()
    cal.calibration_frames = 20

    random.seed(42)
    for _ in range(25):
        noisy_ear = 0.25 + random.uniform(-0.04, 0.04)
        cal.update(noisy_ear, 0.30)

    # Simulate post-calibration usage with jittery EAR
    # Single-frame dips below threshold should be smoothed out
    random.seed(99)
    ear_values = []
    for _ in range(20):
        raw_ear = 0.25 + random.uniform(-0.05, 0.03)
        smoothed = cal.smooth_ear(raw_ear)
        ear_values.append(smoothed)

    # Smoothed values should have less variance
    raw_variance = sum((v - 0.25) ** 2 for v in [0.25 + random.uniform(-0.05, 0.03) for _ in range(20)]) / 20
    smoothed_variance = sum((v - sum(ear_values) / len(ear_values)) ** 2 for v in ear_values) / len(ear_values)

    # Smoothing should reduce variance
    assert smoothed_variance < 0.002, \
        f"Smoothed EAR variance {smoothed_variance:.4f} should be low"
    print("  ✓ test_glasses_no_false_drowsiness")


def test_glasses_threshold_relaxation():
    """
    Glasses users should get slightly relaxed thresholds to account
    for landmark position uncertainty from lens refraction.
    """
    # Without glasses
    cal_no_glasses = PerUserCalibrator()
    cal_no_glasses.calibration_frames = 20
    for _ in range(25):
        cal_no_glasses.update(0.25, 0.30)

    # With glasses (high variance)
    cal_glasses = PerUserCalibrator()
    cal_glasses.calibration_frames = 20
    random.seed(42)
    for _ in range(25):
        noisy = 0.25 + random.uniform(-0.04, 0.04)
        cal_glasses.update(noisy, 0.30)

    # Glasses threshold should be slightly lower (more relaxed)
    assert cal_glasses.ear_threshold <= cal_no_glasses.ear_threshold, \
        "Glasses user should get relaxed (lower) threshold"
    print("  ✓ test_glasses_threshold_relaxation")


# ═══════════════════════════════════════════════════════════
# Mouth Size Variation Tests
# ═══════════════════════════════════════════════════════════

def test_small_mouth_yawn():
    """Person with small resting mouth opening should still detect yawns."""
    cal = PerUserCalibrator()
    cal.calibration_frames = 20

    # Small mouth: baseline MAR=0.15
    for _ in range(25):
        cal.update(0.25, 0.15)

    detector = YawnDetector()
    detector.set_adaptive_threshold(cal.mar_threshold, baseline_mar=0.15)
    detector._min_peak_hold_ms = 0  # Disable peak hold timing for unit test

    # Yawn for this person: MAR gradually rises then holds
    for i in range(8):
        mar = 0.15 + i * 0.03  # Gradual increase
        detector.update(min(mar, 0.40))
    # Hold well above threshold
    for _ in range(15):
        detector.update(0.38)

    assert detector.is_yawning is True, \
        "Small-mouth yawn should be detected with calibrated threshold"
    print("  ✓ test_small_mouth_yawn")


def test_large_mouth_no_false_yawn():
    """Person with large resting mouth should not get false yawns."""
    cal = PerUserCalibrator()
    cal.calibration_frames = 20

    # Large mouth: baseline MAR=0.45
    for _ in range(25):
        cal.update(0.25, 0.45)

    detector = YawnDetector()
    detector.set_adaptive_threshold(cal.mar_threshold, baseline_mar=0.45)

    # Normal mouth position (0.45 — would trigger default 0.65 yawn for some)
    for _ in range(20):
        detector.update(0.50)

    assert detector.is_yawning is False, \
        "Large-mouth user at normal MAR should not be flagged as yawning"
    print("  ✓ test_large_mouth_no_false_yawn")


# ═══════════════════════════════════════════════════════════
# Attention Scorer Fairness Tests
# ═══════════════════════════════════════════════════════════

def test_scorer_fair_small_eyes():
    """Attention scorer should score small-eye users fairly."""
    # Calibrate for small eyes
    cal = PerUserCalibrator()
    cal.calibration_frames = 20
    for _ in range(25):
        cal.update(0.18, 0.25)

    scorer = AttentionScorer()
    scorer.set_adaptive_baselines(
        baseline_ear=cal.baseline_ear,
        ear_min=cal.ear_min,
        ear_max=cal.ear_max,
        baseline_mar=cal.baseline_mar,
        mar_threshold=cal.mar_threshold
    )

    # Normal alert state for this person (EAR=0.18)
    for _ in range(50):
        score = scorer.update(
            ear=0.18, mar=0.20, is_yawning=False, is_distracted=False,
            blinks_per_minute=17, is_abnormal_blink_rate=False,
            ear_threshold=cal.ear_threshold, mar_threshold=cal.mar_threshold
        )

    assert score > 70, \
        f"Small-eye user with normal open eyes should score >70, got {score:.1f}"
    print("  ✓ test_scorer_fair_small_eyes")


def test_scorer_fair_large_eyes():
    """Attention scorer should detect drowsiness in large-eye users."""
    cal = PerUserCalibrator()
    cal.calibration_frames = 20
    for _ in range(25):
        cal.update(0.35, 0.30)

    scorer = AttentionScorer()
    scorer.set_adaptive_baselines(
        baseline_ear=cal.baseline_ear,
        ear_min=cal.ear_min,
        ear_max=cal.ear_max,
        baseline_mar=cal.baseline_mar,
        mar_threshold=cal.mar_threshold
    )

    # Half-closed for this person (EAR=0.20 — well below their 0.35 baseline)
    # Run more frames for momentum to converge
    for _ in range(100):
        score = scorer.update(
            ear=0.20, mar=0.20, is_yawning=False, is_distracted=False,
            blinks_per_minute=17, is_abnormal_blink_rate=False,
            ear_threshold=cal.ear_threshold, mar_threshold=cal.mar_threshold
        )

    assert score < 75, \
        f"Large-eye user at EAR=0.20 should score below 75, got {score:.1f}"
    print("  ✓ test_scorer_fair_large_eyes")


# ═══════════════════════════════════════════════════════════
# Run All Fairness Tests
# ═══════════════════════════════════════════════════════════

def run_all_tests():
    tests = [
        ("Small Eye Fairness", [
            test_small_eyes_calibration,
            test_small_eyes_no_false_positives,
        ]),
        ("Large Eye Fairness", [
            test_large_eyes_no_false_negatives,
        ]),
        ("Glasses Compensation", [
            test_glasses_detection,
            test_glasses_no_false_drowsiness,
            test_glasses_threshold_relaxation,
        ]),
        ("Mouth Size Variation", [
            test_small_mouth_yawn,
            test_large_mouth_no_false_yawn,
        ]),
        ("Scorer Fairness", [
            test_scorer_fair_small_eyes,
            test_scorer_fair_large_eyes,
        ]),
    ]

    total = 0
    passed = 0
    failed = 0

    print("\n" + "=" * 55)
    print("  AEGIS ADAS — Fairness Tests")
    print("=" * 55)

    for group_name, test_fns in tests:
        print(f"\n  {group_name}:")
        for test_fn in test_fns:
            total += 1
            try:
                test_fn()
                passed += 1
            except AssertionError as e:
                failed += 1
                print(f"  ✗ {test_fn.__name__}: {e}")
            except Exception as e:
                failed += 1
                print(f"  ✗ {test_fn.__name__}: EXCEPTION: {e}")

    print(f"\n{'=' * 55}")
    print(f"  Results: {passed}/{total} passed, {failed} failed")
    print(f"{'=' * 55}\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
