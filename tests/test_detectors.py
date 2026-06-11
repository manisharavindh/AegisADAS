"""
Unit tests for AegisADAS Detection Modules (Enhanced).
Covers all detection modules including new features:
- Calibration system
- Drowsiness hysteresis
- Yawn multi-signal validation
- PERCLOS computation
- Score momentum
"""

import sys
import os
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from detection.drowsiness_detector import DrowsinessDetector, DrowsinessState
from detection.yawn_detector import YawnDetector
from detection.blink_detector import BlinkDetector
from detection.distraction_detector import DistractionDetector
from detection.attention_scorer import AttentionScorer
from detection.calibration import PerUserCalibrator, CalibrationStatus


# ═══════════════════════════════════════════════════════════
# Drowsiness Detector Tests
# ═══════════════════════════════════════════════════════════

def test_drowsiness_detector_awake():
    """High EAR values should not trigger drowsiness."""
    detector = DrowsinessDetector(ear_threshold=0.22, consecutive_frames_threshold=5)
    for _ in range(10):
        result = detector.update(0.30)
    assert result is False, "Should not be drowsy with high EAR"
    print("  ✓ test_drowsiness_detector_awake")


def test_drowsiness_detector_drowsy():
    """Low EAR values for enough frames should trigger drowsiness."""
    detector = DrowsinessDetector(ear_threshold=0.22, consecutive_frames_threshold=5)
    for _ in range(10):
        result = detector.update(0.15)
    assert result is True, "Should be drowsy after sustained low EAR"
    print("  ✓ test_drowsiness_detector_drowsy")


def test_drowsiness_detector_recovery():
    """Opening eyes should clear drowsiness state."""
    detector = DrowsinessDetector(ear_threshold=0.22, consecutive_frames_threshold=5)
    # Trigger drowsiness
    for _ in range(10):
        detector.update(0.15)
    # Open eyes (above hysteresis upper threshold)
    result = detector.update(0.30)
    assert result is False, "Should recover after eyes open"
    print("  ✓ test_drowsiness_detector_recovery")


def test_drowsiness_hysteresis():
    """EAR hovering near threshold should not cause rapid toggling."""
    detector = DrowsinessDetector(ear_threshold=0.22, consecutive_frames_threshold=5)
    # Trigger drowsiness
    for _ in range(10):
        detector.update(0.15)
    assert detector.is_drowsy is True

    # EAR rises above close threshold but below open threshold (hysteresis zone)
    # open_threshold = 0.22 * 1.2 = 0.264
    for _ in range(5):
        detector.update(0.24)  # Above 0.22 but below 0.264

    # Should STILL be drowsy (haven't exceeded open threshold)
    assert detector.is_drowsy is True, \
        "Should remain drowsy in hysteresis zone"
    print("  ✓ test_drowsiness_hysteresis")


def test_drowsiness_partial_closure():
    """Extended partial closure should trigger early drowsiness."""
    detector = DrowsinessDetector(ear_threshold=0.22, consecutive_frames_threshold=5)
    detector._partial_closure_threshold_frames = 10  # Lower for testing

    # Partial closure: between close_threshold and open_threshold
    for _ in range(15):
        detector.update(0.24)

    assert detector.is_early_drowsy is True, \
        "Extended partial closure should flag early drowsiness"
    print("  ✓ test_drowsiness_partial_closure")


def test_drowsiness_confidence_gating():
    """Low face confidence should not increment closed frames."""
    detector = DrowsinessDetector(ear_threshold=0.22, consecutive_frames_threshold=5)

    # Low EAR but low confidence — should NOT count as closed
    for _ in range(10):
        detector.update(0.10, face_confidence=0.3)

    assert detector.is_drowsy is False, \
        "Low confidence frames should not trigger drowsiness"
    print("  ✓ test_drowsiness_confidence_gating")


def test_drowsiness_detector_reset():
    """Reset should clear all state."""
    detector = DrowsinessDetector()
    for _ in range(30):
        detector.update(0.15)
    detector.reset()
    assert detector.is_drowsy is False
    assert detector.closed_frames == 0
    assert detector.eye_state == DrowsinessState.OPEN
    print("  ✓ test_drowsiness_detector_reset")


# ═══════════════════════════════════════════════════════════
# Yawn Detector Tests
# ═══════════════════════════════════════════════════════════

def test_yawn_detector_no_yawn():
    """Low MAR should not trigger yawn."""
    detector = YawnDetector()
    for _ in range(20):
        result = detector.update(0.3)
    assert result is False, "Should not detect yawn with low MAR"
    print("  ✓ test_yawn_detector_no_yawn")


def test_yawn_detector_yawn():
    """High MAR for enough frames should trigger yawn."""
    detector = YawnDetector()
    detector.mar_threshold = 0.65
    detector.consecutive_frames = 5
    detector._min_peak_hold_ms = 0  # Disable peak hold timing for unit test
    # Simulate gradual yawn (not speech): slowly ramp up then hold
    for i in range(8):
        mar = 0.50 + i * 0.03  # Gradually increase to above threshold
        detector.update(min(mar, 0.85))
    # Hold above threshold for several more frames
    for _ in range(10):
        result = detector.update(0.82)
    assert result is True, "Should detect yawn with sustained high MAR"
    print("  ✓ test_yawn_detector_yawn")


def test_yawn_detector_speech_rejection():
    """Rapid MAR changes (speech) should not trigger yawn."""
    detector = YawnDetector()
    detector.mar_threshold = 0.65
    detector.consecutive_frames = 5

    # Simulate rapid speech-like MAR oscillation
    for i in range(30):
        # Rapid up-down pattern (speech)
        mar = 0.4 + (0.4 if i % 2 == 0 else 0.0)
        detector.update(mar)

    assert detector.is_yawning is False, \
        "Rapid MAR changes (speech) should not trigger yawn"
    print("  ✓ test_yawn_detector_speech_rejection")


def test_yawn_detector_adaptive_threshold():
    """Adaptive threshold should work correctly."""
    detector = YawnDetector()
    detector.set_adaptive_threshold(0.50, baseline_mar=0.25)

    # Below new threshold
    for _ in range(20):
        detector.update(0.45)
    assert detector.is_yawning is False

    # Above new threshold, gradual
    for i in range(15):
        detector.update(0.50 + i * 0.02)
    assert detector.is_yawning is True
    print("  ✓ test_yawn_detector_adaptive_threshold")


def test_yawn_detector_reset():
    """Reset should clear all state."""
    detector = YawnDetector()
    detector.update(0.9)
    detector.reset()
    assert detector.is_yawning is False
    assert detector.open_frames == 0
    print("  ✓ test_yawn_detector_reset")


# ═══════════════════════════════════════════════════════════
# Blink Detector Tests
# ═══════════════════════════════════════════════════════════

def test_blink_detector_blink():
    """A quick eye close and open should register as a blink."""
    detector = BlinkDetector()
    detector.ear_threshold = 0.21
    detector.min_blink_frames = 1
    detector.max_blink_frames = 7

    # Eyes open
    for _ in range(5):
        detector.update(0.30)

    # Eyes close (3 frames)
    for _ in range(3):
        detector.update(0.15)

    # Eyes open — should detect blink
    result = detector.update(0.30)
    assert result is True, "Should detect a blink"
    print("  ✓ test_blink_detector_blink")


def test_blink_detector_no_blink_long_close():
    """A long eye closure should not count as a blink."""
    detector = BlinkDetector()
    detector.max_blink_frames = 7

    for _ in range(5):
        detector.update(0.30)

    # Eyes close for 15 frames (too long for a blink)
    for _ in range(15):
        detector.update(0.15)

    result = detector.update(0.30)
    assert result is False, "Long closure should not be a blink"
    print("  ✓ test_blink_detector_no_blink_long_close")


def test_blink_detector_perclos():
    """PERCLOS should increase when eyes are frequently closed."""
    detector = BlinkDetector()

    # Simulate 50% eyes closed
    for i in range(100):
        if i % 2 == 0:
            detector.update(0.30)  # open
        else:
            detector.update(0.10)  # closed

    perclos = detector.perclos
    assert perclos > 30, f"PERCLOS should be high with 50% closure, got {perclos:.1f}%"
    print("  ✓ test_blink_detector_perclos")


def test_blink_detector_perclos_alert():
    """Eyes mostly open should have low PERCLOS."""
    detector = BlinkDetector()

    # Mostly eyes open
    for _ in range(100):
        detector.update(0.30)

    perclos = detector.perclos
    assert perclos < 5, f"PERCLOS should be low when eyes are open, got {perclos:.1f}%"
    print("  ✓ test_blink_detector_perclos_alert")


# ═══════════════════════════════════════════════════════════
# Distraction Detector Tests
# ═══════════════════════════════════════════════════════════

def test_distraction_looking_forward():
    """Looking forward should not trigger distraction."""
    detector = DistractionDetector()
    head_pose = {"pitch": 0.0, "yaw": 5.0, "roll": 0.0}
    for _ in range(20):
        result = detector.update(head_pose)
    assert result is False, "Forward gaze should not be distracted"
    print("  ✓ test_distraction_looking_forward")


def test_distraction_looking_away():
    """Looking far to the side should trigger distraction."""
    detector = DistractionDetector()
    detector.yaw_threshold = 35.0
    detector.duration_frames = 5
    detector._glance_allowance_seconds = 0.0  # Disable glance for test
    head_pose = {"pitch": 0.0, "yaw": 45.0, "roll": 0.0}
    for _ in range(10):
        result = detector.update(head_pose)
    assert result is True, "Side gaze should trigger distraction"
    assert detector.distraction_type == "left"
    print("  ✓ test_distraction_looking_away")


def test_distraction_looking_down():
    """Looking down should trigger distraction."""
    detector = DistractionDetector()
    detector.pitch_down_threshold = -25.0
    detector.duration_frames = 5
    detector._glance_allowance_seconds = 0.0  # Disable glance for test
    head_pose = {"pitch": -35.0, "yaw": 0.0, "roll": 0.0}
    for _ in range(10):
        result = detector.update(head_pose)
    assert result is True, "Looking down should trigger distraction"
    assert detector.distraction_type == "down"
    print("  ✓ test_distraction_looking_down")


def test_distraction_none_pose():
    """No head pose data should not trigger distraction."""
    detector = DistractionDetector()
    result = detector.update(None)
    assert result is False, "No head pose should not be distracted"
    print("  ✓ test_distraction_none_pose")


def test_distraction_smoothing():
    """Head pose smoothing should reduce jitter."""
    detector = DistractionDetector()
    # Send jittery data
    for i in range(20):
        noisy_yaw = 5.0 + (3.0 if i % 2 == 0 else -3.0)
        detector.update({"pitch": 0, "yaw": noisy_yaw, "roll": 0})

    # Smoothed yaw should be near 5.0, not jittering
    smoothed = detector.smoothed_pose["yaw"]
    assert abs(smoothed - 5.0) < 2.0, \
        f"Smoothed yaw should be near 5.0, got {smoothed:.1f}"
    print("  ✓ test_distraction_smoothing")


# ═══════════════════════════════════════════════════════════
# Attention Scorer Tests
# ═══════════════════════════════════════════════════════════

def test_attention_scorer_fully_alert():
    """All good signals should produce high score."""
    scorer = AttentionScorer()
    for _ in range(50):
        score = scorer.update(
            ear=0.30, mar=0.2, is_yawning=False, is_distracted=False,
            blinks_per_minute=17, is_abnormal_blink_rate=False
        )
    assert score > 80, f"Should be ALERT, got score={score:.1f}"
    assert scorer.level == "ALERT"
    print("  ✓ test_attention_scorer_fully_alert")


def test_attention_scorer_drowsy():
    """Drowsy signals should produce low score."""
    scorer = AttentionScorer()
    for _ in range(100):
        score = scorer.update(
            ear=0.10, mar=0.8, is_yawning=True, is_distracted=True,
            blinks_per_minute=35, is_abnormal_blink_rate=True
        )
    assert score < 30, f"Should be WARNING/CRITICAL, got score={score:.1f}"
    print("  ✓ test_attention_scorer_drowsy")


def test_attention_scorer_momentum():
    """Score should recover slowly from low values (momentum)."""
    scorer = AttentionScorer()

    # Drive score down
    for _ in range(80):
        scorer.update(
            ear=0.10, mar=0.8, is_yawning=True, is_distracted=True,
            blinks_per_minute=35, is_abnormal_blink_rate=True
        )
    low_score = scorer.score
    assert low_score < 30, f"Score should be low, got {low_score:.1f}"

    # Now send good signals — score should recover SLOWLY
    for _ in range(10):
        scorer.update(
            ear=0.30, mar=0.2, is_yawning=False, is_distracted=False,
            blinks_per_minute=17, is_abnormal_blink_rate=False
        )
    recovery_score = scorer.score

    # Should NOT have jumped back to >80 in just 10 frames
    assert recovery_score < 70, \
        f"Score should recover slowly, got {recovery_score:.1f} after 10 frames"
    print("  ✓ test_attention_scorer_momentum")


def test_attention_scorer_perclos():
    """PERCLOS should affect attention score when enabled."""
    scorer = AttentionScorer()
    scorer.enable_perclos(weight=0.30)

    # High PERCLOS (drowsy) should lower score
    for _ in range(50):
        score_drowsy = scorer.update(
            ear=0.28, mar=0.2, is_yawning=False, is_distracted=False,
            blinks_per_minute=17, is_abnormal_blink_rate=False,
            perclos=25.0  # High PERCLOS
        )

    scorer.reset()

    # Low PERCLOS (alert) should have higher score
    for _ in range(50):
        score_alert = scorer.update(
            ear=0.28, mar=0.2, is_yawning=False, is_distracted=False,
            blinks_per_minute=17, is_abnormal_blink_rate=False,
            perclos=3.0  # Low PERCLOS
        )

    assert score_alert > score_drowsy, \
        f"Low PERCLOS ({score_alert:.1f}) should score higher than high PERCLOS ({score_drowsy:.1f})"
    print("  ✓ test_attention_scorer_perclos")


def test_attention_scorer_reset():
    """Reset should return to full alert."""
    scorer = AttentionScorer()
    for _ in range(20):
        scorer.update(
            ear=0.10, mar=0.8, is_yawning=True, is_distracted=True,
            blinks_per_minute=35, is_abnormal_blink_rate=True
        )
    scorer.reset()
    assert scorer.score == 100.0
    assert scorer.level == "ALERT"
    print("  ✓ test_attention_scorer_reset")


# ═══════════════════════════════════════════════════════════
# Calibration Tests
# ═══════════════════════════════════════════════════════════

def test_calibration_standard():
    """Standard EAR baseline should produce correct thresholds."""
    calibrator = PerUserCalibrator()
    calibrator.calibration_frames = 20

    for _ in range(25):
        calibrator.update(0.28, 0.30)

    assert calibrator.status == CalibrationStatus.READY
    assert abs(calibrator.baseline_ear - 0.28) < 0.02
    assert calibrator.ear_threshold < 0.28
    assert calibrator.glasses_detected is False
    print("  ✓ test_calibration_standard")


def test_calibration_small_eyes():
    """Small eye baseline should still produce working thresholds."""
    calibrator = PerUserCalibrator()
    calibrator.calibration_frames = 20

    # Simulate small eyes (East Asian baseline ~0.18)
    for _ in range(25):
        calibrator.update(0.18, 0.25)

    assert calibrator.status == CalibrationStatus.READY
    assert calibrator.small_eyes_detected is True
    # Threshold should be proportionally lower
    assert calibrator.ear_threshold < 0.18
    assert calibrator.ear_threshold > 0.08  # Not impossibly low
    print("  ✓ test_calibration_small_eyes")


def test_calibration_glasses_detection():
    """High EAR variance should flag glasses."""
    calibrator = PerUserCalibrator()
    calibrator.calibration_frames = 30
    # Lower the variance threshold to make detection easier in tests
    calibrator.glasses_variance_threshold = 0.001

    # Simulate glasses jitter: deterministic high-variance pattern
    for i in range(35):
        # Alternating high/low with ±0.04 swing
        offset = 0.04 if i % 2 == 0 else -0.04
        noisy_ear = 0.25 + offset
        calibrator.update(noisy_ear, 0.30)

    assert calibrator.status == CalibrationStatus.READY
    assert calibrator.glasses_detected is True
    # Temporal window should be widened
    assert calibrator.ear_temporal_window >= 5
    print("  ✓ test_calibration_glasses_detection")


def test_calibration_failed():
    """Too few valid samples should fail calibration."""
    calibrator = PerUserCalibrator()
    calibrator.calibration_frames = 20

    # Send invalid data (very low EAR = likely detection errors)
    for _ in range(25):
        calibrator.update(0.02, 0.30, face_confidence=0.3)

    assert calibrator.status == CalibrationStatus.FAILED
    print("  ✓ test_calibration_failed")


# ═══════════════════════════════════════════════════════════
# Run All Tests
# ═══════════════════════════════════════════════════════════

def run_all_tests():
    tests = [
        ("Drowsiness Detector", [
            test_drowsiness_detector_awake,
            test_drowsiness_detector_drowsy,
            test_drowsiness_detector_recovery,
            test_drowsiness_hysteresis,
            test_drowsiness_partial_closure,
            test_drowsiness_confidence_gating,
            test_drowsiness_detector_reset,
        ]),
        ("Yawn Detector", [
            test_yawn_detector_no_yawn,
            test_yawn_detector_yawn,
            test_yawn_detector_speech_rejection,
            test_yawn_detector_adaptive_threshold,
            test_yawn_detector_reset,
        ]),
        ("Blink Detector", [
            test_blink_detector_blink,
            test_blink_detector_no_blink_long_close,
            test_blink_detector_perclos,
            test_blink_detector_perclos_alert,
        ]),
        ("Distraction Detector", [
            test_distraction_looking_forward,
            test_distraction_looking_away,
            test_distraction_looking_down,
            test_distraction_none_pose,
            test_distraction_smoothing,
        ]),
        ("Attention Scorer", [
            test_attention_scorer_fully_alert,
            test_attention_scorer_drowsy,
            test_attention_scorer_momentum,
            test_attention_scorer_perclos,
            test_attention_scorer_reset,
        ]),
        ("Calibration", [
            test_calibration_standard,
            test_calibration_small_eyes,
            test_calibration_glasses_detection,
            test_calibration_failed,
        ]),
    ]

    total = 0
    passed = 0
    failed = 0

    print("\n" + "=" * 55)
    print("  AEGIS ADAS — Unit Tests (Enhanced)")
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
