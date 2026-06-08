"""
Unit tests for AegisADAS Detection Modules.
"""

import sys
import os
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from detection.drowsiness_detector import DrowsinessDetector
from detection.yawn_detector import YawnDetector
from detection.blink_detector import BlinkDetector
from detection.distraction_detector import DistractionDetector
from detection.attention_scorer import AttentionScorer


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
    # Open eyes
    result = detector.update(0.30)
    assert result is False, "Should recover after eyes open"
    print("  ✓ test_drowsiness_detector_recovery")


def test_drowsiness_detector_reset():
    """Reset should clear all state."""
    detector = DrowsinessDetector()
    for _ in range(30):
        detector.update(0.15)
    detector.reset()
    assert detector.is_drowsy is False
    assert detector.closed_frames == 0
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
    for _ in range(10):
        result = detector.update(0.8)
    assert result is True, "Should detect yawn with sustained high MAR"
    print("  ✓ test_yawn_detector_yawn")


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


# ═══════════════════════════════════════════════════════════
# Attention Scorer Tests
# ═══════════════════════════════════════════════════════════

def test_attention_scorer_fully_alert():
    """All good signals should produce high score."""
    scorer = AttentionScorer()
    for _ in range(20):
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
    for _ in range(50):
        score = scorer.update(
            ear=0.10, mar=0.8, is_yawning=True, is_distracted=True,
            blinks_per_minute=35, is_abnormal_blink_rate=True
        )
    assert score < 30, f"Should be WARNING/CRITICAL, got score={score:.1f}"
    print("  ✓ test_attention_scorer_drowsy")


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
# Run All Tests
# ═══════════════════════════════════════════════════════════

def run_all_tests():
    tests = [
        ("Drowsiness Detector", [
            test_drowsiness_detector_awake,
            test_drowsiness_detector_drowsy,
            test_drowsiness_detector_recovery,
            test_drowsiness_detector_reset,
        ]),
        ("Yawn Detector", [
            test_yawn_detector_no_yawn,
            test_yawn_detector_yawn,
            test_yawn_detector_reset,
        ]),
        ("Blink Detector", [
            test_blink_detector_blink,
            test_blink_detector_no_blink_long_close,
        ]),
        ("Distraction Detector", [
            test_distraction_looking_forward,
            test_distraction_looking_away,
            test_distraction_looking_down,
            test_distraction_none_pose,
        ]),
        ("Attention Scorer", [
            test_attention_scorer_fully_alert,
            test_attention_scorer_drowsy,
            test_attention_scorer_reset,
        ]),
    ]

    total = 0
    passed = 0
    failed = 0

    print("\n" + "=" * 55)
    print("  AEGIS ADAS — Unit Tests")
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
