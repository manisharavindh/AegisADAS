"""
AegisADAS — Advanced Driver Assistance System
Main application loop integrating all detection, alerting, and display modules.

Enhanced with:
- Per-user adaptive calibration (fairness)
- PERCLOS-driven attention scoring
- Temporal smoothing for glasses/small-eye compensation
- ESP32 serial bridge integration
"""

import cv2
import sys
import os

# Add src to path for module resolution
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import load_config
from vision.camera import Camera
from vision.face_analyzer import FaceAnalyzer
from vision.head_pose import HeadPoseEstimator
from detection.calibration import PerUserCalibrator, CalibrationStatus
from detection.drowsiness_detector import DrowsinessDetector
from detection.yawn_detector import YawnDetector
from detection.blink_detector import BlinkDetector
from detection.distraction_detector import DistractionDetector
from detection.attention_scorer import AttentionScorer
from alerts.alert_manager import AlertManager
from alerts.visual_alert import VisualAlert
from ui.hud import HUD
from telemetry.session import Session
from telemetry.logger import TelemetryLogger
from telemetry.analytics import SessionAnalytics
from telemetry.serial_bridge import ESP32Bridge


def main():
    # ─── Load Configuration ──────────────────────────────
    config = load_config()

    # ─── Initialize Modules ──────────────────────────────
    camera = Camera(camera_index=config.camera.index)
    face_analyzer = FaceAnalyzer(config=config)
    head_pose_estimator = HeadPoseEstimator(config=config)

    # Per-user calibrator (fairness system)
    calibrator = PerUserCalibrator(
        config=config.calibration,
        fairness_config=config.fairness
    )
    calibration_enabled = config.calibration.enabled

    # Detection modules (thresholds will be updated after calibration)
    drowsiness_detector = DrowsinessDetector(
        ear_threshold=config.detection.drowsiness.ear_threshold,
        consecutive_frames_threshold=config.detection.drowsiness.consecutive_frames
    )
    yawn_detector = YawnDetector(config=config.detection.yawn)
    blink_detector = BlinkDetector(config=config.detection.blink)
    distraction_detector = DistractionDetector(
        config=config.detection.distraction
    )
    attention_scorer = AttentionScorer(config=config.attention)

    # Alert system
    alert_manager = AlertManager(config=config.alerts)
    visual_alert = VisualAlert()

    # Display
    hud = HUD(config=config.display)

    # Telemetry
    session = Session(config=config.telemetry)
    logger = TelemetryLogger(session=session, config=config.telemetry)

    # ESP32 serial bridge
    esp32 = ESP32Bridge(config=config.esp32)

    print("\n" + "=" * 55)
    print("  AEGIS ADAS — Driver Monitoring System")
    print("  Press ESC to exit")
    print(f"  Session: {session.session_id}")
    print(f"  Logging to: {session.session_dir}")
    if calibration_enabled:
        print("  Adaptive calibration: ENABLED")
    if esp32.is_connected:
        print(f"  ESP32: CONNECTED")
    print("=" * 55 + "\n")

    # Track previous states for event logging
    prev_drowsy = False
    prev_yawning = False
    prev_distracted = False
    prev_alert_level = 0
    calibration_applied = not calibration_enabled  # Skip if disabled

    # ─── Main Loop ───────────────────────────────────────
    while True:
        frame = camera.get_frame()

        if frame is None:
            break

        session.increment_frame()

        # ─── Face Analysis ───────────────────────────────
        result = face_analyzer.process(frame)

        # Default metrics
        metrics = {
            "ear": 0.0,
            "mar": 0.0,
            "score": 100.0,
            "level": "ALERT",
            "is_drowsy": False,
            "is_yawning": False,
            "is_distracted": False,
            "blinks_per_minute": 0,
            "yawns_per_minute": 0,
            "head_pose": None,
            "left_eye": [],
            "right_eye": [],
            "mouth_points": None,
            "alert_level": 0,
            "alert_count": alert_manager.alert_count,
            "face_detected": False,
            "perclos": 0.0,
            "microsleeps": 0,
            "trend": "stable",
            "calibration_status": "ready" if calibration_applied else "calibrating",
            "calibration_progress": 1.0 if calibration_applied else 0.0,
            "calibration_confidence": calibrator.calibration_confidence,
            "glasses_detected": calibrator.glasses_detected,
            "ear_threshold": config.detection.drowsiness.ear_threshold,
            "mar_threshold": config.detection.yawn.mar_threshold,
        }

        if result is not None:
            metrics["face_detected"] = True
            raw_ear = result["ear"]
            raw_mar = result["mar"]
            face_confidence = result.get("face_confidence", 1.0)

            # ─── Head Pose Estimation ────────────────────────
            # Computed every frame so we can calibrate the baseline
            head_pose = head_pose_estimator.estimate(
                result["pose_landmarks_2d"],
                result["frame_size"]
            )
            metrics["head_pose"] = head_pose

            # ─── Calibration Phase ───────────────────────
            if not calibration_applied:
                cal_status = calibrator.update(
                    raw_ear, raw_mar, head_pose=head_pose, face_confidence=face_confidence
                )
                metrics["calibration_status"] = cal_status.value
                metrics["calibration_progress"] = calibrator.progress

                if cal_status == CalibrationStatus.READY:
                    # Apply calibrated thresholds to all detectors
                    _apply_calibration(
                        calibrator, drowsiness_detector, yawn_detector,
                        blink_detector, distraction_detector, attention_scorer, config
                    )
                    calibration_applied = True

                    # Log calibration results
                    logger.log_event("CALIBRATION_COMPLETE",
                                     calibrator.get_status())
                    cal_info = calibrator.get_status()
                    print(f"  Calibration complete:")
                    print(f"    Baseline EAR: {cal_info['baseline_ear']:.4f}")
                    print(f"    Baseline Pose: Pitch {cal_info['baseline_pitch']:.1f}°, Yaw {cal_info['baseline_yaw']:.1f}°")
                    print(f"    EAR threshold: {cal_info['ear_threshold']:.4f}")
                    print(f"    MAR threshold: {cal_info['mar_threshold']:.4f}")
                    print(f"    Glasses: {'YES' if cal_info['glasses_detected'] else 'NO'}")
                    print(f"    Small eyes: {'YES' if cal_info['small_eyes_detected'] else 'NO'}")
                    print(f"    Confidence: {cal_info['confidence']:.0%}")

                elif cal_status == CalibrationStatus.FAILED:
                    calibration_applied = True  # Use defaults
                    logger.log_event("CALIBRATION_FAILED")
                    print("  Calibration failed — using default thresholds")

                # During calibration, show overlay but don't run detectors
                metrics["ear"] = raw_ear
                metrics["mar"] = raw_mar
                metrics["calibration_confidence"] = calibrator.calibration_confidence
            else:
                # ─── Post-calibration: apply smoothing ───
                ear = calibrator.smooth_ear(raw_ear)
                mar = calibrator.smooth_mar(raw_mar)

                metrics["ear"] = ear
                metrics["mar"] = mar
                metrics["left_eye"] = result["left_eye"]
                metrics["right_eye"] = result["right_eye"]
                metrics["mouth_points"] = result["mouth_points"]
                metrics["ear_threshold"] = calibrator.ear_threshold
                metrics["mar_threshold"] = calibrator.mar_threshold
                metrics["glasses_detected"] = calibrator.glasses_detected

                # ─── Detection Updates ───────────────────
                is_drowsy = drowsiness_detector.update(ear, face_confidence)
                is_yawning = yawn_detector.update(mar, ear)
                blink_detected = blink_detector.update(ear)
                is_distracted = distraction_detector.update(head_pose)

                metrics["is_drowsy"] = is_drowsy
                metrics["is_yawning"] = is_yawning
                metrics["is_distracted"] = is_distracted
                metrics["blinks_per_minute"] = blink_detector.blinks_per_minute
                metrics["yawns_per_minute"] = yawn_detector.yawns_per_minute
                metrics["perclos"] = blink_detector.perclos
                metrics["microsleeps"] = blink_detector.recent_microsleeps

                # ─── Attention Score ─────────────────────
                score = attention_scorer.update(
                    ear=ear,
                    mar=mar,
                    is_yawning=is_yawning,
                    is_distracted=is_distracted,
                    blinks_per_minute=blink_detector.blinks_per_minute,
                    is_abnormal_blink_rate=blink_detector.is_abnormal_rate,
                    ear_threshold=calibrator.ear_threshold,
                    mar_threshold=calibrator.mar_threshold,
                    head_pose=head_pose,
                    perclos=blink_detector.perclos
                )

                metrics["score"] = score
                metrics["level"] = attention_scorer.level
                metrics["trend"] = attention_scorer.trend

                # ─── Alert System ────────────────────────
                alert_level = alert_manager.update(attention_scorer.level)
                metrics["alert_level"] = alert_level
                metrics["alert_count"] = alert_manager.alert_count

                # ─── Session Counters ────────────────────
                session.update_state(attention_scorer.level)
                if is_drowsy:
                    session.increment_drowsy()
                if is_distracted:
                    session.increment_distraction()
                if blink_detected:
                    session.increment_blink()

                # ─── Event Logging ───────────────────────
                if is_drowsy and not prev_drowsy:
                    logger.log_event("DROWSINESS_DETECTED", {
                        "ear": round(ear, 4),
                        "score": round(score, 1),
                        "perclos": round(blink_detector.perclos, 1)
                    })
                if not is_drowsy and prev_drowsy:
                    logger.log_event("DROWSINESS_CLEARED")

                if is_yawning and not prev_yawning:
                    session.increment_yawn()
                    logger.log_event("YAWN_DETECTED", {
                        "mar": round(mar, 4),
                        "yawns_per_minute": yawn_detector.yawns_per_minute
                    })

                if is_distracted and not prev_distracted:
                    logger.log_event("DISTRACTION_DETECTED", {
                        "direction": distraction_detector.distraction_type,
                        "pitch": round(head_pose["pitch"], 1) if head_pose else 0,
                        "yaw": round(head_pose["yaw"], 1) if head_pose else 0,
                    })

                if alert_level > prev_alert_level:
                    session.increment_alert()
                    logger.log_event("ALERT_ESCALATED", {
                        "level": alert_manager.level_name,
                        "score": round(score, 1)
                    })

                # Microsleep events
                if blink_detector.recent_microsleeps > 0:
                    last_micro = blink_detector._microsleep_events
                    if last_micro and not prev_drowsy:
                        logger.log_event("MICROSLEEP_DETECTED", {
                            "duration_ms": last_micro[-1].get("duration_ms", 0)
                        })

                prev_drowsy = is_drowsy
                prev_yawning = is_yawning
                prev_distracted = is_distracted
                prev_alert_level = alert_level

                # ─── Telemetry Logging ───────────────────
                head_pitch = head_pose["pitch"] if head_pose else 0.0
                head_yaw = head_pose["yaw"] if head_pose else 0.0

                logger.log(
                    ear=ear,
                    mar=mar,
                    attention_score=score,
                    attention_level=attention_scorer.level,
                    is_drowsy=is_drowsy,
                    is_yawning=is_yawning,
                    is_distracted=is_distracted,
                    blinks_per_minute=blink_detector.blinks_per_minute,
                    yawns_per_minute=yawn_detector.yawns_per_minute,
                    head_pitch=head_pitch,
                    head_yaw=head_yaw,
                    alert_level=alert_level,
                    fps=hud._fps
                )

                # ─── ESP32 Bridge ────────────────────────
                esp32.send(metrics)

        else:
            # No face detected — reset alert escalation
            alert_manager.update("ALERT")
            prev_alert_level = 0

        # ─── Render HUD ─────────────────────────────────
        frame = hud.render(frame, metrics)

        # ─── Render Alert Overlay ────────────────────────
        frame = visual_alert.render(
            frame,
            metrics["alert_level"],
            alert_manager.level_name
        )

        # ─── Display ────────────────────────────────────
        cv2.imshow("AegisADAS - Driver Monitoring System", frame)

        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break

    # ─── Cleanup ─────────────────────────────────────────
    session.end()

    if config.telemetry.session_summary:
        SessionAnalytics.generate_summary(session)

    esp32.close()
    camera.release()
    cv2.destroyAllWindows()


def _apply_calibration(calibrator, drowsiness_detector, yawn_detector,
                        blink_detector, distraction_detector, attention_scorer, config):
    """
    Apply calibrated thresholds from the PerUserCalibrator to all detectors.
    This is the key step that personalizes the system to each user's face.
    """
    # Drowsiness detector
    drowsiness_detector.set_adaptive_threshold(calibrator.ear_threshold)

    # Blink detector
    blink_detector.set_adaptive_threshold(calibrator.ear_blink_threshold)

    # Yawn detector
    yawn_detector.set_adaptive_threshold(
        calibrator.mar_threshold,
        baseline_mar=calibrator.baseline_mar
    )

    # Distraction detector (calibrate baseline head pose)
    distraction_detector.set_adaptive_baselines(
        pitch=calibrator.baseline_pitch,
        yaw=calibrator.baseline_yaw
    )

    # Attention scorer — update normalization ranges
    attention_scorer.set_adaptive_baselines(
        baseline_ear=calibrator.baseline_ear,
        ear_min=calibrator.ear_min,
        ear_max=calibrator.ear_max,
        baseline_mar=calibrator.baseline_mar,
        mar_threshold=calibrator.mar_threshold
    )

    # Enable PERCLOS in attention scorer
    attention_scorer.enable_perclos(weight=0.30)


if __name__ == "__main__":
    main()
