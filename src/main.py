"""
AegisADAS — Advanced Driver Assistance System
Main application loop integrating all detection, alerting, and display modules.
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


def main():
    # ─── Load Configuration ──────────────────────────────
    config = load_config()

    # ─── Initialize Modules ──────────────────────────────
    camera = Camera(camera_index=config.camera.index)
    face_analyzer = FaceAnalyzer(config=config)
    head_pose_estimator = HeadPoseEstimator(config=config)

    # Detection modules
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

    print("\n" + "=" * 55)
    print("  AEGIS ADAS — Driver Monitoring System")
    print("  Press ESC to exit")
    print(f"  Session: {session.session_id}")
    print(f"  Logging to: {session.session_dir}")
    print("=" * 55 + "\n")

    # Track previous states for event logging
    prev_drowsy = False
    prev_yawning = False
    prev_distracted = False
    prev_alert_level = 0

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
        }

        if result is not None:
            metrics["face_detected"] = True
            ear = result["ear"]
            mar = result["mar"]

            metrics["ear"] = ear
            metrics["mar"] = mar
            metrics["left_eye"] = result["left_eye"]
            metrics["right_eye"] = result["right_eye"]
            metrics["mouth_points"] = result["mouth_points"]

            # ─── Detection Updates ───────────────────────
            is_drowsy = drowsiness_detector.update(ear)
            is_yawning = yawn_detector.update(mar)
            blink_detected = blink_detector.update(ear)

            # Head pose estimation
            head_pose = head_pose_estimator.estimate(
                result["pose_landmarks_2d"],
                result["frame_size"]
            )
            is_distracted = distraction_detector.update(head_pose)

            metrics["is_drowsy"] = is_drowsy
            metrics["is_yawning"] = is_yawning
            metrics["is_distracted"] = is_distracted
            metrics["blinks_per_minute"] = blink_detector.blinks_per_minute
            metrics["yawns_per_minute"] = yawn_detector.yawns_per_minute
            metrics["head_pose"] = head_pose

            # ─── Attention Score ─────────────────────────
            score = attention_scorer.update(
                ear=ear,
                mar=mar,
                is_yawning=is_yawning,
                is_distracted=is_distracted,
                blinks_per_minute=blink_detector.blinks_per_minute,
                is_abnormal_blink_rate=blink_detector.is_abnormal_rate,
                ear_threshold=config.detection.drowsiness.ear_threshold,
                mar_threshold=config.detection.yawn.mar_threshold,
                head_pose=head_pose
            )

            metrics["score"] = score
            metrics["level"] = attention_scorer.level

            # ─── Alert System ────────────────────────────
            alert_level = alert_manager.update(attention_scorer.level)
            metrics["alert_level"] = alert_level
            metrics["alert_count"] = alert_manager.alert_count

            # ─── Session Counters ────────────────────────
            session.update_state(attention_scorer.level)
            if is_drowsy:
                session.increment_drowsy()
            if is_distracted:
                session.increment_distraction()
            if blink_detected:
                session.increment_blink()

            # ─── Event Logging ───────────────────────────
            if is_drowsy and not prev_drowsy:
                logger.log_event("DROWSINESS_DETECTED", {
                    "ear": round(ear, 4),
                    "score": round(score, 1)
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

            prev_drowsy = is_drowsy
            prev_yawning = is_yawning
            prev_distracted = is_distracted
            prev_alert_level = alert_level

            # ─── Telemetry Logging ───────────────────────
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

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
