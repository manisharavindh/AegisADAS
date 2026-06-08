import cv2

from vision.camera import Camera
from vision.eye_tracker import EyeTracker
from detection.drowsiness_detector import DrowsinessDetector
from telemetry.logger import TelemetryLogger

def main():
    camera = Camera()
    eye_tracker = EyeTracker()
    detector = DrowsinessDetector()
    logger = TelemetryLogger()

    while True:
        frame = camera.get_frame()

        if frame is None:
            break

        result = eye_tracker.process(frame)

        status = "NO FACE"
        ear_text = "--"

        if result is not None:
            ear = result["ear"]

            is_drowsy = detector.update(ear)

            ear_text = f"{ear:.3f}"

            if is_drowsy:
                status = "DROWSY"
            else:
                status = "AWAKE"
            
            logger.log(
                ear=ear,
                status=status
            )

            for point in result["left_eye"]:
                cv2.circle(frame, point, 2, (0, 255, 0), -1)

            for point in result["right_eye"]:
                cv2.circle(frame, point, 2, (0, 255, 0), -1)

        cv2.putText(
            frame,
            f"EAR: {ear_text}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"STATUS: {status}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow("Driver Monitoring System", frame)

        key = cv2.waitKey(1)

        if key == 27:
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
