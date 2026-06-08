import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from math import dist
import os

class EyeTracker:
    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.face_mesh = vision.FaceLandmarker.create_from_options(options)

        # MediaPipe eye landmarks
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def _landmark_to_pixel(self, landmark, width, height):
        return (
            int(landmark.x * width),
            int(landmark.y * height)
        )

    def _calculate_ear(self, eye_points):
        p1, p2, p3, p4, p5, p6 = eye_points

        vertical_1 = dist(p2, p6)
        vertical_2 = dist(p3, p5)
        horizontal = dist(p1, p4)

        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

        return ear

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        results = self.face_mesh.detect(mp_image)

        if not results.face_landmarks:
            return None

        face = results.face_landmarks[0]

        height, width, _ = frame.shape

        left_eye_points = []
        right_eye_points = []

        for idx in self.LEFT_EYE:
            landmark = face[idx]
            left_eye_points.append(
                self._landmark_to_pixel(
                    landmark,
                    width,
                    height
                )
            )

        for idx in self.RIGHT_EYE:
            landmark = face[idx]
            right_eye_points.append(
                self._landmark_to_pixel(
                    landmark,
                    width,
                    height
                )
            )

        left_ear = self._calculate_ear(left_eye_points)
        right_ear = self._calculate_ear(right_eye_points)

        ear = (left_ear + right_ear) / 2.0

        return {
            "ear": ear,
            "left_eye": left_eye_points,
            "right_eye": right_eye_points
        }