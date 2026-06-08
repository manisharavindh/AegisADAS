"""
AegisADAS Face Analyzer
Unified facial landmark extraction — eyes, mouth, and key facial points.
Replaces the original eye_tracker.py with expanded capabilities.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from math import dist
import os


class FaceAnalyzer:
    """
    Extracts facial landmarks and computes key metrics:
    - Eye Aspect Ratio (EAR) for drowsiness/blink detection
    - Mouth Aspect Ratio (MAR) for yawn detection
    - Key facial points for head pose estimation
    """

    # MediaPipe Face Mesh landmark indices
    # Eye landmarks (6 points each for EAR calculation)
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    # Mouth landmarks for MAR calculation
    # Outer mouth: left corner, right corner
    # Inner mouth: top lip center (3 points), bottom lip center (3 points)
    MOUTH_OUTER_LEFT = 61
    MOUTH_OUTER_RIGHT = 291
    MOUTH_TOP = [13, 312, 311]     # Upper lip inner edge
    MOUTH_BOTTOM = [14, 82, 81]    # Lower lip inner edge

    # Key facial landmarks for head pose estimation (solvePnP)
    # nose tip, chin, left eye outer, right eye outer, left mouth, right mouth
    POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

    def __init__(self, config=None):
        model_path = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
        base_options = python.BaseOptions(model_asset_path=model_path)

        min_detection = 0.5
        min_tracking = 0.5

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=min_detection,
            min_tracking_confidence=min_tracking
        )
        self.face_mesh = vision.FaceLandmarker.create_from_options(options)

    def _landmark_to_pixel(self, landmark, width, height):
        """Convert normalized landmark coordinates to pixel coordinates."""
        return (
            int(landmark.x * width),
            int(landmark.y * height)
        )

    def _landmark_to_normalized(self, landmark, width, height):
        """Get pixel coordinates as floats (for sub-pixel accuracy in solvePnP)."""
        return (
            landmark.x * width,
            landmark.y * height
        )

    def _calculate_ear(self, eye_points):
        """
        Calculate Eye Aspect Ratio.
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        """
        p1, p2, p3, p4, p5, p6 = eye_points

        vertical_1 = dist(p2, p6)
        vertical_2 = dist(p3, p5)
        horizontal = dist(p1, p4)

        if horizontal == 0:
            return 0.0

        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear

    def _calculate_mar(self, mouth_points):
        """
        Calculate Mouth Aspect Ratio.
        MAR = average(vertical_distances) / horizontal_distance
        
        mouth_points: dict with keys 'left', 'right', 'top', 'bottom'
        """
        left = mouth_points['left']
        right = mouth_points['right']
        top_points = mouth_points['top']
        bottom_points = mouth_points['bottom']

        horizontal = dist(left, right)
        if horizontal == 0:
            return 0.0

        # Average vertical distance across multiple point pairs
        vertical_sum = 0.0
        for t, b in zip(top_points, bottom_points):
            vertical_sum += dist(t, b)

        mar = vertical_sum / (len(top_points) * horizontal)
        return mar

    def process(self, frame):
        """
        Process a frame and extract all facial metrics.
        
        Returns None if no face detected.
        Returns dict with:
            - ear: float (average eye aspect ratio)
            - left_ear: float
            - right_ear: float
            - mar: float (mouth aspect ratio)
            - left_eye: list of (x,y) tuples
            - right_eye: list of (x,y) tuples
            - mouth_points: dict with mouth landmark positions
            - pose_landmarks_2d: numpy array for head pose estimation
            - face_landmarks_raw: raw landmark list for advanced use
            - frame_size: (width, height) tuple
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        results = self.face_mesh.detect(mp_image)

        if not results.face_landmarks:
            return None

        face = results.face_landmarks[0]
        height, width, _ = frame.shape

        # ─── Eye landmarks ────────────────────────────────
        left_eye_points = []
        right_eye_points = []

        for idx in self.LEFT_EYE:
            left_eye_points.append(
                self._landmark_to_pixel(face[idx], width, height)
            )

        for idx in self.RIGHT_EYE:
            right_eye_points.append(
                self._landmark_to_pixel(face[idx], width, height)
            )

        left_ear = self._calculate_ear(left_eye_points)
        right_ear = self._calculate_ear(right_eye_points)
        ear = (left_ear + right_ear) / 2.0

        # ─── Mouth landmarks ─────────────────────────────
        mouth_left = self._landmark_to_pixel(
            face[self.MOUTH_OUTER_LEFT], width, height
        )
        mouth_right = self._landmark_to_pixel(
            face[self.MOUTH_OUTER_RIGHT], width, height
        )
        mouth_top = [
            self._landmark_to_pixel(face[idx], width, height)
            for idx in self.MOUTH_TOP
        ]
        mouth_bottom = [
            self._landmark_to_pixel(face[idx], width, height)
            for idx in self.MOUTH_BOTTOM
        ]

        mouth_points = {
            'left': mouth_left,
            'right': mouth_right,
            'top': mouth_top,
            'bottom': mouth_bottom
        }

        mar = self._calculate_mar(mouth_points)

        # ─── Head pose landmarks (2D image points) ───────
        pose_landmarks_2d = np.array([
            self._landmark_to_normalized(face[idx], width, height)
            for idx in self.POSE_LANDMARKS
        ], dtype=np.float64)

        return {
            "ear": ear,
            "left_ear": left_ear,
            "right_ear": right_ear,
            "mar": mar,
            "left_eye": left_eye_points,
            "right_eye": right_eye_points,
            "mouth_points": mouth_points,
            "pose_landmarks_2d": pose_landmarks_2d,
            "face_landmarks_raw": face,
            "frame_size": (width, height)
        }
