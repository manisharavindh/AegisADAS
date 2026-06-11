"""
AegisADAS Face Analyzer
Unified facial landmark extraction — eyes, mouth, and key facial points.

Enhanced with:
- Robust 16-point + 6-point blended EAR calculation
- Expanded 5-pair MAR measurement for noise resilience
- Face detection confidence pass-through
- EAR asymmetry output for glasses interference detection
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
    - Face detection confidence for downstream gating
    """

    # ─── Eye landmarks ────────────────────────────────────
    # Classic 6-point EAR landmarks
    LEFT_EYE_6 = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_6 = [362, 385, 387, 263, 373, 380]

    # Full 16-point eye contour for area-based EAR
    LEFT_EYE_FULL = [
        33, 7, 163, 144, 145, 153, 154, 155,
        133, 173, 157, 158, 159, 160, 161, 246
    ]
    RIGHT_EYE_FULL = [
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398
    ]

    # ─── Mouth landmarks ─────────────────────────────────
    MOUTH_OUTER_LEFT = 61
    MOUTH_OUTER_RIGHT = 291
    # Expanded: 5 pairs for more robust MAR
    MOUTH_TOP = [13, 312, 311, 310, 415]
    MOUTH_BOTTOM = [14, 82, 81, 80, 178]

    # ─── Head pose landmarks (solvePnP) ──────────────────
    # nose tip, chin, left eye outer, right eye outer, left mouth, right mouth
    POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

    # Blend ratio for robust EAR (classic vs area-based)
    EAR_CLASSIC_WEIGHT = 0.6
    EAR_AREA_WEIGHT = 0.4

    def __init__(self, config=None):
        model_path = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
        base_options = python.BaseOptions(model_asset_path=model_path)

        min_detection = 0.5
        min_tracking = 0.5

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=min_detection,
            min_tracking_confidence=min_tracking,
            output_face_blendshapes=False,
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

    def _calculate_ear_classic(self, eye_points):
        """
        Classic 6-point Eye Aspect Ratio.
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        """
        p1, p2, p3, p4, p5, p6 = eye_points

        vertical_1 = dist(p2, p6)
        vertical_2 = dist(p3, p5)
        horizontal = dist(p1, p4)

        if horizontal == 0:
            return 0.0

        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    def _calculate_ear_area(self, contour_points, horizontal_dist):
        """
        Area-based EAR using full eye contour.
        Normalized by squared horizontal distance for scale invariance.
        More robust than 6-point EAR as it uses the full eye shape,
        reducing sensitivity to single landmark jitter (common with glasses).
        """
        if horizontal_dist == 0 or len(contour_points) < 4:
            return 0.0

        contour = np.array(contour_points, dtype=np.int32)
        area = cv2.contourArea(contour)

        # Normalize by squared horizontal distance
        # Scale factor chosen so area-based EAR roughly matches
        # classic EAR range (0.0 - 0.4)
        normalized = area / (horizontal_dist * horizontal_dist)

        # Scale to match classic EAR magnitude (~0.2-0.3 when open)
        return normalized * 2.5

    def _calculate_ear_robust(self, eye_6_points, eye_full_points):
        """
        Blended robust EAR combining classic 6-point and area-based methods.

        The classic method is precise but sensitive to individual landmark noise.
        The area method is noisier frame-to-frame but resilient to single-point
        jitter (especially important for glasses wearers).
        """
        classic_ear = self._calculate_ear_classic(eye_6_points)

        # Horizontal distance from the 6-point set for normalization
        horizontal = dist(eye_6_points[0], eye_6_points[3])
        area_ear = self._calculate_ear_area(eye_full_points, horizontal)

        # Blend both signals
        return (self.EAR_CLASSIC_WEIGHT * classic_ear +
                self.EAR_AREA_WEIGHT * area_ear)

    def _calculate_mar(self, mouth_points):
        """
        Calculate Mouth Aspect Ratio with expanded measurement points.
        MAR = average(vertical_distances) / horizontal_distance

        Uses 5 vertical measurement pairs instead of 3 for higher
        noise resilience and more stable readings.
        """
        left = mouth_points['left']
        right = mouth_points['right']
        top_points = mouth_points['top']
        bottom_points = mouth_points['bottom']

        horizontal = dist(left, right)
        if horizontal == 0:
            return 0.0

        # Average vertical distance across all measurement pairs
        vertical_sum = 0.0
        valid_pairs = 0
        for t, b in zip(top_points, bottom_points):
            d = dist(t, b)
            vertical_sum += d
            valid_pairs += 1

        if valid_pairs == 0:
            return 0.0

        return vertical_sum / (valid_pairs * horizontal)

    def process(self, frame):
        """
        Process a frame and extract all facial metrics.

        Returns None if no face detected.
        Returns dict with:
            - ear: float (robust blended eye aspect ratio)
            - left_ear: float
            - right_ear: float
            - ear_asymmetry: float (|left - right|, flags glasses/winking)
            - mar: float (mouth aspect ratio)
            - left_eye: list of (x,y) tuples (6 points for display)
            - right_eye: list of (x,y) tuples (6 points for display)
            - mouth_points: dict with mouth landmark positions
            - pose_landmarks_2d: numpy array for head pose estimation
            - face_landmarks_raw: raw landmark list for advanced use
            - face_confidence: float, detection confidence (0-1)
            - frame_size: (width, height) tuple
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        results = self.face_mesh.detect(mp_image)

        if not results.face_landmarks:
            return None

        face = results.face_landmarks[0]
        height, width, _ = frame.shape

        # ─── Eye landmarks (6-point for display + EAR) ────
        left_eye_6 = [
            self._landmark_to_pixel(face[idx], width, height)
            for idx in self.LEFT_EYE_6
        ]
        right_eye_6 = [
            self._landmark_to_pixel(face[idx], width, height)
            for idx in self.RIGHT_EYE_6
        ]

        # ─── Eye contours (16-point for area-based EAR) ───
        left_eye_full = [
            self._landmark_to_pixel(face[idx], width, height)
            for idx in self.LEFT_EYE_FULL
        ]
        right_eye_full = [
            self._landmark_to_pixel(face[idx], width, height)
            for idx in self.RIGHT_EYE_FULL
        ]

        # ─── Robust EAR calculation ──────────────────────
        left_ear = self._calculate_ear_robust(left_eye_6, left_eye_full)
        right_ear = self._calculate_ear_robust(right_eye_6, right_eye_full)
        ear = (left_ear + right_ear) / 2.0
        ear_asymmetry = abs(left_ear - right_ear)

        # ─── Mouth landmarks (expanded 5-pair) ───────────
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
            self._landmark_to_pixel(face[idx], width, height)
            for idx in self.POSE_LANDMARKS
        ], dtype=np.float64)

        # ─── Face detection confidence ───────────────────
        # MediaPipe FaceLandmarker doesn't directly expose per-frame
        # confidence via the Task API, so we estimate it from
        # landmark visibility/presence as a proxy
        face_confidence = self._estimate_confidence(face)

        return {
            "ear": ear,
            "left_ear": left_ear,
            "right_ear": right_ear,
            "ear_asymmetry": ear_asymmetry,
            "mar": mar,
            "left_eye": left_eye_6,
            "right_eye": right_eye_6,
            "mouth_points": mouth_points,
            "pose_landmarks_2d": pose_landmarks_2d,
            "face_landmarks_raw": face,
            "face_confidence": face_confidence,
            "frame_size": (width, height)
        }

    def _estimate_confidence(self, face_landmarks):
        """
        Estimate face detection confidence from landmark presence.

        Uses the visibility/presence of key landmarks as a proxy since
        the Task API doesn't directly expose frame-by-frame confidence.
        """
        # Check key landmarks that should be clearly visible in a frontal face
        key_indices = [1, 33, 263, 61, 291, 152]  # nose, eyes, mouth, chin
        total_presence = 0.0

        for idx in key_indices:
            lm = face_landmarks[idx]
            # Check if landmark has presence attribute
            if hasattr(lm, 'presence') and lm.presence is not None:
                total_presence += lm.presence
            elif hasattr(lm, 'visibility') and lm.visibility is not None:
                total_presence += lm.visibility
            else:
                # If no visibility info, assume good presence
                total_presence += 0.85

        return min(1.0, total_presence / len(key_indices))
