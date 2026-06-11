"""
AegisADAS Head Pose Estimator
Estimates driver head orientation (pitch, yaw, roll) using solvePnP.
"""

import cv2
import numpy as np


class HeadPoseEstimator:
    """
    Estimates 3D head orientation from 2D facial landmarks using
    a generic 3D face model and OpenCV's solvePnP.
    
    Provides:
        - pitch: head tilting up (+) or down (-)
        - yaw: head turning left (+) or right (-)
        - roll: head tilting sideways
    """

    # Generic 3D model points for a face (in arbitrary consistent units)
    # Corresponds to: nose tip, chin, left eye outer, right eye outer,
    #                  left mouth corner, right mouth corner
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),            # Nose tip
        (0.0, -330.0, -65.0),       # Chin
        (-225.0, 170.0, -135.0),    # Left eye outer corner
        (225.0, 170.0, -135.0),     # Right eye outer corner
        (-150.0, -150.0, -125.0),   # Left mouth corner
        (150.0, -150.0, -125.0)     # Right mouth corner
    ], dtype=np.float64)

    def __init__(self, config=None):
        self.config = config
        self._camera_matrix = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    def _get_camera_matrix(self, width, height):
        """
        Build an approximate camera intrinsic matrix.
        Uses focal length ≈ frame width (common approximation).
        """
        if self._camera_matrix is None or \
           self._camera_matrix[0, 2] != width / 2:
            focal_length = width
            center = (width / 2, height / 2)
            self._camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)

        return self._camera_matrix

    def estimate(self, pose_landmarks_2d, frame_size):
        """
        Estimate head pose from 2D facial landmarks.
        
        Args:
            pose_landmarks_2d: numpy array of shape (6, 2) with 2D image points
            frame_size: tuple (width, height)
            
        Returns:
            dict with:
                - pitch: float (degrees, + = up, - = down)
                - yaw: float (degrees, + = left, - = right)
                - roll: float (degrees)
                - rotation_vector: numpy array
                - translation_vector: numpy array
                - nose_end_2d: tuple for drawing direction axis
        """
        width, height = frame_size
        camera_matrix = self._get_camera_matrix(width, height)

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            pose_landmarks_2d,
            camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        # Convert rotation vector to rotation matrix, then extract Euler angles
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        # Decompose projection matrix to get Euler angles
        proj_matrix = np.hstack((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(
            proj_matrix
        )

        pitch = euler_angles[0, 0]
        yaw = euler_angles[1, 0]
        roll = euler_angles[2, 0]

        # Fix OpenCV decomposeProjectionMatrix gimbal lock / sign ambiguity
        if pitch > 90:
            pitch = pitch - 180
            yaw = -yaw
            roll = -roll
        elif pitch < -90:
            pitch = pitch + 180
            yaw = -yaw
            roll = -roll

        # Compute nose direction endpoint for visualization
        nose_end_3d = np.array([(0.0, 0.0, 500.0)], dtype=np.float64)
        nose_end_2d, _ = cv2.projectPoints(
            nose_end_3d,
            rotation_vector,
            translation_vector,
            camera_matrix,
            self._dist_coeffs
        )

        nose_tip = pose_landmarks_2d[0]  # nose tip in 2D
        nose_end = (
            int(nose_end_2d[0, 0, 0]),
            int(nose_end_2d[0, 0, 1])
        )

        return {
            "pitch": float(pitch),
            "yaw": float(yaw),
            "roll": float(roll),
            "rotation_vector": rotation_vector,
            "translation_vector": translation_vector,
            "nose_tip_2d": (int(nose_tip[0]), int(nose_tip[1])),
            "nose_end_2d": nose_end
        }
