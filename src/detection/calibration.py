"""
AegisADAS Per-User Calibrator
Adaptive threshold calibration for fairness across different eye sizes,
face geometries, and glasses wearers.

Collects baseline EAR/MAR during startup and sets personalized thresholds
to eliminate systematic bias in detection.
"""

import numpy as np
from enum import Enum


class CalibrationStatus(Enum):
    """Calibration lifecycle states."""
    NOT_STARTED = "not_started"
    CALIBRATING = "calibrating"
    READY = "ready"
    FAILED = "failed"


class PerUserCalibrator:
    """
    Adaptive per-user calibration system.

    During the first N frames (configurable), collects EAR and MAR samples
    while the user looks straight at the camera with eyes open. Then computes
    personalized thresholds based on the individual's facial geometry.

    Key benefits:
    - People with naturally small eyes (EAR baseline ~0.18) get proportionally
      lower thresholds instead of being falsely flagged as drowsy
    - Glasses wearers get extra temporal smoothing to compensate for
      landmark jitter from lens refraction
    - People with larger/smaller mouths get appropriately scaled yawn thresholds
    """

    def __init__(self, config=None, fairness_config=None):
        if config:
            self.calibration_frames = config.calibration_frames
            self.min_confidence = config.min_confidence
            self.ear_threshold_ratio = config.ear_threshold_ratio
            self.ear_blink_ratio = config.ear_blink_ratio
            self.mar_threshold_multiplier = config.mar_threshold_multiplier
            self.auto_recalibrate = config.auto_recalibrate
        else:
            self.calibration_frames = 60
            self.min_confidence = 0.7
            self.ear_threshold_ratio = 0.70
            self.ear_blink_ratio = 0.65
            self.mar_threshold_multiplier = 1.8
            self.auto_recalibrate = False

        if fairness_config:
            self.glasses_variance_threshold = fairness_config.glasses_ear_variance_threshold
            self.ear_temporal_window = fairness_config.ear_temporal_window
            self.mar_temporal_window = fairness_config.mar_temporal_window
        else:
            self.glasses_variance_threshold = 0.015
            self.ear_temporal_window = 3
            self.mar_temporal_window = 3

        # Calibration state
        self.status = CalibrationStatus.NOT_STARTED
        self._ear_samples = []
        self._mar_samples = []
        self._pitch_samples = []
        self._yaw_samples = []
        self._roll_samples = []
        self._frame_count = 0
        self._valid_count = 0

        # Calibrated outputs
        self.baseline_ear = 0.25       # Default until calibrated
        self.baseline_mar = 0.30       # Default until calibrated
        self.baseline_pitch = 0.0
        self.baseline_yaw = 0.0
        self.baseline_roll = 0.0
        self.ear_threshold = 0.22      # Fallback defaults
        self.ear_blink_threshold = 0.21
        self.mar_threshold = 0.65
        self.ear_min = 0.05            # Estimated closed-eye EAR
        self.ear_max = 0.35            # Estimated open-eye EAR

        # Fairness flags
        self.glasses_detected = False
        self.small_eyes_detected = False
        self.calibration_confidence = 0.0

        # Temporal smoothing buffers (post-calibration)
        self._ear_buffer = []
        self._mar_buffer = []

    def update(self, ear, mar, head_pose=None, face_confidence=1.0):
        """
        Feed a frame's EAR, MAR, and head pose into the calibrator.

        Args:
            ear: float, current Eye Aspect Ratio
            mar: float, current Mouth Aspect Ratio
            head_pose: dict with 'pitch', 'yaw', 'roll' keys (optional)
            face_confidence: float, face detection confidence (0-1)

        Returns:
            CalibrationStatus: current calibration state
        """
        if self.status == CalibrationStatus.READY:
            return self.status

        if self.status == CalibrationStatus.NOT_STARTED:
            self.status = CalibrationStatus.CALIBRATING

        self._frame_count += 1

        # Only collect samples with sufficient face detection confidence
        if face_confidence >= self.min_confidence and ear > 0.05:
            self._ear_samples.append(ear)
            self._mar_samples.append(mar)
            if head_pose:
                self._pitch_samples.append(head_pose.get("pitch", 0.0))
                self._yaw_samples.append(head_pose.get("yaw", 0.0))
                self._roll_samples.append(head_pose.get("roll", 0.0))
            self._valid_count += 1

        # Check if we have enough frames
        if self._frame_count >= self.calibration_frames:
            if self._valid_count >= self.calibration_frames * 0.5:
                self._compute_thresholds()
                self.status = CalibrationStatus.READY
            else:
                # Not enough valid samples — use defaults but flag it
                self.status = CalibrationStatus.FAILED
                self.calibration_confidence = 0.0

        return self.status

    def _compute_thresholds(self):
        """
        Compute personalized thresholds from collected samples.

        Uses median (not mean) to be robust against outlier frames
        where the user may have blinked or briefly looked away.
        """
        ear_array = np.array(self._ear_samples)
        mar_array = np.array(self._mar_samples)

        # Baseline = median of samples (robust to outliers)
        self.baseline_ear = float(np.median(ear_array))
        self.baseline_mar = float(np.median(mar_array))

        if self._pitch_samples:
            self.baseline_pitch = float(np.median(np.array(self._pitch_samples)))
            self.baseline_yaw = float(np.median(np.array(self._yaw_samples)))
            self.baseline_roll = float(np.median(np.array(self._roll_samples)))

        # Personalized drowsiness threshold
        # "Your eyes are 70% closed relative to YOUR normal open position"
        self.ear_threshold = self.baseline_ear * self.ear_threshold_ratio

        # Personalized blink threshold (slightly tighter than drowsiness)
        self.ear_blink_threshold = self.baseline_ear * self.ear_blink_ratio

        # Personalized yawn threshold
        # "Your mouth opens 80% wider than YOUR resting position"
        self.mar_threshold = self.baseline_mar * self.mar_threshold_multiplier

        # EAR range for score normalization
        self.ear_min = self.baseline_ear * 0.3   # Estimated fully closed
        self.ear_max = self.baseline_ear * 1.15   # Slight upper margin

        # Glasses detection: high EAR variance during calibration
        ear_variance = float(np.var(ear_array))
        self.glasses_detected = ear_variance > self.glasses_variance_threshold

        if self.glasses_detected:
            # Widen temporal smoothing for glasses users
            self.ear_temporal_window = max(self.ear_temporal_window, 5)
            self.mar_temporal_window = max(self.mar_temporal_window, 4)
            # Slightly relax thresholds — glasses cause landmark noise
            self.ear_threshold *= 0.92
            self.ear_blink_threshold *= 0.92

        # Small eye detection: baseline EAR below population average
        self.small_eyes_detected = self.baseline_ear < 0.20

        # Confidence based on sample count and variance
        sample_ratio = len(self._ear_samples) / self.calibration_frames
        variance_penalty = min(1.0, 0.01 / max(ear_variance, 0.001))
        self.calibration_confidence = min(1.0, sample_ratio * variance_penalty)

        # Floor thresholds to prevent impossibly low values
        self.ear_threshold = max(self.ear_threshold, 0.08)
        self.ear_blink_threshold = max(self.ear_blink_threshold, 0.06)
        self.mar_threshold = max(self.mar_threshold, 0.35)

    def smooth_ear(self, ear):
        """
        Apply temporal smoothing to EAR using a moving average.
        Wider window for glasses users to reduce jitter-induced false alarms.

        Args:
            ear: float, raw EAR value

        Returns:
            float: smoothed EAR
        """
        self._ear_buffer.append(ear)
        if len(self._ear_buffer) > self.ear_temporal_window:
            self._ear_buffer.pop(0)
        return sum(self._ear_buffer) / len(self._ear_buffer)

    def smooth_mar(self, mar):
        """
        Apply temporal smoothing to MAR.

        Args:
            mar: float, raw MAR value

        Returns:
            float: smoothed MAR
        """
        self._mar_buffer.append(mar)
        if len(self._mar_buffer) > self.mar_temporal_window:
            self._mar_buffer.pop(0)
        return sum(self._mar_buffer) / len(self._mar_buffer)

    @property
    def progress(self):
        """Calibration progress as 0.0 - 1.0."""
        if self.status == CalibrationStatus.READY:
            return 1.0
        return min(1.0, self._frame_count / max(self.calibration_frames, 1))

    def get_status(self):
        """Return full calibration status for telemetry/debugging."""
        return {
            "status": self.status.value,
            "progress": round(self.progress, 2),
            "baseline_ear": round(self.baseline_ear, 4),
            "baseline_mar": round(self.baseline_mar, 4),
            "baseline_pitch": round(self.baseline_pitch, 1),
            "baseline_yaw": round(self.baseline_yaw, 1),
            "ear_threshold": round(self.ear_threshold, 4),
            "ear_blink_threshold": round(self.ear_blink_threshold, 4),
            "mar_threshold": round(self.mar_threshold, 4),
            "glasses_detected": self.glasses_detected,
            "small_eyes_detected": self.small_eyes_detected,
            "confidence": round(self.calibration_confidence, 2),
            "samples_collected": len(self._ear_samples),
        }

    def reset(self):
        """Reset calibration to start fresh."""
        self.status = CalibrationStatus.NOT_STARTED
        self._ear_samples.clear()
        self._mar_samples.clear()
        self._pitch_samples.clear()
        self._yaw_samples.clear()
        self._roll_samples.clear()
        self._frame_count = 0
        self._valid_count = 0
        self._ear_buffer.clear()
        self._mar_buffer.clear()
        self.glasses_detected = False
        self.small_eyes_detected = False
        self.calibration_confidence = 0.0
