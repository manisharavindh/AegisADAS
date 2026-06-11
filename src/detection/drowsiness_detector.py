"""
AegisADAS Drowsiness Detector (Enhanced)
EAR-based drowsiness detection with hysteresis thresholds, partial closure
detection, and face confidence gating.

Key improvements:
- Hysteresis prevents rapid toggling when EAR hovers near threshold
- Three-state model: OPEN / PARTIALLY_CLOSED / CLOSED
- Partial closure for extended time = early drowsiness warning
- Face confidence gating prevents false alarms from tracking drops
"""


class DrowsinessState:
    """Eye state enumeration."""
    OPEN = "open"
    PARTIALLY_CLOSED = "partially_closed"
    CLOSED = "closed"


class DrowsinessDetector:
    def __init__(
        self,
        ear_threshold=0.22,
        consecutive_frames_threshold=20
    ):
        self.ear_threshold = ear_threshold
        self.consecutive_frames_threshold = consecutive_frames_threshold

        # Hysteresis: two thresholds to prevent toggling
        # Eyes must go below close_threshold to be "closed"
        # and above open_threshold to be "open" again
        self.close_threshold = ear_threshold
        self.open_threshold = ear_threshold * 1.2

        self.closed_frames = 0
        self.partial_frames = 0
        self.is_drowsy = False
        self.eye_state = DrowsinessState.OPEN

        # Partial closure tracking
        self._partial_closure_threshold_frames = 90  # ~3 seconds at 30fps
        self.is_early_drowsy = False  # Partial closure for extended time

        # Confidence gating
        self._min_confidence = 0.5

    def set_adaptive_threshold(self, ear_threshold):
        """Update thresholds from per-user calibration."""
        self.ear_threshold = ear_threshold
        self.close_threshold = ear_threshold
        self.open_threshold = ear_threshold * 1.2

    def update(self, ear, face_confidence=1.0):
        """
        Update detector state using latest EAR value with hysteresis.

        Args:
            ear: float, current Eye Aspect Ratio
            face_confidence: float, face detection confidence (0-1).
                If too low, don't increment closed_frames to avoid
                false drowsiness from tracking drops.

        Returns:
            bool: True if driver is drowsy
        """
        # Confidence gating: if face detection is unreliable,
        # don't count as closed (prevents false alarms when face
        # is partially occluded or detection is jittering)
        if face_confidence < self._min_confidence:
            return self.is_drowsy

        # Three-state hysteresis model
        if ear < self.close_threshold:
            # Eyes are closed
            self.eye_state = DrowsinessState.CLOSED
            self.closed_frames += 1
            self.partial_frames = 0
        elif ear < self.open_threshold:
            # In the hysteresis zone — partially closed
            self.eye_state = DrowsinessState.PARTIALLY_CLOSED
            self.partial_frames += 1

            # If we were already counting closed frames, keep counting
            # (eyes are still below the "confirmed open" threshold)
            if self.closed_frames > 0:
                self.closed_frames += 1
        else:
            # Eyes confirmed open (above hysteresis upper threshold)
            self.eye_state = DrowsinessState.OPEN
            self.closed_frames = 0
            self.partial_frames = 0
            self.is_drowsy = False
            self.is_early_drowsy = False

        # Drowsiness detection
        if self.closed_frames >= self.consecutive_frames_threshold:
            self.is_drowsy = True

        # Early drowsiness: partial closure for extended time
        # (eyes not fully closed but not fully open either — heavy eyelids)
        if self.partial_frames >= self._partial_closure_threshold_frames:
            self.is_early_drowsy = True

        return self.is_drowsy

    def get_status(self):
        return {
            "drowsy": self.is_drowsy,
            "early_drowsy": self.is_early_drowsy,
            "eye_state": self.eye_state,
            "closed_frames": self.closed_frames,
            "partial_frames": self.partial_frames,
            "threshold": self.ear_threshold,
            "close_threshold": self.close_threshold,
            "open_threshold": self.open_threshold,
        }

    def reset(self):
        self.closed_frames = 0
        self.partial_frames = 0
        self.is_drowsy = False
        self.is_early_drowsy = False
        self.eye_state = DrowsinessState.OPEN
