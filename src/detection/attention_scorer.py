"""
AegisADAS Attention Scorer
Fuses all detection signals into a single continuous attention score (0-100).
"""


class AttentionScorer:
    """
    Computes a unified Driver Attention Score (0-100) by fusing:
    - Eye Aspect Ratio (drowsiness signal)
    - Mouth Aspect Ratio (yawn/fatigue signal)
    - Head Pose (distraction signal)
    - Blink Rate (fatigue signal)
    
    Uses exponential moving average for smooth transitions.
    """

    LEVEL_ALERT = "ALERT"
    LEVEL_CAUTION = "CAUTION"
    LEVEL_WARNING = "WARNING"
    LEVEL_CRITICAL = "CRITICAL"

    def __init__(self, config=None):
        if config:
            self.w_ear = config.weights.ear
            self.w_mar = config.weights.mar
            self.w_head = config.weights.head_pose
            self.w_blink = config.weights.blink_rate
            self.alpha = config.smoothing_alpha
            self.thresh_alert = config.thresholds.alert
            self.thresh_caution = config.thresholds.caution
            self.thresh_warning = config.thresholds.warning
        else:
            self.w_ear = 0.30
            self.w_mar = 0.20
            self.w_head = 0.25
            self.w_blink = 0.25
            self.alpha = 0.15
            self.thresh_alert = 80
            self.thresh_caution = 50
            self.thresh_warning = 25

        self._smoothed_score = 100.0
        self._raw_score = 100.0
        self.level = self.LEVEL_ALERT

    def _ear_to_score(self, ear, ear_threshold):
        """
        Convert EAR to a 0-1 score.
        1.0 = fully open, 0.0 = fully closed.
        """
        if ear >= ear_threshold * 1.5:
            return 1.0
        elif ear <= ear_threshold * 0.5:
            return 0.0
        else:
            # Linear interpolation between closed and open
            range_size = ear_threshold * 1.0  # from 0.5*thresh to 1.5*thresh
            return (ear - ear_threshold * 0.5) / range_size

    def _mar_to_score(self, mar, mar_threshold, is_yawning):
        """
        Convert MAR/yawn state to a 0-1 score.
        1.0 = no yawning, 0.0 = actively yawning.
        """
        if is_yawning:
            return 0.1  # Actively yawning = very low score
        elif mar > mar_threshold * 0.8:
            # Approaching yawn threshold
            return 0.5
        else:
            return 1.0

    def _head_pose_to_score(self, is_distracted, head_pose=None):
        """
        Convert head pose/distraction state to a 0-1 score.
        """
        if is_distracted:
            return 0.0

        if head_pose is None:
            return 0.5  # Unknown = moderate concern

        # Score based on how centered the head is
        yaw = abs(head_pose.get("yaw", 0))
        pitch = head_pose.get("pitch", 0)

        yaw_score = max(0.0, 1.0 - (yaw / 45.0))
        pitch_score = max(0.0, 1.0 - (abs(pitch) / 30.0))

        return (yaw_score + pitch_score) / 2.0

    def _blink_rate_to_score(self, blinks_per_minute, is_abnormal):
        """
        Convert blink rate to a 0-1 score.
        Normal range (~15-20 bpm) = 1.0
        Too high or too low = reduced score
        """
        if is_abnormal:
            return 0.3

        low, high = 15, 20
        if low <= blinks_per_minute <= high:
            return 1.0
        elif blinks_per_minute > high:
            # Slightly elevated but not abnormal
            return max(0.4, 1.0 - (blinks_per_minute - high) / 20.0)
        elif blinks_per_minute == 0:
            return 0.7  # No data yet, assume OK
        else:
            return max(0.5, blinks_per_minute / low)

    def update(self, ear, mar, is_yawning, is_distracted,
               blinks_per_minute, is_abnormal_blink_rate,
               ear_threshold=0.22, mar_threshold=0.65,
               head_pose=None):
        """
        Compute the attention score from all signals.
        
        Args:
            ear: float, current Eye Aspect Ratio
            mar: float, current Mouth Aspect Ratio
            is_yawning: bool
            is_distracted: bool
            blinks_per_minute: int
            is_abnormal_blink_rate: bool
            ear_threshold: float (from config)
            mar_threshold: float (from config)
            head_pose: dict with pitch/yaw/roll or None
            
        Returns:
            float: smoothed attention score (0-100)
        """
        # Compute sub-scores (each 0-1)
        s_ear = self._ear_to_score(ear, ear_threshold)
        s_mar = self._mar_to_score(mar, mar_threshold, is_yawning)
        s_head = self._head_pose_to_score(is_distracted, head_pose)
        s_blink = self._blink_rate_to_score(
            blinks_per_minute, is_abnormal_blink_rate
        )

        # Weighted fusion
        raw = (
            self.w_ear * s_ear +
            self.w_mar * s_mar +
            self.w_head * s_head +
            self.w_blink * s_blink
        )

        # Scale to 0-100
        self._raw_score = raw * 100.0

        # Exponential moving average smoothing
        self._smoothed_score = (
            self.alpha * self._raw_score +
            (1 - self.alpha) * self._smoothed_score
        )

        # Determine alert level
        score = self._smoothed_score
        if score >= self.thresh_alert:
            self.level = self.LEVEL_ALERT
        elif score >= self.thresh_caution:
            self.level = self.LEVEL_CAUTION
        elif score >= self.thresh_warning:
            self.level = self.LEVEL_WARNING
        else:
            self.level = self.LEVEL_CRITICAL

        return self._smoothed_score

    @property
    def score(self):
        """Current smoothed attention score (0-100)."""
        return self._smoothed_score

    @property
    def raw_score(self):
        """Current raw (unsmoothed) attention score (0-100)."""
        return self._raw_score

    def get_status(self):
        return {
            "score": round(self._smoothed_score, 1),
            "raw_score": round(self._raw_score, 1),
            "level": self.level
        }

    def reset(self):
        self._smoothed_score = 100.0
        self._raw_score = 100.0
        self.level = self.LEVEL_ALERT
