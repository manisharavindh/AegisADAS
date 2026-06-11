"""
AegisADAS Attention Scorer (Enhanced)
Multi-signal fusion into a unified attention score with PERCLOS integration,
adaptive normalization, score momentum, and fatigue trend tracking.

Key improvements:
- PERCLOS as highest-weighted signal (research-validated drowsiness metric)
- Adaptive score normalization using calibrated baselines
- Score momentum: recovery requires sustained good signals
- Fatigue trend: declining average score adds penalty
"""

import time
from collections import deque


class AttentionScorer:
    """
    Computes a unified Driver Attention Score (0-100) by fusing:
    - Eye Aspect Ratio (drowsiness signal)
    - Mouth Aspect Ratio (yawn/fatigue signal)
    - Head Pose (distraction signal)
    - Blink Rate (fatigue signal)
    - PERCLOS (gold-standard drowsiness metric — highest weight)

    Uses exponential moving average with recovery momentum for
    smooth, realistic score transitions.
    """

    LEVEL_ALERT = "ALERT"
    LEVEL_CAUTION = "CAUTION"
    LEVEL_WARNING = "WARNING"
    LEVEL_CRITICAL = "CRITICAL"

    def __init__(self, config=None):
        if config:
            # Original weights (will be redistributed if PERCLOS available)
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

        # PERCLOS weight — redistributes from other weights
        self.w_perclos = 0.0  # Starts at 0, enabled when PERCLOS data available
        self._perclos_enabled = False

        self._smoothed_score = 100.0
        self._raw_score = 100.0
        self.level = self.LEVEL_ALERT

        # ─── Adaptive normalization ──────────────────────
        self._baseline_ear = 0.25   # Updated by calibrator
        self._ear_min = 0.05
        self._ear_max = 0.35
        self._baseline_mar = 0.30
        self._mar_threshold = 0.65

        # ─── Score momentum (recovery delay) ─────────────
        # When score drops low, require sustained good signals to recover
        self._momentum_alpha_up = 0.08    # Slow recovery
        self._momentum_alpha_down = 0.20  # Fast drop
        self._recovery_threshold = 40     # Below this, recovery is slower

        # ─── Fatigue trend tracking ──────────────────────
        self._score_history = deque(maxlen=300)  # ~10 seconds at 30fps
        self._trend_window_scores = deque(maxlen=9000)  # ~5 minutes at 30fps
        self._trend_penalty = 0.0

    def set_adaptive_baselines(self, baseline_ear, ear_min, ear_max,
                                baseline_mar, mar_threshold):
        """
        Update normalization ranges from per-user calibration.

        This is critical for fairness: a person with small eyes (baseline_ear=0.18)
        gets their EAR mapped to score using THEIR range, not a universal one.
        """
        self._baseline_ear = baseline_ear
        self._ear_min = ear_min
        self._ear_max = ear_max
        self._baseline_mar = baseline_mar
        self._mar_threshold = mar_threshold

    def enable_perclos(self, weight=0.30):
        """
        Enable PERCLOS as a signal source and redistribute weights.

        PERCLOS gets the highest weight because it's the most
        research-validated drowsiness metric (NHTSA, FMCSA studies).

        Redistribution: take weight proportionally from all other signals.
        """
        self._perclos_enabled = True
        self.w_perclos = weight

        # Scale down other weights proportionally
        remaining = 1.0 - weight
        total_original = self.w_ear + self.w_mar + self.w_head + self.w_blink
        if total_original > 0:
            scale = remaining / total_original
            self.w_ear *= scale
            self.w_mar *= scale
            self.w_head *= scale
            self.w_blink *= scale

    def _ear_to_score(self, ear, ear_threshold):
        """
        Convert EAR to a 0-1 score using adaptive normalization.
        Maps from the user's personal EAR range instead of hardcoded values.
        """
        # Use calibrated range if available
        low = self._ear_min
        high = self._ear_max

        if high <= low:
            high = low + 0.15  # Fallback

        if ear >= high:
            return 1.0
        elif ear <= low:
            return 0.0
        else:
            return (ear - low) / (high - low)

    def _mar_to_score(self, mar, mar_threshold, is_yawning):
        """
        Convert MAR/yawn state to a 0-1 score.
        Uses calibrated MAR threshold for accurate normalization.
        """
        if is_yawning:
            return 0.1  # Actively yawning = very low score
        elif mar > mar_threshold * 0.8:
            # Approaching yawn threshold
            return 0.5
        elif mar > mar_threshold * 0.6:
            return 0.75
        else:
            return 1.0

    def _head_pose_to_score(self, is_distracted, head_pose=None):
        """Convert head pose/distraction state to a 0-1 score."""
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
        """
        if is_abnormal:
            return 0.3

        low, high = 15, 20
        if low <= blinks_per_minute <= high:
            return 1.0
        elif blinks_per_minute > high:
            return max(0.4, 1.0 - (blinks_per_minute - high) / 20.0)
        elif blinks_per_minute == 0:
            return 0.7  # No data yet, assume OK
        else:
            return max(0.5, blinks_per_minute / low)

    def _perclos_to_score(self, perclos):
        """
        Convert PERCLOS to a 0-1 score.
        Based on NHTSA research thresholds:
        - < 8%  = fully alert (score 1.0)
        - 15%   = significant drowsiness (score 0.3)
        - > 25% = critical (score 0.0)
        """
        if perclos <= 5:
            return 1.0
        elif perclos <= 8:
            return 0.9
        elif perclos <= 15:
            # Linear interpolation from 0.9 to 0.3
            return 0.9 - (perclos - 8) * (0.6 / 7.0)
        elif perclos <= 25:
            # Linear from 0.3 to 0.0
            return 0.3 - (perclos - 15) * (0.3 / 10.0)
        else:
            return 0.0

    def _compute_trend_penalty(self):
        """
        Compute fatigue trend penalty from declining score average.
        If the average score has been declining over the last 5 minutes,
        apply a penalty to catch slow-onset fatigue that momentary
        metrics might miss.
        """
        if len(self._trend_window_scores) < 300:  # Need at least ~10 seconds
            return 0.0

        scores = list(self._trend_window_scores)
        third = len(scores) // 3

        early_avg = sum(scores[:third]) / max(third, 1)
        recent_avg = sum(scores[-third:]) / max(third, 1)

        decline = early_avg - recent_avg

        if decline > 15:
            return 10.0  # Significant decline
        elif decline > 8:
            return 5.0   # Moderate decline
        elif decline > 3:
            return 2.0   # Mild decline
        return 0.0

    def update(self, ear, mar, is_yawning, is_distracted,
               blinks_per_minute, is_abnormal_blink_rate,
               ear_threshold=0.22, mar_threshold=0.65,
               head_pose=None, perclos=None):
        """
        Compute the attention score from all signals.

        Args:
            ear: float, current Eye Aspect Ratio
            mar: float, current Mouth Aspect Ratio
            is_yawning: bool
            is_distracted: bool
            blinks_per_minute: int
            is_abnormal_blink_rate: bool
            ear_threshold: float (from config or calibrator)
            mar_threshold: float (from config or calibrator)
            head_pose: dict with pitch/yaw/roll or None
            perclos: float, PERCLOS percentage (0-100) or None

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

        # Add PERCLOS if available
        if self._perclos_enabled and perclos is not None:
            s_perclos = self._perclos_to_score(perclos)
            raw += self.w_perclos * s_perclos

        # Scale to 0-100
        self._raw_score = raw * 100.0

        # Apply fatigue trend penalty
        self._trend_penalty = self._compute_trend_penalty()
        penalized_raw = max(0.0, self._raw_score - self._trend_penalty)

        # ─── Score momentum (asymmetric smoothing) ───────
        # Score drops quickly but recovers slowly
        # This prevents the score from bouncing back to 100 after
        # a single good frame during genuine drowsiness
        if penalized_raw < self._smoothed_score:
            # Dropping — respond quickly
            alpha = self._momentum_alpha_down
        else:
            # Recovering — respond slowly, especially from low scores
            if self._smoothed_score < self._recovery_threshold:
                alpha = self._momentum_alpha_up * 0.5  # Extra slow recovery
            else:
                alpha = self._momentum_alpha_up

        self._smoothed_score = (
            alpha * penalized_raw +
            (1 - alpha) * self._smoothed_score
        )

        # Clamp
        self._smoothed_score = max(0.0, min(100.0, self._smoothed_score))

        # Track for trend analysis
        self._score_history.append(self._smoothed_score)
        self._trend_window_scores.append(self._smoothed_score)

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

    @property
    def trend(self):
        """Score trend direction."""
        if self._trend_penalty > 8:
            return "declining"
        elif self._trend_penalty > 2:
            return "slight_decline"
        return "stable"

    def get_status(self):
        return {
            "score": round(self._smoothed_score, 1),
            "raw_score": round(self._raw_score, 1),
            "level": self.level,
            "trend": self.trend,
            "trend_penalty": round(self._trend_penalty, 1),
            "perclos_enabled": self._perclos_enabled,
        }

    def reset(self):
        self._smoothed_score = 100.0
        self._raw_score = 100.0
        self.level = self.LEVEL_ALERT
        self._score_history.clear()
        self._trend_window_scores.clear()
        self._trend_penalty = 0.0
