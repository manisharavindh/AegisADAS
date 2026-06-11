"""
AegisADAS Distraction Detector (Enhanced)
Head pose-based distraction detection with EMA smoothing, glance
allowance, and cumulative off-axis tracking.

Key improvements:
- EMA smoothing on head pose inputs to reduce solvePnP noise
- Glance vs. distraction differentiation (brief mirror checks are OK)
- Cumulative multi-direction off-axis tracking
"""

import time


class DistractionDetector:
    """
    Detects driver distraction by monitoring head pose angles.

    Differentiates between:
    - Brief glances (checking mirrors): head turns but returns within 1.5s → OK
    - Sustained distraction: head stays off-axis → alert

    Uses EMA smoothing to reduce noise from solvePnP jitter, which is
    especially important for glasses wearers and partial occlusion.
    """

    def __init__(self, config=None):
        if config:
            self.yaw_threshold = config.yaw_threshold
            self.pitch_down_threshold = config.pitch_down_threshold
            self.pitch_up_threshold = config.pitch_up_threshold
            self.duration_frames = config.duration_frames
        else:
            self.yaw_threshold = 35.0
            self.pitch_down_threshold = -25.0
            self.pitch_up_threshold = 20.0
            self.duration_frames = 15

        self.distracted_frames = 0
        self.is_distracted = False
        self.distraction_type = None  # 'left', 'right', 'down', 'up'

        # Baseline head pose (from calibration)
        self.baseline_pitch = 0.0
        self.baseline_yaw = 0.0

        # ─── EMA smoothing ───────────────────────────────
        self._smooth_alpha = 0.3  # Smoothing factor (lower = smoother)
        self._smoothed_yaw = 0.0
        self._smoothed_pitch = 0.0
        self._smoothed_roll = 0.0
        self._first_frame = True

        # ─── Glance allowance ────────────────────────────
        self._glance_start_time = None
        self._glance_allowance_seconds = 2.5  # Realistic driving mirror check
        self._in_glance = False

        # ─── Cumulative off-axis tracking ────────────────
        # Even if no single direction exceeds threshold for long enough,
        # frequent direction changes indicate unfocused driving
        self._off_axis_timestamps = []  # Recent off-axis frame times
        self._off_axis_window_seconds = 30
        self._off_axis_percentage_threshold = 40  # >40% off-axis in window = distracted

    def set_adaptive_baselines(self, pitch, yaw):
        """Set the calibrated "straight ahead" head pose."""
        self.baseline_pitch = pitch
        self.baseline_yaw = yaw

    def _smooth_pose(self, pitch, yaw, roll):
        """
        Apply Exponential Moving Average smoothing to head pose.
        Reduces jitter from solvePnP noise, especially with glasses
        or partial face occlusion.
        """
        if self._first_frame:
            self._smoothed_pitch = pitch
            self._smoothed_yaw = yaw
            self._smoothed_roll = roll
            self._first_frame = False
        else:
            self._smoothed_pitch = (self._smooth_alpha * pitch +
                                    (1 - self._smooth_alpha) * self._smoothed_pitch)
            self._smoothed_yaw = (self._smooth_alpha * yaw +
                                  (1 - self._smooth_alpha) * self._smoothed_yaw)
            self._smoothed_roll = (self._smooth_alpha * roll +
                                   (1 - self._smooth_alpha) * self._smoothed_roll)

        return self._smoothed_pitch, self._smoothed_yaw, self._smoothed_roll

    def update(self, head_pose):
        """
        Update distraction state based on head pose data.

        Args:
            head_pose: dict with 'pitch', 'yaw', 'roll' keys (degrees)
                       or None if head pose unavailable

        Returns:
            bool: True if driver is distracted
        """
        if head_pose is None:
            # No head pose data — can't determine distraction
            self.distracted_frames = 0
            self.is_distracted = False
            self.distraction_type = None
            self._in_glance = False
            return False

        now = time.time()

        # Apply EMA smoothing
        pitch, yaw, _ = self._smooth_pose(
            head_pose["pitch"],
            head_pose["yaw"],
            head_pose.get("roll", 0.0)
        )

        # Calculate relative pose (offset from calibrated center)
        rel_pitch = pitch - self.baseline_pitch
        rel_yaw = yaw - self.baseline_yaw

        # Check if looking away relative to center
        looking_away = False
        direction = None

        if abs(rel_yaw) > self.yaw_threshold:
            looking_away = True
            direction = "left" if rel_yaw > 0 else "right"
        elif rel_pitch < self.pitch_down_threshold:
            looking_away = True
            direction = "down"
        elif rel_pitch > self.pitch_up_threshold:
            looking_away = True
            direction = "up"

        # ─── Cumulative off-axis tracking ────────────────
        if looking_away:
            self._off_axis_timestamps.append(now)

        # Prune old off-axis timestamps
        self._off_axis_timestamps = [
            t for t in self._off_axis_timestamps
            if now - t <= self._off_axis_window_seconds
        ]

        # ─── Glance vs. distraction ─────────────────────
        if looking_away:
            self.distracted_frames += 1
            self.distraction_type = direction

            if self._glance_start_time is None:
                self._glance_start_time = now
                self._in_glance = True

            glance_duration = now - self._glance_start_time

            if glance_duration <= self._glance_allowance_seconds:
                # Still within glance allowance — don't trigger distraction yet
                # (driver might be checking mirrors)
                pass
            elif self.distracted_frames >= self.duration_frames:
                # Sustained off-axis gaze — this is distraction
                self.is_distracted = True
                self._in_glance = False
        else:
            # Looking forward again
            if self._in_glance:
                # Glance ended within allowance — reset cleanly
                self._in_glance = False

            self._glance_start_time = None
            self.distracted_frames = 0
            self.is_distracted = False
            self.distraction_type = None

        return self.is_distracted

    @property
    def off_axis_percentage(self):
        """
        Percentage of time spent looking away in the recent window.
        High values indicate unfocused driving even if no single
        distraction event lasted long enough to trigger an alert.
        """
        now = time.time()
        self._off_axis_timestamps = [
            t for t in self._off_axis_timestamps
            if now - t <= self._off_axis_window_seconds
        ]

        if not self._off_axis_timestamps:
            return 0.0

        # Approximate: each timestamp represents ~1/30th of a second
        off_axis_seconds = len(self._off_axis_timestamps) / 30.0
        return min(100.0, (off_axis_seconds / self._off_axis_window_seconds) * 100)

    @property
    def is_frequently_distracted(self):
        """True if driver is spending too much time looking away."""
        return self.off_axis_percentage > self._off_axis_percentage_threshold

    @property
    def smoothed_pose(self):
        """Get current smoothed head pose values."""
        return {
            "pitch": self._smoothed_pitch,
            "yaw": self._smoothed_yaw,
            "roll": self._smoothed_roll,
        }

    def get_status(self):
        return {
            "distracted": self.is_distracted,
            "distracted_frames": self.distracted_frames,
            "direction": self.distraction_type,
            "threshold_frames": self.duration_frames,
            "off_axis_pct": round(self.off_axis_percentage, 1),
            "smoothed_pitch": round(self._smoothed_pitch, 1),
            "smoothed_yaw": round(self._smoothed_yaw, 1),
        }

    def reset(self):
        self.distracted_frames = 0
        self.is_distracted = False
        self.distraction_type = None
        self._first_frame = True
        self._glance_start_time = None
        self._in_glance = False
        self._off_axis_timestamps.clear()
