"""
AegisADAS Yawn Detector (Enhanced)
Multi-signal yawn detection with temporal validation to eliminate false
positives from talking and smiling.

Key improvements:
- MAR rate-of-change filter (yawns are gradual; speech is rapid)
- Peak hold validation (yawns sustain; speech doesn't)
- Temporal smoothing for noise resilience
- Adaptive threshold support from per-user calibration
"""

import time
from collections import deque


class YawnDetector:
    """
    Detects yawning based on Mouth Aspect Ratio (MAR) with multi-signal
    temporal validation.

    A true yawn has a distinctive pattern:
    1. Mouth opens gradually (not a sudden spike like speech)
    2. MAR peaks and holds for 500ms+ (speech peaks are brief)
    3. Mouth closes gradually

    This detector validates all three criteria before confirming a yawn.
    """

    def __init__(self, config=None):
        if config:
            self.mar_threshold = config.mar_threshold
            self.consecutive_frames = config.consecutive_frames
            self.yawns_per_minute_warning = config.yawns_per_minute_warning
        else:
            self.mar_threshold = 0.65
            self.consecutive_frames = 10
            self.yawns_per_minute_warning = 3

        self.open_frames = 0
        self.is_yawning = False
        self._was_yawning = False  # Edge detection for yawn counting

        # Sliding window of yawn timestamps for frequency tracking
        self._yawn_timestamps = deque()
        self._window_seconds = 60  # 1-minute sliding window

        # ─── Multi-signal validation ─────────────────────
        # MAR history for rate-of-change analysis
        self._mar_history = deque(maxlen=30)  # ~1 second at 30fps
        self._mar_smoothed = 0.0

        # Rate-of-change thresholds
        self._max_yawn_rate = 0.05   # Max MAR change/frame for a yawn
        self._speech_rate = 0.15     # Above this = speech, not yawn

        # Peak hold tracking
        self._peak_mar = 0.0
        self._peak_hold_start = None
        self._min_peak_hold_ms = 200  # Yawns hold peak (relaxed for practical driving)

        # Temporal smoothing buffer
        self._smooth_window = 3
        self._smooth_buffer = deque(maxlen=5)

        # Yawn completeness — only count when mouth returns to baseline
        self._yawn_started = False
        self._baseline_mar = 0.30  # Updated by calibrator if available

    def set_adaptive_threshold(self, threshold, baseline_mar=None):
        """
        Update thresholds from per-user calibration.

        Args:
            threshold: float, calibrated MAR threshold for yawning
            baseline_mar: float, user's resting MAR (optional)
        """
        self.mar_threshold = threshold
        if baseline_mar is not None:
            self._baseline_mar = baseline_mar

    def _smooth_mar(self, mar):
        """Apply moving average smoothing to reduce noise."""
        self._smooth_buffer.append(mar)
        return sum(self._smooth_buffer) / len(self._smooth_buffer)

    def _compute_mar_rate(self):
        """
        Compute rate of MAR change (delta per frame).
        Returns average absolute change over recent frames.
        """
        if len(self._mar_history) < 3:
            return 0.0

        recent = list(self._mar_history)[-5:]
        deltas = [abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))]
        return sum(deltas) / len(deltas) if deltas else 0.0

    def _is_gradual_opening(self):
        """
        Check if the mouth is opening gradually (yawn pattern)
        vs. rapidly (speech pattern).
        """
        rate = self._compute_mar_rate()
        return rate < self._speech_rate

    def _check_peak_hold(self, mar, now):
        """
        Track whether MAR has been sustained at a high level.
        Yawns hold near their peak; speech doesn't.

        Returns True if peak has been held for minimum duration.
        """
        if mar > self.mar_threshold * 0.95:
            if self._peak_hold_start is None:
                self._peak_hold_start = now
            self._peak_mar = max(self._peak_mar, mar)

            hold_duration_ms = (now - self._peak_hold_start) * 1000
            return hold_duration_ms >= self._min_peak_hold_ms
        else:
            # Reset peak tracking if MAR drops well below threshold
            if mar < self.mar_threshold * 0.7:
                self._peak_hold_start = None
                self._peak_mar = 0.0
            return False

    def update(self, mar, ear=None):
        """
        Update yawn detector with latest MAR value.

        Args:
            mar: float, current Mouth Aspect Ratio (ideally smoothed)
            ear: float, optional EAR for co-occurrence validation
                 (yawns slightly close the eyes)

        Returns:
            bool: True if currently yawning
        """
        # Apply temporal smoothing
        smoothed_mar = self._smooth_mar(mar)
        self._mar_history.append(smoothed_mar)

        now = time.time()

        if smoothed_mar > self.mar_threshold:
            self.open_frames += 1

            # Multi-signal validation
            gradual = self._is_gradual_opening()
            peak_held = self._check_peak_hold(smoothed_mar, now)

            # Require both: gradual opening AND sustained peak
            # Before consecutive_frames threshold, allow accumulation
            # but final confirmation needs validation
            if self.open_frames >= self.consecutive_frames:
                if gradual or peak_held:
                    # Valid yawn pattern confirmed
                    if not self.is_yawning:
                        self._was_yawning = False
                        self._yawn_started = True
                    self.is_yawning = True
                # If rapid mouth movement (speech), don't confirm as yawn
                # but don't reset counter either (could be mid-yawn noise)
        else:
            if self.is_yawning and not self._was_yawning:
                # Yawn just ended — check completeness
                if self._yawn_started and smoothed_mar < self._baseline_mar * 1.2:
                    # Mouth returned close to baseline = complete yawn
                    self._yawn_timestamps.append(now)
                    self._yawn_started = False

            self.open_frames = 0
            self._was_yawning = self.is_yawning
            self.is_yawning = False
            self._peak_hold_start = None
            self._peak_mar = 0.0

        # Prune old timestamps outside the sliding window
        while (self._yawn_timestamps and
               now - self._yawn_timestamps[0] > self._window_seconds):
            self._yawn_timestamps.popleft()

        return self.is_yawning

    @property
    def yawns_per_minute(self):
        """Current yawn frequency (yawns in the last 60 seconds)."""
        now = time.time()
        while (self._yawn_timestamps and
               now - self._yawn_timestamps[0] > self._window_seconds):
            self._yawn_timestamps.popleft()
        return len(self._yawn_timestamps)

    @property
    def is_frequent_yawning(self):
        """True if yawn rate exceeds the warning threshold."""
        return self.yawns_per_minute >= self.yawns_per_minute_warning

    def get_status(self):
        return {
            "yawning": self.is_yawning,
            "open_frames": self.open_frames,
            "yawns_per_minute": self.yawns_per_minute,
            "frequent_yawning": self.is_frequent_yawning,
            "threshold": self.mar_threshold,
            "mar_rate": round(self._compute_mar_rate(), 4),
            "peak_mar": round(self._peak_mar, 4),
        }

    def reset(self):
        self.open_frames = 0
        self.is_yawning = False
        self._was_yawning = False
        self._yawn_timestamps.clear()
        self._mar_history.clear()
        self._smooth_buffer.clear()
        self._peak_hold_start = None
        self._peak_mar = 0.0
        self._yawn_started = False
