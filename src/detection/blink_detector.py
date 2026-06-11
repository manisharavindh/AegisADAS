"""
AegisADAS Blink Detector (Enhanced)
Tracks blink events, blink rate, PERCLOS, and microsleep detection.

Key improvements:
- PERCLOS (Percentage of Eye Closure) — gold-standard drowsiness metric
- Microsleep detection with duration tracking
- Blink rate trend analysis (rising rate = fatigue onset)
- Adaptive threshold support from per-user calibration
"""

import time
from collections import deque


class BlinkDetector:
    """
    Detects individual blinks, tracks blink rate, and computes PERCLOS.

    PERCLOS (Percentage of Eye Closure) is the gold-standard drowsiness
    metric used in transportation safety research. It measures the
    fraction of time eyes are ≥80% closed in a rolling time window.

    PERCLOS > 15% = significant drowsiness (NHTSA validated threshold)
    """

    def __init__(self, config=None):
        if config:
            self.ear_threshold = config.ear_blink_threshold
            self.min_blink_frames = config.min_blink_frames
            self.max_blink_frames = config.max_blink_frames
            self.normal_blink_rate = config.normal_blink_rate
            self.high_blink_rate = config.high_blink_rate
        else:
            self.ear_threshold = 0.21
            self.min_blink_frames = 1
            self.max_blink_frames = 7
            self.normal_blink_rate = (15, 20)
            self.high_blink_rate = 25

        self._closed_frames = 0
        self._eyes_were_closed = False

        # Sliding window for blink rate
        self._blink_timestamps = deque()
        self._window_seconds = 60

        # Microsleep tracking
        self._last_blink_was_long = False
        self._microsleep_events = deque()  # Recent microsleep timestamps
        self._microsleep_threshold_frames = 15  # >15 frames ≈ 500ms at 30fps
        self._current_closure_start = None

        # ─── PERCLOS calculation ─────────────────────────
        # Track whether eyes are closed each frame in a rolling window
        self._perclos_window_seconds = 60
        self._eye_state_history = deque()  # (timestamp, is_closed) pairs
        self._perclos = 0.0

        # ─── Blink rate trend ────────────────────────────
        # Track blink rates in 2-minute buckets for trend analysis
        self._rate_history = deque(maxlen=10)  # Recent rate snapshots
        self._last_rate_snapshot = 0
        self._rate_snapshot_interval = 30  # Snapshot every 30 seconds

    def set_adaptive_threshold(self, ear_threshold):
        """Update blink EAR threshold from per-user calibration."""
        self.ear_threshold = ear_threshold

    def update(self, ear):
        """
        Update blink detector with latest EAR value.

        Args:
            ear: float, current Eye Aspect Ratio

        Returns:
            bool: True if a blink was just completed this frame
        """
        now = time.time()
        blink_detected = False
        is_closed = ear < self.ear_threshold

        # ─── PERCLOS tracking ────────────────────────────
        self._eye_state_history.append((now, is_closed))
        # Prune old entries
        while (self._eye_state_history and
               now - self._eye_state_history[0][0] > self._perclos_window_seconds):
            self._eye_state_history.popleft()
        # Compute PERCLOS
        self._update_perclos()

        # ─── Blink / microsleep detection ────────────────
        if is_closed:
            self._closed_frames += 1
            self._eyes_were_closed = True
            if self._current_closure_start is None:
                self._current_closure_start = now
        else:
            if self._eyes_were_closed:
                # Eyes just opened — classify the closure
                if (self.min_blink_frames <= self._closed_frames
                        <= self.max_blink_frames):
                    # Normal blink
                    blink_detected = True
                    self._blink_timestamps.append(now)
                    self._last_blink_was_long = False

                elif self._closed_frames > self.max_blink_frames:
                    # Too long for a blink
                    if self._closed_frames >= self._microsleep_threshold_frames:
                        # Microsleep detected
                        duration_ms = 0
                        if self._current_closure_start:
                            duration_ms = int((now - self._current_closure_start) * 1000)
                        self._microsleep_events.append({
                            "timestamp": now,
                            "duration_ms": duration_ms,
                            "closed_frames": self._closed_frames
                        })
                        # Keep only recent microsleeps
                        while (self._microsleep_events and
                               now - self._microsleep_events[0]["timestamp"] > 300):
                            self._microsleep_events.popleft()

                    self._last_blink_was_long = True

            self._closed_frames = 0
            self._eyes_were_closed = False
            self._current_closure_start = None

        # Prune old blink timestamps
        while (self._blink_timestamps and
               now - self._blink_timestamps[0] > self._window_seconds):
            self._blink_timestamps.popleft()

        # ─── Blink rate trend snapshots ──────────────────
        if now - self._last_rate_snapshot >= self._rate_snapshot_interval:
            self._rate_history.append({
                "time": now,
                "bpm": self.blinks_per_minute
            })
            self._last_rate_snapshot = now

        return blink_detected

    def _update_perclos(self):
        """
        Compute PERCLOS: percentage of time eyes were closed in the
        rolling window.

        PERCLOS thresholds (from NHTSA research):
        - < 8%  = alert
        - 8-15% = mild fatigue
        - > 15% = significant drowsiness
        - > 25% = critical
        """
        if not self._eye_state_history:
            self._perclos = 0.0
            return

        closed_count = sum(1 for _, closed in self._eye_state_history if closed)
        total_count = len(self._eye_state_history)
        self._perclos = (closed_count / total_count) * 100.0 if total_count > 0 else 0.0

    @property
    def perclos(self):
        """Current PERCLOS value (0-100%)."""
        return self._perclos

    @property
    def blinks_per_minute(self):
        """Current blink rate over the last 60 seconds."""
        now = time.time()
        while (self._blink_timestamps and
               now - self._blink_timestamps[0] > self._window_seconds):
            self._blink_timestamps.popleft()
        return len(self._blink_timestamps)

    @property
    def is_abnormal_rate(self):
        """True if blink rate is outside normal range."""
        bpm = self.blinks_per_minute
        low, high = self.normal_blink_rate
        return bpm > self.high_blink_rate or (bpm > 0 and bpm < low // 2)

    @property
    def recent_microsleeps(self):
        """Number of microsleep events in the last 5 minutes."""
        now = time.time()
        while (self._microsleep_events and
               now - self._microsleep_events[0]["timestamp"] > 300):
            self._microsleep_events.popleft()
        return len(self._microsleep_events)

    @property
    def blink_rate_trend(self):
        """
        Blink rate trend: 'rising', 'stable', or 'falling'.
        Rising blink rate over time indicates progressive fatigue.
        """
        if len(self._rate_history) < 3:
            return "stable"

        rates = [r["bpm"] for r in self._rate_history]
        early = sum(rates[:len(rates) // 2]) / max(len(rates) // 2, 1)
        recent = sum(rates[len(rates) // 2:]) / max(len(rates) - len(rates) // 2, 1)

        diff = recent - early
        if diff > 3:
            return "rising"
        elif diff < -3:
            return "falling"
        return "stable"

    def get_status(self):
        return {
            "blinks_per_minute": self.blinks_per_minute,
            "abnormal_rate": self.is_abnormal_rate,
            "closed_frames": self._closed_frames,
            "last_blink_long": self._last_blink_was_long,
            "perclos": round(self._perclos, 1),
            "microsleeps_5min": self.recent_microsleeps,
            "blink_trend": self.blink_rate_trend,
        }

    def reset(self):
        self._closed_frames = 0
        self._eyes_were_closed = False
        self._blink_timestamps.clear()
        self._last_blink_was_long = False
        self._microsleep_events.clear()
        self._eye_state_history.clear()
        self._rate_history.clear()
        self._perclos = 0.0
        self._current_closure_start = None
