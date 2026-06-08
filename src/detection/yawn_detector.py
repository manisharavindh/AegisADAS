"""
AegisADAS Yawn Detector
Detects yawning using Mouth Aspect Ratio (MAR) with temporal tracking.
"""

import time
from collections import deque


class YawnDetector:
    """
    Detects yawning based on Mouth Aspect Ratio (MAR).
    Tracks yawn frequency over a sliding window for fatigue assessment.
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

    def update(self, mar):
        """
        Update yawn detector with latest MAR value.
        
        Args:
            mar: float, current Mouth Aspect Ratio
            
        Returns:
            bool: True if currently yawning
        """
        if mar > self.mar_threshold:
            self.open_frames += 1
        else:
            if self.is_yawning and not self._was_yawning:
                # Yawn just ended — record it
                self._yawn_timestamps.append(time.time())
            self.open_frames = 0
            self._was_yawning = self.is_yawning
            self.is_yawning = False

        if self.open_frames >= self.consecutive_frames:
            if not self.is_yawning:
                self._was_yawning = False
            self.is_yawning = True

        # Prune old timestamps outside the sliding window
        now = time.time()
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
            "threshold": self.mar_threshold
        }

    def reset(self):
        self.open_frames = 0
        self.is_yawning = False
        self._was_yawning = False
        self._yawn_timestamps.clear()
