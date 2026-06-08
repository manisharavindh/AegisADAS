"""
AegisADAS Blink Detector
Tracks blink events and blink rate using EAR transitions.
"""

import time
from collections import deque


class BlinkDetector:
    """
    Detects individual blinks and tracks blink rate (blinks per minute).
    Uses EAR transitions: eyes open → closed → open = 1 blink.
    
    High blink rate is a fatigue indicator.
    Very low blink rate can indicate highway hypnosis / staring.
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

    def update(self, ear):
        """
        Update blink detector with latest EAR value.
        
        Args:
            ear: float, current Eye Aspect Ratio
            
        Returns:
            bool: True if a blink was just completed this frame
        """
        blink_detected = False

        if ear < self.ear_threshold:
            self._closed_frames += 1
            self._eyes_were_closed = True
        else:
            if self._eyes_were_closed:
                # Eyes just opened — check if it was a valid blink
                if (self.min_blink_frames <= self._closed_frames
                        <= self.max_blink_frames):
                    blink_detected = True
                    self._blink_timestamps.append(time.time())
                    self._last_blink_was_long = False
                elif self._closed_frames > self.max_blink_frames:
                    # Too long to be a blink — possible microsleep
                    self._last_blink_was_long = True

            self._closed_frames = 0
            self._eyes_were_closed = False

        # Prune old blink timestamps
        now = time.time()
        while (self._blink_timestamps and
               now - self._blink_timestamps[0] > self._window_seconds):
            self._blink_timestamps.popleft()

        return blink_detected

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

    def get_status(self):
        return {
            "blinks_per_minute": self.blinks_per_minute,
            "abnormal_rate": self.is_abnormal_rate,
            "closed_frames": self._closed_frames,
            "last_blink_long": self._last_blink_was_long
        }

    def reset(self):
        self._closed_frames = 0
        self._eyes_were_closed = False
        self._blink_timestamps.clear()
        self._last_blink_was_long = False
