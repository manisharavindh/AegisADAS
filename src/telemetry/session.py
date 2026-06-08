"""
AegisADAS Session Manager
Manages session lifecycle — directories, timing, and metadata.
"""

import os
import json
from datetime import datetime


class Session:
    """
    Manages a monitoring session lifecycle.
    
    Each session gets its own directory under data/logs/ with:
    - session_info.json: session metadata
    - telemetry.csv / telemetry.jsonl: continuous data
    - events.jsonl: discrete events (alerts, state changes)
    - summary.json: generated on session end
    """

    def __init__(self, config=None):
        if config:
            base_dir = config.log_directory
        else:
            base_dir = "data/logs"

        self.start_time = datetime.now()
        self.session_id = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(base_dir, f"session_{self.session_id}")
        self.end_time = None

        # Create session directory
        os.makedirs(self.session_dir, exist_ok=True)

        # Counters for summary
        self.frame_count = 0
        self.drowsy_frames = 0
        self.yawn_count = 0
        self.distraction_frames = 0
        self.alert_count = 0
        self.blink_count = 0

        # State tracking for time-in-state
        self._state_times = {
            "ALERT": 0.0,
            "CAUTION": 0.0,
            "WARNING": 0.0,
            "CRITICAL": 0.0,
        }
        self._last_state = "ALERT"
        self._last_state_time = self.start_time

        # Save session info
        self._save_session_info()

    def _save_session_info(self):
        """Save initial session metadata."""
        info = {
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat(),
            "platform": os.uname().sysname if hasattr(os, 'uname') else "unknown"
        }
        info_path = os.path.join(self.session_dir, "session_info.json")
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)

    def update_state(self, level):
        """Track time spent in each attention level."""
        now = datetime.now()
        elapsed = (now - self._last_state_time).total_seconds()

        if self._last_state in self._state_times:
            self._state_times[self._last_state] += elapsed

        self._last_state = level
        self._last_state_time = now

    def increment_frame(self):
        self.frame_count += 1

    def increment_drowsy(self):
        self.drowsy_frames += 1

    def increment_yawn(self):
        self.yawn_count += 1

    def increment_distraction(self):
        self.distraction_frames += 1

    def increment_alert(self):
        self.alert_count += 1

    def increment_blink(self):
        self.blink_count += 1

    def end(self):
        """End the session and finalize state times."""
        self.end_time = datetime.now()
        # Finalize last state
        self.update_state(self._last_state)

    @property
    def duration_seconds(self):
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    @property
    def log_dir(self):
        return self.session_dir
