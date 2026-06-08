"""
AegisADAS Telemetry Logger (Enhanced)
Session-based structured logging with CSV and event tracking.
"""

import csv
import json
import os
import time
from datetime import datetime


class TelemetryLogger:
    """
    Enhanced telemetry logger with:
    - Session-based file organization
    - Structured CSV logging with all metrics
    - Event logging for discrete events (JSONL format)
    - Configurable log interval to manage file size
    """

    def __init__(self, session=None, config=None):
        """
        Args:
            session: Session object (provides log directory)
            config: TelemetryConfig dataclass
        """
        if session:
            self.log_dir = session.session_dir
        else:
            self.log_dir = "data/logs"
            os.makedirs(self.log_dir, exist_ok=True)

        if config:
            self.log_interval_ms = config.log_interval_ms
            self.event_logging = config.event_logging
        else:
            self.log_interval_ms = 100
            self.event_logging = True

        self._last_log_time = 0

        # CSV telemetry file
        self.csv_path = os.path.join(self.log_dir, "telemetry.csv")
        self._init_csv()

        # Event log (JSONL)
        if self.event_logging:
            self.event_path = os.path.join(self.log_dir, "events.jsonl")

    def _init_csv(self):
        """Initialize the CSV file with headers."""
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "ear",
                "mar",
                "attention_score",
                "attention_level",
                "is_drowsy",
                "is_yawning",
                "is_distracted",
                "blinks_per_minute",
                "yawns_per_minute",
                "head_pitch",
                "head_yaw",
                "alert_level",
                "fps"
            ])

    def log(self, ear=0.0, mar=0.0, attention_score=100.0,
            attention_level="ALERT", is_drowsy=False, is_yawning=False,
            is_distracted=False, blinks_per_minute=0, yawns_per_minute=0,
            head_pitch=0.0, head_yaw=0.0, alert_level=0, fps=0.0):
        """
        Log a telemetry data point (rate-limited).
        """
        now = time.time()
        elapsed_ms = (now - self._last_log_time) * 1000

        if elapsed_ms < self.log_interval_ms:
            return  # Skip — too soon

        self._last_log_time = now
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp,
                round(ear, 4),
                round(mar, 4),
                round(attention_score, 1),
                attention_level,
                int(is_drowsy),
                int(is_yawning),
                int(is_distracted),
                blinks_per_minute,
                yawns_per_minute,
                round(head_pitch, 1),
                round(head_yaw, 1),
                alert_level,
                round(fps, 1)
            ])

    def log_event(self, event_type, details=None):
        """
        Log a discrete event (state change, alert triggered, etc).
        
        Args:
            event_type: str, e.g. "DROWSINESS_DETECTED", "ALERT_TRIGGERED"
            details: dict with additional context
        """
        if not self.event_logging:
            return

        event = {
            "timestamp": datetime.now().isoformat(),
            "event": event_type,
            "details": details or {}
        }

        with open(self.event_path, "a") as f:
            f.write(json.dumps(event) + "\n")