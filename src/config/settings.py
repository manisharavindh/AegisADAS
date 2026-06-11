"""
AegisADAS Configuration System
Loads config.yaml and provides typed dataclass access to all settings.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import List, Tuple


# ─── Camera ──────────────────────────────────────────────────

@dataclass
class CameraConfig:
    index: int = 1
    resolution: Tuple[int, int] = (640, 480)
    fps: int = 30


# ─── Detection ───────────────────────────────────────────────

@dataclass
class DrowsinessConfig:
    ear_threshold: float = 0.22
    consecutive_frames: int = 20


@dataclass
class YawnConfig:
    mar_threshold: float = 0.65
    consecutive_frames: int = 10
    yawns_per_minute_warning: int = 3


@dataclass
class BlinkConfig:
    ear_blink_threshold: float = 0.21
    min_blink_frames: int = 1
    max_blink_frames: int = 7
    normal_blink_rate: Tuple[int, int] = (15, 20)
    high_blink_rate: int = 25


@dataclass
class DistractionConfig:
    yaw_threshold: float = 35.0
    pitch_down_threshold: float = -25.0
    pitch_up_threshold: float = 20.0
    duration_frames: int = 15


@dataclass
class DetectionConfig:
    drowsiness: DrowsinessConfig = field(default_factory=DrowsinessConfig)
    yawn: YawnConfig = field(default_factory=YawnConfig)
    blink: BlinkConfig = field(default_factory=BlinkConfig)
    distraction: DistractionConfig = field(default_factory=DistractionConfig)


# ─── Attention Scoring ───────────────────────────────────────

@dataclass
class AttentionWeights:
    ear: float = 0.30
    mar: float = 0.20
    head_pose: float = 0.25
    blink_rate: float = 0.25


@dataclass
class AttentionThresholds:
    alert: int = 80
    caution: int = 50
    warning: int = 25
    critical: int = 0


@dataclass
class AttentionConfig:
    weights: AttentionWeights = field(default_factory=AttentionWeights)
    smoothing_alpha: float = 0.15
    thresholds: AttentionThresholds = field(default_factory=AttentionThresholds)


# ─── Alerts ──────────────────────────────────────────────────

@dataclass
class AlertConfig:
    enabled: bool = True
    audio_enabled: bool = True
    escalation_seconds: List[float] = field(default_factory=lambda: [3, 7, 12])
    cooldown_seconds: float = 10.0
    volume: float = 0.8


# ─── Display ─────────────────────────────────────────────────

@dataclass
class DisplayConfig:
    show_landmarks: bool = True
    show_head_pose_axes: bool = True
    show_metrics_panel: bool = True
    show_eye_roi: bool = True
    theme: str = "dark"


# ─── Calibration ─────────────────────────────────────────────

@dataclass
class CalibrationConfig:
    enabled: bool = True
    calibration_frames: int = 60
    min_confidence: float = 0.7
    ear_threshold_ratio: float = 0.70
    ear_blink_ratio: float = 0.65
    mar_threshold_multiplier: float = 1.8
    auto_recalibrate: bool = False


# ─── Fairness ────────────────────────────────────────────────

@dataclass
class FairnessConfig:
    glasses_compensation: bool = True
    glasses_ear_variance_threshold: float = 0.015
    small_eye_mode: str = "auto"
    ear_temporal_window: int = 3
    mar_temporal_window: int = 3


# ─── Telemetry ───────────────────────────────────────────────

@dataclass
class TelemetryConfig:
    log_directory: str = "data/logs"
    log_format: str = "csv"
    log_interval_ms: int = 100
    session_summary: bool = True
    event_logging: bool = True


# ─── ESP32 ───────────────────────────────────────────────────

@dataclass
class ESP32Config:
    enabled: bool = False
    port: str = "auto"
    baud_rate: int = 115200
    send_interval_ms: int = 100
    protocol: str = "binary"


# ─── Root Config ─────────────────────────────────────────────

@dataclass
class AegisConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    fairness: FairnessConfig = field(default_factory=FairnessConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    esp32: ESP32Config = field(default_factory=ESP32Config)


def _apply_dict(dataclass_instance, data: dict):
    """Recursively apply dictionary values to a dataclass instance."""
    if data is None:
        return dataclass_instance

    for key, value in data.items():
        if hasattr(dataclass_instance, key):
            current = getattr(dataclass_instance, key)

            # If the current attribute is a dataclass, recurse
            if hasattr(current, '__dataclass_fields__'):
                _apply_dict(current, value)
            elif isinstance(value, list) and isinstance(current, tuple):
                setattr(dataclass_instance, key, tuple(value))
            else:
                setattr(dataclass_instance, key, value)

    return dataclass_instance


def load_config(config_path: str = None) -> AegisConfig:
    """
    Load configuration from a YAML file.
    
    Search order:
    1. Explicit path if provided
    2. config.yaml in project root (relative to src/)
    3. Fall back to defaults
    """
    if config_path is None:
        # Look for config.yaml relative to the project root
        src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        project_root = os.path.dirname(src_dir)
        config_path = os.path.join(project_root, "config.yaml")

    config = AegisConfig()

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            raw = yaml.safe_load(f)

        if raw:
            for section_name, section_data in raw.items():
                if hasattr(config, section_name) and isinstance(section_data, dict):
                    _apply_dict(getattr(config, section_name), section_data)

    return config
