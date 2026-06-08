<p align="center">
  <h1 align="center">🛡️ AegisADAS</h1>
  <p align="center">
    <strong>Advanced Embedded Guidance, Intelligence & Safety — ADAS Platform</strong>
  </p>
  <p align="center">
    Real-time driver monitoring system with multi-signal fatigue and distraction detection
  </p>
  <p align="center">
    <a href="#features">Features</a> •
    <a href="#architecture">Architecture</a> •
    <a href="#installation">Installation</a> •
    <a href="#usage">Usage</a> •
    <a href="#configuration">Configuration</a> •
    <a href="#testing">Testing</a>
  </p>
</p>

---

## Overview

AegisADAS is a computer vision-based Advanced Driver Assistance System that monitors driver alertness in real-time. It uses **MediaPipe Face Mesh** to track facial landmarks and computes multiple fatigue/distraction signals, fusing them into a unified **Attention Score** to provide multi-level safety alerts.

## Features

| Feature | Description |
|---------|-------------|
| 👁️ **Drowsiness Detection** | Eye Aspect Ratio (EAR) tracking with frame-count threshold |
| 🥱 **Yawn Detection** | Mouth Aspect Ratio (MAR) with sliding-window frequency tracking |
| 😶 **Blink Rate Monitoring** | Blink counting with abnormal rate detection and microsleep flagging |
| 🔄 **Head Pose Estimation** | 3D head orientation (pitch/yaw/roll) via solvePnP |
| 📵 **Distraction Detection** | Detects when driver looks away from road (left/right/down/up) |
| 🧠 **Attention Scoring** | Weighted fusion of all signals into 0-100 score with EMA smoothing |
| 🔔 **Multi-Level Alerts** | 3-level escalation (CAUTION → WARNING → CRITICAL) with audio |
| 🖥️ **Professional HUD** | Glassmorphism panels, score gauge, metric bars, eye ROI zoom |
| 📊 **Session Telemetry** | Per-session CSV logging, event tracking, post-session analytics |
| ⚙️ **YAML Configuration** | All thresholds and settings in a single `config.yaml` |

## Architecture

```
AegisADAS/
├── config.yaml                    # Central configuration
├── Makefile                       # Build commands
├── requirements.txt
├── src/
│   ├── main.py                    # Application entry point
│   ├── config/
│   │   └── settings.py            # Dataclass config loader
│   ├── vision/
│   │   ├── camera.py              # Camera capture
│   │   ├── face_analyzer.py       # Face landmark extraction (EAR, MAR, pose)
│   │   └── head_pose.py           # 3D head pose estimation
│   ├── detection/
│   │   ├── drowsiness_detector.py # EAR-based drowsiness
│   │   ├── yawn_detector.py       # MAR-based yawn detection
│   │   ├── blink_detector.py      # Blink rate tracking
│   │   ├── distraction_detector.py# Head pose distraction
│   │   └── attention_scorer.py    # Multi-signal fusion scorer
│   ├── alerts/
│   │   ├── alert_manager.py       # Escalation + audio alerts
│   │   └── visual_alert.py        # Frame overlay effects
│   ├── ui/
│   │   ├── hud.py                 # Heads-up display renderer
│   │   └── colors.py              # Color system
│   └── telemetry/
│       ├── logger.py              # Structured CSV/event logging
│       ├── session.py             # Session lifecycle manager
│       └── analytics.py           # Post-session summary
├── tests/
│   └── test_detectors.py          # Unit tests
└── .github/
    └── workflows/ci.yml           # GitHub Actions CI
```

### Data Flow

```
Camera → Face Analyzer → ┬→ Drowsiness Detector ─┐
                          ├→ Yawn Detector ────────┤
                          ├→ Blink Detector ───────┼→ Attention Scorer → Alert Manager → HUD
                          └→ Head Pose Estimator ──┤                                     ↓
                             └→ Distraction Det. ──┘                              Telemetry Logger
```

## Installation

### Prerequisites

- Python 3.10+
- Webcam (built-in or USB)
- macOS / Linux / Windows

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/AegisADAS.git
cd AegisADAS

# Install dependencies
pip install -r requirements.txt
# or
make install
```

## Usage

### Run the system

```bash
make run
# or
cd src && python main.py
```

### Controls

| Key | Action |
|-----|--------|
| `ESC` | Exit and generate session summary |

### Session Output

Each run creates a session directory under `data/logs/session_YYYYMMDD_HHMMSS/` containing:

- `telemetry.csv` — Continuous metric data
- `events.jsonl` — Discrete events (drowsiness detected, alerts, etc.)
- `session_info.json` — Session metadata
- `summary.json` — Post-session analytics report

## Configuration

All parameters are in [`config.yaml`](config.yaml). Key sections:

```yaml
detection:
  drowsiness:
    ear_threshold: 0.22       # Eye Aspect Ratio threshold
    consecutive_frames: 20    # Frames to confirm drowsiness
  yawn:
    mar_threshold: 0.65       # Mouth Aspect Ratio threshold
  distraction:
    yaw_threshold: 35.0       # Head turn threshold (degrees)

attention:
  weights:                    # Signal fusion weights
    ear: 0.30
    mar: 0.20
    head_pose: 0.25
    blink_rate: 0.25

alerts:
  escalation_seconds: [3, 7, 12]  # CAUTION → WARNING → CRITICAL
```

## Testing

```bash
make test
# or
python tests/test_detectors.py
```

Tests cover all 5 detection modules with 16 test cases.

## Technical Details

### Eye Aspect Ratio (EAR)

```
EAR = (|p2 - p6| + |p3 - p5|) / (2 × |p1 - p4|)
```

When eyes are open, EAR ≈ 0.25-0.30. When closed, EAR ≈ 0.05-0.15.

### Mouth Aspect Ratio (MAR)

```
MAR = avg(vertical_distances) / horizontal_distance
```

Normal MAR ≈ 0.2-0.4. During yawning, MAR > 0.65.

### Attention Score

Weighted fusion of 4 normalized sub-scores:

```
Score = w₁·EAR_score + w₂·MAR_score + w₃·HeadPose_score + w₄·BlinkRate_score
```

Smoothed with exponential moving average for stable transitions.

### Head Pose Estimation

Uses `cv2.solvePnP()` with 6 facial landmarks mapped to a generic 3D face model to estimate pitch, yaw, and roll angles.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file.
