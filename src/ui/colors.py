"""
AegisADAS Color System
Centralized color definitions for the HUD and visual elements.
"""


class Colors:
    """Color constants in BGR format for OpenCV."""

    # ─── Base Colors ─────────────────────────────────────
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY_DARK = (40, 40, 40)
    GRAY_MID = (80, 80, 80)
    GRAY_LIGHT = (160, 160, 160)

    # ─── Status Colors ───────────────────────────────────
    GREEN = (0, 220, 100)          # Alert / Awake
    YELLOW = (0, 220, 255)         # Caution
    ORANGE = (0, 140, 255)         # Warning
    RED = (0, 0, 255)              # Critical / Drowsy
    CYAN = (255, 220, 0)           # Info / Metrics

    # ─── Accent Colors ───────────────────────────────────
    BLUE_ACCENT = (255, 160, 40)   # Highlights
    PURPLE = (200, 60, 180)        # Blink indicator
    TEAL = (200, 200, 0)           # Head pose axes

    # ─── Landmark Colors ─────────────────────────────────
    EYE_LANDMARK = (0, 255, 0)     # Green dots on eyes
    MOUTH_LANDMARK = (255, 180, 0) # Cyan dots on mouth
    POSE_ARROW = (0, 255, 255)     # Yellow arrow for head direction

    # ─── Panel Colors ────────────────────────────────────
    PANEL_BG = (30, 30, 30)        # Dark panel background
    PANEL_BORDER = (60, 60, 60)    # Panel border

    @staticmethod
    def status_color(level):
        """Get color for an attention/alert level string."""
        level_map = {
            "ALERT": Colors.GREEN,
            "AWAKE": Colors.GREEN,
            "CAUTION": Colors.YELLOW,
            "WARNING": Colors.ORANGE,
            "CRITICAL": Colors.RED,
            "DROWSY": Colors.RED,
            "NO FACE": Colors.GRAY_LIGHT,
        }
        return level_map.get(level, Colors.WHITE)

    @staticmethod
    def score_color(score):
        """
        Get a color interpolated based on attention score (0-100).
        Green at 100 → Yellow at 50 → Red at 0.
        """
        if score >= 75:
            # Green to Yellow
            t = (score - 75) / 25.0
            return (
                0,
                int(220 * t + 220 * (1 - t)),
                int(100 * t + 255 * (1 - t))
            )
        elif score >= 35:
            # Yellow to Orange
            t = (score - 35) / 40.0
            return (
                0,
                int(220 * t + 140 * (1 - t)),
                int(255 * t + 255 * (1 - t))
            )
        else:
            # Orange to Red
            t = score / 35.0
            return (
                0,
                int(140 * t),
                int(255 * t + 255 * (1 - t))
            )
