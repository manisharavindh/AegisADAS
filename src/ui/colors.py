"""
AegisADAS Color System (Enhanced)
Centralized color definitions with gradient support, color interpolation,
and theme capabilities for the premium HUD.
"""


class Colors:
    """Color constants in BGR format for OpenCV."""

    # ─── Base Colors ─────────────────────────────────────
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY_DARK = (40, 40, 40)
    GRAY_MID = (80, 80, 80)
    GRAY_LIGHT = (160, 160, 160)
    GRAY_LIGHTER = (200, 200, 200)

    # ─── Status Colors ───────────────────────────────────
    GREEN = (0, 220, 100)          # Alert / Awake
    GREEN_BRIGHT = (0, 255, 120)   # Active indicator
    YELLOW = (0, 220, 255)         # Caution
    ORANGE = (0, 140, 255)         # Warning
    RED = (0, 0, 255)              # Critical / Drowsy
    RED_SOFT = (40, 40, 220)       # Softer red for backgrounds
    CYAN = (255, 220, 0)           # Info / Metrics
    CYAN_BRIGHT = (255, 255, 50)   # Bright accent

    # ─── Accent Colors ───────────────────────────────────
    BLUE_ACCENT = (255, 160, 40)   # Highlights
    BLUE_SOFT = (200, 140, 60)     # Subtle blue
    PURPLE = (200, 60, 180)        # Blink indicator
    TEAL = (200, 200, 0)           # Head pose axes
    EMERALD = (100, 200, 50)       # Positive indicators
    AMBER = (0, 180, 255)          # Caution accents

    # ─── Neon Accents (for active state indicators) ──────
    NEON_GREEN = (0, 255, 128)
    NEON_RED = (50, 50, 255)
    NEON_ORANGE = (0, 165, 255)
    NEON_CYAN = (255, 255, 0)

    # ─── Landmark Colors ─────────────────────────────────
    EYE_LANDMARK = (0, 255, 0)     # Green dots on eyes
    MOUTH_LANDMARK = (255, 180, 0) # Cyan dots on mouth
    POSE_ARROW = (0, 255, 255)     # Yellow arrow for head direction

    # ─── Panel Colors ────────────────────────────────────
    PANEL_BG = (25, 25, 30)        # Dark panel background
    PANEL_BORDER = (55, 55, 65)    # Panel border
    PANEL_BG_LIGHT = (35, 35, 42)  # Slightly lighter panel
    PANEL_HIGHLIGHT = (45, 45, 55) # Highlighted panel element

    # ─── Gradient Start/End Colors ───────────────────────
    GRADIENT_GREEN = (0, 200, 80)
    GRADIENT_YELLOW = (0, 200, 240)
    GRADIENT_RED = (0, 40, 240)

    # ─── Calibration Colors ──────────────────────────────
    CALIBRATION_BG = (50, 40, 20)
    CALIBRATION_PROGRESS = (255, 200, 0)
    CALIBRATION_TEXT = (255, 230, 180)

    @staticmethod
    def lerp_color(c1, c2, t):
        """
        Linearly interpolate between two BGR colors.

        Args:
            c1: tuple (B, G, R) start color
            c2: tuple (B, G, R) end color
            t: float 0.0 (= c1) to 1.0 (= c2)

        Returns:
            tuple (B, G, R) interpolated color
        """
        t = max(0.0, min(1.0, t))
        return (
            int(c1[0] + (c2[0] - c1[0]) * t),
            int(c1[1] + (c2[1] - c1[1]) * t),
            int(c1[2] + (c2[2] - c1[2]) * t),
        )

    @staticmethod
    def with_alpha(color, alpha):
        """
        Return a color tuple with an alpha value appended.
        Note: OpenCV doesn't natively support alpha; this is used
        as a parameter for addWeighted blending.

        Args:
            color: tuple (B, G, R)
            alpha: float 0.0 - 1.0

        Returns:
            tuple (B, G, R, alpha)
        """
        return (*color, alpha)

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
            "CALIBRATING": Colors.CALIBRATION_PROGRESS,
        }
        return level_map.get(level, Colors.WHITE)

    @staticmethod
    def score_color(score):
        """
        Get a smoothly interpolated color based on attention score (0-100).
        Green at 100 → Yellow at 60 → Orange at 35 → Red at 0.
        Uses lerp for smooth gradient transitions.
        """
        if score >= 75:
            t = (score - 75) / 25.0
            return Colors.lerp_color(Colors.GRADIENT_YELLOW, Colors.GRADIENT_GREEN, t)
        elif score >= 35:
            t = (score - 35) / 40.0
            return Colors.lerp_color(Colors.ORANGE, Colors.GRADIENT_YELLOW, t)
        else:
            t = score / 35.0
            return Colors.lerp_color(Colors.GRADIENT_RED, Colors.ORANGE, t)

    @staticmethod
    def perclos_color(perclos):
        """
        Get color for PERCLOS value.
        Green < 8%, Yellow 8-15%, Red > 15%.
        """
        if perclos < 8:
            return Colors.GREEN
        elif perclos < 15:
            t = (perclos - 8) / 7.0
            return Colors.lerp_color(Colors.YELLOW, Colors.ORANGE, t)
        else:
            t = min(1.0, (perclos - 15) / 10.0)
            return Colors.lerp_color(Colors.ORANGE, Colors.RED, t)
