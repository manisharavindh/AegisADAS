"""
AegisADAS Visual Alert Effects (Enhanced)
Premium alert overlays with vignette effects, smooth transitions,
and rounded banners.
"""

import cv2
import numpy as np
import time


class VisualAlert:
    """
    Renders visual alert effects on the video frame based on alert level.

    Effects:
    - CAUTION: Subtle warm border with gradient
    - WARNING: Pulsing vignette + rounded banner with icon
    - CRITICAL: Flashing radial vignette + intense banner
    """

    # Colors (BGR format)
    COLOR_CAUTION = (0, 200, 255)     # Yellow-orange
    COLOR_WARNING = (0, 120, 255)     # Orange
    COLOR_CRITICAL = (0, 0, 255)      # Red
    COLOR_TEXT = (255, 255, 255)       # White
    COLOR_TEXT_SHADOW = (0, 0, 0)      # Black

    def __init__(self):
        self._flash_state = False
        self._last_flash_time = 0
        self._flash_interval = 0.3  # seconds

        # Smooth transition state
        self._current_intensity = 0.0
        self._target_intensity = 0.0
        self._transition_speed = 0.15

        # Vignette cache (reused across frames for performance)
        self._vignette_cache = {}

    def _get_vignette(self, h, w, strength=0.5):
        """
        Create a radial vignette mask (darkens edges, clear center).
        Cached for performance since frame size rarely changes.
        """
        key = (h, w, int(strength * 100))
        if key not in self._vignette_cache:
            # Create radial gradient
            cx, cy = w // 2, h // 2
            max_dist = np.sqrt(cx * cx + cy * cy)

            Y, X = np.ogrid[:h, :w]
            dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)
            dist = dist / max_dist

            # Smooth falloff: clear in center, dark at edges
            vignette = np.clip(dist * strength * 2 - 0.3, 0, 1).astype(np.float32)
            self._vignette_cache[key] = vignette

        return self._vignette_cache[key]

    def _apply_vignette(self, frame, color, strength=0.4):
        """
        Apply a colored radial vignette effect to the frame.
        Darkens edges while keeping the center clear — less intrusive
        than a full border for the driver's central vision.
        """
        h, w = frame.shape[:2]
        vignette = self._get_vignette(h, w, strength)

        # Create color overlay
        color_layer = np.zeros_like(frame)
        color_layer[:] = color

        # Blend: frame * (1 - vignette) + color * vignette
        vignette_3d = np.stack([vignette] * 3, axis=-1)
        result = frame.astype(np.float32) * (1 - vignette_3d) + \
                 color_layer.astype(np.float32) * vignette_3d
        np.clip(result, 0, 255, out=result)
        frame[:] = result.astype(np.uint8)

    def _draw_gradient_border(self, frame, color, thickness=4):
        """Draw a border with gradient fade from edge inward."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        for i in range(thickness):
            alpha = 1.0 - (i / thickness) * 0.7
            t_color = tuple(int(c * alpha) for c in color)
            cv2.rectangle(overlay, (i, i), (w - 1 - i, h - 1 - i),
                          t_color, 1)

        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    def _draw_rounded_banner(self, frame, text, bg_color, h, w):
        """Draw a premium alert banner with rounded corners and icon."""
        banner_h = 42
        margin = 10
        radius = 12

        overlay = frame.copy()

        # Rounded banner background
        x1, y1 = margin, margin
        x2, y2 = w - margin, margin + banner_h

        # Draw rounded rectangle
        cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2),
                      bg_color, -1)
        cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius),
                      bg_color, -1)
        cv2.circle(overlay, (x1 + radius, y1 + radius), radius,
                   bg_color, -1)
        cv2.circle(overlay, (x2 - radius, y1 + radius), radius,
                   bg_color, -1)
        cv2.circle(overlay, (x1 + radius, y2 - radius), radius,
                   bg_color, -1)
        cv2.circle(overlay, (x2 - radius, y2 - radius), radius,
                   bg_color, -1)

        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Text with shadow
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (w - text_size[0]) // 2
        text_y = y1 + (banner_h + text_size[1]) // 2

        # Shadow
        cv2.putText(frame, text, (text_x + 1, text_y + 1),
                    font, font_scale, self.COLOR_TEXT_SHADOW, thickness + 1,
                    cv2.LINE_AA)
        # Main text
        cv2.putText(frame, text, (text_x, text_y),
                    font, font_scale, self.COLOR_TEXT, thickness,
                    cv2.LINE_AA)

    def render(self, frame, alert_level, alert_name=""):
        """
        Apply visual alert overlay to the frame with smooth transitions.

        Args:
            frame: numpy array (BGR image), modified in-place
            alert_level: int (0=none, 1=caution, 2=warning, 3=critical)
            alert_name: str, alert level name for display

        Returns:
            frame: the modified frame
        """
        if alert_level == 0:
            # Smooth fade-out
            self._target_intensity = 0.0
            self._current_intensity += (
                (self._target_intensity - self._current_intensity)
                * self._transition_speed
            )
            return frame

        # Smooth fade-in
        self._target_intensity = 1.0
        self._current_intensity += (
            (self._target_intensity - self._current_intensity)
            * self._transition_speed
        )

        h, w = frame.shape[:2]
        now = time.time()
        intensity = self._current_intensity

        if alert_level == 1:
            # CAUTION: Subtle gradient border
            self._draw_gradient_border(
                frame, self.COLOR_CAUTION,
                thickness=int(3 * intensity))

        elif alert_level == 2:
            # WARNING: Pulsing vignette + banner
            pulse = abs(np.sin(now * 3))
            vignette_strength = 0.25 + pulse * 0.15

            self._apply_vignette(frame, self.COLOR_WARNING,
                                  strength=vignette_strength * intensity)
            self._draw_gradient_border(
                frame, self.COLOR_WARNING,
                thickness=int((4 + pulse * 3) * intensity))
            self._draw_rounded_banner(
                frame, "WARNING - FATIGUE DETECTED",
                self.COLOR_WARNING, h, w)

        elif alert_level == 3:
            # CRITICAL: Flashing vignette + intense banner
            if now - self._last_flash_time >= self._flash_interval:
                self._flash_state = not self._flash_state
                self._last_flash_time = now

            if self._flash_state:
                self._apply_vignette(frame, self.COLOR_CRITICAL,
                                      strength=0.45 * intensity)

            self._draw_gradient_border(
                frame, self.COLOR_CRITICAL,
                thickness=int(6 * intensity))
            self._draw_rounded_banner(
                frame, "CRITICAL - WAKE UP!",
                self.COLOR_CRITICAL, h, w)

        return frame
