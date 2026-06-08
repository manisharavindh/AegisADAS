"""
AegisADAS Visual Alert Effects
Renders alert visual overlays on the camera frame.
"""

import cv2
import numpy as np
import time


class VisualAlert:
    """
    Renders visual alert effects on the video frame based on alert level.
    
    Effects:
    - CAUTION: Subtle yellow border
    - WARNING: Pulsing orange border + "WARNING" banner
    - CRITICAL: Flashing red overlay + "CRITICAL" banner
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

    def render(self, frame, alert_level, alert_name=""):
        """
        Apply visual alert overlay to the frame.
        
        Args:
            frame: numpy array (BGR image), modified in-place
            alert_level: int (0=none, 1=caution, 2=warning, 3=critical)
            alert_name: str, alert level name for display
            
        Returns:
            frame: the modified frame
        """
        if alert_level == 0:
            return frame

        h, w = frame.shape[:2]
        now = time.time()

        if alert_level == 1:
            # CAUTION: Subtle border
            self._draw_border(frame, self.COLOR_CAUTION, thickness=3)

        elif alert_level == 2:
            # WARNING: Pulsing border + banner
            # Pulsing effect using sine wave
            pulse = abs(np.sin(now * 3))
            thickness = int(4 + pulse * 6)
            self._draw_border(frame, self.COLOR_WARNING, thickness=thickness)
            self._draw_banner(
                frame, "⚠ WARNING - FATIGUE DETECTED",
                self.COLOR_WARNING, h, w
            )

        elif alert_level == 3:
            # CRITICAL: Flashing red overlay + banner
            if now - self._last_flash_time >= self._flash_interval:
                self._flash_state = not self._flash_state
                self._last_flash_time = now

            if self._flash_state:
                # Red tint overlay
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h),
                              self.COLOR_CRITICAL, -1)
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            self._draw_border(frame, self.COLOR_CRITICAL, thickness=8)
            self._draw_banner(
                frame, "⚠ CRITICAL - WAKE UP!",
                self.COLOR_CRITICAL, h, w
            )

        return frame

    def _draw_border(self, frame, color, thickness=3):
        """Draw a colored border around the frame."""
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, thickness)

    def _draw_banner(self, frame, text, bg_color, h, w):
        """Draw an alert banner at the top of the frame."""
        banner_h = 45
        overlay = frame.copy()

        # Semi-transparent background
        cv2.rectangle(overlay, (0, 0), (w, banner_h), bg_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Text with shadow
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2

        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (banner_h + text_size[1]) // 2

        # Shadow
        cv2.putText(frame, text, (text_x + 1, text_y + 1),
                    font, font_scale, self.COLOR_TEXT_SHADOW, thickness + 1)
        # Main text
        cv2.putText(frame, text, (text_x, text_y),
                    font, font_scale, self.COLOR_TEXT, thickness)
