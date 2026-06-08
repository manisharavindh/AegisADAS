"""
AegisADAS Heads-Up Display (HUD)
Professional overlay rendering for the driver monitoring feed.
"""

import cv2
import numpy as np
import time
from .colors import Colors


class HUD:
    """
    Renders a professional heads-up display overlay on the camera frame.
    
    Features:
    - Semi-transparent metric panels with glassmorphism style
    - Color-coded status indicators
    - Real-time metric bars (EAR, MAR, Attention Score)
    - FPS counter and session timer
    - Eye ROI zoom inset
    - Head pose direction axes
    """

    def __init__(self, config=None):
        if config:
            self.show_landmarks = config.show_landmarks
            self.show_head_pose_axes = config.show_head_pose_axes
            self.show_metrics_panel = config.show_metrics_panel
            self.show_eye_roi = config.show_eye_roi
        else:
            self.show_landmarks = True
            self.show_head_pose_axes = True
            self.show_metrics_panel = True
            self.show_eye_roi = True

        self._start_time = time.time()
        self._frame_times = []
        self._fps = 0

    def _update_fps(self):
        """Track FPS using a sliding window."""
        now = time.time()
        self._frame_times.append(now)

        # Keep last 30 frame timestamps
        while len(self._frame_times) > 30:
            self._frame_times.pop(0)

        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                self._fps = (len(self._frame_times) - 1) / elapsed

    def _draw_panel(self, frame, x, y, w, h, alpha=0.65):
        """Draw a semi-transparent dark panel with border."""
        overlay = frame.copy()
        # Background
        cv2.rectangle(overlay, (x, y), (x + w, y + h),
                      Colors.PANEL_BG, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        # Border
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      Colors.PANEL_BORDER, 1)

    def _draw_bar(self, frame, x, y, width, height, value, max_value,
                  color, label="", show_value=True):
        """
        Draw a horizontal metric bar with label.
        
        Args:
            value: current value
            max_value: maximum value for full bar
        """
        # Background bar
        cv2.rectangle(frame, (x, y), (x + width, y + height),
                      Colors.GRAY_DARK, -1)

        # Filled portion
        fill_w = int((min(value, max_value) / max_value) * width)
        if fill_w > 0:
            cv2.rectangle(frame, (x, y), (x + fill_w, y + height),
                          color, -1)

        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + height),
                      Colors.GRAY_MID, 1)

        # Label
        if label:
            cv2.putText(frame, label, (x, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        Colors.GRAY_LIGHT, 1)

        # Value text
        if show_value:
            val_text = f"{value:.2f}" if isinstance(value, float) else str(value)
            cv2.putText(frame, val_text,
                        (x + width + 5, y + height - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        Colors.WHITE, 1)

    def _draw_score_gauge(self, frame, x, y, score, level):
        """Draw a circular attention score gauge."""
        radius = 40
        center = (x + radius, y + radius)
        color = Colors.score_color(score)

        # Background circle
        cv2.circle(frame, center, radius, Colors.GRAY_DARK, -1)
        cv2.circle(frame, center, radius, Colors.GRAY_MID, 2)

        # Arc representing score (0-100 → 0-360 degrees)
        angle = int((score / 100.0) * 360)
        if angle > 0:
            cv2.ellipse(frame, center, (radius, radius),
                        -90, 0, angle, color, 4)

        # Score text
        score_text = f"{int(score)}"
        text_size = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, 2)[0]
        text_x = center[0] - text_size[0] // 2
        text_y = center[1] + text_size[1] // 2
        cv2.putText(frame, score_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Label
        cv2.putText(frame, "ATTENTION", (x + radius - 30, y + radius * 2 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, Colors.GRAY_LIGHT, 1)

        # Level text below
        level_color = Colors.status_color(level)
        cv2.putText(frame, level, (x + radius - 20, y + radius * 2 + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, level_color, 1)

    def _draw_status_indicator(self, frame, x, y, label, value, color):
        """Draw a small status indicator dot with label and value."""
        cv2.circle(frame, (x + 5, y + 5), 5, color, -1)
        cv2.putText(frame, f"{label}: {value}",
                    (x + 15, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    Colors.WHITE, 1)

    def render(self, frame, metrics):
        """
        Render the complete HUD overlay.
        
        Args:
            frame: numpy array (BGR), modified in-place
            metrics: dict with keys:
                - ear: float
                - mar: float
                - score: float (0-100)
                - level: str
                - is_drowsy: bool
                - is_yawning: bool
                - is_distracted: bool
                - blinks_per_minute: int
                - yawns_per_minute: int
                - head_pose: dict or None
                - left_eye: list of points
                - right_eye: list of points
                - mouth_points: dict or None
                - alert_level: int
                - alert_count: int
                - face_detected: bool
                
        Returns:
            frame with HUD overlay
        """
        self._update_fps()
        h, w = frame.shape[:2]

        # ─── Draw landmarks ──────────────────────────────
        if self.show_landmarks and metrics.get("face_detected", False):
            self._render_landmarks(frame, metrics)

        # ─── Draw head pose axes ─────────────────────────
        if self.show_head_pose_axes and metrics.get("head_pose"):
            self._render_head_pose(frame, metrics["head_pose"])

        # ─── Metrics panel (right side) ──────────────────
        if self.show_metrics_panel:
            self._render_metrics_panel(frame, metrics, h, w)

        # ─── Top-left info bar ───────────────────────────
        self._render_info_bar(frame, metrics)

        # ─── Eye ROI inset ───────────────────────────────
        if self.show_eye_roi and metrics.get("face_detected", False):
            self._render_eye_roi(frame, metrics)

        return frame

    def _render_landmarks(self, frame, metrics):
        """Draw eye and mouth landmark points."""
        if metrics.get("left_eye"):
            for point in metrics["left_eye"]:
                cv2.circle(frame, point, 2, Colors.EYE_LANDMARK, -1)

        if metrics.get("right_eye"):
            for point in metrics["right_eye"]:
                cv2.circle(frame, point, 2, Colors.EYE_LANDMARK, -1)

        if metrics.get("mouth_points"):
            mp = metrics["mouth_points"]
            cv2.circle(frame, mp['left'], 2, Colors.MOUTH_LANDMARK, -1)
            cv2.circle(frame, mp['right'], 2, Colors.MOUTH_LANDMARK, -1)
            for pt in mp.get('top', []):
                cv2.circle(frame, pt, 2, Colors.MOUTH_LANDMARK, -1)
            for pt in mp.get('bottom', []):
                cv2.circle(frame, pt, 2, Colors.MOUTH_LANDMARK, -1)

    def _render_head_pose(self, frame, head_pose):
        """Draw head pose direction arrow."""
        if head_pose and head_pose.get("nose_tip_2d") and \
                head_pose.get("nose_end_2d"):
            p1 = head_pose["nose_tip_2d"]
            p2 = head_pose["nose_end_2d"]
            cv2.arrowedLine(frame, p1, p2, Colors.POSE_ARROW, 2,
                            tipLength=0.3)

    def _render_metrics_panel(self, frame, metrics, h, w):
        """Render the right-side metrics panel."""
        panel_w = 180
        panel_h = 310
        panel_x = w - panel_w - 10
        panel_y = 10

        self._draw_panel(frame, panel_x, panel_y, panel_w, panel_h)

        # Title
        cv2.putText(frame, "AEGIS ADAS",
                    (panel_x + 10, panel_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    Colors.CYAN, 1)

        # Divider
        cv2.line(frame,
                 (panel_x + 10, panel_y + 30),
                 (panel_x + panel_w - 10, panel_y + 30),
                 Colors.GRAY_MID, 1)

        y_offset = panel_y + 42

        # Attention Score Gauge
        score = metrics.get("score", 100)
        level = metrics.get("level", "ALERT")
        self._draw_score_gauge(frame, panel_x + 50, y_offset, score, level)

        y_offset += 110

        # EAR Bar
        ear = metrics.get("ear", 0)
        ear_color = Colors.GREEN if ear > 0.22 else Colors.RED
        self._draw_bar(frame, panel_x + 10, y_offset, 120, 12,
                       ear, 0.4, ear_color, "EAR")
        y_offset += 30

        # MAR Bar
        mar = metrics.get("mar", 0)
        mar_color = Colors.GREEN if mar < 0.65 else Colors.ORANGE
        self._draw_bar(frame, panel_x + 10, y_offset, 120, 12,
                       mar, 1.0, mar_color, "MAR")
        y_offset += 30

        # Status indicators
        is_drowsy = metrics.get("is_drowsy", False)
        is_yawning = metrics.get("is_yawning", False)
        is_distracted = metrics.get("is_distracted", False)

        drowsy_color = Colors.RED if is_drowsy else Colors.GREEN
        yawn_color = Colors.ORANGE if is_yawning else Colors.GREEN
        distract_color = Colors.RED if is_distracted else Colors.GREEN

        self._draw_status_indicator(
            frame, panel_x + 10, y_offset,
            "DROWSY", "YES" if is_drowsy else "NO", drowsy_color
        )
        y_offset += 20

        self._draw_status_indicator(
            frame, panel_x + 10, y_offset,
            "YAWN", "YES" if is_yawning else "NO", yawn_color
        )
        y_offset += 20

        self._draw_status_indicator(
            frame, panel_x + 10, y_offset,
            "DISTRACTED", "YES" if is_distracted else "NO", distract_color
        )
        y_offset += 25

        # Blink & Yawn rates
        bpm = metrics.get("blinks_per_minute", 0)
        ypm = metrics.get("yawns_per_minute", 0)
        cv2.putText(frame, f"Blinks/min: {bpm}",
                    (panel_x + 10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, Colors.GRAY_LIGHT, 1)
        y_offset += 15
        cv2.putText(frame, f"Yawns/min: {ypm}",
                    (panel_x + 10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, Colors.GRAY_LIGHT, 1)

    def _render_info_bar(self, frame, metrics):
        """Render top-left info bar with FPS and session time."""
        h, w = frame.shape[:2]

        # Panel background
        self._draw_panel(frame, 5, 5, 200, 50, alpha=0.55)

        # FPS
        cv2.putText(frame, f"FPS: {self._fps:.0f}",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    Colors.CYAN, 1)

        # Session time
        elapsed = time.time() - self._start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        cv2.putText(frame, f"Session: {mins:02d}:{secs:02d}",
                    (12, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    Colors.GRAY_LIGHT, 1)

        # Alert count (top right of info bar)
        alert_count = metrics.get("alert_count", 0)
        if alert_count > 0:
            cv2.putText(frame, f"Alerts: {alert_count}",
                        (115, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        Colors.ORANGE, 1)

        # Head pose angles
        head_pose = metrics.get("head_pose")
        if head_pose:
            pitch = head_pose.get("pitch", 0)
            yaw = head_pose.get("yaw", 0)
            cv2.putText(frame, f"P:{pitch:+.0f} Y:{yaw:+.0f}",
                        (115, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        Colors.GRAY_LIGHT, 1)

    def _render_eye_roi(self, frame, metrics):
        """Render a zoomed eye region inset in the bottom-left corner."""
        left_eye = metrics.get("left_eye", [])
        right_eye = metrics.get("right_eye", [])

        if not left_eye or not right_eye:
            return

        h, w = frame.shape[:2]

        # Combine all eye points to find bounding box
        all_points = left_eye + right_eye
        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]

        margin = 20
        x1 = max(0, min(xs) - margin)
        y1 = max(0, min(ys) - margin)
        x2 = min(w, max(xs) + margin)
        y2 = min(h, max(ys) + margin)

        if x2 <= x1 or y2 <= y1:
            return

        # Extract and resize ROI
        roi = frame[y1:y2, x1:x2].copy()
        roi_h, roi_w = roi.shape[:2]

        if roi_w == 0 or roi_h == 0:
            return

        # Scale up 2x
        scale = 2.0
        new_w = int(roi_w * scale)
        new_h = int(roi_h * scale)
        roi_scaled = cv2.resize(roi, (new_w, new_h),
                                interpolation=cv2.INTER_LINEAR)

        # Position in bottom-left
        inset_x = 10
        inset_y = h - new_h - 10

        if inset_y < 0 or inset_x + new_w > w:
            return

        # Draw border and place ROI
        cv2.rectangle(frame,
                      (inset_x - 1, inset_y - 1),
                      (inset_x + new_w, inset_y + new_h),
                      Colors.CYAN, 1)
        frame[inset_y:inset_y + new_h, inset_x:inset_x + new_w] = roi_scaled

        # Label
        cv2.putText(frame, "EYE ROI",
                    (inset_x, inset_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                    Colors.CYAN, 1)
