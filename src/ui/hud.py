"""
AegisADAS Heads-Up Display (Enhanced)
Premium automotive-grade HUD overlay with glassmorphism panels,
multi-ring score gauge, sparklines, head pose compass, and
calibration overlay.
"""

import cv2
import numpy as np
import time
import math
from .colors import Colors


class HUD:
    """
    Renders a premium heads-up display overlay on the camera frame.

    Features:
    - Rounded glassmorphism panels with frosted effect
    - Multi-ring score gauge with gradient arc + PERCLOS ring
    - Metric bars with gradient fills, threshold markers, and sparklines
    - Head pose mini-compass
    - Calibration progress overlay
    - Face detection indicator with animated dots
    - Smooth status icons with pulse animation
    - Bottom status bar with session info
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

        # Sparkline histories
        self._ear_history = []
        self._mar_history = []
        self._score_history = []
        self._max_sparkline = 60  # Last 60 values

        # Animation state
        self._pulse_phase = 0.0
        self._no_face_dots = 0
        self._no_face_timer = 0

    def _update_fps(self):
        """Track FPS using a sliding window."""
        now = time.time()
        self._frame_times.append(now)

        while len(self._frame_times) > 30:
            self._frame_times.pop(0)

        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                self._fps = (len(self._frame_times) - 1) / elapsed

    def _update_sparklines(self, metrics):
        """Track recent metric values for sparkline rendering."""
        self._ear_history.append(metrics.get("ear", 0))
        self._mar_history.append(metrics.get("mar", 0))
        self._score_history.append(metrics.get("score", 100))

        if len(self._ear_history) > self._max_sparkline:
            self._ear_history.pop(0)
        if len(self._mar_history) > self._max_sparkline:
            self._mar_history.pop(0)
        if len(self._score_history) > self._max_sparkline:
            self._score_history.pop(0)

    def _draw_rounded_rect(self, frame, x, y, w, h, radius=8, color=None,
                            alpha=0.65, border_color=None):
        """
        Draw a rounded rectangle with semi-transparency (glassmorphism style).
        Uses overlapping rectangles + circles for rounded corners.
        """
        if color is None:
            color = Colors.PANEL_BG
        if border_color is None:
            border_color = Colors.PANEL_BORDER

        overlay = frame.copy()

        # Main body (center rect)
        cv2.rectangle(overlay, (x + radius, y), (x + w - radius, y + h), color, -1)
        cv2.rectangle(overlay, (x, y + radius), (x + w, y + h - radius), color, -1)

        # Four corner circles
        cv2.circle(overlay, (x + radius, y + radius), radius, color, -1)
        cv2.circle(overlay, (x + w - radius, y + radius), radius, color, -1)
        cv2.circle(overlay, (x + radius, y + h - radius), radius, color, -1)
        cv2.circle(overlay, (x + w - radius, y + h - radius), radius, color, -1)

        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Border
        pts = np.array([
            [x + radius, y], [x + w - radius, y],
            [x + w, y + radius], [x + w, y + h - radius],
            [x + w - radius, y + h], [x + radius, y + h],
            [x, y + h - radius], [x, y + radius]
        ], np.int32)
        cv2.polylines(frame, [pts], True, border_color, 1, cv2.LINE_AA)

    def _draw_bar(self, frame, x, y, width, height, value, max_value,
                  color, label="", show_value=True, threshold=None):
        """
        Draw a metric bar with rounded ends, gradient fill,
        and optional threshold marker.
        """
        # Background bar with rounded ends
        cv2.rectangle(frame, (x, y), (x + width, y + height),
                      Colors.GRAY_DARK, -1)

        # Filled portion with gradient effect
        fill_w = int((min(value, max_value) / max_value) * width) if max_value > 0 else 0
        if fill_w > 2:
            # Gradient: darker at left, brighter at right
            dark_color = Colors.lerp_color(color, Colors.GRAY_DARK, 0.4)
            for i in range(fill_w):
                t = i / max(fill_w - 1, 1)
                col = Colors.lerp_color(dark_color, color, t)
                cv2.line(frame, (x + i, y), (x + i, y + height), col, 1)

        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + height),
                      Colors.GRAY_MID, 1)

        # Threshold marker
        if threshold is not None and max_value > 0:
            tx = x + int((threshold / max_value) * width)
            if 0 < tx - x < width:
                cv2.line(frame, (tx, y - 2), (tx, y + height + 2),
                         Colors.AMBER, 1)

        # Label
        if label:
            cv2.putText(frame, label, (x, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        Colors.GRAY_LIGHT, 1, cv2.LINE_AA)

        # Value text
        if show_value:
            val_text = f"{value:.2f}" if isinstance(value, float) else str(value)
            cv2.putText(frame, val_text,
                        (x + width + 5, y + height - 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        Colors.WHITE, 1, cv2.LINE_AA)

    def _draw_sparkline(self, frame, x, y, width, height, values,
                         color, max_val=None):
        """
        Draw a mini sparkline chart showing recent value history.
        """
        if len(values) < 2:
            return

        if max_val is None:
            max_val = max(values) * 1.1 if max(values) > 0 else 1.0

        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + width, y + height),
                      Colors.PANEL_BG, -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        # Plot points
        n = len(values)
        points = []
        for i, v in enumerate(values):
            px = x + int((i / max(n - 1, 1)) * width)
            py = y + height - int((min(v, max_val) / max_val) * height)
            py = max(y, min(y + height, py))
            points.append((px, py))

        # Draw line
        for i in range(1, len(points)):
            cv2.line(frame, points[i - 1], points[i], color, 1, cv2.LINE_AA)

    def _draw_score_gauge(self, frame, cx, cy, radius, score, level,
                           perclos=None):
        """
        Draw a multi-ring circular attention score gauge.

        Outer ring: score arc with gradient color
        Inner ring (optional): PERCLOS level
        Center: large score number
        """
        color = Colors.score_color(score)

        # ─── Background ring ─────────────────────────────
        cv2.circle(frame, (cx, cy), radius, Colors.GRAY_DARK, -1)
        cv2.circle(frame, (cx, cy), radius, Colors.PANEL_BORDER, 2,
                   cv2.LINE_AA)

        # ─── Outer score arc ─────────────────────────────
        angle = int((score / 100.0) * 360)
        if angle > 0:
            # Draw gradient arc segment by segment
            segments = min(angle, 360)
            for i in range(0, segments, 3):
                seg_color = Colors.score_color(score * (i / max(segments, 1)))
                cv2.ellipse(frame, (cx, cy), (radius - 2, radius - 2),
                            -90, i, min(i + 4, segments), color, 4,
                            cv2.LINE_AA)

        # ─── Inner PERCLOS ring (if available) ───────────
        if perclos is not None:
            inner_r = radius - 10
            perclos_color = Colors.perclos_color(perclos)
            perclos_angle = int(min(perclos, 100) * 3.6)
            if perclos_angle > 0:
                cv2.ellipse(frame, (cx, cy), (inner_r, inner_r),
                            -90, 0, perclos_angle, perclos_color, 2,
                            cv2.LINE_AA)

        # ─── Score number (center) ───────────────────────
        score_text = f"{int(score)}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.8 if score >= 100 else 0.9
        thickness = 2

        text_size = cv2.getTextSize(score_text, font, scale, thickness)[0]
        text_x = cx - text_size[0] // 2
        text_y = cy + text_size[1] // 2 - 2

        # Glow effect (subtle shadow behind text)
        cv2.putText(frame, score_text, (text_x + 1, text_y + 1),
                    font, scale, Colors.GRAY_DARK, thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, score_text, (text_x, text_y),
                    font, scale, color, thickness, cv2.LINE_AA)

        # ─── Labels below gauge ──────────────────────────
        cv2.putText(frame, "ATTENTION", (cx - 30, cy + radius + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, Colors.GRAY_LIGHT, 1,
                    cv2.LINE_AA)

        level_color = Colors.status_color(level)
        level_w = cv2.getTextSize(level, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0]
        cv2.putText(frame, level, (cx - level_w // 2, cy + radius + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, level_color, 1,
                    cv2.LINE_AA)

    def _draw_compass(self, frame, cx, cy, radius, pitch, yaw):
        """
        Draw a mini head-pose compass showing head direction visually.
        Center dot = head position, moves based on yaw/pitch.
        """
        # Background circle
        cv2.circle(frame, (cx, cy), radius, Colors.GRAY_DARK, -1)
        cv2.circle(frame, (cx, cy), radius, Colors.PANEL_BORDER, 1,
                   cv2.LINE_AA)

        # Cross-hair
        cv2.line(frame, (cx - radius + 3, cy), (cx + radius - 3, cy),
                 Colors.GRAY_MID, 1)
        cv2.line(frame, (cx, cy - radius + 3), (cx, cy + radius - 3),
                 Colors.GRAY_MID, 1)

        # Head direction dot
        # Map yaw (-45 to 45) and pitch (-30 to 30) to circle area
        dx = int((yaw / 45.0) * (radius - 5))
        dy = int((-pitch / 30.0) * (radius - 5))  # Invert: up = negative pixel y

        # Clamp to circle
        dist_from_center = math.sqrt(dx * dx + dy * dy)
        max_dist = radius - 5
        if dist_from_center > max_dist:
            scale = max_dist / dist_from_center
            dx = int(dx * scale)
            dy = int(dy * scale)

        dot_x = cx + dx
        dot_y = cy + dy

        # Color based on distance from center (green = centered, red = off-axis)
        off_axis = dist_from_center / max_dist if max_dist > 0 else 0
        dot_color = Colors.lerp_color(Colors.NEON_GREEN, Colors.NEON_RED,
                                       min(1.0, off_axis * 1.3))

        cv2.circle(frame, (dot_x, dot_y), 4, dot_color, -1, cv2.LINE_AA)
        cv2.circle(frame, (dot_x, dot_y), 4, Colors.WHITE, 1, cv2.LINE_AA)

    def _draw_status_icon(self, frame, x, y, label, active, icon_type="dot"):
        """
        Draw a status indicator with icon and pulse animation when active.
        """
        color = Colors.NEON_RED if active else Colors.GREEN
        text_color = Colors.WHITE if active else Colors.GRAY_LIGHT

        # Pulse animation for active indicators
        if active:
            self._pulse_phase += 0.15
            pulse = abs(math.sin(self._pulse_phase))
            outer_radius = int(6 + pulse * 3)
            cv2.circle(frame, (x + 6, y + 6), outer_radius,
                       (*color[:3],), 1, cv2.LINE_AA)

        # Inner dot
        cv2.circle(frame, (x + 6, y + 6), 4, color, -1, cv2.LINE_AA)

        # Label
        state_text = "YES" if active else "NO"
        cv2.putText(frame, f"{label}: {state_text}",
                    (x + 16, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    text_color, 1, cv2.LINE_AA)

    def _draw_calibration_overlay(self, frame, progress, status="calibrating"):
        """
        Draw a calibration progress overlay during startup.
        Shows progress bar and instruction text.
        """
        h, w = frame.shape[:2]

        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), Colors.BLACK, -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Center panel
        pw, ph = 380, 140
        px = (w - pw) // 2
        py = (h - ph) // 2 - 20

        self._draw_rounded_rect(frame, px, py, pw, ph, radius=12,
                                 color=Colors.CALIBRATION_BG, alpha=0.85,
                                 border_color=Colors.CALIBRATION_PROGRESS)

        # Title
        title = "CALIBRATING..."
        ts = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.putText(frame, title, (px + (pw - ts[0]) // 2, py + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    Colors.CALIBRATION_PROGRESS, 2, cv2.LINE_AA)

        # Instruction
        instruction = "Look straight at the camera with eyes open"
        is_ = cv2.getTextSize(instruction, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
        cv2.putText(frame, instruction,
                    (px + (pw - is_[0]) // 2, py + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    Colors.CALIBRATION_TEXT, 1, cv2.LINE_AA)

        # Progress bar
        bar_x = px + 30
        bar_y = py + 75
        bar_w = pw - 60
        bar_h = 16

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      Colors.GRAY_DARK, -1)

        fill_w = int(progress * bar_w)
        if fill_w > 0:
            # Gradient fill
            for i in range(fill_w):
                t = i / max(bar_w - 1, 1)
                col = Colors.lerp_color(Colors.BLUE_ACCENT,
                                         Colors.CALIBRATION_PROGRESS, t)
                cv2.line(frame, (bar_x + i, bar_y),
                         (bar_x + i, bar_y + bar_h), col, 1)

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      Colors.PANEL_BORDER, 1)

        # Progress percentage
        pct_text = f"{int(progress * 100)}%"
        pt = cv2.getTextSize(pct_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
        cv2.putText(frame, pct_text,
                    (px + (pw - pt[0]) // 2, bar_y + bar_h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    Colors.WHITE, 1, cv2.LINE_AA)

    def _draw_no_face_indicator(self, frame):
        """Show animated 'NO FACE DETECTED' indicator."""
        h, w = frame.shape[:2]
        now = time.time()

        # Animated dots
        if now - self._no_face_timer > 0.5:
            self._no_face_dots = (self._no_face_dots + 1) % 4
            self._no_face_timer = now

        dots = "." * self._no_face_dots
        text = f"SEARCHING FOR FACE{dots}"
        font = cv2.FONT_HERSHEY_SIMPLEX

        ts = cv2.getTextSize(text, font, 0.5, 1)[0]
        tx = (w - ts[0]) // 2
        ty = h // 2

        # Background panel
        self._draw_rounded_rect(frame, tx - 15, ty - 25, ts[0] + 30, 40,
                                 radius=8, color=Colors.PANEL_BG, alpha=0.75)

        cv2.putText(frame, text, (tx, ty),
                    font, 0.5, Colors.GRAY_LIGHT, 1, cv2.LINE_AA)

    def render(self, frame, metrics):
        """
        Render the complete HUD overlay.

        Args:
            frame: numpy array (BGR), modified in-place
            metrics: dict with all detection metrics
                Additional keys supported:
                - calibration_progress: float (0-1)
                - calibration_status: str
                - perclos: float
                - glasses_detected: bool
                - trend: str

        Returns:
            frame with HUD overlay
        """
        self._update_fps()
        self._update_sparklines(metrics)
        h, w = frame.shape[:2]

        # ─── Calibration overlay ─────────────────────────
        cal_status = metrics.get("calibration_status", "ready")
        if cal_status == "calibrating":
            self._draw_calibration_overlay(
                frame, metrics.get("calibration_progress", 0))
            return frame

        # ─── No face indicator ───────────────────────────
        if not metrics.get("face_detected", False):
            self._draw_no_face_indicator(frame)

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

        # ─── Bottom status bar ───────────────────────────
        self._render_bottom_bar(frame, metrics, h, w)

        # ─── Eye ROI inset ───────────────────────────────
        if self.show_eye_roi and metrics.get("face_detected", False):
            self._render_eye_roi(frame, metrics)

        return frame

    def _render_landmarks(self, frame, metrics):
        """Draw eye and mouth landmark points with anti-aliasing."""
        if metrics.get("left_eye"):
            for point in metrics["left_eye"]:
                cv2.circle(frame, point, 2, Colors.EYE_LANDMARK, -1,
                           cv2.LINE_AA)

        if metrics.get("right_eye"):
            for point in metrics["right_eye"]:
                cv2.circle(frame, point, 2, Colors.EYE_LANDMARK, -1,
                           cv2.LINE_AA)

        if metrics.get("mouth_points"):
            mp = metrics["mouth_points"]
            cv2.circle(frame, mp['left'], 2, Colors.MOUTH_LANDMARK, -1,
                       cv2.LINE_AA)
            cv2.circle(frame, mp['right'], 2, Colors.MOUTH_LANDMARK, -1,
                       cv2.LINE_AA)
            for pt in mp.get('top', []):
                cv2.circle(frame, pt, 2, Colors.MOUTH_LANDMARK, -1,
                           cv2.LINE_AA)
            for pt in mp.get('bottom', []):
                cv2.circle(frame, pt, 2, Colors.MOUTH_LANDMARK, -1,
                           cv2.LINE_AA)

    def _render_head_pose(self, frame, head_pose):
        """Draw head pose direction arrow."""
        if head_pose and head_pose.get("nose_tip_2d") and \
                head_pose.get("nose_end_2d"):
            p1 = head_pose["nose_tip_2d"]
            p2 = head_pose["nose_end_2d"]
            cv2.arrowedLine(frame, p1, p2, Colors.POSE_ARROW, 2,
                            cv2.LINE_AA, tipLength=0.3)

    def _render_metrics_panel(self, frame, metrics, h, w):
        """Render the right-side metrics panel with premium styling."""
        panel_w = 195
        panel_h = 380
        panel_x = w - panel_w - 10
        panel_y = 10

        self._draw_rounded_rect(frame, panel_x, panel_y, panel_w, panel_h,
                                 radius=10)

        # ─── Title ───────────────────────────────────────
        cv2.putText(frame, "AEGIS ADAS",
                    (panel_x + 12, panel_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    Colors.CYAN, 1, cv2.LINE_AA)

        # Subtitle indicators
        glasses = metrics.get("glasses_detected", False)
        if glasses:
            cv2.putText(frame, "[GLASSES]",
                        (panel_x + 120, panel_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25,
                        Colors.AMBER, 1, cv2.LINE_AA)

        # Divider
        cv2.line(frame,
                 (panel_x + 10, panel_y + 30),
                 (panel_x + panel_w - 10, panel_y + 30),
                 Colors.PANEL_BORDER, 1)

        y_offset = panel_y + 42

        # ─── Attention Score Gauge ───────────────────────
        score = metrics.get("score", 100)
        level = metrics.get("level", "ALERT")
        perclos = metrics.get("perclos")

        gauge_cx = panel_x + panel_w // 2
        gauge_cy = y_offset + 38
        self._draw_score_gauge(frame, gauge_cx, gauge_cy, 38,
                                score, level, perclos)

        y_offset += 105

        # ─── EAR Bar + Sparkline ─────────────────────────
        ear = metrics.get("ear", 0)
        ear_threshold = metrics.get("ear_threshold", 0.22)
        ear_color = Colors.GREEN if ear > ear_threshold else Colors.RED
        self._draw_bar(frame, panel_x + 10, y_offset, 110, 10,
                       ear, 0.4, ear_color, "EAR",
                       threshold=ear_threshold)
        # Sparkline
        self._draw_sparkline(frame, panel_x + 135, y_offset,
                              50, 10, self._ear_history[-30:],
                              ear_color, max_val=0.4)
        y_offset += 26

        # ─── MAR Bar + Sparkline ─────────────────────────
        mar = metrics.get("mar", 0)
        mar_threshold = metrics.get("mar_threshold", 0.65)
        mar_color = Colors.GREEN if mar < mar_threshold else Colors.ORANGE
        self._draw_bar(frame, panel_x + 10, y_offset, 110, 10,
                       mar, 1.0, mar_color, "MAR",
                       threshold=mar_threshold)
        self._draw_sparkline(frame, panel_x + 135, y_offset,
                              50, 10, self._mar_history[-30:],
                              mar_color, max_val=1.0)
        y_offset += 26

        # ─── PERCLOS Bar ─────────────────────────────────
        if perclos is not None:
            perclos_color = Colors.perclos_color(perclos)
            self._draw_bar(frame, panel_x + 10, y_offset, 110, 10,
                           perclos, 50.0, perclos_color, "PERCLOS",
                           threshold=15.0)
            y_offset += 26

        # ─── Status Indicators ───────────────────────────
        is_drowsy = metrics.get("is_drowsy", False)
        is_yawning = metrics.get("is_yawning", False)
        is_distracted = metrics.get("is_distracted", False)

        self._draw_status_icon(frame, panel_x + 10, y_offset,
                                "DROWSY", is_drowsy)
        y_offset += 20

        self._draw_status_icon(frame, panel_x + 10, y_offset,
                                "YAWN", is_yawning)
        y_offset += 20

        self._draw_status_icon(frame, panel_x + 10, y_offset,
                                "DISTRACTED", is_distracted)
        y_offset += 25

        # ─── Rates ───────────────────────────────────────
        bpm = metrics.get("blinks_per_minute", 0)
        ypm = metrics.get("yawns_per_minute", 0)
        cv2.putText(frame, f"Blinks/min: {bpm}",
                    (panel_x + 10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, Colors.GRAY_LIGHT, 1,
                    cv2.LINE_AA)
        y_offset += 14
        cv2.putText(frame, f"Yawns/min: {ypm}",
                    (panel_x + 10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, Colors.GRAY_LIGHT, 1,
                    cv2.LINE_AA)
        y_offset += 18

        # ─── Head Pose Compass ───────────────────────────
        head_pose = metrics.get("head_pose")
        if head_pose:
            compass_r = 22
            compass_cx = panel_x + 30
            compass_cy = y_offset + compass_r

            cv2.putText(frame, "HEAD",
                        (compass_cx + compass_r + 8, compass_cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, Colors.GRAY_LIGHT,
                        1, cv2.LINE_AA)
            cv2.putText(frame, "POSE",
                        (compass_cx + compass_r + 8, compass_cy + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, Colors.GRAY_LIGHT,
                        1, cv2.LINE_AA)

            self._draw_compass(frame, compass_cx, compass_cy, compass_r,
                                head_pose.get("pitch", 0),
                                head_pose.get("yaw", 0))

            # Numeric values
            pitch = head_pose.get("pitch", 0)
            yaw = head_pose.get("yaw", 0)
            cv2.putText(frame, f"P:{pitch:+.0f} Y:{yaw:+.0f}",
                        (compass_cx + compass_r + 8, compass_cy + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28,
                        Colors.GRAY_LIGHT, 1, cv2.LINE_AA)

    def _render_info_bar(self, frame, metrics):
        """Render top-left info bar with FPS and session time."""
        self._draw_rounded_rect(frame, 5, 5, 170, 45, radius=8, alpha=0.60)

        # FPS
        fps_color = Colors.GREEN if self._fps >= 20 else Colors.ORANGE
        cv2.putText(frame, f"FPS: {self._fps:.0f}",
                    (14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    fps_color, 1, cv2.LINE_AA)

        # Session time
        elapsed = time.time() - self._start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        cv2.putText(frame, f"Session: {mins:02d}:{secs:02d}",
                    (14, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    Colors.GRAY_LIGHT, 1, cv2.LINE_AA)

        # Alert count
        alert_count = metrics.get("alert_count", 0)
        if alert_count > 0:
            cv2.putText(frame, f"Alerts: {alert_count}",
                        (105, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        Colors.ORANGE, 1, cv2.LINE_AA)

    def _render_bottom_bar(self, frame, metrics, h, w):
        """Render bottom status bar with calibration and trend info."""
        bar_h = 24
        bar_y = h - bar_h - 5

        self._draw_rounded_rect(frame, 5, bar_y, w - 10, bar_h,
                                 radius=6, alpha=0.55)

        y_text = bar_y + 16

        # Calibration status
        cal_conf = metrics.get("calibration_confidence", 0)
        if cal_conf > 0:
            conf_color = Colors.GREEN if cal_conf > 0.7 else Colors.YELLOW
            cv2.putText(frame, f"CAL: {cal_conf:.0%}",
                        (12, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                        conf_color, 1, cv2.LINE_AA)

        # Score trend
        trend = metrics.get("trend", "stable")
        trend_color = Colors.GREEN if trend == "stable" else Colors.ORANGE
        trend_symbol = "→" if trend == "stable" else "↘"
        cv2.putText(frame, f"Trend: {trend_symbol} {trend}",
                    (90, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                    trend_color, 1, cv2.LINE_AA)

        # Microsleeps
        microsleeps = metrics.get("microsleeps", 0)
        if microsleeps > 0:
            cv2.putText(frame, f"Microsleeps: {microsleeps}",
                        (230, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                        Colors.RED, 1, cv2.LINE_AA)

        # PERCLOS value
        perclos = metrics.get("perclos")
        if perclos is not None:
            pc_color = Colors.perclos_color(perclos)
            cv2.putText(frame, f"PERCLOS: {perclos:.1f}%",
                        (w - 145, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                        pc_color, 1, cv2.LINE_AA)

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

        # Position in bottom-left (above bottom bar)
        inset_x = 10
        inset_y = h - new_h - 35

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
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28,
                    Colors.CYAN, 1, cv2.LINE_AA)
