"""
AegisADAS Distraction Detector
Detects driver distraction based on head pose orientation.
"""


class DistractionDetector:
    """
    Detects driver distraction by monitoring head pose angles.
    Triggers when the driver looks away from the road for too long.
    """

    def __init__(self, config=None):
        if config:
            self.yaw_threshold = config.yaw_threshold
            self.pitch_down_threshold = config.pitch_down_threshold
            self.pitch_up_threshold = config.pitch_up_threshold
            self.duration_frames = config.duration_frames
        else:
            self.yaw_threshold = 35.0
            self.pitch_down_threshold = -25.0
            self.pitch_up_threshold = 20.0
            self.duration_frames = 15

        self.distracted_frames = 0
        self.is_distracted = False
        self.distraction_type = None  # 'left', 'right', 'down', 'up'

    def update(self, head_pose):
        """
        Update distraction state based on head pose data.
        
        Args:
            head_pose: dict with 'pitch', 'yaw', 'roll' keys (degrees)
                       or None if head pose unavailable
                       
        Returns:
            bool: True if driver is distracted
        """
        if head_pose is None:
            # No head pose data — can't determine distraction
            self.distracted_frames = 0
            self.is_distracted = False
            self.distraction_type = None
            return False

        pitch = head_pose["pitch"]
        yaw = head_pose["yaw"]

        # Check if looking away
        looking_away = False
        direction = None

        if abs(yaw) > self.yaw_threshold:
            looking_away = True
            direction = "left" if yaw > 0 else "right"
        elif pitch < self.pitch_down_threshold:
            looking_away = True
            direction = "down"
        elif pitch > self.pitch_up_threshold:
            looking_away = True
            direction = "up"

        if looking_away:
            self.distracted_frames += 1
            self.distraction_type = direction
        else:
            self.distracted_frames = 0
            self.is_distracted = False
            self.distraction_type = None

        if self.distracted_frames >= self.duration_frames:
            self.is_distracted = True

        return self.is_distracted

    def get_status(self):
        return {
            "distracted": self.is_distracted,
            "distracted_frames": self.distracted_frames,
            "direction": self.distraction_type,
            "threshold_frames": self.duration_frames
        }

    def reset(self):
        self.distracted_frames = 0
        self.is_distracted = False
        self.distraction_type = None
