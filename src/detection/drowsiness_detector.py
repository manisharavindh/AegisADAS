class DrowsinessDetector:
    def __init__(
        self,
        ear_threshold=0.22,
        consecutive_frames_threshold=20
    ):
        self.ear_threshold = ear_threshold
        self.consecutive_frames_threshold = consecutive_frames_threshold
        self.closed_frames = 0
        self.is_drowsy = False

    def update(self, ear):
        """
        Update detector state using latest EAR value.
        Returns True if driver is drowsy.
        """

        if ear < self.ear_threshold:
            self.closed_frames += 1
        else:
            self.closed_frames = 0
            self.is_drowsy = False

        if self.closed_frames >= self.consecutive_frames_threshold:
            self.is_drowsy = True

        return self.is_drowsy

    def get_status(self):
        return {
            "drowsy": self.is_drowsy,
            "closed_frames": self.closed_frames,
            "threshold": self.ear_threshold
        }

    def reset(self):
        self.closed_frames = 0
        self.is_drowsy = False
