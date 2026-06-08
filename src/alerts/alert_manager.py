"""
AegisADAS Alert Manager
Manages multi-level alert escalation with cooldown logic.
"""

import time
import threading
import os


class AlertManager:
    """
    Manages a 3-level alert escalation system:
    - Level 1 (CAUTION): Mild visual indicator + single beep
    - Level 2 (WARNING): Persistent audio + flashing overlay
    - Level 3 (CRITICAL): Continuous alarm + intense visual
    
    Includes cooldown to prevent alert fatigue.
    """

    LEVEL_NONE = 0
    LEVEL_CAUTION = 1
    LEVEL_WARNING = 2
    LEVEL_CRITICAL = 3

    LEVEL_NAMES = {
        0: "NONE",
        1: "CAUTION",
        2: "WARNING",
        3: "CRITICAL"
    }

    def __init__(self, config=None):
        if config:
            self.enabled = config.enabled
            self.audio_enabled = config.audio_enabled
            self.escalation_seconds = config.escalation_seconds
            self.cooldown_seconds = config.cooldown_seconds
            self.volume = config.volume
        else:
            self.enabled = True
            self.audio_enabled = True
            self.escalation_seconds = [3, 7, 12]
            self.cooldown_seconds = 10.0
            self.volume = 0.8

        self.current_level = self.LEVEL_NONE
        self._alert_start_time = None
        self._last_alert_time = 0
        self._alert_count = 0
        self._is_playing_audio = False

        # Audio setup
        self._audio_initialized = False
        if self.audio_enabled:
            self._init_audio()

    def _init_audio(self):
        """Initialize audio system using platform-appropriate method."""
        try:
            import subprocess
            # Test if 'afplay' is available (macOS)
            result = subprocess.run(
                ['which', 'afplay'],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                self._audio_method = 'afplay'
                self._audio_initialized = True
                return
        except Exception:
            pass

        # Fallback: try pygame
        try:
            import pygame
            pygame.mixer.init()
            self._audio_method = 'pygame'
            self._audio_initialized = True
        except ImportError:
            self._audio_method = None
            self._audio_initialized = False

    def _play_beep(self, frequency=1000, duration_ms=200):
        """Generate and play a beep sound."""
        if not self._audio_initialized or self._is_playing_audio:
            return

        def _play():
            self._is_playing_audio = True
            try:
                if self._audio_method == 'afplay':
                    # Use macOS system sound
                    import subprocess
                    # Generate a beep using say command (macOS)
                    subprocess.run(
                        ['afplay', '/System/Library/Sounds/Tink.aiff'],
                        capture_output=True,
                        timeout=2
                    )
                elif self._audio_method == 'pygame':
                    import pygame
                    import numpy as np
                    sample_rate = 22050
                    n_samples = int(sample_rate * duration_ms / 1000)
                    t = np.linspace(0, duration_ms / 1000, n_samples,
                                    dtype=np.float32)
                    wave = np.sin(2 * np.pi * frequency * t)
                    wave = (wave * 32767 * self.volume).astype(np.int16)
                    stereo = np.column_stack((wave, wave))
                    sound = pygame.sndarray.make_sound(stereo)
                    sound.play()
                    pygame.time.wait(duration_ms)
            except Exception:
                pass
            finally:
                self._is_playing_audio = False

        thread = threading.Thread(target=_play, daemon=True)
        thread.start()

    def update(self, attention_level):
        """
        Update alert state based on the attention scorer's level.
        
        Args:
            attention_level: str, one of "ALERT", "CAUTION", "WARNING", "CRITICAL"
            
        Returns:
            int: current alert level (0-3)
        """
        if not self.enabled:
            return self.LEVEL_NONE

        now = time.time()

        # Map attention level to alert need
        needs_alert = attention_level in ("CAUTION", "WARNING", "CRITICAL")

        if not needs_alert:
            # Driver is alert — reset escalation
            self._alert_start_time = None
            self.current_level = self.LEVEL_NONE
            return self.LEVEL_NONE

        # Start tracking alert duration
        if self._alert_start_time is None:
            self._alert_start_time = now

        elapsed = now - self._alert_start_time

        # Determine escalation level based on duration
        new_level = self.LEVEL_NONE
        if len(self.escalation_seconds) >= 3 and \
                elapsed >= self.escalation_seconds[2]:
            new_level = self.LEVEL_CRITICAL
        elif len(self.escalation_seconds) >= 2 and \
                elapsed >= self.escalation_seconds[1]:
            new_level = self.LEVEL_WARNING
        elif len(self.escalation_seconds) >= 1 and \
                elapsed >= self.escalation_seconds[0]:
            new_level = self.LEVEL_CAUTION

        # Also escalate immediately for critical attention levels
        if attention_level == "CRITICAL":
            new_level = max(new_level, self.LEVEL_WARNING)
        elif attention_level == "WARNING":
            new_level = max(new_level, self.LEVEL_CAUTION)

        # Check cooldown before escalating
        if new_level > self.current_level:
            if now - self._last_alert_time >= self.cooldown_seconds or \
                    self.current_level == self.LEVEL_NONE:
                self.current_level = new_level
                self._last_alert_time = now
                self._alert_count += 1

                # Trigger audio based on level
                if self.audio_enabled:
                    if new_level == self.LEVEL_CAUTION:
                        self._play_beep(800, 150)
                    elif new_level == self.LEVEL_WARNING:
                        self._play_beep(1200, 300)
                    elif new_level == self.LEVEL_CRITICAL:
                        self._play_beep(1600, 500)

        return self.current_level

    @property
    def level_name(self):
        return self.LEVEL_NAMES.get(self.current_level, "NONE")

    @property
    def alert_count(self):
        return self._alert_count

    def get_status(self):
        return {
            "level": self.current_level,
            "level_name": self.level_name,
            "alert_count": self._alert_count,
            "escalation_elapsed": (
                time.time() - self._alert_start_time
                if self._alert_start_time else 0
            )
        }

    def reset(self):
        self.current_level = self.LEVEL_NONE
        self._alert_start_time = None
        self._alert_count = 0
