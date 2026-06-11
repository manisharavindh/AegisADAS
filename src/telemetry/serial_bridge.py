"""
AegisADAS ESP32 Serial Bridge
Abstraction layer for sending metrics to an ESP32 microcontroller
over serial (UART). Designed for graceful fallback — all calls are
no-ops if no ESP32 is connected.

Protocol:
  Binary: [0xAE] [SCORE] [LEVEL] [FLAGS] [EAR*100] [MAR*100] [CHECKSUM]
  JSON:   {"s":85,"l":0,"d":0,"y":0,"e":28,"m":22}

The ESP32 side can drive:
- LED strip (color-coded attention level)
- Buzzer (alert tones)
- Vibration motor (haptic alerts)
- OLED display (score/status)
"""

import time
import threading
import struct
import json


class ESP32Bridge:
    """
    Serial bridge for ESP32 integration.

    Graceful by design:
    - If ESP32 is disabled in config → all methods are no-ops
    - If serial port not found → silently disabled
    - If serial disconnects mid-session → logs warning, continues without ESP32
    - Thread-safe: serial writes happen on a background thread

    Usage:
        bridge = ESP32Bridge(config)
        bridge.send(metrics)  # Non-blocking
        bridge.close()        # Cleanup
    """

    # Protocol constants
    START_BYTE = 0xAE
    PROTOCOL_VERSION = 1

    # Alert level mapping
    LEVEL_MAP = {
        "ALERT": 0,
        "CAUTION": 1,
        "WARNING": 2,
        "CRITICAL": 3,
    }

    def __init__(self, config=None):
        self.enabled = False
        self._serial = None
        self._lock = threading.Lock()
        self._last_send_time = 0
        self._send_interval_ms = 100
        self._protocol = "binary"
        self._connected = False
        self._error_count = 0
        self._max_errors = 5  # Disable after this many consecutive errors

        if config and config.enabled:
            self.enabled = True
            self._send_interval_ms = config.send_interval_ms
            self._protocol = config.protocol
            self._connect(config.port, config.baud_rate)

    def _connect(self, port, baud_rate):
        """
        Attempt to connect to ESP32 serial port.
        Supports auto-detection of common USB-serial chips.
        """
        try:
            import serial
            import serial.tools.list_ports
        except ImportError:
            print("  [ESP32] pyserial not installed — ESP32 bridge disabled")
            print("  [ESP32] Install with: pip install pyserial")
            self.enabled = False
            return

        if port == "auto":
            port = self._auto_detect_port()
            if port is None:
                print("  [ESP32] No ESP32 device found — bridge disabled")
                self.enabled = False
                return

        try:
            self._serial = serial.Serial(
                port=port,
                baudrate=baud_rate,
                timeout=0.1,
                write_timeout=0.1
            )
            self._connected = True
            print(f"  [ESP32] Connected on {port} @ {baud_rate} baud")
        except Exception as e:
            print(f"  [ESP32] Connection failed: {e} — bridge disabled")
            self.enabled = False

    def _auto_detect_port(self):
        """
        Scan for common ESP32 USB-serial chips.
        Looks for CP2102, CP2104, CH340, CH9102, FTDI.
        """
        try:
            import serial.tools.list_ports

            # Known ESP32 USB-serial chip identifiers
            esp32_chips = [
                "CP210",    # Silicon Labs CP2102/CP2104
                "CH340",    # WCH CH340
                "CH910",    # WCH CH9102
                "FTDI",     # FTDI chips
                "USB Serial",
                "USB-SERIAL",
            ]

            ports = serial.tools.list_ports.comports()
            for port in ports:
                desc = (port.description or "").upper()
                manufacturer = (port.manufacturer or "").upper()
                for chip in esp32_chips:
                    if chip.upper() in desc or chip.upper() in manufacturer:
                        return port.device

        except Exception:
            pass

        return None

    def send(self, metrics):
        """
        Send metrics to ESP32 (non-blocking, rate-limited).

        Args:
            metrics: dict with keys:
                - score: float (0-100)
                - level: str
                - is_drowsy: bool
                - is_yawning: bool
                - is_distracted: bool
                - face_detected: bool
                - ear: float
                - mar: float
                - alert_level: int
        """
        if not self.enabled or not self._connected:
            return

        # Rate limiting
        now = time.time()
        elapsed_ms = (now - self._last_send_time) * 1000
        if elapsed_ms < self._send_interval_ms:
            return

        self._last_send_time = now

        # Send on background thread to avoid blocking main loop
        thread = threading.Thread(
            target=self._send_impl,
            args=(metrics,),
            daemon=True
        )
        thread.start()

    def _send_impl(self, metrics):
        """Actual send implementation (runs on background thread)."""
        with self._lock:
            try:
                if self._protocol == "binary":
                    data = self._encode_binary(metrics)
                else:
                    data = self._encode_json(metrics)

                self._serial.write(data)
                self._error_count = 0  # Reset on success

            except Exception as e:
                self._error_count += 1
                if self._error_count >= self._max_errors:
                    print(f"  [ESP32] Too many errors, disabling bridge: {e}")
                    self._connected = False

    def _encode_binary(self, metrics):
        """
        Encode metrics as compact binary packet.

        Format (7 bytes):
        [START] [SCORE] [LEVEL] [FLAGS] [EAR*100] [MAR*100] [CHECKSUM]

        All values are unsigned bytes (0-255).
        """
        score = int(max(0, min(255, metrics.get("score", 100))))
        level = self.LEVEL_MAP.get(metrics.get("level", "ALERT"), 0)

        # Bit flags
        flags = 0
        if metrics.get("is_drowsy", False):
            flags |= 0x01
        if metrics.get("is_yawning", False):
            flags |= 0x02
        if metrics.get("is_distracted", False):
            flags |= 0x04
        if metrics.get("face_detected", False):
            flags |= 0x08

        ear = int(max(0, min(255, metrics.get("ear", 0) * 100)))
        mar = int(max(0, min(255, metrics.get("mar", 0) * 100)))

        # Checksum: XOR of all data bytes
        checksum = score ^ level ^ flags ^ ear ^ mar

        return struct.pack('BBBBBBB',
                           self.START_BYTE,
                           score, level, flags,
                           ear, mar,
                           checksum)

    def _encode_json(self, metrics):
        """
        Encode metrics as compact JSON line (newline-terminated).
        More readable for debugging but higher bandwidth.
        """
        packet = {
            "s": int(metrics.get("score", 100)),
            "l": self.LEVEL_MAP.get(metrics.get("level", "ALERT"), 0),
            "d": int(metrics.get("is_drowsy", False)),
            "y": int(metrics.get("is_yawning", False)),
            "x": int(metrics.get("is_distracted", False)),
            "f": int(metrics.get("face_detected", False)),
            "e": int(metrics.get("ear", 0) * 100),
            "m": int(metrics.get("mar", 0) * 100),
            "a": metrics.get("alert_level", 0),
        }
        return (json.dumps(packet, separators=(',', ':')) + '\n').encode()

    @staticmethod
    def decode_binary(data):
        """
        Decode a binary packet (useful for testing and ESP32-side reference).

        Args:
            data: bytes (7 bytes)

        Returns:
            dict with decoded values, or None if invalid
        """
        if len(data) != 7:
            return None

        start, score, level, flags, ear, mar, checksum = struct.unpack(
            'BBBBBBB', data)

        if start != ESP32Bridge.START_BYTE:
            return None

        # Verify checksum
        expected = score ^ level ^ flags ^ ear ^ mar
        if checksum != expected:
            return None

        return {
            "score": score,
            "level": level,
            "is_drowsy": bool(flags & 0x01),
            "is_yawning": bool(flags & 0x02),
            "is_distracted": bool(flags & 0x04),
            "face_detected": bool(flags & 0x08),
            "ear": ear / 100.0,
            "mar": mar / 100.0,
        }

    @property
    def is_connected(self):
        """True if ESP32 is connected and working."""
        return self.enabled and self._connected

    def close(self):
        """Clean up serial connection."""
        if self._serial and self._serial.is_open:
            try:
                self._serial.close()
            except Exception:
                pass
        self._connected = False

    def get_status(self):
        return {
            "enabled": self.enabled,
            "connected": self._connected,
            "protocol": self._protocol,
            "errors": self._error_count,
        }
