"""
AegisADAS ESP32 Bridge Tests
Tests for serial protocol encoding/decoding and bridge behavior.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from telemetry.serial_bridge import ESP32Bridge


# ═══════════════════════════════════════════════════════════
# Binary Protocol Tests
# ═══════════════════════════════════════════════════════════

def test_binary_encoding():
    """Binary packet should encode metrics correctly."""
    bridge = ESP32Bridge()  # Disabled by default — only testing encoding

    metrics = {
        "score": 85.0,
        "level": "ALERT",
        "is_drowsy": False,
        "is_yawning": False,
        "is_distracted": False,
        "face_detected": True,
        "ear": 0.28,
        "mar": 0.22,
    }

    data = bridge._encode_binary(metrics)
    assert len(data) == 7, f"Binary packet should be 7 bytes, got {len(data)}"
    assert data[0] == 0xAE, "First byte should be start marker"
    print("  ✓ test_binary_encoding")


def test_binary_roundtrip():
    """Encode then decode should produce matching values."""
    bridge = ESP32Bridge()

    metrics = {
        "score": 72.0,
        "level": "CAUTION",
        "is_drowsy": True,
        "is_yawning": False,
        "is_distracted": True,
        "face_detected": True,
        "ear": 0.19,
        "mar": 0.55,
    }

    data = bridge._encode_binary(metrics)
    decoded = ESP32Bridge.decode_binary(data)

    assert decoded is not None, "Decode should succeed"
    assert decoded["score"] == 72
    assert decoded["is_drowsy"] is True
    assert decoded["is_yawning"] is False
    assert decoded["is_distracted"] is True
    assert decoded["face_detected"] is True
    assert abs(decoded["ear"] - 0.19) < 0.01
    assert abs(decoded["mar"] - 0.55) < 0.01
    print("  ✓ test_binary_roundtrip")


def test_binary_checksum():
    """Corrupted packet should fail checksum validation."""
    bridge = ESP32Bridge()

    metrics = {
        "score": 50.0,
        "level": "WARNING",
        "is_drowsy": False,
        "is_yawning": True,
        "is_distracted": False,
        "face_detected": True,
        "ear": 0.25,
        "mar": 0.70,
    }

    data = bytearray(bridge._encode_binary(metrics))

    # Corrupt one byte
    data[3] = (data[3] + 1) % 256

    decoded = ESP32Bridge.decode_binary(bytes(data))
    assert decoded is None, "Corrupted packet should fail checksum"
    print("  ✓ test_binary_checksum")


def test_binary_invalid_start():
    """Packet with wrong start byte should be rejected."""
    data = bytes([0xFF, 50, 0, 0, 25, 30, 0])
    decoded = ESP32Bridge.decode_binary(data)
    assert decoded is None, "Wrong start byte should fail"
    print("  ✓ test_binary_invalid_start")


def test_binary_wrong_length():
    """Packet with wrong length should be rejected."""
    decoded = ESP32Bridge.decode_binary(b"\xAE\x50\x00")
    assert decoded is None, "Short packet should fail"
    print("  ✓ test_binary_wrong_length")


# ═══════════════════════════════════════════════════════════
# JSON Protocol Tests
# ═══════════════════════════════════════════════════════════

def test_json_encoding():
    """JSON packet should encode as valid newline-terminated JSON."""
    import json

    bridge = ESP32Bridge()

    metrics = {
        "score": 90.0,
        "level": "ALERT",
        "is_drowsy": False,
        "is_yawning": False,
        "is_distracted": False,
        "face_detected": True,
        "ear": 0.30,
        "mar": 0.20,
        "alert_level": 0,
    }

    data = bridge._encode_json(metrics)
    text = data.decode()

    assert text.endswith('\n'), "JSON should be newline-terminated"

    parsed = json.loads(text.strip())
    assert parsed["s"] == 90
    assert parsed["d"] == 0
    assert parsed["f"] == 1
    print("  ✓ test_json_encoding")


# ═══════════════════════════════════════════════════════════
# Bridge Behavior Tests
# ═══════════════════════════════════════════════════════════

def test_bridge_disabled():
    """Disabled bridge should be a no-op."""
    bridge = ESP32Bridge()  # No config → disabled
    assert bridge.enabled is False
    assert bridge.is_connected is False

    # Send should not raise
    bridge.send({"score": 50, "level": "CAUTION"})

    # Close should not raise
    bridge.close()
    print("  ✓ test_bridge_disabled")


def test_bridge_status():
    """Status should report correct state."""
    bridge = ESP32Bridge()
    status = bridge.get_status()
    assert status["enabled"] is False
    assert status["connected"] is False
    assert status["errors"] == 0
    print("  ✓ test_bridge_status")


def test_binary_edge_values():
    """Edge values (0, 100, 255) should encode without error."""
    bridge = ESP32Bridge()

    # Score = 0 (critical)
    data = bridge._encode_binary({
        "score": 0, "level": "CRITICAL",
        "is_drowsy": True, "is_yawning": True,
        "is_distracted": True, "face_detected": False,
        "ear": 0.0, "mar": 0.0,
    })
    decoded = ESP32Bridge.decode_binary(data)
    assert decoded is not None
    assert decoded["score"] == 0

    # Score = 100 (alert)
    data = bridge._encode_binary({
        "score": 100, "level": "ALERT",
        "is_drowsy": False, "is_yawning": False,
        "is_distracted": False, "face_detected": True,
        "ear": 0.35, "mar": 0.20,
    })
    decoded = ESP32Bridge.decode_binary(data)
    assert decoded is not None
    assert decoded["score"] == 100
    print("  ✓ test_binary_edge_values")


# ═══════════════════════════════════════════════════════════
# Run All Tests
# ═══════════════════════════════════════════════════════════

def run_all_tests():
    tests = [
        ("Binary Protocol", [
            test_binary_encoding,
            test_binary_roundtrip,
            test_binary_checksum,
            test_binary_invalid_start,
            test_binary_wrong_length,
            test_binary_edge_values,
        ]),
        ("JSON Protocol", [
            test_json_encoding,
        ]),
        ("Bridge Behavior", [
            test_bridge_disabled,
            test_bridge_status,
        ]),
    ]

    total = 0
    passed = 0
    failed = 0

    print("\n" + "=" * 55)
    print("  AEGIS ADAS — ESP32 Bridge Tests")
    print("=" * 55)

    for group_name, test_fns in tests:
        print(f"\n  {group_name}:")
        for test_fn in test_fns:
            total += 1
            try:
                test_fn()
                passed += 1
            except AssertionError as e:
                failed += 1
                print(f"  ✗ {test_fn.__name__}: {e}")
            except Exception as e:
                failed += 1
                print(f"  ✗ {test_fn.__name__}: EXCEPTION: {e}")

    print(f"\n{'=' * 55}")
    print(f"  Results: {passed}/{total} passed, {failed} failed")
    print(f"{'=' * 55}\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
