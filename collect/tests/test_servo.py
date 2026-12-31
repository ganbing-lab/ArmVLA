"""舵机协议与标定换算测试（不需要硬件）"""

import unittest
from unittest.mock import Mock, call, patch

from collect.core.servo import (
    FeetechBus,
    ServoCalibration,
    ArmServos,
    REG_TORQUE_ENABLE,
)


class FakeSerial:
    """最小串口替身：记录写入，按块返回预置响应"""

    def __init__(self, responses=None):
        self.written = []
        self._responses = list(responses or [])
        self.timeout = 0.5

    def write(self, data):
        self.written.append(bytes(data))
        return len(data)

    def read(self, n=1):
        if not self._responses:
            return b''
        chunk = self._responses[0]
        if len(chunk) <= n:
            self._responses.pop(0)
            return chunk
        self._responses[0] = chunk[n:]
        return chunk[:n]

    @property
    def in_waiting(self):
        return len(self._responses[0]) if self._responses else 0

    def reset_input_buffer(self):
        pass

    def close(self):
        pass


def make_bus(responses=None):
    with patch('collect.core.servo.serial.Serial', return_value=FakeSerial(responses)):
        return FeetechBus('test', config={'simulation': {'enabled': False}})


def response(servo_id, position):
    body = [0xFF, 0xFF, servo_id, 0x04, 0x00,
            position & 0xFF, (position >> 8) & 0xFF]
    return bytes(body + [FeetechBus._checksum(body)])


def feedback_response(sid, position, speed, load, current, status=0):
    body = bytearray([0xff, 0xff, sid, 17, status])
    for word in (position, speed, load):
        body.extend(word.to_bytes(2, 'little'))
    body.extend([120, 36, 0, 0, 1, 0xaa, 0xbb])
    body.extend(current.to_bytes(2, 'little'))
    body.append(FeetechBus._checksum(body))
    return bytes(body)


class TestChecksum(unittest.TestCase):
    def test_write_byte_packet(self):
        bus = make_bus()
        bus.write_byte(1, REG_TORQUE_ENABLE, 1)
        self.assertEqual(bus.ser.written[-1], b'\xff\xff\x01\x04\x03\x28\x01\xce')

    def test_sync_write_packet(self):
        bus = make_bus()
        bus.sync_write_positions({1: 2048, 2: 100}, speed=500)
        pkt = bus.ser.written[-1]

        self.assertEqual(pkt[:3], b'\xff\xff\xfe')
        self.assertEqual(pkt[3], 4 + 7 * 2)          # LEN
        self.assertEqual(pkt[4], 0x83)               # INST_SYNC_WRITE
        self.assertEqual(pkt[5], 0x2A)               # 起始地址
        self.assertEqual(pkt[6], 6)                  # 每舵机数据长度
        self.assertEqual(pkt[7:14], bytes([1, 0x00, 0x08, 0, 0, 0xF4, 0x01]))
        self.assertEqual(pkt[14:21], bytes([2, 0x64, 0x00, 0, 0, 0xF4, 0x01]))
        # 校验和：ID..最后一个数据字节之和 + 校验位，低 8 位为 0xFF
        self.assertEqual((sum(pkt[2:-1]) + pkt[-1]) & 0xFF, 0xFF)

    def test_checksum_known_value(self):
        pkt = [0xFF, 0xFF, 0x01, 0x04, 0x03, 0x28, 0x01]
        self.assertEqual(FeetechBus._checksum(pkt), 0xCE)


class TestSyncRead(unittest.TestCase):
    def test_transport_exceptions_and_short_writes_propagate(self):
        bus = make_bus([response(1, 1000)])
        bus.ser.read = Mock(side_effect=OSError('disconnected'))
        with self.assertRaisesRegex(OSError, 'disconnected'):
            bus.sync_read_positions([1])
        bus.ser.write = Mock(return_value=1)
        with self.assertRaisesRegex(OSError, '未完整写入'):
            bus.sync_write_positions({1: 1000})

    def test_feedback_is_one_read_in_arm_order_with_signed_units(self):
        first = feedback_response(1, 2200, 0x8100, 0x0400 | 350, 0x8003)
        second = feedback_response(2, 1900, 128, 10, 300)
        bad = bytearray(first)
        bad[-1] ^= 1
        bus = make_bus([response(1, 999) + bad + second[:7], second[7:] + first])
        bus._simulation = Mock()
        cal = ServoCalibration({
            1: dict(zero_pos=2000, range_enc=1024, range_rad=2),
            2: dict(zero_pos=2000, range_enc=1024, range_rad=4, reverse=True),
        })
        arm = ArmServos(bus, [1, 2], cal)
        angles, telemetry = arm.read_feedback()
        self.assertEqual(len(bus.ser.written), 1)
        self.assertEqual(bus.ser.written[0][:-1], bytes([255, 255, 254, 6, 130, 56, 15, 1, 2]))
        self.assertEqual(angles, [400/1024, 400/1024])
        self.assertEqual(telemetry, ((-0.5, -19.5, -35), (-0.5, 1950, 1)))
        self.assertEqual(arm.last_positions_enc, {1: 2200, 2: 1900})
        bus._simulation.observe.assert_called_once_with(arm.last_positions_enc)

    def test_feedback_rejects_status_short_and_missing_replies(self):
        bus = make_bus([feedback_response(1, 2000, 1, 2, 3, status=0x20)
                        + response(2, 2000) + feedback_response(3, 2000, 1, 2, 3)[:-1]])
        arm = ArmServos(bus, [1, 2, 3], Mock())
        self.assertIsNone(arm.read_feedback(timeout=0.01))
        self.assertIn('ID 1 状态 0x20', arm.last_read_issue)
        self.assertEqual(arm.last_positions_enc, {1: None, 2: None, 3: None})

    def test_parses_two_replies(self):
        bus = make_bus([response(1, 2048) + response(2, 1000)])
        got = bus.sync_read_positions([1, 2], timeout=0.5)
        self.assertEqual(got, {1: 2048, 2: 1000})

    def test_rejects_invalid_checksum_and_resynchronizes(self):
        corrupted = bytearray(response(1, 3000))
        corrupted[-1] ^= 1
        bus = make_bus([bytes(corrupted) + b'\xff', response(2, 1800), response(1, 2000)])
        self.assertEqual(bus.sync_read_positions([1, 2]), {1: 2000, 2: 1800})

    def test_rejects_invalid_packet_length(self):
        malformed = bytearray(response(1, 3000))
        malformed[3] = 5
        malformed[-1] = FeetechBus._checksum(malformed[:-1])
        bus = make_bus([bytes(malformed)])
        self.assertEqual(bus.sync_read_positions([1], timeout=0.01), {1: None})

    def test_status_is_reported_but_not_used_as_position(self):
        packet = bytearray(response(7, 2300))
        packet[4] = 0x20
        packet[-1] = FeetechBus._checksum(packet[:-1])
        arm = ArmServos(make_bus([bytes(packet)]), [7], Mock())
        self.assertEqual(arm.read_positions_enc(timeout=0.01), {7: None})
        self.assertEqual(arm.last_read_issue, 'ID 7 状态 0x20')

    def test_missing_servo_is_none(self):
        bus = make_bus([response(1, 2048)])
        got = bus.sync_read_positions([1, 2], timeout=0.05)
        self.assertEqual(got[1], 2048)
        self.assertIsNone(got[2])


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.cal = ServoCalibration({
            1: {'zero_pos': 2047, 'range_enc': 4095, 'range_rad': 1.5708},
        })

    def test_center_is_zero(self):
        self.assertAlmostEqual(self.cal.enc_to_rad(1, 2047), 0.0, places=6)

    def test_roundtrip(self):
        enc = 3000
        rad = self.cal.enc_to_rad(1, enc)
        self.assertEqual(self.cal.rad_to_enc(1, rad), enc)

    def test_clamped_to_encoder_range(self):
        self.assertEqual(self.cal.rad_to_enc(1, 10.0), 4095)
        self.assertEqual(self.cal.rad_to_enc(1, -10.0), 0)


class FakeArm:
    ids = [1, 2]

    def __init__(self, values):
        self.values = values

    def read_positions_rad(self):
        return dict(self.values)

    def read_as_list(self):
        return [self.values[i] for i in self.ids]


class TestArmServos(unittest.TestCase):
    @patch('collect.core.servo.time.sleep')
    def test_disable_torque_attempts_all_servos(self, _sleep):
        bus = Mock()
        bus.set_torque.side_effect = [OSError('write failed'), None, None]
        arm = ArmServos(bus, [1, 2, 3], ServoCalibration({}))
        with self.assertRaises(RuntimeError):
            arm.disable_torque()
        self.assertEqual(bus.set_torque.call_args_list, [call(1, False), call(2, False), call(3, False)])

    def test_read_as_list_returns_none_on_missing(self):
        arm = ArmServos(make_bus([response(1, 2047)]), [1, 2],
                        ServoCalibration({
                            1: {'zero_pos': 2047, 'range_enc': 4095, 'range_rad': 1.5708},
                            2: {'zero_pos': 2047, 'range_enc': 4095, 'range_rad': 1.5708},
                        }))
        self.assertIsNone(arm.read_as_list())

    def test_read_positions_enc_can_read_a_subset(self):
        arm = ArmServos(
            make_bus([response(7, 2300)]), [7, 17],
            ServoCalibration({
                7: {'zero_pos': 2047, 'range_enc': 2048, 'range_rad': 3.1416,
                    'min_enc': 2047, 'max_enc': 2683},
                17: {'zero_pos': 2047, 'range_enc': 2048, 'range_rad': 3.1416},
            }),
        )
        self.assertEqual(arm.read_positions_enc([7]), {7: 2300})


if __name__ == '__main__':
    unittest.main()
