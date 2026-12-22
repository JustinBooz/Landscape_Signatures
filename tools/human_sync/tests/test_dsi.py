"""Synthetic fixtures from the manufacturer manual; no device is contacted."""

import json
import math
import struct
import unittest
from unittest.mock import MagicMock, patch

from tools.human_sync.dsi import DSIParser, DSIProtocolError, collect_dsi


# Appendix 1 pp53--55: @ABCD / type=1 / payload=19 / number=7;
# timestamp=1.5f, counter=0, six ADC bytes, channels=12.5f and -2f.
EEG_PACKET = bytes.fromhex(
    "4041424344 01 0013 00000007 3fc00000 00 010203040506 41480000 c0000000"
)
# type=5, payload=12+7, number=6; event=9, node=1, message='Fp1,TRG'.
MAP_PACKET = bytes.fromhex(
    "4041424344 05 0013 00000006 00000009 00000001 00000007 4670312c545247"
)
START_PACKET = bytes.fromhex("4041424344 05 0008 00000008 00000002 00000001")


class DSIParserTests(unittest.TestCase):
    def test_documented_eeg_layout_and_exact_preservation(self):
        p = DSIParser("test")
        result, = p.feed(EEG_PACKET, 400)
        self.assertEqual(result["kind"], "dsi_sample")
        self.assertEqual(result["connection_id"], "test")
        self.assertEqual(result["packet_number"], 7)
        self.assertEqual(result["device_time_raw"], 1.5)
        self.assertEqual(result["device_time_raw_bits_hex"], "3fc00000")
        self.assertEqual(result["values"], [12.5, -2.0])
        self.assertEqual(result["adc_status_hex"], "010203040506")
        self.assertEqual(result["data_counter_raw"], 0)
        self.assertEqual(result["host_receipt_ns"], 400)
        self.assertEqual(result["raw_packet_hex"], EEG_PACKET.hex())
        p.finish()

    def test_fragmented_header_and_payload_use_final_receipt(self):
        p = DSIParser()
        for i in range(len(EEG_PACKET) - 1):
            self.assertEqual(p.feed(EEG_PACKET[i:i+1], 100 + i), [])
        result, = p.feed(EEG_PACKET[-1:], 900)
        self.assertEqual(result["host_receipt_ns"], 900)
        self.assertEqual(result["values"], [12.5, -2.0])

    def test_coalesced_events_and_sample_preserve_sequence(self):
        p = DSIParser()
        events = p.feed(MAP_PACKET + EEG_PACKET + START_PACKET, 800)
        self.assertEqual([r["packet_number"] for r in events], [6, 7, 8])
        self.assertEqual([r["host_receipt_ns"] for r in events], [800] * 3)
        self.assertEqual(events[0]["message"], "Fp1,TRG")
        self.assertEqual(events[0]["event_name"], "sensor_map")
        self.assertIsNone(events[2]["message"])
        self.assertEqual(events[1]["received_sample_index"], 0)
        self.assertEqual(events[2]["packet_sequence_status"], "contiguous")
        self.assertEqual(events[2]["stream_byte_offset"], len(MAP_PACKET) + len(EEG_PACKET))

    def test_source_packet_counter_includes_events_and_can_gap(self):
        p = DSIParser()
        p.feed(MAP_PACKET, 100)
        result, = p.feed(START_PACKET, 200)
        self.assertEqual(result["packet_sequence_status"], "gap")
        self.assertEqual(result["packet_number_delta"], 2)

    def test_packet_counter_wrap_and_restart_are_distinguished(self):
        def with_number(n):
            return EEG_PACKET[:8] + struct.pack(">I", n) + EEG_PACKET[12:]
        p = DSIParser()
        p.feed(with_number(2**32 - 1), 100)
        r, = p.feed(with_number(0), 200)
        self.assertEqual(r["packet_sequence_status"], "contiguous")
        p.feed(with_number(100), 300)
        r, = p.feed(with_number(0), 400)
        self.assertEqual(r["packet_sequence_status"], "backward_or_restart")

    def test_bad_magic_and_truncated_eof_fail_explicitly(self):
        with self.assertRaises(DSIProtocolError):
            DSIParser().feed(b"xxxxx" + EEG_PACKET[5:], 100)
        p = DSIParser()
        p.feed(EEG_PACKET[:-1], 100)
        with self.assertRaises(DSIProtocolError):
            p.finish()

    def test_invalid_event_length_and_channel_shape_fail(self):
        with self.assertRaises(DSIProtocolError):
            DSIParser().feed(MAP_PACKET[:23] + b"\x08" + MAP_PACKET[24:], 100)
        # Change EEG payload length to 18 and remove one byte.
        bad = EEG_PACKET[:6] + b"\x00\x12" + EEG_PACKET[8:-1]
        with self.assertRaises(DSIProtocolError):
            DSIParser().feed(bad, 100)

    def test_nan_survives_in_raw_bits_without_invalid_json(self):
        raw = EEG_PACKET[:12] + struct.pack(">f", math.nan) + EEG_PACKET[16:]
        r, = DSIParser().feed(raw, 100)
        self.assertIsNone(r["device_time_raw"])
        self.assertEqual(bytes.fromhex(r["raw_packet_hex"]), raw)
        json.dumps(r, allow_nan=False)

    def test_reserved_packet_survives_without_interpretation(self):
        packet = bytes.fromhex("4041424344 02 0003 00000000 aabbcc")
        r, = DSIParser().feed(packet, 100)
        self.assertEqual(r["kind"], "dsi_unknown_packet")
        self.assertEqual(r["raw_packet_hex"], packet.hex())

    def test_client_receipt_order_and_no_control_writes(self):
        # Mock transport only: this test never opens an actual socket or COM port.
        socket_object = MagicMock()
        socket_object.__enter__.return_value = socket_object
        socket_object.recv.side_effect = [EEG_PACKET[:8], EEG_PACKET[8:], b""]
        clock = iter([100, 200, 300])
        emitted = []
        with patch("tools.human_sync.dsi.socket.create_connection", return_value=socket_object):
            collect_dsi(emitted.append, clock_ns=lambda: next(clock), connection_id="test")
        self.assertEqual([r["kind"] for r in emitted],
                         ["dsi_tcp_chunk", "dsi_tcp_chunk", "dsi_sample"])
        self.assertEqual([r["host_receipt_ns"] for r in emitted], [100, 200, 200])
        socket_object.send.assert_not_called()
        socket_object.sendall.assert_not_called()


if __name__ == "__main__":
    unittest.main()
