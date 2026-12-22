"""Read DSI-Streamer's TCP output without taking over the headset COM port.

Protocol source: Wearable Sensing, DSI-Streamer User Manual v8.05, Appendix 1,
PDF pages 53--55, linked from https://www.neurospec.com/products/dsi-streamer :
https://cdn.prod.website-files.com/67a2d0e30df3fc262c11071d/681069756675d90ec63de9a9_DSI-Streamer_User%20Manual_v8.05.pdf
PDF SHA256: ce4b44d4925dd323de88f9488764de70a151a878be9cccbf7bb348d2f8497953

All numeric fields are big endian. A 12-byte header contains the five-byte
magic, packet type, payload length and packet number. An EEG payload starts
with float32 timestamp, one data-counter byte and six ADC-status bytes, then
float32 channel values. Events contain two uint32s and optionally a uint32
message length followed by ASCII. The manual does NOT establish the timestamp
unit, epoch or acquisition-to-host latency. Never interpret host receipts as
hardware sample times. The packet number includes events; the source data
counter is documented as zero, so neither is an EEG sample number.

The parser tests are synthetic protocol fixtures, not recordings from hardware.
"""

from __future__ import annotations

import math
import socket
import struct
import time
import uuid
from collections.abc import Callable, Iterator
from threading import Event
from typing import Any


MAGIC = b"@ABCD"
HEADER = struct.Struct(">5sBHI")
EVENT_NAMES = {1: "greeting_version", 2: "data_start", 3: "data_stop",
               9: "sensor_map", 10: "data_rate"}


class DSIProtocolError(ValueError):
    """The received stream does not match the documented framing."""


class DSIParser:
    """Incremental, strict parser; one instance per TCP connection.

    ``host_receipt_ns`` must be captured immediately after recv(), before parsing
    or writing. All packets completed by one recv carry its same receipt time.
    A fragmented packet carries the receipt of its final byte. No clock fitting,
    timestamp-unit assumption, resampling, or silent byte resynchronization occurs.
    """

    def __init__(self, connection_id: str | None = None):
        self.connection_id = connection_id or str(uuid.uuid4())
        self._buffer = bytearray()
        self._byte_offset = 0
        self._packet_index = 0
        self._received_sample_index = 0
        self._last_packet_number: int | None = None

    def feed(self, chunk: bytes, host_receipt_ns: int) -> list[dict[str, Any]]:
        if not isinstance(host_receipt_ns, int) or host_receipt_ns < 0:
            raise ValueError("host_receipt_ns must be a nonnegative integer")
        self._buffer.extend(chunk)
        records = []
        while len(self._buffer) >= HEADER.size:
            magic, packet_type, length, number = HEADER.unpack_from(self._buffer)
            if magic != MAGIC:
                raise DSIProtocolError(
                    f"Invalid packet start at stream byte {self._byte_offset}; "
                    "raw input must be inspected, not silently resynchronized"
                )
            total = HEADER.size + length
            if len(self._buffer) < total:
                break
            raw = bytes(self._buffer[:total])
            payload = raw[HEADER.size:]
            record: dict[str, Any] = {
                "kind": "dsi_unknown_packet",
                "connection_id": self.connection_id,
                "packet_index": self._packet_index,
                "packet_number": number,
                "packet_type": packet_type,
                "payload_length": length,
                "stream_byte_offset": self._byte_offset,
                "host_receipt_ns": host_receipt_ns,
                "host_time_semantics": "monotonic_recv_return_completing_packet",
                "raw_packet_hex": raw.hex(),
            }
            if self._last_packet_number is None:
                record["packet_sequence_status"] = "first"
                record["packet_number_delta"] = None
            else:
                delta = (number - self._last_packet_number) % (1 << 32)
                record["packet_number_delta"] = delta
                record["packet_sequence_status"] = (
                    "contiguous" if delta == 1 else
                    "duplicate" if delta == 0 else
                    "gap" if delta < (1 << 31) else "backward_or_restart"
                )
            if packet_type == 1:
                self._parse_sample(payload, record)
            elif packet_type == 5:
                self._parse_event(payload, record)
            # Unknown/reserved packet payloads survive verbatim for later review.
            del self._buffer[:total]
            self._byte_offset += total
            self._packet_index += 1
            self._last_packet_number = number
            records.append(record)
        return records

    def _parse_sample(self, payload: bytes, record: dict[str, Any]) -> None:
        if len(payload) < 15 or (len(payload) - 11) % 4:
            raise DSIProtocolError("EEG payload must contain 11 prefix bytes and float32 channels")
        raw_time = struct.unpack_from(">f", payload)[0]
        values = list(struct.unpack_from(f">{(len(payload) - 11) // 4}f", payload, 11))
        # JSON remains standards-compliant even if an invalid sample contains NaN;
        # the raw byte representation preserves the exact original bit patterns.
        record.update({
            "kind": "dsi_sample",
            "device_time_raw": raw_time if math.isfinite(raw_time) else None,
            "device_time_raw_bits_hex": payload[:4].hex(),
            "device_time_unit": "unspecified_by_protocol_manual",
            "received_sample_index": self._received_sample_index,
            "data_counter_raw": payload[4],
            "adc_status_hex": payload[5:11].hex(),
            "values": [v if math.isfinite(v) else None for v in values],
            "nonfinite_channel_indices": [i for i, v in enumerate(values) if not math.isfinite(v)],
        })
        self._received_sample_index += 1

    @staticmethod
    def _parse_event(payload: bytes, record: dict[str, Any]) -> None:
        if len(payload) < 8:
            raise DSIProtocolError("Event payload is shorter than its 8-byte prefix")
        event_code, node = struct.unpack_from(">II", payload)
        message_bytes = None
        if len(payload) != 8:
            if len(payload) < 12:
                raise DSIProtocolError("Event message length is truncated")
            message_length = struct.unpack_from(">I", payload, 8)[0]
            if message_length != len(payload) - 12:
                raise DSIProtocolError("Event message length differs from the payload length")
            message_bytes = payload[12:]
        record.update({
            "kind": "dsi_event",
            "event_code": event_code,
            "event_name": EVENT_NAMES.get(event_code, "unknown"),
            "sending_node": node,
            "message": None if message_bytes is None else message_bytes.decode("ascii", errors="replace"),
            "message_raw_hex": None if message_bytes is None else message_bytes.hex(),
        })

    def finish(self) -> None:
        """Check orderly EOF; do not silently drop a partial final packet."""
        if self._buffer:
            raise DSIProtocolError(
                f"Stream ended with {len(self._buffer)} incomplete bytes at {self._byte_offset}"
            )


def iter_dsi_packets(
    host: str = "127.0.0.1",
    port: int = 8844,
    *,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    stop_event: Event | None = None,
    on_chunk: Callable[[dict[str, Any]], None] | None = None,
    connection_id: str | None = None,
    timeout: float = 1.0,
) -> Iterator[dict[str, Any]]:
    """Connect to the already enabled Streamer TCP server and receive only.

    Enable TCP/IP in DSI-Streamer, connect this receiver, then press its TCP
    Start streaming button. No command is sent, and no COM port is accessed.
    EOF/errors end this connection; there is no silent reconnect. ``on_chunk``
    can persist raw recv chunks before parsing, including malformed input.
    """
    parser = DSIParser(connection_id)
    with socket.create_connection((host, port), timeout=timeout) as connection:
        connection.settimeout(timeout)
        while stop_event is None or not stop_event.is_set():
            try:
                chunk = connection.recv(65536)
                receipt_ns = clock_ns()
            except socket.timeout:
                continue
            if not chunk:
                parser.finish()
                return
            if on_chunk is not None:
                on_chunk({"kind": "dsi_tcp_chunk", "connection_id": parser.connection_id,
                          "host_receipt_ns": receipt_ns, "raw_chunk_hex": chunk.hex()})
            yield from parser.feed(chunk, receipt_ns)
        parser.finish()


def collect_dsi(
    emit: Callable[[dict[str, Any]], None],
    host: str = "127.0.0.1",
    port: int = 8844,
    **kwargs: Any,
) -> None:
    """Callback recorder; preserves raw recv chunks as well as decoded packets.

    An explicitly supplied ``on_chunk`` overrides the default raw-chunk sink.
    """
    kwargs.setdefault("on_chunk", emit)
    for record in iter_dsi_packets(host, port, **kwargs):
        emit(record)
