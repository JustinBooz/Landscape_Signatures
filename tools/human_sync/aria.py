"""Aria Gen2 HTTP capture and TICSync mapping to the Linux host clock.

Uses Meta's public ``StreamReceiver`` (Client SDK 2.5.1) and ``TimeSyncRef``.
No device is connected, configured or started by importing this module. The
caller supplies the authenticated HTTP server configuration and starts the
device with its chosen streaming profile. HTTP preserves device capture times;
WebRTC video reception timestamps are deliberately not used here.

The verified Linux SDK computes latency using C++ ``steady_clock::now``. On
Linux/libstdc++ this is CLOCK_MONOTONIC, also used by Python monotonic_ns().
Clock pairs are evaluated by the SDK, not inferred from packet arrival times.
The query bracket describes host call duration, NOT TICSync accuracy.

Official API: https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/client-sdk/api
"""

from __future__ import annotations

from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
import math
import sys
import threading
import time
from typing import Any, Callable


def timedelta_ns(value: timedelta) -> int:
    """Preserve integer microseconds exposed by the EyeGaze Python binding."""
    if not isinstance(value, timedelta):
        raise TypeError("Aria tracking_timestamp must be datetime.timedelta")
    return ((value.days * 86400 + value.seconds) * 1_000_000 + value.microseconds) * 1000


def _json_value(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        return _json_value(value.item())
    raise TypeError(f"Unsupported Aria field type: {type(value).__name__}")


def _fields(obj: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {name: _json_value(getattr(obj, name)) for name in names if hasattr(obj, name)}


def sample_ticsync(sync_ref: Any, clock_ns: Callable[[], int] = time.monotonic_ns) -> dict:
    """One exact host query and its SDK-mapped device timestamp.

    Invalid/not-yet-connected mappings are explicit records with device_time_ns
    null. No host receipt timestamp is substituted as a device capture time.
    """
    before = int(clock_ns())
    connected = bool(sync_ref is not None and sync_ref.is_connected())
    valid_before = bool(connected and sync_ref.is_valid())
    host_ns = int(clock_ns())
    device_ns = None
    error = None
    if valid_before:
        try:
            device_ns = int(sync_ref.remote_timestamp_ns_from_local(host_ns))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    valid_after = bool(sync_ref is not None and sync_ref.is_connected() and sync_ref.is_valid())
    after = int(clock_ns())
    valid = bool(valid_before and valid_after and device_ns is not None and device_ns >= 0)
    return {
        "kind": "aria_clock",
        "host_clock": "CLOCK_MONOTONIC",
        "host_monotonic_ns": host_ns,
        "device_time_ns": device_ns if valid else None,
        "query_before_ns": before,
        "query_after_ns": after,
        "connected": connected,
        "valid": valid,
        "error": error,
    }


class AriaHttpReceiver:
    """Record full HTTP VRS plus gaze/IMU/pose samples and clock sidecar events.

    ``emit`` receives dictionaries and is serialized across SDK callback threads.
    ``server_config`` is Meta's HttpServerConfig, including the already-installed
    TLS certificate configuration. This class never reads or prints credentials.
    ``vrs_path`` is a new .vrs path; reconnects receive separate numbered files.
    Only one glasses connection may be active for this TimeSyncRef.
    """

    def __init__(
        self, server_config: Any, vrs_path: str | Path,
        emit: Callable[[dict], None], *, expected_device_id: str | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        receiver_class: type | None = None,
    ) -> None:
        if sys.platform != "linux" and clock_ns is time.monotonic_ns:
            raise RuntimeError("This host-clock adapter is verified for Linux CLOCK_MONOTONIC only")
        self.vrs_path = Path(vrs_path)
        if self.vrs_path.suffix.lower() != ".vrs":
            raise ValueError("vrs_path must name a new .vrs file")
        if self.vrs_path.exists():
            raise FileExistsError(self.vrs_path)
        self.emit = emit
        self.clock_ns = clock_ns
        self.expected_device_id = expected_device_id
        self.segment = 0
        self.server = None
        self._lock = threading.RLock()
        if receiver_class is None:
            from aria.stream_receiver import StreamReceiver
            receiver_class = StreamReceiver
        owner = self

        class SegmentedReceiver(receiver_class):
            def _setup_stream_handler(inner):
                with owner._lock:
                    owner.segment += 1
                    path = owner.vrs_path if owner.segment == 1 else owner.vrs_path.with_name(
                        f"{owner.vrs_path.stem}.connection-{owner.segment:03d}.vrs"
                    )
                    if path.exists():
                        raise FileExistsError(path)
                    inner.record_to_vrs(str(path))
                    owner._emit({"kind": "aria_segment", "segment": owner.segment,
                                 "vrs_path": str(path), "host_monotonic_ns": int(owner.clock_ns())})
                    return super()._setup_stream_handler()

        self.receiver = SegmentedReceiver(enable_image_decoding=False)
        self.receiver.set_server_config(server_config)
        self.receiver.register_eye_gaze_callback(self.on_eye_gaze)
        self.receiver.register_imu_callback(self.on_imu)
        self.receiver.register_vio_high_frequency_callback(self.on_vio)

    def _emit(self, record: dict) -> None:
        with self._lock:
            self.emit(record)

    def _sample(self, sensor: str, device_ns: int, receipt_ns: int,
                values: dict, device_id: str | None) -> None:
        if self.expected_device_id and device_id != self.expected_device_id:
            self._emit({"kind": "aria_error", "error": "unexpected_device",
                        "device_id": device_id, "host_monotonic_ns": receipt_ns})
            return
        self._emit({"kind": "aria_sample", "sensor": sensor,
                    "device_time_ns": device_ns, "host_receipt_ns": receipt_ns,
                    "device_id": device_id, "segment": self.segment, "values": values})

    def on_eye_gaze(self, gaze: Any, device_id: str | None = None) -> None:
        receipt_ns = int(self.clock_ns())
        values = _fields(gaze, ("yaw", "pitch", "depth", "yaw_low", "yaw_high",
                              "pitch_low", "pitch_high", "combined_gaze_valid",
                              "spatial_gaze_point_valid", "combined_gaze_origin_in_cpf",
                              "spatial_gaze_point_in_cpf", "session_uid"))
        if hasattr(gaze, "vergence"):
            values["vergence"] = _fields(gaze.vergence, (
                "left_yaw", "right_yaw", "left_pitch", "right_pitch",
                "left_gaze_valid", "right_gaze_valid", "left_blink", "right_blink",
                "left_blink_valid", "right_blink_valid", "left_pupil_diameter_meter",
                "right_pupil_diameter_meter", "tx_left_eye", "ty_left_eye", "tz_left_eye",
                "tx_right_eye", "ty_right_eye", "tz_right_eye"))
        values["timestamp_resolution_ns"] = 1000
        self._sample("eye_gaze", timedelta_ns(gaze.tracking_timestamp), receipt_ns, values, device_id)

    def on_imu(self, motion: Any, sensor_label: str, device_id: str | None = None) -> None:
        receipt_ns = int(self.clock_ns())
        values = _fields(motion, ("accel_msec2", "gyro_radsec", "mag_tesla",
                                 "accel_valid", "gyro_valid", "mag_valid", "temperature"))
        values["sensor_label"] = sensor_label
        self._sample("imu", int(motion.capture_timestamp_ns), receipt_ns, values, device_id)

    def on_vio(self, pose: Any, device_id: str | None = None) -> None:
        receipt_ns = int(self.clock_ns())
        values = _fields(pose, ("quality_score", "gravity_world", "velocity_device",
                               "angular_velocity_device", "graph_uid"))
        if hasattr(pose, "transform_world_device"):
            values["transform_world_device"] = _json_value(pose.transform_world_device.to_matrix())
        self._sample("vio", timedelta_ns(pose.tracking_timestamp), receipt_ns, values, device_id)

    def start(self) -> None:
        if self.server is not None:
            raise RuntimeError("Aria HTTP receiver already started")
        self.vrs_path.parent.mkdir(parents=True, exist_ok=True)
        self.server = self.receiver.start_server()

    def sample_clock(self) -> dict:
        record = sample_ticsync(self.receiver.get_time_sync(), self.clock_ns)
        connections = self.server.connections() if self.server is not None else []
        record["connections"] = connections
        record["segment"] = self.segment
        if len(connections) != 1:
            record.update(valid=False, device_time_ns=None, error="expected_one_active_connection")
        elif self.expected_device_id and connections[0].get("device_serial") != self.expected_device_id:
            record.update(valid=False, device_time_ns=None, error="unexpected_device")
        self._emit(record)
        return record

    def stop(self) -> None:
        if self.server is not None:
            self.receiver.stop_server()
            self.server = None


class AriaCapture:
    """Single-glasses HTTP acquisition owned by the common-host recorder.

    Requires an already paired device and an already installed persistent
    streaming certificate. No certificate creation, device pairing, NTP setting,
    radio bridge or external timing hardware is performed here.
    """

    def __init__(self, emit: Callable[[dict], None], *, vrs_dir: str | Path,
                 interface: str = "wifi_sta", profile: str = "profile9",
                 serial: str | None = None, streaming_cert_name: str | None = None,
                 clock_ns: Callable[[], int] = time.monotonic_ns) -> None:
        self.emit = emit
        self.vrs_dir = Path(vrs_dir)
        self.interface = interface
        self.profile = profile
        self.serial = serial
        self.streaming_cert_name = streaming_cert_name
        self.clock_ns = clock_ns
        self.client = None
        self.device = None
        self.receiver = None
        self._owns_stream = False

    def start(self) -> None:
        if self.client is not None:
            raise RuntimeError("Aria capture already started")
        if not self.streaming_cert_name:
            raise RuntimeError(
                "An existing Aria streaming certificate name is required. Complete the official "
                "one-time setup with 'aria_gen2 auth pair' and 'aria_gen2 streaming install-certs', "
                "then supply its printed cert name. This recorder will not generate certificates."
            )
        sdk_version = version("projectaria-client-sdk")
        if sdk_version != "2.5.1":
            raise RuntimeError(f"This adapter requires the verified Client SDK 2.5.1; found {sdk_version}")
        from aria import sdk_gen2 as sdk
        interface_names = {"usb": "USB_NCM", "wifi_sta": "WIFI_STA", "wifi_sap": "WIFI_SAP"}
        if self.interface not in interface_names:
            raise ValueError(f"Unsupported HTTP streaming interface: {self.interface}")
        self.client = sdk.DeviceClient()
        try:
            self.device = self.client.connect(sdk.DeviceTarget(serial=self.serial or ""))
            if self.device.is_streaming() or self.device.is_recording():
                raise RuntimeError("Aria already has an active stream/recording; refusing to alter it")
            device_serial = self.device.serial()
            config = sdk.HttpStreamingConfig()
            config.profile_name = self.profile
            config.streaming_interface = getattr(sdk.StreamingInterface, interface_names[self.interface])
            config.streaming_cert_name = self.streaming_cert_name
            self.device.set_streaming_config(config)
            server_config = sdk.HttpServerConfig()
            server_config.address = "0.0.0.0"
            server_config.port = 6768
            # The official viewer uses these defaults to load persistent TLS
            # configuration. Pinning streaming_cert_name prevents regeneration.
            self.receiver = AriaHttpReceiver(
                server_config, self.vrs_dir / "aria.vrs", self.emit,
                expected_device_id=device_serial, clock_ns=self.clock_ns,
            )
            self.receiver.start()
            self._owns_stream = True
            self.device.start_streaming()
            self.emit({"kind": "aria_started", "device_id": device_serial,
                       "sdk_version": sdk_version, "transport": "http",
                       "interface": self.interface, "profile": self.profile,
                       "host_monotonic_ns": int(self.clock_ns())})
        except Exception:
            try:
                self.stop()
            except Exception:
                pass
            raise

    def sample_clock(self) -> dict:
        if self.receiver is None:
            raise RuntimeError("Aria capture is not started")
        return self.receiver.sample_clock()

    def stop(self) -> None:
        errors = []
        if self._owns_stream and self.device is not None:
            try:
                self.device.stop_streaming()
            except Exception as exc:
                errors.append(f"stop_streaming: {exc}")
        self._owns_stream = False
        if self.receiver is not None:
            try:
                self.receiver.stop()
            except Exception as exc:
                errors.append(f"stop_receiver: {exc}")
        if self.client is not None and self.device is not None:
            try:
                self.client.disconnect(self.device)
            except Exception as exc:
                errors.append(f"disconnect: {exc}")
        self.device = None
        self.client = None
        self.receiver = None
        if errors:
            raise RuntimeError("; ".join(errors))
