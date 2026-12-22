"""Run with python -m tools.human_sync; see README.md for one-time device setup."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
import uuid

DEFAULT_ROOT = Path('/media/jubooz/Data_2/human_study_sync_20261103/sessions')


def doctor(args):
    status = {'host_clock': vars(time.get_clock_info('monotonic')), 'platform': sys.platform}
    try:
        import aria.sdk_gen2 as sdk
        from aria.stream_receiver import StreamReceiver
        status['aria_sdk_version'] = importlib.metadata.version('projectaria-client-sdk')
        status['aria_ticsync_api'] = hasattr(sdk, 'TimeSyncRef') and hasattr(StreamReceiver, 'get_time_sync')
        status['aria_usb_devices'] = sdk.DeviceClient().usb_devices()
    except Exception as exc:
        status['aria_error'] = str(exc)
    try:
        with socket.create_connection((args.dsi_host, args.dsi_port), timeout=.5):
            status['dsi_streamer_tcp_reachable'] = True
    except OSError as exc:
        status['dsi_streamer_tcp_reachable'] = False
        status['dsi_error'] = str(exc)
    status['live_pair_verified'] = False
    print(json.dumps(status, indent=2))


def record(args):
    from .aria import AriaCapture
    from .dsi import collect_dsi
    from .session import SessionWriter, export_common_clock
    if args.duration is not None and args.duration <= 0:
        raise ValueError('--duration must be positive')
    if args.clock_period <= 0:
        raise ValueError('--clock-period must be positive')
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    destination = Path(args.output) if args.output else DEFAULT_ROOT / name
    writer = SessionWriter(destination)
    stop = threading.Event()
    errors = queue.Queue()
    capture = None
    dsi_thread = None
    marker_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    marker_socket.bind(('127.0.0.1', args.marker_port))
    marker_socket.settimeout(.1)

    def background(fn):
        try:
            fn()
        except Exception as exc:
            errors.put(exc)
            stop.set()

    def read_dsi():
        collect_dsi(writer.emit, host=args.dsi_host, port=args.dsi_port, stop_event=stop)
        if not stop.is_set():
            raise RuntimeError('DSI-Streamer closed its TCP stream')

    def read_markers():
        while not stop.is_set():
            try:
                data, address = marker_socket.recvfrom(65535)
                received = time.monotonic_ns()
            except socket.timeout:
                continue
            obj = json.loads(data)
            sent = obj.get('host_monotonic_ns')
            if not isinstance(sent, int) or sent <= 0 or sent > received:
                raise ValueError('Marker must contain this host\'s monotonic event timestamp')
            writer.emit({'kind': 'marker', 'host_monotonic_ns': sent,
                         'host_receipt_ns': received, 'marker': obj.get('marker'),
                         'metadata': obj.get('metadata', {})})

    def request_stop(signum, frame):
        stop.set()

    previous = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    status, error = 'recorded', None
    marker_thread = None
    try:
        capture = AriaCapture(writer.emit, interface=args.aria_interface,
                              profile=args.aria_profile, vrs_dir=destination / 'aria',
                              serial=args.aria_serial, streaming_cert_name=args.aria_cert_name)
        dsi_thread = threading.Thread(target=lambda: background(read_dsi), daemon=True)
        dsi_thread.start()
        # Catch a missing local Streamer before changing any Aria device state.
        stop.wait(.1)
        if not errors.empty():
            raise errors.get()
        capture.start()
        marker_thread = threading.Thread(target=lambda: background(read_markers), daemon=True)
        marker_thread.start()
        print(f'Recording to {destination}; Ctrl-C stops and preserves raw data.', flush=True)
        start = time.monotonic()
        while not stop.is_set():
            capture.sample_clock()
            if args.duration is not None and time.monotonic() - start >= args.duration:
                break
            stop.wait(args.clock_period)
        if not errors.empty():
            raise errors.get()
    except Exception as exc:
        status, error = 'error', f'{type(exc).__name__}: {exc}'
    finally:
        stop.set()
        if capture is not None:
            try:
                capture.stop()
            except Exception as exc:
                status, error = 'error', f'{error or ""}; Aria shutdown: {exc}'
        if dsi_thread is not None:
            dsi_thread.join(timeout=3)
        if marker_thread is not None:
            marker_thread.join(timeout=1)
        marker_socket.close()
        for s, handler in previous.items():
            signal.signal(s, handler)
        writer.close(status, error)
    if error:
        raise RuntimeError(f'{error}. Raw session preserved at {destination}')
    try:
        report = export_common_clock(destination)
        print(json.dumps(report, indent=2))
    except ValueError as exc:
        raise RuntimeError(f'Recording saved, but common-time export withheld: {exc}') from exc


def marker(args):
    payload = {'host_monotonic_ns': time.monotonic_ns(), 'marker': args.label}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.sendto(json.dumps(payload).encode(), ('127.0.0.1', args.marker_port))


def main():
    parser = argparse.ArgumentParser(description='DSI-Streamer + Aria Gen 2 on one Linux monotonic clock')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('doctor', help='Read-only SDK and connection check')
    p.add_argument('--dsi-host', default='127.0.0.1')
    p.add_argument('--dsi-port', type=int, default=8844)
    p.set_defaults(run=doctor)
    p = sub.add_parser('record', help='Record Aria VRS, EEG TCP and shared clock mappings')
    p.add_argument('--dsi-host', default='127.0.0.1')
    p.add_argument('--dsi-port', type=int, default=8844)
    p.add_argument('--aria-interface', choices=['wifi_sta', 'usb', 'wifi_sap'], default='wifi_sta')
    p.add_argument('--aria-profile', default='profile9')
    p.add_argument('--aria-serial')
    p.add_argument('--aria-cert-name', required=True)
    p.add_argument('--duration', type=float, help='Seconds; otherwise record until Ctrl-C')
    p.add_argument('--clock-period', type=float, default=.1, help='Host mapping log cadence; not device sync rate')
    p.add_argument('--output', help='New session directory; existing paths are never overwritten')
    p.add_argument('--marker-port', type=int, default=8845)
    p.set_defaults(run=record)
    p = sub.add_parser('marker', help='Send a software event timestamp on this host')
    p.add_argument('label')
    p.add_argument('--marker-port', type=int, default=8845)
    p.set_defaults(run=marker)
    p = sub.add_parser('export', help='Map an existing session to common host time')
    p.add_argument('directory')
    def export(args):
        from .session import export_common_clock
        print(json.dumps(export_common_clock(args.directory), indent=2))
    p.set_defaults(run=export)
    args = parser.parse_args()
    try:
        args.run(args)
    except Exception as exc:
        parser.exit(1, f'{type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    main()
