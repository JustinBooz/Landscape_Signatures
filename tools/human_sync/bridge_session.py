"""Windows-friendly DSI-Streamer/LTC companion to PsychoPy and LabRecorder.

PsychoPy controls the experiment; this process only transports EEG and the
existing Aria bridge's audio timecode. No Aria SDK is required on Windows.
"""
from __future__ import annotations

import queue
import signal
import threading
import time
from pathlib import Path


def record_bridge(args):
    from .dsi import collect_dsi
    from .ltc import LTCOutput
    from .lsl_output import LSLPublisher
    from .session import SessionWriter

    if args.duration is not None and args.duration <= 0:
        raise ValueError('--duration must be positive')
    writer = SessionWriter(Path(args.output))
    stop = threading.Event()
    errors = queue.Queue()
    thread = None
    ltc = None
    publisher = None
    status, error = 'recorded', None
    previous = {}

    def emit(event):
        writer.emit(event)
        if publisher is not None:
            publisher.emit(event)

    def receive():
        try:
            collect_dsi(emit, host=args.dsi_host, port=args.dsi_port, stop_event=stop)
            if not stop.is_set():
                raise RuntimeError('DSI-Streamer closed its TCP connection')
        except Exception as exc:
            errors.put(exc)
            stop.set()

    try:
        publisher = LSLPublisher(session_id=Path(args.output).name)
        ltc = LTCOutput(emit, device=args.audio_device, channel=args.audio_channel,
                        samplerate=args.sample_rate, fps=args.fps)
        for s in (signal.SIGINT, signal.SIGTERM):
            previous[s] = signal.signal(s, lambda *_: stop.set())
        emit({'kind': 'bridge_session_configuration',
              'host_monotonic_ns': time.monotonic_ns(),
              'audio_device': args.audio_device, 'audio_channel': args.audio_channel,
              'sample_rate': args.sample_rate, 'fps': args.fps,
              'dsi_host': args.dsi_host, 'dsi_port': args.dsi_port,
              'bridge_air_delay_us': args.bridge_air_delay_us,
              'bridge_air_delay_semantics': 'operator-reported firmware setting, not measured calibration',
              'physical_timing_validated': False})
        thread = threading.Thread(target=receive, daemon=True)
        thread.start()
        stop.wait(.2)
        if not errors.empty():
            raise errors.get()
        ltc.start()
        print(f'EEG/LTC companion running. Raw files: {args.output}', flush=True)
        print('Select its streams and PsychoPy markers in LabRecorder; start XDF recording before the experiment.', flush=True)
        start = time.monotonic()
        while not stop.is_set():
            ltc.sample_clock()
            if args.duration is not None and time.monotonic() - start >= args.duration:
                break
            stop.wait(.1)
        if not errors.empty():
            raise errors.get()
    except Exception as exc:
        status, error = 'error', f'{type(exc).__name__}: {exc}'
    finally:
        stop.set()
        if ltc is not None:
            try:
                ltc.stop()
            except Exception as exc:
                status, error = 'error', f'{error or ""}; LTC shutdown: {exc}'
        if thread is not None:
            thread.join(timeout=3)
            if thread.is_alive():
                status, error = 'error', f'{error or ""}; DSI thread did not stop'
        for s, old in previous.items():
            signal.signal(s, old)
        writer.close(status, error)
    if error:
        raise RuntimeError(f'{error}. Raw data retained at {args.output}')
    print('Stopped. Preserve events.jsonl, the LabRecorder XDF and the Aria VRS together.', flush=True)
