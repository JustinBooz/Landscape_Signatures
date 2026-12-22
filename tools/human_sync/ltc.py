"""Portable LTC output with DAC timestamps on the Python monotonic host clock.

Only ``LTCOutput.start()`` opens/starts audio. Select a dedicated physical output
device and zero-based channel connected to the existing Aria timecode bridge.
There is no sound-card loopback measurement here: PortAudio supplies its driver
estimate of DAC timing. Neither callback receipt nor waveform generation time
is substituted for playback time. Bridge latency remains separately unmeasured.

The 80-bit non-drop frame follows the public libltc frame layout and parity:
https://github.com/x42/libltc/blob/v1.3.2/src/ltc.h
https://portaudio.com/docs/v19-doxydocs/structPaStreamCallbackTimeInfo.html
The Python/NumPy encoder avoids requiring a libltc DLL on the Windows study PC.
"""
from __future__ import annotations

from collections import deque
import math
import queue
import threading
import time

import numpy as np


def frame_bits(frame_index: int, fps: int = 25) -> np.ndarray:
    """80 bits in transmission order; no date, drop-frame or wall-clock flag."""
    if fps not in (24, 25, 30) or frame_index < 0:
        raise ValueError("Use nonnegative frame index and non-drop 24, 25 or 30 fps")
    seconds, frame = divmod(int(frame_index), fps)
    hours, seconds = divmod(seconds % 86400, 3600)
    minutes, seconds = divmod(seconds, 60)
    bits = np.zeros(80, dtype=np.uint8)
    for value, units, tens, width in ((frame, 0, 8, 2), (seconds, 16, 24, 3),
                                      (minutes, 32, 40, 3), (hours, 48, 56, 2)):
        for i in range(4):
            bits[units + i] = ((value % 10) >> i) & 1
        for i in range(width):
            bits[tens + i] = ((value // 10) >> i) & 1
    bits[64:] = [int(x) for x in "0011111111111101"]
    # Even zero count preserves sync-word waveform phase from frame to frame.
    bits[59 if fps == 25 else 27] = int(bits.sum()) % 2
    return bits


class LTCEncoder:
    """Offline-capable biphase-mark encoder; frame boundary is bit-0 transition."""

    def __init__(self, samplerate=48000, fps=25, amplitude=0.5):
        if fps not in (24, 25, 30) or samplerate < 160 * fps or samplerate % fps:
            raise ValueError("Require 24/25/30 fps and integer samples per frame")
        if not 0 < amplitude <= 1:
            raise ValueError("amplitude must be greater than zero and at most one")
        self.samplerate, self.fps = int(samplerate), int(fps)
        self.amplitude = float(amplitude)
        self.samples_per_frame = self.samplerate // self.fps
        self.frame_index = 0
        self._level = -self.amplitude
        self._edges = np.rint(np.linspace(0, self.samples_per_frame, 161)).astype(int)

    def next_frame(self):
        index = self.frame_index
        output = np.empty(self.samples_per_frame, dtype=np.float32)
        for i, bit in enumerate(frame_bits(index, self.fps)):
            self._level = -self._level  # compulsory transition at every bit start
            output[self._edges[2*i]:self._edges[2*i+1]] = self._level
            if bit:
                self._level = -self._level
            output[self._edges[2*i+1]:self._edges[2*i+2]] = self._level
        self.frame_index += 1
        return index, output


def sample_portaudio_clock(stream, clock_ns=time.monotonic_ns):
    """Bracket Pa_GetStreamTime outside the real-time audio callback."""
    before = clock_ns()
    pa_time = float(stream.time)
    after = clock_ns()
    return {"kind": "ltc_clock", "host_clock": "time.monotonic_ns",
            "portaudio_time_s": pa_time if math.isfinite(pa_time) else None,
            "host_monotonic_ns": (before + after) // 2,
            "query_before_ns": before, "query_after_ns": after,
            "valid": math.isfinite(pa_time) and after >= before}


def map_dac_time(dac_time_s, anchor):
    """Map DAC time using an explicit paired stream-clock/host-clock observation."""
    if not anchor or not anchor["valid"] or not math.isfinite(dac_time_s) or dac_time_s <= 0:
        return None
    return anchor["host_monotonic_ns"] + round(
        (dac_time_s - anchor["portaudio_time_s"]) * 1e9)


class LTCOutput:
    """Explicit live-output facade, with callback work bounded to buffer copying.

    ``emit(dict)`` is called by the logging thread, never the audio callback.
    ``sample_clock()`` is optional: an internal worker samples every 100 ms.
    ``check()`` raises background/audio errors; call periodically while recording.
    Audio, queue starvation and timing errors remain in the event log. The class
    cannot certify the sound driver's latency estimate or the bridge's offset.
    """

    def __init__(self, emit, *, device, channel, samplerate=48000, fps=25,
                 amplitude=0.5, clock_ns=time.monotonic_ns):
        if device is None or device == "" or (isinstance(device, int) and device < 0):
            raise ValueError("An explicit audio output device is required")
        if not isinstance(channel, int) or isinstance(channel, bool) or channel < 0:
            raise ValueError("channel must be an explicit zero-based output channel")
        self.emit, self.device, self.channel = emit, device, channel
        self.encoder = LTCEncoder(samplerate, fps, amplitude)
        self.clock_ns = clock_ns
        self._ready = deque()
        self._events = queue.SimpleQueue()
        self._stop = threading.Event()
        self._clock_lock = threading.Lock()
        self._anchor = None
        self._stream = self._worker = None
        self._error = None
        self._current = None
        self._position = self._sample_index = self._segment = 0
        self._started = False

    def _fill(self):
        while len(self._ready) < 2 * self.encoder.fps:
            self._ready.append(self.encoder.next_frame())

    def sample_clock(self):
        self.check()
        if self._stream is None:
            raise RuntimeError("Audio stream has not been opened")
        with self._clock_lock:
            anchor = sample_portaudio_clock(self._stream, self.clock_ns)
            self._anchor = anchor
            self._events.put(anchor)
        return anchor

    def _callback(self, outdata, frames, timing, status):
        receipt = self.clock_ns()
        flags = {key: bool(getattr(status, key, False)) for key in
                 ("input_underflow", "input_overflow", "output_underflow",
                  "output_overflow", "priming_output")}
        bad_audio = any(flags[key] for key in flags if key != "priming_output")
        if bad_audio:
            self._segment += 1
        dac = float(timing.outputBufferDacTime)
        anchor = self._anchor
        host_dac = map_dac_time(dac, anchor)
        common = {"portaudio_dac_time_s": dac if math.isfinite(dac) else None,
                  "host_monotonic_ns": host_dac,
                  "host_callback_receipt_ns": receipt,
                  "clock_anchor": anchor, "status": flags, "segment": self._segment,
                  "valid": host_dac is not None and not bad_audio,
                  "timing_basis": "portaudio_driver_DAC_estimate",
                  "absolute_output_latency_calibrated": False}
        self._events.put({"kind": "ltc_audio_buffer", **common,
                          "audio_sample_index": self._sample_index, "samples": frames,
                          "portaudio_current_time_s": float(timing.currentTime)})
        outdata.fill(0)
        position = 0
        while position < frames:
            if self._current is None:
                try:
                    self._current = self._ready.popleft()
                    self._position = 0
                except IndexError:
                    self._error = RuntimeError("LTC producer starved; audio output stopped")
                    self._events.put({"kind": "ltc_error", "error": str(self._error),
                                      "audio_sample_index": self._sample_index + position,
                                      "host_receipt_ns": receipt, "valid": False})
                    raise self._sd.CallbackAbort
                index, audio = self._current
                secs, frame = divmod(index, self.encoder.fps)
                hh, secs = divmod(secs % 86400, 3600)
                mm, ss = divmod(secs, 60)
                frame_dac = dac + position / self.encoder.samplerate
                # Do not turn an invalid zero DAC timestamp into a valid one by
                # adding a positive within-buffer sample offset.
                frame_host = map_dac_time(frame_dac, anchor) if host_dac is not None else None
                self._events.put({"kind": "ltc_frame", **common,
                    "frame_index": index, "fps": self.encoder.fps,
                    "timecode": f"{hh:02}:{mm:02}:{ss:02}:{frame:02}",
                    "timecode_ns": round((index % (86400 * self.encoder.fps)) * 1e9 / self.encoder.fps),
                    "timecode_day": index // (86400 * self.encoder.fps),
                    "audio_sample_index": self._sample_index + position,
                    "samples_per_frame": len(audio),
                    "frame_boundary": "first_transition_bit_0",
                    "portaudio_dac_time_s": frame_dac if host_dac is not None else None,
                    "host_monotonic_ns": frame_host})
            _, audio = self._current
            length = min(frames - position, len(audio) - self._position)
            outdata[position:position+length, self.channel] = audio[self._position:self._position+length]
            position += length
            self._position += length
            if self._position == len(audio):
                self._current = None
        self._sample_index += frames

    def _drain(self):
        while True:
            try:
                self.emit(self._events.get_nowait())
            except queue.Empty:
                return

    def _run_worker(self):
        try:
            next_clock = time.monotonic()
            while not self._stop.is_set():
                self._fill()
                if time.monotonic() >= next_clock:
                    self.sample_clock()
                    next_clock = time.monotonic() + 0.1
                self._drain()
                self._stop.wait(0.005)
            self._drain()
        except Exception as exc:
            self._error = exc
            self._events.put({"kind": "ltc_error", "error": repr(exc),
                              "host_receipt_ns": self.clock_ns(), "valid": False})

    def start(self):
        if self._started:
            raise RuntimeError("Create a new LTCOutput per session; it cannot restart")
        import sounddevice as sd  # Windows wheels include PortAudio; no libltc DLL
        self._sd = sd
        info = sd.query_devices(self.device, "output")
        if self.channel >= info["max_output_channels"]:
            raise ValueError("Selected channel is not provided by this output device")
        sd.check_output_settings(device=self.device, channels=self.channel+1,
                                 samplerate=self.encoder.samplerate, dtype="float32")
        self._fill()
        self._stream = sd.OutputStream(device=self.device, channels=self.channel+1,
            samplerate=self.encoder.samplerate, dtype="float32", blocksize=0,
            latency="high", callback=self._callback)
        self._started = True
        try:
            self.emit({"kind": "ltc_start", "device": self.device,
                "device_info": dict(info), "channel_zero_based": self.channel,
                "samplerate": self.encoder.samplerate, "fps": self.encoder.fps,
                "amplitude": self.encoder.amplitude, "drop_frame": False,
                "host_clock": vars(time.get_clock_info("monotonic")),
                "host_monotonic_ns": self.clock_ns(), "bridge_offset_calibrated": False})
            self.sample_clock()
            self._worker = threading.Thread(target=self._run_worker, name="ltc-log-and-produce", daemon=True)
            self._worker.start()
            self._stream.start()
        except Exception:
            self.stop()
            raise
        return self

    def check(self):
        if self._error is not None:
            raise RuntimeError(f"LTC output failed: {self._error}") from self._error

    def stop(self):
        if self._stream is None:
            return
        try:
            self._stream.stop()  # drain queued audio before stopping event logger
            self._stream.close()
        finally:
            self._stop.set()
            if self._worker is not None:
                self._worker.join(timeout=5)
            self._drain()
            self.emit({"kind": "ltc_stop", "host_monotonic_ns": self.clock_ns(),
                       "submitted_samples": self._sample_index,
                       "error": str(self._error) if self._error else None})
            self._stream = None
