# Integrated study recording on macOS

**Design date: 3 December 2026. Status: designed, not implemented or validated on the study Mac. Engineering owner: Claude, conversation “integrated stimulus sensor stack”, working in `/home/jubooz/Repos/Lab_Software`.**

One Mac runs the experiment, acquires DSI-24 EEG through its existing LSL interface, records EEG and event streams with LabRecorder, and plays continuous audio timecode into the existing Aria Gen 2 bridge. A small PsychoPy integration records the relationship between these clocks. After collection, an exporter places the Aria VRS data, EEG, stimuli and responses on the same session timeline while preserving the original recordings.

The bridge needs **continuous 30 fps non-drop LTC**, not an occasional synchronization pulse. The master is the Mac's monotonic LSL clock. LTC carries a measured relationship to that clock; device oscillators continue to run independently. This design synchronizes recorded timelines without claiming that the EEG's physical sampling clock is externally locked.

## Components and connections

```mermaid
flowchart LR
  M[Mac LSL reference time] --> P[PsychoPy experiment]
  P --> V[Room images and participant sound]
  P --> E[Stimulus and response markers]
  P --> C[PTB audio and clock anchors]
  C --> L[Continuous LTC on reserved audio output]
  L --> B[Existing Aria timecode bridge]
  B --> A[Aria Gen 2 VRS and SubGHz mapping]
  D[DSI-24] --> I[Existing Mac dsi2lsl]
  I --> R[LabRecorder XDF]
  E --> R
  C --> R
  R --> X[Offline common timeline]
  A --> X
```

| Component | Responsibility | Implementation choice |
|---|---|---|
| PsychoPy Standalone | Images, sounds, equipped ratings, trial order and operator controls | Existing experiment software; a small shared helper handles markers and clock records. |
| DSI acquisition | Connect to the DSI-24 and publish EEG | Existing `dsi2lsl` Mac application, isolated from PsychoPy's Python environment. |
| LabRecorder | Record EEG, event and clock streams to XDF | Existing application; retain its file format and clock-offset records. |
| PTB audio inside PsychoPy | Play a prepared LTC WAV continuously and report playback timing | Existing backend; no new real-time LTC encoder. |
| Existing Aria bridge | Decode analog LTC and broadcast timing to the glasses | Existing firmware and hardware; save the actual firmware/settings. |
| Aria recording tools | Record/download VRS with SubGHz time mapping | Official workflow; live Aria-to-LSL streaming is unnecessary. |
| Offline exporter | Join XDF and VRS using the recorded clock anchors | Small project-specific integration using `pyxdf` and `projectaria_tools`. |

The Mac's wired audio output feeds the bridge's BNC LTC input through the appropriate cable. USB powers/configures the bridge; USB is not its LTC input. Reserve an output/channel exclusively for LTC. Participant audio uses other existing outputs. Do not send timecode to the room speakers or combine it with the sound stimulus. Each distinct audio device has its own timing record; being attached to one Mac does not make their sample clocks identical. [Aria bridge documentation](https://facebookresearch.github.io/projectaria_tools/gen2/ark/device/timecode-bridge)

## macOS deployment

Use separate established applications rather than one custom acquisition program. PsychoPy and its `pylsl`/PTB dependencies must have compatible architectures; the DSI process can run separately as Intel software if the target Mac supports it. Use a local recording directory, not a cloud-synchronized folder, and retain enough space for XDF, VRS and copied stimulus assets.

- Install stable [PsychoPy Standalone for macOS](https://psychopy.org/download), install `pylsl` in that application's package environment, and select PTB audio. Record the versions actually qualified together; never auto-upgrade during collection.
- Use [LabRecorder's macOS universal release](https://github.com/labstreaminglayer/App-LabRecorder/releases/tag/v1.18.2). Version 1.18.2 is the reviewed candidate, not a claim of target-Mac testing.
- The published [Mac dsi2lsl v1.0 archive](https://github.com/labstreaminglayer/App-WearableSensing/releases/tag/v1.0) contains an x86_64 executable and libraries. Apple Silicon therefore needs compatible Intel translation for this package. The actual Mac chip, macOS, DSI firmware and serial/Bluetooth connection must pass one sustained acquisition check. The newer vendor Windows release is not a Mac replacement. Native DSI-Streamer is not the acquisition dependency. [Vendor OS guidance](https://support.wearablesensing.com/faq/software/questions/os-compatibility.html)
- Install official Aria tools in a separate analysis environment if their dependencies conflict with PsychoPy. Analysis can run later on this repository's Linux workstation; acquisition must not depend on it.

After pairing/connecting the DSI, identify its actual `/dev/cu.*` or `/dev/tty.*` serial device and start `dsi2lsl` with that port and a run-specific stream name. Only this process owns the headset connection. Do not guess a port or infer headset identity from its LSL source ID. [Mac port documentation](https://support.wearablesensing.com/api/getting_started/index.html)

The exact Mac and room playback interface remain configuration inputs. The primary presentation route assumes the Mac directly drives the room display/audio system. If the room instead has a separate player, its actual frame/audio onset acknowledgements must be mapped to the master clock; command-send timestamps cannot substitute for playback. That adapter is a bounded extension, not an assumed existing capability.

## Master clock and timecode

Use `pylsl.local_clock()` seconds as the host reference, `M`. Record UTC only as administrative metadata. At `session_start`, save `M0`; analysis reports elapsed seconds relative to that event. Neither the Mac's calendar clock nor manual simultaneous starts define alignment.

PTB scheduling uses its own clock, `P = psychtoolbox.GetSecs()`. Periodically read `M_before`, `P`, `M_after`, preserving both bounds. These observations define the PTB-to-LSL map. Read and timestamp inside the callback that actually handles a visual flip, never when registering the callback. PsychoPy flip timestamps and callback receipt times remain distinct fields. Record the clock object/origin used by saved PsychoPy flip times and its own bracketed mapping to LSL; do not assume it shares PTB's epoch. These are software flip estimates, not measured photon onset. [PsychoPy window timing](https://psychopy.org/api/visual/window.html)

Prepare a finite LTC WAV with an established tool. A verified command syntax is:

```bash
brew install ltc-tools
ltcgen -f 30/1ndf -s 48000 -t 01:00:00:00 -l 01:00:00:00 -u 00000000 master_30ndf_48k.wav
ltcdump -f 30/1 master_30ndf_48k.wav > master_30ndf_48k.decode.txt
shasum -a 256 master_30ndf_48k.wav > master_30ndf_48k.wav.sha256
```

This produces approximately one hour starting at 01:00:00:00; inspect its actual sample count and decoded continuity. It is an engineering buffer, not a study-duration decision. Verify 30 fps non-drop, 48 kHz PCM, monotonically increasing labels and the decoded sample offsets. Preserve the WAV, decoder output, tool versions and hash. Never loop, seek, restart or silently resample it during a segment. [ltcgen source](https://github.com/x42/ltc-tools/blob/master/ltcgen.c), [ltcdump source](https://github.com/x42/ltc-tools/blob/master/ltcdump.c), [Homebrew package](https://formulae.brew.sh/formula/ltc-tools)

The continuous SoundPTB object lives across all experiment routines, including questions and pauses. Schedule its start in advance, then record reported start/status rather than treating the requested start as observed playback. Sample the playback status throughout the session. `ElapsedOutSamples` and `CurrentStreamTime` identify an estimated output sample position and its PTB time; preserve `StartTime`, `RequestedStartTime`, `SampleRate`, `Active` and `XRuns` too. `PositionSecs` or the time the Python call returned is not a replacement for output timing. A pinned-version adapter must confirm these fields are available and meaningful on the Mac. [PTB status semantics](https://psychtoolbox.org/docs/PsychPortAudio-GetStatus), [PsychoPy PTB playback](https://psychopy.org/api/sound/playback.html)

Nominally, sample `n` carries code time `C(n) = C0 + n / Fs`. Decoded frame/sample offsets fix the waveform phase. Repeated `(n, P)` observations establish an audio-time map, and the bracketed `(P, M)` observations establish the host-clock map. This tracks clock drift instead of assuming `start + n / 48000` remains exact indefinitely. A 0.5-second logging period is an initial engineering setting, not an accuracy claim; log actual intervals and mapping residuals.

For Aria sample device time `d`, use the recorded SubGHz mapping to obtain bridge code time `C_A(d)`, then:

```text
Aria device time → recorded SubGHz timecode → audio sample/time map
                → PTB-to-LSL map → elapsed session time
```

Use the official `convert_from_device_time_to_synctime_ns(d, TimeSyncMode.SUBGHZ)` conversion with explicit unit conversion. Preserve the underlying mapping records and their supported intervals. Interpolate only within uninterrupted supported segments; neither the converter's ability to return a value nor a fitted line licenses extrapolation across missing mappings, clock resets or a stopped transmitter. [Aria time-domain mapping](https://facebookresearch.github.io/projectaria_tools/gen2/ark/companion-app/time-domain-mapping)

There is also a fixed-delay question: LTC frame phase, decoding, broadcast timing and output estimates affect absolute offset. The bridge's documented default `air_delay = 10314` microseconds was calibrated with OptiTrack, not this Mac. Save its actual value; do not silently zero it or claim it is a Mac calibration. Preserve uncalibrated offsets as unknown and measured corrections as separately versioned values. Firmware currently expects 30 fps; pin the installed firmware rather than assuming all README timeout descriptions match it. [Firmware and calibration guidance](https://github.com/facebookresearch/projectaria_timecode_bridge), [timecode definition](https://github.com/facebookresearch/projectaria_timecode_bridge/blob/main/inc/timecode.h)

## EEG timing and the exported timeline

The reviewed Mac v1.0 `dsi2lsl` source ignores `packetOffsetTime` and pushes samples without an explicit device timestamp. Its timing therefore describes host publication, not proven EEG acquisition time. Keep the actual stream metadata, nominal sampling rate, channel order, reference, acquisition binary/hash and connection type. Do not attach the newer Windows client's buffering behavior to this Mac binary. [Mac release source](https://github.com/labstreaminglayer/App-WearableSensing/blob/v1.0/CLI/dsi2lsl.c)

LabRecorder preserves stream timestamps and clock corrections. Use standard XDF import, retaining raw timing and recording the importer's clock-correction/dejitter settings. Handle interruptions separately. Do not subtract an invented Bluetooth delay or count a small clock-fit residual as evidence of acquisition accuracy. Gaps not exposed by the vendor stream must remain an observability limit. [LSL synchronization](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)

The exporter uses one declared coordinate system for every output. Its reference is the imported `session_start` marker. Every clock record contains `anchor_lsl_timestamp`, exactly the timestamp explicitly passed to `push_sample`. Pair that value with the record's imported, corrected XDF timestamp to define the host-to-recorder map. Apply that map to host-clock payload values before combining them with corrected EEG. A status poll timestamp is not the output time in `CurrentStreamTime`. Apply clock correction once. Retain both original host time and final session time so changes to the importer can be reproduced.

Each output reports separately: mapping support, software residuals/bracket widths, sample/frame intervals, known calibrated offsets, and unresolved physical offsets. The first release can support timing-qualified exposure summaries. Precision claims for fixation-locked EEG or event-related potentials require a suitable measured timing bound; the design does not manufacture one from shared host clocks.

## Stimulus and event contract

Bind the equipped task to the existing identities in [the stimulus manifest](../questionnaire/public/stimuli/stimuli.json): S01–S10, with S07/S08 and S09/S10 grouped as temporal pairs. Use [private source provenance](../questionnaire/stimuli_sources.json) to bind hashes and locations. These current questionnaire assets are a reference catalogue; room-specific stimulus derivatives must preserve IDs and declare their own hashes, projection, orientation, display geometry and audio conditions. Current audio entries are null: that means unconfigured, not an authorized silent condition.

The session freezes its protocol, exact trial plan, seed and asset hashes before recording. Trial durations, equipped SAM wording/scales, repeats, audio conditions and breaks come from that protocol, not from arbitrary synchronization defaults. Preserve panoramic proportions and the room's projection mapping. Save room calibration, panorama heading and any changing viewport transform required to project Aria gaze onto the stimulus. Time alignment alone does not align gaze spatially.

One irregular string LSL stream, `StudyEvents_<run_id>`, carries structured event records, mirrored to local JSONL. A separate irregular `StudyClock_<run_id>` stream carries clock/status records. Both include a session-specific source ID, schema version and run ID. DSI stream identity is pinned in the session manifest after discovery.

Every event contains `event_id`, `event_type`, `run_id`, `segment_id`, `trial_id` when applicable, `stimulus_id`, `asset_hash`, `lsl_time`, `timestamp_basis` and a typed payload. `timestamp_basis` distinguishes flip callback, estimated DAC onset, native response time, operator action and command dispatch. Event sequence numbers reveal lost or duplicate records.

| Event family | Required records |
|---|---|
| Recording | `session_start`, `recording_confirmed`, `ltc_started`, `aria_recording_confirmed`, `session_end`, `abort` |
| Presentation | `trial_start`, `visual_onset`, `visual_offset`, `audio_scheduled`, `audio_onset_estimated`, `audio_offset_estimated`, `trial_end` |
| Responses | `question_onset`, `response`, `question_offset`; include item/scale version, value or missing status, native response timestamp and receipt time |
| Integrity | `pause`, `resume`, `device_disconnect`, `stream_gap`, `audio_xrun`, `clock_discontinuity`, operator annotation |

Visual onsets/offsets use `win.callOnFlip()` and saved flip time. Stimulus audio is scheduled against PTB and reports its own playback estimate; an audio scheduling command is not an onset. Responses preserve the input backend's original time when available and explicitly map its clock. Reconstruct software-estimated exposure intervals from events rather than replacing them with planned durations; physical display/audio delays retain their calibration status.

## One operator workflow

The proposed PsychoPy operator screen has **Check setup → Arm recording → Start study → Finish**, plus an always-available abort. Automatic launching/control is convenience; verified recording is the requirement.

1. **Check setup.** Allocate a unique run directory and freeze configuration. Check stimulus hashes, protocol completeness, output routing, device identity and fresh EEG samples. Create event/clock outlets. Verify available space and that the LTC file outlasts the full planned run with setup/closing margin. Keep sleep, automatic output switching and notifications disabled during acquisition.
2. **Arm recording.** Select the exact streams in LabRecorder and start XDF recording. Confirm its recording indicator and file creation/growth, then write a sentinel marker. A live stream or `have_consumers()` alone does not prove it is being recorded. Check actual XDF contents after closing the run.
3. **Start LTC and Aria.** Start continuous LTC; confirm playback status and bridge reception. Configure Aria as Receiver with the matching channel and broadcaster ID, using an allowed Swiss/ETSI channel. Start Aria recording, record its recording identifier and the operator confirmation time. Confirmations describe operator actions, not exact VRS start times. The VRS mapping determines the actual overlap later.
4. **Start study.** Begin only when required inputs are fresh and recording/bridge checks are confirmed. Mark `session_start`, present the frozen trial plan, log actual onsets, responses and frame intervals, and keep clock anchors running throughout.
5. **Finish.** Present the final blank/ending screen and write `session_end`. Stop Aria recording while LTC is still running; then stop LTC and LabRecorder cleanly. Preserve a closing timing margin and check that final event/clock records were recorded. A timeout/failure produces an incomplete run, not a successful one.
6. **Collect and export.** Download the VRS into the run, hash raw files, check the recorded streams and temporal overlap, and generate aligned exports plus a short integrity report. Link the post-equipment questionnaire by participant code, acquisition run ID, its own questionnaire session ID and stimulus-manifest hash.

LabRecorder's optional TCP interface does not supply a reliable recording-success acknowledgement: v1.18.2 replies `OK` to received lines, and remote `start` selects all available streams and suppresses normal warnings. Use the GUI-confirmed workflow first. A later controller may drive TCP only with independent required-stream checks and an isolated stream inventory; `OK` never releases the study by itself. [Recorder control](https://github.com/labstreaminglayer/App-LabRecorder/blob/v1.18.2/README.md#remote-control), [TCP implementation](https://github.com/labstreaminglayer/App-LabRecorder/blob/v1.18.2/src/tcpinterface.cpp), [start implementation](https://github.com/labstreaminglayer/App-LabRecorder/blob/v1.18.2/src/mainwindow.cpp)

On EEG loss, LTC loss, an audio underrun or recording failure, stop further exposures at a safe boundary, log the affected trial and preserve files. Keep LTC running during an ordinary pause if healthy. Do not reconnect/reset a clock and concatenate as though uninterrupted: use a new segment or new run with fresh anchors. Resume/repeat decisions must be visible in the trial record. Loss discovered only during VRS/XDF review invalidates the corresponding joint interval retrospectively.

## Records and implementation boundary

```text
recordings/<participant_code>/<run_id>/
  session.json                 # platform, versions, hardware, settings and identities
  protocol.json                # frozen timings, questions, conditions and rules
  stimulus_manifest.json       # IDs, hashes and rendering/audio metadata
  trial_plan.json              # exact planned order and randomization seed
  raw/recording.xdf
  raw/aria/*.vrs
  raw/psychopy/*               # normal PsychoPy logs and response files
  raw/events.jsonl
  raw/clock_anchors.jsonl
  raw/bridge_settings.txt
  provenance/                 # file hashes, LTC asset binding, firmware and calibration
  derived/events.tsv
  derived/aria_time_mapping.parquet
  derived/timing_quality.json
  derived/run_report.html
```

Raw files are immutable after closure. Derived exports are versioned and rebuildable; they never overwrite raw timestamps. Calibration is keyed to the actual Mac/audio/bridge/DSI/display configuration. An EEG file need not be duplicated merely to provide an aligned time column. Aria gaze, pose and images remain traceable to original VRS/sample times, including missing-data and confidence fields.

The existing questionnaire creates its own session UUID and browser response times. Add the acquisition join fields without changing its question logic or treating tablet timing as EEG timing. Biometric recordings remain local; the questionnaire upload path must not acquire XDF/VRS files through this integration.

The minimal new implementation is: (1) a PsychoPy helper/operator routine for event logging, existing-process checks and continuous LTC timing; (2) an offline XDF/VRS mapper/report; (3) a small questionnaire join-field addition. Engineering belongs to Claude in `/home/jubooz/Repos/Lab_Software`; treat this repository as the design and study-provenance source. No custom EEG parser, recorder, Aria SDK acquisition service or live LTC encoder is required.

`tools/human_sync/` is an unfinished earlier prototype. Its Linux-only Aria clock guard, workstation launcher, incomplete Windows bridge entry and missing `lsl_output` module make it unsuitable as the Mac instrument. Preserve it as reference; its synthetic parser tests do not validate this design. The primary implementation contract is this document and [the design configuration](../config/human_study_sync_macos.example.json).

## Finite qualification and next work

Build in this order: resolve the Mac/room configuration; qualify existing DSI and audio applications; implement the small PsychoPy integration; implement the offline exporter; run one complete technical rehearsal with the actual projection/audio/equipment. This is instrument commissioning, not a new participant pilot or an open-ended testing campaign.

| Check | Passing evidence | What it does not establish |
|---|---|---|
| Clock algebra, offline | Known offsets/drifts and resets are recovered on synthetic fixtures; unsupported intervals stay unsupported; units/signs verified. | Hardware accuracy. |
| Real Mac compatibility | Sustained DSI data, real PTB output timing, correct channels and saved XDF on the chosen architecture/OS. | EEG acquisition latency. |
| Complete technical rehearsal | Planned trials have recorded onset/offset/response events; XDF/VRS join over their actual common interval; decoded LTC is continuous; no unaccounted gaps. | An arbitrary millisecond precision guarantee. |
| Fault handling | One bounded interruption check preserves the failure, stops new exposures and yields a segmented/incomplete report. | Every possible hardware failure. |
| Analysis eligibility | Report distinguishes supported exposure intervals from missing data and unresolved delays; actual timing bounds are compared with the intended analysis. | Sample-accurate or fixation-locked EEG claims without an appropriate latency bound. |

Freeze operational thresholds for stale streams, dropped frames, anchor gaps and tolerated timing uncertainty after the target-device check and before participant collection. Their rationale must refer to the intended analysis and real sampling rates; they are not biological cutoffs. Diagnostic commissioning may proceed with unknown offsets, but unknowns must not be exported as zero or a fabricated pass.

**Still required for deployment:** Mac chip/macOS version; room display/audio interface and channel routing; DSI connection details; actual bridge firmware/settings; the equipped protocol's durations/questions/audio conditions; and the precision required by the planned analyses. These do not prevent the design, but must be resolved in the run configuration. Nothing in this design claims that recordings have already been synchronized on real equipment.
