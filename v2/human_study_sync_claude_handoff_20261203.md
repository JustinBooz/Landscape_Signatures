# Engineering handoff to integrated stimulus sensor stack

The user explicitly assigned engineering to Claude in the existing conversation **“integrated stimulus sensor stack”**, session `e8a3be81-b4ca-4aab-95f5-211402522776`, on 3 December 2026. Implement in that conversation's workspace, `/home/jubooz/Repos/Lab_Software`. Codex has completed the design and stops implementation here. This is the instruction package you were waiting for.

## Read first

1. `/home/jubooz/landscape_signatures/v2/human_study_sync_macos_design_20261203.md` — architecture, precise clock mapping, event schema, workflow, finite qualification and sources.
2. `/home/jubooz/landscape_signatures/config/human_study_sync_macos.example.json` — configuration contract, deliberately non-executable with unresolved values left null.
3. `/home/jubooz/landscape_signatures/questionnaire/README.md`, `public/stimuli/stimuli.json` and `stimuli_sources.json` — existing questionnaire, exact stimulus identities and private provenance. The latter two paths are relative to `questionnaire/`.
4. `/home/jubooz/landscape_signatures/tools/human_sync/README.md` — why the earlier prototype is not the instrument to deploy.

## Deliver the integrated Mac workflow

The user wants a usable, cohesive solution synchronizing stimulus presentation, DSI-24 recordings, responses and Aria Gen 2 recordings. One Mac is the host. The user already built the Aria timecode bridge and forbids additional DSI synchronization hardware. Use established software first: PsychoPy, existing DSI-to-LSL acquisition, LabRecorder/XDF, PTB audio and official Aria VRS tools. Do not build another EEG recorder or a real-time LTC generator.

Use Mac LSL monotonic time as the reference. PsychoPy presents stimuli and sends timestamped event/response records; LabRecorder records these with EEG. Play a prepared **30 fps non-drop LTC WAV continuously**, over a reserved wired audio output into the existing bridge's BNC input. USB is power/configuration. Record sample-position↔PTB↔LSL anchors throughout; map Aria's recorded SubGHz timecode to those anchors offline. The LTC signal is continuous, not an occasional pulse. Keep it running during healthy pauses and questions, isolated from participant audio.

Build only the necessary integration: a PsychoPy helper and operator flow, source-preserving offline XDF/VRS alignment and integrity report, and acquisition-run linkage for the existing post-equipment questionnaire. Deliver Mac installation/run instructions, a readable configuration, hardware-free demonstration fixtures and a short target-device commissioning procedure. Preserve S01–S10 and the current image hashes; room derivatives declare separate hashes and projection/orientation. Do not invent stimulus timings, SAM scales or audio conditions. Do not turn configuration nulls into scientific defaults.

## Engineering facts that must survive implementation

- Published Mac `dsi2lsl` v1.0 is Intel x86_64. Actual Mac chip/macOS, serial transport and sustained DSI operation are not known. A native or translated supported vendor path must be qualified; do not silently add a Windows computer or new hardware. The configuration can be engineered before those details arrive.
- That Mac source discards `packetOffsetTime` and publishes at host time. LSL synchronization cannot infer the preceding DSI transport/acquisition delay. Preserve an explicit unknown calibration status instead of claiming electrode-time precision.
- Use PTB `ElapsedOutSamples` with `CurrentStreamTime`, not status-poll receipt time or `PositionSecs`. Retain raw status and bracketed clock observations. Check the selected playback handle on the target Mac. No extrapolation across resets, underruns, clock gaps or unsupported VRS mappings.
- Preserve PsychoPy flip-clock origin and its mapping to LSL independently of PTB; distinguish software flip estimate, callback receipt and photon onset.
- Each anchor's `anchor_lsl_timestamp` must equal the explicit timestamp used in `push_sample`. Pair this with its imported XDF timestamp when moving payload coordinates into the corrected recorder domain. Avoid applying corrections twice.
- Bridge `air_delay` has a deployment-specific calibration role; the documented 10314 µs default comes from OptiTrack. Save actual settings and do not treat this as calibrated for the Mac. Unknown absolute offsets remain unknown.
- LabRecorder v1.18.2 TCP `OK` only acknowledges command receipt. Remote start selects all streams and suppresses warnings. Begin with GUI-confirmed recording, required-stream freshness checks and post-close XDF validation. Do not let a TCP reply or `have_consumers()` alone release participant exposures.
- The room's direct-display versus external-player interface is not yet confirmed. If external playback is used, require real playback acknowledgements with mapped clocks rather than pretending a command timestamp is onset.
- The questionnaire is post-equipment and currently has its own session UUID. Join by participant code, acquisition run ID, questionnaire session ID and frozen stimulus-manifest hash. Keep its existing question logic and private place provenance intact. Do not upload biometric files through the questionnaire service.

## Scope and stopping rules

Review the design for implementation feasibility, then build incrementally in `Lab_Software`. Keep unrelated landscape models, public site, active jobs and questionnaire wording unchanged. Build synthetic clock/reset/marker fixtures and the offline import path first; qualify actual Mac/device I/O later with one bounded technical rehearsal. No device is connected to this Linux host. Report implemented, simulated and physically verified status separately. Do not describe synthetic tests or clock-fit residuals as real synchronization accuracy.

The original `tools/human_sync/` has Linux-only paths, an incomplete Windows branch and a missing import; it is retained reference, not a production starting point. No new acquisition implementation has been written in the design task. The JSON parses and document links have been checked; a separate clock-contract review resolved the flip-clock and XDF-anchor timestamp gaps. All real Mac/hardware validation remains outstanding.

Proceed with engineering. Ask only for missing deployment inputs when they become necessary; the two questions already pending with the user concern Mac chip/macOS and room playback interface. An unanswered question must not be converted into assumed compatibility.
