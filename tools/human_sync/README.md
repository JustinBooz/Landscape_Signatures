# Human study synchronization prototype

**This directory is an unfinished earlier prototype, not the macOS study recorder.**

The current design is [Integrated study recording on macOS](../../v2/human_study_sync_macos_design_20261203.md), with its [configuration contract](../../config/human_study_sync_macos.example.json). It uses established PsychoPy, DSI-to-LSL and LabRecorder software plus the existing Aria timecode bridge. Its implementation and hardware qualification remain outstanding.

The files here are retained for reference:

- `aria.py`, `session.py` and the existing CLI use the earlier Linux SDK/TICSync route.
- `bridge_session.py` is an unfinished Windows-oriented alternative and imports a missing `lsl_output` module.
- `ltc.py` is a prototype encoder, not the adopted continuous-WAV/PTB integration.
- The tests cover isolated synthetic behavior; they do not demonstrate a working Mac recording system or measured end-to-end synchronization.

Do not use `scripts/run_human_sync.sh` as a Mac setup command. Claude owns the new integration in `/home/jubooz/Repos/Lab_Software`, conversation “integrated stimulus sensor stack”; no new recorder implementation has been added by the design task.
