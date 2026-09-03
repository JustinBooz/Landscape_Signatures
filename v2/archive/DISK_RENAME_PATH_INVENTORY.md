> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Disk rename inventory: "New Volume" → "DISK_1"

Generated 2026-08-06. **STATUS: COMPLETE (2026-08-06).** The disk was relabeled
and remounted at `/media/jubooz/DISK_1` (same UUID, `D07E68B27E6892D0`), all
Category B/C/D files below were fixed, the 7 known symlinks + all 1,330
per-tar worker symlinks were re-pointed and verified resolving, and a
repo-wide `git grep` + filesystem sweep confirms zero unexpected `New Volume`
references remain. No v2-* systemd unit was ever stopped, restarted, or
edited — everything here was either a text edit or a symlink re-target.

Three deviations from the plan below, discovered during execution:
- `v2/CAMPAIGN_STATUS.md` — two passages narrating a **past** device-enumeration
  anomaly (tied to a literal `nvme3n1p1` claim) were hand-reverted back to
  `"New Volume"` rather than swept, since relabeling them would have asserted
  `DISK_1 = nvme3n1p1` as a current fact — wrong today (`nvme3n1p1` is the
  unrelated, pre-existing `DISK_2`). That doc also uses `NV` as shorthand for
  the disk in 11 places, all inside historical narrative — left as-is for the
  same reason.
- `scripts/one_off/wsc_feasibility_project.py` — `NEW_VOLUME_AVAIL` (a capacity
  constant, not a path) renamed to `DISK_1_AVAIL` for consistency.
- `scripts/one_off/apple_lens_report.py` and `graph_pipeline/*.log` /
  `*_manifest*.json` / `manifest_build_report.json` — left untouched as
  frozen historical/provenance records, same policy as the do-not-edit list
  below. `scripts/one_off/delete_v1_dataset.sh` was left for a human decision
  (destructive script) and still references the old path.

## Disk facts

| | |
|---|---|
| Device | `/dev/nvme2n1p1` |
| Current label | `New Volume` |
| Current mount | `/media/jubooz/New Volume` (udisks2 label-based automount — **not** in `/etc/fstab`) |
| Filesystem | NTFS (`ntfs3`) |
| UUID | `D07E68B27E6892D0` — **does not change on a label rename.** Any `udisksctl mount -b /dev/disk/by-uuid/D07E68B27E6892D0` command stays valid; only the resulting mount-point path (`/media/jubooz/<label>`) changes. |
| After rename | Label `DISK_1` → mounts at `/media/jubooz/DISK_1` |

## Gate: wait for s19

`v2-s19-nullv2.service` (transient user unit, `REDUCTION_TAG=native4096
CUDA_VISIBLE_DEVICES=1 S19_DEVICE=cuda`, running `s19_unit_geometry.py`) is
**active and healthy** — started 2026-08-06 12:15:39 CEST, ~38 min in at check
time, ~21GB RSS, ~36% CPU, no failed units, log shows the full-data covariance
pass finished and it has moved into the heavier per-unit ID estimation phase.
**Do not rename/remount the disk until this unit exits.** It does not itself
reference the old disk path, so it isn't part of the fix — it's purely the
timing gate.

## Do-not-touch (confirmed running, read-only inspected, nothing stopped)

All `v2-*` transient user units were inspected via `systemctl --user
status/show/cat` only — none were started, stopped, or edited:

- `v2-s19-nullv2.service` — the gating job above
- `v2-diskguard.service` — **note:** its live command only checks root `/`
  free space (`df --output=avail /`); it does **not** reference `/media/jubooz/New
  Volume` anywhere. If you have a different disk-floor watchdog in mind for
  the New Volume/DISK_1 mount specifically, it wasn't found as a systemd unit —
  worth telling me its name so I can check it directly.
- `v2-recorrect-verify.service` — its ExecStart is clean, but the script it
  runs (`scripts/one_off/verify_recorrected_expansion.py`) hardcodes the old
  path (see below) — the *script* needs fixing even though the *unit
  definition* doesn't.
- `v2-reswatch.service`, `v2-s04-sup.service`, `v2-s06-7b.service`,
  `v2-geom-a1.service` — all clean, no old-path references.

Only other persistent unit found: `gdrive-image-watcher.service` (unrelated —
watches `historic_inference/`, not this disk). `crontab -l` is empty.

## Category A — symlinks (NOT text-fixable; must be re-pointed after remount)

The 7 you already identified, all confirmed:

| Symlink | Current target | Status |
|---|---|---|
| `training_data_7b` | `/media/jubooz/New Volume/landscape_signatures_v1_archive/training_data_7b` | **already dangling** (target dir doesn't exist on disk right now — pre-existing, unrelated to the rename) |
| `training_data_vith16plus` | same tree | already dangling |
| `training_data_vjepa2` | same tree | already dangling |
| `baukultur_vpr` | `/media/jubooz/New Volume/landscape_signatures/baukultur_vpr` | already dangling (a 2026-07-15 comment in `extract_7b_embeddings.py` already says this link "no longer exists") |
| `graph_pipeline/outputs` | `/media/jubooz/New Volume/landscape_signatures_v2_offload/graph_pipeline_outputs` | **live** — this is the pipeline's actual `OUTPUT_DIR` for the `7b` variant; every pipeline artifact resolves through it. Highest-impact relink. |
| `v2_data/corrected_crops/mapillary_expansion` | `/media/jubooz/New Volume/v2_redownload/mapillary_expansion` | live, active v2 campaign data |
| `v2_data/corrected_crops/mapillary_pano` | `/media/jubooz/New Volume/landscape_signatures_v2_offload/corrected_crops/mapillary_pano` | live, active v2 campaign data |

**Newly discovered, not on your list:** `v2_data/_exp_recorrect_workers/{w0..w5}/src/*.tar`
— **1,330 transient per-tar symlinks** (auto-generated by
`scripts/archive_ingestion/_run_exp_recorrect.sh`'s "symlink farm" for the
in-flight recorrect job), all pointing under
`/media/jubooz/New Volume/v2_redownload/mapillary_expansion/native/`. All 1,330
currently resolve. They'll all dangle on relabel too. **Don't hand-fix these** —
fix `_run_exp_recorrect.sh`'s `SRC=` (below) and re-run/resume it; it will
regenerate the farm against the new label.

(9 other repo symlinks point at `DISK_2`/`EXTERNAL_4`/same-repo relative paths —
unrelated to this disk, no action.)

## Category B — hard dependency, single constant, no fallback (fix first)

These have no other path to fall back on — highest risk of silent failure:

- `scripts/archive_ingestion/_run_exp_recorrect.sh:23` — `SRC="/media/jubooz/New Volume/v2_redownload/mapillary_expansion/native"` (regenerates the 1,330-symlink farm above)
- `scripts/archive_ingestion/_run_v2_expfirst.sh:35` — `NVSEQ="/media/jubooz/New Volume/landscape_signatures_v2_offload/corrected_crops/mapillary_sequence"`
- `scripts/archive_ingestion/reconstruct_missing_shards.py:65` — `OUTPUT_SHARDS_DIR = "/media/jubooz/New Volume/..."`
- `scripts/one_off/organize_axis_samples.py:24` — `DEST = Path("/media/jubooz/New Volume/diagrams/axes")`
- `scripts/one_off/apple_lens_sweep.py:67` — `IDLE_TAR_GLOB = "/media/jubooz/New Volume/shards/*apple*.tar"`
- `scripts/one_off/verify_recorrected_expansion.py:31` — `STATUS = "/media/jubooz/New Volume/..."` (feeds the **currently-running** `v2-recorrect-verify.service`)

## Category C — fallback-list entries (lower risk, self-healing via other list entries or a `/media/jubooz/*` glob, but still wrong once fixed labels are expected)

`graph_pipeline/extract_archetype_images.py`, `bidirectional_model/extract_vtexture.py`,
`scripts/archive_ingestion/extract_vith16plus_embeddings.py`,
`scripts/archive_ingestion/extract_vjepa2_embeddings.py`,
`scripts/one_off/extract_representative_sample.py`,
`scripts/archive_ingestion/crop_qc.py`,
`scripts/archive_ingestion/reshard_sequence_v2.py` (also notes device-node
numbering has shifted before — separate, pre-existing risk),
`scripts/archive_ingestion/reproject_fix.py`,
`scripts/one_off/make_v2_before_after.py`,
`scripts/one_off/measure_v2_crop_geometry.py`,
`scripts/one_off/show_axis01_pole.py`,
`scripts/archive_ingestion/extract_7b_embeddings.py:150` (docstring only),
`scripts/archive_ingestion/scrape_missing.py:152-153` (prints a literal `ln -s`
command as operator guidance — will mislead post-rename),
`scripts/one_off/apple_lens_report.py:267` (inside a generated markdown string),
`scripts/one_off/wsc_feasibility_project.py:124,147` (display-string labels —
**worth checking where its `NEW_VOLUME_AVAIL` variable is actually computed**,
that wasn't confirmed clean),
`graph_pipeline/_vlm_refresh_nudge.sh` (comments only, one-shot historical script, low priority).

## Category D — docs (update wording, not just paths)

- **`v2/CAMPAIGN_STATUS.md`** — the CLAUDE.md-designated anti-staleness anchor;
  densest concentration of references (14 hits incl. lines 39, 122, 128, 167,
  169, 231–232, 244, 289, 357–358, 650, 726, 735). Line 357 documents *"must
  land at `/media/jubooz/New Volume`"* after a UUID-based mount — that
  expectation needs updating to `DISK_1`. **Highest-priority doc.**
- `v2/CAMPAIGN_SCHEDULE.md` (lines 333, 409, 451, 460)
- `v2/REVISION_PLAN.md` (lines 73, 192, 226 — phrased as *"the `New Volume`
  drive"*, needs a wording pass not just substitution)
- `v2/WSC_FEASIBILITY.md` (lines 195, 313)
- `v2/DEFERRED_BACKLOG.md` (line 87)
- `graph_pipeline/vlm_characterization_spec.md` (lines 82–83)

## Category E — needs a human decision, not a mechanical fix

- `scripts/one_off/delete_v1_dataset.sh` — references the old path as a
  **deletion target** (`/media/jubooz/New Volume/shards`,
  `.../landscape_signatures_v1_archive`). Don't blindly sed a delete script —
  confirm whether it's still needed at all before touching it.

## Do NOT edit (historical/provenance — a factual record of a past run, not live config)

- Logs: `graph_pipeline/archetype_extract.log`, `vlm_refresh.log`,
  `vlmprep_coverage.log`, `vlmprep_coverage_now.log`, `vr_extract.log`,
  `v2_data/logs/seq_reshard.log`, `seq_usb.log`, `v1_deletion.log`
- Generated reports: `graph_pipeline/outputs_v2_{7b,aim,vjepa2}/manifest_build_report.json`
- Generated run manifests: `training_data_v2_7b/run_manifest_*.json` (14),
  `training_data_v2_aim/run_manifest_*.json` (1), `training_data_v2_vjepa2/run_manifest_*.json` (4)

## Confirmed clean — no action

`graph_pipeline/config.py` (the documented single source of truth — reads
paths only through the `training_data_*`/`baukultur_vpr`/`outputs` symlinks
above, zero literal disk paths itself), all of `webapp/` (`prepare_data.py`,
`serve.py`, `inference_server.py`, everything else), `.gitignore`, `CLAUDE.md`,
`v2/README.md` (v2/ has no config module — it's docs-only),
`scripts/archive_ingestion/_v2_diskguard.sh`, `scripts/one_off/run_watchdog.sh`.
`graph_pipeline/_run_vlm_refresh.sh` and `_run_archetype_extract.sh` glob
`/media/jubooz/*/` label-agnostically — self-healing, no edit needed.

## Recommended sequence (once s19 finishes and you've re-armed diskguard/watchdog)

1. Relabel + remount; confirm it lands at `/media/jubooz/DISK_1`.
2. Re-point the 7 known symlinks (`ln -sfn`).
3. Fix `_run_exp_recorrect.sh`'s `SRC=`, then resume/re-run it to regenerate
   the 1,330-symlink worker farm (don't hand-edit those).
4. Fix Category B (hard single-constant deps) — these are used by scripts that
   can silently misbehave, not just crash.
5. sed-sweep Category C + D. Order matters (do the longer pattern first so the
   bare-label pass doesn't re-touch what's already fixed):
   ```bash
   FILES=(
     graph_pipeline/extract_archetype_images.py
     graph_pipeline/vlm_characterization_spec.md
     scripts/archive_ingestion/extract_7b_embeddings.py
     scripts/archive_ingestion/extract_vith16plus_embeddings.py
     scripts/archive_ingestion/extract_vjepa2_embeddings.py
     scripts/archive_ingestion/scrape_missing.py
     scripts/one_off/extract_representative_sample.py
     bidirectional_model/extract_vtexture.py
     graph_pipeline/_vlm_refresh_nudge.sh
     scripts/archive_ingestion/crop_qc.py
     scripts/archive_ingestion/reproject_fix.py
     scripts/archive_ingestion/reshard_sequence_v2.py
     scripts/one_off/apple_lens_report.py
     scripts/one_off/make_v2_before_after.py
     scripts/one_off/measure_v2_crop_geometry.py
     scripts/one_off/show_axis01_pole.py
     scripts/one_off/wsc_feasibility_project.py
     v2/CAMPAIGN_SCHEDULE.md
     v2/CAMPAIGN_STATUS.md
     v2/DEFERRED_BACKLOG.md
     v2/REVISION_PLAN.md
     v2/WSC_FEASIBILITY.md
   )
   for f in "${FILES[@]}"; do
     /usr/bin/sed -i 's#/media/jubooz/New Volume#/media/jubooz/DISK_1#g; s#New Volume#DISK_1#g' "$f"
   done
   ```
   (`_run_exp_recorrect.sh` and `_run_v2_expfirst.sh` are intentionally left
   out of this batch — handle them as part of step 3/4, not a blind sed, since
   they're active drivers.)
6. Decide on `delete_v1_dataset.sh` (Category E) separately.
7. Spot-check `v2/CAMPAIGN_STATUS.md` by hand after the sed pass (it's prose,
   not just path literals — confirm the mount-by-UUID instructions read right).
