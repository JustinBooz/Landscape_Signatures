<!-- Queue conventions, unit launch patterns and machine state as of 2026-10-02 10:00 (read-only exploration; live state is stale, conventions hold).
     Output of a sub-agent of the 2026-10-02 planning session, saved verbatim. Not an accepted result and not a contract:
     where it differs from v2/multilevel_axis_implementation_20261002.md or from Codex's plan review, those govern. -->

I checked everything you listed without changing anything. Snapshot taken 2026-10-02, 09:57–10:03 CEST.

## 0. Key facts first

- **Nothing in the campaign is running as a systemd unit right now.** Neither GPU has any compute process. The last queued job, `biel-refits-CD`, ended at 06:05:23 with rc=0 (`v2_data/logs/gated_queue.log`, last line). Both cards have been idle for about 4 h.
- **The Biel session is active and about to need GPUs.**
  - It is `claude` PID 2056931, started 09:51:05 today in terminal bash 2056908. Its transcript is `~/.claude/projects/-home-jubooz-landscape-signatures/5efafdb1-8cb2-46b1-b841-5e9a85b94044.jsonl`.
  - At 09:55–09:58 it wrote a new DECISIONS entry (L2262–2307) and "Addendum 4" (`v2/place_representation_experiment2_registration_20260930.md` L193–237). That addendum is a new GPU sequence: S1 retrains the full condition with a cap of **200 epochs** instead of 25, then S2, then S3 on three encoder seeds.
  - Right now it is running a **CPU** smoke test, PID 2076132, started 09:58:47. Its parent is `timeout 1500`, so it ends by about 10:23:47 at the latest. It wrote under its scratchpad `.../5efafdb1-.../scratchpad/s1_smoke`.
  - Its last stated plan was: "Recording the review and registering the sequence before any new run, then a short smoke of the corrected training path."
  - No S1 driver or unit exists on disk yet.
- My own parent session is `claude` PID 1915461, started Oct 1 18:13:01.
- **CAMPAIGN_STATUS.md is stale.** It was last written at 02:02:05 and does not record arm C finishing (05:55), the refits finishing (06:05) or the 09:55 review.
- **There is no GPU lock in the live conventions.** `gpu_lock`, `GPU_LOCK`, `gpu_owner`, `--property=After` and `_wait_for` appear nowhere in the searched paths. Each driver claims a card by setting `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` and waiting in its own way.
- The multilevel handoff asks for a lock explicitly. `v2/multilevel_axis_build_handoff_20261001.md` L83: "The gate controls RAM, not GPU ownership; add a GPU dependency/lock."

## 1. `scripts/one_off/_gated_run.sh` (full text)

```bash
     1	#!/usr/bin/bash
     2	# _gated_run.sh <need_gb> <name> <command...>
     3	# Serialized START (one job enters at a time) WITHOUT head-of-line blocking:
     4	# the RAM wait happens OUTSIDE the lock, so a job needing 62G can never block
     5	# a job needing 30G that could run now (fixed 2026-08-28 after exactly that).
     6	# Inside the lock we re-verify RAM, then start; the lock is released once the
     7	# job is running, so the next feasible job can enter.
     8	set -u
     9	NEED=$1; NAME=$2; shift 2
    10	LOG=/home/jubooz/landscape_signatures/v2_data/logs/gated_queue.log
    11	LOCK=/home/jubooz/landscape_signatures/v2_data/.gated_queue.lock
    12	say() { echo "[$NAME $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
    13	say "queued (need ${NEED}G)"
    14	while :; do
    15	  ok=0
    16	  while [ $ok -lt 2 ]; do
    17	    a=$(free -g | awk '/^Mem:/{print $7}')
    18	    if [ "$a" -ge "$NEED" ]; then ok=$((ok+1)); else ok=0; fi
    19	    sleep 45
    20	  done
    21	  # RAM looks available -> take the start lock briefly and re-verify
    22	  exec 9>"$LOCK"
    23	  if flock -w 300 9; then
    24	    a=$(free -g | awk '/^Mem:/{print $7}')
    25	    if [ "$a" -ge "$NEED" ]; then
    26	      say "START (avail ${a}G)"
    27	      # START THE JOB WHILE HOLDING THE LOCK, then settle, then release: the
    28	      # next candidate must re-read "available" only after this job has grown
    29	      # into its footprint. (Audit 2026-09-01: the earlier version slept and
    30	      # released BEFORE launching, so the settle protected nothing — three
    31	      # match pairs were admitted 5 min apart at 89G/88G/37G and OOM-killed.)
    32	      "$@" &
    33	      JOB=$!
    34	      sleep "${SETTLE_S:-300}"
    35	      flock -u 9
    36	      wait "$JOB"
    37	      rc=$?
    38	      say "END rc=$rc"
    39	      exit $rc
    40	    fi
    41	    flock -u 9
    42	  fi
    43	done
```

**How it works**
- **Arguments (L2, L9):** `<need_gb> <name> <command...>`. Only `set -u` is on, not `-e`.
- **How it reads RAM (L17, L24):** column 7 of `free -g`, which is "available", in whole GiB rounded down.
  - It needs **two consecutive** readings ≥ NEED, taken 45 s apart (L16–20). Any miss resets the count, so the minimum wait is about 90 s.
  - It reads again once it holds the lock (L24–25).
  - It checks only at start. It does not police memory the job grows into later. A memory note says the same: "the gate checks free RAM at start only".
- **Lock file:** `/home/jubooz/landscape_signatures/v2_data/.gated_queue.lock` (exists, 0 bytes, mtime Oct 2 02:03). It uses fd 9 with `flock -w 300`.
  - If the lock wait times out, or the re-check fails, it goes back to the RAM wait (L41–43).
  - It is not FIFO: whichever eligible waiter grabs the lock first goes next.
- **Settle period (L32–35):** the job starts while the lock is held. The lock is released after `${SETTLE_S:-300}` seconds.
  - `SETTLE_S` can be overridden. CAMPAIGN_STATUS L1816 shows `SETTLE_S=300 _gated_run.sh 85 iso-geom-iso …`.
  - `field-location-atlas` logged END 56 s after START on 10-01, which implies a lower `SETTLE_S` was used for it.
- **Exit status (L36–39):** it waits for the job, logs `END rc=N`, and exits with the job's rc. So the unit's result reflects the job: for example, `biel-armD2` has `ExecMainStatus=2`.
  - An oom-killed unit writes **no END line**. `biel-armD` logged START at 10-01 13:24:46, has no END line, and its unit shows `Result=oom-kill`.
- **Log:** `/home/jubooz/landscape_signatures/v2_data/logs/gated_queue.log`. Line format: `[NAME MM-DD HH:MM:SS] queued (need NG)`, then `START (avail NG)`, then `END rc=N`.
- **GPU awareness:** none. No `nvidia-smi` call and no handling of `CUDA_VISIBLE_DEVICES`.
- **Two pitfalls (my inference from the code and the logs):**
  - The child inherits fd 9. If the gated shell dies during the settle window, the child keeps the lock until it exits.
  - Wrapping a waiter inside the gate admits on RAM measured long before the real start. `biel-armC6` gated at 21:27 but its job started at 22:57.

## 2. GPU ownership and locking conventions

**Pattern hits** (files in `scripts/one_off`; code files in `graph_pipeline` excluding outputs; matching lines in `v2/CAMPAIGN_STATUS.md` and `v2/DECISIONS.md`):

| pattern | one_off | graph_pipeline | CAMPAIGN_STATUS | DECISIONS |
|---|---|---|---|---|
| `flock` | 7 | 7 | 1 | 1 |
| `gpu_lock` | 0 | 0 | 0 | 0 |
| `GPU_LOCK` | 0 | 0 | 0 | 0 |
| `gpu_owner` | 0 | 0 | 0 | 0 |
| `CUDA_VISIBLE_DEVICES` | 219 | 25 | 1 | 0 |
| `After=` | 1 | 0 | 0 | 0 |
| `--property=After` | 0 | 0 | 0 | 0 |
| `systemd-run --user` | 39 | 20 | 0 | 1 |
| `ManagedOOMPreference` | 38 | 22 | 1 | 1 |
| `expandable_segments` | 29 | 7 | 3 | 0 |
| `waiter` | 26 | 6 | 57 | 4 |
| `_wait_for` | 0 | 0 | 0 | 0 |

**Notable hits**
- `graph_pipeline/_gpu_run.sh`: a flock on `graph_pipeline/.gpu.lock` plus a VRAM wait. Its header L3–6 says it is **"SUPERSEDED 2026-06-08 — not used by the live orchestration."**
- The only `After=` is in a persistent unit file: `scripts/one_off/systemd/native-7b-discovery-resume.service` L4, `After=vitl-discovery-resume.service`.
- Python flocks:
  - `graph_pipeline/explanatory_axes/cli.py` L97–103 has `output_lock(out)`: a non-blocking exclusive lock on `<out>/.lock`. The multilevel code lives in that package, under `graph_pipeline/explanatory_axes/multilevel/` (`pilot.py`, `pilot_confidence.py`, `pilot_report.py`, `freeze_content_baseline.py`).
  - `graph_pipeline/attention_lane/place_model/dataset.py` L143 locks `.build.lock` while building the token cache.
- `scripts/one_off/_run_seq_gpu0b.sh` L34–59 is an older GPU-0 sequencer that also uses flock on fd 9.

**Standing rules, DECISIONS.md §10 "Operations" (L1858)**
> L1863: **standing (PS)** — **Nothing GPU-heavy or provider-heavy starts without explicit user go**; pilots and probe lanes need their own go (user)
> L1864: **2026-07-28** — Every long job runs as a `systemd-run --user` unit with `-p ManagedOOMPreference=avoid`; `loginctl enable-linger` is SET; …
> L1865: **2026-07-31** — **Both GPUs always busy** (user directive) — per-device one-job rule; … from 2026-08-10 every GPU launch sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` + a mapping audit
> L1866: **2026-08-05** — The 5090 is the DISPLAY GPU: long kernels there can be watchdog-killed (FAISS error 702); its lanes run strictly sequentially under a supervisor gated on FINAL ARTIFACTS (not markers, not unit lifetimes); …
> L1867: … two sessions act on this machine — `systemctl --user list-units 'v2*' --all` before ANY launch (agent rule)
> L1868: **2026-08-10** — Heavy work enters through the ONE RAM-gated serial queue (`_serial_queue.sh` / `_gated_run.sh` with a gate ≥ true peak), … **NEVER edit a running bash script**

**Card ownership rulings:** DECISIONS L2236–2237 ("arm C keeps card 0 beside arm D's main run and never shares card 1 with arm D") and L2255–2260 (both quoted in §5).

**Memory lessons**, from `~/.claude/projects/-home-jubooz-landscape-signatures/memory/feedback_long_gpu_chains_resume_and_retry.md` L33–38 (2026-10-01):
- every multi-condition GPU driver sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
- a waiter that releases a card gates on `[ "$(cat RC)" = 0 ]`, "never on the marker file's existence";
- "one training process per card; light arms wait for a free card instead of sharing" (two arms on one card took arm D from 76 to 162 s per epoch).

Related notes:
- `reference_5090_is_display_gpu_watchdog.md`: GPU 0 is the display card, so checkpoint and auto-resume any long job there.
- `reference_systemd_oomd_user_units.md`: `ManagedOOMPreference=avoid` did not save a co-scheduled job; run one memory-heavy lane at a time.

**Most recent `_run_*.sh` drivers (top 25 by mtime)**

| mtime | script | uses GPU? |
|---|---|---|
| Oct 2 02:02 | `_run_common_targets_ABCD.sh` | CPU |
| Oct 2 01:05 | `_run_refits_CD.sh` | **GPU** |
| Oct 1 16:24 | `_run_armD_main.sh` | **GPU** |
| Oct 1 15:26 | `_run_armD_postmain.sh` | CPU |
| Oct 1 15:25 | `_run_armD_holdouts.sh` | **GPU** |
| Oct 1 15:20 | `_run_armC.sh` | GPU |
| Oct 1 13:22 | `_run_armD.sh` | GPU |
| Oct 1 12:14 | `_run_common_targets_contrast_AB.sh` | |
| Oct 1 11:07 | `_run_relations_rescore_AB_v2.sh` | |
| Oct 1 11:05 | `_run_posthoc_item3.sh` | |
| Oct 1 11:04 | `_run_posthoc_items25.sh` | |
| Oct 1 11:00 | `_run_relations_rescore_AB.sh` | |
| Oct 1 09:56 | `_run_armD_smoke.sh` | |
| Oct 1 08:50 | `_run_arm_contrast_AB.sh` | |
| Oct 1 03:20 | `_run_place_exp2_patterns_20260930.sh` | |
| Oct 1 02:27 | `_run_exp2_armB_card1.sh` | |
| Oct 1 00:31 | `_run_native33_arms.sh` | |
| Sep 30 23:29 | `_run_native33_extract.sh` | |
| Sep 30 22:55 | `_run_native33_dict_conv.sh` | |
| Sep 30 22:50 | `_run_native33_certify.sh` | |
| Sep 30 18:05 | `_run_place_exp2_biel_20260930.sh` | |
| Sep 30 12:24 | `_run_city_experiments2_20260930.sh` | |
| Sep 30 11:47 | `_run_place_exp1_city_20260930.sh` | |
| Sep 30 10:49 | `_run_city_chain_tail6_20260930.sh` | |
| Sep 30 10:46 | `_run_city_chain_tail5_20260930.sh` | |

Recent waiters: `_wait_armD_holdouts_then_freeze.sh` (Oct 2 00:12), `_wait_armD_main_then_armC.sh` (Oct 1 21:25), `_wait_expansion_cache_then_extract_v4.sh` (Oct 1 15:23).

**The 3 most recent GPU drivers**

(a) **How they were launched.** The successful transient units are gone, so I recovered the exact commands from the Biel transcript. They match the surviving transient unit file `systemctl --user cat biel-armD2.service`: `ManagedOOMPreference=avoid`, `WorkingDirectory=/home/jubooz/landscape_signatures`, no `--collect`, no After=, MemoryMax, Nice or setenv.
```
systemd-run --user --unit biel-refits-CD -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash scripts/one_off/_gated_run.sh 20 biel-refits-CD bash scripts/one_off/_run_refits_CD.sh
systemd-run --user --unit biel-armD-main -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash scripts/one_off/_gated_run.sh 20 biel-armD-main bash scripts/one_off/_run_armD_main.sh && systemd-run --user --unit biel-armD-postmain2 ... _gated_run.sh 20 biel-armD-postmain2 bas…   (extraction truncated)
systemd-run --user --unit biel-armD-holdouts2 -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash scripts/one_off/_gated_run.sh 20 biel-armD-holdouts2 bash scripts/one_off/_run_armD_holdouts.sh
```
Related launches:
- `biel-armC6`: `_gated_run.sh 20 biel-armC6 bash scripts/one_off/_wait_armD_main_then_armC.sh`
- `biel-common-ABCD`: gate 40
- `biel-armD-freeze` and `biel-native33-extract-waiter4`: launched without the gate. Waiter v4 itself `exec`s `_gated_run.sh 16 biel-native33-extract2 …` (L16).

Every launch line ends with `systemctl --user is-active <unit>` as a check.

**Gate sizes vs measured peaks.** The 20 G gates were far below the peak RSS measured by `/usr/bin/time`:

| job | gate | peak RSS | wall time | log line |
|---|---|---|---|---|
| arm D main | 20 G | 63.8 GB | 23,354 s | `biel_native33_armD.log` L612 |
| arm D hold-outs | 20 G | 63.6 GB | 34,283 s | L701 |
| arm C | 20 G | 28.4 GB | 24,901 s | `biel_native33_arms.log` L1621 |
| common_targets ABCD | 40 G | 59.6 GB | 792 s | `biel_native33_armD.log` L874 |

Anonymous memory is much lower than RSS. Example log stamp: `[rss 39.7 GB anon 5.6 GB]`.

(b) **Which card each declares, and how it waits for it.**
- `_run_refits_CD.sh`:
  - L11: `export CUDA_DEVICE_ORDER=PCI_BUS_ID … PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  - L14 waits for card 1: `until ! pgrep -f extract_native33.py >/dev/null && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 2000 ]; do sleep 120; done`.
  - L16 runs with `CUDA_VISIBLE_DEVICES=1`.
  - L18 waits for card 0 by unit lifetime: `until ! systemctl --user is-active --quiet biel-armC6; do sleep 300; done`.
  - L20 runs with `CUDA_VISIBLE_DEVICES=0`; L22 runs on CPU (`CUDA_VISIBLE_DEVICES=""`).
- `_run_armD_main.sh` L11: `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 … expandable_segments:True`. No wait; it is a relaunch.
- `_run_armD_holdouts.sh` L10: the same with `CUDA_VISIBLE_DEVICES=1`. No wait.

(c) **How they gate on predecessors.**
- `armD_main` resets and writes an rc file: L13 `rm -f $RUN/MAIN_RC`, L15 `echo $rc > $RUN/MAIN_RC`. Its consumers check the value, not just existence:
  - `_run_armD_postmain.sh` L16–17: `until [ -f $RUN/MAIN_RC ]…; [ "$(cat $RUN/MAIN_RC)" = 0 ] || … exit 2`
  - `_wait_armD_main_then_armC.sh` L5: `until [ -f $RUN/MAIN_RC ] && [ "$(cat $RUN/MAIN_RC)" = 0 ]`
- `armD_holdouts` does the same with `HOLDOUTS_RC` (L12, L14). Its consumers are `_wait_armD_holdouts_then_freeze.sh` L8 and `_wait_expansion_cache_then_extract_v4.sh` L14.
- CAMPAIGN_STATUS L33: "both card-1 waiters now require a successful exit, not the marker alone."
- `refits_CD` is weaker. It gates on process absence plus VRAM (L14), unit lifetime (L18) and artifact existence (L21, `until [ -f …common_targets_20261001.json ]`). It does not check rc.

(d) **Progress reporting.**
- Each driver's `say()` tees `[tag MM-DD HH:MM:SS] msg` into `v2_data/logs/biel_native33_armD.log` (arm D, refits) or `biel_native33_arms.log` (arm C).
- `/usr/bin/time -f "<label> peak RSS %M KB, %e s" -a -o "$LOG"` records peak memory and wall time.
- Final lines: `REFITS C+D DONE` (refits L23), `main rc=$rc` (main L15), `hold-outs rc=$rc` (holdouts L14).
- The Python runner logs lines like `[exp2 …] <cond> epoch N train X inner-val Y` and `main: stage … [rss … anon …]`.
- **No progress JSON was found** under `graph_pipeline/outputs_v2_vitl/attention_lane/place_model` or `/media/jubooz/DISK_3/biel_native33`.
- The new campaign must write one: handoff L75, "Save stage progress JSON with state, done/total unit, throughput, elapsed time, PID/service ID, log, checkpoint and dependency."

(e) **Retry and resume.**
- None of the drivers has a retry loop.
- Resume is built into `eval2.run_experiment2`: finished conditions are kept, and a `binding.json` mismatch prints `RESUME REFUSED … pass --accept-code-change "<reason>"` (example: `biel_native33_arms.log` L1626–1628). The drivers pass `--accept-code-change` (main L15, holdouts L14, refits L12).
- Recovery is a manual relaunch under a new suffixed unit name: `biel-armD` → `biel-armD2` → `biel-armD-main`; `-holdouts` → `-holdouts2`; `biel-armC` … `biel-armC6`. After the OOMs, `expandable_segments` was added (main header L2–4, holdouts header L2–3).

## 3. Live state at 09:57–10:03

- **Running user services:** only desktop/session services, plus `gdrive-image-watcher.service`. That one is PID 4159, started Sun 2026-09-27 11:15:39, runs `/usr/bin/python3 /home/jubooz/historic_inference/scripts/gdrive_image_watcher.py` from `~/.config/systemd/user/gdrive-image-watcher.service`. It is not part of this campaign.
- **Timers:** only `launchpadlib-cache-clean.timer` (next Fri 2026-10-02 11:23:29).
- **Failed transient units still listed** (successful ones are garbage-collected):

| unit | ran | result |
|---|---|---|
| `biel-armD-smoke` | 10-01 09:54:34–10:01:04 | exit 1 |
| `biel-armD` | 13:23:16–13:46:47 | **oom-kill** |
| `biel-armD2` | 14:04:20–16:23:17 | exit 2 |
| `biel-exp2-armB`/`B2`/`B3` | 10-01 02:27–03:18 | exit 1 |
| `biel-relations-rescore-AB3` | 11:53:02–12:02:59 | **oom-kill** |
| `biel-native33-arms2` | 00:31:33–13:44:50 | exit 1 |
| `biel-native33-dict2`, `dict4` | 09-30 22:55 – 10-01 00:58 | exit 2 |
| `biel-native33-refetch3`, `4` | 00:21–00:30 | exit 2 |
| `biel-mapillary-expansion{,2,3,4}` | 09-30 18:54–18:58 | |
| `biel-reproject-google2` | 09-30 18:43–20:49 | exit 3 |
| `biel-verify-bing`, `-mirror`, `-tilt-google-corpus` | 10-01 10:45–11:24 | exit 1 |
| `city-chain-tail2` | 09-30 07:55–09:57 | exit 1 |
| `concept-chain-20260927{,b,f}` | | exit 1 |

  The user journal is unreadable: "insufficient permissions".
- **Biel jobs that succeeded (from the gated log):**
  - `biel-armD-main` END rc=0 10-01 22:57:13
  - `biel-armD-holdouts2` rc=0 01:02:10
  - `biel-native33-extract2` rc=0 01:10:05
  - `biel-armD-postmain2` rc=0 02:00:52
  - `biel-common-ABCD` rc=0 02:16:47
  - `biel-armC6` rc=0 05:55:04
  - `biel-refits-CD` rc=0 06:05:23
- **Arm C's four post-hoc stages were refused at 05:53–05:54** with `RESUME REFUSED … code changed: ['common_targets.py', 'run_experiment2.py']` (`biel_native33_arms.log` L1623–1650). They are still undone.
- **Who last held each card:**
  - Card 0: arm C (22:57 → 05:52:40), then the arm C refits (05:58:33 → 06:05:05).
  - Card 1: arm D hold-outs (until 01:02), extraction (01:05–01:09), arm D refits (01:10:05 → 02:18:33).
- **GPUs** (with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, CUDA indices match nvidia-smi; with the default ordering index 1 would be the 5090 — memory note `reference_gpu_env_routing.md` L47–49):
  - **Index 0 = RTX 5090**, bus 00000000:02:00.0, display active, 32,607 MiB. Used 499 MiB at 09:57:50 and 1,024 MiB at 10:03. All graphics processes: Xorg 4785, gnome-shell 4994, xdg-desktop-portal-gnome 5596, ChatGPT/Codex desktop GPU process 7249 (started Sep 27 11:18), nautilus 1856790, Chrome GPU process 2076320 (477 MiB).
  - **Index 1 = RTX 4090**, bus 00000000:04:00.0, display disabled, 24,564 MiB, 15 MiB used (Xorg 4 MiB).
  - No compute apps on either card.
- **Other relevant processes:**
  - Biel smoke PID 2076132: CPU only, RSS 4.0 → 6.1 GB, under `timeout 1500` (PID 2076129) and `claude` PID 2056931.
  - `nvitop` PID 1791059 (your monitor).
  - Codex app-server PID 7376.
- **Machine:**
  - RAM: total 125 GiB. Available 105 at 09:58 and 98 at 10:03. No swap.
  - `nproc` 24.
  - Booted (`uptime -s`) 2026-09-27 11:15:22.
  - Load average 0.39/0.27/0.16 at 09:58, rising to 8.45/4.99/2.17 at 10:03 because of the smoke run.
- **How long Biel will need GPUs:** no progress JSONs or ETA lines exist for the upcoming work. Measured pace so far:
  - About 93 s/epoch for arm D alone on the 5090 (CAMPAIGN_STATUS L33).
  - About 100–104 s/epoch on the 4090 (`biel_native33_armD.log` around L596–608).
  - S1's 200-epoch cap therefore allows up to roughly 5 h per arm-D condition on the 5090. That is my estimate, not a logged ETA.

## 4. `v2/CAMPAIGN_STATUS.md`

The file is 3,584 lines, mtime 10-02 02:02:05.

**Structure**
- L1–23: bold dated headline paragraphs.
- L25: `# v2 CAMPAIGN — CURRENT STATE`.
- L27–61: more bold dated paragraphs. L33 is the very long Biel status line.
- L63: the deliverables table.
- Per-goal tables use `| lane | state <date time> | unit / outputs |` (L78, L99, L116, L123).
- L1444: `### Lane map`. It is **stale**: "checked 09-24"; the table at L1503–1534 uses `| Lane | State | Next / completion condition | Evidence |`.
- L1810: `### Dated execution log (historical observations; lane map above owns current state)`, entries formatted `- **YYYY-MM-DD HH:MM headline** …`.
- L3577 and L3582: `### 2026-10-01: …` sections appended at the end.
- **There is no "last 7 days" section.** It exists only as a convention in AGENTS.md/CLAUDE.md L44: "lane map: state · unit · next · paths, + last 7 days". In practice recent days live in the top bold paragraphs.

**Running, armed or queued right now:** none in reality.
- L33's running items (`biel-armC6` on card 0, `biel-refits-CD` on card 1 then card 0, `biel-common-ABCD`, `biel-armD-freeze`, `biel-native33-extract-waiter4`) have all finished.
- L43 ("major-city coverage correction — RUNNING") and L3573 ("RUNNING 2026-09-28 — corrected city-core regionalization") are stale. L19 already reports publication complete for 51 of 55 cities.

**Verbatim lane entries**
> L1: **2026-10-01 joint axes — DESIGN COMPLETE FOR IMPLEMENTATION; PRODUCTION MODEL NOT BUILT/FITTED:** User assigned scientific design to Codex and coding to Claude. `v2/multilevel_axis_model_design_20261001.md` now specifies the capture-weighted shared-subspace objective, original-cell configuration, geographic kernel head, fast exact inference, fresh splits, adaptive capacity/selection, empirical uncertainty, mixed scene axes, optional CLS, local extensions and naming rules. `v2/multilevel_axis_build_handoff_20261001.md` is the implementation prompt. This turn completed design/documentation only: no new fit or job queued, no consumer changed. Empirical success and scientific axis counts remain unmeasured.

> L3: **2026-10-01 joint axes — COMPLETED PILOT / WARM START:** The better tested position-aware content checkpoint and 512-photo development scores remain in `field_location_neighborhood_atlas_20261001/multilevel_design/continuation/`. Rank 64 is an initialization, not a discovered dimensionality. Qualification and the bounded pilot are complete; RESULTS holds their measurements. The new capture-weighted joint model and its corpus scores have not run. Do not repeat qualification or confuse pilot scores with the new instrument.

> L5: **2026-10-01 continuous relations and axis derivation — AUDIT COMPLETE:** The internal neighborhood atlas now links the continuous-score relationship report and a source-grounded audit of the exact token-PCA, image descriptors, local residual fit and regionalization weights. Existing axes remain unchanged. Numerical measurements and provenance in RESULTS; proposed broader coverage and refinement experiments in FUTURE_WORK. No claim of comprehensive all-axis/all-source inference or completed refitting.

> L7: **2026-10-01 neighborhood-driven reselection — COMPLETE:** New internal atlas `field_location_neighborhood_atlas_20261001/index.html`, with neighborhood-selected axis panels, all pairwise 3×3 band comparisons, same-view joint expression, density-weight sensitivity and local support maps. Exact identities and stored axis scores verified; original sample preserved. Counts and receipts in RESULTS; executed exploratory method in `v2/field_location_neighborhood_selection_20261001.md`. No independent-capture or human-study certification.

> L9: **2026-10-01 neighborhood evidence — COMPLETE:** `field_neighborhood_support_20261001.py` scans the full scored panorama frame for the existing 480 nominees, excludes each nominee's own parent, and compares 50/100/250/500/1,000 m neighborhoods with equal-parent and reciprocal local-density weights (10/25/50 m sensitivity). No independent-capture certification or new ranking. Outputs: field atlas `neighborhood_support.{json,parquet}`, per-site evidence tables and completion receipt. Log: `v2_data/logs/field_neighborhood_support_20261001.log`.

> L27: **2026-10-01 field-atlas comparison UI — BUILT:** Main atlas and all axis pages now place low/middle/high in three independently scrolling, keyboard-focusable columns; the main comparison shows one axis at a time. Maps remain expandable and site pages link back to their axis comparison. Static structure, JavaScript syntax, local links and unchanged selection verified. Neighborhood-supported ranking remains proposed in FUTURE_WORK, not computed.

> L29: **2026-10-01 field-location evidence atlas — BUILT AND EXTRACTED, exploratory review edition:** user-authorized location nomination from frozen global axes and existing panorama imagery, for subsequent new high-resolution imagery/audio/LiDAR field acquisition. Resumable driver `scripts/one_off/field_location_atlas_20261001.py` has selection, identity/evidence join, canonical/raw extraction and report stages. Input configuration and numerical selection are saved before retrieval. Internal atlas: `outputs_v2_vitl_sparse_atom_gram_20260925/field_location_atlas_20261001/index.html`, linked from the research synthesis. Counts and precision checks live in RESULTS, "Field-location evidence atlas". No final field-access/landscape-meaning verdict or matched experimental panel is claimed. Next: review flagged/uncertain candidates, verify feasible acquisition positions, and freeze the field shortlist and study design. Active Biel jobs were preserved; no axis/mask refit or public deployment.

> L3577 `### 2026-10-01: matched retained-token qualification completed` / L3579: CPU diagnostic: 512 source-stratified photographs, 28,900 retained cells, three frozen dictionaries; … No multilevel axes fitted. Receipt: `…/multilevel_design/retained_qualification/summary.json`; execution contract `v2/atom_retained_qualification_20261001.md`. Next: content/configuration pilot …

> L3582 `### 2026-10-01: content/configuration pilot authorized and launched` / L3584: User requested rapid execution with defensible confidence. The direct full-feature retained-token pilot ran through the memory gate on CPU; existing GPU work was preserved. Frozen partition: 290 train, 100 validation, 119 test, three buffer exclusions. No PCA bottleneck or hard spatial bins. Execution contract: `v2/content_configuration_pilot_20261001.md`; driver: `graph_pipeline/explanatory_axes/multilevel/pilot.py`. … This is not national axis certification.

The older "explanatory axes" entries are L246–248 (`### Within-region explanatory axes, 2026-09-25`, units `vitl-exterior-v1-conditional-axes-20260925` / `-names-20260925`, "Neither job is complete") and L1822 (09-24).

**Entry format to copy:** one paragraph at the top, a blank line after it, written as
`**YYYY-MM-DD[ HH:MM] <lane> — <STATE>:** <what>; units in backticks; output paths; log v2_data/logs/<name>.log; Next: …`.
States in use: `RUNNING`, `ARMED`, `LAUNCHED`, `BUILT`, `COMPLETE`, `DESIGN COMPLETE…; …NOT BUILT/FITTED`. Handoff L89 says: "CAMPAIGN_STATUS for live lane state".

## 5. `v2/DECISIONS.md`

The file is 2,307 lines and still growing; mtime 10-02 09:58:47, written by the Biel session.

**Format**
- Top section (L1–273) is newest first. Headings are `## YYYY-MM-DD: <title>` (the 10-01 Codex entries have no time) or `## YYYY-MM-DD HH:MM (clock read after receipt): <title> (user, /goal, verbatim)`.
- Bodies start with `User: "<quote>"` or a `>` blockquote. Claude's interpretation follows in a paragraph starting `*Reading (Claude):*`.
- L274 is `# v2 Decisions Register (consolidated 2026-09-02)`, followed by numbered sections. §10 Operations is at L1858; §11 Superseded is at L1883.
- Chronological entries appended at the bottom (L2092–2307) use `## 2026-09-29: …` or `### YYYY-MM-DD HH:MM — <title> (user, verbatim)`. L2248 is a paragraph with no heading.

**Full verbatim, 2026-10-01 multilevel / capture weighting / Codex–Claude / field / neighborhood (L1–64)**
> L1 `## 2026-10-01: Codex finishes the scientific design; Claude implements it`
> L3 User: "You need to finish designing this. Claude is just going to code it." Codex must resolve the scientific model, objective, inference, capacity/selection rules, evaluation, axis construction and language evidence before the handoff. This does not assign those choices to Claude or request another pilot in this turn. The completed assistant-authored specification is `multilevel_axis_model_design_20261001.md`; `multilevel_axis_build_handoff_20261001.md` is now its implementation prompt. The earlier design-first hold is satisfied by completing the specification, not by treating the pilot as the final model. No new fit or queue was launched while preparing it. Equal capture weighting remains the explicit user decision; the specification's regularization choices, numerical defaults and confirmation conventions are identified as design choices, not additional user rulings or measured results.
>
> L5 `## 2026-10-01: equal weight per recorded capture is the primary target`
> L7 User: "equal weight per recorded capture". This settles the explicit choice between capture-weighted and retained-token-frequency-weighted fitting. The primary objective averages retained cells within canonical views, views within a recorded parent capture, and then captures. Sources contribute according to their number of captures, not equally by provider. Full-corpus token-weighted coverage remains separately reported. Capture identity, duplicates and unsupported records must be accounted for; equal mass does not assert equal precision or independent captures. The exact normalization and its fitting/evaluation consequences are specified in `multilevel_axis_model_design_20261001.md` §3. This decision does not release the build/queue hold or adopt the remaining model proposals.
>
> L9 `## 2026-10-01: finish the scientific design before implementation handoff`
> L11 User: "We need to finish the design first." This corrects the assistant's premature move to build/queue instructions. Keep the completed pilot and working content checkpoint; do not treat them as a settled final architecture. The earlier handoff is on hold, and this task continues as scientific design, not implementation or queuing. Separate proposed recommendations from user decisions. The subsequently answered weighting clarification is recorded above; the design-first instruction remains in force.
>
> L13 `## 2026-10-01: prepare detailed build-and-queue instructions for Claude`
> L15 User: "Let's keep going with the design. I want to provide Claude with detailed instructions for building and queuing this analysis." Prepared `multilevel_axis_build_handoff_20261001.md` as the implementation and execution handoff for the selected content baseline, full token variation, separate configuration capacity, joint geographic recurrence, optional CLS, interpretation and dependent corpus products. This turn prepares the handoff; it does not launch a new fit, interrupt existing work or claim that the proposed production stages are implemented.
>
> L17 `## 2026-10-01: choose the working model and advance the multilevel design`
> L19–28 User: "which is better? I want to move on with the rest of the desing please." Proceed from the completed pilot instead of repeating qualification. The assistant's working choice is the better tested position-aware content model as the content baseline, with full sparse atoms and original locations retained. Its 64-factor checkpoint is starting capacity, not a scientific dimension count or a replacement for token-field geometry. The continued design adds configuration with separate capacity, geographic recurrence, conditional CLS, and measured interpretation. This record distinguishes the user's direction to advance from the assistant's implementation choice. The pilot does not establish semantic superiority of atom versus aligned-feature space. See `multilevel_axis_model_design_20261001.md`.
>
> L30 `## 2026-10-01: qualify atoms and critically review the joint-axis design`
> L32 User asks whether the existing atoms are sufficiently high quality for the proposed model and requests a deeper design review. Audit existing reconstruction, production encoding, seed correspondence, metric fidelity and interpretation evidence; revise the proposal where warranted. This is not a request to discard atoms, restart masks, retrain every dictionary or adopt a decoder-space replacement. The revised design and bounded diagnostic are recorded in `multilevel_axis_model_design_20261001.md` and `atom_readiness_review_20261001.md`; proposed changes remain unfit.
>
> L34 `## 2026-10-01: research precedents and design the joint multilevel axis model`
> L36 User: "Lets do this. First find precedents (recent is usually better for tooling and ML approaches) and design how you think we should develop this model to get to very good results." This authorizes precedent research and a concrete development design for the patch/atom, scene and geographic-neighborhood instrument. The proposed architecture, staged comparisons and evaluation contract are in `multilevel_axis_model_design_20261001.md`; they are designed, not fitted or empirically accepted. No new numerical weights, semantic dimension count or replacement geometry are adopted by this record. Preserve other campaigns and the current baseline.
>
> L38 `## 2026-10-01: axis derivation must account for all levels of detail`
> L40 User clarifies the question: "whether there is a way to properly weigh every level of detail when deriving the axes—one that includes patches, atoms, scenes, and geographic neighborhoods." The target is a principled joint multilevel instrument, not unrelated analyses or arbitrary equal weights. Atoms are patch coordinates, patches form spatially arranged scenes, and neighborhood observations overlap. No particular multilevel model or numerical weights have been adopted.
>
> L42 `## 2026-10-01: assess scene embeddings alongside atoms and neighborhoods`
> L44 User asks whether full-image CLS or aggregate retained-patch embeddings can enter axis derivation with geographic-neighborhood evidence, noting that existing CLS was extracted before masking. Evaluate complementary roles and confound/comparability tests. This does not adopt fusion weights, authorize treating raw CLS as exterior-only evidence, or replace the retained sparse atom-token field.
>
> L46 `## 2026-10-01: joint-axis structure as a research workstream; re-examine axis derivation`
> L48 User: "This seems like a really important piece of analysis to do comprehensively. Like it might go very far in narrowing down concepts and the visual structure of switzerland." Subsequently: "while your at it please re-examine how we derived axes in the first place. can it be refined and improved?" Treat neighborhood/cross-axis relations as a route to research characterization and concept convergence beyond field nomination. Audit the derivation and identify defensible improvements. This does not adopt new axis counts, rotations, provider weights or geographic boundaries, and does not authorize describing proposed refits as completed. The full sparse token field and native variance reference remain authoritative.
>
> L50 `## 2026-10-01: neighborhood evidence must drive reselection and cross-axis location discovery`
> L52 User clarifies that adding neighborhood evidence to the existing photographs was insufficient: reselect images based on neighborhood analysis. Also identify neighborhoods where axes share or oppose extremes, or one axis is intermediate while another is extreme, to converge on field candidates. Search beyond the original 480 nominees. Preserve that release as a baseline. The current implementation's radii, occupancy/support cutoffs, density bandwidth and display quotas are declared exploratory settings, not user-adopted scientific boundaries.
>
> L54 `## 2026-10-01: develop a defensible location and panorama selection method for the human study`
> L56 User: "Ok, I want to work on coming up with a principled, rigorous, and defensible method for selecting locations and panoramic images based on the data that we have."
> L58 Context supplied by the user: axis contrasts will support an immersive audiovisual study of physiological and affective responses, using EEG and Aria Gen 2 glasses. The present task is selection-method development from existing research outputs. No specific axis count, pole quantile, site spacing, sample size, optimization weight or final stimulus list has been adopted. Proposed methodology is recorded in FUTURE_WORK; it is not a registered or implemented sampler, and human validation remains not_run. This is separate from the ongoing Biel representation engineering lane.
> L60 **Subsequent clarification, same date:** "I will not be using the panoramas directly for the study, but will be going out to the field to recapture them at high-resolution, along with audio samples and a lidar survey for downstream analysis. focusing on isolating locations through existing panoramic images is the task at hand." Existing panoramic imagery supplies evidence for selecting locations and viewpoints. The field campaign will produce the study imagery, audio and LiDAR. Archival stimulus/display eligibility is not the present selection objective. Preserve exact links from historical evidence to proposed acquisition positions; score new imagery after acquisition rather than transferring historical scores automatically. The study's field LiDAR acquisition is distinct from restarting the deferred national LiDAR modelling lane.
> L62 **Execution authorized, same date:** "do that and extract as many panoramic images from the existing dataset as necessary." Build the location-evidence atlas and extract the associated existing imagery. The first review edition's axis batch, band ranges and number of nominees are explicit configurable implementation choices, not user-adopted scientific thresholds or the final human-study sample. Do not silently replace selected cases for appearance or unavailable imagery.
> L64 **Comparison and place support, same date:** User requests low, middle and high side by side in independently scrolling columns, and proposes prioritizing locations where nearby observations corroborate the axis position. Do not equate a single extreme photograph with an extreme place, or raw capture density with independent evidence. No neighborhood radius or ranking formula has been adopted.

**Full verbatim, 10-01/10-02 rulings on GPU, cards and disks (bottom section)**
> L2230 `### 2026-10-01 13:19 — arm D launch on both cards (user: "go")` … L2236–2237 Ruling: **go**. Launched through the gated queue as a self-sequencing chain; arm C keeps card 0 beside arm D's main run and never shares card 1 with arm D.

> L2239 `### 2026-10-01 15:11 — External_1 (1 TB NVMe) joins the store …` L2241–2245 Measured 15:14: exFAT, USB 10 Gb/s, 939 MB/s write / 1.1 GB/s read, 883 GB free, the user's own files present (48 GB recycle bin, photos, a document; untouched). Use: the aligned int8 token store of the new Biel imagery (the contract §7 placement decision: 456 GB without Bing, 627 GB with Bing, both fit) and later native-token datasets, under `External_1/landscape_signatures/`; large shard files only (exFAT: no symlinks, no directory above ~10,000 files), receipts on ext4. DISK_3 (39 GB free) keeps the matched-set stores it already holds.

> L2248 2026-10-01: User authorized proceeding with the revised multilevel-axis design and the matched retained-token qualification milestone. Existing masks remain fixed; execution does not authorize arbitrary axis counts or replacing full token locations with bins.

> L2251 `### 2026-10-01: content/configuration pilot authorized and launched` / L2253 User requested rapid execution with defensible confidence. The direct full-feature retained-token pilot is running through the memory gate on CPU; GPUs remain occupied by existing work. …

> L2255 `### 2026-10-01 21:25 — arm C moves to card 0 after arm D's main run (user: "Yes, rewire the waiter is like it sooner")` … L2259–2260 Ruling: rewire. Done 21:25 (`biel-armC6`, waits for arm D's MAIN_RC = 0, runs arm C on card 0; arm D's post-main stages run on CPU beside it; the hold-outs keep card 1).

> L2262 `### 2026-10-02 09:55 — review "What I would fix before scaling"`. L2264–2293 hold the five fixes: content target bug, loss weights, convergence, boundary/recurrence probes, provider input. L2294–2298 "Use the existing 30,000-image dataset for a short, registered sequence: corrected supervision and convergence first; then one content-preservation modification; then repeat the decisive comparison across encoder seeds. Keep B as the economical comparator and D as the native-resolution baseline. …"
> L2300 **Reading and verification (09:58).** Taken as the working directive for the pilot, as the six-item list of 2026-10-01 10:49 was. … L2305–2307 Sequence registered as Addendum 4 of the experiment-2 registration before any receipt. The full-collection production stages stay unlaunched (boundary of 2026-09-30 16:30); its eligibility, identity and storage checks continue.

**Other 09-29 → 10-01 rulings** (heading and line range given; operative sentence quoted where useful; the full text is at those lines):
- L66–78, Goal 11 (09-30 17:21).
- L80–87, 09-30 18:31: process new Biel images exactly like the rest of v2.
- L89–130, 09-30 16:30 corrections. Launch boundary at L129–130: "no 33×33 production extraction or atom training until the corrected evidence, acquisition snapshot, resource estimates and exact launch configuration are presented".
- L132–140, 09-30 "expand Biel imagery before its full-resolution local pilot (latest ruling)".
- L142–155, Goal 10.
- L157–172, 09-30 00:49. L166–167: "Authorised: design revisions, implementation planning, bounded engineering tests on existing outputs. Not authorised: training, extraction, harvest, website."
- L174–196, 09-29 ~19:10. L187: scoped extraction root "on the root disk (the only ext4 volume with room; exFAT drives are excluded for >10 k files, F27)".
- 09-29 display and site rulings: L198, L202, L206, L210, L214, L218.
- L222–231, 09-29 decisive downstream test.
- L1885–1887, superseded "Biel full 33×33 before image expansion".
- L2092 and L2095, 09-29 borderless regions and site entrance.
- L2099–2107, Apple 2021 only.
- L2109–2135, Goal 12.
- L2137–2157, Goal 13.
- L2159–2198, 09-30 23:37 engineering directive. L2177: "Keep stages resumable and dependency-bound, use the required environments and memory-gated queue…"; L2194: "Preserve running jobs."
- L2200–2211, the six-item directive of 10-01 10:49.
- L2213–2228, 10-01 13:07, Bing cut rule.

**Earlier keyword hits**
- L497, in the 2026-09-27 17:11 ruling that starts at L478: "Distinguish capture-weighted from area-weighted results where support allows."
- L808: "ChatGPT (Codex Desktop) stopped at 22:32 on its usage limit".
- "implementation to Claude" does not appear verbatim anywhere.

## 6. RESULTS.md and FUTURE_WORK.md

**RESULTS.md** (3,960 lines, mtime 10-01 23:52)
- L1 `## 2026-10-01: bounded atom-encoder and metric diagnostic (exploratory)`. L7 links "[atom readiness review](atom_readiness_review_20261001.md)"; receipt `…/multilevel_design/atom_spotcheck/`.
- L9 `## 2026-10-01: continuous neighborhood relations and axis-derivation audit`: "1,157,925 supported panorama centers"; d6/d8 r −0.9180 … −0.9337.
- L17 `## 2026-10-01: neighborhood-driven reselection and cross-axis intersections`: 473 nominations, 849 of 1,080 combinations, 917 parents. L25 is the deliverable, `…/field_location_neighborhood_atlas_20261001/index.html`.
- L27 `## 2026-10-01: observed neighborhood support for field nominees`: 7,302,900 views vs 480 candidates; 1,857,195 matches.
- L33 `### 2026-10-01 — Field-location evidence atlas: completed extraction, exploratory nominations`. Provenance at L41.
- L3770–3775 on readiness: "The 2026-10-01 [readiness review](atom_readiness_review_20261001.md) establishes this scope from the evaluator and encoder."
- L3947 `### 2026-10-01: matched retained-token qualification completed`.
- L3952 `### 2026-10-01: direct full-feature content/configuration pilot completed`.
  - L3956: at rank 16, configuration reduced held-out atom-space error 0.545909 → 0.521013.
  - L3958: "The stronger content-only control changes the architectural conclusion" (content-64 error 0.501153).
  - L3960: "Decision: atoms are a reproducible candidate substrate; … this pilot does not justify adopting its configuration architecture."

**Standalone documents:**
- `v2/atom_readiness_review_20261001.md` (10-01 17:42)
- `v2/atom_retained_qualification_20261001.md`
- `v2/content_configuration_pilot_20261001.md`
- `v2/field_location_neighborhood_selection_20261001.md`

**FUTURE_WORK.md** (492 lines, mtime 10-01 17:27)
- L7 `## 2026-10-01: remaining field-study selection work`. L11: "Neighborhood-driven reselection, density-weight sensitivities and cross-axis intersection discovery are now implemented … Still needed: capture-sequence/date dependence assessment, photographic review …". Continues through L13–15.
- L17 `## 2026-09-30: Biel acquisition, full 33×33 pilot and local tool` (L19–29).
- **Not found:** any FUTURE_WORK section on the content/configuration pilot or the atom readiness review. Also not found: the "refinement experiments" that CAMPAIGN_STATUS L5 says are recorded there.

## 7. Disk and memory headroom

| mount | device / filesystem | size | free | use |
|---|---|---|---|---|
| `/` and `/home` (same device) | `/dev/nvme0n1p2`, ext4 | 3.6T | **105G** | 98% |
| DISK_1 | `/dev/nvme1n1p1`, NTFS | 1.9T | **122G** | 94% |
| DISK_2 | `/dev/nvme3n1p1`, ext4 | 1.9T | **84G** | 96% |
| EXTERNAL_4 | `/dev/sdc1`, ext4 | 1.8T | **49G** | 98% |
| DISK_3 | `/dev/sda1`, exFAT | 466G | **23G** | 96% |
| External_1 | `/dev/sdf2`, exFAT | 932G | 885G | 6% |
| Data_1 | exFAT | 1.9T | 755G | 60% |
| EXTERNAL_3 | exFAT | 932G | 352G | 63% |
| Data_2 | exFAT | 932G | **0** | 100% |

- DISK_3 holds the Biel matched-set stores in `/media/jubooz/DISK_3/biel_native33`. It had 39G free on 10-01 15:11.
- External_1 is assigned to the Biel new-imagery token store (DECISIONS L2243).
- Placement rules: DECISIONS L1871 (standing disk layout), L187 (only ext4 for directories with more than 10k files) and L2244 ("exFAT: no symlinks, … receipts on ext4").

**Where the 20260925 atom generation lives**
- `graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925` is a **real directory**, not a symlink (`drwx------ 25`, mtime Oct 1 16:32). `readlink -f` returns the same path, and it sits on `/`.
- The recent 10-01 outputs are on `/`: `field_location_atlas_20261001` is 706M and `field_location_neighborhood_atlas_20261001` is 4.8G (it contains `multilevel_design/`).
- Symlinks inside it:
  - `local_axes` → `/media/jubooz/EXTERNAL_4/v2_local_axes_20260927`
  - `spatial_regions_adaptive/store` → `/media/jubooz/DISK_3/v2_spatial_regions_adaptive_store_20260927`
  - `spatial_regions_r1024/fields` → `/media/jubooz/DISK_3/v2_spatial_regions_r1024_store_20260926`
  - `spatial_regions/fields` → `/media/jubooz/DISK_3/v2_spatial_regions_256_store_20260927`
  - `campaign_findings_20260927/scene_graph_gallery` → `../../outputs_v2_vitl/…/mapped_directional_galleries_U4E8_20260928`
- `graph_pipeline/outputs_v2_vitl` (the place-model outputs) is also a real directory on `/`.
- The multilevel warm start is `…/multilevel_design/continuation/working_baseline.json`. It points to checkpoint `content_configuration_pilot/confidence/production_sparse_atoms_content_r64.npz`, sha256 `e0169467…c3d6`.
