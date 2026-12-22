
## F49 — the arm C and arm D drivers dropped the matched-exposure refit flag (found 2026-10-02 01:05)

**What was wrong.** The arm A and arm B drivers passed `--refit-heads`; the arm D drivers written on 2026-10-01 (`_run_armD.sh`,
`_run_armD_main.sh`, `_run_armD_holdouts.sh`) and the arm C driver (`_run_armC.sh`) did not. Arm D's main run and both hold-outs
completed without the matched-exposure head refits (registration §2 "matched budget", F44), which are the per-grid transfer
measure and the source of the contrast table's refit-margin rows; arm C's run would have done the same.

**What changed.** A post-hoc `--refit-only` stage re-fits the heads of every saved condition on a finished run (main and
hold-outs) under the evaluation masks and writes the same artifacts the in-line stage writes; it runs on arm D after the
expansion-row extraction releases card 1, and on arm C after its chain; the four-arm contrast is rerun after both. Lesson: a new
driver is diffed against the driver of the run it is meant to match before launch (flags, not only paths).
