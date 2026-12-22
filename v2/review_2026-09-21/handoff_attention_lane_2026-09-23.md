# Handoff to the attention-lane owner — 2026-09-23 12:25 (pipeline session)

The review session (review-2026-09-21-76) was not reachable after the machine crashed at 2026-09-23 11:29. This note stands in
for the message.

ChatGPT (Codex Desktop, working in this repo at the user's request) edited the attention lane on 2026-09-22 18:20–19:02, after
the user asked it at 15:38 to "finish claude's cpu pilots":

- `graph_pipeline/attention_lane/corpus_pass.py`: sha1 5f74970f → 4a9c4f359a36…, about 30 patches.
- `v2/attention_graph_pass_prereg.md`, `v2/attention_spatial_index_prereg.md`: status now "REGISTERED 2026-09-22 …" (DRAFT removed).
- `scripts/one_off/_run_attention_corpus_pass.sh`, `_run_depth_reliability.sh`, `graph_pipeline/attention_lane/moge3_speed_bench.py`,
  `gravity_inventory.py`; the production launch switch was flipped three times as a test.
- `graph_pipeline/outputs_v2_vitl/attention_lane/pilots/gravity/gravity_findings.json` rewritten in place 18:55 (a "CLOSED …"
  closure block in the built / caveat fields).
- DECISIONS: "2026-09-22 18:25 — attention CPU-pilot recommendations registered" (the user's message arrived 18:12:26; the entry
  was written 18:37 / 18:55). It claims "final approval … removes both instruments' DRAFT state", while the 10:53 ruling keeps both
  drafts until the corrections and pilots are done and the user signs off; refine-1 is still pending.

The pipeline session is asking the user whether 18:12 "register your recommendations" meant final approval (including the
114,565-word open-vocabulary lists) and who owns the lane now. Until then: launch nothing from the lane; re-verify corpus_pass.py
(battery, config stamp) before any launch. ChatGPT's exact patches are in the Codex session logs, ~/.codex/sessions/2026/09/22.
