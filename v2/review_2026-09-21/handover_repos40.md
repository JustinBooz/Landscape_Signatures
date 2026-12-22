# Handover from the repos-40 session, 2026-09-21 (preserved after the reboot wiped /tmp)

The repos-40 session drove the campaign from 2026-09-20 ~13:05 to 2026-09-21 ~10:10 while the pipeline session was
down, then handed back at the user's instruction. Its scratchpad lived under /tmp and was **wiped by the 11:17 reboot**;
its repository writes for the items below had been **refused by its permission classifier**, so none of them reached the
repo. This file preserves what survives. Nothing here is registered, adopted or applied.

## Surviving primary material
- Workflow journals (per-agent results, survive under ~/.claude):
  - `/home/jubooz/.claude/projects/-home-jubooz-Repos/a7f72c27-ba48-4483-866b-fa8adface398/subagents/workflows/wf_7c4af73f-e34/journal.jsonl` — the 39-agent diagnosis of the naming and geography nulls.
  - `/home/jubooz/.claude/projects/-home-jubooz-Repos/a7f72c27-ba48-4483-866b-fa8adface398/subagents/workflows/wf_e12ef446-839/journal.jsonl` and `/home/jubooz/.claude/projects/-home-jubooz-Repos/a7f72c27-ba48-4483-866b-fa8adface398/subagents/workflows/wf_f34b541f-d80/journal.jsonl` — the Amendment 4 (s37e) design and its adversarial testing.
  - `/home/jubooz/.claude/projects/-home-jubooz-Repos/a7f72c27-ba48-4483-866b-fa8adface398/subagents/workflows/wf_38f919d7-b16`, `wf_b3392cb1-e56`, `wf_e36df60a-6b6`, `wf_f2ea3cab-048` — related smaller runs.
- `scripts/one_off/specificity_v2_recovered.py` — the pseudo-atom specificity measurement, recovered from the session
  transcript. Its output JSON was not recoverable; the numbers below are as reported.
- **Lost:** the four AMENDMENT_4_*.md files and specificity_v2.json. Their content can be reconstructed from the journals.

## As reported by repos-40 on 2026-09-21 (its words, condensed; not re-verified here)
1. **Amendment 4 (designed, adversarially tested, NOT registered; its write was refused).** s37e: cross-fitted held-out
   name-versus-decoy AUC, folds disjoint in place (5 km block) as well as capture, bar set by the size- and
   cluster-matched RANDOM DICTIONARY rather than a permutation null, seven degeneracy gates, expected certified count
   registered in advance as possibly zero.
2. **Specificity (specificity_v2):** real atoms vs pseudo-atoms built from real region tokens, magnitude normalised,
   k matched to n_regions. Bar (95th pct pseudo) 5.567; **3,027 of 32,768 real atoms pass**; by matryoshka shell
   38.1 / 24.0 / 4.4 / 0.7 %; by evidence band 21.3 % at 800–2,000 regions against 0.8 % at 200–399. Reading: the
   first two shells are genuinely nameable, the second half of the dictionary is at or below chance. (A column-
   permutation re-rank, specificity_rerank, is SUPERSEDED as mis-specified and must not be quoted.)
3. **39-agent diagnosis, load-bearing findings:** the channel-A prior A0 = 1000 against a median ON-set of 255 frames
   forces negative scores on every common term; vocabulary pollution (json 35,938 frames, label 36,681); the s52
   Jaccard >= 0.5 bar is unreachable for a 33-cell patch inside a 3,291-cell region; the coordinates baseline is the
   label-generating function resampled at a 5 km hold-out, where nearest-cell copying scores 0.742; fd_region is both
   circular and a residue, with lineage 0 supplying 40.2 % of its memberships.
4. **Compliance:** the 2026-09-20 07:03 s37b re-run wrote a fresh marker and a count against F20's withdrawn bar
   (now recorded as audit F26; call sites disabled).
5. **Document edits prepared, not applied** (same refusal): a CAMPAIGN_STATUS lane map with ten dated 09-20 bullets and
   a README "Where we are" block. Their text was in a /tmp task output and is lost; the facts are in the audit (F23–F25).
