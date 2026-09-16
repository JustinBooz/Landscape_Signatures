# Sparse dictionaries fitted to convergence — scene (CLS) and region dictionaries (pre-registration)

REGISTERED 2026-09-15 16:15 (pipeline session). User rulings 2026-09-15: 15:13 "gaining a few hundred elements and
refining existing ones is actually worth the trouble and will continue to be until improvement actually more or less
ceases"; 15:35 "why can't you just train the patch sae until it converges instead of deterministically laying out the
number of epochs?"; 16:20, on the sequencing audit, "yes, why in the world would you sink 10 more hours into uncertain
work? fix the sequencing now." Region dictionary: `v2/region_sae_prereg.md` Amendment 5 (this document restates it and
extends the rule to the scene dictionaries).

## 1. Why

Every sparse-dictionary fit in the campaign used a fixed epoch budget chosen in advance (scene dictionaries: 20 epochs
for seed 0, **5 epochs for the comparison seeds 1 and 2**; region dictionary: 2, then 20, then 40). The region-dictionary
budget curve (RESULTS §8b) showed that atom reproducibility across seeds rises monotonically with training and had not
plateaued at 40 epochs, and that the "seed-stable" counts are budget-dependent. The scene dictionaries — the substrate of
the 414 zone-specific atoms, the 1,060 lineage atoms, both targeted caption passes, the cross-model atom matches, the
DINO.txt atom names and the region profiles — were never curved, and their seed comparisons mix a 180,700-step fit with
45,000-step fits. Fixed budgets are replaced by a stopping rule.

## 2. Rule (both dictionaries)

- **Resume, never restart.** The trainer (`interrogation/sae_fitpath.fit_streaming`) uses a constant learning rate after a
  400-step warm-up, checkpoints parameters + optimizer + step + epoch, and seeds each epoch's data order by the epoch
  number, so a fit resumed from its checkpoint is identical to an uninterrupted one. Every seed continues from its own
  checkpoint under a new tag (`conv` for the region configs; `native4096conv` / `native1024conv` / `native1664conv`
  for the scene dictionaries); the registered fits stay on disk untouched until the converged chain completes.
- **Increments and stop.** Region dictionary: 10-epoch increments (14,580 steps), stop when held-out FVU (5-km block
  hold-out, unchanged) improved by less than **0.0005** over the last increment. Scene dictionaries:
  5-epoch increments (≈ 45,000 steps), the same 0.0005 rule. **No epoch cap** (user 2026-09-15 22:20: "I said until
  convergence"; the drivers carry a safety ceiling of 1,000 epochs that is not expected to bind). Seeds 1 and 2 of the scene dictionaries first
  catch up to seed 0's budget under the same increments; their comparison with seed 0 is made only at matched budget.
  Every increment's summary is kept as a curve point (`summary_e{E}.json`).
- **Reported at the converged point, never used to stop:** three-seed-stable atoms (certified matcher), co-firing
  consensus atoms, dead fraction, nuisance-suspect count.
- **Order.** Scene 7B first (GPU 0, next to the spatial pass), region primary in parallel (GPU 1); then ViT-L scene
  (the within-family match partner), then AIM and V-JEPA2 (the cross-family partners). No caption pass, atom pass,
  regional test, naming run or atlas assembly is launched on a dictionary that has not converged; the lineage-atom
  caption pass (molmo2 half, 240,819 frames) was stopped at 16:08 with its captions kept (resumable, frame-keyed).

## 3. What re-runs on the converged dictionaries (dated amendments, nothing annotated in place)

Region dictionary (`conv`): corpus codes, panel, link, consensus set, region terms (reg. 3), the ViT-L regional arm and
its naming, channel-B validation (source 2), the region-crop selection and captions (source 3).
Scene dictionary (7B `native4096conv`): full-corpus codes; zone-specific and lineage-specific atoms (s39 on zones and
FD lineages) and their capture badges; the targeted caption selections (frames already captioned are reused wherever a
converged atom's top frames overlap; only the missing frames are captioned); the DINO.txt atom pass; the region
profiles' enriched atoms; the cross-model matches once each partner dictionary has converged; the Element Atlas.

## 4. Cost

Region: ≈ 1.75 GPU h per 10-epoch increment per seed, then the chain (≈ 6 h re-score + 6 h link + 2 h reg. 3 + 10 h
CPU regional arm). Scene 7B: per-epoch cost measured at the first increment and recorded in RESULTS §8; seeds 1 and 2
need 15 epochs to reach seed 0's budget before their curve starts.

## Amendment 1 — patience and a learning-rate cooldown (2026-09-16 17:10, user "Sounds good. Do that.")

The first stopping rule fired on a single sub-threshold increment. Under a constant learning rate the held-out FVU
jitters at a floor set by the rate (7B seed 0 gains per 5 epochs: 0.0021, 0.0018, 0.0018, 0.0007, 0.0011, 0.0012,
0.0004), so one small gain is as likely a fluctuation as a floor. Amended rule, both dictionaries, all seeds:
(1) **patience 2** — a seed is converged when two consecutive increments each gain less than 0.0005; (2) **cooldown** —
after convergence, one increment (region 10 epochs, scene 5) at a third of the rate (3.33 × 10⁻⁴) and one at a tenth
(10⁻⁴); the cooled endpoint is the dictionary. The trainer re-reads the rate on resume, so the certified module is
untouched; `s36_region_sae.py fit` gained a `--lr` pass-through (recorded in each summary). Every seed that had stopped
under the first rule resumes from its checkpoint: region seeds 0/1 (single sub-threshold gain at e70) and 2 (at e80),
7B seed 0 (at e55). Superseded and deleted before the relaunch: the region conv corpus codes and chain outputs
scored at the constant-rate endpoint (267 GB), the 7B seed-0 codes encoded at e55. Every reported number of a converged
dictionary is measured at the cooled endpoint; the constant-rate curve points stay as the curve.

