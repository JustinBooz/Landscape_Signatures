> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# v2 staging plan — attributing each lever (fixes O1; rewritten 2026-07-15 per audit V2-03 + decisions D6/D8/D14)

**The problem (O1):** v2 bundles several simultaneous changes — (a) distortion fix, (b) FOV
standardization, (c) re-download vintage, (d) bing drop, (e) ~6.84M expansion. Unstaged, a moved
finding is unattributable, and (b) plausibly biases toward the continuum conclusion.

**The fix: two paired A/Bs + a three-milestone ladder, each scored with the registered instruments
(`PREREGISTRATION.md`), all gates evaluated at M1.** The 2026-07-14 draft's ladder was infeasible
(no FOV switch, Apple A2 arm geometrically unreachable, second download generation unbudgeted —
audit V2-03); this design replaces it with attribution arms that are actually executable.

## The two paired A/Bs (cheapest, cleanest — run at M1)

**Arm 1 — distortion (Apple, vintage + FOV-source held):**
- **A0** = the existing v1 apple embeddings (stored distorted raw-face crops — already on disk).
- **A1** = corrected apple crops (level rectilinear render at the coverage-capped FOV — **measured
  mean 45.41°, median 38.95°, range 38.95–66.50° on n=4,249 live crops; NOT the "~58–66°" formerly
  registered, which holds for only 8.17% of them** — `qc/v2_corrected_geometry.md` §5, amendment #8),
  re-extracted.
- Same panos, same pixels source, no re-download → **A0→A1 isolates geometry correction** (level +
  rectilinear), paired per image. Note: A1 changes geometry *and* effective framing relative to the
  raw face — this is inherent to correcting (a raw face has no rectilinear FOV); the arm attributes
  the *fix as a whole* with vintage and provider held fixed, which is what O1 requires.

**Arm 2 — FOV (google + mapillary_pano, everything else held):**
- `reproject_fix.py` emits **fov90 crops only** (fov72/dual-FOV retired by user decision — Arm 2 dropped). [historical: it once emitted fov90+fov72 from the SAME
  downloaded equirect** in one pass (D8). Same pano, same pixels, same vintage, same correction —
  **fov90→fov72 isolates the FOV-standardization lever exactly** (cleaner than any apple arm).
- The fov90 variant crops are transient but retained **until the G3-M2 / production-framing
  verdict** (PREREGISTRATION G3): if a fov72-induced artifact triggers the adopt-fov90 action, the
  crops must still exist. Only after that verdict are they deleted (D14).

## Milestone ladder (all scored on the 7B backbone; AIM-7B + vjepa2 extract once, on the final
framing)

| M | Corpus | Isolates | 7B extraction |
|---|---|---|--:|
| **M0** | v1 as-is — baselines recomputed at the M1 footprint (bing rows excluded, marginal renormalized) + the o2b spatial null + o3b ID baselines | reference | none |
| **M1** | corrected core @ **fov90** (google/pano) + apple corrected + mapillary_sequence **re-extracted** (D6); v1 footprint, no bing, no expansion. **ALL GATES SCORE HERE** (D1) | **distortion fix** (bundled with the small bing-drop + attrition composition delta, reported) | ~7.0M ≈ 6.7 d |
| ~~M2~~ | **REMOVED — fov72 deleted; fov90 is the sole FOV, FOV-standardization lever dropped** | **FOV standardization** (the O1-flagged lever) | +3.5M ≈ 3.4 d |
| **M3** | + the **6.62M** pano- AND fisheye-gated Mapillary expansion (D7; exact `is_pano` recount 345,356 → flat pool 6,832,545, minus 3.15% fisheye) — merged **only after the M1 gates are scored** | sampling/composition change (reported vs composition-matched expectations, never gated on absolute thresholds) | +6.62M ≈ **5.15 d** |

**Budget — all figures now MEASURED (2026-07-15), not estimated.** Two levers landed after the
first ladder draft: `torch.compile` on the 7B (**12.20 → 14.87 img/s, +22%**, and *lower* VRAM
30.2→22.5 GB, equivalence cos 0.999879 — `--compile`, opt-in, defaults byte-identical) and AIM's
**stop-at-block-19 early exit** (the registered readout pools blocks 14–19, so blocks 20–32 are dead
compute: **104.9 img/s → 1.52 GPU-days** vs 2.41 running all 32).

| stage | measured | GPU-days @ scale |
|---|---|--:|
| 7B ladder (M1 7.0M + M2 3.5M + M3 6.62M ≈ 17.1M), compiled | 14.87 img/s | **≈ 13.3** |
| AIM-7B @224, stop-at-19, 13.8M | 104.9 img/s | **≈ 1.5** |
| V-JEPA2, 13.8M (compile NOT yet validated against its fp32+autocast RoPE path) | ~13.4 ms/img | **≈ 2.1–2.6** |

**Ladder total ≈ 17–18 GPU-days** (plan 18–21 with margin) — down from the 22–25 of D14 and the 23
of the first AIM draft. **The swap is cheaper than what it replaces:** AIM ≈ 1.5 GPU-days vs
vith16plus's ≈ 2.5 eager, so D17 *saves* ~1 GPU-day; the earlier "+1.5 days" figure is withdrawn.
The old "~1.5–2× headroom via larger batch + torch.compile" premise is **false and withdrawn**:
measured headroom is **1.22× (compile only)**; larger batch buys **exactly nothing** once compiled
(14.87/14.82/14.80/14.83 img/s at 96/128/160/192) and OOMs eager ≥128. **Fusion (decode-once →
3 backbones) is REJECTED by measurement:** three sequential forwards cost what three passes cost, and
decode was never the bottleneck at v2's 518² crops (~292 img/s/core vs a ~10 img/s GPU appetite).
Per-milestone clustering/rigor passes are CPU + moderate GPU at v1-known scales (M1/M2 ≈ 7M rows);
the 13.8M M3 scale is budgeted separately (PROGRAM_SPEC §4).

Report at each step: the registered primary scalar (provider-locking at the milestone's own
marginal), AMI(community, source) vs its registered baseline, the continuum stats (s07g-V2 +
full-data H0, full + scene-deduped variants), and AMI(M_k, M_{k−1}) as a descriptive
partition-movement measure.

## Pragmatic minimum (if compute must shrink)

The two load-bearing controls are **Arm 1 + Arm 2** (both cheap: Arm 1 needs only the apple
re-extraction, Arm 2 only the dual-FOV 7B pass) and **M1 gate scoring before the expansion merge**.
M2 as a full clustering milestone can collapse to "Arm 2 + the G3 FOV check" if needed; M3's
composition report is not load-bearing for the crop-fix verdict.

## Why this is worth the extra passes

O2 found v1's interpretation 85% provider-locked, against a spatially-matched chance rate of ~2%
(`o2b_spatial_null.md`) — the crop fix is expected to move the finding a lot. Without the arms and
the M1-gated sequencing we could not tell genuine de-confounding from FOV-induced smoothing or from
composition drift. With them — plus the recalibrated gates, the confirmatory holdout, and the
amendment log — v2 can genuinely falsify itself.
