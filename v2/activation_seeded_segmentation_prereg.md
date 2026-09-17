# Activation-seeded segmentation of element atoms (pre-registration, DESIGNED — not built, not launched)

REGISTERED 2026-09-17 10:40 (pipeline session). User rulings 2026-09-17: "can't the activation degree be used to
target a segmentation or yolo run or something to help anchor the language/patch/element atlas analysis?";
"Activation to seed segmentation is what I want, but it should not be the strongest activation only, but all of the
meaningful activations. We should sequence this after the dictionaries converge and the caption lanes close."

## 1. Why

The element atoms of the region dictionary fire on an 8 × 8 lattice; the crops captioned for source 3 are fixed
194-pixel squares around single lattice regions. Squares carry context (a tunnel portal's square is mostly hillside
and sky), which is where the noisiest source-2 names come from. Seeding a class-agnostic segmenter at the places an
atom fires yields object-shaped masks: words then attach to the object, the atom gains a shape and size record, and
the crop-caption precision measurement becomes strict. The seed is a location, never a word, so the no-prompts rule is
untouched. A detector with a fixed label list (closed-vocabulary YOLO) is NOT part of this design: a hand-made label
set would be a prompt in the naming stack.

## 2. Sequencing (binding)

Runs only after (1) both dictionaries carry their COOLED markers (`v2/sae_fit_to_convergence_prereg.md`, Amendment 1)
and (2) the source-3 caption lanes on the registered square crops have closed (`TARGETED_CAPTIONS_DONE.marker` in the
crop store) and their statistic and the name-precision measurement (`s37d`) have run. The square-crop captions are the
registered baseline; the segment captions are a second pass compared against it, not a replacement launched instead.

## 3. What is seeded ("all of the meaningful activations")

- **Frames:** the converged region dictionary's fit-sample codes (200,000 frames × 64 regions) for the selection, and
  the corpus codes for the national statistics.
- **Meaningful activation:** for atom a, a region is meaningful when its coefficient for a is at least the atom's own
  bar τ_a = the median coefficient of a over the regions where it fires at all (the sparse code already keeps only the
  64 strongest atoms per region; τ_a removes the weak tail within that). The bar is measured, per atom, never chosen.
- **Components:** within a frame, the meaningful regions of atom a are grouped by 8-connectivity on the lattice; every
  component is seeded, not only the strongest. A component's seed = its bounding box in pixels of the 518-pixel square
  plus a positive point at its activation-weighted centroid.
- **Segmenter:** SAM 2 (class-agnostic; box + point prompts; no text). One mask per (frame, atom, component); the
  mask is kept if its IoU with the component's lattice footprint is ≥ 0.2 (it must contain what fired) and its area is
  between one lattice region and three quarters of the frame.
- **Selection for captioning:** per atom, up to 100 components across ≥ 50 capture sequences (the source-3 cap rules,
  applied to components instead of regions), plus 5,000 control components seeded at random regions of random frames.

## 4. Outputs and measurements

- `v2_data/caption_campaign/targeted/region_segments/`: masked crops (tight bounding box, 16-pixel pad, background
  greyed), `masks/` (run-length encoded), `sample.parquet` (frame, atom, component id, bbox, area, IoU with lattice,
  n regions, capture sequence), the usual store contract for the caption lanes.
- Per atom: shape record (area, aspect, elongation, position distribution) over its components — the first geometric
  description of an element beyond "where it fires".
- Captions on the masked crops → the source-3 statistic (`s37c_region_crop_terms.py`, unchanged) and the precision
  measurement (`s37d`), reported beside the square-crop numbers. The registered comparison: name precision on
  segment crops vs square crops for the same atoms; the two-witness rule is applied on whichever crop set yields it.
- Corpus-wide (later, optional): per-atom mask statistics over the full corpus codes for the atlas element layer.

## 5. Cost (to be measured on a 2,000-crop pilot before the full pass)

SAM 2 on ≈ 210,000 component seeds: of the order of hours on one card. Captioning the masked crops: the same two
families and rate as the square crops (≈ 2 days on both cards). Storage: masks ≈ 1–2 GB, crops ≈ 3 GB, on DISK_1.

## 6. What this does not claim

A mask is a region proposal, not a class; an element remains what the captions and the text-aligned ranking say,
reproducibly. Atoms whose meaningful activations never form a compact component (sky, road surface, distant relief)
will yield large or rejected masks and stay described by their square crops; that outcome is reported, not corrected.
