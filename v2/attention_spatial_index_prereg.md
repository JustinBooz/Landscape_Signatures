# Attention graph: registered spatial index

**REGISTERED 2026-09-22; semantic-coverage amendment 2026-09-24; not launched**

Written 2026-09-21 and registered 2026-09-22 after the CPU design pilots. The CPU amendment is implemented in code
sha1 `73a266807c9e452dd517711bebcf2175b1afdea1`, config sha1
`4a363690dc8b745fce000f88f120a264920023e2`, and passes 80 of 80 CPU battery gates. The 09-24 amendment makes
DINO.txt depths 1/2/3 corpus-wide; it does not change this spatial measurement.

**Lane.** The attention lane: the frozen DINOv3 ViT-L backbone's own attention, separate from the SAE atoms, with SAM
removed. This is the photo's own in-scene index, not the LiDAR spatial leg set aside at 21:31.

**Rulings,** all in [`DECISIONS.md`](DECISIONS.md) §1, 2026-09-21:
- 17:51 ("remove sam");
- 18:52 (this spatial framing, "mostly right");
- 18:58 (write-up and reliability test);
- 19:05 / 19:09 (MoGe-3, not MoGe-2);
- 19:24 (MoGe-3 the only depth model);
- 19:35 (the same settings for the external check);
- 20:46 (MoGe-3 corpus setting adopted);
- 20:51 (×1.25 band confirmed);
- 21:37 (metric depth under measured error; the 33 × 33 grid kept);
- 21:42 (metric distance tiers; FOV from Mapillary lens estimates);
- 23:13 (3d) (surface orientation against gravity).
- 2026-09-22 10:53 and the current registration (recorded gravity where known; refine 1; log-depth dispersion;
  fragmentation and layer/granularity pilots).

**One depth model: MoGe-3 ViT-L** (Kong et al. 2026, arXiv:2607.17967; 370 M parameters, MIT licence).

**The registered whole-pass contract** is summarised at the top of the companion instrument
[`attention_graph_pass_prereg.md`](attention_graph_pass_prereg.md). Older line-number citations are historical anchors.

**Registered state.**
- **MoGe-3 corpus target: 1,369 tokens, one refinement step (refine_steps 1), fp16.** The earlier refine-0 result is
  historical. The DIODE accuracy profile and runtime measurement at `t1369_r1` remain a hard pre-launch gate; the
  campaign driver defaults to that variant and the corpus driver refuses until the result is pinned.
- **The ×1.25 band (24 to 37.5 m) around the 30 m near/far boundary: CONFIRMED by the user at 20:51.**
- **Metric depth under measured error (21:37, principle; 21:42, tiers APPROVED).** Each node keeps its MoGe-3 distance in
  metres with a tier from the DIODE error profile (§5b).
- **MoGe-3's 33 × 33 depth + normal grid is kept (21:37).** Thresholds can change later without re-running MoGe-3.
- **FOV for Mapillary sequence and expansion frames** comes from each frame's own lens estimate (21:42; §3).
- **Surface orientation is measured against gravity:** recorded rig pitch/roll where it is in hand (Apple
  `resolve=metadata`; both held-out-tar folds recover the pinned face map), otherwise MoGe-3's estimate when reliable,
  then flagged camera axes (23:13 (3d), corrected 09-22; §3b).
- **CPU-pilot storage amendment:** retain layers 6/12/18/24 and depth 3 / eight parts; derive fragmentation geometry
  from labels; store log-depth MAD/IQR and part-attention head dispersion; add neither depth-4/16-part nor PQ insurance.
- **Nodes and edges are defined and built.** The single-read corpus pass that computes this index is in
  [`attention_graph_pass_prereg.md`](attention_graph_pass_prereg.md): CPU amendment built and registered, battery 80 of
  80; refine-1 and recorded-gravity real/GPU smokes still pending before launch.

## 1. Purpose

Give every node and edge of the backbone's attention graph a place in the scene: where it sits in the view, near or far,
what hides what, which way its surface faces, and how far away it is in metres where that is measured well enough.

**Signs and bands carry the index.** A depth model that is, say, 20 % off everywhere changes no in-front/behind answer
and no hiding order. It can only move the near/far line, which is why that line is the one thing checked against laser
distances.

**Metres are kept too, under their measured error.** User, 21:37, verbatim: *"I mean i do want metric depths controlled
by error to be part of the spatial information not just relative positions. I will take whatever accuracy we can get but
don't want to lean on measurements that we know are wildly inaccurate."* So each distance carries a tier (§5b), and
beyond 100 m only the order is used.

**The user's aim** (18:52): a basis to align the graph structure in place, perhaps later reconciled with the spatial
embeddings. Nothing is proposed for that here. The place-based ruling (2026-08-27: never aligned to single photos)
applies to any such step.

## 2. Nodes and edges

**Nodes** are the backbone's own parts (graph draft §3):
- at layers 6, 12, 18 and 24, from nested two-way cuts on that layer's patch graph;
- at depths 1 to 3, so 2 + 4 + 8 = 14 nodes per layer;
- on the 33 × 33 patch grid (15.7 px of the 518 × 518 centre crop).

Attributes are computed per pixel on the crop, from MoGe-3's 518 × 518 maps, and summarised over the node. Relations
between nodes use the 33 × 33 cell grid.

**Edges** are pairs of nodes at the same layer and depth that share a cell boundary (touching pairs). Attention between
parts is recorded separately, in the graph draft.

## 3. The node attributes

| attribute | kept as | computed from |
|---|---|---|
| 1. angle in the view | left / right of centre (from the labels). Above / below the horizon in degrees (median, min, max) on the level-by-construction faces | pixel position, field of view (FOV), the rendered centre row as horizon |
| 2. distance zone | near / at the boundary / far (§5) at ×1.25, with ×1.5 and ×2.0 beside it; the node's pixel share in each zone and without depth | MoGe-3, checked by ground geometry (§5) |
| 2b. metric distance | metres (the median of the node's valid pixels, raw) and a tier (§5b) | MoGe-3, with the DIODE error profile |
| 2c. depth dispersion | fp16 `1.4826 × MAD(log z)` and `IQR(log z)`; NaN when the node has no usable depth | the node's valid MoGe-3 pixels; secondary/descriptive, not an identity primitive |
| 3. occlusion layer | 0 = no touching neighbour in front; else 1 + the largest layer among the touching neighbours in front; at each band factor | the in-front relation over touching nodes (§4); valid at any distance |
| 4. surface orientation | shares facing up / towards the viewer / sideways / down, and the node's class (more than half of its valid pixels, else mixed) | MoGe-3's surface normals, against recorded Apple rig gravity where available after the sign gate; otherwise MoGe-3-estimated up when reliable, then flagged camera axes (§3b) |

Fragmentation geometry is not duplicated in these arrays: for every hierarchy depth, the reader derives four- and
eight-connected piece count, largest-piece share, centroid and box exactly from the stored 33×33 labels.

**Nodes without depth.** A node with under 50 % valid pixels (mostly sky) has no depth: its zone is "no depth", its
orientation "none" and its tier "no depth".

**Camera record, per photo** (graph draft §3):
- the FOV given to MoGe-3 and MoGe-3's own FOV;
- MoGe-3's intrinsics;
- from MoGe-3's up estimate: the horizon row, pitch, roll and camera height;
- the MoGe up direction itself, plus the actual applied orientation-frame up;
- flags and a source code: recorded Apple rig, MoGe estimate, or camera-axis fallback.

So every photo whose camera is within about 30° of level gets MoGe-3's own horizon, including the sources without a
rendered one. The pass computes node angles only against the rendered horizon of the level faces. A reader can derive
the others later from the camera record.

**What is known and what is assumed, per source** (v2 manifest, 16,576,564 frames):

| source (frames) | field of view | horizon row (camera pitch) | camera height |
|---|---|---|---|
| google, fov90 faces (3,083,084) | known, 90° (manifest) | rendered level: centre row (the car's own tilt not recorded) | 2.5 m, **assumption** |
| apple, fov_capped faces (1,939,784) | known per frame, 38.95° to 66.5° (manifest) | 1,631,084 `resolve=metadata` frames: recorded rig pitch/roll, applied after the held-out sign gate; remaining frames: rig frame only, tilt unrecorded | 2.5 m, **assumption** |
| mapillary_pano + _ch, fov90 faces (150,654 + 3,540,664) | known, 90° (manifest) | rendered level: centre row (whether the camera levelled its panorama is not recorded) | 2.0 m, **assumption** |
| mapillary_expansion (6,646,667) | the frame's own lens estimate, from the tar's `meta.json`, when the frame was undistorted with an *estimated* or *imputed* lens (5,796,494 frames; the meta.json then carries the FOV); else MoGe-3 estimates it | none rendered; MoGe-3's own in the camera record | not used (no ground check without a rendered horizon) |
| mapillary_sequence (915,782) | the frame's own lens estimate when undistorted with one (898,114 frames); else MoGe-3 | none rendered; MoGe-3's own | not used |
| flickr (240,825), commons (59,104) | MoGe-3 estimates it | none rendered; MoGe-3's own where the camera is within about 30° of level (often tilted) | not used |

**Coverage** (counted 2026-09-22 from the v2 manifest: a lens-undistorted frame has `crop_version` 3, and the
undistortion scripts write the FOV into its `meta.json`; `undistort_seq.py:75-78`, `undistort_expansion.py:96-98`).
- **52.6 % of frames** have a known FOV and a rendered horizon: the four level-by-construction sources.
- **40.4 %** (6,694,608 Mapillary expansion and sequence frames) take the FOV from their own lens estimate (21:42).
  - The pass also counts the share itself, per shard (`rows.json` `n_fov_from_lens_meta`).
  - Checked on real shards at the 22:15 build: 8 of 8 sequence frames had one, and 2 of 4 expansion frames.
- So MoGe-3 is given the FOV for **93.0 %** of frames.
- **The rest, 7.0 %** (Flickr and Commons 1.8 %, and 5.2 % Mapillary frames without a lens undistortion) leave the FOV to
  MoGe-3. The metric tiers then use the stricter "FOV guessed" edges (§5b).

**Camera heights.** The heights are stated defaults, never measured (`v2/spatial/pilot/build_viewpoints.py` `H_CAM`;
`v2/SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §2.4). The pass uses them only for the ground check on the level faces. MoGe-3's
own camera height (the median height of its ground points below the camera) is recorded beside them: 1.85 to 2.82 m on
the 12 Google frames of the real-shard smoke, against the assumed 2.5 m.

**Without a rendered horizon,** attribute 1 keeps left/right. Relative above/below between nodes (§4) needs no horizon.

### 3b. Surface orientation against gravity (23:13 (3d))

The 09-22 correction supersedes the all-estimated rule: **use known gravity wherever camera orientation is known.** The
CPU inventory establishes the only recorded case presently in hand:

- Apple `resolve=metadata`: 1,631,084 frames (9.84 %) carry `meta.json.pano_orientation`. In two-fold tar-held-out
  validation, both training halves recovered the same pinned face map; applying it reduced median vertical-line tilt
  from 2.37° to 0.99° over 479 held-out faces (79.8 % improved).
- Google and both Mapillary panorama sources were rendered at rig pitch/roll zero, not gravity level; their actual rig
  tilt was not stored. They do not count as known gravity.
- Mapillary perspective frames and Flickr/Commons have no usable stored pitch/roll.

The registered per-frame order is therefore: recorded Apple rig gravity when the field and certified face mapping are
present; otherwise MoGe-3's up estimate when reliable; otherwise camera axes with the gravity flag cleared. The MoGe
estimate, horizon and qualifying-pixel count remain in the camera record even when recorded gravity supplies the
orientation frame.

For the estimated branch, up is the float64 mean MoGe-3 normal of valid pixels below the crop centre whose normal lies
within 30° of camera up; fewer than 1,000 pixels is unreliable. Axes are `u` = up, `t` = camera backward projected
orthogonal to `u`, `s = u × t`; classes use the largest of `|n·s|`, `n·u`, `−n·u`, and `n·t`.

The gravity inventory is `outputs_v2_vitl/attention_lane/pilots/gravity/gravity_findings.json`; the held-out result is
`gravity/apple_oos.json`. The remaining caveat is that MoGe-3's estimate can follow the ground in view instead of true
gravity. The recorded-Apple branch and held-out sign gate are now built and CPU-certified; a new real/GPU smoke is
required before launch.

## 4. Edge relations (signs only)

Every relation can come out **undetermined** when the evidence does not settle the sign.

**Stored per touching pair** (`corpus_pass.py:787`, reader `:1002`):
- **Depth sign,** at each band factor ×1.25, ×1.5 and ×2.0. One node is nearer when its median depth times the band
  factor is still below the other's. Otherwise, or when neither has depth, the sign is undetermined.
- **Boundary,** at each band factor. "Occludes" when more than half of the cell pairs across the shared boundary (at
  least one side with depth) differ in depth by more than the band factor. Otherwise "touching". Undetermined when no
  such pair exists. These are the reliability test's rules.
- **Above / below,** one value. From the nodes' vertical extents in cell rows; undetermined if they overlap.
- **Ground-geometry sign** at ×1.25, where both nodes have ground cells (level faces).

**The occlusion layer** of attribute 3 is computed by the pass from the depth sign over touching pairs.

**How the pieces are combined when read.** The combination is a reading rule, so it can change without re-running. If
one node occludes the other, the occluder is in front. Otherwise one node is in front only if MoGe-3 puts it nearer by
more than the band factor, and ground geometry, where both nodes have it, does not say the opposite. Which side of an
"occludes" boundary is nearer can be recomputed from the kept 33 × 33 grid and the labels.

## 5. The near/far boundary

**From the literature.** Cutting & Vishton (1995) divide the space around a moving observer into three zones:
- personal space, within about 2 m;
- action space, out to about 30 m, where we walk, run and throw;
- vista space, beyond, the scenery we orient by.

The citation is verified. The chapter itself could not be opened, so the limits come from the literature citing it.

Other lines exist: Klein, Li & Durgin 2015 ("locomotor space", about 2 to 50 m); Litton 1968 (foreground to 0.4 to
0.8 km).

**Why 30 m.** It is the line a single photo can place and a check can reach:
- depth error grows with distance (the best street-level models tested before MoGe-3: about 1.2 to 2 m error under
  10 m, 11 to 13 m beyond 20 m; Carnot et al. 2025, Table 1);
- a point 400 m away on flat ground, seen from 2.5 m, sits 0.36° below the horizon: under 2 px in a 90° face.

**The band: CONFIRMED by the user (20:51).**
- **Where it comes from.** MoGe-3's paper reports global metric depth over nine benchmarks (Table 1): ViT-L Rel 15.0,
  δ1 82.7 %. That is, 82.7 % of pixels lie within a factor of 1.25 of the true distance (δ1: Eigen et al. 2014). It is
  one average; the paper gives no error by distance.
- **Confirmed: 30 m ÷ 1.25 to 30 m × 1.25 = 24 to 37.5 m.** A pixel called near (below 24 m) can lie truly beyond 30 m
  only if MoGe-3 is off by more than its δ1 factor.
- **Sensitivities** shown beside it: **×1.5 (20 to 45 m)** and **×2.0 (15 to 60 m)**.
- **Why a multiplicative band.** Depth error grows roughly in proportion to distance. A ratio is equally strict at 10 m
  and at 100 m, where a fixed ±6 m would not be.

**Per pixel and per node.**
- Each pixel is near (below the band), at the boundary (inside it) or far (beyond it).
- A node takes the call of its median distance and keeps its pixel share in each zone, so a road running away from the
  camera spreads over all three.
- Pixels that MoGe-3's validity mask rejects (mostly sky) get no zone.

**Two independent estimates.**

1. *MoGe-3*: ViT-L at the registered corpus target: 1,369 tokens, one refinement step, fp16, everything else pinned in
   `depth_reliability.py` (`MOGE_CFG`; expected config sha1 `68bf00a3165521a4c8bca54cb33eafdbdc594ee6`). It is given
   the FOV where known (§3), and otherwise estimates it. The `t1369_r1` DIODE run must land before launch.
2. *Ground geometry*, no model, only on the level faces where the horizon row is known:
   - the ground cells are those entirely below the rendered horizon row, at least 50 % valid, whose MoGe-3 normal lies
     within 30° of camera up;
   - the distance to a cell = assumed camera height × focal length ÷ (cell row − horizon row).

   Not proposed: sight lines over the terrain model, which would align place data to single photos (2026-08-27 ruling).

**What the pass stores.** For each node, at ×1.25: the ground-geometry call on its ground cells, and MoGe-3's call on the
same cells. The combination is applied when read:
- agreement gives that call;
- one near and one far gives undetermined;
- one at the boundary gives at the boundary;
- a single estimate gives its call, flagged, so every count is reported with and without those.

**Plainly, the ground check is coarse at 30 m.**
- From 2.5 m, the whole 24 to 37.5 m band spans 2.1° below the horizon: less than one patch row in a 90° face (3.5°).
- A 1° pitch error moves the 30 m point to 25 to 38 m (from 1.6 m: 23 to 45 m).

It catches gross errors.

### 5b. Metric distance and tiers (21:37 principle; 21:42, APPROVED)

**What is stored per node** (`corpus_pass.py:711`, `:726`):
- the median MoGe-3 z-depth of its valid pixels, in metres (raw, no bias correction, fp16);
- a tier:

| FOV | metric | rough | order only | no depth |
|---|---|---|---|---|
| known (given to MoGe-3: manifest or lens estimate) | ≤ 45 m | 45 to 100 m | beyond 100 m | its own tier |
| guessed by MoGe-3 | ≤ 30 m | 30 to 100 m | beyond 100 m | its own tier |

Upper edges are inclusive.

**The error band.** The table below is the historical refine-0 profile and is retained here only as context. The
refine-1 DIODE profile (cell level, binned by true distance) replaces it in code before launch, with its exact source
hash. A reader looks the pinned profile up at the node's predicted distance: a band, not a correction.

| true distance (m) | 0 to 10 | 10 to 20 | 20 to 24 | 24 to 30 | 30 to 37.5 | 37.5 to 45 | 45 to 100 | 100 to 300 | beyond 300 |
|---|---|---|---|---|---|---|---|---|---|
| δ1, FOV given | 54 % | 82 % | 85 % | 80 % | 74 % | 67 % | 57 % | 17 % | 0 % |
| median abs. rel. error, FOV given | 0.22 | 0.09 | 0.09 | 0.11 | 0.13 | 0.16 | 0.18 | 0.36 | |
| δ1, FOV guessed | 67 % | 74 % | 74 % | 70 % | 49 % | 42 % | 42 % | 15 % | 0 % |
| median abs. rel. error, FOV guessed | 0.15 | 0.12 | 0.12 | 0.13 | 0.20 | 0.22 | 0.23 | 0.37 | |

DIODE's caveats (§6) apply. The kept 33 × 33 grid lets the tiers be redrawn later without re-running MoGe-3. In the
8-photo smoke the nodes fell into 244 metric, 24 rough, 42 order only and 138 no depth.

## 6. How reliability is described (never a gate)

No number decides anything. Each is reported with its counts, and the user decides whether the 30 m line and band stand.
The reliability test ran 2026-09-21 20:27 to 20:43 at three settings. The adopted run's profile is in §5b.

- **Public laser check (DIODE outdoor validation; Vasiljevic et al. 2019).**
  - *The data.* 446 images from 3 scenes (10 scanner positions), laser-scanned (FARO, 0.6 to 350 m; sky has no return), cut to the same centre
    crop and 33 × 33 grid. DIODE is one of the paper's nine benchmarks; this check supplies the **breakdown by distance
    the paper lacks**.
  - *MoGe-3,* with the FOV given (the corrected intrinsics MoGe's authors use) and withheld:
    - δ1 and the share of pixels and grid cells on the wrong side of 30 m, by true distance;
    - the share at the boundary;
    - both at ×1.25, ×1.5 and ×2.0;
    - how often the in-front/behind sign between two cells matches the laser.
  - *Ground geometry against the laser,* on ground cells, with height and pitch from the laser's own ground plane, then
    deliberately wrong (height ±20 %, pitch ±1°, ±2°).
  - *Caveats:* not Swiss, not car-mounted, a narrow camera (about 32° across the square crop), and thin near the line
    (about one valid grid cell in ten beyond 30 m).
- **The 48 quick-look photos (no ground truth).** MoGe-3 zones with the FOV given and withheld, and MoGe-3 against
  ground geometry, on the 24 level rendered faces (google, apple, both Mapillary panorama sources); the share
  undetermined per source.
- **Order stability.** In-front/behind signs and hiding order, MoGe-3 with the FOV given vs withheld; later Marigold v2.

## 7. What is given up

- metres beyond 100 m (order only), and only rough metres from 30 m (FOV guessed) or 45 m (FOV known) to 100 m;
- the size of far things;
- the order between far things that do not touch (undetermined);
- node angles above/below the horizon for sources without a rendered horizon (MoGe-3's own horizon is recorded in the
  camera record, but the pass computes no node angles from it);
- the ground check on slopes and on sources without a rendered horizon;
- true gravity where no recorded camera pitch/roll is in hand; MoGe-3 up remains an image-derived estimate (§3b).

## 8. Registered choices and later options

Items 1 to 3, 5, 7, and 10 to 12 are registered as written; items 4, 6, 8 and 9 stay later analysis options.

1. **30 m** (Cutting & Vishton): SETTLED with the band, 20:51.
2. **Band**: ×1.25 (24 to 37.5 m, from MoGe-3's δ1) CONFIRMED 20:51; ×1.5 and ×2.0 reported beside it.
3. **Camera heights**: keep the defaults (assumptions) or measure them. MoGe-3's own height estimate is now recorded per
   photo (§3). The ground check uses the assumed heights; they remain stated assumptions.
4. **Horizon for tilted photos** (Flickr, Commons, Mapillary native). MoGe-3's up estimate now records a horizon row,
   pitch and roll for every photo within about 30° of level; node angles are computed only on the rendered faces. An
   extra tool such as GeoCalib (Veicht et al. 2024) stays a later option.
5. **Which nodes stand on the ground.** As built, ground cells are chosen by MoGe-3's facing-up normals (§5), so the two
   estimates are not fully independent. This is stated with every count.
6. **Marigold v2 later** as a non-DINO order check (GPU, about 17 GB). MoGe-3's encoder is DINOv2, a sibling of the
   backbone under study, so agreement could be shared bias. It gives relative depth only (signs, not the 30 m line).
7. **Thresholds**: BUILT as the reliability test's rules. "Occludes" when more than half of the boundary cell pairs
   differ by more than the band factor. Orientation class = the largest component per pixel, and a node's class when it
   holds more than half of its valid pixels.
8. **Single-estimate calls**: keep flagged (proposed) or call them undetermined. The pass stores both calls, so this is
   chosen when reading.
9. **A second laser dataset** closer to car-mounted cameras, if the DIODE numbers leave doubt.
10. **Metric distance tiers**: SETTLED 21:42 (§5b).
11. **Surface orientation against gravity**: SETTLED 23:13 (3d) (§3b).
12. **Gravity source** (§3b): recorded Apple rig orientation where present and certified; otherwise MoGe-3 when
    reliable; otherwise flagged camera axes. A rendered rig-level face is not promoted to known gravity.

## Sources

- Cutting, J. E., & Vishton, P. M. (1995). Perceiving layout and knowing distances: The integration, relative potency,
  and contextual use of different information about depth. In W. Epstein & S. Rogers (Eds.), *Handbook of Perception and
  Cognition, Vol. 5: Perception of Space and Motion* (pp. 69–117). Academic Press.
  https://www.sciencedirect.com/science/article/abs/pii/B9780122405303500055
- Kong, L., Li, R., Wang, R., Xu, S., Yao, C., Xiang, J., & Yang, J. (2026). MoGe-3: Fine-detail monocular geometry
  estimation with self-guided sparse volumetric refinement. arXiv:2607.17967, Table 1. https://github.com/microsoft/MoGe
- Vasiljevic, I., et al. (2019). DIODE: A dense indoor and outdoor depth dataset. arXiv:1908.00463. Corrected
  intrinsics: https://github.com/diode-dataset/diode-devkit/issues/20
- Carnot, M. L., et al. (2025). Evaluating monocular metric depth models for 3D urban asset localization.
  arXiv:2509.14839, Table 1.
- Eigen, D., Puhrsch, C., & Fergus, R. (2014). Depth map prediction from a single image using a multi-scale deep network.
- Klein, B. J., Li, Z., & Durgin, F. H. (2015). Large perceptual distortions of locomotor action space occur in
  ground-based coordinates. *J. Exp. Psychol.: HPP*. https://pmc.ncbi.nlm.nih.gov/articles/PMC4792769/
- Litton, R. B. (1968). *Forest landscape description and inventories*. USDA Forest Service PSW-49.
  https://www.fs.usda.gov/treesearch/pubs/23991 (zones as quoted in GTR-NRS-P-183)
- Veicht, A., et al. (2024). GeoCalib: Learning single-image calibration with geometric optimization. arXiv:2409.06704.
- Marigold v2: https://huggingface.co/huawei-bayerlab/marigold-v2-0
