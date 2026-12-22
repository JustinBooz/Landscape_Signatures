# External review of the attention-lane corpus pass, shared by the user 2026-09-22 10:59:02 CEST

The user pasted this review ("this is the full set of suggestions") after giving its ranked list as corrections at 10:53:14.
Kept verbatim for the record; the rulings are in v2/DECISIONS.md.

---

Yes. With **MoGe-3 = 1 refinement step**, I think the overall design is approaching a sensible frozen corpus instrument. There are still a few changes I would make before committing 16.6M images. Some are much more important than others.

### 1. I like refinement = 1, but re-certify it as a new instrument

MoGe-3's refiner is specifically designed to sharpen geometry around depth discontinuities and thin structures by iteratively refining depth in 3D. That is unusually relevant to your graph because you care about **occlusion, surface orientation, near/far relationships, and region boundaries**, rather than only global depth accuracy. ([qft-333.github.io][1])

One refinement step therefore makes conceptual sense as a compromise. The official implementation defaults to three, but accepts arbitrary `refine_steps`; the published MoGe-3 results also indicate that refinement principally improves fine/local geometry rather than dramatically changing global depth. ([qft-333.github.io][1])

But your current preregistration is explicitly pinned to **1,369 tokens, refinement 0**, including its identity gate and reliability-test config hash.   So I would do a small controlled 0/1/3 comparison on your existing reliability set and certify `refine_steps=1` on exactly the quantities you actually use:

* median metric depth and 30 m-zone calls;
* pairwise front/behind decisions;
* occlusion calls;
* surface-orientation class;
* inferred intrinsics/FOV;
* estimated up/horizon;
* valid-mask behavior around discontinuities.

I would not assume every one of those improves monotonically with refinement. Also re-benchmark throughput; the current ~5-day calculation no longer applies because it was measured/projection-based on refinement 0.

### 2. I would change your treatment of “up”

This is the main change I would recommend.

Right now you use MoGe's estimated up even on images that are **known to be level by construction**. Your own test shows that on those images MoGe's estimate can be 0.9–20° away from the known level, particularly because sloping terrain can pull the estimate toward the visible ground plane. That already changed orientation classifications on real nodes. 

For a spatial signature intended for place recognition, I think this is backwards. If camera geometry gives you a trustworthy gravity frame, use it:

**known level → known camera gravity**
**unknown orientation → MoGe estimate**
**unreliable MoGe estimate → camera axes + uncertainty flag**

That makes your coordinate system independent of scene content. Otherwise, the *same physical surface* can acquire a different orientation merely because the visible terrain distribution changes with viewpoint.

I would make that change even if it requires recertification.

### 3. Add one tiny depth-heterogeneity statistic per node

At present each node gets essentially a median metric distance, validity, distance-zone shares and an external error tier. 

I would add **log-depth MAD** or an IQR.

For example:

$$
D_i=\operatorname{median}(\log z)
$$

$$
\sigma_i=1.4826\,\operatorname{median}|\log z-D_i|
$$

Why? Consider two nodes:

* façade entirely at 18–20 m;
* tree + façade + sky with valid depths from 5–50 m.

Both might have median depth = 19 m. They should not have equal geometric confidence.

This becomes particularly important because your spectral nodes can consist of disconnected pieces.

Storage cost is almost negligible relative to your 1.4 TB pass. One fp16 number × 56 nodes/image × 16.58M images is only about **1.7 GiB**. Two quantiles or median + dispersion would still be only ~3.5 GiB.

I think that's a very good return.

### 4. Disconnected spectral nodes are the structural issue I'd investigate next

Your method explicitly permits a node to contain multiple disconnected pieces—your example is sky appearing on either side of a tree. 

Semantically, that is perfectly reasonable.

Geometrically, it can become problematic.

Imagine a layer-18 node containing three visually related façade fragments at different locations. Its:

* vector can be meaningful;
* semantic label can be meaningful;
* **centroid, bounding box, median depth, adjacency and orientation may no longer describe a coherent spatial entity.**

And there is an irreversible aspect: although your stored 33×33 labels let you recover the connected components afterward, the stored vector is the **mean vector of the whole spectral node**.  You can't later recover separate descriptors for its disconnected pieces.

I would not immediately change the representation. Instead, before the full run, measure:

**largest connected component area / total node area**

across a few thousand images by layer and split depth.

If most nodes are >0.8–0.9, you're fine. If layer 18/24 frequently produces 50/50 disconnected groups, I would rethink what counts as a spatial node.

At minimum, later VPR should downweight highly fragmented nodes.

### 5. For VPR, raw DINO vectors should be primary; DINO.txt should explain them

This distinction is important.

Your system stores both the raw DINOv3 node vector and the text-aligned DINO.txt vector. That's exactly what I would want. 

But I would make the conceptual separation explicit:

**Visual place recognition**
→ raw DINOv3 representation

**Interpretation / naming / semantic analysis**
→ DINO.txt aligned representation

Don't let text alignment define whether two places match.

Recent VPR approaches based on DINO-family backbones largely exploit local visual descriptors and their spatial aggregation. SALAD, for example, explicitly treats VPR as aggregation of local DINOv2 descriptors; other successful systems likewise retain local feature correlations and spatial coordinates during reranking. ([CVPR Open Access][2])

That brings me to my largest remaining concern.

### 6. Your biggest irreversible information loss is actually not MoGe—it is descriptor pooling

You retain eight finest spectral vectors per layer rather than the 1,089 patch descriptors. That is obviously necessary at this corpus size, but for VPR it deserves explicit recognition.

A lot of modern VPR performance comes from preserving a distribution of local descriptors rather than reducing a region to its mean. SALAD aggregates local descriptors through learned cluster assignment; Patch-NetVLAD showed substantial value from multiscale locally aggregated descriptors. ([CVPR Open Access][3])

Your representation instead does approximately:

$$
\{x_1,x_2,\ldots,x_n\}_{region}
\rightarrow
\bar{x}
$$

which destroys multimodality inside the region.

I'm **not** recommending storing all patch vectors. At your scale that would become enormous—on the order of ~18 TB for even int8 1,024-D descriptors at all 1,089 patches for a single layer.

But I would consider a very small **VPR insurance representation at layer ~18**.

For example, retain a compact set of perhaps 8–16 representative local descriptors per image from layer 18, aggressively PQ-compressed. This could later support genuine local matching if the eight-region means turn out to be insufficient.

I would only do this after a pilot, because it complicates an otherwise very clean experiment.

### 7. Keep 2/4/8, but test 16 specifically at layer 18

My opinion hasn't changed here.

Your hierarchical construction is excellent because later you can evaluate:

$$
2 \rightarrow 4 \rightarrow 8
$$

without rerunning the backbone, and weak cuts can effectively be ignored because you retain their eigenvalues/costs. 

The irreversible question remains whether **8 is enough**.

I would pilot:

$$
L18:\quad 2,4,8,16
$$

rather than adding another network layer.

For your scientific question, I suspect the marginal information from:

**layer 18, regions 9–16**

could be more valuable than:

**layer 21, regions 1–8.**

That's a hypothesis worth testing before spending hundreds of GB either way.

### 8. Keep one measure of inter-head disagreement if it is cheap enough

You currently collapse all 16 heads to their average for part-to-part attention. 

I agree with **not** storing all per-head matrices.

But a simple variance/std across heads would distinguish:

$$
[.20,.21,.19,\ldots]
$$

from

$$
[.80,.00,.00,\ldots]
$$

even though both could have similar means.

For a graph representation, that's potentially useful: one indicates a relation represented throughout the network; the other may be a specialized attention head.

This is lower priority than depth dispersion or the gravity issue, though.

### 9. Exploit your sequences as the actual calibration dataset

This may be the most powerful thing you already possess.

You have Mapillary sequences and other repeated/related imagery. Use adjacent frames or known nearby viewpoints as **natural VPR positives**, rather than judging the representation from isolated smoke-test images.

For each candidate layer/granularity, measure:

$$
\text{same-place similarity}
$$

against viewpoint displacement, and compare it with hard negatives from visually similar locations.

More interestingly, measure **graph stability**:

* region-vector correspondence;
* relative angular position;
* depth ordering;
* adjacency;
* orientation;
* attention relationships.

Then ask which attributes remain stable across changes of viewpoint.

That directly tells you which parts of your proposed “landscape signature” actually behave as a place signature.

### 10. Treat the four layers as a multiplex graph, not four competing graphs

This is something I think could become conceptually very strong.

You already preserve labels independently at every layer, and therefore can calculate overlap between layer-6, 12, 18 and 24 regions afterward. 

So rather than eventually choosing:

> “layer 18 is best”

I would consider the representation as:

$$
G =
G_6 \oplus G_{12}\oplus G_{18}\oplus G_{24}
$$

with cross-layer edges given by spatial overlap.

Then a place might contain something like:

* L6: local material/texture evidence
* L12: mesostructure
* L18: stable architectural/spatial elements
* L24: broad semantic context

A node that is stable **both spatially and across representational depth** becomes particularly compelling evidence of place identity.

And importantly, you don't need to store anything additional to reconstruct those cross-layer overlap relationships.

---

So if I were freezing the instrument today, my changes would be ranked:

1. **Use known gravity wherever camera orientation is known.**
2. **Re-certify MoGe-3 at refinement=1 and remeasure runtime.**
3. **Add node depth dispersion (log-depth MAD/IQR).**
4. **Run the VPR layer × 2/4/8/16 pilot, especially L18=16.**
5. **Measure spectral-node fragmentation before accepting pooled vectors as spatial objects.**
6. Optionally retain attention-head dispersion.
7. Only after that would I consider an additional layer or substantially more stored descriptors.

The rest of the architecture I would leave remarkably close to what you have. In particular, **6/12/18/24 + hierarchical 2/4/8 + raw/aligned vectors + explicit spatial geometry** is a coherent representation for the hypothesis you're actually interested in, rather than merely another high-performing black-box VPR descriptor.

[1]: https://qft-333.github.io/moge3page/?utm_source=chatgpt.com "MoGe-3"
[2]: https://openaccess.thecvf.com/content/CVPR2024/papers/Izquierdo_Optimal_Transport_Aggregation_for_Visual_Place_Recognition_CVPR_2024_paper.pdf?utm_source=chatgpt.com "Optimal Transport Aggregation for Visual Place Recognition"
[3]: https://openaccess.thecvf.com/content/CVPR2024/html/Izquierdo_Optimal_Transport_Aggregation_for_Visual_Place_Recognition_CVPR_2024_paper.html?utm_source=chatgpt.com "CVPR 2024 Open Access Repository"
