# National pattern discovery

> **Set aside by user, 2026-10-13.** Further development ended after the user rejected its value. The local service is stopped. Instructions below are retained for provenance, not an active next step.

Local application: <http://127.0.0.1:8766/>.

Start with:

```bash
bash scripts/one_off/start_national_review_workbench.sh
```

The normal memory gate takes about 90 seconds before launch. This starts a
loopback-only CPU service, with four CPU threads and a 12 GiB cgroup limit. It
does not resume national geometry, fit a model, use a GPU or start cloud compute.
Stop only this viewer with
`systemctl --user stop national-review-workbench-20261013.service`.

## Use

1. Search a measured phrase or direction number. Every one of the 2,112 released
   directions and both poles is available. Terms are recorded associations, not
   validated names for what every photograph contains.
2. Select a starting pole. The tool ranks other poles by co-occurrence relative
   to source-family × view-count × retained-support marginal expectations.
   Select a suggestion or search for a second feature yourself. Combine two to
   four distinct directions; choose outer 5%, 10% or 20% bands.
3. Fix the definition and inspect its evidence. Counts and geographic coverage
   use the entire eligible reference bank, while photographs are paged. Compare
   joint examples with A-without-B and B-without-A examples under the same saved
   thresholds. Source/support/view breakdowns and threshold sensitivity remain
   available. These near misses are not individually matched causal controls.
4. Check whether conditions occur in the **same view**. Capture means can combine
   different panorama directions. This button reads only the selected capture's
   archived per-view scores; it does not decode the corpus. Same-view membership
   of inspected examples is not a population estimate of photographic motifs.
5. Explain a chosen direction's retained cells. The same raw axis is decomposed
   for each inspected example. Signed 8×8 grids have separate centering offsets,
   numeric values and storage-error checks. They are model-crop contributions,
   not pixel overlays, occlusion effects or semantic proof.
6. Record an interpretation and photographic observations separately from the
   fixed numerical definition. Revisit saved candidates and export the complete
   JSON record. Copy JSON is available when the in-app browser cannot save a
   downloaded file. Notes are local to this browser; export to retain a separate
   copy.

The original capture-comparison tool remains at
<http://127.0.0.1:8766/inspector.html>. Its twelve-query panel is preserved as an
engineering audit, not the discovery entry point or a representative landscape
sample. Its national capture lookup and pairwise explanations remain available.

This instrument measures recurring **capture profiles** in a 262,144-capture
reference bank, not prevalence across the full corpus or landscape. Discovery
and check use different 10 km blocks; recorded acquisition groups overlapping
discovery are removed from check. This exploratory check uses already released
scores, not untouched confirmation or independence from model training. Repeated
inspection is adaptive. A combination of axes is not a newly learned component,
discrete type, validated landscape meaning or confirmed signature.

Full-context photos may include parts excluded from the model. Small green
support diagrams only indicate retained cells; signed contribution grids are a
different measurement. Every supported view is selectable when available.

## Data and reproducibility

The server consumes the frozen national release and its existing reference bank
read-only. New files live in
`~/.cache/landscape-signatures/national-review-v1/`: the existing 128 MiB
configuration projection, original panel/inspector queries, reusable thresholds,
immutable candidate definitions/results, selected thumbnails and bounded cell
explanations. No canonical inputs or model checkpoints are modified. Keep the
required external volumes mounted. EXTERNAL_2 is available as future overflow;
this version's cache remains on the home disk.

The discovery registration is
`v2/national_pattern_workbench_registration_20261013.md`. The older comparison registration is
`v2/national_review_workbench_registration_20261013.md`; the additive cell
explanation amendment is `v2/national_review_parts_registration_20261013.md`.
`PANEL.json` binds chosen identities before photographic recovery. The original
registration and panel are immutable for this generation. Code changes alter
query cache identities; changed scientific inputs require a new generation.

Run the focused numerical checks with:

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m unittest discover \
  -s scripts/one_off/tests -p 'test_national_pattern_*.py' -v
```

`PATTERN_VALIDATION.json` records independent count, split, threshold, example,
score and contribution checks plus measured execution. `PATTERN_BROWSER_VALIDATION.json`
records final interface, persistence, export, API and resource checks. Older `BENCHMARK.json`,
`VALIDATION.json` and `parts/VALIDATION.json` retain the original inspector's
engineering record. Initial archive photograph reads can take
longer than numeric search; photographs load as cards enter view and cache
locally. No public site deployment is part of this tool.
