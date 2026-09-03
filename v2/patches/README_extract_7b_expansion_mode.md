# PATCH — `extract_7b_embeddings.py` --expansion (WS-C single-frame) mode

**Status: SUPERSEDED — DO NOT APPLY (2026-07-17).** The expansion mode was ported directly
into `scripts/archive_ingestion/extract_7b_embeddings.py` during the 2026-07-17 restart window
(hand-port mirroring extract_aim_embeddings.py, verified by `_test_expansion_mode.py` 74/74 with
the 7B leg REQUIRED, plus `_test_patch_tokens_glue.py`). This patch file had gone STALE before
it could be applied: its context predates the 2026-07-16 fingerprint (.rows.json) and
patch-token (patch_ctx) work in `process_shard`, so `git apply --check` now REJECTS it and the
md5s below no longer describe any on-disk state. The direct port additionally integrates what
this patch predates: schema-aware `_backfill_missing_sidecar`, per-schema fingerprint sidecars
(`complete_pairs=null` for single-frame tars), and expansion rows through the Layer A/B patch
collector. The pair branch keeps `v2_check_pair_schema` byte-identical (relaxed ONLY under
`--expansion`, which routes through `v2_check_declared_schema`). Everything below is retained
as the design record only — the C9 `n_img_meta` analysis and the writer cross-check remain
correct and are implemented as described.

Original delivery note (historical):
`scripts/archive_ingestion/extract_7b_embeddings.py` is LIVE under the
`v2stream-7b` unit. This patch is delivered for the orchestrator to apply **during a restart
window**. Nothing here has touched the live file — verified by md5 before and after
(`42230d609ad50659490361310e4c5780`, unchanged).

| | |
|---|---|
| patch | `v2/patches/extract_7b_expansion_mode.patch` (525 lines, 17 hunks) |
| base md5 | `42230d609ad50659490361310e4c5780` |
| result md5 | `faa3d1b4b5119bb3fec63e3eff5c8b92` |
| applies cleanly | `git apply --check` OK · `patch -p1 --dry-run` OK (verified against the live file) |
| proven by | `scripts/archive_ingestion/_test_expansion_mode.py` — **74/74** with the patch, offline, no GPU |

## Apply

```bash
cd /home/jubooz/landscape_signatures
md5sum scripts/archive_ingestion/extract_7b_embeddings.py   # must be 42230d60...
git apply v2/patches/extract_7b_expansion_mode.patch
md5sum scripts/archive_ingestion/extract_7b_embeddings.py   # must be faa3d1b4...

# verify (offline, no GPU, no weights, no network) — must print 74 passed, 0 failed, 0 skipped
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
    scripts/archive_ingestion/_test_expansion_mode.py
```

The test **auto-detects**: unpatched it reports `s7b ... NOT APPLIED` as a **skip, not a failure**;
patched it runs the full 7B contract + the cross-extractor parity check. So it is safe to run at
any time, before or after.

Rollback: `git apply -R v2/patches/extract_7b_expansion_mode.patch`.

## What it changes

Nothing on the pair path. With no `--expansion` flag the extractor's behavior is unchanged: same
discovery, same `dataset-*` glob, same decode, same `rows == 2 * complete_pairs` reconciliation,
same outputs. Every new code path is behind the flag, and the flag requires `--v2`.

1. **`--expansion` flag** (requires `--v2`; `validate_cli` errors otherwise).
2. **`TarScan`** — the namelist scan now returns a 6-field named tuple-subclass
   (`complete, n_img1, n_jpg, n_img, n_img_keys, n_img_meta`) instead of a bare 3-tuple. Identical
   class in all three extractors.
3. **`classify_tar_schema`** — classifies a tar `pair` | `single` from its namelist alone.
   Ambiguous (both `.img1.jpg` and `.img.jpg`), unrecognized (`.jpg` matching neither), and empty
   are hard errors.
4. **`v2_check_declared_schema`** — replaces `v2_check_pair_schema`. Cross-checks the DECLARED mode
   against the MEASURED schema per tar. Disagreement either way is a hard error.
5. **`expected_rows_for`** — resolves the reconciliation target per schema.
6. **`decode_sample_single`** + **`collate_single_fn`** — `to_tuple("img.jpg","meta.json","__key__")`,
   one row per sample, `image_type="img"`.
7. **`process_shard`** — takes `expected_rows` (already resolved) + `schema` instead of
   `expected_pairs`; binds decode/collate from `schema`; the `2 * expected_pairs` line is gone.
8. **Run manifest** — records `schema_mode`, `rows_per_sample`, `sample_members`, `image_types`,
   `reconciliation_invariant`, `row_order`.

## Three things to know before applying

**1. The 7B's reconciliation constant is `n_img_meta`, NOT `n_img_members` — deliberately.**
The build brief specifies `rows == n_img_members`. That is correct for AIM/V-JEPA2 and **wrong
here**. This extractor's decode is `to_tuple("img.jpg","meta.json","__key__")`, which **drops** a
sample missing meta.json (its own documented C9 rule, same as its pair path requiring
`img1+img2+meta.json`). AIM/V-JEPA2 instead **keep** meta-less samples (coords fall back to 0,0).
So the expectation must follow each extractor's own decode:

| extractor | C9 on a meta-less frame | expansion expectation |
|---|---|---|
| aim, vjepa2 | KEEP (coords 0,0) | `rows == n_img` |
| **7B** | **DROP** | **`rows == n_img_meta`** |

Applying `rows == n_img_members` to the 7B would quarantine as `.pt.partial` every shard containing
even one meta-less frame — a false failure on correct behavior. The divergence is pinned by a test
(`meta-less expansion rows == 0 (C9 DROPS it)` vs `== 3 (C9 KEEPS the sample)`) so it can never be
silently "tidied up".

**2. Mode is declared AND measured; a mis-inference cannot be silent.**
The namelist is the classifier; `--expansion` is a required declaration cross-checked against it per
tar. Flag alone would let a typo decode a member that does not exist; namelist alone would let a run's
semantics silently follow the data, which D16 forbids (the allow-list is the declared target set).
Requiring agreement makes both directions loud. A run is homogeneous by construction — a mixed
allow-list is refused, naming the offending tar, rather than half-decoded.

**3. Batch scaling keeps the compile width identical.**
Loader batch is in SAMPLES: `(2 * batch_size) // rows_per_sample`. Both schemas therefore forward
the same `2 * batch_size` images per step, so `images_per_fwd`, the `torch.compile` width, and the
VRAM profile are unchanged in expansion mode. No re-benchmarking needed.

## Usage after apply

```bash
conda run -n baukultur_vpr python scripts/archive_ingestion/extract_7b_embeddings.py \
    --v2 --expansion \
    --shard-dir /home/jubooz/landscape_signatures/v2_data/expansion_crops/wsc \
    --output-dir /home/jubooz/landscape_signatures/training_data_v2_7b
```

## Cross-checked against the WS-C writer — the contracts match

`scripts/archive_ingestion/mapillary_expansion_scrape.py` (built in parallel by the scrape lane;
read-only here, not modified) was checked against this reader contract. **Every point agrees:**

| contract | writer | reader |
|---|---|---|
| image member | `f"{sample_key}.{IMAGE_TYPE}.jpg"`, `IMAGE_TYPE = "img"` | `SINGLE_MEMBER = "img.jpg"` ✓ |
| meta member | `f"{sample_key}.meta.json"`, written **unconditionally** in `ShardWriter.add` | optional in scan, required by 7B's decode ✓ |
| image_type | `IMAGE_TYPE = "img"` | `SINGLE_IMAGE_TYPE = "img"` ✓ |
| tar basename | `expansion-{PROVIDER}-{idx:06d}.tar` | matches `V2_ACCEPTED_PREFIXES` (`expansion-`) ✓ |
| no pairs | selftest asserts `not any(".img1.jpg" in n)` | classifier reads it as `single` ✓ |

Because `ShardWriter.add()` emits the jpeg and the meta together, **`n_img == n_img_meta` for every
well-formed expansion tar** — so the 7B's `n_img_meta` and AIM/V-JEPA2's `n_img` agree in practice.
The C9 divergence documented above only bites on a *malformed* tar, and there each extractor now
reconciles correctly against its own decode instead of quarantining good shards.

One consequence worth noting for the manifest bridge, not for this patch: the writer sets
`CROP_VERSION = 0` ("native verbatim, no crop logic applied"), the same amendment the `mapillary_sequence`
lane uses — so the expansion frames are `crop_version=0`, not `2`.
