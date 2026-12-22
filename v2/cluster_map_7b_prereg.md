# DINOv3-7B community map with independent-family annotation

**Status:** REGISTERED 2026-09-23

**User objective:** map the DINOv3-7B clusters so that 7B supplies the principal structure and
cross-family models validate that structure without constraining it.

## Standing

This is a descriptive map of the existing 7B reference Leiden partition, not a new clustering, region
instrument, signature gate or candidate list. Every effective 7B community (minimum 100 rows) is included.
No cross-family statistic may remove, merge, split, reorder, recolour or geographically reshape a 7B
community.

The roles are fixed:

- **Primary structure:** DINOv3-7B `native4096`, Leiden k = 100, SNN Jaccard, resolution 1.0, seed 0.
- **Primary independent-family annotation:** V-JEPA2. Report its per-community recovery across source,
  camera and FOV strata from s07j, plus the existing per-community V-JEPA2 co-association.
- **Within-family reinforcement:** DINOv3-ViT-L, reported separately and never presented as independent-
  family confirmation.
- **One-directional falsifier:** AIM-7B. Its existing per-community co-association is a badge only. It may
  indicate a mode that survives the deliberately weaker control, but it cannot positively admit a 7B mode.

## Geographic aggregation

Use the registered adaptive partition in `v2/partition/`. Count full-corpus 7B memberships per adaptive
cell. Sub-floor Leiden fragments remain in the cell denominator and are reported as excluded from the
effective-community numerator. For every cell emit:

- effective-row coverage;
- the five most prevalent 7B communities, their counts and frame shares;
- normalized effective-community entropy;
- the community-size-weighted V-JEPA2 cross-source recovery and capture-separation gap;
- the corresponding ViT-L within-family quantities.

The national overview contains four aligned panels: the dominant 7B community, dominance share, the
composition-weighted V-JEPA2 cross-source recovery, and its capture-separation gap. Validation is therefore
visible beside the 7B map rather than encoded into the mapped identity.

## Display identity

Community order is decreasing 7B community size, with cluster id as the tie break. Community colour is
derived only from the first three deterministically oriented principal components of the 7B medoid
embeddings. Cross-family measurements are forbidden inputs to both order and colour.

The complete atlas contains every effective community in that order. Each panel maps the community's share
of frames in every adaptive cell, scaled within that community, and prints numeric validation annotations.
No names are invented.

## Known-answer certification

Production requires exact tests for:

1. frame-to-cell by community counts against explicit enumeration;
2. fragment exclusion from the numerator while retaining the full cell denominator;
3. deterministic top-five selection and tie breaking;
4. exact composition-weighted support with missing support excluded and coverage reported;
5. identical order and colour when validation inputs are arbitrarily permuted;
6. the registered partition marker and full row-count identity.

The marker pins this registration and the implementation. Production refuses stale certification or a
stale partition marker.

## Outputs

Under `graph_pipeline/outputs_v2_7b/cluster_map_7b/`:

- `clusters.parquet`: all effective 7B communities, 7B display identity and validation annotations;
- `cells.parquet`: adaptive-cell composition and validation fields;
- `overview.png` and `overview.pdf`;
- `cluster_atlas.pdf` and `cluster_atlas_preview.png`;
- `summary.json` and `report.md`.

These artifacts remain internal analysis products. The public website stays frozen.
