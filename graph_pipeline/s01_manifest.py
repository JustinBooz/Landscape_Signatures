"""
Step 01: Manifest Construction
================================
Builds a manifest DataFrame with one row per image embedding.
Scans all .pt files, assigns stable image IDs, records metadata.

Output: manifest.parquet
"""

import os
import sys
import json
import glob
import time
import numpy as np
import torch
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s01_manifest")


def _detect_source(fname):
    """Map a .pt file name to (source_dataset, is_legacy).

    Legacy stems ('dataset-unified-*', 'dataset-apple-recovery-*') keep the
    exact v1 behavior so their image_ids stay byte-identical. v2-era stems
    ('corrected-<source>-*', 'expansion-*') get their source token extracted
    properly (audit V2-28) instead of collapsing to 'unknown'.
    """
    stem = fname[:-3] if fname.endswith('.pt') else fname
    if stem.startswith('corrected-'):
        toks = stem.split('-')
        if len(toks) >= 2 and toks[1] and not toks[1].isdigit():
            return f'corrected-{toks[1]}', False
        return 'unknown', False
    if stem.startswith('expansion-'):
        toks = stem.split('-')
        if len(toks) >= 2 and toks[1] and not toks[1].isdigit():
            return f'expansion-{toks[1]}', False
        return 'expansion', False
    if 'apple-recovery' in fname:
        return 'apple-recovery', True
    if 'unified' in fname:
        return 'unified', True
    return 'unknown', False


def _image_id(fname, source_dataset, is_legacy, file_index, row_idx):
    """Stable per-row id. Legacy stems keep the v1 scheme byte-identical
    (source_dataset + last dash token). Non-legacy stems use the FULL stem:
    the last dash token alone collides across corrected-<source>-* files
    (audit V2-28), the full stem is unique per file."""
    stem = fname[:-3] if fname.endswith('.pt') else fname
    if is_legacy:
        parts = stem.split('-')
        file_number = parts[-1] if parts else str(file_index)
        return f"{source_dataset}_{file_number}_{row_idx:06d}"
    return f"{stem}_{row_idx:06d}"


def _check_v2_stems(pt_files):
    """Hard-fail on v2-era stems (review C13): per the v2 register (V2-28 /
    D16), v2 manifests are built by build_corrected_manifest.py — which carries
    the image_uid/crop_version/resolve-status identity payload — NOT by s01.
    s01 silently building a manifest over corrected-*/expansion-* .pts would
    produce a lossy v2 manifest that the manifest-exists checkpoint then makes
    sticky. S01_ALLOW_V2_STEMS=1 is the explicit escape hatch
    (S01_ALLOW_UNKNOWN stays for genuinely unknown stems)."""
    def _is_v2(stem):
        return (stem.startswith(('corrected-', 'expansion-'))
                or '__corrected-' in stem or '__expansion-' in stem)
    v2 = [os.path.basename(p) for p in pt_files
          if _is_v2(os.path.basename(p)[:-3] if p.endswith('.pt')
                    else os.path.basename(p))]
    if not v2:
        return
    if os.environ.get("S01_ALLOW_V2_STEMS", "") == "1":
        logger.warning(f"S01_ALLOW_V2_STEMS=1: proceeding over {len(v2)} v2-era "
                       f"stem(s) (e.g. {v2[0]}) — the resulting manifest will "
                       f"LACK the v2 identity payload (image_uid/crop_version)")
        return
    raise RuntimeError(
        f"s01: {len(v2)} .pt file(s) have v2-era stems (corrected-*/expansion-*, "
        f"e.g. {v2[:3]}). v2 manifests must be built by build_corrected_manifest.py "
        f"(register V2-28 / D16), not s01 — s01 would drop the image_uid/"
        f"crop_version provenance chain. Set S01_ALLOW_V2_STEMS=1 to proceed "
        f"anyway (explicitly lossy).")


def _check_unknown_sources(pt_files):
    """Hard-fail on unrecognized stems (V2-28) unless S01_ALLOW_UNKNOWN=1."""
    unknown = [os.path.basename(p) for p in pt_files
               if _detect_source(os.path.basename(p))[0] == 'unknown']
    if not unknown:
        return
    if os.environ.get("S01_ALLOW_UNKNOWN", "") == "1":
        logger.warning(f"S01_ALLOW_UNKNOWN=1: proceeding with {len(unknown)} "
                       f"unrecognized stem(s) mapped to source_dataset='unknown' "
                       f"(e.g. {unknown[0]})")
        return
    raise RuntimeError(
        f"s01: {len(unknown)} .pt file(s) have unrecognized stems (e.g. "
        f"{unknown[:3]}) and would get source_dataset='unknown' + collision-prone "
        f"image_ids. Note: v2 manifests are built by build_corrected_manifest.py, "
        f"not s01. Set S01_ALLOW_UNKNOWN=1 to proceed anyway.")


def run():
    output_path = config.manifest_path()
    if os.path.exists(output_path):
        logger.info(f"[CHECKPOINT] Manifest already exists: {output_path}")
        df = pd.read_parquet(output_path)
        logger.info(f"  {len(df):,} rows")
        return df

    pt_files = sorted(glob.glob(os.path.join(config.PT_DIR, "*.pt")))
    logger.info(f"Found {len(pt_files)} .pt files in {config.PT_DIR}")
    _check_v2_stems(pt_files)
    _check_unknown_sources(pt_files)

    t0 = time.time()

    # ---- Pass 1: Count rows per file ----
    logger.info("Pass 1: Counting rows per file...")
    file_infos = []
    for i, pt_path in enumerate(pt_files):
        d = torch.load(pt_path, map_location='cpu', weights_only=False)
        n = d['embeddings'].shape[0]
        file_infos.append({
            'file_index': i,
            'file_path': pt_path,
            'file_name': os.path.basename(pt_path),
            'n_rows': n,
        })
        del d
        if (i + 1) % 500 == 0:
            logger.info(f"  Scanned {i + 1}/{len(pt_files)} files")

    total_rows = sum(f['n_rows'] for f in file_infos)
    logger.info(f"  Total: {total_rows:,} embeddings across {len(pt_files)} files")

    # ---- Pass 2: Build manifest ----
    logger.info("Pass 2: Building manifest with metadata...")

    records = []
    global_idx = 0

    for fi_idx, fi in enumerate(file_infos):
        pt_path = fi['file_path']
        fname = fi['file_name']
        n = fi['n_rows']

        # Determine source dataset (legacy stems byte-identical; v2 stems
        # get proper source extraction + collision-safe ids — see V2-28)
        source_dataset, is_legacy = _detect_source(fname)

        d = torch.load(pt_path, map_location='cpu', weights_only=False)
        embeddings = d['embeddings']  # bfloat16
        coords = d['coords'].numpy()  # float32 [N, 2]

        # Compute embedding norms (cast to float32 for accuracy)
        emb_f32 = embeddings.float().numpy()
        norms = np.linalg.norm(emb_f32, axis=1)

        for row_idx in range(n):
            ne = float(coords[row_idx, 0])
            nn = float(coords[row_idx, 1])

            # Reverse normalized coords to LV95
            lv95_e = (ne + 1.0) / 2.0 * (config.MAX_EASTING - config.MIN_EASTING) + config.MIN_EASTING
            lv95_n = (nn + 1.0) / 2.0 * (config.MAX_NORTHING - config.MIN_NORTHING) + config.MIN_NORTHING

            image_id = _image_id(fname, source_dataset, is_legacy,
                                 fi['file_index'], row_idx)

            records.append({
                'image_id': image_id,
                'global_index': global_idx,
                'embedding_file': fname,
                'file_index': fi['file_index'],
                'row_index_in_file': row_idx,
                'norm_easting': ne,
                'norm_northing': nn,
                'lv95_easting': lv95_e,
                'lv95_northing': lv95_n,
                'source_dataset': source_dataset,
                'embedding_norm': float(norms[row_idx]),
                'is_zero_vector': bool(norms[row_idx] < 1e-6),
                'is_low_norm': bool(norms[row_idx] < 0.1),
            })
            global_idx += 1

        del d, embeddings, emb_f32, norms, coords

        if (fi_idx + 1) % 200 == 0:
            logger.info(f"  Processed {fi_idx + 1}/{len(file_infos)} files "
                        f"({global_idx:,} rows)")

    logger.info(f"  Built {len(records):,} manifest rows")

    # ---- Create DataFrame ----
    df = pd.DataFrame(records)

    # Quality flags
    n_zero = df['is_zero_vector'].sum()
    n_low = df['is_low_norm'].sum()
    logger.info(f"  Quality: {n_zero} zero vectors, {n_low} low-norm vectors")

    # Check for duplicate coordinates (potential duplicate images)
    coord_pairs = df[['norm_easting', 'norm_northing']].round(8)
    dup_mask = coord_pairs.duplicated(keep=False)
    df['is_duplicate_coord'] = dup_mask
    n_dup = dup_mask.sum()
    logger.info(f"  Duplicate coordinates: {n_dup:,} rows "
                f"({n_dup / len(df) * 100:.1f}%)")

    # Save
    df.to_parquet(output_path + ".tmp", index=False)
    os.rename(output_path + ".tmp", output_path)

    elapsed = time.time() - t0
    logger.info(f"Manifest saved: {output_path}")
    logger.info(f"  {len(df):,} rows, {elapsed / 60:.1f} min")

    return df


if __name__ == "__main__":
    run()
