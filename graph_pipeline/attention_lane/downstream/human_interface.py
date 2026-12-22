"""Input contract and importer for externally collected human judgments (registration section 10).

No judgments exist. The importer validates a supplied file against the contract, joins it to the gallery identities and
reports counts; it never generates, imputes or simulates responses. Without a valid file the status is
`human_validation: not_run`. Photograph judgments and in-place experience are separate (`judgment_setting`).
"""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

CONTRACT = {
    'version': 'human_judgment_input_v1_20260928',
    'row': 'one response of one respondent to one item under one presentation condition',
    'required_columns': {
        'study_id': 'string; the study / collection identifier',
        'construct_id': 'string; e.g. perceived_openness, perceived_enclosure, depth_layering (narrow, pre-defined)',
        'construct_wording': 'string; the verbatim question shown to the respondent (language kept)',
        'unit_type': "'image' or 'place'",
        'global_index': 'int; the native row of the photograph (unit_type image) or null',
        'image_uid': 'string; must match the corpus uid for the global_index (unit_type image) or null',
        'place_cell_id': 'int; adaptive partition cell id (unit_type place) or null',
        'response_type': "'scalar' | 'pairwise' | 'rank'",
        'response': 'number for scalar; for pairwise the chosen side (A|B); for rank the rank integer',
        'scale_min': 'number or null (scalar)', 'scale_max': 'number or null (scalar)',
        'pair_global_index_b': 'int or null; the second photograph of a pairwise item',
        'respondent_id': 'string; anonymized by the collector (salted hash); never re-identifiable here',
        'repeat_index': 'int; 0 for the first observation of this respondent x item, 1.. for repeats',
        'judgment_setting': "'photograph' (judged from the image) or 'in_place' (judged on site); never mixed in one construct analysis",
        'presentation': 'json string: device, display_size_px, crop (518 view | original), duration_s, position_in_sequence, randomization',
        'timestamp': 'ISO 8601 or null',
        'consent': "'yes' | 'no' | 'unknown'; rows without 'yes' are imported but excluded from analysis",
        'access_restriction': "'open' | 'internal' | 'restricted'",
        'provenance': 'string; collector, instrument version, file of origin'},
    'rules': ['no row is created, imputed or simulated by this project',
              'a respondent id must not be a name, email or device identifier',
              'human_validation stays not_run until a file passes validation and has >= 1 consented response',
              'transformer attention, DINO.txt words and estimated depth are never entered as responses']}


def validate(df):
    errors = []
    for c in CONTRACT['required_columns']:
        if c not in df.columns: errors.append(f'missing column {c}')
    if errors: return errors
    if not df.unit_type.isin(['image', 'place']).all(): errors.append('unit_type must be image or place')
    if not df.response_type.isin(['scalar', 'pairwise', 'rank']).all(): errors.append('response_type must be scalar, pairwise or rank')
    if not df.judgment_setting.isin(['photograph', 'in_place']).all(): errors.append('judgment_setting must be photograph or in_place')
    img = df.unit_type == 'image'
    if img.any() and (df.loc[img, 'global_index'].isna().any() or df.loc[img, 'image_uid'].isna().any()): errors.append('image rows need global_index and image_uid')
    pw = df.response_type == 'pairwise'
    if pw.any() and df.loc[pw, 'pair_global_index_b'].isna().any(): errors.append('pairwise rows need pair_global_index_b')
    sc = df.response_type == 'scalar'
    if sc.any() and not pd.to_numeric(df.loc[sc, 'response'], errors='coerce').notna().all(): errors.append('scalar responses must be numeric')
    if df.respondent_id.astype(str).str.contains('@').any(): errors.append('respondent_id looks like an email address')
    rep = pd.to_numeric(df.repeat_index, errors='coerce')
    if rep.isna().any() or (rep < 0).any(): errors.append('repeat_index must be an integer >= 0')
    return errors


def import_judgments(path, scenes):
    """Validate and join a judgment file; returns a receipt dict and the joined frame (or None)."""
    receipt = dict(contract=CONTRACT['version'], status='not_run', file=None if path is None else str(path))
    if path is None or not Path(path).exists():
        receipt['reason'] = 'no human judgment file supplied; human validation not run'; return receipt, None
    df = pd.read_parquet(path) if str(path).endswith('.parquet') else pd.read_csv(path)
    errors = validate(df)
    if errors: receipt.update(status='rejected', errors=errors); return receipt, None
    s = scenes.set_index('global_index')
    img = df[df.unit_type == 'image'].copy(); img['global_index'] = img.global_index.astype(int)
    joined = img.merge(s[['image_uid']].rename(columns={'image_uid': 'corpus_uid'}), left_on='global_index', right_index=True, how='left')
    uid_ok = (joined.corpus_uid == joined.image_uid); in_gallery = joined.corpus_uid.notna()
    consented = df.consent.astype(str).eq('yes')
    receipt.update(status='imported' if consented.sum() > 0 else 'not_run', file_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                   rows=int(len(df)), consented_rows=int(consented.sum()), respondents=int(df.respondent_id.nunique()),
                   constructs=sorted(df.construct_id.astype(str).unique().tolist()), settings=df.judgment_setting.value_counts().to_dict(),
                   image_rows_in_gallery=int(in_gallery.sum()), image_rows_uid_mismatch=int((in_gallery & ~uid_ok).sum()),
                   repeats=int((df.repeat_index.astype(float) > 0).sum()))
    if receipt['status'] == 'not_run': receipt['reason'] = 'no consented responses'
    return receipt, joined


def study_proposal():
    """Design notes for a future collection (not a run)."""
    return dict(
        constructs=['perceived openness', 'perceived enclosure', 'depth layering (number of distinct distance layers)'],
        unit='photograph (518 view as analysed) on a calibrated display; in-place judgments as a separate arm, never pooled',
        responses='7-point scalar per construct plus a pairwise comparison block for anchoring; repeated items for within-respondent reliability',
        sample_size='from a pilot: raters per image chosen so that the image-level construct mean has ICC(2,k) >= 0.75 and a 95 % interval half-width <= 0.25 scale points; then the number of images needed to bound the correlation with the instrument band shares to +-0.15 (about 170 images at r = 0.3; more if the pilot ICC is lower); no round number fixed in advance',
        analysis='image-level means with rater-level uncertainty; correlation and held-out prediction from the spatial family (band shares, log-distance statistics, horizon shares) with grouped holdouts by block; composition and axes as baselines exactly as in the incremental harness',
        ethics='consent recorded per respondent; anonymized ids by the collector; photographs shown under their providers licence terms only')
