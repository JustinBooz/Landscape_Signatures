"""Bounded extraction of one existing methods photo from the released instrument.

Reads one score shard, one capture/place shard, indexed metadata and 64 sparse
cells. No fitting, population scan or photographic selection is performed.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
FLAT = Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
ROW = 6026158
UID = '727d40234d3078281a624607e1b0ebf55b437521'
OLD = ROOT / 'v2_data/cloudflare_research_pages_20260928/graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/campaign_findings_20260927/methods_assets/measured_example.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    old = json.loads(OLD.read_text())
    assert old['image_uid'] == UID and old['image_id'] == ROW
    scores_path = RELEASE / 'release/scores.json'
    scores = json.loads(scores_path.read_text())
    final = json.loads((RELEASE / 'production/final.json').read_text())
    model = scores['model']
    released = final['models'][model]
    assert released['kind'] == 'two_component'
    assert [released['config'][x] for x in ['H', 'Q', 'alpha', 'beta']] == [2048, 64, 0, 0]
    row = pq.read_table(RELEASE/'rows.parquet', filters=[('global_index', '=', ROW)]).to_pylist()
    assert len(row) == 1
    row = row[0]
    manifest = pq.read_table(ROOT/'graph_pipeline/outputs_v2_vitl/manifest.parquet',
        columns=['image_uid', 'global_index', 'source', 'lat', 'lon'],
        filters=[('global_index', '=', ROW)]).to_pylist()
    assert len(manifest) == 1 and manifest[0]['image_uid'] == UID
    capture_id = row['capture_id']
    cap = pq.read_table(RELEASE/'release/places/capture_locations.parquet',
        filters=[('capture_id', '=', capture_id)]).to_pylist()[0]
    files = scores['view_scores']['files']
    lo, hi = 0, len(files)-1
    while lo <= hi:
        mid = (lo+hi)//2
        with np.load(files[mid]['path']) as z:
            ids = z['global_index']
            if ROW < ids[0]: hi = mid-1
            elif ROW > ids[-1]: lo = mid+1
            else:
                matches = np.flatnonzero(ids == ROW)
                assert len(matches) == 1
                ix = int(matches[0])
                view = {k: z[k][ix].copy() for k in z.files}
                score_shard = Path(files[mid]['path'])
                break
    else:
        raise RuntimeError('Canonical view absent from released score shards')
    bits = int(view['support_bits'])
    assert bits == row['usable_bits'] == int(old['mask_hex'], 16)
    assert int(view['capture_id']) == capture_id
    cap_path = next(Path(x) for x in scores['capture_shards'] if Path(x).stem == f'captures_{capture_id%256:03d}')
    with np.load(cap_path) as z:
        ci = int(np.flatnonzero(z['capture_id'] == capture_id)[0])
        cap_mean = np.load(str(z['mean_path']), mmap_mode='r')[ci].copy()
        cap_variance = np.load(str(z['variance_path']), mmap_mode='r')[ci].copy()
        n_views = int(z['n_views'][ci])
    place_path = cap_path.with_suffix('.place.npz')
    with np.load(place_path) as z:
        pi = int(np.flatnonzero(z['capture_id'] == capture_id)[0])
        place_scores = z['scores'][pi].astype(float)
        assert int(z['reference_cells']) == 64
        assert not bool(z['reference_support_extrapolated'])
    axes_path = Path(released['axes']['axes'])
    with np.load(axes_path) as z:
        variance = z['scene_variance'].copy()
        scales = z['scene_scale'].copy()
    ptr = np.load(FLAT/'indptr.npy', mmap_mode='r')
    indices = np.memmap(FLAT/'indices_uint16.mmap', dtype=np.uint16, mode='r')
    values = np.memmap(FLAT/'values_uint16.mmap', dtype=np.uint16, mode='r')
    selected = [x['atom'] for x in old['selected_atoms']]
    patches = []
    pooled = np.zeros(32768, float)
    for cell in range(64):
        retained = bool(bits >> cell & 1)
        start, end = int(ptr[ROW*64+cell]), int(ptr[ROW*64+cell+1])
        ids = np.asarray(indices[start:end]).astype(int)
        strengths = np.asarray(values[start:end]).view(np.float16).astype(float)
        assert ((ids >= 0) & (ids < 32768)).all()
        top = np.argsort(-strengths)[:5] if retained else []
        current_top = [dict(atom=int(ids[i]), strength=round(float(strengths[i]), 5)) for i in top]
        assert current_top == old['patches'][cell]['top']
        selected_strengths = {str(a): float(strengths[ids == a][0]) if np.any(ids == a) else 0.0 for a in selected}
        if retained:
            np.add.at(pooled, ids, strengths/bits.bit_count())
            assert selected_strengths == old['patches'][cell]['selected']
        norm = float(np.linalg.norm(strengths)) if retained else None
        patches.append(dict(cell=cell, row=cell//8+1, column=cell%8+1,
            retained=retained, active_atoms=len(ids) if retained else None,
            selected=selected_strengths if retained else {str(a): None for a in selected},
            top=current_top, atom_ids=ids.tolist() if retained else [],
            strengths=strengths.tolist() if retained else [],
            l2_norm=norm,
            normalized_strengths=(strengths/norm).tolist() if retained and norm else []))
    vector = view['scores'].astype(float)
    info = dict(image_id=ROW, image_uid=UID, place=old['place'], source=manifest[0]['source'],
        model=model, model_kind='two_component', dictionary_atoms=32768,
        dimensions=dict(patch_content=2048, configuration=64, scene_axes=2112),
        mask_hex=hex(bits), retained=bits.bit_count(), total=64, patches=patches,
        selected_atoms=[dict(atom=a['atom'], term=a['term'], mean_strength=float(pooled[a['atom']]),
            evidence='Verbatim descriptive caption association from the existing concept atlas; not a validated atom name') for a in old['selected_atoms']],
        selected_atom_rule='Preserve the three atoms in the earlier illustrated methods example after exact retained-cell activation checks.',
        image_scores=vector[:8].tolist(), geographic_scores=place_scores[:8].tolist(),
        axis_variance=variance[:8].tolist(), axis_variance_fraction=(variance[:8]/variance.sum()).tolist(),
        axis_scale=scales[:8].tolist(), image_standard_scores=(vector[:8]/scales[:8]).tolist(),
        geographic_standard_scores=(place_scores[:8]/scales[:8]).tolist(),
        all_image_scores=vector.tolist(), all_geographic_scores=place_scores.tolist(),
        all_capture_mean_scores=cap_mean.astype(float).tolist(),
        all_capture_score_variances=cap_variance.astype(float).tolist(),
        all_axis_variance=variance.tolist(), all_axis_scale=scales.tolist(),
        axis_indexing='Zero-based array positions, ordered by frozen training scene-field variance.',
        score_precision='Released float16 view/place scores exported exactly; capture summaries float32. No fresh scoring or fitting.',
        score_meaning='Image: visual-only score from this view and its observed footprint. Geography: separate predicted score at this capture location with the same all-64-cell reference used for every place. Their support conventions differ.',
        capture=dict(id=int(capture_id), key=cap['capture_key'], source=manifest[0]['source'],
            canonical_views=n_views, view_slot=row['view_slot'],
            easting=cap['capture_e'], northing=cap['capture_n'], crs='EPSG:2056',
            latitude=manifest[0]['lat'], longitude=manifest[0]['lon'],
            capture_track=int(cap['capture_track']), in_training=bool(cap['capture_track'] == 0)),
        limits='This existing illustrative photograph belongs to the training capture track; its place prediction is not independent validation. Current masks retain 62 cells but do not certify all photographic meaning. Place-error calibration and geographic/source transfer remain qualified.',
        provenance=dict(model_identity=scores['view_scores']['identity'],
            dictionary_path='graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv',
            dictionary_reference=json.loads((ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_primary/contract.json').read_text()),
            sparse_archive_receipt=json.loads((FLAT/'complete.json').read_text()),
            score_shard=str(score_shard), score_shard_sha256=sha(score_shard),
            capture_shard=str(cap_path), place_shard=str(place_path),
            scores_receipt_sha256=sha(scores_path), axes_sha256=sha(axes_path),
            photo_sha256=old['photo_sha256'], earlier_example_sha256=sha(OLD),
            retained_cell_top5_exact_agreement=True, retained_selected_activations_exact_agreement=True,
            script='scripts/one_off/build_methods_current_example_20261009.py'))
    dest = ROOT/'webapp_v2/assets/methods-current-example.json'
    dest.write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(output=str(dest), bytes=dest.stat().st_size,
        retained=info['retained'], model=model, image_scores=info['image_scores'],
        geographic_scores=info['geographic_scores'], atoms=info['selected_atoms']), indent=2))


if __name__ == '__main__':
    main()
