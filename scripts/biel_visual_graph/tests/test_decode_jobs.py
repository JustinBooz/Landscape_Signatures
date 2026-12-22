"""Upload validation / orientation / crop transform, the coordinate boundary, the job store and JPEG metadata stripping (CPU, synthetic)."""
import io, json, sys, time
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = ['/home/jubooz/landscape_signatures/graph_pipeline/attention_lane', '/home/jubooz/landscape_signatures/scripts/biel_visual_graph']
from biel_visual_graph import decode as DC, maps as MP
from PIL import Image


def jpeg(w=800, h=600, exif=None, color=(10, 120, 200)):
    im = Image.new('RGB', (w, h), color); arr = np.asarray(im).copy(); arr[: h // 4, : w // 3] = (250, 10, 10); im = Image.fromarray(arr); b = io.BytesIO()
    if exif is not None: im.save(b, 'JPEG', quality=92, exif=exif)
    else: im.save(b, 'JPEG', quality=92)
    return b.getvalue()


def test_refuses_non_images_animations_and_bombs():
    for data, code in ((b'', 'empty_upload'), (b'not an image at all', 'not_an_image')):
        with pytest.raises(DC.Unsupported) as e: DC.validate(data)
        assert e.value.code == code
    frames = [Image.new('RGB', (100, 100), c) for c in ((255, 0, 0), (0, 255, 0))]; b = io.BytesIO(); frames[0].save(b, 'GIF', save_all=True, append_images=frames[1:])
    with pytest.raises(DC.Unsupported) as e: DC.validate(b.getvalue())
    assert e.value.code in ('format_not_supported', 'not_a_still_image')
    b = io.BytesIO(); frames[0].save(b, 'PNG', save_all=True, append_images=frames[1:])        # animated PNG
    with pytest.raises(DC.Unsupported) as e: DC.validate(b.getvalue())
    assert e.value.code == 'not_a_still_image'
    big = io.BytesIO(); Image.new('L', (9000, 9000)).save(big, 'PNG')                             # 81 MP, tiny file: a decompression bomb
    with pytest.raises(DC.Unsupported) as e: DC.validate(big.getvalue())
    assert e.value.code == 'too_many_pixels'
    with pytest.raises(DC.Unsupported) as e: DC.validate(jpeg()[:2000])                           # truncated
    assert e.value.code == 'truncated_or_corrupt'
    with pytest.raises(DC.Unsupported) as e: DC.validate(jpeg(40, 40))
    assert e.value.code == 'bad_dimensions'


def test_exif_orientation_is_applied_and_recorded_gps_never_read():
    ex = Image.Exif(); ex[274] = 6
    gps = Image.Exif(); gps[274] = 6; gps[0x8825] = {1: 'N', 2: (46.0, 8.0, 0.0), 3: 'E', 4: (7.0, 15.0, 0.0)}
    chw1, r1 = DC.analyse_upload(jpeg(exif=ex)); chw2, r2 = DC.analyse_upload(jpeg(exif=gps))
    assert r1['orientation'] == dict(exif_orientation=6, applied=True, op='rotate_270') and r1['upright_wh'] == [600, 800]
    assert np.array_equal(chw1, chw2) and r1['pixel_sha256'] == r2['pixel_sha256']              # GPS content changes nothing
    chw0, r0 = DC.analyse_upload(jpeg()); assert r0['orientation']['applied'] is False and r0['upright_wh'] == [800, 600]


def test_canonical_crop_matches_the_frozen_decode_rule():
    sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/cloud/biel')
    import pixels
    for w, h in ((800, 600), (518, 518), (300, 1000), (4000, 3000)):
        data = jpeg(w, h); a, _, _ = pixels.decode(data); b, _ = DC.canonical(Image.open(io.BytesIO(data)).convert('RGB'))
        assert np.array_equal(a, b)


def test_transform_is_invertible_and_grid_is_registered():
    for w, h in ((800, 600), (600, 800), (518, 518), (1234, 517)):
        t = DC.transform(w, h); xy = np.array([[0, 0], [517, 517], [100.5, 300.25]]); back = DC.image_to_crop(DC.crop_to_image(xy, t), t)
        assert np.allclose(back, xy, atol=1e-9)
    assert DC.EDGES[0] == 0 and DC.EDGES[-1] == 518 and len(DC.EDGES) == 34 and DC.cell_box(0, 0) == [0, 0, 16, 16]
    assert DC.upload_seed_row('f' * 64) == int('f' * 15, 16)


def test_coordinates_against_an_independent_oracle():
    fp = dict(e_min=2579152.75, n_min=1213866.125, e_max=2594152.75, n_max=1228866.125)
    es = np.array([fp['e_min'], fp['e_max'], 2586652.75, 2600000.0]); ns = np.array([fp['n_min'], fp['n_max'], 1221366.125, 1200000.0])
    lon, lat = MP.to_wgs84(es, ns); lo2, la2 = MP.swisstopo_approx(es, ns)
    dx = (lon - lo2) * 111320 * np.cos(np.radians(lat)); dy = (lat - la2) * 110540; assert np.hypot(dx, dy).max() < 2.0   # the approximate formula is good to about 1 m
    e2, n2 = MP.to_lv95(lon, lat); assert np.abs(e2 - es).max() < 1e-2 and np.abs(n2 - ns).max() < 1e-2   # round trip measured 1.2 mm (pyproj inverse); camera positions are metre-level
    box, clipped = MP.bbox_lv95([2500000, 1100000, 2510000, 1110000], 'EPSG:2056', fp); assert box is None and clipped
    box, clipped = MP.bbox_lv95([2585000, 1220000, 2600000, 1230000], 'EPSG:2056', fp); assert clipped and box == (2585000.0, 1220000.0, fp['e_max'], fp['n_max'])


def test_job_store_keys_expiry_recovery_and_bounds(tmp_path):
    import jobs as JB
    st = JB.JobStore(tmp_path, retention_s=60, queue_max=2); jid, key = st.create(b'x' * 10, {})
    assert st.get(jid, key)['status'] == 'queued' and st.get(jid, 'wrong') is None and st.get('nope', key) is None
    st.create(b'y', {})
    with pytest.raises(OverflowError): st.create(b'z', {})
    st.update(jid, status='running'); st2 = JB.JobStore(tmp_path, retention_s=60, queue_max=2); assert st2.get(jid, key)['status'] == 'queued'   # recovered, never partial success
    s = st2._read(jid); s['expires'] = time.time() - 1; st2._write(s); assert st2.sweep() == 1
    assert st2.get(jid, key)['status'] == 'expired' and not (tmp_path / 'jobs' / jid).exists()
    j2, k2 = st2.create(b'w', {}); assert st2.cancel(j2, k2)['status'] == 'cancelled' and not (tmp_path / 'jobs' / j2).exists() and st2.get(j2, k2)['status'] == 'cancelled'


def test_strip_jpeg_metadata_removes_exif_only():
    import engine as EN
    ex = Image.Exif(); ex[274] = 6; ex[0x010F] = 'CameraMaker'; data = jpeg(exif=ex); out = EN.strip_jpeg_metadata(data)
    assert b'Exif' in data and b'Exif' not in out and b'CameraMaker' not in out
    a = np.asarray(Image.open(io.BytesIO(data))); b = np.asarray(Image.open(io.BytesIO(out))); assert np.array_equal(a, b)
