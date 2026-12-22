"""g2 visual enrichment (bvg-visual-v1): capture identity against teacher_core.reduce_attention, refusals, known-answer links and fields,
parts-only coarsening, codebook labels, upload work dirs and the optional routes. CPU only."""
import hashlib, json, shutil, sys, types
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = ['/home/jubooz/landscape_signatures/graph_pipeline/attention_lane', '/home/jubooz/landscape_signatures/scripts/biel_visual_graph', '/home/jubooz/landscape_signatures/scripts/cloud/biel']
import attention_fields as AF
from biel_visual_graph import graph as G, retrieval as RT

torch = pytest.importorskip('torch')
D = 1024; NPRE = AF.NPRE; NP = AF.NP


# ------------------------------------------------------------------------------------------------------------------------- synthetic inputs
class FakeTower:
    """Tower stand-in: fixed per-layer q / k (1, H, 1094, d) with head-dependent prefix mass, and the per-block attention scale."""
    def __init__(self, seed=0, H=4, d=16, prefix_bias=3.0):
        g = torch.Generator().manual_seed(seed); self.qk, self.scale = {}, {}
        for L in AF.LAYERS:
            q = torch.randn(1, H, NPRE + NP, d, generator=g); k = torch.randn(1, H, NPRE + NP, d, generator=g)
            for h in range(H): k[0, h, :NPRE] += prefix_bias * (h / max(H - 1, 1)) * q[0, h].mean(0)   # prefix mass differs by head and query
            self.qk[L] = (q, k); self.scale[L - 1] = 1.0 / d ** 0.5 * 2.0
    def forward(self, x, check=False): return dict(qk=self.qk)


class StructuredTower(FakeTower):
    """Head 0: queries of even blocks put most mass on the prefix and attend to their own block; head 1: every query attends to the next
    block with no prefix mass. Teacher order weights both heads equally; head-mean-first order down-weights head 0 in even blocks."""
    def __init__(self, blocks):
        self.qk, self.scale = {}, {}; b = np.asarray(blocks); d = 9; H = 2
        q = torch.zeros(1, H, NPRE + NP, d); k = torch.zeros(1, H, NPRE + NP, d); k[0, :, :NPRE, 8] = 1.0
        for i in range(NP):
            k[0, :, NPRE + i, b[i]] = 1.0; q[0, 0, NPRE + i, b[i]] = 6.0; q[0, 1, NPRE + i, (b[i] + 1) % 8] = 6.0
            if b[i] % 2 == 0: q[0, 0, NPRE + i, 8] = 12.0
        for L in AF.LAYERS: self.qk[L] = (q.clone(), k.clone()); self.scale[L - 1] = 1.0


def crop(seed=0): return np.random.default_rng(seed).integers(0, 256, (3, 518, 518), dtype=np.uint8)


def fake_engine(**kw): return types.SimpleNamespace(tower=FakeTower(**kw), CP=None, device='cpu')


def labels(seed=0):
    g = np.random.default_rng(seed); lab = g.integers(-1, 8, NP); lab[lab == 3] = -1   # one part absent, some cells unlabelled
    return lab


def wrong_order(eng):
    """The pre-g2 example capture: head-mean softmax first, then conditioned on patch keys (not the teacher's definition)."""
    out = []
    for L in AF.LAYERS:
        q, k = eng.tower.qk[L]; A = torch.softmax((q[0] @ k[0].transpose(-1, -2)) * eng.tower.scale[L - 1], -1).mean(0); P = A[NPRE:, NPRE:]
        out.append((P / P.sum(1, keepdim=True)).numpy())
    return np.stack(out).astype(np.float32)


def feats(seed, k):
    g = np.random.default_rng(seed); F = g.normal(size=(k, D)); return F / np.linalg.norm(F, axis=1, keepdims=True)


def vocab(n=40, seed=7):
    T = feats(seed, n).astype(np.float32); return T, [f'term {i:02d}' for i in range(n)]


def trow(slot_map, F, depth=None):
    s = np.asarray(slot_map).reshape(-1); v = F[s].astype(np.float32); q, _ = RT.quantize(v / np.linalg.norm(v, axis=1, keepdims=True))
    return dict(al_q=q, support33=np.ones(NP), slot=s, E=np.ones(64, bool), U=np.zeros(64, bool), C=np.zeros(64, bool), invalid=np.zeros(64, bool),
                cell_depth=np.full((33, 33), 12.0) if depth is None else depth, cell_valid=np.ones((33, 33)))


def halves(top=0, bottom=4):
    m = np.full((33, 33), bottom); m[:16] = top; return m


def top_bottom_attention():
    """Known answer: every top patch attends only (uniformly) to the bottom half; every bottom patch uniformly to all patches."""
    m = halves().reshape(-1); top, bot = np.flatnonzero(m == 0), np.flatnonzero(m == 4); P = np.zeros((NP, NP), np.float32)
    P[np.ix_(top, bot)] = 1.0 / len(bot); P[bot] = 1.0 / NP
    return np.stack([P] * 4), top, bot


def stored_of(P, slot):
    """The teacher's stored layer-12 slot attention of attention P (same estimator as reduce_attention)."""
    counts = np.array([(slot == s).sum() for s in range(8)], np.float64); pp = np.zeros((8, 8))
    for a in range(8):
        for b in range(8):
            if counts[a]: pp[a, b] = P[1][slot == a][:, slot == b].sum(1).mean()
    return pp, counts


CLS4 = dict(normal=np.zeros(NP, int), horizon=np.full(NP, 3), tier=np.zeros(NP, int))


# ---------------------------------------------------------------------------------------------------------------------------------- capture
def test_capture_matches_teacher_reduce_attention_on_identical_q_k():
    from teacher_core import reduce_attention
    eng = fake_engine(); chw = crop(); cap = AF.capture_attention(eng, chw); lab = labels()
    assert cap['pp'].shape == (4, NP, NP) and cap['pp'].dtype == np.float16 and cap['cls'].shape == (4, NP) and list(cap['layers']) == list(AF.LAYERS)
    assert str(cap['pixel_sha256']) == hashlib.sha256(chw.tobytes()).hexdigest()
    P = AF.validate_attention(cap, hashlib.sha256(chw.tobytes()).hexdigest())
    for li, L in enumerate(AF.LAYERS):
        q, k = eng.tower.qk[L]; ref = reduce_attention(q[0], k[0], eng.tower.scale[L - 1], lab); counts = ref['counts'].numpy(); present = [s for s in range(8) if counts[s] > 0]
        W = AF.aggregate(P[li], [np.flatnonzero(lab == s) for s in present])[1]
        assert np.abs(W - ref['pp'].numpy()[np.ix_(present, present)]).max() < AF.IDENTITY_TOL
        cp = np.array([cap['cls'][li][lab == s].sum() for s in present]); assert np.abs(cp - ref['cls_part_heads'].numpy().mean(0)[present]).max() < 1e-6


def test_local_worker_backfills_only_attention_matching_the_saved_teacher(tmp_path):
    from PIL import Image
    import teacher_worker as TW
    chw = crop(); digest = hashlib.sha256(chw.tobytes()).hexdigest(); eng = fake_engine()
    P = AF.validate_attention(AF.capture_attention(eng, chw), digest)
    pp, counts = stored_of(P, labels())
    work = tmp_path / 'work'; work.mkdir()
    Image.fromarray(chw.transpose(1, 2, 0)).save(work / 'crop.png')
    np.savez(work / 'teacher.npz', labels=np.stack([labels()] * 4).astype(np.uint8),
             pp=np.stack([pp] * 4), counts=np.stack([counts] * 4))
    (work / 'teacher.json').write_text(json.dumps(dict(kind='upload', status='measured', decode=dict(pixel_sha256=digest))))
    assert TW.backfill_attention(eng, work) < AF.CONSISTENCY_TOL
    with np.load(work / 'attention.npz', allow_pickle=False) as z:
        assert AF.validate_attention(dict(z), digest).shape == (4, NP, NP)
    (work / 'attention.npz').unlink()
    np.savez(work / 'teacher.npz', labels=np.stack([labels()] * 4).astype(np.uint8),
             pp=np.stack([pp] * 4), counts=np.stack([counts + 1] * 4))
    with pytest.raises(ValueError, match='part labels'):
        TW.backfill_attention(eng, work)
    assert not (work / 'attention.npz').exists()


def test_capture_refuses_a_wrong_crop_shape_or_dtype():
    for bad in (np.zeros((3, 518, 518), np.float32), np.zeros((518, 518, 3), np.uint8), np.zeros((3, 512, 512), np.uint8)):
        with pytest.raises(ValueError): AF.capture_attention(fake_engine(), bad)


def test_genuineness_accepts_the_teacher_definition_and_refuses_the_pre_g2_order():
    """The check discriminates: the teacher-order capture agrees to arithmetic, the head-mean-first capture is beyond tolerance."""
    from teacher_core import reduce_attention
    lab = np.repeat(np.arange(8), [137, 136, 136, 136, 136, 136, 136, 136]); eng = types.SimpleNamespace(tower=StructuredTower(lab), CP=None, device='cpu')
    q, k = eng.tower.qk[12]; ref = reduce_attention(q[0], k[0], eng.tower.scale[11], lab)
    stored, counts = ref['pp'].numpy(), ref['counts'].numpy()
    good = AF.validate_attention(AF.capture_attention(eng, crop()), hashlib.sha256(crop().tobytes()).hexdigest())
    assert AF.genuineness(good, lab, stored, counts) < AF.IDENTITY_TOL
    assert AF.genuineness(wrong_order(eng), lab, stored, counts) > AF.CONSISTENCY_TOL


def test_genuineness_refuses_labels_that_do_not_match_the_stored_counts():
    P, top, bot = top_bottom_attention(); slot = halves().reshape(-1); pp, counts = stored_of(P, slot); counts2 = counts.copy(); counts2[0] += 1
    with pytest.raises(ValueError, match='part labels'): AF.genuineness(P, slot, pp, counts2)


@pytest.mark.parametrize('mutate,msg', [
    (lambda z: z.pop('cls'), 'cls missing'), (lambda z: z.update(layers=np.array([6, 12, 18, 23])), 'layers'),
    (lambda z: z.update(pp=z['pp'][:, :10]), 'shapes'), (lambda z: z.update(pixel_sha256=np.array('0' * 64)), 'another crop'),
    (lambda z: z['pp'].__setitem__((0, 0, 0), -1.0), 'negative'), (lambda z: z.update(pp=(z['pp'] * 1.5).astype(np.float16)), 'conditional'),
    (lambda z: z['pp'].__setitem__((1, 2, 3), np.inf), 'non-finite')])
def test_validate_attention_refuses_malformed_or_foreign_captures(mutate, msg):
    chw = crop(); cap = AF.capture_attention(fake_engine(), chw); cap['pp'] = cap['pp'].copy(); mutate(cap)
    with pytest.raises(ValueError, match=msg): AF.validate_attention(cap, hashlib.sha256(chw.tobytes()).hexdigest())


# ---------------------------------------------------------------------------------------------------------------------- visualization
def test_known_answer_links_sent_and_received_fields():
    F = feats(1, 8); T, terms = vocab(); t = trow(halves(), F); P, top, bot = top_bottom_attention(); slot = halves().reshape(-1); pp, counts = stored_of(P, slot)
    v = AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image=dict(kind='test'), attention=P, stored_pp=pp, stored_counts=counts, capture='used')
    assert v['attention']['status'] == 'measured' and v['attention']['consistency']['passed'] and v['attention']['capture'] == 'used'
    for L in ('1', '2', '3'):
        lv = v['levels'][L]; ids = [n['id'] for n in lv['nodes']]; assert len(ids) == 2
        a, b = (0, 1) if lv['nodes'][0]['y'] < lv['nodes'][1]['y'] else (1, 0)
        for li in range(4):
            M = np.asarray(lv['links_by_layer'][li]['mass']); Dn = np.asarray(lv['links_by_layer'][li]['density'])
            assert M[a, b] == pytest.approx(1.0, abs=1e-5) and M[a, a] == pytest.approx(0.0, abs=1e-6)
            assert M[b, a] == pytest.approx(len(top) / NP, abs=1e-5) and M[b, b] == pytest.approx(len(bot) / NP, abs=1e-5)
            assert Dn[a, b] == pytest.approx(NP / len(bot), rel=1e-3)
        sent = np.frombuffer(__import__('base64').b64decode(lv['nodes'][a]['sent'][1]), np.uint8).reshape(33, 33)
        assert sent[25:].mean() > 200 and sent[:12].mean() < 10          # the top node sends its attention to the bottom half
    rec = np.frombuffer(__import__('base64').b64decode(v['fields']['received']['by_layer'][0]), np.uint8).reshape(33, 33)
    assert rec[25:].mean() > rec[:12].mean()                            # the bottom half receives more
    assert v['levels']['3']['nodes'][0]['parent'].startswith('p2.') and v['levels']['1']['nodes'][0]['children']
    AF.finite_json(v)


def test_parts_only_mode_coarsens_the_stored_part_attention_exactly():
    F = feats(2, 8); T, terms = vocab(); slot_map = np.repeat(np.repeat(np.arange(8).reshape(2, 4), [16, 17], 0), [8, 8, 8, 9], 1)
    t = trow(slot_map, F); g = np.random.default_rng(3); P = g.random((NP, NP)).astype(np.float32); P /= P.sum(1, keepdims=True); P4 = np.stack([P] * 4)
    pp, counts = stored_of(P4, slot_map.reshape(-1))
    v = AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image=dict(kind='test'), stored_pp=pp, stored_counts=counts, capture='not_stored')
    assert v['attention']['status'] == 'parts_only' and v['attention']['layers_available'] == [12] and v['fields']['received']['by_layer'] is None
    full = AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image=dict(kind='test'), attention=P4, stored_pp=pp, stored_counts=counts, capture='used')
    for L in ('1', '2', '3'):
        a = np.asarray(v['levels'][L]['links_by_layer'][1]['mass']); b = np.asarray(full['levels'][L]['links_by_layer'][1]['mass'])
        assert np.abs(a - b).max() < 1e-4                               # coarsened stored attention == aggregated patch attention
        assert all(x is None for i, x in enumerate(v['levels'][L]['links_by_layer']) if i != 1)
    assert all(x is None for x in v['levels']['4']['links_by_layer']) and all(n['sent'] is None for n in v['levels']['4']['nodes'])


def test_unavailable_without_any_attention_and_capture_state_must_match():
    F = feats(3, 8); T, terms = vocab(); t = trow(halves(), F)
    v = AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image=dict(kind='test'), capture='absent')
    assert v['attention']['status'] == 'unavailable' and all(x is None for L in v['levels'].values() for x in L['links_by_layer'])
    with pytest.raises(ValueError, match='capture state'): AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image={}, capture='used')
    P, _, _ = top_bottom_attention()
    with pytest.raises(ValueError, match='capture state'): AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image={}, attention=P, capture='absent')


def test_refused_genuineness_raises_for_attention_of_another_image():
    F = feats(4, 8); T, terms = vocab(); t = trow(halves(), F); P, _, _ = top_bottom_attention(); slot = halves().reshape(-1)
    g = np.random.default_rng(5); Q = g.random((NP, NP)).astype(np.float32); Q /= Q.sum(1, keepdims=True); pp, counts = stored_of(np.stack([Q] * 4), slot)
    with pytest.raises(ValueError, match='attention refused'): AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image={}, attention=P, stored_pp=pp, stored_counts=counts, capture='used')


def test_codebook_labels_attributes_and_words():
    F = feats(5, 8); T, terms = vocab(); dep = np.where(np.arange(33)[:, None] < 16, 5.0, 40.0) * np.ones((1, 33)); t = trow(halves(), F, dep)
    normal = np.where(halves().reshape(-1) == 0, 3, 1); horizon = np.where(halves().reshape(-1) == 0, 0, 1); horizon[:33] = 3; tier = np.where(halves().reshape(-1) == 0, 0, 2)
    v = AF.build_visualization(t, normal, horizon, tier, T, terms, dict(kind='test'), capture='absent')
    n_top, n_bot = sorted(v['levels']['3']['nodes'], key=lambda n: n['y'])
    assert set(n_top['facing']) == {'sideways', 'up', 'down', 'towards'} and n_top['facing']['towards'] == 1.0 and n_bot['facing']['up'] == 1.0
    assert set(n_top['horizon']) == {'above', 'below', 'straddles'} and n_top['horizon']['above'] == 1.0 and n_bot['horizon']['below'] == 1.0
    assert set(n_top['tiers']) == {'metric', 'rough', 'order_only', 'no_depth'} and n_bot['tiers']['order_only'] == n_bot['cells']
    assert n_top['depth_m'] == 5.0 and n_bot['depth_m'] == 40.0 and n_top['share'] + n_bot['share'] == pytest.approx(1.0)
    best = int(np.argmax(T @ F[0])); assert n_top['words_strongest'][0]['t'] == terms[best]   # the strongest word is the measured nearest term
    assert all(w['t'] in terms for n in v['levels']['3']['nodes'] for w in n['words_specific'])
    assert set(w['term'] for w in v['fields']['words']) <= set(AF.DISPLAY_WORD_PROBES)
    assert len(v['fields']['words']) <= AF.N_WORDS
    assert all(w['term'] in terms for w in v['fields']['words'])


def test_finite_json_refuses_nan():
    with pytest.raises(ValueError): AF.finite_json(dict(x=float('nan')))


# ----------------------------------------------------------------------------------------------------------------------------- upload work
WORK = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/service_eng/jobs/o05__YexQ5ycmjSCH3nUsURYr04iUe9Q/work')
G2 = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/fixtures_g2')


@pytest.mark.skipif(not (WORK / 'teacher.npz').exists(), reason='engineering upload not on this machine')
def test_upload_work_dir_absent_refused_and_used(tmp_path):
    import pandas as pd
    terms = pd.read_parquet('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/vocabulary.parquet', columns=['term']).term.tolist()
    T = np.load('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/text_patch_matrix.npy').astype(np.float32); T /= np.linalg.norm(T, axis=1, keepdims=True)
    w = tmp_path / 'work'; w.mkdir()
    for f in ('teacher.npz', 'teacher.json', 'graph.json', 'crop.png'): shutil.copy(WORK / f, w / f)
    v = AF.visualization_for_work(w, T, terms); assert v['attention']['status'] == 'parts_only' and v['attention']['capture'] == 'absent'
    px = json.loads((w / 'teacher.json').read_text())['decode']['pixel_sha256']
    old = np.load('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/examples_attention/o05__YexQ5ycmjSCH3nUsURYr04iUe9Q.npz')   # pre-g2 order
    np.savez(w / 'attention.npz', pp=old['pp'], cls=old['cls'], layers=old['layers'], pixel_sha256=np.array(px))
    v = AF.visualization_for_work(w, T, terms); assert v['attention']['capture'] == 'refused' and 'differs from the teacher' in v['attention']['capture_note'] and v['attention']['status'] == 'parts_only'
    cap = G2 / 'upload_attention_o05.npz'
    if cap.exists():                                                    # teacher-order capture of this crop (certify_attention.py --upload, CPU)
        shutil.copy(cap, w / 'attention.npz'); v = AF.visualization_for_work(w, T, terms)
        assert v['attention']['capture'] == 'used' and v['attention']['status'] == 'measured' and v['attention']['consistency']['max_abs_difference'] < 1e-3


# ---------------------------------------------------------------------------------------------------------------------------------- routes
def test_routes_register_on_the_service_app_and_use_its_accessors():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import api_visual as AV
    calls = []
    class E:
        def visualization_upload(self, work): calls.append(('u', work)); return dict(contract=AF.CONTRACT, kind='upload')
        def visualization_image(self, ref): calls.append(('i', ref)); return dict(contract=AF.CONTRACT, kind='image')
        def match_fields(self, sid, rank, owner): calls.append(('m', sid, rank, owner)); return dict(contract=AF.CONTRACT, kind='match')
    class Nope(Exception): pass
    app = FastAPI()
    @app.exception_handler(Nope)
    def _n(request, e): from fastapi.responses import JSONResponse; return JSONResponse(status_code=404, content=dict(error=dict(code='unknown_upload')))
    def completed(job, key):
        if key != 'k': raise Nope()
        return f'/w/{job}'
    paths = AV.register(app, '/api/biel/v1', lambda: E(), lambda r: None, completed, lambda sid, key: f'owner:{key}')
    c = TestClient(app)
    r = c.get('/api/biel/v1/uploads/J1/visualization', headers={'X-Upload-Key': 'k'}); assert r.status_code == 200 and r.json()['kind'] == 'upload' and r.headers['cache-control'] == 'private, no-store'
    assert c.get('/api/biel/v1/uploads/J1/visualization', headers={'X-Upload-Key': 'bad'}).status_code == 404
    assert c.get('/api/biel/v1/images/abc/visualization').json()['kind'] == 'image'
    assert c.get('/api/biel/v1/matches/S1/3/fields', headers={'X-Upload-Key': 'k'}).json()['kind'] == 'match' and calls[-1] == ('m', 'S1', 3, 'owner:k')
    with pytest.raises(RuntimeError): AV.register(app, '/api/biel/v1', lambda: E(), lambda r: None, completed, lambda s, k: None)
    assert len(paths) == 3


def test_routes_are_compatible_with_the_current_service_module():
    """Registers on the live api.py app object in-process (the file is not edited): its accessors exist with the expected signatures."""
    import inspect, importlib
    import api_visual as AV
    AP = importlib.import_module('api')
    for name, args in (('eng', []), ('limit', ['request']), ('completed_work', ['job_id', 'key']), ('owner_of', ['sid', 'key'])):
        assert list(inspect.signature(getattr(AP, name)).parameters)[:len(args)] == args
    if not any(getattr(r, 'path', '').endswith('/visualization') for r in AP.app.router.routes):
        AV.register(AP.app, AP.PREFIX, AP.eng, AP.limit, AP.completed_work, AP.owner_of)
    from fastapi.testclient import TestClient
    AP.STATE.update(engine=None, error=None)
    assert TestClient(AP.app).get(f'{AP.PREFIX}/images/x/visualization').status_code == 503   # not_ready through the service's own accessor


# ---------------------------------------------------------------------------------------------------------------------------------- schema
def test_payloads_match_the_published_schema_and_violations_are_caught():
    import copy, visual_schema as VS
    F = feats(6, 8); T, terms = vocab(); t = trow(halves(), F); P, _, _ = top_bottom_attention(); slot = halves().reshape(-1); pp, counts = stored_of(P, slot)
    for v in (AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image=dict(kind='upload', pixel_sha256='0' * 64), attention=P, stored_pp=pp, stored_counts=counts, capture='used'),
              AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image=dict(kind='reference', reference_id='r', crop_url='/x'), stored_pp=pp, stored_counts=counts, capture='not_stored'),
              AF.build_visualization(t, **CLS4, Tm=T, terms=terms, image=dict(kind='upload'), capture='absent')):
        v = json.loads(AF.finite_json(v)); assert VS.validate(v, VS.VISUALIZATION) == []
        for mutate in (lambda o: o.pop('levels'), lambda o: o['attention'].update(status='guessed'), lambda o: o['fields']['words'].append(dict(term='x', field='AA')),
                       lambda o: o['levels']['3']['nodes'][0].update(extra=1), lambda o: o['levels']['3']['nodes'][0]['facing'].update(towards_camera=1.0) if o['levels']['3']['nodes'][0]['facing'] else o.update(layers=[12])):
            w = copy.deepcopy(v); mutate(w); assert VS.validate(w, VS.VISUALIZATION) != []


@pytest.mark.skipif(not G2.exists(), reason='g2 fixtures not on this machine')
def test_real_fixtures_match_the_schema():
    import visual_schema as VS
    files = sorted(G2.glob('*.json')); assert files
    for p in files:
        o = json.loads(p.read_text()); assert VS.validate(o, VS.kind_of(o)) == [], p.name


@pytest.mark.skipif(not (WORK / 'teacher.npz').exists() or not (G2 / 'upload_attention_o05.npz').exists(), reason='engineering upload or g2 capture not on this machine')
def test_upload_cache_rebuilds_when_a_capture_arrives_by_rename_with_an_old_mtime(tmp_path):
    import os, pandas as pd, engine as EN
    terms = pd.read_parquet('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/vocabulary.parquet', columns=['term']).term.tolist()
    T = np.load('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/text_patch_matrix.npy').astype(np.float32); T /= np.linalg.norm(T, axis=1, keepdims=True)
    w = tmp_path / 'work'; w.mkdir(); stub = types.SimpleNamespace(Tm=T, terms=terms)
    for f in ('teacher.npz', 'teacher.json', 'graph.json', 'crop.png'): shutil.copy(WORK / f, w / f)
    assert EN.Engine.visualization_upload(stub, w)['attention']['capture'] == 'absent'
    tmp = tmp_path / 'attention.tmp.npz'; shutil.copy(G2 / 'upload_attention_o05.npz', tmp); os.utime(tmp, ns=(1, 1)); os.replace(tmp, w / 'attention.npz')   # older than the cache
    assert EN.Engine.visualization_upload(stub, w)['attention']['capture'] == 'used'
    assert EN.Engine.visualization_upload(stub, w)['attention']['capture'] == 'used'                                                                  # served from the cache
    (w / 'attention.npz').unlink(); assert EN.Engine.visualization_upload(stub, w)['attention']['capture'] == 'absent'
    with pytest.raises(EN.Refused): EN.Engine.visualization_upload(stub, tmp_path)
