"""The backend engine of the Biel visual-relationship tool (no HTTP): authenticated assets, upload post-analysis, graphs, two-stage search,
match evidence and the observed / model maps. api.py wraps it; tests and the certification scripts call it directly.

Assets are bound at start (refused when missing or altered): the finished export (its jf_manifest digest, every file digest through JFQuery,
vocabulary and text matrix), the pooled verdict and engineering receipt (their limitations are served in the manifest), the retrieval index
(full digests on first start, then a stat stamp; --full-verify forces digests), the bundle manifest and teacher index, the cache and the cell
store identities. The JFQuery is instantiated ONCE here, under a lock, before serving (its temporary class replacement never runs during
requests); every request path only reads shared state."""
import json, os, secrets, sys, threading, time
from collections import OrderedDict
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures')
sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane'))
from biel_visual_graph import archive as AR, graph as G, retrieval as RT, index as IX, maps as MP, modelinput as MI, decode as DC
from biel_visual_graph.common import BULK, EXPORT, PRODUCTION, IMAGES_ROOT, EXPECTED, CONTRACTS, sha_file, load_json, save_json, code_hashes, footprint, now
sys.path.insert(0, str(Path(__file__).parent))
import attention_fields as AF

STAGE1_K, STAGE1_K_MAX, PAGE_MAX, RETAIN_FOR_MAPS, SEARCH_CACHE = 300, 1000, 50, 200, 256
CAPS = dict(grid=33, crop=518, q_model=64, retrieval_budget=IX.BUDGET, retrieval_min_cells=IX.MIN_CELLS, subgraph_nodes_max=24, all_pairs_components_max=300, page_size_max=PAGE_MAX)


class Refused(Exception):
    def __init__(self, status, code, message, recovery=None): super().__init__(message); self.status, self.code, self.recovery = status, code, recovery


def stamp_check(paths, stamp_file, full):
    """Full digests once (or on request) -> stamp of (size, mtime, ctime); later starts compare the stamp. Returns the verification mode."""
    cur = {str(p): [os.stat(p).st_size, os.stat(p).st_mtime_ns, os.stat(p).st_ctime_ns] for p in paths}
    if not full and Path(stamp_file).exists() and load_json(stamp_file).get('files') == cur: return 'stat stamp (digests verified at stamp time)'
    return None


class Engine:
    def __init__(self, index_root=IX.ROOT, full_verify=False, require_full_index=True, log=print):
        self.log = log; t0 = time.time(); self.lock = threading.Lock(); self.fp = footprint()
        for name, p in (('jf_manifest', EXPORT / 'jf_manifest.json'), ('pooled', PRODUCTION / 'pooled/pooled.json'), ('receipt', PRODUCTION / 'engineering_receipt.json')):
            if not p.exists(): raise Refused(503, 'asset_missing', f'{name} missing at {p}')
            if sha_file(p) != EXPECTED[name]: raise Refused(503, 'asset_altered', f'{name} differs from the bound digest')
        self.pooled = load_json(PRODUCTION / 'pooled/pooled.json')
        man = load_json(Path(index_root) / 'manifest.json'); files = [Path(index_root) / (f'{k}.npz' if k == 'pca' else (f'{k}.parquet' if k == 'refs' else f'{k}.npy')) for k in man['files']]
        stampf = Path(index_root) / 'service_stamp.json'; mode = stamp_check(files, stampf, full_verify)
        self.index = IX.Index(index_root, verify=mode is None, require_full=require_full_index)
        if mode is None: save_json(stampf, dict(files={str(p): [os.stat(p).st_size, os.stat(p).st_mtime_ns, os.stat(p).st_ctime_ns] for p in files}, verified=now())); mode = 'full digests'
        self.index_verification = mode; self.refs = self.index.refs
        self.bundle = AR.Bundle(index_npz=BULK / 'bundle_index.npz')
        self.inputs = MI.Archived()
        from biel_field_jf.query import JFQuery
        with self.lock: self.q = JFQuery(EXPORT)
        laws = BULK / 'model_nodes_g1'; self.mm = MP.ModelMap(self.q, laws if (laws / 'manifest.json').exists() else None); self.terms, self.Tm = self.q.terms, self.q.Tm; self.cov = MP.Coverage(self.refs, self.fp)
        self.pos_of = {o: i for i, o in enumerate(self.refs.observation_id.values)}; self.pix = {p: i for i, p in enumerate(self.refs.pixel_sha256.values)}
        self.e, self.n = self.refs.camera_e.values, self.refs.camera_n.values; self.capture = self.refs.capture.values
        pn = self.index.pca_nodes; self.pca_unit = (pn / np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-12)).astype(np.float32); self.index.pca_nodes = None; del pn
        self.searches = OrderedDict(); self.slock = threading.Lock(); self._vis_cache = OrderedDict(); self._derived_cls = None; self.uploads_dir = BULK / 'service'
        self.started = time.time(); self.load_seconds = round(time.time() - t0, 1); self.code = code_hashes()
        log(f'engine ready in {self.load_seconds} s (index {self.index.n} rows, {self.index.identity["nodes"]} nodes; verification {mode})')

    # ------------------------------------------------------------------------------------------------------------------ manifest
    def manifest(self, uploads_state=None):
        fp = self.fp; lon, lat = MP.to_wgs84([fp['e_min'], fp['e_max']], [fp['n_min'], fp['n_max']])
        P = self.pooled['readings']
        return dict(api='biel-visual-graph', version=CONTRACTS['api'], contracts=CONTRACTS, served_since=self.started,
                    frame=dict(crs='EPSG:2056', footprint_lv95=[fp['e_min'], fp['n_min'], fp['e_max'], fp['n_max']], footprint_wgs84=[float(lon[0]), float(lat[0]), float(lon[1]), float(lat[1])], width_m=fp['width_m'], note='the registered 15 km Biel frame; WGS84 only at the map boundary'),
                    model=dict(export=str(EXPORT.name), jf_manifest_sha256=EXPECTED['jf_manifest'], roles=dict(C='served', C_free='residual-free sensitivity (kept)', C_weak='weaker-prior sensitivity (kept)'), input='Q64 cells from the native 33 x 33 grid',
                               pooled_development_outcome=dict(objective=P['objective']['statement'], trainable=P['trainable']['statement'], representation=P['trainable']['representation'], attribution=P['attribution'],
                                                               C_vs_A='original-space scores improve and recurring-contrast criteria pass, but the gain cannot be attributed to joint training alone', folds='reused development folds, not a newly passed outer test', pooled_sha256=EXPECTED['pooled'], receipt_sha256=EXPECTED['receipt'])),
                    reference=dict(rows=int(self.index.n), captures=int(self.refs.capture.nunique()), campaigns=int(self.refs.campaign_key.nunique()), providers=self.refs.provider.value_counts().to_dict(), splits='train + validation of the frozen partition', outer_test_rows_excluded=55321,
                                   excluded_split_rows=3325, mask_excluded_observations=166812, index_manifest_sha256=self.index.identity['manifest_sha256'], index_verification=self.index_verification, nodes=self.index.identity['nodes']),
                    graph=dict(contract=CONTRACTS['graph'], words=dict(terms=len(self.terms), source='measured vocabulary + DINO.txt text matrix of the export', note=G.WORDS_NOTE)),
                    retrieval=dict(contract=CONTRACTS['retrieval'], modes=list(RT.MODES), transforms=list(RT.TRANSFORMS), scopes=['whole', 'subgraph'], stage1_k_default=STAGE1_K, stage1_k_max=STAGE1_K_MAX, presentation=['raw', 'capture_diverse'], recipe='retrieval_recipe.json'),
                    maps=dict(scales_m=list(MP.SCALES), observed=MP.OBSERVED_QUANTITY, model=MP.MODEL_QUANTITY), limits=CAPS,
                    capabilities=dict(archived_graphs='ready', search='ready', observed_map='ready', model_map='ready (exact node laws)' if self.mm.laws else 'ready (summary lower bounds only: exact node laws not built)', originals='ready' if IMAGES_ROOT.exists() else 'unavailable: image drive not mounted',
                                      uploads=uploads_state or 'unknown'), code=self.code)

    # ------------------------------------------------------------------------------------------------------------------ archived images
    def ref_pos(self, ref_id):
        i = self.pos_of.get(str(ref_id))
        if i is None: raise Refused(404, 'unknown_image', 'not an eligible reference photograph of this index (outer-test and excluded photographs are never served)')
        return i

    def archived_graph(self, ref_id, edges='display'):
        i = self.ref_pos(ref_id); r = int(self.refs.row.values[i]); t = self.bundle.teacher_row(r, self.refs.observation_id.values[i])
        try: g = G.build(t, self.Tm, self.terms, edges=edges)
        except ValueError as e: raise Refused(422, 'too_many_pairs', str(e), 'request edges=display')
        w, h = int(self.refs.stored_width.values[i]), int(self.refs.stored_height.values[i])
        return dict(G.public(g), image=self.ref_card(i), transform=DC.transform(w, h), source='stored teacher features (verified bundle)')

    def ref_card(self, i):
        e, n = float(self.e[i]), float(self.n[i]); lon, lat = MP.to_wgs84(e, n); R = self.refs; lic = R.license.values[i]
        return dict(reference_id=R.observation_id.values[i], provider=R.provider.values[i], captured_at=R.captured_at.values[i], campaign=R.campaign_key.values[i], capture=int(R.capture.values[i]),
                    date_known=bool(R.campaign_date_known.values[i]), license=lic if isinstance(lic, str) and lic else None, license_note=None if isinstance(lic, str) and lic else 'not recorded in the images ledger',
                    lv95=[round(e, 2), round(n, 2)], wgs84=[round(float(lon), 7), round(float(lat), 7)],
                    crop_url=f'/api/biel/v1/images/{R.observation_id.values[i]}/crop.jpg', original_url=f'/api/biel/v1/images/{R.observation_id.values[i]}/original.jpg', graph_url=f'/api/biel/v1/images/{R.observation_id.values[i]}/graph')

    def original_bytes(self, ref_id):
        i = self.ref_pos(ref_id); R = self.refs
        if not IMAGES_ROOT.exists(): raise Refused(503, 'photo_unavailable', 'the image drive is not mounted', 'retry later; graphs, search and maps do not need it')
        p = IMAGES_ROOT / AR_safe(R.payload_archive.values[i])
        with open(p, 'rb') as f: f.seek(int(R.payload_offset.values[i])); data = f.read(int(R.payload_size.values[i]))
        import hashlib
        if hashlib.sha256(data).hexdigest() != R.jpeg_sha256.values[i]: raise Refused(500, 'photo_altered', 'stored JPEG differs from its ledger digest')
        return strip_jpeg_metadata(data)

    def crop_bytes(self, ref_id):
        import io
        from PIL import Image
        data = self.original_bytes(ref_id); im = Image.open(io.BytesIO(data)).convert('RGB'); w, h = im.size; W2, H2, x0, y0 = DC.crop_geometry(w, h)
        if (w, h) != (518, 518): im = im.resize((W2, H2), Image.Resampling.BICUBIC).crop((x0, y0, x0 + 518, y0 + 518))
        b = io.BytesIO(); im.save(b, 'JPEG', quality=90); return b.getvalue()

    # ------------------------------------------------------------------------------------------------------------------ uploads
    def analyse_upload(self, jid, work):
        """Post-analysis of a completed teacher job (service process, CPU): adapter, graph, retrieval graph, Q64 model input. Atomic files."""
        work = Path(work); z = dict(np.load(work / 'teacher.npz')); meta = json.loads((work / 'teacher.json').read_text()); res = dict(z, camera=meta.get('camera'), status=meta.get('status'))
        der = MI.derive(res); t = AR.worker_row(res, der); g = G.build(t, self.Tm, self.terms); pix = meta['decode']['pixel_sha256']
        idx, a, cen, A = G.retrieval_nodes(g['_table'], None, g['counts']['retained_cells']); qq, qs = RT.quantize(g['_features'][idx])
        s33 = np.asarray(res['support33']) >= 0.5; u = G.unit(res['al_q']); img = u[s33].mean(0); img = (img / max(np.linalg.norm(img), 1e-12)).astype(np.float16)
        inp = MI.model_input(res['al_q'], der, DC.upload_seed_row(pix))
        all_q, all_s = RT.quantize(g['_features'])
        np.savez(work / 'analysis.tmp.npz', node_q=qq, node_s=qs, mass=a, cen=cen, A=np.float64(A), ids=np.array([g['nodes'][i]['id'] for i in idx]), retained=np.int64(g['counts']['retained_cells']), content=img,
                 all_q=all_q, all_s=all_s, all_ids=np.array([n['id'] for n in g['nodes']]), all_mass=np.array([n['n_cells'] for n in g['nodes']], np.float64) / max(g['counts']['retained_cells'], 1),
                 all_cen=np.array([[n['centroid']['row'], n['centroid']['col']] for n in g['nodes']], np.float64).reshape(-1, 2),
                 u=inp['u'], pos=inp['pos'], ok=inp['ok'], rel=inp['rel'], cells=inp['cells'], seed_row=np.int64(inp['seed_row']))
        os.replace(work / 'analysis.tmp.npz', work / 'analysis.npz')
        dup = self.pix.get(pix)
        pub = dict(G.public(g), transform=meta['decode']['transform'], orientation=meta['decode']['orientation'], input=meta['decode']['input'], upsampled=meta['decode']['upsampled'], metadata=meta['decode']['metadata'],
                   model_input=dict(cells=inp['cells'].tolist(), valid=int(inp['ok'].sum()), seed_row=str(inp['seed_row']), rule='frozen CELL_SEED rule with the upload seed row (first 60 bits of the canonical pixel digest)', relation_profile=[round(float(x), 6) for x in inp['rel']]),
                   teacher=dict(mask_origin=meta.get('mask_origin'), card=meta.get('card', {}).get('name'), teacher_seconds=meta.get('teacher_seconds'), camera_fov_estimated=True),
                   exact_pixel_duplicate_of_reference=None if dup is None else self.refs.observation_id.values[dup])
        tmp = work / 'graph.tmp.json'; tmp.write_text(json.dumps(pub)); os.replace(tmp, work / 'graph.json')
        return dict(components=g['counts']['components'], retained_cells=g['counts']['retained_cells'], indexed_mass=round(A, 6), exact_pixel_duplicate_of_reference=pub['exact_pixel_duplicate_of_reference'])

    def upload_graph(self, work, edges='display'):
        work = Path(work)
        if edges == 'display': return json.loads((work / 'graph.json').read_text())
        z = dict(np.load(work / 'teacher.npz')); meta = json.loads((work / 'teacher.json').read_text()); res = dict(z, camera=meta.get('camera'), status=meta.get('status')); der = MI.derive(res)
        try: g = G.build(AR.worker_row(res, der), self.Tm, self.terms, edges='all')
        except ValueError as e: raise Refused(422, 'too_many_pairs', str(e), 'request edges=display')
        base = json.loads((work / 'graph.json').read_text()); base['edges'] = G.public(g)['edges']; return base

    # ------------------------------------------------------------------------------------------------------------------ search
    def query_graph(self, query, scope, nodes):
        """(Graph, query description, image vector, exclusions) of an archived image or a completed upload (query = dict(image=...) or dict(work=...))."""
        if 'image' in query:
            i = self.ref_pos(query['image']); qv = self.index.content[i]
            if scope == 'whole': g = self.index.graph(i)
            else:
                t = self.bundle.teacher_row(int(self.refs.row.values[i]), self.refs.observation_id.values[i]); full = G.build(t)
                ids = [n['id'] for n in full['nodes']]; q, s = RT.quantize(full['_features'])
                g = self._select(RT.dequantize(q, s), np.array([n['n_cells'] for n in full['nodes']], np.float64) / full['counts']['retained_cells'], np.array([[n['centroid']['row'], n['centroid']['col']] for n in full['nodes']]), ids, nodes)
            excl = dict(self_position=i, pixel=self.refs.pixel_sha256.values[i], capture=int(self.capture[i]))
            return g, dict(kind='image', reference_id=self.refs.observation_id.values[i]), qv, excl
        z = dict(np.load(Path(query['work']) / 'analysis.npz'))
        if scope == 'whole': g = RT.Graph(RT.dequantize(z['node_q'], z['node_s']), z['mass'], z['cen'], z['ids'].tolist(), float(z['A']), int(z['retained']))
        else: g = self._select(RT.dequantize(z['all_q'], z['all_s']), z['all_mass'], z['all_cen'], z['all_ids'].tolist(), nodes)
        return g, dict(kind='upload'), z['content'].astype(np.float32), None

    def _select(self, F, mass, cen, ids, nodes):
        if not nodes or len(nodes) > CAPS['subgraph_nodes_max']: raise Refused(422, 'bad_subgraph', f'a subgraph query needs 1..{CAPS["subgraph_nodes_max"]} component node ids')
        pos = {s: k for k, s in enumerate(ids)}; bad = [x for x in nodes if x not in pos]
        if bad: raise Refused(422, 'unknown_nodes', f'not component nodes of the query graph: {bad[:5]}')
        k = [pos[x] for x in dict.fromkeys(nodes)]; return RT.Graph(F[k], mass[k], cen[k], [ids[j] for j in k])

    def search(self, query, scope='whole', nodes=None, mode='combined', transform='none', bbox=None, crs='EPSG:2056', k=STAGE1_K, exclude_same_capture=True, owner=None):
        if mode not in RT.MODES: raise Refused(422, 'bad_mode', f'mode must be one of {RT.MODES}')
        if transform not in RT.TRANSFORMS: raise Refused(422, 'bad_transform', f'transform must be one of {RT.TRANSFORMS}')
        if scope not in ('whole', 'subgraph'): raise Refused(422, 'bad_scope', 'scope must be whole or subgraph')
        k = int(min(max(int(k), 1), STAGE1_K_MAX)); t0 = time.time()
        try: box, clipped = MP.bbox_lv95(bbox, crs, self.fp)
        except ValueError as e: raise Refused(422, 'bad_bbox', str(e))
        if box is None: return self._store(dict(status='unavailable', reason='the viewport lies outside the 15 km Biel frame', results=[], total=0), owner)
        q, qdesc, qv, excl = self.query_graph(query, scope, nodes)
        shuffled = None
        if mode == 'positions_shuffled': q, shuffled = q.shuffled()
        q = q.transformed(transform)
        elig = (self.e >= box[0]) & (self.e <= box[2]) & (self.n >= box[1]) & (self.n <= box[3]); excluded = dict(self=0, pixel_duplicates=0, same_capture=0)
        if excl is not None:
            elig[excl['self_position']] = False; excluded['self'] = 1
            pd_ = self.refs.pixel_sha256.values == excl['pixel']; excluded['pixel_duplicates'] = int(pd_.sum()) - 1; elig &= ~pd_
            if exclude_same_capture: sc = self.capture == excl['capture']; excluded['same_capture'] = int((sc & elig).sum()); elig &= ~sc
        cand_pool = np.flatnonzero(elig)
        if not len(cand_pool): return self._store(dict(status='empty', reason='no eligible reference photograph in the viewport after exclusions', results=[], total=0, excluded=excluded), owner)
        t1 = time.time()
        if scope == 'whole':
            s1 = self.index.content[cand_pool] @ qv; top = cand_pool[np.argsort(-s1, kind='stable')[:k]]; s1map = dict(zip(cand_pool.tolist(), s1.tolist()))
        else:
            P = (q.F - self.index.pca_mean) @ self.index.pca_P.T; P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
            w = q.a / q.a.sum(); off = self.index.off; has = np.diff(off) > 0; starts = off[:-1][has]; sc = np.zeros(self.index.n, np.float64)
            for j, pv in enumerate(P):
                best = np.full(self.index.n, -1.0); best[has] = np.maximum.reduceat(self.pca_unit @ pv.astype(np.float32), starts); sc += w[j] * best; scp = sc[cand_pool]; top = cand_pool[np.argsort(-scp, kind='stable')[:k]]; s1map = dict(zip(cand_pool.tolist(), scp.tolist()))
        t2 = time.time(); rows = []
        for i in top:
            m = RT.match(q, self.index.graph(int(i)), scope); rows.append((int(i), m))
        t3 = time.time()
        sk = (lambda m: RT.score_of(m, mode)); rows.sort(key=lambda x: (-sk(x[1]), int(self.refs.row.values[x[0]])))
        res = dict(status='complete', query=dict(qdesc, scope=scope, nodes=list(nodes) if nodes else None, mode=mode, transform=transform, shuffled=shuffled), viewport_lv95=[round(x, 2) for x in box], viewport_clipped=clipped,
                   stage1=dict(k=k, pool=int(len(cand_pool)), selector='image content cosine (exhaustive)' if scope == 'whole' else 'PCA-64 node candidate score (candidate generation only)'), excluded=excluded,
                   total=len(rows), timings=dict(stage1_s=round(t2 - t1, 3), stage2_s=round(t3 - t2, 3), total_s=round(time.time() - t0, 3)),
                   _rows=[(i, {kk: v for kk, v in m.items() if kk != 'evidence'}, s1map.get(i)) for i, m in rows], _q=q, _scope=scope, _query=query)
        return self._store(res, owner)

    def _store(self, res, owner):
        sid = secrets.token_urlsafe(16); res['search_id'] = sid; res['_owner'] = owner; res['created'] = time.time()
        with self.slock:
            self.searches[sid] = res
            while len(self.searches) > SEARCH_CACHE: self.searches.popitem(last=False)
        return res

    def get_search(self, sid, owner=None):
        with self.slock: r = self.searches.get(sid)
        if r is None: raise Refused(404, 'unknown_search', 'search not found or evicted from the result cache', 'repeat the search')
        if r.get('_owner') != owner: raise Refused(404, 'unknown_search', 'search not found or evicted from the result cache', 'repeat the search')
        return r

    def page(self, sid, page=1, page_size=20, presentation='raw', owner=None):
        r = self.get_search(sid, owner); page_size = int(min(max(int(page_size), 1), PAGE_MAX)); page = max(int(page), 1)
        base = {k: v for k, v in r.items() if not k.startswith('_')}
        if r['status'] != 'complete': return dict(base, page=page, page_size=page_size, results=[])
        mode = r['query']['mode']; rows = r['_rows']; items = []
        if presentation == 'capture_diverse':
            seen = {}
            for rank, (i, m, s1) in enumerate(rows, 1):
                c = int(self.capture[i])
                if c in seen: items[seen[c]]['collapsed_same_capture'] += 1; continue
                seen[c] = len(items); items.append(self._result(rank, i, m, s1, mode, sid))
        elif presentation == 'raw': items = [self._result(rank, i, m, s1, mode, sid) for rank, (i, m, s1) in enumerate(rows, 1)]
        else: raise Refused(422, 'bad_presentation', 'presentation must be raw or capture_diverse')
        comp = dict(providers={}, captures=len({int(self.capture[i]) for i, _, _ in rows}), campaigns=len({self.refs.campaign_key.values[i] for i, _, _ in rows}))
        for i, _, _ in rows: p = self.refs.provider.values[i]; comp['providers'][p] = comp['providers'].get(p, 0) + 1
        a = (page - 1) * page_size
        return dict(base, presentation=presentation, page=page, page_size=page_size, pages=(len(items) + page_size - 1) // page_size, composition=comp, results=items[a:a + page_size],
                    note='scores are explicit graph similarities of measured teacher features and image-plane positions (bvg-retrieval-v1); they are not model probabilities' + ('; capture_diverse shows the best result per capture (the raw ranking is unchanged)' if presentation == 'capture_diverse' else ''))

    def _result(self, rank, i, m, s1, mode, sid):
        return dict(rank=rank, score=round(RT.score_of(m, mode), 6), scores={k: round(float(m[k]), 6) for k in ('content', 'position', 'relations', 'arrangement', 'combined')}, stage1_similarity=None if s1 is None else round(float(s1), 6),
                    coverage=dict(kappa=round(float(m.get('kappa', 0)), 6), reference_indexed_mass=round(float(self.index.A[i]), 6)), image=self.ref_card(i), match_url=f'/api/biel/v1/matches/{sid}/{rank}', collapsed_same_capture=0)

    def match_evidence(self, sid, rank, owner=None):
        r = self.get_search(sid, owner)
        if r['status'] != 'complete' or not (1 <= int(rank) <= len(r['_rows'])): raise Refused(404, 'unknown_match', 'no result at this rank')
        i, m0, s1 = r['_rows'][int(rank) - 1]; m = RT.match(r['_q'], self.index.graph(i), r['_scope'], want_evidence=True)
        t = self.bundle.teacher_row(int(self.refs.row.values[i]), self.refs.observation_id.values[i]); full = G.build(t, self.Tm, self.terms)
        used = {e['reference_node'] for e in m['evidence']['arrangement_plan']} | {e['reference_node'] for e in m['evidence']['content_plan']}
        refnodes = {n['id']: {k: n[k] for k in ('id', 'n_cells', 'share', 'cells', 'bbox_crop_px', 'centroid', 'words', 'dictionary_elements', 'depth')} for n in full['nodes'] if n['id'] in used}
        w, h = int(self.refs.stored_width.values[i]), int(self.refs.stored_height.values[i])
        return dict(search_id=sid, rank=int(rank), mode=r['query']['mode'], scores={k: m[k] for k in ('content', 'position', 'relations', 'arrangement', 'combined', 'kappa')}, reproduces_ranking_score=abs(RT.score_of(m, r['query']['mode']) - RT.score_of(m0, r['query']['mode'])) < 1e-9,
                    evidence=m['evidence'], reference=dict(self.ref_card(i), transform=DC.transform(w, h), nodes=refnodes, part_relations=G.public(full)['part_relations']), query=r['query'],
                    note='node ids refer to the query graph (upload or image graph endpoint) and to the reference graph; cells index the 33 x 33 grid (row-major); bboxes are crop pixels')

    # ------------------------------------------------------------------------------------------------------------------ g2 visual payloads
    def visualization_upload(self, work):
        """bvg-visual-v1 payload of a completed upload, cached only for the exact
        attention file and presentation code that produced it."""
        work = Path(work); cache = work / 'visualization_cache.json'; att = work / 'attention.npz'
        if not (work / 'teacher.npz').exists(): raise Refused(409, 'not_analysed', 'the upload has no completed teacher analysis yet')
        att_ident = (lambda st: [st.st_size, st.st_mtime_ns, st.st_ino])(att.stat()) if att.exists() else None
        ident = dict(attention=att_ident, field_code=sha_file(Path(AF.__file__)))
        if cache.exists():
            try:
                c = json.loads(cache.read_text())
                if c.get('attention_identity') == ident: return c['payload']
            except (ValueError, KeyError): pass
        v = AF.visualization_for_work(work, self.Tm, self.terms)
        tmp = work / f'visualization_cache.tmp{os.getpid()}.{threading.get_ident()}.json'; tmp.write_text(AF.finite_json(dict(attention_identity=ident, payload=v))); os.replace(tmp, cache); return v

    def visualization_image(self, ref_id):
        """bvg-visual-v1 payload of an archived reference: words, attributes, hierarchy and the teacher's stored layer-12 part attention
        (patch-level attention is not stored, so received / sent fields and region links are reported unavailable). LRU-cached (64)."""
        i = self.ref_pos(ref_id)
        with self.slock:
            hit = self._vis_cache.get(ref_id)
            if hit is not None: self._vis_cache.move_to_end(ref_id); return hit
        r = int(self.refs.row.values[i]); t = self.bundle.teacher_row(r, ref_id); z = self.bundle.npz_row(r, ['pp', 'counts'])
        if self._derived_cls is None: self._derived_cls = {k: np.load(AR.BUNDLE / f'derived/{k}.npy', mmap_mode='r') for k in ('normal', 'horizon', 'tier')}
        d = self._derived_cls; card = self.ref_card(i)
        v = AF.build_visualization(t, np.asarray(d['normal'][r]), np.asarray(d['horizon'][r]), np.asarray(d['tier'][r]), self.Tm, self.terms, dict(kind='reference', reference_id=ref_id, crop_url=card['crop_url']), stored_pp=z['pp'][1], stored_counts=z['counts'][1], capture='not_stored')
        AF.finite_json(v)
        with self.slock:
            self._vis_cache[ref_id] = v
            while len(self._vis_cache) > 64: self._vis_cache.popitem(last=False)
        return v

    def match_fields(self, sid, rank, owner=None, top=8):
        """Match view of the approved design: per-cell contribution fields of the arrangement plan on both photographs (each correspondence's
        position contribution spread evenly over its region's cells, smoothed, percentile-scaled) and the largest correspondences with both
        squares (centroids, shares), region blobs, words and terms of the score."""
        r = self.get_search(sid, owner)
        if r['status'] != 'complete' or not (1 <= int(rank) <= len(r['_rows'])): raise Refused(404, 'unknown_match', 'no result at this rank')
        i, m0, _ = r['_rows'][int(rank) - 1]; m = RT.match(r['_q'], self.index.graph(i), r['_scope'], want_evidence=True); q = r['_query']
        qn = {n['id']: n for n in (json.loads((Path(q['work']) / 'graph.json').read_text())['nodes'] if 'work' in q else self.archived_graph(q['image'])['nodes'])}
        rid = self.refs.observation_id.values[i]; rn = {n['id']: n for n in self.archived_graph(rid)['nodes']}
        plan = sorted(m['evidence']['arrangement_plan'], key=lambda e: -e['contribution_position']); total = sum(e['contribution_position'] for e in plan)
        def contrib(nodes, key):
            v = np.zeros(1089)
            for e in plan:
                n = nodes.get(e[key])
                if n: v[np.asarray(n['cells'])] += e['contribution_position'] / max(len(n['cells']), 1)
            return AF.field(v, 1.0)
        def blob(cells):
            from scipy import ndimage
            b = np.zeros(1089); b[np.asarray(cells)] = 1; b = ndimage.gaussian_filter(b.reshape(33, 33), 1.0).reshape(-1); return AF.u8(np.clip(b / max(b.max(), 1e-12), 0, 1))
        pairs = []
        for e in plan[:top]:
            a, b = qn.get(e['query_node']), rn.get(e['reference_node'])
            if a is None or b is None: continue
            pairs.append(dict(query_node=e['query_node'], reference_node=e['reference_node'], query_xy=a['centre_crop_px'], reference_xy=b['centre_crop_px'], query_share=a['share'], reference_share=b['share'],
                              query_words=[w['term'] for w in (a['words'] or [])[:2]], reference_words=[w['term'] for w in (b['words'] or [])[:2]], query_blob=blob(a['cells']), reference_blob=blob(b['cells']),
                              mass=round(e['mass'], 5), content_similarity=round(e['content_similarity'], 4), position_agreement=round(e['position_agreement'], 4), score_share=round(e['contribution_position'] / max(total, 1e-12), 5)))
        out = dict(contract=AF.CONTRACT, search_id=sid, rank=int(rank), transform=r['query']['transform'], reference=self.ref_card(i), scores={k: round(float(m[k]), 6) for k in ('content', 'position', 'relations', 'arrangement', 'combined')},
                   query_field=contrib(qn, 'query_node'), reference_field=contrib(rn, 'reference_node'), pairs=pairs, layout=dict(frame='query crop at x 0..518, reference crop at x 532..1050 of a 1050 x 518 frame', squares=AF.DISPLAY['square_px'], lines='solid for the 3 largest pairs, dashed for the rest', positions='nodes at their own (untransformed) centroids; with transform reflect_lr the query was matched mirrored'),
                   definitions=dict(fields='position-score contribution per unit area: every arrangement correspondence\'s contribution spread evenly over its region\'s cells, smoothed (sigma 1 cell), scaled 40th..99.7th percentile; uint8 base64 row-major 1089', blobs='the region\'s cells, smoothed (sigma 1 cell), max-scaled', score_share='the pair\'s share of the position score'),
                   reproduces_ranking_score=abs(RT.score_of(m, r['query']['mode']) - RT.score_of(m0, r['query']['mode'])) < 1e-9)
        AF.finite_json(out); return out

    # ------------------------------------------------------------------------------------------------------------------ maps
    def observed_map(self, sid, scale=200.0, bbox=None, crs='EPSG:2056', top_n=RETAIN_FOR_MAPS, owner=None):
        r = self.get_search(sid, owner)
        if r['status'] != 'complete': return dict(status=r['status'], reason=r.get('reason'), quantity=MP.OBSERVED_QUANTITY)
        try: box, clipped = MP.bbox_lv95(bbox, crs, self.fp) if bbox is not None else (tuple(r['viewport_lv95']), False)
        except ValueError as e: raise Refused(422, 'bad_bbox', str(e))
        if box is None: return dict(status='unavailable', reason='outside the 15 km frame', quantity=MP.OBSERVED_QUANTITY)
        mode = r['query']['mode']; rows = [(i, RT.score_of(m, mode), rank) for rank, (i, m, _) in enumerate(r['_rows'], 1) if box[0] <= self.e[i] <= box[2] and box[1] <= self.n[i] <= box[3]]
        try: out = MP.observed(rows, self.refs, self.cov, float(scale), box, int(min(top_n, RETAIN_FOR_MAPS)))
        except ValueError as e: raise Refused(422, 'bad_scale', str(e))
        return dict(status='complete', search_id=sid, mode=mode, candidates_considered=len(rows), **out)

    def coverage(self, scale=200.0, bbox=None, crs='EPSG:2056'):
        box, _ = MP.bbox_lv95(bbox, crs, self.fp)
        if box is None: return dict(status='unavailable', reason='outside the 15 km frame')
        if float(scale) not in MP.SCALES: raise Refused(422, 'bad_scale', f'scale must be one of {MP.SCALES}')
        return dict(status='complete', scale_m=float(scale), cells=self.cov.layer(scale, box), note='eligible reference captures per cell (the observed map denominator); absent cells have no reference photograph (sampling gap)')

    def model_map(self, query, scale=200.0, bbox=None, crs='EPSG:2056'):
        if 'image' in query: i = self.ref_pos(query['image']); inp = self.inputs.inputs(i); qd = dict(kind='image', reference_id=query['image'], input='cached Q64 input of the archived row')
        else: z = dict(np.load(Path(query['work']) / 'analysis.npz')); inp = dict(u=z['u'], pos=z['pos'], ok=z['ok'], rel=z['rel']); qd = dict(kind='upload', input='Q64 cells selected with the upload seed row')
        try: box, clipped = MP.bbox_lv95(bbox, crs, self.fp)
        except ValueError as e: raise Refused(422, 'bad_bbox', str(e))
        if box is None: return dict(status='unavailable', reason='outside the 15 km frame', quantity=MP.MODEL_QUANTITY)
        try: out = self.mm.query(inp, float(scale), box)
        except ValueError as e: raise Refused(422, 'bad_scale', str(e))
        return dict(status='complete', query=qd, viewport_lv95=[round(x, 2) for x in box], viewport_clipped=clipped, **out)


def AR_safe(p):
    q = Path(p)
    if q.is_absolute() or '..' in q.parts: raise Refused(500, 'unsafe_path', 'unsafe payload path')
    return q


def strip_jpeg_metadata(data):
    """Lossless removal of APP1 (EXIF / XMP) and APP13 (IPTC) segments from a JPEG; other bytes unchanged."""
    if data[:2] != b'\xff\xd8': return data
    out = bytearray(b'\xff\xd8'); i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        m = data[i + 1]
        if m == 0xDA: break
        L = int.from_bytes(data[i + 2:i + 4], 'big')
        if m not in (0xE1, 0xED): out += data[i:i + 2 + L]
        i += 2 + L
    out += data[i:]; return bytes(out)
