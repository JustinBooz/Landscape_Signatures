"""Input authentication of the metadata intake. Nothing is consumed before it is authenticated; altered, missing or unrecognized inputs refuse.

  supplied set   supplied_metadata_manifest.json must have the recipe's pinned sha256 and the recognised kind, claim no qualification, and EVERY file it
                 lists must exist with its recorded size and sha256 (the whole set is checked, not only the files consumed); every file the intake
                 consumes must be listed (an unlisted input is unrecognized and refuses).
  d3 mappings    the accepted d3 generation manifest has its pinned sha256; it pins data_receipt.json; the receipt pins the cohorts stage record; the
                 record pins every cohort manifest table (views, captures, pairs, ordered_pairs, protocols, preflight), each re-hashed before use.
  Apple pins     the calibration intake's per-row bindings (d2 inventory records, camera receipt, query table) equal the d3-pinned digests."""
from pathlib import Path
from .common import sha_file, load_json

KIND = 'recovered_local_metadata_intake_v1'
QUALIFICATIONS = ('full_camera_calibration_verified', 'independent_campaigns_verified', 'experiment_ready', 'experiment_authorized')


def supplied(recipe, root):
    """Authenticate the supplied set; returns {key: absolute path} for the files the recipe consumes, plus the manifest identity record."""
    root = Path(root); spec = recipe['inputs']['supplied']; mp = root / spec['manifest']
    if not mp.exists(): raise RuntimeError(f'supplied manifest {mp} is missing: refused')
    h = sha_file(mp)
    if h != spec['manifest_sha256']: raise RuntimeError(f'supplied manifest sha256 {h[:12]} differs from the pinned {spec["manifest_sha256"][:12]}: refused')
    man = load_json(mp)
    if man.get('kind') != KIND: raise RuntimeError(f'supplied manifest kind {man.get("kind")!r} is not recognised: refused')
    claims = {k: man.get('qualifications', {}).get(k) for k in QUALIFICATIONS}
    if any(v is not False for v in claims.values()): raise RuntimeError(f'supplied manifest qualification claims are not all false {claims}: refused (this intake never accepts a claimed qualification)')
    bad = {}
    for rel, ent in man['files'].items():
        p = root / rel
        if not p.exists(): bad[rel] = 'missing'
        elif p.stat().st_size != ent['bytes'] or sha_file(p) != ent['sha256']: bad[rel] = 'differs from the manifest'
    if bad: raise RuntimeError(f'supplied inputs failed authentication: {bad}')
    use = {}
    for key, rel in spec['consume'].items():
        if rel not in man['files']: raise RuntimeError(f'input {key} ({rel}) is not listed in the supplied manifest: unrecognized, refused')
        use[key] = root / rel
    return use, dict(manifest=str(mp), manifest_sha256=h, files={rel: ent['sha256'] for rel, ent in man['files'].items()}, consumed={k: man['files'][rel]['sha256'] for k, rel in spec['consume'].items()})


def d3(recipe):
    """Authenticate the accepted d3 cohort mappings through the generation manifest -> data receipt -> cohorts record -> table digests chain."""
    spec = recipe['inputs']['d3']; G = Path(spec['generation']); h = sha_file(G / 'source_manifest.json')
    if h != spec['source_manifest_sha256']: raise RuntimeError(f'd3 generation manifest {h[:12]} differs from the pinned {spec["source_manifest_sha256"][:12]}: refused')
    man = load_json(G / 'source_manifest.json')
    if sha_file(G / 'data_receipt.json') != man['files']['data_receipt.json']: raise RuntimeError('d3 data_receipt.json differs from its generation manifest: refused')
    rec = load_json(G / 'data_receipt.json'); co = rec['stages']['cohorts']; root = Path(spec['cohorts_root'])
    if sha_file(root / 'cohorts.json') != co['_sha256']: raise RuntimeError('d3 cohorts stage record differs from the d3 receipt: refused')
    outs = load_json(root / 'cohorts.json')['receipt']['outputs']; paths = {}
    for k in spec['tables']:
        ent = outs[k]; p = root / ent['path']
        if sha_file(p) != ent['sha256'] or ent['sha256'] != co['receipt']['outputs'][k]['sha256']: raise RuntimeError(f'd3 cohort table {k} differs from its receipt: refused')
        paths[k] = p
    pins = dict(inventory_later_records=rec['stages']['inventory']['outputs']['later_records_parquet'], camera_receipt=rec['stages']['camera']['_sha256'], camera_query_states=rec['stages']['camera']['outputs']['query_states_parquet'])
    return paths, dict(source_manifest_sha256=h, data_receipt_sha256=man['files']['data_receipt.json'], cohorts_record_sha256=co['_sha256'], tables={k: outs[k]['sha256'] for k in spec['tables']}, pins=pins)


def apple_bindings(A, pins):
    """The calibration intake's per-row table bindings must be single-valued and equal the d3-pinned digests (the rows are not re-read from d2)."""
    got = dict(inventory_later_records=set(A.metadata_table_sha256), camera_receipt=set(A.camera_receipt_sha256), camera_query_states=set(A.query_table_sha256))
    bad = {k: sorted(v) for k, v in got.items() if v != {pins[k]}}
    if bad: raise RuntimeError(f'Apple calibration intake rows are bound to tables other than the d3-pinned ones: {bad}: refused')
    return {k: pins[k] for k in got}
