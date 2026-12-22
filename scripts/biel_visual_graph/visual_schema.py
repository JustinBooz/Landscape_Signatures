"""Exact response schema of the g2 visual routes (contract bvg-visual-v1) as JSON Schema (2020-12 subset), the work/attention.npz contract,
and a small strict validator for the subset used (type, enum, const, properties, required, additionalProperties, items, prefixItems,
min/maxItems, min/maxLength, minimum/maximum, $ref to $defs, anyOf). No third-party dependency.
  python visual_schema.py --dump visual_schema.json        writes the schemas
  python visual_schema.py FIXTURE.json ...                 validates payloads (kind from the contract fields)"""
import json, sys

FIELD = dict(type='string', minLength=1452, maxLength=1452, description='33 x 33 uint8 field, base64 of 1,089 bytes, row-major, value / 255 in [0, 1]')
N = lambda t: dict(anyOf=[t, dict(type='null')])
NUM = dict(type='number'); INT = dict(type='integer'); STR = dict(type='string')
WORD = dict(type='object', additionalProperties=False, required=['t', 's'], properties=dict(t=STR, s=NUM))
SPEC = dict(type='object', additionalProperties=False, required=['t', 's', 'd'], properties=dict(t=STR, s=NUM, d=NUM))
SHARES = lambda keys: N(dict(type='object', additionalProperties=False, required=list(keys), properties={k: dict(type='number', minimum=0, maximum=1) for k in keys}))
SQ = lambda n: dict(type='array', minItems=n, maxItems=n, items=dict(type='array', minItems=n, maxItems=n, items=NUM))
LAYER4 = lambda t: dict(type='array', minItems=4, maxItems=4, items=t)

NODE = dict(type='object', additionalProperties=False,
            required=['id', 'level', 'parent', 'words_strongest', 'words_specific', 'x', 'y', 'bbox', 'cells', 'share', 'depth_m', 'depth_cells', 'tiers', 'horizon', 'facing', 'facing_cells', 'sent'],
            properties=dict(id=STR, level=dict(type='integer', enum=[1, 2, 3, 4]), parent=N(STR), pieces=INT, slots=dict(type='array', items=dict(type='integer', minimum=0, maximum=7)),
                            children=dict(type='array', items=STR), words_strongest=dict(type='array', items=WORD), words_specific=dict(type='array', items=SPEC),
                            x=NUM, y=NUM, bbox=dict(type='array', minItems=4, maxItems=4, items=INT), cells=dict(type='integer', minimum=1), share=dict(type='number', minimum=0, maximum=1),
                            depth_m=N(NUM), depth_cells=INT, tiers=dict(type='object', additionalProperties=False, required=['metric', 'rough', 'order_only', 'no_depth'], properties={k: INT for k in ('metric', 'rough', 'order_only', 'no_depth')}),
                            horizon=SHARES(('above', 'below', 'straddles')), facing=SHARES(('sideways', 'up', 'down', 'towards')), facing_cells=INT,
                            teacher_part=dict(type='object', additionalProperties=False, required=['tier', 'distance_m'], properties=dict(tier=N(STR), distance_m=N(NUM))),
                            sent=N(LAYER4(FIELD))))
LEVEL = dict(type='object', additionalProperties=False, required=['name', 'nodes', 'links_by_layer'],
             properties=dict(name=dict(type='string', enum=['coarse part', 'middle part', 'fine part', 'region']), nodes=dict(type='array', items={'$ref': '#/$defs/node'}),
                             links_by_layer=LAYER4(N(dict(type='object', additionalProperties=False, required=['mass', 'density'], properties=dict(mass=dict(type='array', items=dict(type='array', items=NUM)), density=dict(type='array', items=dict(type='array', items=NUM))))))))
VISUALIZATION = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'bvg-visual-v1 visualization (GET uploads/{job_id}/visualization, GET images/{ref_id}/visualization)',
    'type': 'object', 'additionalProperties': False,
    'required': ['contract', 'image', 'layers', 'grid', 'attention', 'fields', 'levels', 'relations', 'node_definitions', 'counts', 'display', 'provenance'],
    'properties': dict(
        contract=dict(const='bvg-visual-v1'),
        image=dict(type='object', required=['kind'], properties=dict(kind=dict(type='string', enum=['upload', 'reference']), pixel_sha256=STR, reference_id=STR, crop_url=N(STR))),
        layers=dict(const=[6, 12, 18, 24]),
        grid=dict(type='object', required=['n', 'crop_px', 'cells', 'encoding', 'scaling'], properties=dict(n=dict(const=33), crop_px=dict(const=518), cells=dict(const=1089), encoding=STR, scaling=STR)),
        attention=dict(type='object', additionalProperties=False, required=['status', 'reason', 'capture', 'capture_note', 'layers_available', 'consistency', 'definition'],
                       properties=dict(status=dict(type='string', enum=['measured', 'parts_only', 'unavailable']), reason=N(STR), capture=dict(type='string', enum=['used', 'absent', 'refused', 'not_stored']), capture_note=N(STR),
                                       layers_available=dict(type='array', items=dict(type='integer', enum=[6, 12, 18, 24])), definition=STR,
                                       consistency=N(dict(type='object', additionalProperties=False, required=['check', 'max_abs_difference', 'tolerance', 'passed'], properties=dict(check=STR, max_abs_difference=NUM, tolerance=NUM, passed=dict(type='boolean')))))),
        fields=dict(type='object', additionalProperties=False, required=['received', 'sent_definition', 'words', 'words_definition'],
                    properties=dict(received=dict(type='object', additionalProperties=False, required=['by_layer', 'definition', 'status'], properties=dict(by_layer=N(LAYER4(FIELD)), definition=STR, status=dict(type='string', enum=['measured', 'unavailable']))),
                                    sent_definition=STR, words_definition=STR, words=dict(type='array', maxItems=28, items=dict(type='object', additionalProperties=False, required=['term', 'field'], properties=dict(term=STR, field=FIELD))))),
        levels=dict(type='object', additionalProperties=False, required=['1', '2', '3', '4'], properties={k: {'$ref': '#/$defs/level'} for k in '1234'}),
        relations=dict(type='object', additionalProperties=False, required=['items', 'provenance'], properties=dict(provenance=STR, items=dict(type='array', items=dict(type='object', additionalProperties=False, required=['a', 'b', 'relative_depth', 'occlusion', 'touch'],
                       properties=dict(a=STR, b=STR, relative_depth=N(STR), occlusion=N(STR), touch=N(dict(type='boolean'))))))),
        node_definitions=dict(type='object'), counts=dict(type='object', required=['retained', 'components', 'single_cell_components', 'regions_shown'], properties={k: INT for k in ('retained', 'components', 'single_cell_components', 'regions_shown')}),
        display=dict(type='object'), provenance=STR),
    '$defs': dict(node=NODE, level=LEVEL)}
PAIR = dict(type='object', additionalProperties=False,
            required=['query_node', 'reference_node', 'query_xy', 'reference_xy', 'query_share', 'reference_share', 'query_words', 'reference_words', 'query_blob', 'reference_blob', 'mass', 'content_similarity', 'position_agreement', 'score_share'],
            properties=dict(query_node=STR, reference_node=STR, query_xy=dict(type='array', minItems=2, maxItems=2, items=NUM), reference_xy=dict(type='array', minItems=2, maxItems=2, items=NUM), query_share=NUM, reference_share=NUM,
                            query_words=dict(type='array', items=STR), reference_words=dict(type='array', items=STR), query_blob=FIELD, reference_blob=FIELD, mass=NUM, content_similarity=NUM, position_agreement=NUM, score_share=dict(type='number', minimum=0, maximum=1)))
MATCH_FIELDS = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'bvg-visual-v1 match fields (GET matches/{sid}/{rank}/fields)', 'type': 'object', 'additionalProperties': False,
    'required': ['contract', 'search_id', 'rank', 'transform', 'reference', 'scores', 'query_field', 'reference_field', 'pairs', 'layout', 'definitions', 'reproduces_ranking_score'],
    'properties': dict(contract=dict(const='bvg-visual-v1'), search_id=STR, rank=dict(type='integer', minimum=1), transform=dict(type='string', enum=['none', 'reflect_lr']), reference=dict(type='object', required=['reference_id', 'crop_url']),
                       scores=dict(type='object', additionalProperties=False, required=['content', 'position', 'relations', 'arrangement', 'combined'], properties={k: NUM for k in ('content', 'position', 'relations', 'arrangement', 'combined')}),
                       query_field=FIELD, reference_field=FIELD, pairs=dict(type='array', maxItems=8, items=PAIR), layout=dict(type='object'), definitions=dict(type='object'), reproduces_ranking_score=dict(type='boolean'))}
ATTENTION_NPZ = dict(file='work/attention.npz (numpy savez of capture_attention(eng, chw), written next to teacher.npz; about 9.5 MB)',
                     arrays=dict(pp=dict(dtype='float16', shape=[4, 1089, 1089], meaning='per layer 6/12/18/24: row q = query patch q\'s attention over the 1,089 patch keys (head mean of per-head conditional softmax)'),
                                 cls=dict(dtype='float32', shape=[4, 1089], meaning='the class token\'s conditional attention over patch keys'), layers=dict(dtype='int64', shape=[4], value=[6, 12, 18, 24]),
                                 pixel_sha256=dict(dtype='unicode scalar', shape=[], meaning='sha256 of the uint8 (3, 518, 518) crop bytes the capture ran on; must equal teacher.json decode.pixel_sha256')),
                     refusal='validate_attention + genuineness (layer-12 aggregation vs the teacher\'s stored part attention, tolerance 5e-3): a refused file is reported (capture refused), never used')


def _check(x, s, root, path, errs):
    if '$ref' in s: s = root['$defs'][s['$ref'].split('/')[-1]]
    if 'anyOf' in s:
        if not any(not _check(x, a, root, path, []) for a in s['anyOf']): errs.append(f'{path}: matches no alternative')
        return errs
    if 'const' in s and x != s['const']: errs.append(f'{path}: expected {s["const"]!r}')
    if 'enum' in s and x not in s['enum']: errs.append(f'{path}: {x!r} not in {s["enum"]}')
    t = s.get('type')
    ok = {'object': isinstance(x, dict), 'array': isinstance(x, list), 'string': isinstance(x, str), 'boolean': isinstance(x, bool), 'null': x is None,
          'integer': isinstance(x, int) and not isinstance(x, bool), 'number': isinstance(x, (int, float)) and not isinstance(x, bool)}.get(t, True)
    if not ok: errs.append(f'{path}: expected {t}, got {type(x).__name__}'); return errs
    if t == 'object':
        for k in s.get('required', []):
            if k not in x: errs.append(f'{path}: missing {k}')
        props = s.get('properties', {})
        if s.get('additionalProperties') is False:
            for k in x:
                if k not in props: errs.append(f'{path}: unexpected {k}')
        for k, v in x.items():
            if k in props: _check(v, props[k], root, f'{path}.{k}', errs)
    if t == 'array':
        if len(x) < s.get('minItems', 0) or len(x) > s.get('maxItems', 1 << 30): errs.append(f'{path}: {len(x)} items outside [{s.get("minItems", 0)}, {s.get("maxItems", "inf")}]')
        if 'items' in s:
            for i, v in enumerate(x): _check(v, s['items'], root, f'{path}[{i}]', errs)
    if t == 'string' and not (s.get('minLength', 0) <= len(x) <= s.get('maxLength', 1 << 30)): errs.append(f'{path}: length {len(x)}')
    if t in ('number', 'integer') and not (s.get('minimum', -float('inf')) <= x <= s.get('maximum', float('inf'))): errs.append(f'{path}: {x} out of range')
    return errs


def validate(obj, schema):
    """List of violations (empty = valid)."""
    return _check(obj, schema, schema, '$', [])


def kind_of(obj): return MATCH_FIELDS if 'pairs' in obj else VISUALIZATION


if __name__ == '__main__':
    if sys.argv[1:2] == ['--dump']:
        open(sys.argv[2], 'w').write(json.dumps(dict(visualization=VISUALIZATION, match_fields=MATCH_FIELDS, attention_npz=ATTENTION_NPZ), indent=1)); print(sys.argv[2])
    else:
        bad = 0
        for p in sys.argv[1:]:
            o = json.load(open(p)); e = validate(o, kind_of(o)); bad += bool(e); print(p, 'valid' if not e else e[:5])
        sys.exit(1 if bad else 0)
