"""Selective, allowlist-first parsing of an Apple Look Around coverage tile (provider_metadata_handoff.md, Apple input; provider_recovery_proposal.md).

A coverage tile is a GroundMetadataTile protobuf holding MANY panoramas. The pinned convenience parser materialises every record and is not used. This
module walks the wire format of the response bytes: top-level field 1 (pano), 4 (build_table), 5 (camera_metadata), 6 (tile_coordinate). Inside each
pano submessage it reads ONLY field 1 (panoid) and field 7 (build_table_idx), skipping every other field without retaining its value; inside each
build-table entry it reads only field 3 (build_id). Selection then happens on identity alone; only allowlisted exact (pano, build) matches are decoded
with the PINNED generated protobuf types (GroundMetadataTile.PhotoPosition, GroundDataBuild, CameraMetadata), together with exactly the camera and
build records they reference. Nonselected panoramas leave only a count; no position, date, orientation or other field of theirs is materialised.

Outcomes per requested pair: selected | timestamp_mismatch | revision_mismatch | missing_from_tile | invalid_build_reference |
invalid_camera_reference | duplicate_inconsistent; a whole-tile failure (malformed_response, tile_identity_mismatch, HTTP / transport failure) is
assigned to every pair of the tile by the caller. Exact build AND millisecond-exact capture time are required; nothing nearest or newest is ever
substituted. Raw selected submessage bytes are preserved beside the parsed fields."""
import base64, hashlib, importlib.util, sys, types
from pathlib import Path

PINNED = Path('/home/jubooz/landscape_signatures/v2_data/engineering/streetlevel_0_12_13_20261016/streetlevel/lookaround')
PINNED_SHA = {'api.py': 'c9b64fd52cf83766f5d446c8c73332fd12418e38b8299f435f3c21d9e6f29ca2', 'proto/GroundMetadataTile_pb2.py': '68debb7d33d8f6ddad4b3ceae6decc6cc81ddbd91bc5654226e39178dce106c4', 'proto/GroundMetadataTile.proto': '86df450ea8fe5878ac9b88716dcf747254762450aa55a9cb87f4039d132e5781'}


class MalformedTile(ValueError): pass


def pinned():
    """The pinned generated protobuf module and coverage-tile API module, loaded from their exact files after a digest check (the package __init__,
    image-face API, authenticator and renderer are never imported)."""
    for rel, h in PINNED_SHA.items():
        got = hashlib.sha256((PINNED / rel).read_bytes()).hexdigest()
        if got != h: raise RuntimeError(f'pinned streetlevel file {rel} differs from its pin ({got[:12]}): refused')
    if 'streetlevel.lookaround.proto.GroundMetadataTile_pb2' not in sys.modules:
        for name in ('streetlevel', 'streetlevel.lookaround', 'streetlevel.lookaround.proto'):
            if name not in sys.modules: m = types.ModuleType(name); m.__path__ = []; sys.modules[name] = m   # inert namespace stubs: the real package __init__ files never run
        spec = importlib.util.spec_from_file_location('streetlevel.lookaround.proto.GroundMetadataTile_pb2', PINNED / 'proto/GroundMetadataTile_pb2.py'); pb = importlib.util.module_from_spec(spec); sys.modules[spec.name] = pb; spec.loader.exec_module(pb)
        spec = importlib.util.spec_from_file_location('streetlevel.lookaround.api', PINNED / 'api.py'); api = importlib.util.module_from_spec(spec); sys.modules[spec.name] = api; spec.loader.exec_module(api)
    return sys.modules['streetlevel.lookaround.proto.GroundMetadataTile_pb2'], sys.modules['streetlevel.lookaround.api']


def _varint(buf, i, end):
    v = 0; shift = 0
    while True:
        if i >= end: raise MalformedTile('truncated varint')
        b = buf[i]; i += 1; v |= (b & 0x7F) << shift
        if not b & 0x80: return v, i
        shift += 7
        if shift > 63: raise MalformedTile('varint too long')


def fields(buf, start, end, want=frozenset()):
    """(field, wire_type, value) over buf[start:end]. Length-delimited fields yield their (start, end) slice; varint fields yield their value only when the
    field number is in `want` (other varints are stepped over, value discarded); fixed-width fields are skipped."""
    i = start
    while i < end:
        key, i = _varint(buf, i, end); f, wt = key >> 3, key & 7
        if f == 0: raise MalformedTile('field number 0')
        if wt == 0: v, i = _varint(buf, i, end); yield f, wt, (v if f in want else None)
        elif wt == 1: i += 8; yield f, wt, None
        elif wt == 5: i += 4; yield f, wt, None
        elif wt == 2:
            ln, i = _varint(buf, i, end); s = i; i += ln
            if i > end: raise MalformedTile('length-delimited field overruns its message')
            yield f, wt, (s, i)
        else: raise MalformedTile(f'unsupported wire type {wt}')
        if i > end: raise MalformedTile('field overruns its message')


def _int32(v): return v - (1 << 64) if v is not None and v >= (1 << 63) else v


def index(buf):
    """Top-level structure: pano / build / camera slices and the decoded tile coordinate (the tile's own identity)."""
    panos, builds, cams, coord = [], [], [], None
    for f, wt, v in fields(buf, 0, len(buf)):
        if wt != 2: continue
        if f == 1: panos.append(v)
        elif f == 4: builds.append(v)
        elif f == 5: cams.append(v)
        elif f == 6:
            c = {n: _int32(x) for n, wt2, x in fields(buf, v[0], v[1], frozenset({1, 2, 3})) if wt2 == 0}
            coord = dict(x=c.get(1, 0), y=c.get(2, 0), z=c.get(3, 0))   # proto3: an absent scalar is its zero value
    return panos, builds, cams, coord


def identity(buf, sl, want):
    """Only the wanted varint fields of one submessage (pano: {1, 7}; build: {3}); everything else is stepped over."""
    out = {}
    for f, wt, v in fields(buf, sl[0], sl[1], want):
        if f in want and wt == 0: out[f] = v
    return out


def select(body, tile, expected):
    """expected: {pano_id (int): dict(build_id=int, timestamp_ms=int, source_id=str)} for this tile. Returns (outcomes {pano_id: dict}, selected
    {pano_id: dict(pano=..., build=..., cameras=[...])}, receipt) or raises MalformedTile."""
    pb, _ = pinned(); panos, builds, cams, coord = index(body)
    if coord is None or (coord.get('x'), coord.get('y'), coord.get('z')) != (tile[0], tile[1], 17): raise MalformedTile(f'tile coordinate {coord} differs from the requested {tile}')
    build_ids = [identity(body, b, frozenset({3})).get(3, 0) for b in builds]; seen = {}   # proto3: an absent build_id is 0 (never equal to a requested build)
    nonselected = 0
    for k, sl in enumerate(panos):
        idn = identity(body, sl, frozenset({1, 7})); pid = idn.get(1)
        if pid not in expected: nonselected += 1; continue   # not allowlisted: counted, nothing else read or kept
        seen.setdefault(pid, []).append((k, sl, _int32(idn.get(7, 0))))   # proto3: an absent build_table_idx is index 0
    outcomes, selected = {}, {}
    for pid, exp in expected.items():
        entries = seen.get(pid, [])
        if not entries: outcomes[pid] = dict(state='missing_from_tile'); continue
        exact, other, invalid = [], [], []
        for k, sl, bidx in entries:
            if bidx < 0 or bidx >= len(builds): invalid.append(bidx); continue
            (exact if build_ids[bidx] == exp['build_id'] else other).append((k, sl, bidx))
        if not exact:
            outcomes[pid] = dict(state='invalid_build_reference', returned_build_index=invalid[0]) if invalid and not other else dict(state='revision_mismatch', returned_build_ids=sorted({str(build_ids[b]) for _, _, b in other})); continue
        raws = {bytes(body[s:e]) for _, (s, e), _ in exact}
        if len(raws) > 1: outcomes[pid] = dict(state='duplicate_inconsistent', entries=len(exact)); continue
        k, (s, e), bidx = exact[0]; raw = bytes(body[s:e]); pano = pb.GroundMetadataTile.PhotoPosition.FromString(raw)   # only an allowlisted exact match is decoded
        if pano.panoid != pid: outcomes[pid] = dict(state='malformed_record'); continue
        if pano.timestamp != exp['timestamp_ms']: outcomes[pid] = dict(state='timestamp_mismatch', returned_timestamp_ms=int(pano.timestamp), expected_timestamp_ms=int(exp['timestamp_ms'])); continue
        idx = list(pano.camera_metadata_idx)
        if not idx or any(i < 0 or i >= len(cams) for i in idx): outcomes[pid] = dict(state='invalid_camera_reference', camera_metadata_idx=idx, cameras_in_tile=len(cams)); continue
        b_raw = bytes(body[builds[bidx][0]:builds[bidx][1]]); build = pb.GroundMetadataTile.GroundDataBuild.FromString(b_raw)
        cam = [(i, bytes(body[cams[i][0]:cams[i][1]])) for i in idx]
        selected[pid] = dict(pano_index=k, raw_pano=raw, pano=pano, build_index=bidx, raw_build=b_raw, build=build, cameras=[(i, r, pb.CameraMetadata.FromString(r)) for i, r in cam], other_revisions_in_tile=len(other), identical_duplicates=len(exact) - 1)
        outcomes[pid] = dict(state='selected')
    receipt = dict(tile=dict(x=tile[0], y=tile[1], z=17), panos_in_tile=len(panos), builds_in_tile=len(builds), cameras_in_tile=len(cams), allowlisted_requested=len(expected), nonselected_panos_skipped=nonselected,
                   states={s: sum(1 for o in outcomes.values() if o['state'] == s) for s in sorted({o['state'] for o in outcomes.values()})})
    return outcomes, selected, receipt


def b64(b): return base64.b64encode(b).decode()
