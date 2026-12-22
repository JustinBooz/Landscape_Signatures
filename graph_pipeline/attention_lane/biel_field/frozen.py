"""The frozen v3 foundation: sealed source, sealed checkpoint, the bundle exactly as the completed fit read it, and a no-gradient
wrapper around `PlaceEncoder3` that yields protected content c_i, contextual arrangement a_i, the 256-d v3 scene code and the
eight part latents. The frozen modules are imported through the run's own `train_v3_cloud.import_v3`, which refuses a stale import."""
import sys
from pathlib import Path
import numpy as np, torch
from .common import RUN, TOOLS, SOURCE, CKPT, CKPT_SHA, BUNDLE, PART_TARGETS, sha_file, load_json

_CACHE = {}


def seal():
    """Verify the run's sealed source snapshot and the checkpoint hash (as `run_local_v3.check_seal` does). Returns the identity."""
    if 'seal' in _CACHE: return _CACHE['seal']
    man = load_json(RUN / 'source_manifest.json')
    for name, expected in man['files'].items():
        if sha_file(RUN / name) != expected: raise ValueError(f'frozen source snapshot changed: {name}')
    if sha_file(CKPT) != CKPT_SHA: raise ValueError('frozen checkpoint hash differs from the handoff')
    binding = load_json(RUN / 'fit/binding.json')
    _CACHE['seal'] = dict(run=str(RUN), source_manifest_sha256=sha_file(RUN / 'source_manifest.json'), checkpoint=str(CKPT), checkpoint_sha256=CKPT_SHA,
                          fit_binding=binding['binding'], fit_binding_sha256=sha_file(RUN / 'fit/binding.json'), source_files_verified=len(man['files']))
    return _CACHE['seal']


def import_frozen():
    """(train_v3_cloud module, train3 module) from the frozen run; the v3 source modules model / train / dataset / eval3.* come with it."""
    if 'mods' in _CACHE: return _CACHE['mods']
    if str(TOOLS) not in sys.path: sys.path.insert(0, str(TOOLS))
    import train_v3_cloud as C
    t3 = C.import_v3(SOURCE)
    if Path(t3.D3.BUNDLE) != BUNDLE or Path(t3.D3.FULL_TARGETS) != PART_TARGETS: raise ValueError('frozen data3 paths differ from the handoff')
    _CACHE['mods'] = (C, t3); return _CACHE['mods']


def load_data(log=print):
    """The full bundle as the completed fit read it (`data3.load_full`): lazy teacher views, derived memmaps, part targets, the frozen
    partition. Identity is checked against the fit's binding; the row sets are re-derived and compared. Nothing is materialised.
    `BIEL_FIELD_BUNDLE` may name a verified second copy of the bundle (same content, another drive): it must carry a full-checksum
    `verified_local.json` and the same manifest / partition / teacher-index hashes; the frozen source on disk is not modified."""
    import os
    C, t3 = import_frozen(); alt = os.environ.get('BIEL_FIELD_BUNDLE')
    if alt:
        alt = Path(alt).resolve(); C.verified_manifest(alt)   # stat-bound check against the copy's own full-checksum receipt (refuses without it)
        if sha_file(alt / 'manifest.json') != sha_file(BUNDLE / 'manifest.json'): raise ValueError('bundle copy manifest differs from the frozen bundle')
        t3.D3.BUNDLE = alt; log(f'bundle copy in use: {alt}')
    T, tr, va, identity, part = t3.D3.load_full(log)
    if alt: identity = dict(identity, bundle_copy=str(alt), bundle_copy_verified=str(alt / 'verified_local.json'))
    bound = load_json(RUN / 'fit/binding.json')['identity']
    for key in ('manifest_sha256', 'partition_sha256', 'teacher_index_sha256', 'targets', 'rows', 'grid'):
        if identity[key] != bound[key]: raise ValueError(f'bundle identity differs from the frozen fit: {key}')
    ctr, cva = C._partition(part, T['global_index'])
    if not np.array_equal(tr, ctr) or not np.array_equal(va, cva): raise ValueError('frozen partition changed')
    if len(tr) != 178684 or len(va) != 41421 or T['atom_ids_raw'].shape != (278751, 1089, 64): raise ValueError('requires the frozen full native33/all64 population')
    return T, tr, va, identity, part


def load_checkpoint():
    seal(); ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    if ck['binding'] != load_json(RUN / 'fit/binding.json')['binding'] or ck['recipe'] != 'place_v3_20261012': raise ValueError('checkpoint binding / recipe mismatch')
    return ck


class FrozenV3:
    """`PlaceEncoder3` from the sealed checkpoint, evaluation mode, no parameter receives gradient. `forward(b, mc, mp, mg)` returns
    content (B,N,64), cells (B,N,64), scene (B,256), slot_attention, parts (B,8,64), exists (B,8); all detached."""
    def __init__(self, device, ck=None):
        C, t3 = import_frozen(); self.t3 = t3; ck = ck or load_checkpoint()
        t3.M.set_grid(int(ck['grid'])); self.grid = int(ck['grid']); self.cfg = ck['cfg']
        self.vocab = t3.TR.VocabMap(np.asarray(ck['vocab_atoms'])[None, :], np.ones(1, bool))
        self.model = t3.build_model(self.vocab.size - 1, ck['cfg'], torch.device(device)); self.model.load_state_dict(ck['state']); self.model.eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        self.state_sha = _state_sha(self.model); self.n_params = sum(p.numel() for p in self.model.parameters()); self.d_scene = ck['cfg']['n_slots'] * ck['cfg']['d']

    @torch.no_grad()
    def forward(self, b, mc=None, mp=None, mg=None):
        out = self.model(b, mc, mp, mg); p, exists = self.model.parts(out['cells'], b['part_labels'])
        return dict(content=out['content'], cells=out['cells'], scene=out['scene'], slot_attention=out['slot_attention'], parts=p, exists=exists)

    def unchanged(self): return _state_sha(self.model) == self.state_sha


def _state_sha(model):
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
