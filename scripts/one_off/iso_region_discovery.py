#!/usr/bin/env python
"""iso_region_discovery — runtime arm wrapper: runs the registered native ViT-L region discovery (`vitl_region_discovery.py`,
`v2/vitl_region_discovery_prereg.md`; module, registration and `s38_environment_axes.py` untouched on disk) on an isolated-signal
arm (`v2/isolated_signal_recomputation_prereg.md`, user 2026-09-24 03:50). The arm's attested memmap replaces the CLS view; every
test, seed, draw and threshold is the discovery's own. ISO_ARM ∈ {iso, rec, lo, tunnel} (default iso).

Usage: ISO_ARM=iso python iso_region_discovery.py <stage>   (stages as in vitl_region_discovery: preflight battery fields regions persist compare)
"""
import importlib, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'scripts/one_off'), str(REPO / 'graph_pipeline'), str(REPO / 'v2/partition')]
ARM = os.environ.get('ISO_ARM', 'iso')
VARIANT = {'iso': 'vitl_iso_v2', 'rec': 'vitl_rec_v2', 'lo': 'vitl_lo_v2', 'tunnel': 'vitl_tunnel_v2',
           'content': 'vitl_content_v2'}[ARM]
OUTDIR = REPO / 'graph_pipeline' / f'outputs_v2_vitl_{ARM}'


def bind():
    """Patch the view table and the two resolvers at runtime, then import the discovery module bound to the arm."""
    import s38_environment_axes as E
    marker = OUTDIR / 'V2_ALIGNMENT_ATTESTED.marker'
    if not marker.exists():
        raise SystemExit(f'{VARIANT}: alignment marker missing — refuse')
    mm = str(OUTDIR / 'embeddings_normed.mmap')
    present = str(OUTDIR / 'eligible.npy') if ARM == 'content' else str(REPO / 'graph_pipeline/outputs_v2_vitl/cls_gather/present.npy')
    report = str(OUTDIR / 'embeddings_normed_shape.json')
    E.VITL_FIELDS[VARIANT] = (f'recon_{ARM}', 1024, mm, present, report)  # absolute paths: os.path.join drops VITL_GATHER
    _paths, _view = E.vitl_paths, E.load_view
    E.vitl_paths = lambda variant='vitl_v2': _paths(VARIANT if variant == 'vitl_v2' else variant)
    E.load_view = lambda v, ridx: _view(VARIANT if v == 'vitl_v2' else v, ridx)
    mod = importlib.import_module('vitl_region_discovery')
    mod.ROOT = OUTDIR / 'content_regions_native_P_20260924'
    mod.FRAME = f'VITL_{ARM.upper()}1024'
    mod.D = mod.ROOT / mod.FRAME
    mod.ROOT.mkdir(parents=True, exist_ok=True)
    binding = {'arm': ARM, 'variant': VARIANT, 'view': E.VITL_FIELDS[VARIANT], 'root': str(mod.ROOT), 'frame': mod.FRAME,
               'wrapper': str(Path(__file__)), 'marker': json.loads(marker.read_text())}
    binding = json.loads(json.dumps(binding))  # JSON-normalized (tuples become lists) so the re-read compares equal
    bp = mod.ROOT / 'arm_binding.json'
    if bp.exists() and json.loads(bp.read_text()) != binding:
        raise SystemExit('arm binding changed since the first stage — refuse')
    if not bp.exists():
        bp.write_text(json.dumps(binding, indent=2) + '\n')
    return mod


if __name__ == '__main__':
    mod = bind()
    sys.argv = [str(Path(mod.__file__))] + sys.argv[1:]
    mod.main()
