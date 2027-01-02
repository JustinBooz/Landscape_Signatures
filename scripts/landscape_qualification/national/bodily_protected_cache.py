"""Guarded original-October geographic statistics cache for protected test.

Preparation is metadata-only. ``build`` deliberately uses the original
``evaluate.stream_source`` test gate and ``geo_heads.CacheBuilder`` capture
aggregation. Its capture-level builder cannot resume halfway through a pass:
an interrupted pass restarts from its bound source, while a completed cache is
reused only after its full output hashes pass. This does not score the model.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from graph_pipeline.explanatory_axes.multilevel import evaluate as E
from graph_pipeline.explanatory_axes.multilevel import fit as F
from graph_pipeline.explanatory_axes.multilevel import geo_heads as H
from graph_pipeline.explanatory_axes.multilevel import release_utils as RL
from graph_pipeline.explanatory_axes.multilevel.store import digest


BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
            'bodily_network_field_20270101/solver_revision/model_completion_20270101')
OUTPUT_ROOT = BASE / 'protected_test_cache_v1'
TEST_CAPTURES = 959_310
FIT_MANIFEST_SHA = '06eeaa5965bdda9b9528340cbf94655b078bcbd82c9ad634fb4360a4603ac76d'
OCTOBER_STATE_SHA = '4585ef0e1fded98ba43b80f138cb11c6f4641c214dfede3047cbfc773fa30124'
GRAPH_SHA = 'bed1667a047bf5f6af2a08593a3e4a331604684f39bd9d10aab10559365c97db'
PARTITION_SHA = '36cd412a149a232dbe141100026c92ddf3189a7871be0fa072e5e0460c367f53'
FLAT_LAYOUT_SHA = '8f3aff3d0439a3c93472c70e38cddf05541b64ff90b1f542013c3c59866dd6db'
PARTITION_RECEIPT = Path('/home/jubooz/landscape_signatures/graph_pipeline/'
    'outputs_v2_vitl_multilevel_axes_20261002/receipts/partitions.done.json')
FLAT_COMPLETE = Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925/complete.json')


def _sha(path: Path, tile=8 << 20) -> str:
    digest_ = hashlib.sha256()
    with Path(path).open('rb') as source:
        while block := source.read(tile):
            digest_.update(block)
    return digest_.hexdigest()


def _json(path: Path, limit=200_000) -> dict:
    path=Path(path)
    if path.stat().st_size>limit:
        raise ValueError(f'oversized guard metadata: {path}')
    return json.loads(path.read_text())


def _atomic_json(path: Path, obj: dict) -> None:
    temporary=path.with_name(path.name+'.tmp')
    # A killed writer may leave this temporary file. It is never authoritative.
    temporary.unlink(missing_ok=True)
    with temporary.open('x') as target:
        json.dump(obj,target,sort_keys=True,indent=2,allow_nan=False)
        target.write('\n');target.flush();os.fsync(target.fileno())
    os.replace(temporary,path)


def _bound_item(item: dict, expected_status: str) -> dict:
    if set(item)!={'path','sha256'} or len(item['sha256'])!=64:
        raise ValueError('frozen validation source needs exact path and SHA')
    path=Path(item['path'])
    if _sha(path)!=item['sha256']:
        raise ValueError(f'frozen validation source changed: {path}')
    record=_json(path)
    if record.get('status')!=expected_status:
        raise ValueError(f'frozen validation source not accepted: {path}')
    return record


def validate_freeze(freeze_path: Path, fit_manifest_path: Path,
                    state_path: Path, *, output_root: Path=OUTPUT_ROOT) -> dict:
    """Validate all scientific freezes without requesting any test rows."""
    freeze=_json(Path(freeze_path))
    if (freeze.get('schema')!='bodily_final_validation_freeze/1' or
            freeze.get('status')!='frozen_before_protected_test' or
            freeze.get('expected_test_captures')!=TEST_CAPTURES or
            freeze.get('graph_sha256')!=GRAPH_SHA or
            freeze.get('partition_receipt_sha256')!=PARTITION_SHA or
            freeze.get('flat_archive_layout_sha256')!=FLAT_LAYOUT_SHA or
            Path(freeze.get('output_root','')).resolve()!=Path(output_root).resolve() or
            freeze.get('fit_manifest_sha256')!=FIT_MANIFEST_SHA or
            freeze.get('frozen_state_sha256')!=OCTOBER_STATE_SHA):
        raise ValueError('final validation freeze/partition/population binding differs')
    if _sha(Path(fit_manifest_path))!=FIT_MANIFEST_SHA or _sha(Path(state_path))!=OCTOBER_STATE_SHA:
        raise ValueError('October frozen cache/state differs')
    if _sha(PARTITION_RECEIPT)!=PARTITION_SHA:
        raise ValueError('original protected partition receipt changed')
    flat=_json(FLAT_COMPLETE)
    if flat.get('layout_sha256')!=FLAT_LAYOUT_SHA:
        raise ValueError('original flat archive layout changed')
    fit=_json(Path(fit_manifest_path))
    original=fit.get('identity',{})
    if (original.get('stream')!='fit' or original.get('owner')!='visual-shared' or
            original.get('W')!='6a7ca6cec27b08cafdb9e561b20b058c1c670579ca5ce71e0d105f21ed77f913' or
            original.get('B')!='22171bbafe160f9adbb43f8838e6a991a6273286b253eeba4cc08e4bc5a04f61' or
            original.get('means')!='8a355648bc454d4951a896734adf3e8e7109a7df3b6d3012c2ed3af51d83995d' or
            fit.get('meta',{}).get('trial_hash')!='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'):
        raise ValueError('fit cache is not the frozen October W/B/means trial')
    if original.get('code')!=H.CACHE_CODE and H.CACHE_CODE_LEGACY.get(original.get('code'))!=H.CACHE_CODE:
        raise ValueError('October capture cache builder is not code-compatible')
    model=_bound_item(freeze['model'], 'complete_original_physical_qualified')
    baseline=_bound_item(freeze['baseline'], 'complete')
    selected=_bound_item(freeze['selected_parameters'], 'frozen_before_protected_test')
    maps=_bound_item(freeze['map_rules'], 'frozen_before_protected_test')
    registration=_bound_item(freeze['model_registration'], 'registered_before_run')
    physical=model.get('physical',{})
    if (not isinstance(physical,dict) or
            any(not isinstance(physical.get(k),(float,int)) or
                not math.isfinite(physical[k]) or physical[k]>1e-8 or physical[k]<0
                for k in ('h_relative','q_relative','global_relative','worst_relative')) or
            physical.get('rtol')!=1e-8 or
            physical.get('structured_H_blocks')!=256 or
            not isinstance(physical.get('q_sha256'),str) or
            len(physical['q_sha256'])!=64):
        raise ValueError('selected full H/Q model lacks accepted original physical residual certificate')
    if (model.get('registration_sha256')!=freeze['model_registration']['sha256'] or
            registration.get('n')!=23_816_751 or registration.get('H')!=2048 or
            registration.get('Q')!=64 or registration.get('fit_binding_sha256')!=
            '3def9a88c61ae94263901e11cb89fcfef0219009d3f55edd8513a34f5216982d' or
            selected.get('kappa')!=registration.get('kappa') or
            selected.get('lambda')!=registration.get('lambda_h') or
            registration.get('lambda_q')!=registration.get('lambda_h') or
            selected.get('inverse_kappa_metres') not in (10,30,100,300,1000) or
            maps.get('graph_sha256')!=GRAPH_SHA or
            maps.get('model_receipt_sha256')!=freeze['model']['sha256'] or
            baseline.get('observation_scope')!='train-only original H/Q objective; no selection/test targets'):
        raise ValueError('selected model, baseline and map freeze do not bind one original objective')
    if not any(row.get('inverse_kappa_metres')==selected['inverse_kappa_metres'] and
               row.get('lambda_float64')==selected['lambda'] and
               row.get('kappa_float64')==selected['kappa'] for row in baseline.get('candidates',[])):
        raise ValueError('selected scale has no frozen train-only baseline')
    return dict(freeze_sha256=_sha(Path(freeze_path)),fit_manifest_sha256=FIT_MANIFEST_SHA,
                state_sha256=OCTOBER_STATE_SHA,model_sha256=freeze['model']['sha256'],
                baseline_sha256=freeze['baseline']['sha256'],
                selected_sha256=freeze['selected_parameters']['sha256'],
                map_rules_sha256=freeze['map_rules']['sha256'],
                model_registration_sha256=freeze['model_registration']['sha256'])


def _validate_state(state, fit: dict) -> None:
    identity=fit['identity']
    if (state.H!=2048 or state.Q!=64 or
            H._tensor_sha(state.W)!=identity['W'] or
            H._tensor_sha(state.B)!=identity['B'] or
            H._tensor_sha(state.mu_c)!=identity['means'] or
            float(state.pen.lambda_a)!=identity['lambda_a'] or
            float(state.pen.lambda_q)!=identity['lambda_q']):
        raise ValueError('loaded October W/B/means state differs from fit cache')


def _complete(directory: Path, identity: dict, binding: dict) -> dict | None:
    path=directory/'manifest.json'
    if not path.exists():return None
    record=_json(path)
    if record.get('status')!='complete' or record.get('identity')!=identity or record.get('binding')!=binding:
        raise ValueError('existing protected cache manifest differs')
    if set(record.get('files',{}))!={'weight','delta','coords','d1','cells','capture','n_views','h'}:
        raise ValueError('protected cache output field set differs')
    for name,item in record['files'].items():
        target=directory/f'{name}.npy'
        if (Path(item.get('path','')).resolve()!=target.resolve() or
                target.stat().st_size!=item.get('bytes') or _sha(target)!=item.get('sha256')):
            raise ValueError(f'protected cache output changed: {name}')
    if record.get('capture_count')!=TEST_CAPTURES:
        raise ValueError('protected cache is incomplete')
    return record


def build_guarded_cache(store, *, freeze_path: Path, fit_manifest_path: Path,
                        state_path: Path, output_root: Path=OUTPUT_ROOT,
                        batch_views: int=512) -> dict:
    """One guarded test pass; interrupted capture accumulation restarts exactly."""
    binding=validate_freeze(freeze_path,fit_manifest_path,state_path,output_root=output_root)
    if batch_views<1 or batch_views>8192:
        raise ValueError('bounded test view batch required')
    store.verify('production_fit')
    # State/cache gate and amendment rule are checked before opening a test block.
    state,_=F._load(Path(state_path),'cpu')
    fit=_json(Path(fit_manifest_path));_validate_state(state,fit)
    rule=H.head_rule(store.gen)
    H._gate(rule,None)
    RL.open_confirmation(store,'capture_track_test','final_test')
    src=E.stream_source(store,'test',batch_views,stage='final_test',
                        block='capture_track_test',verify=True)
    captures=np.unique(src.views['capture_id'].to_numpy(np.int64))
    if len(captures)!=TEST_CAPTURES:
        raise ValueError('protected test population differs from frozen partition count')
    identity=dict(owner='visual-shared',W=H._tensor_sha(state.W),B=H._tensor_sha(state.B),
                  means=H._tensor_sha(state.mu_c),views=src.views_sha(),stream='test',
                  lambda_a=float(state.pen.lambda_a),lambda_q=float(state.pen.lambda_q),
                  code=H.CACHE_CODE)
    capture_sha256=hashlib.sha256(np.ascontiguousarray(captures).tobytes()).hexdigest()
    directory=Path(output_root)/digest(identity)
    directory.mkdir(parents=True,exist_ok=True)
    complete=_complete(directory,identity,binding)
    if complete is not None:return complete
    progress_path=directory/'progress.json'
    if progress_path.exists():
        previous=_json(progress_path)
        if previous.get('identity')!=identity or previous.get('binding')!=binding:
            raise ValueError('interrupted protected cache belongs to another freeze')
        attempt=int(previous.get('attempt',0))+1
        # Capture-level CacheBuilder has no mid-pass state_dict. Only its own
        # uncommitted files are reset; source and original archive are retained.
        for name in ('h','weight','delta','coords','d1','cells','capture','n_views'):
            (directory/f'{name}.npy').unlink(missing_ok=True)
            (directory/f'{name}.npy.tmp').unlink(missing_ok=True)
    else:
        if any(directory.iterdir()):
            raise FileExistsError('unbound protected cache output exists')
        attempt=1
    _atomic_json(progress_path,dict(status='pass_running_restart_on_interruption',
        attempt=attempt,identity=identity,binding=binding,batches_seen=0))
    builder=H.CacheBuilder(state,level='capture',capture_ids=captures,
                           path=directory/'h.npy',rule=rule)
    batches=0
    for batch in src.batches():
        builder.add(batch)
        batches+=1
        if batches%100==0:
            _atomic_json(progress_path,dict(status='pass_running_restart_on_interruption',
                attempt=attempt,identity=identity,binding=binding,batches_seen=batches))
    cache=builder.finalize(dict(identity=identity,trial_hash=fit['meta']['trial_hash'],
                                source=src.info,freeze_sha256=binding['freeze_sha256']))
    if cache.N!=TEST_CAPTURES or cache.K!=2112 or not np.array_equal(cache.a['capture'],captures):
        raise ValueError('completed protected cache shape/order differs')
    files={}
    for name,array in cache.a.items():
        target=directory/f'{name}.npy'
        if name!='h':
            temporary=target.with_name(target.name+'.tmp')
            with temporary.open('xb') as stream:
                np.save(stream,array,allow_pickle=False)
                stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,target)
        files[name]=dict(path=str(target),bytes=target.stat().st_size,sha256=_sha(target))
    if set(files)!={'weight','delta','coords','d1','cells','capture','n_views','h'}:
        raise ValueError('protected cache output field set differs')
    result=dict(schema='bodily_protected_geographic_cache/1',status='complete',
        identity=identity,binding=binding,meta=cache.meta,files=files,
        capture_count=TEST_CAPTURES,capture_ids_sha256=capture_sha256,batches=batches,
        interrupted_pass='capture-level accumulation restarts from the original guarded source')
    _atomic_json(directory/'manifest.json',result)
    _atomic_json(progress_path,dict(status='complete',attempt=attempt,identity=identity,
                                    binding=binding,batches_seen=batches,
                                    manifest_sha256=_sha(directory/'manifest.json')))
    return result
