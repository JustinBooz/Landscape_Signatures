"""Public Biel graph from one already saved teacher measurement row.

No image, tower, teacher weights, text terms, or inference are loaded here.
The existing modelinput -> archive -> graph operators remain the instrument.
This is a local city-derived engineering graph, not national validation.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REQUIRED={
    'al_q':((1089,1024),'int8'),
    'al_s':((1089,),'float16'),
    'support33':((1089,),'float32'),
    'labels':((4,1089),'uint8'),
    'E':((64,),'bool'), 'U':((64,),'bool'),
    'C':((64,),'bool'), 'invalid':((64,),'bool'),
    'recomputed_mask_scores':((64,2),'float16'),
    'biel_atom_ids':((1089,64),'int32'),
    'biel_atom_values':((1089,64),'float16'),
    'cell_depth':((33,33),'float32'),
    'cell_valid':((33,33),'float32'),
    'cell_normals':((33,33,3),'float32'),
    'node_tier':((4,8),'uint8'),
    'node_dist':((4,8),'float32'),
    'pp':((4,8,8),'float32'),
}
DERIVED=('tier','rel_depth','rel_occl','rel_touch','pair_attention')


def _operators():
    root=Path(__file__).resolve().parents[3]
    path=str(root/'graph_pipeline/attention_lane')
    if path not in sys.path:sys.path.insert(0,path)
    from biel_visual_graph import modelinput as MI, archive as AR, graph as G
    return MI.derive,AR.worker_row,G.build,G.public,G.components


def _check_meta(metadata):
    if not isinstance(metadata,dict):raise ValueError('saved metadata object required')
    identity=metadata.get('observation_id');pixel=metadata.get('pixel_sha256')
    if not isinstance(identity,str) or not identity:
        raise ValueError('exact observation_id required')
    if (not isinstance(pixel,str) or len(pixel)!=64 or
            any(c not in '0123456789abcdef' for c in pixel)):
        raise ValueError('exact lowercase pixel_sha256 required')
    status=metadata.get('status')
    if status not in ('measured','mask_excluded'):
        raise ValueError('unsupported saved teacher status')
    return identity,pixel,status


def _check_arrays(arrays):
    if not hasattr(arrays,'keys'):raise ValueError('saved array mapping required')
    missing=sorted(set(REQUIRED)-set(arrays))
    if missing:raise ValueError('missing required saved graph fields: '+','.join(missing))
    for name,(shape,dtype) in REQUIRED.items():
        value=np.asarray(arrays[name])
        if value.shape!=shape or value.dtype!=np.dtype(dtype):
            raise ValueError(f'saved graph field {name} shape/dtype mismatch')
    # The source graph treats support>=0.5; an invalid support cannot be a cell.
    if not np.isfinite(arrays['support33']).all():
        raise ValueError('nonfinite saved support33')
    lab=np.asarray(arrays['labels'])
    if not np.all((lab<8)|(lab==255)):
        raise ValueError('saved part label outside 0..7/255')


def graph_from_saved_measurements(arrays, metadata, *, text_matrix=None,
                                  terms=None, text_source_sha256=None,
                                  derive_fn=None):
    """Return exact public graph and identity/status from saved measurements.

    The default derive function is the frozen `MI.derive`; injection exists for
    generated tests only. No missing measured field is fabricated. Optional
    inherited text associations require caller-supplied bound term inputs.
    """
    identity,pixel,status=_check_meta(metadata)
    base=dict(observation_id=identity,pixel_sha256=pixel,teacher_status=status,
              graph_status=None,missing_fields=[],graph=None)
    if status!='measured':
        base['graph_status']='unavailable: saved teacher status '+status
        return base
    if not isinstance(metadata.get('camera'),dict):
        raise ValueError('measured row needs saved camera metadata')
    _check_arrays(arrays)
    if (text_matrix is None)!=(terms is None):
        raise ValueError('text matrix and terms must be supplied together')
    if text_matrix is not None:
        matrix=np.asarray(text_matrix)
        if (matrix.ndim!=2 or matrix.shape[1]!=1024 or matrix.shape[0]<9 or
                matrix.dtype.kind not in 'f' or not np.isfinite(matrix).all() or
                len(terms)!=matrix.shape[0] or
                not isinstance(text_source_sha256,str) or len(text_source_sha256)!=64 or
                any(c not in '0123456789abcdef' for c in text_source_sha256)):
            raise ValueError('bound term vectors/names required for optional words')
    derive,worker,build,public,components=_operators()
    if derive_fn is not None:derive=derive_fn
    # The original builder allocates dense component-pair matrices even in
    # display mode. Count with its own component rule before those allocations.
    slots=np.asarray(arrays['labels'])[1].astype(np.int64)
    slots=np.where(slots==255,-1,slots)
    _,table=components(slots,np.asarray(arrays['support33'])>=0.5)
    if len(table)>1000:raise ValueError('graph refused: over 1000 components')
    res={k:np.asarray(arrays[k]) for k in REQUIRED}
    res['camera']=metadata['camera'];res['status']=status
    derived=derive(res)
    missing=sorted(set(DERIVED)-set(derived))
    if missing:raise ValueError('derived graph fields absent: '+','.join(missing))
    row=worker(res,derived)
    graph=public(build(row,text_matrix,terms,edges='display'))
    base['graph_status']='measured_public_graph'
    base['graph']=graph
    if text_matrix is not None:base['text_source_sha256']=text_source_sha256
    return base
