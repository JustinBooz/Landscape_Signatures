"""Independent generated direct-gather check; never opens models or image data."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/landscape_qualification/national')
from true_layer_pooling import pool_forward

L=(6,12,18,24); P=1089; W=1024
rng=np.random.default_rng(991)
labels=np.full((4,P),255,dtype=np.uint8)
# Every layer has the same 123 supported patches, but independent native cuts.
for li in range(4):
    labels[li,:123]=rng.integers(0,6,size=123,dtype=np.uint8)
    labels[li,li]=li
cnt=np.stack([(labels==part).sum(axis=1) for part in range(8)],axis=1).astype(np.uint16)
assert np.all(cnt[:,:6]>0) and np.all(cnt[:,6:]==0)
raw={l:rng.standard_normal((1,P,W),dtype=np.float32) for l in L}
# Large excluded values reveal accidental inclusion in a part mean.
for l in L: raw[l][:,123:,:]=100000.
out={'tokens':raw,'pt_raw':raw[24].copy(),'hook_rel_err':{l:0. for l in L}}
early=np.zeros((4,8),bool);early[:,6]=True
result=pool_forward(out,labels,cnt,early_stopped=early)
checked=0;max_abs=0.
for li,l in enumerate(L):
    for part in range(6):
        gathered=np.stack([raw[l][0,j].astype(np.float64) for j in range(P) if labels[li,j]==part])
        expected=(np.sum(gathered,axis=0,dtype=np.float64)/len(gathered)).astype(np.float32)
        actual=result['part_means'][li,part]
        np.testing.assert_array_equal(actual,expected)
        checked+=len(actual)
        max_abs=max(max_abs,float(np.max(np.abs(actual-expected))))
assert np.array_equal(result['counts'],cnt)
assert np.array_equal(result['valid'],cnt>0)
assert np.all(result['excluded_patch_counts']==P-123)
assert np.array_equal(result['excluded_mask'],labels==255)
assert np.all(np.isnan(result['part_means'][:,:,0][:,6:]))
assert np.all(result['part_status'][:,6]=='early_stopped')
assert np.all(result['part_status'][:,7]=='empty_unknown')
assert np.all(result['part_status'][:,:6]=='measured')
assert not np.array_equal(result['part_means'][0,0],result['part_means'][1,0])
# True zero must remain measured, distinct from empty NaN and unavailable layer.
zero={l:np.zeros((1,P,W),dtype=np.float32) for l in L}
z=pool_forward({'tokens':zero,'pt_raw':zero[24].copy(),'hook_rel_err':{l:0. for l in L}},labels,cnt)
assert np.all(z['part_means'][z['valid']]==0.)
assert np.isnan(z['part_means'][~z['valid']]).all()
# No object arrays or pickle are needed for a lossless one-row result.
b=io.BytesIO();np.savez(b,**result);payload=b.getvalue()
with np.load(io.BytesIO(payload),allow_pickle=False) as loaded:
    assert set(loaded.files)==set(result)
    for k in result: np.testing.assert_array_equal(loaded[k],result[k],strict=True)
# Refusals deliberately target silent mixing of non-native partitions/values.
def refused(fn):
    try:fn()
    except (ValueError,TypeError):return
    raise AssertionError('expected refusal')
badcnt=cnt.copy();badcnt[2,0]+=1
refused(lambda:pool_forward(out,labels,badcnt))
badlabels=labels.copy();badlabels[1,123]=0
refused(lambda:pool_forward(out,badlabels,cnt))
badout=dict(out);badout['tokens']=dict(raw);badout['tokens'].pop(12)
refused(lambda:pool_forward(badout,labels,cnt))
badraw=dict(out);badraw['pt_raw']=raw[24].copy();badraw['pt_raw'][0,0,0]+=10
refused(lambda:pool_forward(badraw,labels,cnt))
conflict=early.copy();conflict[0,0]=True
refused(lambda:pool_forward(out,labels,cnt,early_stopped=conflict))
signed=labels.astype(np.int16);signed[:,0]=-1
signed_count=np.stack([(signed==part).sum(axis=1) for part in range(8)],axis=1).astype(np.uint16)
assert np.all(signed_count.sum(axis=1)==122) and np.all((signed!=255).sum(axis=1)==123)
refused(lambda:pool_forward(out,signed,signed_count))
print(json.dumps({'status':'pass','checked_fp32_values':checked,'max_abs':max_abs,'parts_measured':int(result['valid'].sum()),'empty_early':int((result['part_status']=='early_stopped').sum()),'empty_unknown':int((result['part_status']=='empty_unknown').sum()),'excluded_per_layer':(P-123),'roundtrip_bytes':len(payload),'roundtrip_sha256':hashlib.sha256(payload).hexdigest(),'refusals':6}))
