import numpy as np
import pandas as pd
import pytest
from capture_split import partition


def fixture():
    n=60
    return pd.DataFrame(dict(observation_id=[f'i{i:03}' for i in range(n)],pixel_sha256=[f'p{i}' for i in range(n)],source_capture_group=[f'c{i}' for i in range(n)],source_view_group=[f'v{i}' for i in range(n)],recorded_sequence_group=['']*n,camera_e=np.arange(n)*1000.,camera_n=np.zeros(n),provider=['test']*n))


def test_order_invariance_and_capture_crossing_removal():
    f=fixture();a,r=partition(f)
    assert r['status']=='split_frozen_recorded_keys_disjoint'
    assert r['sequence_known_rows']==0
    b,_=partition(f.sample(frac=1,random_state=9))
    pd.testing.assert_frame_equal(a,b)
    i=a.index[a.split=='train'][0];j=a.index[a.split=='test'][0]
    f.loc[[i,j],'source_capture_group']='shared'
    b,r=partition(f)
    assert (b.loc[[i,j],'split']=='excluded').all()
    assert all(v==0 for sides in r['overlap'].values() for v in sides.values())


def test_duplicate_identity_refused():
    f=fixture();f.loc[1,'observation_id']=f.loc[0,'observation_id']
    with pytest.raises(ValueError,match='duplicate'):partition(f)
