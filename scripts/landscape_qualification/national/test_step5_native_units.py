import numpy as np
import pandas as pd
from scripts.landscape_qualification.national.step5_native_units import label, one_fold, rank_for

def test_fixed_blocks_and_rank():
    assert label(np.array([0,1,0],dtype=np.int64),np.array([0,0,1],dtype=np.int64),3).tolist()==[0,1,2]
    u=pd.DataFrame({'stl_type':[1,2,3,3]})
    assert rank_for(np.array([True,True,False,False]),u)==(1,2)

def test_member_coordinate_group_and_whole_unit_exclusion():
    unit=pd.DataFrame({'stl_type':[1,2,3],'cell_id':[0,1,2]})
    # Unit 0 evaluates at (0,0). Unit 1 has a close member. Its entire unit
    # leaves, but the distant group that also occurs in unit 2 may remain.
    cunit=np.array([0,1,1,2]);groups=np.array([10,20,21,21]);xy=np.array([[0.,0.],[1999.,0.],[5000.,0.],[10000.,0.]])
    u_to_c=[np.array([0]),np.array([1,2]),np.array([3])]
    train,rows,stat=one_fold('outer_0',2000,np.array([False,True,True]),np.array([True,False,False]),unit,cunit,groups,xy,u_to_c)
    assert train.tolist()==[False,False,True]
    assert [r[-1] for r in rows]==['evaluation','excluded_buffer','training']
    assert stat['direct_buffer_captures']==1
