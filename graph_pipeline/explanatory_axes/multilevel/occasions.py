"""Corroboration identity is stricter than equal-weight recorded-capture identity."""
import numpy as np
import pandas as pd

def evidence(frame):
    out=pd.DataFrame(index=frame.index)
    seq=frame.get('sequence_id',pd.Series('',index=frame.index)).fillna('').astype(str)
    verified=frame.identity_stratum.eq(0)&~seq.isin(['','-1','0','None','nan'])
    out['occasion_key']=pd.Series(pd.NA,index=frame.index,dtype='string')
    out.loc[verified,'occasion_key']=frame.loc[verified,'source_code'].astype(str)+':sequence:'+seq[verified]
    # The registered dependence union can link more than one acquisition
    # sequence. Keep sequence identity for description, but never count those
    # linked sequences as independent corroborating groups.
    out['corroboration_key']=pd.Series(pd.NA,index=frame.index,dtype='string')
    if 'group_id' in frame:
        known=verified & frame.group_id.notna() & frame.group_id.ge(0)
        out.loc[known,'corroboration_key']='group:'+frame.loc[known,'group_id'].astype('int64').astype(str)
    else:
        known=pd.Series(False,index=frame.index)
    out['occasion_status']=np.where(verified,'verified acquisition sequence','acquisition identity unresolved')
    out['independent_support_eligible']=known
    # Date/camera can disclose shared capture conditions; they never certify independence.
    out['date_camera_proxy']=frame.get('badge_key',pd.Series(pd.NA,index=frame.index))
    out['recorded_capture_key']=frame.capture_key
    return out

def summarize(frame,anchor=None):
    e=evidence(frame)
    if anchor is not None:
        anchor_frame=anchor.to_frame().T
        if 'group_id' in frame and pd.notna(anchor.get('group_id')):
            e=e[frame.group_id.isna() | frame.group_id.ne(anchor.group_id)]
        else:
            key=evidence(anchor_frame).occasion_key.iloc[0]
            if pd.notna(key):e=e[e.occasion_key.isna() | e.occasion_key.ne(key)]
    return dict(recorded_captures=len(e),verified_other_occasions=int(e.occasion_key.nunique()),
                verified_other_groups=int(e.corroboration_key.nunique()),
                unresolved_acquisition_captures=int((~e.independent_support_eligible).sum()),
                date_camera_proxies=int(e.date_camera_proxy.nunique()),
                reading='Distinct coordinates or panorama IDs do not establish independent acquisition')
