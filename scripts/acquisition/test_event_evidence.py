"""Known-answer tests of the acquisition-event evidence intake (event_evidence; a34, Codex a33 review):
  * segmentation splits at a time gap, at a spatial step and between two RECORDED devices; an unrecorded device (none / NaN) never splits;
  * incomplete or ambiguous records refuse (no proxy substituted);
  * the intake never promotes: campaign_identity_verified stays False; a review marks only the segments it names by digest, and a review naming
    an unknown digest refuses;
  * effective groups are conservative: one group per creator, merged across creators sharing a dependence component."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import event_evidence as EV


def _recs(rows):
    return pd.DataFrame([dict(provider='mapillary', provider_id=f'p{i}', capture=f'c{i}', source_pin='s' * 64, make=r.get('make', 'samsung'), model=r.get('model', 'SM-A725F'), sequence=r.get('seq', 'S1'),
                              creator=r.get('creator', 'u1'), captured_at_ms=int(r['t'] * 1000), lon=7.0 + r.get('x', 0.0) / 75000.0, lat=47.0) for i, r in enumerate(rows)])


def test_segments_split_at_gap_step_and_recorded_device_only():
    R = _recs([dict(t=0), dict(t=5, x=10), dict(t=10, x=20), dict(t=200, x=30), dict(t=205, x=1030), dict(t=210, x=1040, make='apple', model='iPhone'), dict(t=215, x=1050, make='none', model='none'), dict(t=220, x=1060, make=np.nan, model=np.nan)])
    S, X = EV.segment(R, max_gap_s=60, max_step_m=100)
    assert list(S.captures) == [3, 1, 1, 3] and S.devices.iloc[-1] == ['apple|iPhone'] and int(S.device_missing.iloc[-1]) == 2   # gap at 200 s, step at 1030 m, device change at 210 s; none / NaN join
    assert S.segment_id.is_unique and (S.max_gap_s <= 60).all()


def test_incomplete_records_refuse():
    R = _recs([dict(t=0), dict(t=5)])
    for col, val, msg in (('creator', 'none', 'required value'), ('captured_at_ms', None, 'required value'), ('source_pin', None, 'required value')):
        X = R.copy(); X.loc[0, col] = val
        with pytest.raises(EV.EvidenceRefused, match=msg): EV.validate(X)
    with pytest.raises(EV.EvidenceRefused, match='twice'): EV.validate(pd.concat([R, R.iloc[[0]]]))
    with pytest.raises(EV.EvidenceRefused, match='lack'): EV.validate(R.drop(columns=['source_pin']))


def test_intake_never_promotes_and_reviews_bind_digests():
    R = _recs([dict(t=0), dict(t=5), dict(t=500, creator='u2')]); S, X = EV.intake(R, dict(max_gap_s=60, max_step_m=100))
    assert set(S.status) == {'proposed_source_supported'} and not S.campaign_identity_verified.any()
    sid = S.segment_id.iloc[0]; S2, _ = EV.intake(R, dict(max_gap_s=60, max_step_m=100), review=dict(pin='r' * 64, decisions={sid: 'accepted_event'}))
    assert S2.set_index('segment_id').at[sid, 'status'] == 'reviewed_event_segment' and not S2.campaign_identity_verified.any() and (S2.status == 'proposed_source_supported').sum() == len(S2) - 1
    with pytest.raises(EV.EvidenceRefused, match='does not produce'): EV.intake(R, dict(max_gap_s=60, max_step_m=100), review=dict(pin='r' * 64, decisions={'0' * 64: 'accepted_event'}))
    with pytest.raises(EV.EvidenceRefused, match='pin'): EV.intake(R, dict(max_gap_s=60, max_step_m=100), review=dict(decisions={sid: 'accepted_event'}))


def test_effective_groups_are_conservative():
    R = _recs([dict(t=0), dict(t=5000), dict(t=0, creator='u2'), dict(t=0, creator='u3')]); S, X = EV.segment(R, 60, 100)
    n, roots = EV.effective_groups(S, X, {'c0': 'k1', 'c1': 'k9', 'c2': 'k1', 'c3': 'k3'}); assert len(S) == 4 and n == 2   # u1's two segments = one group; u2 shares component k1 with u1
