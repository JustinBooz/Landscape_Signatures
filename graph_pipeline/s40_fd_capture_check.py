#!/usr/bin/env python
"""Capture-sequence badge for the FD-lineage-specific atoms (the s39 badge, reproduced: per atom in its top lineage the
share of in-lineage firings from the top capture day x camera key and the number of capture days; sequence_concentrated
when top share > 0.5 or < 5 days, else multi_sequence). Writes regional_atoms_fd/zone_specific_capture_check.parquet."""
import os, sys, numpy as np, pandas as pd
from scipy import sparse
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
os.environ.setdefault("LANDSCAPE_VARIANT", "7b_v2")
import s40_targeted_caption_select as S40
from interrogation import io as iio
A = os.path.join(_HERE, "outputs_v2_7b", "regional_atoms_fd"); LAYER = "fd_region"
al = pd.read_parquet(f"{A}/atom_layer_class.parquet"); zs = al[(al.layer == LAYER) & (al.geo_class == "zone-specific")]
fu = pd.read_parquet(f"{A}/units/frame_units.parquet", columns=["row", LAYER]); rows = fu.row.to_numpy(); lab = fu[LAYER].to_numpy()
codes = sparse.load_npz(f"{A}/fields/codes_selector.npz").tocsc()
man = iio.manifest_cols(["source", "capture_date", "camera_make", "camera_model"], "7b_v2")
out = []
for r in zs.itertuples():
    col = codes.getcol(int(r.atom)); idx = col.indices; inz = lab[idx] == int(r.top_class_by_indval); fr = rows[idx[inz]]
    if len(fr) == 0:
        out.append({"atom": int(r.atom), "zone": int(r.top_class_by_indval), "n_fire_in_zone": 0, "known_frac": 0.0, "n_days": 0, "top_seq_share": 0.0, "n_seq": 0, "top_seq": "", "top_source": "", "badge": "unbadged"}); continue
    m = man.iloc[fr]; key = S40.capture_key(m); vc = pd.Series(key).value_counts()
    known = ~pd.Series(key).str.startswith("unknown"); days = pd.Series(key)[known].str.split("|").str[0].nunique()
    top = vc.index[0]; share = vc.iloc[0] / len(fr)
    out.append({"atom": int(r.atom), "zone": int(r.top_class_by_indval), "n_fire_in_zone": int(len(fr)), "known_frac": float(known.mean()), "n_days": int(days),
                "top_seq_share": float(share), "n_seq": int(len(vc)), "top_seq": str(top), "top_source": str(m.source.astype(str).value_counts().index[0]),
                "badge": "sequence_concentrated" if (share > 0.5 or days < 5) else "multi_sequence"})
df = pd.DataFrame(out); df.to_parquet(f"{A}/zone_specific_capture_check.parquet", index=False)
print("badges", df.badge.value_counts().to_dict(), "atoms", len(df))
