#!/usr/bin/env python3
"""Caption-free, source-balanced low-tunnel-mass photographic challenge."""
from pathlib import Path

import review_landscape_eligible_photos as probe

root = Path(__file__).resolve().parents[2]
probe.OUT = root / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/landscape_low_mass_photo_probe'
probe.SPEC = root / 'v2/landscape_low_mass_photo_probe_20260924.md'
probe.BANDS = (('low_upper', 0.02, 0.03, 3), ('low_lower', 0.0, 0.02, 3))

if __name__ == '__main__':
    probe.main()
