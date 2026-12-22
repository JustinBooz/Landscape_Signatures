#!/usr/bin/env python3
"""Write the a1 provider-screen recipe (pins every consumed input; caps and pacing from the handoff). Prints its sha256."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, providers as P

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--ledger', required=True); ap.add_argument('--network', action='store_true'); ap.add_argument('--raw-store', default=None); ap.add_argument('--revision', default='a2-screen-r3'); a = ap.parse_args()
W, B = CO.WORK, CO.BULK; REPO = CO.WORK.parents[1]   # the fixed DATA root (v2_data, handoff text); never the source tree, so a relocated source copy builds the same recipe
f = lambda p: dict(path=str(p), sha256=CO.sha(p)); MiB = 1 << 20
base = CO.load_json(W / 'acquisition_recipe_a1_camera_r3.json'); anchor = CO.load_json(B / 'exposure_history_anchor.json')
r = dict(schema='a1-provider-screen-recipe-v1', revision=a.revision, written=CO.now(), handoff=dict(path='v2/predictive_landscape_targeted_acquisition_20261028.md', sha256=CO.sha(REPO / 'v2/predictive_landscape_targeted_acquisition_20261028.md')), m6=base['m6'],
         exposure_history=dict(root=base['exposure_history']['root'], anchors=base['exposure_history']['anchors'], expected=anchor),
         provider_screen=dict(
             authorization=dict(id='predictive-acquisition-a1-dispatch-20261028', handoff_sha256=CO.sha(REPO / 'v2/predictive_landscape_targeted_acquisition_20261028.md'), dispatch_message_sha256=CO.sha(W / 'dispatch_a1_message.txt'),
                                scope='first remote METADATA-only tranche: at most 12 admitted settings, 512 attempts, 256 MiB received and decoded, 4 MiB per response, 2 attempts per key, <= 2 concurrent (serialized), 24 h active retrieval, <= 1 request / s (Flickr 0.5 / s, KartaView 60 / h), two capability calls for an uncertain provider; zero image requests'),
             ledger=dict(path=a.ledger, registered_state=dict(events=0, head='0' * 64)), network=bool(a.network),
             caps=dict(total=dict(attempts=512, decoded_bytes=256 * MiB, wire_bytes=256 * MiB, active_s=86400), per_attempt=dict(decoded_bytes=4 * MiB, wire_bytes=4 * MiB, deadline_s=90.0), per_key_attempts=2, capability_attempts=2, max_wait_s=900.0,
                       providers=dict(apple=dict(attempts=60, interval_s=1.0), google=dict(attempts=200, interval_s=1.0), mapillary=dict(attempts=30, interval_s=1.0), panoramax=dict(attempts=30, interval_s=1.0), commons=dict(attempts=30, interval_s=1.0),
                                      flickr=dict(attempts=30, interval_s=2.0), kartaview=dict(attempts=2, interval_s=60.0, uncertain=True))),
             timeouts=dict(connect_timeout=10.0, read_timeout=30.0, deadline_s=90.0), retry=dict(backoff_s=30.0, unparsed_retry_after_s=900.0),
             raw_store_root=a.raw_store or str(W / 'raw_source_records'), envelope_m=30.0, google_per_setting=6, link_radius_m=float(base['panel']['pair_max_m']), dependence_link_m=5.0,
             dependence_link_source='m6 setting rule: ordered pairs within 5 m share a setting, and setting membership is a link column of the accepted closure (metadata_intake/join.LINK_COLS)',
             executed_identities=[dict(deps='df57dcb3941109cf3577fb61a0471ce4446fb9067ea0f2d04170f0dbbf21f221', archive_manifest=f(W / 'code_archive/provider_screen_live_run_20261028/archive_manifest.json'),
                                       note='the live a1 metadata screen (165 attempts) executed by provider_screen.py 59b75fef (reviewed snapshot); its build step failed before outputs (parquet mixed-type column); outputs are rebuilt from the ledger by the repaired builder')],
             resources=dict(bulk_root=str(B), bulk_min_free_gib=150, home_root=str(W), home_reserve_gib=2, work_root=str(W), work_max_gib=2),
             settings_plan=dict(record=f(B / 'a1/settings_plan/settings_plan.json'), reviewed_code_sha256='5c0ddf0b0e9dbc4cd68c663d0acbabaac9f61a695d295ec5d9763dd76edf07ba', reviewed_recipe_sha256='32b89706c054bbcf3dd0703b15c9214053b4d0de2107d12b1bfa76d5005124d2',
                                review='reviews/a1/cohorts/preliminary_settings_plan_review.md'),
             files=dict(old_ledger=f(REPO / 'v2_data/biel_acquisition_20260930/ledger.parquet')), streetlevel_pins=P.pinned_digests(), flickr_secret_file=str(REPO / 'Flickr_secret.md'),
             tranche=dict(captures_per_event=2, max_captures=96, images_per_capture=dict(apple=4, google=4, mapillary=1, panoramax=1), max_bytes_per_image=dict(apple=8 * MiB, google=8 * MiB, mapillary=4 * MiB, panoramax=8 * MiB),
                          size_evidence='provider audit: Apple ~13 MB per 4-face panorama, Panoramax ~2.18 MB per image, Mapillary 1024 px ~92 KB; caps are per-image maxima, not estimates')))
CO.save_json(a.out, r); print(CO.sha(a.out))
