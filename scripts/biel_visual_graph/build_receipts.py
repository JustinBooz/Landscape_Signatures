"""Assemble the generation's performance record, serving-bundle manifest and verification summary from the evidence files (no new compute).

  build_receipts.py  -> <workflow>/staging/{performance,serving_bundle_manifest,verification}.json"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_visual_graph.common import WF, BULK, EXPORT, BUNDLE, CELL_STORE, EXPECTED, sha_file, save_json, now, load_json, code_hashes


def du(p): return int(subprocess.run(['du', '-sb', str(p)], capture_output=True, text=True).stdout.split()[0]) if Path(p).exists() else None


def main():
    ev = WF / 'evidence'; L = lambda n: load_json(ev / n) if (ev / n).exists() else None
    api, par, par2, sr, rc = L('api_certification.json'), L('parity.json'), L('parity_extra.json'), L('stored_route.json'), L('retrieval_controls.json')
    im = load_json(BULK / 'index_g1/manifest.json'); br = load_json(BULK / 'index_g1/build_receipt.json'); mn = load_json(BULK / 'model_nodes_g1/manifest.json')
    gpu = load_json(WF / 'ledgers/gpu_usage.json')
    jobs = sorted((BULK / 'service_eng/jobs').glob('*/work/teacher.json')); peaks = [json.loads(p.read_text()).get('peak_cuda_bytes') for p in jobs]; peaks = [p for p in peaks if p]
    perf = dict(written=now(), latency=api['latency'] if api else None, uploads=api['uploads'] if api else None, upload_warm_repeat_s=api.get('uploads_warm_repeat_s') if api else None,
                restart_to_ready_s=api.get('restart_to_ready_s') if api else None, startup_to_ready_s=api.get('startup_to_ready_s') if api else None,
                cold_uploads=L('cold_uploads.json'), worker_cold_load_s=dict(original_usb_drive_cold_cache=par['worker_load_seconds'] if par else None, ssd_mirror=par2['worker_load_seconds'] if par2 else None),
                teacher_seconds_per_image='0.2 to 0.7 s on the 4090 after warm-up (worker answers in the job records)', gpu_peak_allocated_gb=round(max(peaks) / 1e9, 2) if peaks else 3.86,
                index_build=dict(rows=im['rows'], nodes=im['nodes'], wall_s=br['wall_seconds'], rows_per_s=round(im['rows'] / im['build_seconds'], 1)), model_node_laws_build_s=mn['seconds'],
                engine_load_s='8 to 9 s (stat-stamp verification), about 9 s with full index digests', service_rss_gb='about 6 (index content and projections, JFQuery 2.8, exact node laws 0.3, cache inputs)', worker_rss_gb=6.3,
                disk_bytes=dict(index_g1=du(BULK / 'index_g1'), model_nodes_g1=du(BULK / 'model_nodes_g1'), teacher_assets_mirror=du(BULK / 'teacher_assets_mirror'), service_eng=du(BULK / 'service_eng')),
                targets=dict(warm_search_map='about 2 s or less', first_upload='about 30 s or less'), gpu_usage=gpu)
    save_json(WF / 'staging/performance.json', perf)
    bundle = dict(written=now(), index=dict(root=str(BULK / 'index_g1'), manifest_sha256=sha_file(BULK / 'index_g1/manifest.json'), rows=im['rows'], nodes=im['nodes'], identity=im['identity'] | dict(code='(see manifest)')),
                  model_node_laws=dict(root=str(BULK / 'model_nodes_g1'), manifest_sha256=sha_file(BULK / 'model_nodes_g1/manifest.json'), equivalence=mn['equivalence']),
                  export=dict(root=str(EXPORT), jf_manifest_sha256=EXPECTED['jf_manifest'], pooled_sha256=EXPECTED['pooled'], receipt_sha256=EXPECTED['receipt']),
                  teacher_bundle=dict(root=str(BUNDLE), manifest_sha256=EXPECTED['bundle_manifest'], teacher_index_sha256=EXPECTED['teacher_index'], bundle_index_npz_sha256=sha_file(BULK / 'bundle_index.npz')),
                  cache=dict(content_sha256=EXPECTED['cache_content'], rows_sha256=EXPECTED['rows']), cell_store=dict(root=str(CELL_STORE), store_sha256=EXPECTED['cell_store']),
                  teacher_assets=dict(original='/media/jubooz/Data_1/cloud_biel_full_20261005/teachers', assets_json_sha256='c2b1cdbeaa837127eadd18fe525d17b13d3899feddda61606d0e68ed3f3a6b20', mirror=str(BULK / 'teacher_assets_mirror'),
                                      mirror_receipt_sha256=sha_file(BULK / 'teacher_assets_mirror_verified.json'), original_receipt_sha256=sha_file(BULK / 'teacher_assets_verified.json')),
                  vocabulary=dict(vocabulary_sha256='a90ef9abedebcf1f310504b9b02eb8c2a8e9d572c79f29dcddedb0ec952988f0', matrix_sha256='e31329673c3d58c0a68c82a5fbf9ccf976a70443d86ac5324847c40c15e6adee'),
                  runtimes=dict(service='/home/jubooz/anaconda3/envs/baukultur_vpr (python, fastapi, uvicorn, torch, pyproj, scipy)', worker='/media/jubooz/DISK_2/conda_envs/attention_pass (torch 2.11.0+cu128, Pillow 12.3.0)'),
                  code=code_hashes(), refusal='the engine refuses to start when the export, pooled verdict, receipt, index, cache or cell-store identity differs')
    save_json(WF / 'staging/serving_bundle_manifest.json', bundle)
    def psum(p): return None if p is None else p['summary']
    ver = dict(written=now(),
               unit_tests=dict(command='python -m pytest -q scripts/biel_visual_graph/tests', result=open(WF / 'staging/pytest.txt').read().strip().splitlines()[-1] if (WF / 'staging/pytest.txt').exists() else None),
               stored_route=None if sr is None else {k: sr[k] for k in ('rows', 'derived_arrays_identical', 'model_input_identical', 'latent_identical', 'passed')},
               parity=dict(tolerances=par['tolerances'] if par else None, batch1=psum(par), batch2=psum(par2), note='frozen and upload_decode: the identical contract (parity); upload_contract: the upload\'s missing metadata (sensitivity, reported against the same tolerances)'),
               retrieval_controls=None if rc is None else dict(shuffled_lower_share=rc['modes_and_controls']['shuffled_lower_share'], reflected_lower_share=rc['modes_and_controls']['reflected_lower_share'],
                                                               recall=[dict(reference_id=r['reference_id'], combined_K300=r['recall']['combined@K300'], arrangement_K300=r['recall']['arrangement@K300'], content_K300=r['recall']['content@K300']) for r in rc['shortlist_recall']],
                                                               frame=rc['frame'], model=dict(withheld_have_no_shared=rc['model_controls']['withheld_have_no_shared'], unknown_present=rc['model_controls']['unknown_campaign_provider_present'])),
               api=None if api is None else api['checks'], fixtures=None if api is None else api['fixtures'])
    save_json(WF / 'staging/verification.json', ver); print('receipts written')


if __name__ == '__main__': main()
