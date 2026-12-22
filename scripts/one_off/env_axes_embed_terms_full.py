# Amendment 3 (env-axes, 2026-09-05): embed the measured vocabulary in the DINO.txt GLOBAL (full,
# 2048-d) text space — the image side is each sidecar's `global` vector. Same recipe as the patch
# matrix (dinotxt_bridge.embed_texts: Meta 80-template averaging, L2-normed), chunked to fit beside
# other GPU tenants. Run from graph_pipeline/ in the dinotxt env.
import os, sys, json, time, numpy as np, pandas as pd, torch
sys.path.insert(0, '.')
import dinotxt_bridge as DB
OUT = 'outputs_v2_vitl/region_terms'
voc = pd.read_parquet(f'{OUT}/vocabulary.parquet'); terms = [str(t) for t in voc.term]
model, tok, prov = DB._model()
t0 = time.time(); Tf_parts = []
B = int(os.environ.get('TERM_CHUNK', '128'))
for i in range(0, len(terms), B):
    Tf, _Tp = DB.embed_texts(model, tok, terms[i:i + B])
    Tf_parts.append(Tf.astype(np.float16))
    if (i // B) % 10 == 0:
        print(f'[embed-full] {i + B}/{len(terms)} ({time.time() - t0:.0f}s)', flush=True)
    torch.cuda.empty_cache()
Tf = np.concatenate(Tf_parts)
assert Tf.shape == (len(terms), 2048), Tf.shape
np.save(f'{OUT}/text_full_matrix.npy', Tf)
json.dump({'n_terms': len(terms), 'dim': 2048, 'space': 'DINO.txt global/full (concat cls-proj + patch-proj), L2-normed',
           'provenance': prov, 'templates': 'meta_templates (80)', 'chunk': B, 'seconds': time.time() - t0,
           'at': time.strftime('%Y-%m-%dT%H:%M:%S')}, open(f'{OUT}/text_full_matrix_meta.json', 'w'), indent=1)
print('DONE text_full_matrix', Tf.shape, flush=True)
