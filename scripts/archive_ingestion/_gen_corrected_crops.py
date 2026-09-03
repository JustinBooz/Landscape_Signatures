"""Emit individual 518 CORRECTED crops (the true 'corrected' clean class) by reusing the
validated reprojection prototypes. Apple = local tars + lookaround metadata; Google = pano
re-download. CPU-only, resilient/resumable. Writes to crop_audit/corrected/<src>_<pid>_<suf>.jpg
plus a manifest CSV. Usage: python _gen_corrected_crops.py --n-apple 30 --n-google 20
"""
import os, io, glob, tarfile, json, math, argparse, importlib.util, random, csv
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "graph_pipeline/outputs/crop_audit/corrected")
AI = os.path.join(ROOT, "scripts/archive_ingestion")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AI, name + ".py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def gen_apple(n, rows):
    ap = _load("_proto_apple_reproject")
    from streetlevel import lookaround
    got = 0
    for t in sorted(glob.glob("/media/jubooz/Data_1/dataset-apple-recovery-*.tar")):
        if got >= n:
            break
        try:
            tf = tarfile.open(t)
        except Exception:
            continue
        with tf:
            members = {m.name: m for m in tf if m.isfile()}
            stems = sorted({nm.rsplit(".", 2)[0] for nm in members if nm.endswith(".meta.json")})
            random.Random(t).shuffle(stems)
            for stem in stems:
                if got >= n:
                    break
                try:
                    meta = json.load(tf.extractfile(members[stem + ".meta.json"]))
                    img1 = Image.open(io.BytesIO(tf.extractfile(members[stem + ".img1.jpg"]).read())).convert("RGB")
                    img2 = Image.open(io.BytesIO(tf.extractfile(members[stem + ".img2.jpg"]).read())).convert("RGB")
                    pid = int(meta["pano_id"])
                    tile = lookaround.get_coverage_tile_by_latlon(meta["lat"], meta["lon"])
                    match = [p for p in tile.panos if p.id == pid]
                    if not match:
                        continue
                    pano = match[0]; f_a, f_b = ap.SUF_FACES[meta["suffix"]]
                    for img, fi, tag in [(img1, f_a, "a"), (img2, f_b, "b")]:
                        if got >= n:
                            break
                        p = os.path.join(OUT, f"apple_{pid}_{meta['suffix']}_{tag}.jpg")
                        if not os.path.exists(p):
                            ap.rectilinear_from_face(img, pano.camera_metadata[fi], pano).save(p, quality=92)
                        rows.append(("apple", pid, meta["suffix"], tag, p)); got += 1
                        print("apple corrected", got, pid, meta["suffix"], tag, flush=True)
                except Exception as e:
                    print("apple ERR", type(e).__name__, str(e)[:60], flush=True)
    return got


def gen_google(n, rows):
    gp = _load("_proto_google_reproject")
    m = pd.read_parquet(os.path.join(ROOT, "graph_pipeline/outputs/manifest.parquet"),
                        columns=["source", "suffix", "pano_id", "lat", "lon"])
    g = m[m.source == "google"].drop_duplicates("pano_id").sample(n * 4, random_state=7)
    got = 0
    for _, r in g.iterrows():
        if got >= n:
            break
        try:
            pano, how = gp.resolve_by_coords(r.pano_id, r.lat, r.lon)
            if not pano:
                continue
            zoom = min(3, len(pano.image_sizes) - 1); equi = gp.get_equi(pano, zoom)
            if equi.width != 2 * equi.height:
                continue
            ya, yb = gp.YAWS[r.suffix]
            for yaw, tag in [(ya, "a"), (yb, "b")]:
                if got >= n:
                    break
                p = os.path.join(OUT, f"google_{r.pano_id}_{r.suffix}_{tag}.jpg")
                if not os.path.exists(p):
                    gp.new_crop(equi, yaw).save(p, quality=92)
                rows.append(("google", r.pano_id, r.suffix, tag, p)); got += 1
                print("google corrected", got, r.pano_id, r.suffix, tag, flush=True)
        except Exception as e:
            print("google ERR", type(e).__name__, str(e)[:60], flush=True)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-apple", type=int, default=30)
    ap.add_argument("--n-google", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    na = gen_apple(a.n_apple, rows)
    ng = gen_google(a.n_google, rows)
    with open(os.path.join(OUT, "corrected_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source", "pano_id", "suffix", "tag", "path"]); w.writerows(rows)
    print(f"DONE apple={na} google={ng} total={len(rows)}")


if __name__ == "__main__":
    main()
