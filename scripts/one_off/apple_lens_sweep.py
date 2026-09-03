#!/usr/bin/env python
"""apple_lens_sweep.py — O14's actual mitigation: a lens-model parameter sweep for the
Apple in-place reprojection, scored against a straightness objective.

RESEARCH_BRIEF O14 flagged that apple (27% of the corpus, 1.96M images) was "validated"
only by eyeball on one before/after montage. This measures it.

Design
------
The production recipe (scripts/archive_ingestion/reproject_fix.apple_face_to_rect, imported
VERBATIM here — never edited) pastes a stored full-res Apple face into a 4096x2048 equirect
canvas assuming the face's angular mapping is LINEAR in pixel:
    phi   = phi_start   + fu * fov_s ,  phi_start   = pi - fov_s/2
    theta = theta_start + fv * fov_h ,  theta_start = pi/2 - fov_h/2 - cy
then renders head-on with Equi2Pers at fov = min(2*below*0.95, deg(fov_s)*0.95, 72).

Two complementary experiments:

  (A) SYNTHETIC certification (known-answer, confound-free). A world scene of straight lines
      is a set of GREAT CIRCLES on the view sphere (any 3D straight line projects to a great
      circle; a rectilinear/gnomonic render maps great circles -> straight lines). We paint
      great circles into a synthetic face through the TRUE lens model, then render it through
      the production code under perturbed models. The straightness minimum MUST sit at truth.
      This certifies the harness end-to-end: if it recovers truth on synthetic data, an offset
      measured on real data is real. Line content is controlled, so there is no
      "content shrinks -> fewer/shorter chains" confound.

  (B) REAL faces. Same sweep on real Apple faces read from idle source tars, scored with the
      repo's certified instrument (qc_archetype_images.bow_metrics — chord-weighted median
      sagitta/chord). Confirms (A) on actual scene content, and measures the fallback-constants
      damage on the SAME faces (true metadata vs _FallbackLP).

Confound control: across the sweep the OUTPUT fov is held FIXED at the production value, so
every grid cell renders the same angular window and only the lens model varies. Letting the
output fov float with the lens scale would make "smaller lens -> narrower fov -> less
periphery -> less bow" a trivial monotone artifact and fake an offset. n_lines/chord length
are reported per cell so any residual content-sampling drift stays visible.

Outputs: graph_pipeline/outputs/qc/apple_lens_sweep.{md,json} (+ montages).
Read-only w.r.t. the live campaign: reads only tars on mounts the running apple job is not
touching; writes only under graph_pipeline/outputs/qc/.
"""
import os, sys, math, json, glob, time, argparse, tarfile, io
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from PIL import Image

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{REPO}/scripts/archive_ingestion")
sys.path.insert(0, f"{REPO}/graph_pipeline")

# Production recipe + fallback constants, imported VERBATIM (never edited).
from reproject_fix import (apple_face_to_rect, equi_to_pers, _FallbackLP, _apple_fallback_cm,
                           _z17_tile, OUT_SIZE)
# The certified line-bow instrument (selftest: straight grid p90<0.006, barrel p90>0.015).
from qc_archetype_images import bow_metrics, _selftest_distortion

QC_DIR = f"{REPO}/graph_pipeline/outputs/qc"
OUT_MD = f"{QC_DIR}/apple_lens_sweep.md"
OUT_JSON = f"{QC_DIR}/apple_lens_sweep.json"
MONT_DIR = f"{QC_DIR}/montages"
# Idle mount: the live apple job reads tars in (mount-dir, name) order and is on Data_1;
# "DISK_1/shards" sorts last and is nvme. Never read Data_1 here.
IDLE_TAR_GLOB = "/media/jubooz/DISK_1/shards/*apple*.tar"
EW, EH = 4096, 2048
_TILT_E2P = {}


# ------------------------------------------------------------------ lens model / rendering
class LP:
    """Stand-in for streetlevel LensProjection (only the 3 fields production reads)."""
    def __init__(self, fov_s, fov_h, cy):
        self.fov_s, self.fov_h, self.cy = fov_s, fov_h, cy


class CM:
    def __init__(self, fov_s, fov_h, cy):
        self.lens_projection = LP(fov_s, fov_h, cy)


def production_fov(fov_s, fov_h, cy):
    """The output fov production picks for a lens model (verbatim from apple_face_to_rect)."""
    below = math.degrees(fov_h / 2 - cy)
    return min(2 * below * 0.95, math.degrees(fov_s) * 0.95, 72.0)


def render(face_pil, fov_s, fov_h, cy, out_fov, roll=0.0, pitch=0.0):
    """Production paste + Equi2Pers, with the OUTPUT fov pinned (sweep confound control) and
    optional rig-tilt compensation. At (true params, production_fov, roll=pitch=0) this is
    byte-identical to apple_face_to_rect — asserted by verify_matches_production()."""
    equi = Image.new("RGB", (EW, EH), (0, 0, 0))
    phi_start = math.pi - (fov_s / 2)
    theta_start = (math.pi / 2) - (fov_h / 2) - cy
    fw = fov_s * (EH / math.pi)
    fh = fov_h * (EH / math.pi)
    equi.paste(face_pil.resize((math.ceil(fw), math.ceil(fh))),
               (math.ceil(phi_start * (EH / math.pi)), math.ceil(theta_start * (EH / math.pi))))
    if roll or pitch:
        arr = np.transpose(np.array(equi.convert("RGB")), (2, 0, 1))
        from equilib import Equi2Pers
        e2p = _TILT_E2P.get(out_fov)
        if e2p is None:
            e2p = _TILT_E2P[out_fov] = Equi2Pers(height=OUT_SIZE, width=OUT_SIZE, fov_x=out_fov)
        p = e2p(arr, rots={"roll": roll, "pitch": pitch, "yaw": 0.0})
        return Image.fromarray(np.transpose(p, (1, 2, 0)).astype("uint8"))
    return equi_to_pers(equi, 0.0, out_fov)


def verify_matches_production(face_pil, fov_s, fov_h, cy):
    """Guard: our sweep renderer at the production point == the production function, exactly."""
    prod, pfov = apple_face_to_rect(face_pil, CM(fov_s, fov_h, cy))
    ours = render(face_pil, fov_s, fov_h, cy, pfov)
    d = int(np.abs(np.asarray(prod, np.int16) - np.asarray(ours, np.int16)).max())
    assert d == 0, f"sweep renderer diverges from production by {d} levels"
    assert abs(pfov - production_fov(fov_s, fov_h, cy)) < 1e-9
    return pfov


# ------------------------------------------------------------------ (A) synthetic scene
def synth_face(fov_s, fov_h, cy, n_lines=13, size=None, seed=0):
    """A synthetic Apple face whose content is a PENCIL of GREAT CIRCLES painted through the
    TRUE lens model. Great circles == the images of 3D straight lines, so a correct rectilinear
    render must return them perfectly straight. Convention-robust: any consistent spherical
    parameterisation differs from equilib's by at most a rigid rotation, and rotations map
    great circles to great circles.

    NON-CROSSING by construction (this matters — the instrument merges crossing chains into one
    component and rejects them as blobs, which silently destroys the known answer): all circles
    of the pencil share the same antipodal pair +-d, and d is placed ~75 deg off the view centre
    so the only intersections lie far OUTSIDE the ~39 deg window. Physically this is a family of
    parallel 3D lines receding to one vanishing point (building floors, road edges) — realistic
    and, unlike world-verticals, genuinely sensitive to a fov_h/cy error (verticals map to
    phi=const and stay straight under any vertical rescale, so a vertical-only scene would be
    blind to exactly the error we are hunting).

    Resolution/linewidth are derived from the rig, not fixed: the face is generated at exactly
    the equirect paste size (so the paste resamples nothing), and the line half-width is set so
    every rig renders a ~3 px line. A fixed 2 px line at a fixed face size fragments under the
    wider rigs' downsampling (rig B renders at 66.5 deg vs rig A's 39 deg) and the fragments
    read as spurious bow — that is a property of my scene, not of the lens model, and the
    known-answer gate correctly rejected it."""
    rng = np.random.default_rng(seed)
    if size is None:                       # native paste size: no resampling at paste time
        size = (math.ceil(fov_s * (EH / math.pi)), math.ceil(fov_h * (EH / math.pi)))
    # ~3 px rendered line for any rig: px_per_rad = OUT_SIZE / fov_rad
    px_per_rad = OUT_SIZE / math.radians(production_fov(fov_s, fov_h, cy))
    half_w = 1.5 / px_per_rad
    W, H = size
    fu = (np.arange(W) + 0.5) / W
    fv = (np.arange(H) + 0.5) / H
    phi = (math.pi - fov_s / 2) + fu * fov_s
    theta = ((math.pi / 2) - fov_h / 2 - cy) + fv * fov_h
    PH, TH = np.meshgrid(phi, theta)
    v = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
    img = np.full((H, W), 245.0)
    # view-centre direction
    c_phi, c_th = math.pi, (math.pi / 2) - cy
    c = np.array([math.sin(c_th) * math.cos(c_phi), math.sin(c_th) * math.sin(c_phi),
                  math.cos(c_th)])
    b1 = np.cross(c, [0, 0, 1.0]); b1 /= np.linalg.norm(b1)
    b2 = np.cross(c, b1); b2 /= np.linalg.norm(b2)
    # vanishing direction d: 75 deg off-centre, azimuth psi (seeded) -> pencil orientation
    psi = rng.uniform(0, 2 * math.pi)
    beta = math.radians(75.0)
    d = math.cos(beta) * c + math.sin(beta) * (math.cos(psi) * b1 + math.sin(psi) * b2)
    d /= np.linalg.norm(d)
    # orthonormal basis of the plane of normals (every n _|_ d  =>  circle passes through +-d)
    u = np.cross(d, c)
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(d, [0, 0, 1.0])
    u /= np.linalg.norm(u)
    w = np.cross(d, u); w /= np.linalg.norm(w)
    # c.n = A*cos(a - a0): choose a so the circle sits at angular offset t from the view centre
    cu, cw = float(c @ u), float(c @ w)
    A = math.hypot(cu, cw)
    a0 = math.atan2(cw, cu)
    for t in np.linspace(-0.30, 0.30, n_lines):
        if abs(t) > A:
            continue
        a = a0 + math.acos(max(-1.0, min(1.0, t / A)))
        n = math.cos(a) * u + math.sin(a) * w
        n /= np.linalg.norm(n)
        img[np.abs(v @ n) < half_w] = 25.0
    return Image.fromarray(np.stack([img] * 3, -1).astype(np.uint8))


# ------------------------------------------------------------------ tar / face reading
def idle_tar_index():
    return {os.path.basename(p): p for p in glob.glob(IDLE_TAR_GLOB)}


def sample_faces(n_panos, seed=0):
    tars = idle_tar_index()
    m = pd.read_parquet(f"{REPO}/graph_pipeline/outputs/manifest.parquet",
                        columns=["source", "suffix", "pano_id", "embedding_file",
                                 "sample_key", "lat", "lon"])
    a = m[m.source == "apple"].copy()
    a["tar"] = a.embedding_file.str.replace(".pt", ".tar", regex=False)
    a = a[a.tar.isin(tars)]
    a = a[a.suffix == "face0_face2"]         # wide faces: most straight structure per frame
    pids = a.pano_id.drop_duplicates()
    pids = pids.sample(n=min(n_panos, len(pids)), random_state=seed)
    a = a[a.pano_id.isin(pids)].drop_duplicates("pano_id").copy()
    a["tar_path"] = a.tar.map(tars)
    return a.sort_values(["tar", "sample_key"])


def read_faces_grouped(rows, tag="img1"):
    """One sequential pass per tar (same discipline as production's _apple_collect_group)."""
    out = {}
    for tar_path, g in rows.groupby("tar_path"):
        want = {f"{sk}.{tag}.jpg": pid for sk, pid in zip(g.sample_key, g.pano_id)}
        try:
            with tarfile.open(tar_path, "r") as tf:
                for mem in tf:
                    if mem.name in want:
                        try:
                            out[want[mem.name]] = tf.extractfile(mem).read()
                        except Exception:
                            pass
                        want.pop(mem.name)
                        if not want:
                            break
        except Exception as e:
            print(f"[warn] tar {os.path.basename(tar_path)}: {e}", flush=True)
    return out


# ------------------------------------------------------------------ metadata
def _haversine(lat1, lon1, lat2, lon2):
    rl1, rl2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(rl1) * math.cos(rl2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 12742000.0 * math.asin(math.sqrt(a))


def fetch_metadata(rows, sleep=0.35):
    """pano_id -> lens/orientation dict. Uses the SAME z17 coverage-tile lookup + nearest-donor
    rule as production, so the metadata is exactly what production resolves."""
    from streetlevel import lookaround
    cache, meta = {}, {}
    for _, r in rows.iterrows():
        key = _z17_tile(r.lat, r.lon)
        tile = cache.get(key)
        if tile is None:
            for a in range(4):
                try:
                    tile = lookaround.get_coverage_tile_by_latlon(r.lat, r.lon)
                    break
                except Exception:
                    time.sleep(2 ** a)
            else:
                continue
            cache[key] = tile
            time.sleep(sleep)
        try:
            ipid = int(r.pano_id)
        except (TypeError, ValueError):
            continue
        pano = next((p for p in (tile.panos or []) if p.id == ipid), None)
        st = "metadata"
        if pano is None:
            st = "metadata_nearest"
            best, bd = None, 15.0
            for p in (tile.panos or []):
                d = _haversine(r.lat, r.lon, p.lat, p.lon)
                if d <= bd:
                    best, bd = p, d
            pano = best
        if pano is None or not pano.camera_metadata:
            continue
        lp = pano.camera_metadata[0].lens_projection      # face0 = the wide face we render
        try:
            pitch, roll = float(pano.pitch), float(pano.roll)
        except Exception:
            pitch = roll = float("nan")
        meta[r.pano_id] = dict(fov_s=float(lp.fov_s), fov_h=float(lp.fov_h), cy=float(lp.cy),
                               k2=float(lp.k2), k3=float(lp.k3), k4=float(lp.k4),
                               cx=float(lp.cx), pitch=pitch, roll=roll, status=st,
                               coverage=str(pano.coverage_type))
    return meta


# ------------------------------------------------------------------ sweep workers
def sweep_one(args):
    """One face over the (d_cy x s_fov) grid at a PINNED output fov."""
    key, jpg, lp, dcys, sfovs = args
    try:
        face = Image.open(io.BytesIO(jpg)).convert("RGB")
    except Exception as e:
        return [{"key": key, "error": str(e)[:80]}]
    fs, fh, cy = lp["fov_s"], lp["fov_h"], lp["cy"]
    out_fov = production_fov(fs, fh, cy)          # pinned across the whole grid
    rows = []
    for d in dcys:
        for s in sfovs:
            try:
                m = bow_metrics(render(face, fs * s, fh * s, cy + d, out_fov))
            except Exception as e:
                rows.append({"key": key, "d_cy": float(d), "s_fov": float(s),
                             "error": str(e)[:60]})
                continue
            m.update({"key": key, "d_cy": round(float(d), 4), "s_fov": round(float(s), 4),
                      "out_fov": out_fov})
            rows.append(m)
    return rows


def compare_one(args):
    """Production (true metadata) vs _FallbackLP constants vs tilt-corrected, on ONE face."""
    key, jpg, lp = args
    try:
        face = Image.open(io.BytesIO(jpg)).convert("RGB")
    except Exception as e:
        return {"key": key, "error": str(e)[:80]}
    out = {"key": key}
    fs, fh, cy = lp["fov_s"], lp["fov_h"], lp["cy"]
    # --- production: true per-pano metadata, its own output fov
    im_t, fov_t = apple_face_to_rect(face, CM(fs, fh, cy))
    mt = bow_metrics(im_t)
    out.update({f"true_{k}": v for k, v in mt.items()})
    out["true_fov"] = fov_t
    # --- fallback path: the FIXED constants the ~25% metadata-miss subset gets (face0 = wide)
    fb = _apple_fallback_cm(0).lens_projection
    im_f, fov_f = apple_face_to_rect(face, CM(fb.fov_s, fb.fov_h, fb.cy))
    mf = bow_metrics(im_f)
    out.update({f"fb_{k}": v for k, v in mf.items()})
    out["fb_fov"] = fov_f
    # --- fallback lens model rendered at the TRUE output fov (isolates lens error from framing)
    mfm = bow_metrics(render(face, fb.fov_s, fb.fov_h, fb.cy, fov_t))
    out.update({f"fbmatched_{k}": v for k, v in mfm.items()})
    # --- tilt: does compensating the recorded rig pitch/roll reduce bow?
    p, r = lp.get("pitch"), lp.get("roll")
    if p is not None and r is not None and np.isfinite(p) and np.isfinite(r):
        mtl = bow_metrics(render(face, fs, fh, cy, fov_t, roll=-r, pitch=-p))
        out.update({f"tilt_{k}": v for k, v in mtl.items()})
        out["pitch"], out["roll"] = p, r
    return out


# ------------------------------------------------------------------ synthetic certification
def _synth_cell(args):
    rig_name, fs, fh, cy, sd, dcys, sfovs = args
    face = synth_face(fs, fh, cy, seed=sd)
    out_fov = production_fov(fs, fh, cy)
    rows = []
    for d in dcys:
        for s in sfovs:
            m = bow_metrics(render(face, fs * s, fh * s, cy + d, out_fov))
            m.update({"rig": rig_name, "seed": sd, "d_cy": round(float(d), 4),
                      "s_fov": round(float(s), 4)})
            rows.append(m)
    return rows


def certify_synthetic(rigs, seeds=(0, 1, 2, 3)):
    """Known-answer gate. The scene must read ~straight at TRUE params (same order as the
    instrument's own straight-grid selftest) and must bow under perturbation. If this fails the
    harness cannot be trusted and the run aborts — a broken scene silently destroys the answer
    (crossing chains merge into one component and get rejected as blobs)."""
    out = []
    for rig_name, (fs, fh, cy) in rigs.items():
        pfov = production_fov(fs, fh, cy)
        for sd in seeds:
            face = synth_face(fs, fh, cy, seed=sd)
            t = bow_metrics(render(face, fs, fh, cy, pfov))
            p = bow_metrics(render(face, fs, fh, cy + 0.15, pfov))
            ok = t["n_lines"] >= 6 and t["bow_p50"] < 0.008 and p["bow_p50"] > 2 * t["bow_p50"]
            out.append(dict(rig=rig_name, seed=sd, true_p50=t["bow_p50"], true_p90=t["bow_p90"],
                            true_n=t["n_lines"], pert_p50=p["bow_p50"], ok=bool(ok)))
            if not ok:
                raise AssertionError(f"synthetic known-answer FAILED for {rig_name}/{sd}: "
                                     f"truth={t}, perturbed={p}")
    return pd.DataFrame(out)


def run_synthetic(dcys, sfovs, rigs, seeds=(0, 1, 2, 3), workers=5):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(rn, fs, fh, cy, sd, dcys, sfovs)
            for rn, (fs, fh, cy) in rigs.items() for sd in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_synth_cell, jobs):
            rows.extend(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ aggregation
def surface(df, val="bow_p50"):
    """Per-cell mean over faces of the per-face NORMALISED residual (each face's bow divided by
    its own production-point bow). Normalising per face prevents a few high-texture faces from
    dominating the surface, and makes 1.0 == 'as good as production' by construction."""
    base = df[(df.d_cy == 0.0) & (df.s_fov == 1.0)].set_index("key")[val]
    d = df[df.key.isin(base.index)].copy()
    d["rel"] = d[val].to_numpy() / d.key.map(base).to_numpy()
    g = d.groupby(["d_cy", "s_fov"]).agg(rel_mean=("rel", "mean"), rel_med=("rel", "median"),
                                         abs_med=(val, "median"), n=("rel", "size"),
                                         lines=("n_lines", "median")).reset_index()
    return g



# ------------------------------------------------------------------ main
# The three real lens rigs observed in Apple CAR coverage (survey of 5,635 panos / 21,540 face
# records: k2=k3=k4=cx=0 in 100% of them, and fov_s is always 2.15984 wide / 1.17810 narrow).
REAL_RIGS = {"A_dominant": (2.15984, 1.43990, 0.36216),   # 89.1% of surveyed faces
             "B": (2.15984, 1.83260, 0.30543),            #  8.2%
             "C": (2.15984, 1.61443, 0.27489)}            #  2.7%


def main():
    ap = argparse.ArgumentParser(description="O14 apple lens-model straightness sweep")
    ap.add_argument("--panos", type=int, default=160)
    ap.add_argument("--keep", type=int, default=120, help="faces kept after edge-chain ranking")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", default="all", choices=["all", "synth", "real"])
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(QC_DIR, exist_ok=True); os.makedirs(MONT_DIR, exist_ok=True)
    CACHE = f"{QC_DIR}/_apple_lens_sweep_cache"
    os.makedirs(CACHE, exist_ok=True)
    dcys = np.round(np.linspace(-0.15, 0.15, 9), 4)
    sfovs = np.round(np.linspace(0.85, 1.05, 9), 4)
    res = {"grid": {"d_cy": dcys.tolist(), "s_fov": sfovs.tolist()},
           "real_rigs": {k: dict(zip(("fov_s", "fov_h", "cy"), v)) for k, v in REAL_RIGS.items()},
           "fallback": {"fov_s_wide": _FallbackLP(True).fov_s, "fov_s_narrow": _FallbackLP(False).fov_s,
                        "fov_h": _FallbackLP(True).fov_h, "cy": _FallbackLP(True).cy}}

    print("[1] instrument selftest", flush=True)
    _selftest_distortion()

    if a.stage in ("all", "synth"):
        print("[2] synthetic known-answer certification", flush=True)
        cert = certify_synthetic(REAL_RIGS)
        print(cert.to_string(), flush=True)
        res["synthetic_certification"] = cert.to_dict("records")
        print("[3] synthetic sweep", flush=True)
        p = f"{CACHE}/synth.parquet"
        if os.path.exists(p):
            sdf = pd.read_parquet(p)
        else:
            sdf = run_synthetic(dcys, sfovs, REAL_RIGS, workers=a.workers)
            sdf.to_parquet(p, index=False)
        sdf["key"] = sdf.rig + "/" + sdf.seed.astype(str)
        ssurf = surface(sdf)
        res["synthetic_surface"] = ssurf.to_dict("records")
        best = ssurf.loc[ssurf.rel_med.idxmin()]
        res["synthetic_argmin"] = {"d_cy": float(best.d_cy), "s_fov": float(best.s_fov),
                                   "rel_med": float(best.rel_med)}
        print(f"  synthetic argmin: d_cy={best.d_cy:+.4f} s_fov={best.s_fov:.4f} "
              f"rel={best.rel_med:.3f}  (truth = 0.0 / 1.0)", flush=True)

    if a.stage in ("all", "real"):
        print("[4] sampling real faces from IDLE tars", flush=True)
        rows = sample_faces(a.panos, seed=a.seed)
        print(f"  {len(rows)} panos across {rows.tar.nunique()} idle tars", flush=True)
        print("[5] metadata (z17 coverage tiles, production rule)", flush=True)
        mp = f"{CACHE}/meta.json"
        if os.path.exists(mp):
            meta = json.load(open(mp))
        else:
            meta = fetch_metadata(rows)
            json.dump(meta, open(mp, "w"), indent=1)
        print(f"  metadata for {len(meta)}/{len(rows)} panos", flush=True)
        print("[6] reading faces (sequential pass per tar)", flush=True)
        faces = read_faces_grouped(rows[rows.pano_id.isin(meta)])
        print(f"  {len(faces)} faces read", flush=True)
        # rank by usable straight structure at the production point
        print("[7] ranking faces by edge-chain count", flush=True)
        rank = []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            jobs = [(k, faces[k], meta[k], [0.0], [1.0]) for k in faces]
            for r in ex.map(sweep_one, jobs):
                if r and "error" not in r[0]:
                    rank.append((r[0]["key"], r[0]["n_lines"], r[0]["bow_p50"]))
        rank.sort(key=lambda x: -x[1])
        keep = [k for k, n, _ in rank if n >= 5][:a.keep]
        print(f"  {len(keep)} faces with >=5 chains kept (median chains "
              f"{np.median([n for k,n,_ in rank if k in set(keep)]):.0f})", flush=True)
        res["real_n_faces"] = len(keep)
        res["real_face_rank_median_lines"] = float(np.median([n for k, n, _ in rank]))

        print("[8] real sweep", flush=True)
        p = f"{CACHE}/real.parquet"
        if os.path.exists(p):
            rdf = pd.read_parquet(p)
        else:
            out = []
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                jobs = [(k, faces[k], meta[k], dcys, sfovs) for k in keep]
                for i, r in enumerate(ex.map(sweep_one, jobs)):
                    out.extend(r)
                    if (i + 1) % 20 == 0:
                        print(f"  {i+1}/{len(keep)} faces", flush=True)
            rdf = pd.DataFrame(out)
            rdf.to_parquet(p, index=False)
        rdf = rdf[rdf.get("error").isna()] if "error" in rdf.columns else rdf
        rsurf = surface(rdf)
        res["real_surface"] = rsurf.to_dict("records")
        best = rsurf.loc[rsurf.rel_med.idxmin()]
        res["real_argmin"] = {"d_cy": float(best.d_cy), "s_fov": float(best.s_fov),
                              "rel_med": float(best.rel_med)}
        print(f"  real argmin: d_cy={best.d_cy:+.4f} s_fov={best.s_fov:.4f} "
              f"rel={best.rel_med:.3f}  (production = 0.0 / 1.0)", flush=True)
        # per-face argmin distribution -> is any offset systematic or just noise?
        fa = []
        for k, g in rdf.groupby("key"):
            b = g.loc[g.bow_p50.idxmin()]
            fa.append((float(b.d_cy), float(b.s_fov)))
        fa = np.array(fa)
        res["per_face_argmin"] = {
            "d_cy_median": float(np.median(fa[:, 0])), "d_cy_iqr": [float(np.quantile(fa[:, 0], .25)),
                                                                    float(np.quantile(fa[:, 0], .75))],
            "s_fov_median": float(np.median(fa[:, 1])), "s_fov_iqr": [float(np.quantile(fa[:, 1], .25)),
                                                                      float(np.quantile(fa[:, 1], .75))],
            "frac_at_production_d_cy": float((np.abs(fa[:, 0]) <= 0.0375).mean()),
            "frac_at_production_s_fov": float((np.abs(fa[:, 1] - 1.0) <= 0.025).mean()), "n": len(fa)}
        # sign test on the per-face argmin vs the production point
        from scipy import stats
        nz = fa[:, 0][fa[:, 0] != 0]
        res["per_face_argmin"]["d_cy_sign_test_p"] = (
            float(stats.binomtest((nz > 0).sum(), len(nz), 0.5).pvalue) if len(nz) else None)
        nz2 = fa[:, 1][fa[:, 1] != 1.0]
        res["per_face_argmin"]["s_fov_sign_test_p"] = (
            float(stats.binomtest((nz2 > 1.0).sum(), len(nz2), 0.5).pvalue) if len(nz2) else None)

        print("[9] production vs fallback vs tilt-corrected", flush=True)
        p = f"{CACHE}/compare.parquet"
        if os.path.exists(p):
            cdf = pd.read_parquet(p)
        else:
            out = []
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                for r in ex.map(compare_one, [(k, faces[k], meta[k]) for k in keep]):
                    out.append(r)
            cdf = pd.DataFrame(out)
            cdf.to_parquet(p, index=False)
        res["compare"] = _summarise_compare(cdf)
        res["metadata_survey"] = {
            "n_panos_meta": len(meta),
            "k_all_zero": bool(all(m["k2"] == 0 and m["k3"] == 0 and m["k4"] == 0 and m["cx"] == 0
                                   for m in meta.values())),
            "distinct_rigs": sorted({(round(m["fov_s"], 5), round(m["fov_h"], 5), round(m["cy"], 5))
                                     for m in meta.values()}),
            "pitch_abs_p50": float(np.nanmedian([abs(m["pitch"]) for m in meta.values()])),
            "pitch_abs_p90": float(np.nanquantile([abs(m["pitch"]) for m in meta.values()], .9)),
            "roll_abs_p50": float(np.nanmedian([abs(m["roll"]) for m in meta.values()])),
            "roll_abs_p90": float(np.nanquantile([abs(m["roll"]) for m in meta.values()], .9))}

    json.dump(res, open(OUT_JSON, "w"), indent=1, default=float)
    print(f"wrote {OUT_JSON}", flush=True)
    return res


def _summarise_compare(cdf):
    out = {"n": int(len(cdf))}
    for a, b in [("true", "fb"), ("true", "fbmatched"), ("true", "tilt")]:
        ca, cb = f"{a}_bow_p50", f"{b}_bow_p50"
        if ca not in cdf.columns or cb not in cdf.columns:
            continue
        d = cdf[[ca, cb]].dropna()
        if d.empty:
            continue
        from scipy import stats
        w = stats.wilcoxon(d[ca], d[cb])
        out[f"{a}_vs_{b}"] = {
            "n": int(len(d)), f"{a}_p50": float(d[ca].median()), f"{b}_p50": float(d[cb].median()),
            "ratio_median": float((d[cb] / d[ca]).median()),
            "frac_worse": float((d[cb] > d[ca]).mean()),
            "wilcoxon_p": float(w.pvalue)}
    for c in ("true_fov", "fb_fov"):
        if c in cdf.columns:
            out[c + "_median"] = float(cdf[c].median())
    return out


if __name__ == "__main__":
    main()
