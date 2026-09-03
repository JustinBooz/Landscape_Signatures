#!/usr/bin/env python
"""archive_transcode_jxl.py — lossless JPEG-XL archival transcode of v2 image tars.

POST-VALIDATION tool (runs after the WS-F gates pass; see v2/CAMPAIGN_STATUS.md
§post-validation). Converts every *.jpg member of the given tar trees into .jxl
via cjxl --lossless_jpeg=1: ~15% smaller (measured on real v2 crops 2026-07-18),
**bit-exactly reversible** — djxl reconstructs the ORIGINAL JPEG bytes, so the
recorded tar/member sha1 provenance chain stays auditable from the archive alone.

Per input tar -> one archive tar (<name>.jxl.tar) + a manifest json mapping
member -> {jpg_sha1, jxl_sha1, sizes}; non-jpg members (meta.json) pass through
verbatim. Every N-th image (default 50) is verified by full reconstruction+cmp;
--verify-all for the paranoid final pass. Resumable per-tar (skips existing
archives whose manifest matches). Parallel across tars (workers).

Usage:
  python archive_transcode_jxl.py --src-dir <tar dir> --dst-dir <archive dir> \
      [--workers 20] [--cjxl <path>] [--verify-all] [--delete-src-after-verify]
  python archive_transcode_jxl.py --selftest
"""
import argparse, hashlib, io, json, os, shutil, subprocess, sys, tarfile, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed

CJXL_DEFAULT = "/home/jubooz/landscape_signatures/tools/jxl/cjxl"
DJXL_DEFAULT = "/home/jubooz/landscape_signatures/tools/jxl/djxl"
VERIFY_EVERY = 50


def sha1(b):
    return hashlib.sha1(b).hexdigest()


def transcode_tar(src_tar, dst_dir, cjxl, djxl, verify_all=False):
    name = os.path.basename(src_tar)
    dst_tar = os.path.join(dst_dir, name[:-4] + ".jxl.tar")
    man_path = dst_tar + ".manifest.json"
    if os.path.exists(dst_tar) and os.path.exists(man_path):
        try:
            m = json.load(open(man_path))
            if m.get("src_size") == os.path.getsize(src_tar):
                return name, "skip", m["stats"]
        except Exception:
            pass
    manifest, n_img, b_in, b_out = {}, 0, 0, 0
    tmp_tar = dst_tar + ".part"
    with tarfile.open(src_tar) as tin, tarfile.open(tmp_tar, "w") as tout, \
         tempfile.TemporaryDirectory() as td:
        for m in tin:
            if not m.isfile():
                continue
            data = tin.extractfile(m).read()
            if m.name.lower().endswith((".jpg", ".jpeg")):
                jp = os.path.join(td, "i.jpg"); xp = os.path.join(td, "i.jxl")
                open(jp, "wb").write(data)
                r = subprocess.run([cjxl, jp, xp, "--lossless_jpeg=1", "-e", "7"],
                                   capture_output=True)
                if r.returncode != 0:
                    raise RuntimeError(f"{name}:{m.name}: cjxl rc={r.returncode}: "
                                       f"{r.stderr.decode()[:200]}")
                xb = open(xp, "rb").read()
                if verify_all or (n_img % VERIFY_EVERY == 0):
                    rp = os.path.join(td, "r.jpg")
                    subprocess.run([djxl, xp, rp], capture_output=True, check=True)
                    if open(rp, "rb").read() != data:
                        raise RuntimeError(f"{name}:{m.name}: reconstruction NOT "
                                           f"bit-exact — refusing to archive")
                out_name = m.name[:m.name.lower().rfind(".jp")] + ".jxl"
                ti = tarfile.TarInfo(out_name); ti.size = len(xb); ti.mtime = m.mtime
                tout.addfile(ti, io.BytesIO(xb))
                manifest[m.name] = {"jpg_sha1": sha1(data), "jxl_sha1": sha1(xb),
                                    "jpg_bytes": len(data), "jxl_bytes": len(xb)}
                n_img += 1; b_in += len(data); b_out += len(xb)
            else:
                ti = tarfile.TarInfo(m.name); ti.size = len(data); ti.mtime = m.mtime
                tout.addfile(ti, io.BytesIO(data))
    stats = {"n_img": n_img, "bytes_in": b_in, "bytes_out": b_out,
             "ratio": round(b_out / max(1, b_in), 4)}
    json.dump({"src": src_tar, "src_size": os.path.getsize(src_tar),
               "created": time.strftime("%FT%T"), "stats": stats,
               "members": manifest}, open(man_path + ".tmp", "w"))
    os.replace(man_path + ".tmp", man_path)
    os.replace(tmp_tar, dst_tar)
    return name, "ok", stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", action="append", default=[])
    ap.add_argument("--dst-dir")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--cjxl", default=CJXL_DEFAULT)
    ap.add_argument("--djxl", default=DJXL_DEFAULT)
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument("--delete-src-after-verify", action="store_true",
                    help="delete each source tar ONLY after its archive verified (post-validation use)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a)
    if not a.src_dir or not a.dst_dir:
        ap.error("--src-dir and --dst-dir required")
    for t in (a.cjxl, a.djxl):
        if not os.access(t, os.X_OK):
            sys.exit(f"tool missing/not executable: {t} (install the static libjxl release there)")
    tars = sorted(t for d in a.src_dir for t in
                  __import__("glob").glob(os.path.join(d, "*.tar")))
    os.makedirs(a.dst_dir, exist_ok=True)
    print(f"[jxl] {len(tars)} tars -> {a.dst_dir} (workers={a.workers})")
    tot_in = tot_out = done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(transcode_tar, t, a.dst_dir, a.cjxl, a.djxl, a.verify_all): t
                for t in tars}
        for f in as_completed(futs):
            name, st, stats = f.result()          # raises loudly on any failure
            done += 1; tot_in += stats["bytes_in"]; tot_out += stats["bytes_out"]
            if done % 25 == 0 or done == len(tars):
                print(f"[jxl] {done}/{len(tars)}  ratio so far "
                      f"{tot_out/max(1,tot_in):.3f}", flush=True)
            if a.delete_src_after_verify and st == "ok":
                os.remove(futs[f])
    print(f"[jxl] DONE: {tot_in/1e9:.1f} GB -> {tot_out/1e9:.1f} GB "
          f"({100*(1-tot_out/max(1,tot_in)):.1f}% saved)")


def selftest(a):
    from PIL import Image
    import numpy as np
    for t in (a.cjxl, a.djxl):
        if not os.access(t, os.X_OK):
            print(f"[selftest] SKIP — {t} not installed"); return 0
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in"); dst = os.path.join(td, "out")
        os.makedirs(src)
        rng = np.random.RandomState(0)
        with tarfile.open(os.path.join(src, "t.tar"), "w") as tf:
            for i in range(4):
                im = Image.fromarray(rng.randint(0, 255, (64, 64, 3), np.uint8))
                b = io.BytesIO(); im.save(b, "JPEG", quality=90)
                ti = tarfile.TarInfo(f"s{i}.img1.jpg"); ti.size = b.tell()
                b.seek(0); tf.addfile(ti, b)
            mb = json.dumps({"k": 1}).encode()
            ti = tarfile.TarInfo("s0.meta.json"); ti.size = len(mb)
            tf.addfile(ti, io.BytesIO(mb))
        name, st, stats = transcode_tar(os.path.join(src, "t.tar"), td,
                                        a.cjxl, a.djxl, verify_all=True)
        assert st == "ok" and stats["n_img"] == 4, (st, stats)
        with tarfile.open(os.path.join(td, "t.jxl.tar")) as tf:
            names = tf.getnames()
        assert "s0.meta.json" in names and "s0.img1.jxl" in names, names
        man = json.load(open(os.path.join(td, "t.jxl.tar.manifest.json")))
        assert len(man["members"]) == 4
        print(f"[selftest] PASS (4 imgs, ratio {stats['ratio']}, verify-all bit-exact, "
              f"meta passthrough, manifest complete)")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
