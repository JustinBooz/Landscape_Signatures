#!/usr/bin/env python
"""Read, without downloading the archive, the FOV-corrected DIODE intrinsics that MoGe's authors use in their own
benchmark (Hugging Face dataset Ruicheng/monocular-geometry-evaluation, DIODE.zip, 572,740,140 bytes; README: "FOV
corrected as addressed in this issue", https://github.com/diode-dataset/diode-devkit/issues/20).

HTTP range requests read only the zip central directory, a random sample of per-image meta.json files and three outdoor
depth.png files (about 5 MB in total). The depth PNGs let build_diode_index.py compare MoGe's processed depth with the raw
DIODE depth pixel by pixel: this shows how MoGe's authors read the stored depth (along the optical axis or along the ray).
Output: <DIODE_ROOT>/_meta/moge_eval_peek/ (meta.json + depth.png per sample, and intrinsics_sample.json).
Descriptive only.
"""
import io
import json
import os
import random
import urllib.request
import zipfile

ROOT = os.environ.get("DIODE_ROOT", "/media/jubooz/DISK_2/datasets/diode")
URL = "https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation/resolve/main/DIODE.zip"
OUT = os.path.join(ROOT, "_meta", "moge_eval_peek")


class HTTPRange(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.nbytes = url, 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            b = r.read()
        self.pos += len(b)
        self.nbytes += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def main():
    os.makedirs(OUT, exist_ok=True)
    f = HTTPRange(URL)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
    names = z.namelist()
    index = z.read("DIODE/.index.txt").decode().split()
    metas = sorted(n for n in names if n.endswith("meta.json"))
    random.seed(20260921)
    counts = {}
    for n in random.sample(metas, 40):
        k = json.dumps(json.loads(z.read(n))["intrinsics"])
        counts[k] = counts.get(k, 0) + 1
    out = [n for n in metas if "/outdoor/" in n]
    picks = [out[0], out[len(out) // 2], out[-1]]
    for m in picks:
        d = m.rsplit("/", 1)[0]
        for fn in ("depth.png", "meta.json"):
            open(os.path.join(OUT, d.rsplit("/", 1)[1] + "_" + fn), "wb").write(z.read(d + "/" + fn))
    rec = dict(url=URL, zip_bytes=f.size, n_index=len(index), n_index_outdoor=sum("/outdoor/" in x for x in index),
               n_meta=len(metas), intrinsics_in_40_random_meta=counts, depth_samples=picks,
               bytes_transferred=f.nbytes)
    json.dump(rec, open(os.path.join(OUT, "intrinsics_sample.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
