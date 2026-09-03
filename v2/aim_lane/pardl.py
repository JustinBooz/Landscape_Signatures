"""Resumable parallel-range downloader for the AIM weights (HF caps single streams ~4.5 MB/s;
8 parallel ranges reach ~11.4 MB/s). Writes chunks into the target file at their offsets."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests

URL = sys.argv[1]
DST = sys.argv[2]
NWORK = int(sys.argv[3]) if len(sys.argv) > 3 else 8
CHUNK = 64 << 20  # 64 MiB pieces

total = int(requests.head(URL, allow_redirects=True, timeout=30).headers["content-length"])
have = os.path.getsize(DST) if os.path.exists(DST) else 0
print(f"total {total/2**30:.2f} GiB | already have {have/2**30:.2f} GiB", flush=True)
if have >= total:
    print("COMPLETE"); sys.exit(0)

# preallocate
with open(DST, "r+b" if os.path.exists(DST) else "wb") as f:
    f.truncate(total)

# resume from `have` (single-stream prefix is contiguous and trustworthy)
pieces = [(s, min(s + CHUNK, total) - 1) for s in range(have, total, CHUNK)]
done_bytes = [have]
t0 = time.time()
lock_print = 0


def fetch(piece):
    s, e = piece
    for attempt in range(6):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={s}-{e}"}, stream=True, timeout=120)
            r.raise_for_status()
            buf = r.content
            if len(buf) != e - s + 1:
                raise IOError(f"short piece {len(buf)} != {e-s+1}")
            with open(DST, "r+b") as f:
                f.seek(s)
                f.write(buf)
            done_bytes[0] += len(buf)
            el = time.time() - t0
            got = done_bytes[0] - have
            print(f"  {done_bytes[0]/2**30:6.2f}/{total/2**30:.2f} GiB  "
                  f"{got/el/1e6:5.1f} MB/s  eta {(total-done_bytes[0])/(got/el)/60:5.1f} min",
                  flush=True)
            return
        except Exception as ex:
            print(f"  retry {attempt} piece {s}: {type(ex).__name__} {ex}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"piece {s}-{e} failed")


with ThreadPoolExecutor(max_workers=NWORK) as ex:
    list(ex.map(fetch, pieces))

sz = os.path.getsize(DST)
print(f"DONE size={sz} expected={total} match={sz==total}", flush=True)
