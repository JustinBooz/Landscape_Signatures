#!/usr/bin/env python3
"""Texture-appearance TEACHER — embed GBIF reference photos with DINOv3 + build reference prototypes.

L3 stages T2 (embed, GPU) + T3 (prototypes, CPU), spec texture_architecture_signatures_spec.md §3.2 /
dataset_expansion_spec.md §2.4(a). The reference photos are a FROZEN appearance teacher: street-frame
texture patches later project INTO this space (T4). NEVER manifold rows. Reuses the exact DINOv3
7B load + 518 center-crop + ImageNet-norm from scripts/archive_ingestion/extract_7b_embeddings.py so
the teacher space is comparable to the street-frame embeddings.

Read-only on the GBIF archive / downloaded images; writes only outputs/flora/teacher/.
  embed       (GPU)  : teacher images -> teacher_embeddings.npy (N,4096 fp16) + teacher_labels.parquet
  prototypes  (CPU)  : -> prototypes.npy (T,4096) + prototypes_index.parquet (adaptive species->genus)
"""
# gbifID/species/genus/taxon below are the upstream reference-manifest column schema
# (read from an external source), kept verbatim so the data contract holds.
import os, sys, time, argparse
import numpy as np, pandas as pd

TEA = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/flora/teacher"
PLAN = f"{TEA}/teacher_plan.parquet"
MANIFEST = f"{TEA}/teacher_manifest.parquet"
W7B = ["/home/jubooz/landscape_signatures/models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
       "/home/jubooz/landscape_signatures/baukultur_vpr/models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"]
TARGET = 518
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
# final T2 outputs
OUT_EMB, OUT_LAB = f"{TEA}/teacher_embeddings.npy", f"{TEA}/teacher_labels.parquet"
# resumable checkpoint (partial memmap + done-mask + image-order fingerprint). A pause/kill
# loses at most CKPT_EVERY batches; a clean finish deletes these so they double as a "complete?" flag.
CK_EMB, CK_DONE, CK_ORDER = f"{TEA}/_teacher_emb.partial.npy", f"{TEA}/_teacher_done.npy", f"{TEA}/_teacher_order.parquet"
CKPT_EVERY = 10  # flush memmap + save done-mask every N batches


def shard_path(gid, idx):
    return os.path.join(TEA, "images", gid[-2:] if len(gid) >= 2 else "0", f"{gid}_{idx}.jpg")


def _load_list():
    df = pd.read_parquet(MANIFEST if os.path.exists(MANIFEST) else PLAN)
    df["path"] = [shard_path(str(g), int(i)) for g, i in zip(df.gbifID, df.idx)]
    df = df[df["path"].map(lambda p: os.path.exists(p) and os.path.getsize(p) > 1024)]
    # one row per unique image: a bloated manifest (many-to-many gbifID merge) would
    # otherwise embed each image of a k-image record k times.
    df = df.drop_duplicates("path").reset_index(drop=True)
    return df[["gbifID", "species", "path"]]


def _ckpt_save_done(done):
    """Atomically + durably persist the done-mask: PID-unique tmp -> fsync -> rename. The PID in the
    tmp name prevents collisions if two processes ever save at once; fsync+rename means a kill can
    never leave a torn or half-applied mask (the rename either happened or it didn't)."""
    tmp = f"{CK_DONE}.tmp.{os.getpid()}.npy"
    with open(tmp, "wb") as f:
        np.save(f, done)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, CK_DONE)


def _ckpt_init_or_resume(df):
    """Open the partial-embedding memmap + done-mask, RESUMING when the on-disk checkpoint matches
    the current image order, else starting fresh. Identity is the exact ordered `path` list, so any
    change to the image set (re-download, new cap) safely forces a clean restart.
    Returns (E: memmap (n,4096) f16, done: (n,) int8 [0=pending,1=ok,2=broken], resumed: bool)."""
    from numpy.lib.format import open_memmap
    n = len(df)
    paths = df["path"].to_numpy()
    if all(os.path.exists(p) for p in (CK_EMB, CK_DONE, CK_ORDER)):
        try:
            prev = pd.read_parquet(CK_ORDER)["path"].to_numpy()
            done = np.load(CK_DONE).astype(np.int8)
            if len(prev) == n and len(done) == n and np.array_equal(prev, paths):
                E = open_memmap(CK_EMB, mode="r+")
                if E.shape == (n, 4096):
                    return E, done, True
                del E  # wrong-shape partial (e.g. killed mid-creation): drop the handle before recreating
            print("[T2] checkpoint does not match current image set — starting fresh", flush=True)
        except Exception as e:
            print(f"[T2] checkpoint unreadable ({e}) — starting fresh", flush=True)
    E = open_memmap(CK_EMB, mode="w+", dtype=np.float16, shape=(n, 4096))
    done = np.zeros(n, dtype=np.int8)
    pd.DataFrame({"path": paths}).to_parquet(CK_ORDER, index=False)
    _ckpt_save_done(done)
    return E, done, False


def _ckpt_finalize(df, E, done):
    """Write the final dense outputs from the checkpoint (ok rows only) and remove the checkpoint."""
    keep = done == 1
    if not keep.any():
        # every image failed -> writing empty outputs would only surface later as a cryptic
        # np.stack([]) crash in prototypes(); fail loudly here with the cause instead.
        raise RuntimeError(f"[T2] 0/{len(done)} images embedded successfully — check {TEA}/images")
    broken = df["path"].to_numpy()[done == 2]
    if len(broken):
        with open(f"{TEA}/teacher_broken.txt", "w") as f:
            f.write("\n".join(map(str, broken)) + "\n")
        print(f"[T2] {len(broken)} unreadable image(s) dropped (logged -> {TEA}/teacher_broken.txt)", flush=True)
    final_E = np.array(E[keep])  # boolean index on the memmap -> in-RAM copy
    lab = df[keep].reset_index(drop=True)
    np.save(OUT_EMB, final_E)
    lab.to_parquet(OUT_LAB, index=False)
    del E  # release the memmap handle before unlinking
    for p in (CK_EMB, CK_DONE, CK_ORDER):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    return final_E, lab


def embed(batch_size, workers):
    import signal
    import torch
    import torch.nn.functional as Fn
    from PIL import Image
    from torchvision.transforms import v2 as T
    cuda_ok = torch.cuda.is_available()
    if not cuda_ok and os.environ.get("TEXTURE_EMBED_ALLOW_CPU") != "1":
        sys.exit("[T2] no CUDA — embed needs GPU (set TEXTURE_EMBED_ALLOW_CPU=1 to force CPU; tests only)")
    dev = "cuda" if cuda_ok else "cpu"
    wp = next((p for p in W7B if os.path.exists(p)), None) or sys.exit("[T2] DINOv3 7B weights not found")
    df = _load_list()
    n = len(df)
    # complete iff final outputs exist AND no live checkpoint (a clean finish deletes the checkpoint).
    if os.path.exists(OUT_EMB) and os.path.exists(OUT_LAB) and not os.path.exists(CK_DONE) \
            and len(pd.read_parquet(OUT_LAB)) > 0:
        print(f"[T2] up-to-date ({OUT_EMB}) — skip", flush=True); return
    print(f"[T2] {n:,} teacher images -> embedding with dinov3_vit7b16", flush=True)

    E, done, resumed = _ckpt_init_or_resume(df)
    pending = np.where(done != 1)[0]  # 0=never tried, 2=failed last run -> retry both on resume
    if resumed:
        print(f"[T2] resume: {int((done == 1).sum()):,}/{n:,} already embedded; {len(pending):,} remaining", flush=True)
    if len(pending) == 0:
        print("[T2] all rows already embedded — finalizing", flush=True)
        fE, _ = _ckpt_finalize(df, E, done)
        print(f"[T2] done: {fE.shape} valid -> {OUT_EMB}", flush=True); return

    norm = T.Normalize(mean=MEAN, std=STD)

    def tf(img):
        t = T.ToImage()(img.convert("RGB")); t = T.ToDtype(torch.float32, scale=True)(t)
        t = T.Resize(TARGET, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(t)
        return norm(T.CenterCrop(TARGET)(t))

    class DS(torch.utils.data.Dataset):
        def __init__(self, rows): self.rows = rows  # df-row indices still pending
        def __len__(self): return len(self.rows)
        def __getitem__(self, j):
            i = int(self.rows[j])
            try:
                return tf(Image.open(df.path.iloc[i])), i, True
            except Exception:
                return torch.zeros(3, TARGET, TARGET), i, False

    def coll(b):
        ims, idx, ok = zip(*b)
        return torch.stack(ims), torch.tensor(idx), torch.tensor(ok)

    # crash-safe checkpoint — installed BEFORE the slow model load so a stop during load is graceful.
    # ONLY the main process may write: forked DataLoader workers inherit a stale copy-on-write
    # `done`/`E`, so a worker running this would clobber real progress with an old snapshot.
    main_pid = os.getpid()

    def _on_signal(signum, frame):
        if os.getpid() != main_pid:
            os._exit(0)  # a worker caught it: just exit, never touch the checkpoint
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # don't re-enter the handler while flushing
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            E.flush(); _ckpt_save_done(done)
        finally:
            print(f"[T2] signal {signum}: checkpoint saved ({int((done == 1).sum()):,}/{n:,} ok); exiting", flush=True)
            os._exit(128 + signum)  # non-zero so an interrupt is never mistaken for success
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    def _worker_init(_):  # workers use default signal disposition, never our checkpoint handler
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)

    model = torch.hub.load("facebookresearch/dinov3", "dinov3_vit7b16", pretrained=False)
    model.load_state_dict(torch.load(wp, map_location="cpu", weights_only=True))
    model = model.to(dtype=torch.bfloat16, device=dev).eval()

    dl_kw = dict(batch_size=batch_size, num_workers=workers, collate_fn=coll, pin_memory=(dev == "cuda"))
    if workers > 0:
        dl_kw.update(prefetch_factor=4, worker_init_fn=_worker_init)
    dl = torch.utils.data.DataLoader(DS(pending), **dl_kw)
    t0, seen = time.time(), 0
    with torch.inference_mode():
        for bi, (ims, idx, ok) in enumerate(dl):
            ims = ims.to(dev, dtype=torch.bfloat16, non_blocking=True)
            emb = Fn.normalize(model(ims), p=2, dim=-1).float().cpu().numpy()
            ii = idx.numpy()
            E[ii] = emb.astype(np.float16)
            done[ii] = np.where(ok.numpy(), 1, 2).astype(np.int8)
            seen += len(ii)
            if (bi + 1) % CKPT_EVERY == 0:
                E.flush(); _ckpt_save_done(done)
            if seen % (batch_size * 20) < batch_size:
                print(f"  [T2] {seen:,}/{len(pending):,} this run ({time.time()-t0:.0f}s)", flush=True)
    E.flush(); _ckpt_save_done(done)
    fE, _ = _ckpt_finalize(df, E, done)
    print(f"[T2] done: {fE.shape} valid (dropped {int((done == 2).sum())} broken) -> {OUT_EMB}", flush=True)


def prototypes(min_n):
    emb = np.load(f"{TEA}/teacher_embeddings.npy").astype(np.float32)
    lab = pd.read_parquet(f"{TEA}/teacher_labels.parquet")
    lab["genus"] = lab.species.str.split().str[0]
    protos, idx = [], []

    def add(taxon, level, rows):
        v = emb[rows].mean(0); v /= (np.linalg.norm(v) + 1e-8)
        protos.append(v.astype(np.float16)); idx.append((taxon, level, len(rows)))

    rare_genera = {}
    for sp, g in lab.groupby("species"):
        rows = g.index.values
        if len(rows) >= min_n:
            add(sp, "species", rows)
        else:
            rare_genera.setdefault(lab.genus.iloc[rows[0]], []).extend(rows.tolist())
    for gen, rows in rare_genera.items():
        rows = np.array(rows)
        add(gen, "genus" if len(rows) >= min_n else "genus_sparse", rows)

    P = np.stack(protos)
    np.save(f"{TEA}/prototypes.npy", P)
    pd.DataFrame(idx, columns=["taxon", "level", "n"]).to_parquet(f"{TEA}/prototypes_index.parquet", index=False)
    lv = pd.Series([l for _, l, _ in idx]).value_counts().to_dict()
    print(f"[T3] {P.shape[0]} prototypes ({lv}) from {len(lab):,} images -> {TEA}/prototypes.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["embed", "prototypes"])
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-n", type=int, default=5)
    a = ap.parse_args()
    if a.mode == "embed":
        embed(a.batch_size, a.workers)
    else:
        prototypes(a.min_n)


if __name__ == "__main__":
    main()
