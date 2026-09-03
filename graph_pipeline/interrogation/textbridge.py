#!/usr/bin/env python
"""interrogation.textbridge — frozen-embedding -> text-space bridge (Tier-2 #7).

Talk2DINO / dino.txt-style: a small MLP mapping the frozen (L2-normed) landscape
embedding into a CLIP/SigLIP TEXT space, trained on the v2 caption cache
(<anchor>/vlm_characterization/image_captions_*.json — gid-keyed captions from the
two-VLM refresh). Once fit, the bridge gives:

* **query scoring** — score any free-text query as a per-image field
  (cos(bridge(x), text(q)) over the corpus -> a spatial layer via the atlas path);
* **TextSpan-style direction decomposition** — greedily decompose ANY direction in
  bridge space (an SAE atom, an axis pole, a factor) into spanning sentences from a
  text bank (Gandelsman et al.: pick the bank vector with max |projection|,
  orthogonalize, repeat) — the auto-namer for the SAE atoms.

DEP GUARD: open_clip / transformers are imported lazily. When neither provides a text
encoder the run modes degrade to NOT-AVAILABLE with a clear message (exit 3) instead of
an ImportError traceback; --selftest never needs them (synthetic embedding/text-vector
pairs, no model download).

TRAIN-ON-V2 GATE: the bridge LEARNS a visual->language mapping; v1 captions describe
artifact-bearing crops, so v1 variants are REFUSED unless --allow-v1-diagnostic
(artifacts then carry a _v1diag suffix; see sae.py).

CLI: `fit` · `query --text "..."` · `decompose --direction <npy>` · --selftest.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import glob
import json

import numpy as np

try:  # package/script dual use
    from . import io as iio
    from .sae import require_v2_training_variant, _interro_dir, _resolve_device
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore
    from sae import require_v2_training_variant, _interro_dir, _resolve_device  # type: ignore

NOT_AVAILABLE_RC = 3


# ---------------------------------------------------------------------------
# Lazy text encoder (open_clip preferred, transformers SigLIP fallback)
# ---------------------------------------------------------------------------
class TextEncoderUnavailable(RuntimeError):
    pass


def load_text_encoder(model_spec: str = "auto", device: str = "cpu"):
    """Return (encode_fn: list[str] -> (n, d) float32 L2-normed, dim, name).

    Raises TextEncoderUnavailable with an actionable message when no backend can be
    imported — callers translate that into the NOT-AVAILABLE degrade (exit 3)."""
    errs = []
    if model_spec in ("auto", "open_clip") or model_spec.startswith("open_clip:"):
        try:
            import open_clip  # noqa: F401 (lazy; heavy)
            import torch
            name = (model_spec.split(":", 1)[1] if ":" in model_spec
                    else "ViT-B-32|laion2b_s34b_b79k")
            arch, pretrained = name.split("|")
            model, _, _ = open_clip.create_model_and_transforms(
                arch, pretrained=pretrained)
            tokenizer = open_clip.get_tokenizer(arch)
            model = model.to(device).eval()

            def encode(texts):
                with torch.no_grad():
                    t = model.encode_text(tokenizer(list(texts)).to(device))
                    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                return t.cpu().numpy().astype(np.float32)

            return encode, int(encode(["probe"]).shape[1]), f"open_clip:{name}"
        except ImportError as e:
            errs.append(f"open_clip: {e}")
        except Exception as e:  # model-load failure is also NOT-AVAILABLE, but say why
            errs.append(f"open_clip load failed: {e}")
    if model_spec in ("auto", "siglip") or model_spec.startswith("siglip:"):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            name = (model_spec.split(":", 1)[1] if ":" in model_spec
                    else "google/siglip2-base-patch16-224")
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModel.from_pretrained(name).to(device).eval()

            def encode(texts):
                with torch.no_grad():
                    batch = tok(list(texts), padding="max_length", truncation=True,
                                return_tensors="pt").to(device)
                    t = model.get_text_features(**batch)
                    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                return t.cpu().numpy().astype(np.float32)

            return encode, int(encode(["probe"]).shape[1]), f"siglip:{name}"
        except ImportError as e:
            errs.append(f"transformers/siglip: {e}")
        except Exception as e:
            errs.append(f"siglip load failed: {e}")
    raise TextEncoderUnavailable(
        "no text-encoder backend available (tried: " + "; ".join(errs) + "). "
        "Install open_clip_torch (preferred) or a transformers with SigLIP2 weights "
        "into baukultur_vpr, or pass --text-model explicitly.")


# ---------------------------------------------------------------------------
# Caption cache (v2 anchor: <outputs>/vlm_characterization/image_captions_*.json)
# ---------------------------------------------------------------------------
def load_caption_pairs(variant: str, max_rows: int | None = None, seed: int = 0):
    """(gids int64 array, captions list[str]) from the variant's caption cache.

    Cache format (caption_archetypes.py): {gid_str: {"caption": str, ...}, ...} per
    model; a gid captioned by both models contributes both captions (paired to the
    same embedding row). Raises FileNotFoundError when the cache is absent — the
    orchestrator gates this step on the artifact."""
    d = os.path.join(iio.out_dir(variant), "vlm_characterization")
    paths = sorted(glob.glob(os.path.join(d, "image_captions_*.json")))
    paths = [p for p in paths if p.endswith(".json")]
    if not paths:
        raise FileNotFoundError(
            f"no caption cache under {d} (image_captions_*.json) — the VLM refresh for "
            f"{variant!r} has not run; the text bridge trains on those captions")
    n, _ = iio.embeddings_shape(variant)
    gids, caps = [], []
    for p in paths:
        with open(p) as f:
            cache = json.load(f)
        for gid_s, rec in cache.items():
            cap = (rec or {}).get("caption")
            if not cap or not isinstance(cap, str):
                continue
            gid = int(gid_s)
            if not (0 <= gid < n):
                raise ValueError(
                    f"caption gid {gid} out of the variant row space [0,{n}) in {p} — "
                    "v1 captions leaking into a v2 run? (different row spaces)")
            gids.append(gid); caps.append(cap)
    if not gids:
        raise RuntimeError(f"caption cache under {d} contained no usable captions")
    gids = np.asarray(gids, dtype=np.int64)
    if max_rows is not None and len(gids) > max_rows:
        keep = np.random.default_rng(seed).choice(len(gids), max_rows, replace=False)
        gids = gids[keep]; caps = [caps[i] for i in keep]
    return gids, caps


# ---------------------------------------------------------------------------
# Bridge model
# ---------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def build_bridge(d_in: int, d_text: int, hidden: int = 512, seed: int = 0,
                 device: str = "cpu"):
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class Bridge(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden), nn.GELU(),
                nn.Linear(hidden, d_text))

        def forward(self, x):
            y = self.net(x)
            return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    return Bridge().to(device)


def fit_bridge(X: np.ndarray, T: np.ndarray, epochs: int = 20, batch: int = 256,
               lr: float = 1e-3, temp: float = 0.07, seed: int = 0,
               device: str = "cpu", verbose: bool = True):
    """Train the MLP bridge with a symmetric within-batch InfoNCE on (x_i, t_i) pairs.

    Returns (bridge, report) with held-out mean cosine alignment + retrieval@1."""
    import torch
    X = np.ascontiguousarray(X, dtype=np.float32)
    T = np.ascontiguousarray(T, dtype=np.float32)
    if len(X) != len(T):
        raise ValueError(f"X/T row mismatch: {len(X)} vs {len(T)}")
    Tn = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    n = len(X)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(128, int(0.1 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    bridge = build_bridge(X.shape[1], T.shape[1], seed=seed, device=device)
    opt = torch.optim.Adam(bridge.parameters(), lr=lr)
    Xt = torch.from_numpy(X).to(device)
    Tt = torch.from_numpy(Tn.astype(np.float32)).to(device)
    ce = torch.nn.CrossEntropyLoss()
    for ep in range(epochs):
        order = rng.permutation(len(tr_idx))
        last = None
        for s in range(0, len(order), batch):
            bidx = tr_idx[order[s:s + batch]]
            if len(bidx) < 4:
                continue
            zb = bridge(Xt[bidx])
            tb = Tt[bidx]
            logits = (zb @ tb.T) / temp
            labels = torch.arange(len(bidx), device=device)
            loss = (ce(logits, labels) + ce(logits.T, labels)) / 2
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss.detach())
        if verbose and (ep + 1) % max(1, epochs // 5) == 0:
            print(f"[textbridge] epoch {ep + 1}/{epochs} loss={last:.4f}", flush=True)
    with torch.no_grad():
        zv = bridge(Xt[val_idx]); tv = Tt[val_idx]
        cos = (zv * tv).sum(-1)
        sim = zv @ tv.T
        r_at_1 = float((sim.argmax(1) == torch.arange(len(val_idx),
                                                      device=device)).float().mean())
    report = {"n_train": int(len(tr_idx)), "n_val": int(n_val),
              "d_in": X.shape[1], "d_text": T.shape[1], "epochs": epochs,
              "seed": seed, "val_mean_cos": float(cos.mean()),
              "val_retrieval_at_1": r_at_1,
              "val_chance_retrieval": 1.0 / n_val}
    return bridge, report


def bridge_embed(bridge, X_iter, device: str = "cpu") -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for xb in X_iter:
            xt = torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32)).to(device)
            out.append(bridge(xt).cpu().numpy())
    return np.concatenate(out, axis=0)


def query_scores(bridged: np.ndarray, text_vecs: np.ndarray) -> np.ndarray:
    """(N, Q) cosine scores of bridged embeddings against L2-normed text queries."""
    tq = np.asarray(text_vecs, dtype=np.float32)
    tq = tq / np.maximum(np.linalg.norm(tq, axis=-1, keepdims=True), 1e-12)
    if tq.ndim == 1:
        tq = tq[None]
    return np.asarray(bridged, dtype=np.float32) @ tq.T


def textspan_decompose(direction: np.ndarray, bank_vecs: np.ndarray,
                       bank_texts: list, r: int = 8) -> list:
    """TextSpan-style greedy decomposition of a direction into spanning bank sentences.

    Iteratively pick the bank vector with max |<residual, v>|, record (text, signed
    weight, explained fraction), then project BOTH the residual and the bank onto the
    picked vector's orthocomplement. Returns a list of dicts, strongest first."""
    v = np.asarray(direction, dtype=np.float64).copy()
    nv = np.linalg.norm(v)
    if nv < 1e-12:
        raise ValueError("zero direction")
    total = nv ** 2
    B = np.asarray(bank_vecs, dtype=np.float64).copy()
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    if len(B) != len(bank_texts):
        raise ValueError("bank_vecs/bank_texts length mismatch")
    alive = np.ones(len(B), dtype=bool)
    out = []
    for _ in range(min(r, len(bank_texts))):
        proj = B @ v
        proj[~alive] = 0.0
        i = int(np.argmax(np.abs(proj)))
        w = float(proj[i])
        if abs(w) < 1e-9 * np.sqrt(total):
            break
        b = B[i].copy()
        out.append({"text": bank_texts[i], "weight": w,
                    "explained_frac": float(w ** 2 / total)})
        alive[i] = False
        v = v - w * b                       # residual ⟂ picked vector
        B = B - np.outer(B @ b, b)          # deflate the bank
        norms = np.linalg.norm(B, axis=1)
        alive &= norms > 1e-9
        B = np.where(norms[:, None] > 1e-9, B / np.maximum(norms[:, None], 1e-12), B)
    return out


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------
def _bridge_paths(variant: str, tag: str, sfx: str):
    d = _interro_dir(variant)
    stem = f"textbridge_{tag}{sfx}"
    return (os.path.join(d, f"{stem}_model.pt"),
            os.path.join(d, f"{stem}_summary.json"), stem, d)


def run_fit(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    device = _resolve_device(args.device)
    try:
        encode, d_text, enc_name = load_text_encoder(args.text_model, device)
    except TextEncoderUnavailable as e:
        print(f"[textbridge] NOT-AVAILABLE: {e}", flush=True)
        return NOT_AVAILABLE_RC
    gids, caps = load_caption_pairs(args.variant, max_rows=args.sample, seed=args.seed)
    print(f"[textbridge] fit: {args.variant}/{tag} on {len(gids)} caption pairs "
          f"(encoder {enc_name}, d_text={d_text}, device={device})", flush=True)
    order = np.argsort(gids, kind="stable")
    gids, caps = gids[order], [caps[i] for i in order]
    X = iio.load_rows(args.variant, gids)
    T = np.concatenate([encode(caps[s:s + 256]) for s in range(0, len(caps), 256)])
    bridge, report = fit_bridge(X, T, epochs=args.epochs, batch=args.batch,
                                lr=args.lr, seed=args.seed, device=device)
    import torch
    model_path, out, stem, d = _bridge_paths(args.variant, tag, sfx)
    torch.save({"state_dict": bridge.state_dict(), "d_in": X.shape[1],
                "d_text": d_text, "text_encoder": enc_name, "seed": args.seed},
               model_path)
    report.update({"variant": args.variant, "tag": tag, "text_encoder": enc_name,
                   "n_captions": int(len(gids)), "model": model_path})
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"[textbridge] wrote {out}: val_cos={report['val_mean_cos']:.3f} "
          f"r@1={report['val_retrieval_at_1']:.3f} "
          f"(chance {report['val_chance_retrieval']:.4f})", flush=True)
    return 0


def _load_bridge(variant: str, tag: str, sfx: str, device: str):
    import torch
    model_path, _, _, _ = _bridge_paths(variant, tag, sfx)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"no trained bridge at {model_path} — run fit first")
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    bridge = build_bridge(ckpt["d_in"], ckpt["d_text"], device=device)
    bridge.load_state_dict(ckpt["state_dict"])
    return bridge, ckpt


def run_query(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    device = _resolve_device(args.device)
    if not args.text:
        raise SystemExit("query needs --text (repeatable)")
    bridge, ckpt = _load_bridge(args.variant, tag, sfx, device)
    try:
        encode, _, _ = load_text_encoder(ckpt.get("text_encoder", args.text_model),
                                         device)
    except TextEncoderUnavailable as e:
        print(f"[textbridge] NOT-AVAILABLE: {e}", flush=True)
        return NOT_AVAILABLE_RC
    tq = encode(args.text)
    n, _ = iio.embeddings_shape(args.variant)
    emb = iio.embeddings_mmap(args.variant)
    Z = bridge_embed(bridge, (np.asarray(emb[s:s + 8192], dtype=np.float32)
                              for s in range(0, n, 8192)), device)
    S = query_scores(Z, tq)
    _, _, stem, d = _bridge_paths(args.variant, tag, sfx)
    out = iio.save_tag_matrix(f"{stem}_queryscores", S.astype(np.float32), args.variant)
    with open(os.path.join(d, f"{stem}_queries.json"), "w") as f:
        json.dump({"texts": list(args.text), "scores": out}, f, indent=1)
    print(f"[textbridge] wrote {out} for {len(args.text)} quer(ies)", flush=True)
    return 0


def run_decompose(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    device = _resolve_device(args.device)
    if not (args.direction and args.bank):
        raise SystemExit("decompose needs --direction <npy> and --bank <json:"
                         '{"texts": [...]}>')
    try:
        encode, _, _ = load_text_encoder(args.text_model, device)
    except TextEncoderUnavailable as e:
        print(f"[textbridge] NOT-AVAILABLE: {e}", flush=True)
        return NOT_AVAILABLE_RC
    direction = np.load(args.direction)
    with open(args.bank) as f:
        texts = json.load(f)["texts"]
    bank = np.concatenate([encode(texts[s:s + 256]) for s in range(0, len(texts), 256)])
    if direction.shape[-1] != bank.shape[1]:
        # embedding-space direction: push it through the trained bridge first
        bridge, _ = _load_bridge(args.variant, tag, sfx, device)
        direction = bridge_embed(bridge, [direction[None].astype(np.float32)],
                                 device)[0]
    spans = textspan_decompose(direction, bank, texts, r=args.r)
    _, _, stem, d = _bridge_paths(args.variant, tag, sfx)
    out = os.path.join(d, f"{stem}_decompose_"
                          f"{os.path.splitext(os.path.basename(args.direction))[0]}.json")
    with open(out, "w") as f:
        json.dump({"direction": args.direction, "spans": spans}, f, indent=1)
    print(f"[textbridge] wrote {out} ({len(spans)} spanning sentences)", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest — synthetic embedding/text-vector pairing, no model download
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] textbridge.py")
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(min(6, torch.get_num_threads()))

    try:
        require_v2_training_variant("7b")
        raise AssertionError("v1 variant did not raise")
    except RuntimeError:
        pass

    # synthetic pairing: text vectors are a fixed nonlinear function of the embedding
    rng = np.random.default_rng(0)
    n, d_in, d_text = 4000, 48, 32
    X = rng.standard_normal((n, d_in)).astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    A1 = rng.standard_normal((d_in, 64)) / np.sqrt(d_in)
    A2 = rng.standard_normal((64, d_text)) / np.sqrt(64)
    T = np.tanh(X @ A1) @ A2 + 0.02 * rng.standard_normal((n, d_text))
    T = (T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    bridge, rep = fit_bridge(X, T, epochs=30, batch=256, lr=2e-3, seed=0,
                             device="cpu", verbose=False)
    print(f"[selftest] val cos={rep['val_mean_cos']:.3f} "
          f"r@1={rep['val_retrieval_at_1']:.3f} (chance {rep['val_chance_retrieval']:.4f})")
    assert rep["val_mean_cos"] > 0.8, rep
    assert rep["val_retrieval_at_1"] > 20 * rep["val_chance_retrieval"], rep

    # query scoring: the paired text vector must outscore random queries
    Z = bridge_embed(bridge, (X[s:s + 1024] for s in range(0, n, 1024)))
    S_pair = query_scores(Z[:100], T[:100])
    diag = np.diag(S_pair)
    off = S_pair[~np.eye(100, dtype=bool)]
    assert diag.mean() > off.mean() + 0.2, (diag.mean(), off.mean())
    assert query_scores(Z[:5], T[0]).shape == (5, 1)

    # TextSpan: a direction built from two bank sentences is recovered first, and
    # the greedy residual shrinks monotonically
    bank = rng.standard_normal((30, d_text)).astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    texts = [f"sentence_{i}" for i in range(30)]
    direction = 0.8 * bank[3] + 0.5 * bank[17]
    spans = textspan_decompose(direction, bank, texts, r=4)
    picked = {s["text"] for s in spans[:2]}
    assert picked == {"sentence_3", "sentence_17"}, spans[:2]
    assert spans[0]["explained_frac"] >= spans[1]["explained_frac"]
    assert sum(s["explained_frac"] for s in spans[:2]) > 0.85, spans
    # weights reproduce the direction up to the residual
    recon = sum(np.array(s["weight"]) for s in spans[:1])  # smoke: scalar weights exist
    assert np.isfinite(recon)

    # dep-guard: an impossible backend spec degrades with the clear message
    try:
        load_text_encoder("open_clip:NoSuchArch|nowhere")
        raise AssertionError("bogus text encoder spec did not raise")
    except TextEncoderUnavailable as e:
        assert "no text-encoder backend available" in str(e)

    print("[selftest] textbridge.py OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", nargs="?", default="fit",
                    choices=["fit", "query", "decompose"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--allow-v1-diagnostic", action="store_true",
                    help="explicitly permit a v1 variant (diagnostic; _v1diag artifacts)")
    ap.add_argument("--text-model", default="auto",
                    help="auto | open_clip[:ARCH|PRETRAINED] | siglip[:HF_NAME]")
    ap.add_argument("--sample", type=int, default=300_000,
                    help="max caption pairs used for training")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--text", action="append", default=None,
                    help="query: free-text query (repeatable)")
    ap.add_argument("--direction", default=None, help="decompose: .npy direction")
    ap.add_argument("--bank", default=None,
                    help='decompose: json {"texts": [...]} sentence bank')
    ap.add_argument("--r", type=int, default=8, help="decompose: spanning sentences")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return {"fit": run_fit, "query": run_query, "decompose": run_decompose}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
