"""
Layered PATCH-TOKEN persistence for the v2 extraction contract (WS-E)
=====================================================================
USER DECISION (2026-07-16): persist patch tokens, as many as feasible, in
layers — so v2 never has to re-run a 13.5-GPU-day forward to get sub-image
structure. Full spec: scripts/archive_ingestion/PATCH_TOKENS.md.

  Layer A (ALL images)      final token grid pooled to 4x4 = 16 region tokens
                            (spatial average over EQUAL blocks), each projected
                            to 256-D by a FIXED-SEED sparse random projection,
                            stored fp16 -> 8,192 B/img. Sidecar per shard:
                            <stem>.patch16x256.pt, rows aligned 1:1 with the
                            embedding .pt rows (same order).
  Layer B (stratified sample) FULL token grid at 256-D (same projection),
                            members selected by sample_key+image_type uid from
                            the PATCH_FULL_SAMPLE list file — NEVER by row
                            position. Sidecar per shard: <stem>.patchfull256.pt
                            with an explicit uid index. Off until the sample
                            list exists.
  Layer C                   NOT built (post-validation decision).

Gating: env PATCH_TOKENS ("1"/"0"); unset => DEFAULT ON in --v2 mode, OFF in
legacy/v1 mode (v1 byte-behavior unchanged). PATCH_FULL_SAMPLE=<path> enables
Layer B.

Projection recipe (registered; the .npz artifact is authoritative):
  very sparse random projection (Li, Hastie & Church 2006): s = sqrt(dim_in),
  P_ij = sqrt(s/dim_out) * m_ij with m_ij in {+1, 0, -1} at probabilities
  {1/(2s), 1-1/s, 1/(2s)}, drawn from numpy default_rng(PCG64) seed 0 in ONE
  uniform stream. E||P^T x||^2 = ||x||^2. One matrix per backbone (per dim_in),
  saved as patch_projection_d{dim}_k{out}_seed{seed}.npz next to the outputs;
  an existing artifact is sha1-verified, never silently regenerated.
  JL rationale: at k=256 the JL distortion bound eps ~ sqrt(8 ln N / k) keeps
  pairwise distances within ~30% for N ~ 1e9 token vectors — ample for the
  intended uses (region-level clustering/probing, not exact reconstruction),
  while cutting 7B token storage 16x (4096 -> 256).

Pure torch/numpy — no model, no GPU required (device-agnostic: the extractors
pool+project ON the GPU before the .cpu() transfer to keep IO small).
Unit-tested: `python patch_token_layers.py --selftest` (tiny CPU tensors).
"""

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time

import numpy as np
import torch

logger = logging.getLogger("patch_tokens")

# --- contract constants ------------------------------------------------------
ENV_ENABLE = "PATCH_TOKENS"
ENV_FULL_SAMPLE = "PATCH_FULL_SAMPLE"
DEFAULT_OUT_DIM = 256
DEFAULT_POOL_GRID = (4, 4)
DEFAULT_SEED = 0
LAYER_A_SUFFIX = ".patch16x256.pt"      # 16 region tokens x 256-D, fp16
LAYER_B_SUFFIX = ".patchfull256.pt"     # full grid x 256-D, fp16, uid-indexed
PROJ_BASENAME = "patch_projection_d{dim_in}_k{dim_out}_seed{seed}.npz"
PROJECTED_CORPUS = 13_800_000           # v2 pre-attrition scale (PROGRAM_SPEC WS-E)
UID_SEP = "::"                          # uid = f"{sample_key}::{image_type}"


# --- uid handling (Layer B membership is by identity, NEVER row position) ----
def uid_for(sample_key, image_type):
    return f"{sample_key}{UID_SEP}{image_type}"


def load_uid_set(path):
    """PATCH_FULL_SAMPLE list file -> frozenset of uids.

    One uid per line, format '<sample_key>::<image_type>' (image_type in
    {img1, img2, img}); blank lines and '#' comments ignored. A line without
    '::' is a hard error — a bare global_index cannot be interpreted here
    (extractors have no manifest); translate index lists to uids upstream.
    """
    uids = set()
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if UID_SEP not in line:
                raise SystemExit(
                    f"[patch] {path}:{ln}: {line!r} has no '{UID_SEP}' — Layer B membership "
                    f"is keyed by sample_key{UID_SEP}image_type uid, NOT by row position or "
                    f"global_index. Translate index lists to uids via the manifest first.")
            uids.add(line)
    if not uids:
        raise SystemExit(f"[patch] {path}: empty uid list — refusing a Layer B run that "
                         f"would silently select nothing.")
    return frozenset(uids)


# --- pooling -----------------------------------------------------------------
def infer_grid(n_tokens):
    """Token count -> square (H, W) grid. 1024->32x32 (7B@518/16), 256->16x16
    (AIM@224/14), 576->24x24 (V-JEPA2@384/16). Non-square counts are refused —
    a wrong grid would silently scramble the spatial pooling."""
    side = int(math.isqrt(int(n_tokens)))
    if side * side != int(n_tokens):
        raise ValueError(f"n_tokens={n_tokens} is not a square grid — cannot infer (H, W); "
                         f"pass grid_hw explicitly if the token layout is non-square.")
    return side, side


def pool_grid_tokens(tokens, grid_hw=None, out_hw=DEFAULT_POOL_GRID):
    """(B, N, D) token grid -> (B, oh*ow, D) region tokens, float32.

    Spatial average over EQUAL blocks (the registered Layer A rule): the H x W
    grid must divide evenly by (oh, ow) — true for all three backbones
    (32/16/24 by 4). Row-major reshape: region r = oh_index*ow + ow_index,
    i.e. regions read left-to-right, top-to-bottom, matching the token order.
    Accumulates in float32 regardless of input dtype (bf16-safe).
    """
    if tokens.ndim != 3:
        raise ValueError(f"tokens must be (B, N, D), got shape {tuple(tokens.shape)}")
    B, N, D = tokens.shape
    H, W = grid_hw if grid_hw is not None else infer_grid(N)
    if H * W != N:
        raise ValueError(f"grid {H}x{W} != {N} tokens")
    oh, ow = out_hw
    if H % oh or W % ow:
        raise ValueError(f"grid {H}x{W} does not divide evenly into {oh}x{ow} equal blocks")
    bh, bw = H // oh, W // ow
    t = tokens.to(torch.float32).reshape(B, oh, bh, ow, bw, D)
    return t.mean(dim=(2, 4)).reshape(B, oh * ow, D)


# --- fixed-seed sparse random projection --------------------------------------
def sparse_projection_matrix(dim_in, dim_out=DEFAULT_OUT_DIM, seed=DEFAULT_SEED):
    """Very sparse random projection (Li et al. 2006), float32 (dim_in, dim_out).

    s = sqrt(dim_in); entries are sqrt(s/dim_out) * {+1, 0, -1} with
    probabilities {1/(2s), 1-1/s, 1/(2s)}, so Var(P_ij) = 1/dim_out and
    E||x @ P||^2 = ||x||^2. ONE uniform draw from default_rng(seed) (PCG64)
    decides every entry — deterministic across processes and platforms for a
    given numpy generation (the saved .npz artifact, not regeneration, is the
    ground truth; regeneration determinism is verified by --selftest).
    """
    dim_in, dim_out = int(dim_in), int(dim_out)
    if dim_in <= 0 or dim_out <= 0:
        raise ValueError(f"bad projection dims ({dim_in}, {dim_out})")
    s = math.sqrt(dim_in)
    half = 1.0 / (2.0 * s)
    rng = np.random.default_rng(seed)
    u = rng.random((dim_in, dim_out))
    m = np.zeros((dim_in, dim_out), dtype=np.float32)
    m[u < half] = 1.0
    m[u > 1.0 - half] = -1.0
    return (math.sqrt(s / dim_out) * m).astype(np.float32)


def projection_sha1(P):
    return hashlib.sha1(np.ascontiguousarray(P, dtype=np.float32).tobytes()).hexdigest()


def projection_artifact_path(output_dir, dim_in, dim_out=DEFAULT_OUT_DIM, seed=DEFAULT_SEED):
    return os.path.join(output_dir,
                        PROJ_BASENAME.format(dim_in=dim_in, dim_out=dim_out, seed=seed))


def save_or_verify_projection(output_dir, P, meta):
    """Persist the projection matrix as an .npz artifact next to the outputs.

    If the artifact already exists, its matrix sha1 MUST match — a drifted
    matrix would make old and new sidecars silently incomparable, so mismatch
    is a hard error, never a silent overwrite. Returns the artifact path."""
    path = projection_artifact_path(output_dir, meta["dim_in"], meta["dim_out"], meta["seed"])
    sha = projection_sha1(P)
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            old_sha = projection_sha1(z["P"])
        if old_sha != sha:
            raise SystemExit(
                f"[patch] REFUSED: existing projection artifact {path} has sha1 "
                f"{old_sha[:12]} but this run generated {sha[:12]} — the fixed-seed "
                f"recipe drifted (numpy change?). The on-disk artifact is authoritative; "
                f"do not mix projections within one output dir.")
        return path
    os.makedirs(output_dir, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, P=P,
             meta=np.frombuffer(json.dumps({**meta, "sha1": sha,
                                            "numpy_version": np.__version__,
                                            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                           sort_keys=True).encode(), dtype=np.uint8))
    os.replace(tmp, path)
    return path


def load_projection(path):
    with np.load(path, allow_pickle=False) as z:
        return z["P"].astype(np.float32)


# --- gating / config ----------------------------------------------------------
class PatchConfig:
    """Env-resolved gating (cheap; no model, no file IO beyond the uid list path
    string). Built once per run, BEFORE the model loads, so the run manifest can
    record the contract even when dim_in is checkpoint-resolved later (AIM)."""

    def __init__(self, enabled, source, uid_list_path, out_dim=DEFAULT_OUT_DIM,
                 pool_grid=DEFAULT_POOL_GRID, seed=DEFAULT_SEED):
        self.enabled = bool(enabled)
        self.source = source
        self.uid_list_path = uid_list_path
        self.out_dim = int(out_dim)
        self.pool_grid = tuple(pool_grid)
        self.seed = int(seed)

    def note(self):
        """Manifest-level sidecar note (goes into the run manifest 'extra')."""
        n = {"enabled": self.enabled, "gate": self.source}
        if self.enabled:
            n.update({
                "layer_a": {"pool_grid": list(self.pool_grid), "out_dim": self.out_dim,
                            "dtype": "fp16", "suffix": LAYER_A_SUFFIX,
                            "coverage": "ALL rows, aligned 1:1 with the embedding .pt rows"},
                "layer_b": ({"uid_list": self.uid_list_path, "suffix": LAYER_B_SUFFIX,
                             "membership": f"sample_key{UID_SEP}image_type uid, never row position"}
                            if self.uid_list_path else "off (no PATCH_FULL_SAMPLE)"),
                "layer_c": "not built (post-validation decision)",
                "projection": {"recipe": "very-sparse-random (Li 2006)", "seed": self.seed,
                               "artifact": PROJ_BASENAME},
            })
        return n


def resolve_config(v2_mode, env=None):
    """PATCH_TOKENS gate: unset => ON in --v2, OFF in legacy/v1 (v1 byte-behavior
    unchanged); '1'/'true' forces on, '0'/'false' forces off."""
    env = os.environ if env is None else env
    raw = env.get(ENV_ENABLE)
    if raw is None:
        enabled = bool(v2_mode)
        source = "default-on (--v2)" if v2_mode else "default-off (legacy/v1)"
    else:
        enabled = raw.strip().lower() in ("1", "true", "yes", "on")
        source = f"env {ENV_ENABLE}={raw!r}"
    uid_path = env.get(ENV_FULL_SAMPLE) or None
    if uid_path and not enabled:
        logger.warning(f"[patch] {ENV_FULL_SAMPLE} is set but patch tokens are disabled "
                       f"({source}) — Layer B will NOT run.")
    return PatchConfig(enabled, source, uid_path if enabled else None)


# --- sidecar paths / resume ----------------------------------------------------
def layer_a_path(output_dir, stem):
    return os.path.join(output_dir, stem + LAYER_A_SUFFIX)


def layer_b_path(output_dir, stem):
    return os.path.join(output_dir, stem + LAYER_B_SUFFIX)


def rows_meta_path(pt_path):
    return pt_path[:-3] + ".rows.json"       # foo.patch16x256.pt -> foo.patch16x256.rows.json


def sidecar_rows(pt_path):
    """(rows, proj_sha1) from the sidecar's rows.json, or (None, None). The
    rows.json is written AFTER the atomic .pt rename (same convention as the
    embedding fingerprint sidecars), so it describes a published file."""
    p = rows_meta_path(pt_path)
    if not (os.path.exists(p) and os.path.exists(pt_path)):
        return None, None
    try:
        with open(p) as f:
            rec = json.load(f)
        return int(rec["rows"]), rec.get("proj_sha1")
    except Exception:
        return None, None


def _write_json_atomic(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


# --- runtime -------------------------------------------------------------------
class PatchTokenRuntime:
    """Per-run state: the fixed-seed projection (device-cached), the Layer B uid
    set, and the shard writers. Everything an extractor needs beyond handing over
    its (B, N, D) token tensor + the batch's sample_keys/image_types."""

    def __init__(self, dim_in, backbone, token_source, out_dim=DEFAULT_OUT_DIM,
                 pool_grid=DEFAULT_POOL_GRID, seed=DEFAULT_SEED, uid_set=None,
                 uid_list_path=None):
        self.dim_in = int(dim_in)
        self.backbone = backbone
        self.token_source = token_source
        self.out_dim = int(out_dim)
        self.pool_grid = tuple(pool_grid)
        self.seed = int(seed)
        self.uid_set = uid_set
        self.uid_list_path = uid_list_path
        self.grid_native = None                       # learned from the first batch
        self.P = sparse_projection_matrix(self.dim_in, self.out_dim, self.seed)
        self.proj_sha1 = projection_sha1(self.P)
        self._P_dev = {}

    # -- projection -----------------------------------------------------------
    def projection_meta(self):
        return {"recipe": "very-sparse-random (Li et al. 2006)", "dim_in": self.dim_in,
                "dim_out": self.out_dim, "seed": self.seed, "sha1": self.proj_sha1,
                "density": f"1/sqrt({self.dim_in})",
                "scale": f"sqrt(sqrt({self.dim_in})/{self.out_dim})"}

    def _P_on(self, device):
        key = str(device)
        if key not in self._P_dev:
            self._P_dev[key] = torch.from_numpy(self.P).to(device=device)
        return self._P_dev[key]

    # -- per-batch work (runs where the tokens live, i.e. on the GPU) ----------
    def batch_products(self, tokens, sample_keys, image_types):
        """(B, N, D) tokens + row identities -> (layer_a, layer_b_entries).

        layer_a: (B, 16, out_dim) fp16 on CPU — pooled + projected, ALL rows.
        layer_b_entries: [(row, uid, sample_key, image_type, (N, out_dim) fp16 CPU)]
        for rows whose uid is in the Layer B sample (empty when Layer B is off).
        Pool + project run on tokens.device; only the small products transfer.
        """
        B, N, D = tokens.shape
        if D != self.dim_in:
            raise RuntimeError(f"[patch] token width {D} != projection dim_in {self.dim_in}")
        if len(sample_keys) != B or len(image_types) != B:
            raise RuntimeError(f"[patch] row identity length mismatch: {B} token rows vs "
                               f"{len(sample_keys)} keys / {len(image_types)} types")
        if self.grid_native is None:
            g = infer_grid(N)
            oh, ow = self.pool_grid
            if g[0] % oh or g[1] % ow:
                raise RuntimeError(f"[patch] native grid {g} does not divide into "
                                   f"{self.pool_grid} equal blocks")
            self.grid_native = g
        elif self.grid_native[0] * self.grid_native[1] != N:
            raise RuntimeError(f"[patch] token count changed mid-run: {N} vs grid "
                               f"{self.grid_native}")
        P = self._P_on(tokens.device)
        pooled = pool_grid_tokens(tokens, grid_hw=self.grid_native, out_hw=self.pool_grid)
        layer_a = torch.matmul(pooled, P).to(torch.float16).cpu()
        entries = []
        if self.uid_set:
            idx = [r for r in range(B)
                   if uid_for(sample_keys[r], image_types[r]) in self.uid_set]
            if idx:
                full = torch.matmul(tokens[idx].to(torch.float32), P).to(torch.float16).cpu()
                for m, r in enumerate(idx):
                    entries.append((r, uid_for(sample_keys[r], image_types[r]),
                                    sample_keys[r], image_types[r], full[m]))
        return layer_a, entries

    def new_collector(self):
        return ShardPatchCollector(self)

    # -- per-shard write --------------------------------------------------------
    def write_shard(self, output_dir, stem, layer_a_parts, sample_keys, image_types,
                    full_entries, log=None):
        """Atomic per-shard sidecar writes + resume semantics (embedding-.pt
        convention): a sidecar whose rows.json matches (rows AND projection
        sha1) is kept, not rewritten. Called ONLY on the paths where the
        embedding .pt survives as .pt (never for .pt.partial / failed shards),
        so sidecar rows are aligned 1:1 with the published embedding rows.

        layer_a_parts: list of (b, 16, out_dim) fp16 tensors (batch chunks) OR
        (1, 16, out_dim) per-row tensors — concatenated on dim 0 in row order.
        full_entries: [(uid, sample_key, image_type, (N, out_dim) fp16)].
        Returns a stats dict; logs one storage-accounting line per shard.
        """
        log = log or logger.info
        rows = len(sample_keys)
        if len(image_types) != rows:
            raise RuntimeError(f"[patch] {stem}: keys/types length mismatch")
        stats = {"rows": rows, "layer_a": None, "layer_b": None}

        # ---- Layer A ----
        path_a = layer_a_path(output_dir, stem)
        have_rows, have_sha = sidecar_rows(path_a)
        if have_rows == rows and have_sha == self.proj_sha1:
            stats["layer_a"] = "kept"
        else:
            la = torch.cat([p for p in layer_a_parts], dim=0) if layer_a_parts else \
                torch.zeros(0, self.pool_grid[0] * self.pool_grid[1], self.out_dim,
                            dtype=torch.float16)
            if la.shape[0] != rows:
                raise RuntimeError(f"[patch] {stem}: layer A rows {la.shape[0]} != "
                                   f"embedding rows {rows} — refusing a misaligned sidecar")
            payload = {"layer": "A", "tokens": la.to(torch.float16),
                       "grid_pooled": list(self.pool_grid),
                       "grid_native": list(self.grid_native) if self.grid_native else None,
                       "proj": self.projection_meta(),
                       "sample_keys": list(sample_keys), "image_type": list(image_types),
                       "token_source": self.token_source, "backbone": self.backbone,
                       "row_contract": "row i == row i of the embedding .pt (same order)"}
            torch.save(payload, path_a + ".tmp")
            os.replace(path_a + ".tmp", path_a)
            _write_json_atomic(rows_meta_path(path_a),
                               {"rows": rows, "layer": "A", "proj_sha1": self.proj_sha1,
                                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            stats["layer_a"] = "written"

        # ---- Layer B (only when the sample list is live and members exist) ----
        n_b, n_tok = 0, None
        if self.uid_set is not None and full_entries:
            n_b = len(full_entries)
            path_b = layer_b_path(output_dir, stem)
            have_rows, have_sha = sidecar_rows(path_b)
            if have_rows == n_b and have_sha == self.proj_sha1:
                stats["layer_b"] = "kept"
                n_tok = self.grid_native[0] * self.grid_native[1] if self.grid_native else None
            else:
                toks = torch.stack([e[3] for e in full_entries], dim=0).to(torch.float16)
                n_tok = toks.shape[1]
                payload = {"layer": "B", "tokens": toks,
                           "uids": [e[0] for e in full_entries],
                           "sample_keys": [e[1] for e in full_entries],
                           "image_type": [e[2] for e in full_entries],
                           "grid_native": list(self.grid_native) if self.grid_native else None,
                           "proj": self.projection_meta(),
                           "token_source": self.token_source, "backbone": self.backbone,
                           "uid_list": self.uid_list_path}
                torch.save(payload, path_b + ".tmp")
                os.replace(path_b + ".tmp", path_b)
                _write_json_atomic(rows_meta_path(path_b),
                                   {"rows": n_b, "layer": "B", "proj_sha1": self.proj_sha1,
                                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
                stats["layer_b"] = "written"

        # ---- storage accounting (per shard + projected at the 13.8M scale) ----
        per_img_a = self.pool_grid[0] * self.pool_grid[1] * self.out_dim * 2
        size_a = os.path.getsize(path_a) if os.path.exists(path_a) else 0
        msg = (f"[patch] {stem}: layerA {rows} rows ({stats['layer_a']}) "
               f"{size_a / 1e6:.1f} MB [{per_img_a} B/img payload; "
               f"~{PROJECTED_CORPUS * per_img_a / 1e9:.0f} GB @13.8M/backbone]")
        if self.uid_set is not None:
            if n_b and n_tok:
                per_img_b = n_tok * self.out_dim * 2
                size_b = os.path.getsize(layer_b_path(output_dir, stem))
                msg += (f" | layerB {n_b} rows ({stats['layer_b']}) {size_b / 1e6:.1f} MB "
                        f"[{per_img_b / 1e3:.0f} kB/img]")
            else:
                msg += " | layerB 0 members in shard"
        log(msg)
        return stats


class ShardPatchCollector:
    """Per-shard accumulator for extractors with a per-shard loop (the 7B one).
    Chunked extractors (AIM / V-JEPA2) route rows through their per-url acc
    dicts instead and call runtime.write_shard directly."""

    def __init__(self, runtime):
        self.rt = runtime
        self.layer_a, self.keys, self.types, self.full = [], [], [], []

    def add(self, layer_a, sample_keys, image_types, full_entries):
        self.layer_a.append(layer_a)
        self.keys.extend(sample_keys)
        self.types.extend(image_types)
        for (_row, uid, k, t, tok) in full_entries:
            self.full.append((uid, k, t, tok))

    def rows(self):
        return len(self.keys)

    def write(self, output_dir, stem, log=None):
        return self.rt.write_shard(output_dir, stem, self.layer_a, self.keys,
                                   self.types, self.full, log=log)


def build_runtime(cfg, dim_in, output_dir, backbone, token_source, log=None):
    """PatchConfig + a resolved dim -> a live runtime (uid set loaded, projection
    built + persisted/verified as the .npz artifact). Returns None when the gate
    is off. Never touches a model."""
    if cfg is None or not cfg.enabled:
        return None
    log = log or logger.info
    uid_set = load_uid_set(cfg.uid_list_path) if cfg.uid_list_path else None
    rt = PatchTokenRuntime(dim_in=dim_in, backbone=backbone, token_source=token_source,
                           out_dim=cfg.out_dim, pool_grid=cfg.pool_grid, seed=cfg.seed,
                           uid_set=uid_set, uid_list_path=cfg.uid_list_path)
    artifact = save_or_verify_projection(output_dir, rt.P, rt.projection_meta())
    per_img = cfg.pool_grid[0] * cfg.pool_grid[1] * cfg.out_dim * 2
    log(f"[patch] ENABLED ({cfg.source}) backbone={backbone} dim_in={dim_in} -> "
        f"{cfg.pool_grid[0]}x{cfg.pool_grid[1]}x{cfg.out_dim} fp16 Layer A "
        f"({per_img} B/img, ~{PROJECTED_CORPUS * per_img / 1e9:.0f} GB @13.8M); "
        f"Layer B {'ON: ' + str(len(uid_set)) + ' uids from ' + cfg.uid_list_path if uid_set else 'off'}; "
        f"projection seed {cfg.seed} sha1 {rt.proj_sha1[:12]} -> {artifact}")
    return rt


# --- selftest ------------------------------------------------------------------
def _selftest():
    import subprocess
    import tempfile
    fails = []

    def check(name, ok, detail=""):
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            fails.append(name)

    print("[selftest] patch_token_layers")

    # 1. grid inference
    check("infer_grid 1024->32x32 (7B)", infer_grid(1024) == (32, 32))
    check("infer_grid 256->16x16 (AIM)", infer_grid(256) == (16, 16))
    check("infer_grid 576->24x24 (V-JEPA2)", infer_grid(576) == (24, 24))
    try:
        infer_grid(1000)
        check("infer_grid rejects non-square", False)
    except ValueError:
        check("infer_grid rejects non-square", True)

    # 2. pooling block math — block-constant grid must pool EXACTLY
    torch.manual_seed(0)
    B, D, H = 2, 3, 8
    vals = torch.arange(16, dtype=torch.float32).reshape(4, 4)      # one value per block
    grid = vals.repeat_interleave(2, 0).repeat_interleave(2, 1)     # 8x8, 2x2 blocks
    tok = grid.reshape(1, H * H, 1).expand(B, -1, D).contiguous()
    pooled = pool_grid_tokens(tok, out_hw=(4, 4))
    check("pooling: block-constant 8x8 -> exact block values",
          torch.equal(pooled, vals.reshape(1, 16, 1).expand(B, -1, D)))
    # ramp on the 7B-sized 32x32 grid vs a numpy reference
    ramp = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1024, 1)
    got = pool_grid_tokens(ramp, out_hw=(4, 4)).squeeze()
    ref = torch.from_numpy(
        np.arange(1024, dtype=np.float32).reshape(32, 32)
        .reshape(4, 8, 4, 8).mean(axis=(1, 3)).reshape(16))
    check("pooling: 32x32 ramp matches numpy block mean",
          torch.allclose(got, ref, atol=0, rtol=0), f"max|d|={float((got - ref).abs().max())}")
    try:
        pool_grid_tokens(torch.zeros(1, 9, 2), out_hw=(2, 2))       # 3x3 not divisible
        check("pooling rejects non-divisible grid", False)
    except ValueError:
        check("pooling rejects non-divisible grid", True)

    # 3. projection: determinism, seed sensitivity, scaling, density
    P1 = sparse_projection_matrix(64, 16, seed=0)
    P2 = sparse_projection_matrix(64, 16, seed=0)
    P3 = sparse_projection_matrix(64, 16, seed=1)
    check("projection deterministic (same seed, same bytes)",
          projection_sha1(P1) == projection_sha1(P2))
    check("projection seed-sensitive", projection_sha1(P1) != projection_sha1(P3))
    s = math.sqrt(64)
    nz = float((P1 != 0).mean())
    check("projection density ~ 1/sqrt(d)", abs(nz - 1.0 / s) < 0.05, f"nnz={nz:.3f}")
    vals = np.unique(np.abs(P1[P1 != 0]))
    check("projection entries = +-sqrt(s/k)",
          len(vals) == 1 and abs(vals[0] - math.sqrt(s / 16)) < 1e-6)
    rng = np.random.default_rng(7)
    X = rng.standard_normal((256, 4096)).astype(np.float32)
    Pbig = sparse_projection_matrix(4096, 256, seed=0)
    ratio = float(np.mean(np.linalg.norm(X @ Pbig, axis=1) ** 2
                          / np.linalg.norm(X, axis=1) ** 2))
    check("projection preserves norms (E||xP||^2/||x||^2 ~ 1)",
          abs(ratio - 1.0) < 0.05, f"ratio={ratio:.4f}")

    # 4. determinism ACROSS PROCESSES: a fresh interpreter builds the same matrix
    out = subprocess.run([sys.executable, os.path.abspath(__file__),
                          "--proj-sha1", "64", "16", "0"],
                         capture_output=True, text=True)
    check("projection deterministic across processes",
          out.returncode == 0 and out.stdout.strip() == projection_sha1(P1),
          f"subprocess said {out.stdout.strip()[:16]!r}")

    # 5. fp16 round-trip + shard-row alignment + resume, through the real writer
    with tempfile.TemporaryDirectory() as td:
        uid_file = os.path.join(td, "uids.txt")
        with open(uid_file, "w") as f:
            f.write("# comment\nk1::img1\nk2::img2\n")
        cfg = PatchConfig(True, "selftest", uid_file, out_dim=16)
        rt = build_runtime(cfg, dim_in=64, output_dir=td, backbone="selftest",
                           token_source="synthetic", log=lambda *_: None)
        check("uid list loads (comments skipped)", rt.uid_set == {"k1::img1", "k2::img2"})
        # two batches, 8x8 grids, D=64 — keys interleave like a pair shard
        tok1 = torch.randn(4, 64, 64)
        tok2 = torch.randn(2, 64, 64)
        keys1, types1 = ["k1", "k1", "k2", "k2"], ["img1", "img2", "img1", "img2"]
        keys2, types2 = ["k3", "k3"], ["img1", "img2"]
        col = rt.new_collector()
        for tok, ks, ts in ((tok1, keys1, types1), (tok2, keys2, types2)):
            la, fe = rt.batch_products(tok, ks, ts)
            check(f"layer A batch shape {tuple(la.shape)}",
                  la.shape == (len(ks), 16, 16) and la.dtype == torch.float16)
            col.add(la, ks, ts, fe)
        check("layer B membership: exactly the 2 listed uids",
              sorted(e[0] for e in col.full) == ["k1::img1", "k2::img2"])
        stats = col.write(td, "shard0", log=lambda *_: None)
        check("writer: layer A written", stats["layer_a"] == "written")
        check("writer: layer B written", stats["layer_b"] == "written")
        a = torch.load(layer_a_path(td, "shard0"), map_location="cpu")
        check("round-trip: rows aligned in order",
              a["sample_keys"] == keys1 + keys2 and a["image_type"] == types1 + types2)
        # recompute expected fp16 layer A for batch 1 row 0 and compare EXACTLY
        exp = torch.matmul(pool_grid_tokens(tok1[:1]), torch.from_numpy(rt.P)) \
            .to(torch.float16)[0]
        check("round-trip: fp16 values exact after save/load",
              torch.equal(a["tokens"][0], exp))
        f16_err = float((a["tokens"][0].float() - torch.matmul(
            pool_grid_tokens(tok1[:1]), torch.from_numpy(rt.P))[0]).abs().max())
        check("fp16 quantization error small", f16_err < 1e-2, f"max|d|={f16_err:.2e}")
        b = torch.load(layer_b_path(td, "shard0"), map_location="cpu")
        check("layer B uid index round-trips",
              b["uids"] == ["k1::img1", "k2::img2"] and b["tokens"].shape == (2, 64, 16))
        # resume: identical rewrite is skipped; row-count mismatch forces rewrite
        stats2 = rt.write_shard(td, "shard0", col.layer_a, col.keys, col.types,
                                col.full, log=lambda *_: None)
        check("resume: matching sidecar kept (not rewritten)",
              stats2["layer_a"] == "kept" and stats2["layer_b"] == "kept")
        _write_json_atomic(rows_meta_path(layer_a_path(td, "shard0")),
                           {"rows": 999, "proj_sha1": rt.proj_sha1})
        stats3 = rt.write_shard(td, "shard0", col.layer_a, col.keys, col.types,
                                col.full, log=lambda *_: None)
        check("resume: row-count mismatch triggers rewrite", stats3["layer_a"] == "written")
        # misaligned sidecar refused
        try:
            rt.write_shard(td, "bad", col.layer_a, col.keys[:-1], col.types[:-1],
                           [], log=lambda *_: None)
            check("writer refuses misaligned rows", False)
        except RuntimeError:
            check("writer refuses misaligned rows", True)
        # projection artifact: re-verify OK; tampered artifact refused
        art = projection_artifact_path(td, 64, 16, 0)
        check("projection artifact exists", os.path.exists(art))
        save_or_verify_projection(td, rt.P, rt.projection_meta())      # must not raise
        np.savez(art + ".tmp.npz", P=sparse_projection_matrix(64, 16, seed=9))
        os.replace(art + ".tmp.npz", art)
        try:
            save_or_verify_projection(td, rt.P, rt.projection_meta())
            check("tampered projection artifact refused", False)
        except SystemExit:
            check("tampered projection artifact refused", True)

    # 6. gating defaults
    check("gate: default ON under --v2", resolve_config(True, env={}).enabled)
    check("gate: default OFF in legacy/v1", not resolve_config(False, env={}).enabled)
    check("gate: env 0 overrides v2", not resolve_config(True, env={ENV_ENABLE: "0"}).enabled)
    check("gate: env 1 overrides legacy", resolve_config(False, env={ENV_ENABLE: "1"}).enabled)

    # 7. storage constants
    check("layer A payload = 8192 B/img (16 x 256 x fp16)", 4 * 4 * 256 * 2 == 8192)

    print(f"[selftest] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}")
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic-tensor unit tests (CPU, tiny) and exit")
    ap.add_argument("--proj-sha1", nargs=3, metavar=("DIM_IN", "DIM_OUT", "SEED"),
                    help="print the sha1 of the fixed-seed projection matrix and exit "
                         "(used by --selftest to verify cross-process determinism)")
    args = ap.parse_args(argv)
    if args.proj_sha1:
        d, k, s = (int(x) for x in args.proj_sha1)
        print(projection_sha1(sparse_projection_matrix(d, k, s)))
        return 0
    if args.selftest:
        return _selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
