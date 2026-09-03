"""Equivalence test for s04's mmap-backed kNN accumulators (S04_MMAP_ACCUM).

Why this exists: the sharded kNN holds best_sim+best_idx for EVERY row (~40 GB at the
v2 scale), which OOM-killed a second concurrent variant on 2026-08-04. The fix backs
those arrays with the checkpoint files so their pages are reclaimable page cache. That
is only safe if it changes NOTHING about the result, so this asserts the mmap path and
the in-RAM path produce byte-identical neighbours and distances — and that both agree
with exact brute-force kNN on data small enough to check directly.

Run:  conda run -n baukultur_vpr pytest graph_pipeline/tests/test_s04_mmap_accum.py -q
"""
import json
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import s04_faiss_knn as s04  # noqa: E402

K_VALUES = [5, 10]
N, D = 4000, 32


def _run(tmpdir, monkeypatch, data, use_mmap, shard_gb):
    """Drive _knn_sharded_gpu with config redirected into tmpdir."""
    out = os.path.join(tmpdir, "mmap" if use_mmap else "ram")
    os.makedirs(out, exist_ok=True)
    monkeypatch.setattr(config, "OUTPUT_DIR", out, raising=False)
    monkeypatch.setattr(config, "knn_neighbors_path_tag",
                        lambda tag, k: os.path.join(out, f"nb_{tag}_{k}.npy"), raising=False)
    monkeypatch.setattr(config, "knn_distances_path_tag",
                        lambda tag, k: os.path.join(out, f"di_{tag}_{k}.npy"), raising=False)
    monkeypatch.setattr(s04, "_knn_input_fp", lambda tag: "testfp", raising=False)
    monkeypatch.setattr(s04, "_check_final_knn_fp", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(s04, "_write_knn_meta", lambda *a, **k: None, raising=False)
    monkeypatch.setenv("S04_MMAP_ACCUM", "1" if use_mmap else "")
    monkeypatch.setenv("S04_MAX_SHARD_GB", str(shard_gb))
    monkeypatch.setenv("S04_VRAM_BUDGET_GB", "4.0")

    s04._knn_sharded_gpu(data, list(K_VALUES), "testtag")
    res = {}
    for k in K_VALUES:
        res[k] = (np.load(os.path.join(out, f"nb_testtag_{k}.npy")),
                  np.load(os.path.join(out, f"di_testtag_{k}.npy")))
    return out, res


@pytest.mark.skipif(s04._force_cpu() if hasattr(s04, "_force_cpu") else False,
                    reason="FAISS_CPU set")
def test_mmap_matches_ram_and_bruteforce(tmp_path, monkeypatch):
    faiss = pytest.importorskip("faiss")
    if not hasattr(faiss, "StandardGpuResources"):
        pytest.skip("faiss GPU not available")

    rng = np.random.RandomState(0)
    data = rng.randn(N, D).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)

    # shard_gb chosen so the run is genuinely multi-shard (the merge path is what
    # the accumulators serve); D*4 bytes/row -> ~2 shards at this size.
    shard_gb = (N // 2) * D * 4 / 1e9

    _, ram = _run(str(tmp_path), monkeypatch, data, use_mmap=False, shard_gb=shard_gb)
    out_mm, mm = _run(str(tmp_path), monkeypatch, data, use_mmap=True, shard_gb=shard_gb)

    for k in K_VALUES:
        assert np.array_equal(ram[k][0], mm[k][0]), f"neighbour ids differ at k={k}"
        assert np.array_equal(ram[k][1], mm[k][1]), f"distances differ at k={k}"

    # The checkpoint scratch (which IS the accumulator on the mmap path) must be gone.
    for f in os.listdir(out_mm):
        assert not f.startswith("_sharded_ckpt_"), f"checkpoint scratch left behind: {f}"

    # Both must agree with exact brute force on the top-1 neighbour (self), and
    # recall@k must be high — IVF is approximate, so assert recall not equality.
    sims = data @ data.T
    exact = np.argsort(-sims, axis=1)[:, :max(K_VALUES)]
    for k in K_VALUES:
        got, ex = mm[k][0], exact[:, :k]
        assert np.array_equal(got[:, 0], np.arange(N)), "top-1 should be the point itself"
        recall = np.mean([len(set(got[i]) & set(ex[i])) / k for i in range(N)])
        assert recall > 0.90, f"recall@{k} = {recall:.3f}"


def test_mmap_resume_is_exact(tmp_path, monkeypatch):
    """A mid-run resume must reproduce the uninterrupted result: the checkpoint files
    and the accumulators are the same bytes on this path, so a stale-handle bug here
    would silently corrupt a multi-day run."""
    faiss = pytest.importorskip("faiss")
    if not hasattr(faiss, "StandardGpuResources"):
        pytest.skip("faiss GPU not available")

    rng = np.random.RandomState(1)
    data = rng.randn(N, D).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    shard_gb = (N // 3) * D * 4 / 1e9

    _, full = _run(str(tmp_path), monkeypatch, data, use_mmap=True, shard_gb=shard_gb)

    # Second run: same inputs, but delete the finals and rewind the checkpoint to
    # shard 1 so the resume branch executes and re-merges the remaining shards.
    out = os.path.join(str(tmp_path), "resume")
    os.makedirs(out, exist_ok=True)
    src = os.path.join(str(tmp_path), "mmap")
    monkeypatch.setattr(config, "OUTPUT_DIR", out, raising=False)
    monkeypatch.setattr(config, "knn_neighbors_path_tag",
                        lambda tag, k: os.path.join(out, f"nb_{tag}_{k}.npy"), raising=False)
    monkeypatch.setattr(config, "knn_distances_path_tag",
                        lambda tag, k: os.path.join(out, f"di_{tag}_{k}.npy"), raising=False)
    monkeypatch.setattr(s04, "_knn_input_fp", lambda tag: "testfp", raising=False)
    monkeypatch.setattr(s04, "_check_final_knn_fp", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(s04, "_write_knn_meta", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(config, "check_input_fingerprint", lambda *a, **k: None, raising=False)
    monkeypatch.setenv("S04_MMAP_ACCUM", "1")
    monkeypatch.setenv("S04_MAX_SHARD_GB", str(shard_gb))
    monkeypatch.setenv("S04_VRAM_BUDGET_GB", "4.0")

    assert not os.path.exists(os.path.join(src, "_sharded_ckpt_meta_testtag.json")), \
        "finished run must have dropped its checkpoint"

    # Genuinely abort mid-run: let shard 1 finish and checkpoint, then blow up when
    # shard 2 builds its index. This leaves a real partial checkpoint on disk.
    real_to_gpu = faiss.index_cpu_to_gpu
    calls = {"n": 0}

    def _boom(*a, **kw):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("simulated mid-run abort")
        return real_to_gpu(*a, **kw)

    monkeypatch.setattr(faiss, "index_cpu_to_gpu", _boom)
    with pytest.raises(RuntimeError, match="simulated mid-run abort"):
        s04._knn_sharded_gpu(data, list(K_VALUES), "testtag")

    meta_path = os.path.join(out, "_sharded_ckpt_meta_testtag.json")
    assert os.path.exists(meta_path), "abort must leave a checkpoint to resume from"
    with open(meta_path) as f:
        assert json.load(f)["next_shard"] == 1

    # Resume with the real faiss and finish; must equal the uninterrupted result.
    monkeypatch.setattr(faiss, "index_cpu_to_gpu", real_to_gpu)
    s04._knn_sharded_gpu(data, list(K_VALUES), "testtag")
    for k in K_VALUES:
        got = np.load(os.path.join(out, f"nb_testtag_{k}.npy"))
        assert np.array_equal(got, full[k][0]), f"resume path diverged at k={k}"
