"""Resumability of the T2 texture-teacher embed checkpoint (CPU-only; no GPU/model).

Exercises the pure checkpoint bookkeeping that makes `texture_encoder.py embed` pause-safe:
fresh init, partial-progress resume, order-mismatch reset, and finalize (ok rows only +
checkpoint cleanup). The GPU loop itself is untested here — these helpers are the part that
governs whether a `systemctl stop` mid-run can be picked back up without redoing work.
"""
import numpy as np
import pandas as pd
import pytest

import bidirectional_model.texture_encoder as fe


def _redirect(tmp_path, monkeypatch):
    monkeypatch.setattr(fe, "TEA", str(tmp_path))  # broken-log + error messages write here
    monkeypatch.setattr(fe, "CK_EMB", str(tmp_path / "emb.partial.npy"))
    monkeypatch.setattr(fe, "CK_DONE", str(tmp_path / "done.npy"))
    monkeypatch.setattr(fe, "CK_ORDER", str(tmp_path / "order.parquet"))
    monkeypatch.setattr(fe, "OUT_EMB", str(tmp_path / "out_emb.npy"))
    monkeypatch.setattr(fe, "OUT_LAB", str(tmp_path / "out_lab.parquet"))


def _df(n, prefix="/x"):
    return pd.DataFrame({
        "gbifID": [str(1000 + i) for i in range(n)],
        "species": [f"Genus sp{i}" for i in range(n)],
        "path": [f"{prefix}/{i}.jpg" for i in range(n)],
    })


def test_fresh_then_resume_preserves_progress(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    df = _df(5)

    E, done, resumed = fe._ckpt_init_or_resume(df)
    assert not resumed and E.shape == (5, 4096) and (done == 0).all()

    # embed rows 0,1 (ok) and 2 (broken); leave 3,4 pending
    E[0, 0], E[1, 0], E[2, 0] = 1.0, 2.0, 3.0
    done[0], done[1], done[2] = 1, 1, 2
    E.flush(); fe._ckpt_save_done(done)
    del E

    E2, done2, resumed2 = fe._ckpt_init_or_resume(df)
    assert resumed2
    assert list(done2) == [1, 1, 2, 0, 0]
    assert E2[0, 0] == 1.0 and E2[1, 0] == 2.0 and E2[2, 0] == 3.0
    # only the still-pending rows would be re-embedded
    assert list(np.where(done2 == 0)[0]) == [3, 4]


def test_order_mismatch_starts_fresh(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    df = _df(4)
    E, done, _ = fe._ckpt_init_or_resume(df)
    done[:] = 1
    E.flush(); fe._ckpt_save_done(done)
    del E

    # a changed image set (different path order) must NOT reuse stale embeddings
    df2 = _df(4)
    df2.loc[0, "path"] = "/x/changed.jpg"
    _, done2, resumed2 = fe._ckpt_init_or_resume(df2)
    assert not resumed2 and (done2 == 0).all()


def test_length_change_starts_fresh(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    E, done, _ = fe._ckpt_init_or_resume(_df(4))
    done[:] = 1
    E.flush(); fe._ckpt_save_done(done)
    del E
    _, done2, resumed2 = fe._ckpt_init_or_resume(_df(6))  # more images now
    assert not resumed2 and len(done2) == 6 and (done2 == 0).all()


def test_finalize_keeps_ok_rows_and_clears_checkpoint(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    df = _df(4)
    E, done, _ = fe._ckpt_init_or_resume(df)
    for i in range(4):
        E[i, 0] = float(i + 1)
    done[:] = [1, 2, 1, 1]  # row 1 broken -> dropped
    E.flush(); fe._ckpt_save_done(done)

    final_E, lab = fe._ckpt_finalize(df, E, done)
    assert final_E.shape == (3, 4096)
    assert list(lab["path"]) == ["/x/0.jpg", "/x/2.jpg", "/x/3.jpg"]
    assert [final_E[r, 0] for r in range(3)] == [1.0, 3.0, 4.0]

    # checkpoint removed; final outputs present and reload identically
    import os
    assert not any(os.path.exists(p) for p in (fe.CK_EMB, fe.CK_DONE, fe.CK_ORDER))
    assert os.path.exists(fe.OUT_EMB) and os.path.exists(fe.OUT_LAB)
    assert np.load(fe.OUT_EMB).shape == (3, 4096)
    assert len(pd.read_parquet(fe.OUT_LAB)) == 3


def test_atomic_done_save_no_leftover_tmp(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    _, done, _ = fe._ckpt_init_or_resume(_df(3))
    fe._ckpt_save_done(done)
    import os
    import glob
    assert os.path.exists(fe.CK_DONE)
    assert glob.glob(fe.CK_DONE + ".tmp.*") == []  # PID-unique tmp renamed away, not leftover


# ---------------------------------------------------------------------------
# End-to-end embed() on CPU: drives the real loop, signal/finalize plumbing, and
# resume-after-interrupt with a fake DINOv3 — the part the helper tests don't reach.
# ---------------------------------------------------------------------------

def _make_solid_png(path, value):
    """A solid-gray image whose pixel value encodes a row index (value = idx * _FakeDINO.GAP)."""
    from PIL import Image
    Image.fromarray(np.full((16, 16, 3), value, dtype=np.uint8), "RGB").save(path)


class _FakeDINO:
    """Stand-in for DINOv3-7B. Decodes the solid value baked into each image (= df-row index * GAP)
    and returns a one-hot 4096-vector at that index, so a correctly-slotted E[i] has argmax == i.
    `trip_at` makes the k-th forward call raise, simulating a mid-loop interrupt."""
    GAP = 10
    calls = 0
    trip_at = None

    def __call__(self, ims):
        import torch
        type(self).calls += 1
        if self.trip_at is not None and self.calls >= self.trip_at:
            raise RuntimeError("simulated interrupt")
        x = ims.float()
        r = x[:, 0].reshape(x.shape[0], -1).mean(dim=1)              # normalized solid value, channel 0
        idx = torch.round((r * fe.STD[0] + fe.MEAN[0]) * 255.0 / self.GAP).long().clamp(0, 4095)
        out = torch.zeros(x.shape[0], 4096)
        out[torch.arange(x.shape[0]), idx] = 1.0
        return out

    def to(self, *a, **k):
        return self

    def eval(self):
        return self

    def load_state_dict(self, *a, **k):
        pass


def _setup_embed_env(tmp_path, monkeypatch, n_ok, n_broken=0):
    """Redirect paths, force the CPU device seam, stub the model/weights, and build a df of solid
    PNGs (n_ok readable, n_broken missing -> decode failures). Returns the df."""
    import torch
    _redirect(tmp_path, monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("TEXTURE_EMBED_ALLOW_CPU", "1")
    w = tmp_path / "w.pth"; w.write_bytes(b"x")
    monkeypatch.setattr(fe, "W7B", [str(w)])
    monkeypatch.setattr(torch, "load", lambda *a, **k: {})
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: _FakeDINO())
    monkeypatch.setattr(fe, "CKPT_EVERY", 1)  # checkpoint every batch -> tight resume granularity
    img = tmp_path / "img"; img.mkdir()
    paths = []
    for i in range(n_ok):
        p = img / f"ok_{i}.png"; _make_solid_png(str(p), i * _FakeDINO.GAP); paths.append(str(p))
    for j in range(n_broken):
        paths.append(str(img / f"missing_{j}.png"))  # never created -> Image.open raises -> ok=False
    df = pd.DataFrame({"gbifID": [str(i) for i in range(len(paths))],
                       "species": [f"S {i}" for i in range(len(paths))], "path": paths})
    monkeypatch.setattr(fe, "_load_list", lambda: df)
    return df


def test_embed_end_to_end_cpu(tmp_path, monkeypatch):
    _setup_embed_env(tmp_path, monkeypatch, n_ok=8, n_broken=2)
    _FakeDINO.calls, _FakeDINO.trip_at = 0, None
    fe.embed(batch_size=3, workers=0)
    import os
    E = np.load(fe.OUT_EMB); L = pd.read_parquet(fe.OUT_LAB)
    assert E.shape == (8, 4096) and len(L) == 8                  # 2 broken dropped
    for r in range(8):
        assert int(E[r].argmax()) == r                          # each row's embedding in its own slot
    assert not any(os.path.exists(p) for p in (fe.CK_EMB, fe.CK_DONE, fe.CK_ORDER))  # checkpoint cleared
    assert os.path.exists(os.path.join(fe.TEA, "teacher_broken.txt"))


def test_embed_resume_after_interrupt_cpu(tmp_path, monkeypatch):
    _setup_embed_env(tmp_path, monkeypatch, n_ok=10, n_broken=0)
    import os
    # run 1: raise on the 3rd batch (batch_size=2) -> 2 batches (4 rows) checkpointed, no finalize
    _FakeDINO.calls, _FakeDINO.trip_at = 0, 3
    with pytest.raises(RuntimeError, match="simulated interrupt"):
        fe.embed(batch_size=2, workers=0)
    assert int((np.load(fe.CK_DONE) == 1).sum()) == 4
    assert os.path.exists(fe.CK_EMB) and not os.path.exists(fe.OUT_EMB)
    # run 2: resume -> only the remaining 6 rows (3 batches) are embedded
    _FakeDINO.calls, _FakeDINO.trip_at = 0, None
    fe.embed(batch_size=2, workers=0)
    assert _FakeDINO.calls == 3                                  # no recompute of the first 4 rows
    E = np.load(fe.OUT_EMB)
    assert E.shape == (10, 4096)
    for r in range(10):
        assert int(E[r].argmax()) == r                          # every row embedded exactly once
    assert not os.path.exists(fe.CK_DONE)                        # finalized + cleaned


def test_embed_skips_when_complete(tmp_path, monkeypatch):
    _setup_embed_env(tmp_path, monkeypatch, n_ok=4, n_broken=0)
    _FakeDINO.calls, _FakeDINO.trip_at = 0, None
    fe.embed(batch_size=2, workers=0)
    assert _FakeDINO.calls == 2
    _FakeDINO.calls = 0
    fe.embed(batch_size=2, workers=0)                            # outputs present, no checkpoint
    assert _FakeDINO.calls == 0                                  # model never invoked on a complete set


def test_embed_retries_broken_on_resume_cpu(tmp_path, monkeypatch):
    df = _setup_embed_env(tmp_path, monkeypatch, n_ok=4, n_broken=0)  # all 4 images readable
    import os
    # forge a mid-run checkpoint where row 3 "failed" last run (done==2), rows 0-2 ok
    E, done, _ = fe._ckpt_init_or_resume(df)
    for r in range(3):
        E[r, r] = 1.0; done[r] = 1
    done[3] = 2
    E.flush(); fe._ckpt_save_done(done); del E
    _FakeDINO.calls, _FakeDINO.trip_at = 0, None
    fe.embed(batch_size=4, workers=0)
    assert _FakeDINO.calls == 1                                  # only the retried row, in one batch
    out = np.load(fe.OUT_EMB)
    assert out.shape == (4, 4096) and int(out[3].argmax()) == 3  # row 3 recovered, not dropped
