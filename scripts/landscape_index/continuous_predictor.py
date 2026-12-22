"""Website-only continuous output adapter. Frozen model/source verification inherited unchanged.
Sampling/mixture prefix copied exactly from manifest-bound national_serving.predict;
returns the weighted continuous samples before any lattice integration.
"""
import time
import numpy as np
from national_serving import NationalPredictor as VerifiedPredictor, SCHEMA

class NationalPredictor(VerifiedPredictor):
    def predict(self, native7b, scores=None, seed=0):
        import torch
        import national_decoders as ND
        import national_fusion as F
        import national_guidance as NG
        import swiss_eval as E
        import swiss_flow_spec as S
        started = time.monotonic()
        v = np.asarray(native7b, np.float32)
        if v.shape != (4096,) or not np.isfinite(v).all() or abs(np.linalg.norm(v) - 1) > 1e-2:
            return dict(schema=SCHEMA, status="unavailable", reason="invalid native 7B descriptor; no location fabricated")
        g = self.g
        key = "flow" if scores is not None else "fallback_raw"
        model, inputs = self.models[key]
        n, steps = g["decode"]["draws"], g["decode"]["steps"]
        omega, rule = (g["decode"]["omega"], g["decode"]["rule"]) if key == "flow" else (0.0, "expected_distance")
        alpha = g["retrieval"]["alpha"] if key == "flow" else 0.0
        timing = {}
        with self.lock, torch.no_grad():
            t = time.monotonic()
            cond = model.encoder({b: x for b, x in self.features(v, scores, inputs).items() if b in inputs})
            timing["condition_s"] = time.monotonic() - t
            t = time.monotonic()
            xy, info = self.law.accepted_draws(lambda k, b: NG.sample_guided(model, cond, k, omega=0.0, steps=steps,
                                                                              generator=torch.Generator().manual_seed(seed * 16 + b)).numpy(), n=n)
            timing["unguided_draws_s"] = time.monotonic() - t
            gxy = xy
            if omega:
                t = time.monotonic()
                gxy, _ = self.law.accepted_draws(lambda k, b: NG.sample_guided(model, cond, k, omega=omega, steps=steps,
                                                                                generator=torch.Generator().manual_seed(seed * 16 + b)).numpy(), n=n)
                timing["guided_draws_s"] = time.monotonic() - t
            t = time.monotonic()
            law, votes, r_gids, r_sims = self.retrieval_law(v)   # always: the similar-photograph evidence; fused only under a positive alpha
            if alpha <= 0:
                law, votes = None, dict(votes, support="evidence only (not fused for this arm)")
            timing["retrieval_s"] = time.monotonic() - t
        if len(xy) == 0:
            return dict(schema=SCHEMA, status="unavailable", sampling=info, reason="no accepted flow draw inside Switzerland", identity=self.identity)
        t = time.monotonic()
        rng = np.random.default_rng(seed)
        law_mix = F.mixture(xy, n, law, alpha, n, rng, self.inside)
        disposition, arm, calibrated = "valid", ("hybrid" if key == "flow" else "raw_fallback_unqualified"), self.cal is not None and key == "flow"
        if law_mix["status"].startswith("failed"):            # empty retrieval support under a positive weight: the registered law_failed
            disposition, arm, calibrated = "retrieval_support_empty", "flow_only_fallback", False
            law_mix = F.mixture(xy, n, None, 0.0, n, np.random.default_rng(seed), self.inside)
        pt_mix = F.mixture(gxy, n, law, alpha, n, np.random.default_rng(seed + 1), self.inside) if (omega and arm == "hybrid") else law_mix
        if pt_mix["status"].startswith("failed") or not pt_mix["components"]:
            pt_mix = law_mix
        point = ND.RULES[rule](pt_mix)
        pts, wts = F.pooled(law_mix)
        similar = []
        seen = set()
        joined = self.joins.reindex(r_gids)
        for i, gid in enumerate(r_gids):
            row = joined.iloc[i]
            capture = int(row["capture_id"])
            if capture in seen:
                continue
            seen.add(capture)
            similar.append(dict(global_index=int(gid), e=float(row["capture_e"]), n=float(row["capture_n"]), similarity=float(r_sims[i])))
            if len(similar) == 24:
                break
        timing["total_s"] = time.monotonic() - started
        return dict(schema=SCHEMA, status="available", arm=arm, identity=self.identity,
                    similar=similar, similar_scope="Distinct captures from the national predictor retrieval support, ranked by native 7B similarity",
                    continuous=dict(schema="weighted-lv95-samples-v1", coordinate_system="EPSG:2056",
                                    items=[dict(e=float(p[0]), n=float(p[1]), weight=float(w)) for p,w in zip(pts,wts)],
                                    description="Continuous samples of the served mixture; no spatial bins or lattice snapping"),
                    uncertainty=dict(kind="display_density_uncalibrated"),
                    sampling=info, retrieval=dict(votes, alpha=alpha, mixture=law_mix["counts"]),
                    timing=timing, scope="Visual-context distribution, not inferred image origin. Display smoothing is not a calibrated region.")
