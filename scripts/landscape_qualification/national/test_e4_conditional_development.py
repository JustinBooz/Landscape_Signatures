"""Generated-only checks for the finite E4 development calculation."""
import json
import io
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.e4_conditional_development import (
    ROSTER_SHA, _pair_metrics, _pool, acquisition, assert_prior_raw_q,
    endpoint_means_npz, evaluate, fit_at_r, generated_profiles, pair_plan,
    prepare_fit, selected_roster, sha256,
)
from scripts.landscape_qualification.national.repeat_contrast import contrast, pool_by_place_count

ROSTER = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/"
              "national_temporal_metadata_20261228/roster_v2/result.json")


class E4GeneratedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert sha256(ROSTER) == ROSTER_SHA
        cls.rows = selected_roster(json.loads(ROSTER.read_text()))

    def test_training_projection_and_augmented_least_squares(self):
        rng = np.random.default_rng(19)
        n, d, q = 16, 7, 3
        h = rng.normal(size=(n, d))
        cat = np.tile(np.arange(4), 4)
        z = np.eye(4)[cat]
        beta = rng.normal(size=(d, q))
        gamma = rng.normal(size=(4, q))
        y = h @ beta + z @ gamma + 0.1 * rng.normal(size=(n, q))
        prep = prepare_fit(h, y, cat)
        self.assertEqual(prep["z_rank"], 4)
        self.assertLess(np.max(np.abs(z.T @ prep["h0"])), 1e-12)
        self.assertLess(np.max(np.abs(z.T @ prep["q0"])), 1e-12)
        for r in (0.01, 1.0, 100.0):
            fit = fit_at_r(prep, r)
            primal = prep["h0"].T @ fit["dual"]
            design = np.vstack((prep["h0"], np.sqrt(fit["alpha"]) * np.eye(d)))
            target = np.vstack((prep["q0"], np.zeros((d, q))))
            literal = np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(primal, literal, rtol=1e-11, atol=1e-11)
            h_eval = rng.normal(size=(5, d))
            np.testing.assert_allclose(h_eval @ primal, (h_eval @ prep["h0"].T) @ fit["dual"], rtol=1e-11, atol=1e-11)
            # The additive acquisition term cancels from matched differences.
            dh = h_eval[0] - h_eval[1]
            np.testing.assert_allclose((h_eval[0] @ primal + gamma[2]) - (h_eval[1] @ primal + gamma[2]), dh @ primal)
            hat = prep["h0"] @ np.linalg.solve(prep["h0"].T @ prep["h0"] + fit["alpha"] * np.eye(d), prep["h0"].T)
            self.assertAlmostEqual(fit["edf_slope"], np.trace(hat), places=10)

    def test_evaluation_only_outcomes_cannot_alter_fit(self):
        rng = np.random.default_rng(33)
        h = rng.normal(size=(12, 8)); q = rng.normal(size=(12, 2))
        cat = np.repeat(np.arange(4), 3)
        train = np.arange(8)
        one = prepare_fit(h[train], q[train], cat[train])
        perturbed = q.copy(); perturbed[8:] += 1e8
        two = prepare_fit(h[train], perturbed[train], cat[train])
        for r in (0.01, 1.0, 100.0):
            a, b = fit_at_r(one, r), fit_at_r(two, r)
            np.testing.assert_array_equal(a["dual"], b["dual"])
            self.assertEqual(a["alpha"], b["alpha"])
            self.assertEqual(a["edf_total"], b["edf_total"])

    def test_frozen_pair_and_shared_block_exclusion(self):
        pairs, training = pair_plan(self.rows)
        self.assertEqual((len(pairs), len(training)), (122, 53))
        self.assertAlmostEqual(sum(p["weight"] for p in pairs), 1.0)
        blocks = [tuple(r["block_10km"]) for r in self.rows]
        for p in pairs:
            held = set(p["held_blocks"])
            self.assertEqual(set(p["train"]), {i for i, b in enumerate(blocks) if b not in held})
            self.assertEqual(len(p["train"]), len(set(p["train"])))
            for visit in ("before", "after"):
                self.assertEqual((2021 if visit == "before" else 2026), self.rows[p["a"]][f"{visit}_year"])
                self.assertEqual(acquisition(self.rows[p["a"]], visit), acquisition(self.rows[p["b"]], visit))

    def test_pair_cross_terms_and_literal_pooled_weights(self):
        rng = np.random.default_rng(99)
        pairs, _ = pair_plan(self.rows)
        metrics = []
        for p in pairs:
            a,b,pa,pb = rng.normal(size=(4, 5))
            m = _pair_metrics(a,b,pa,pb)
            m["weight"] = p["weight"]
            metrics.append(m)
        pooled = _pool(metrics)
        self.assertAlmostEqual(pooled["residual_C"], sum(m["weight"]*m["residual_C"] for m in metrics))
        self.assertAlmostEqual(pooled["residual_D"], sum(m["weight"]*m["residual_D"] for m in metrics))
        self.assertAlmostEqual(pooled["residual_C_over_D"], pooled["residual_C"]/pooled["residual_D"])
        self.assertAlmostEqual(pooled["residual_C"], pooled["raw_C"]-pooled["raw_prediction_AB"]-pooled["prediction_raw_AB"]+pooled["prediction_C"])
        for v in ("before","after"):
            self.assertAlmostEqual(pooled[f"residual_sq_{v}"], pooled[f"raw_sq_{v}"]-2*pooled[f"raw_prediction_sq_{v}"]+pooled[f"prediction_sq_{v}"])

    def test_zero_prediction_recovers_original_place_weighted_contrast(self):
        _, _, qb, qa = generated_profiles(self.rows, seed=65)
        pairs, _ = pair_plan(self.rows)
        metrics=[]
        by_stratum={}
        for p in pairs:
            a,b=p["a"],p["b"]
            m=_pair_metrics(qb[a]-qb[b], qa[a]-qa[b], np.zeros(64), np.zeros(64))
            m["weight"]=p["weight"]
            metrics.append(m)
            by_stratum.setdefault(p["stratum"], set()).update((a,b))
        original=pool_by_place_count([contrast(qb[sorted(ix)],qa[sorted(ix)]) for ix in by_stratum.values()])
        pooled=_pool(metrics)
        self.assertAlmostEqual(pooled["raw_C"], original["contrast"], places=10)
        self.assertAlmostEqual(pooled["raw_D"], original["normalizer"], places=10)
        self.assertAlmostEqual(pooled["residual_C"], original["contrast"], places=10)
        self.assertAlmostEqual(pooled["residual_D"], original["normalizer"], places=10)

    def test_zero_scale_and_rank_behavior(self):
        cat = np.array([0,0,1,1,2,2,3,3])
        with self.assertRaisesRegex(ValueError, "Numerically zero residual H"):
            prepare_fit(np.zeros((8, 6)), np.ones((8, 2)), cat)
        h = np.eye(8, 6)
        p = prepare_fit(h, np.ones((8,2)), cat)
        self.assertLessEqual(p["rank"], 6)
        fit = fit_at_r(p, 1.0)
        self.assertLessEqual(fit["edf_slope"], p["rank"])
        with self.assertRaisesRegex(ValueError, "registered"):
            fit_at_r(p, 0.5)

    def test_acquisition_span_roundoff_refusal_and_small_real_residual(self):
        rng=np.random.default_rng(45)
        cat=np.tile(np.arange(4),8)
        z=np.eye(4)[cat]
        h=z @ rng.normal(size=(4,17))
        q=rng.normal(size=(32,3))
        with self.assertRaisesRegex(ValueError,"Numerically zero residual H"):
            prepare_fit(h,q,cat)
        varied=h+1e-6*rng.normal(size=h.shape)
        p=prepare_fit(varied,q,cat)
        self.assertGreater(p["residual_h_frobenius_norm"],1000*p["residual_h_roundoff_bound"])
        self.assertGreater(p["scale"],0)

    def test_prior_raw_q_gate_and_exact_fp64_replay_payload(self):
        hb,ha,qb,qa=generated_profiles(self.rows,seed=121)
        groups={}
        for i,row in enumerate(self.rows):
            groups.setdefault((row["stl_type"],row["before_month"],row["after_month"]),[]).append(i)
        parts=[{"stratum":list(k),**contrast(qb[ix],qa[ix])} for k,ix in sorted(groups.items())]
        prior={"places":54,"endpoints":108,"strata":13,
               "results":{"Q":{"pooled":pool_by_place_count(parts),"strata":parts}}}
        gate=assert_prior_raw_q(self.rows,qb,qa,prior)
        self.assertEqual(gate["status"],"matched")
        self.assertEqual(len(gate["checks"]),3+13*5+2)
        bad=deepcopy(prior);bad["results"]["Q"]["strata"][0]["visit_a_squared_contrast"]+=0.01
        with self.assertRaisesRegex(ValueError,"Prior raw-Q"):
            assert_prior_raw_q(self.rows,qb,qa,bad)
        first=endpoint_means_npz(self.rows,hb,ha,qb,qa)
        self.assertEqual(first,endpoint_means_npz(self.rows,hb,ha,qb,qa))
        with np.load(io.BytesIO(first),allow_pickle=False) as saved:
            self.assertEqual(saved["pair_ids"].tolist(),[r["pair_id"] for r in self.rows])
            for key,want in (("h_before",hb),("h_after",ha),("q_before",qb),("q_after",qa)):
                self.assertEqual(saved[key].dtype,np.float64)
                np.testing.assert_array_equal(saved[key],want)

    def test_unsupported_fit_preserves_all_pairs_without_subset_ratio(self):
        hb=np.zeros((54,2048)); ha=hb.copy()
        qb=np.ones((54,64)); qa=qb.copy()
        result=evaluate(self.rows,hb,ha,qb,qa)
        self.assertEqual(result["status"],"unsupported")
        self.assertEqual(len(result["fit_records"]),265)
        self.assertEqual(len(result["unsupported_pairs"]),610)
        for curve in result["curves"]:
            self.assertIsNone(curve["pooled"])
            self.assertEqual(curve["pairs"],[])

    def test_full_generated_known_answer_closure(self):
        result = evaluate(self.rows, *generated_profiles(self.rows, seed=87))
        self.assertEqual((result["fits"], len(result["curves"])), (265, 5))
        self.assertEqual(len(result["fit_records"]), 265)
        self.assertEqual(result["unsupported_pairs"], [])
        for curve in result["curves"]:
            self.assertEqual(len(curve["pairs"]), 122)
            self.assertEqual(len(curve["strata"]), 13)
            self.assertEqual(curve["fit_summary"]["fits"], 53)
            self.assertAlmostEqual(curve["pooled"]["weight_mass"], 1.0)
            for p in curve["pairs"]:
                self.assertAlmostEqual(p["residual_C"], p["raw_C"]-p["raw_prediction_AB"]-p["prediction_raw_AB"]+p["prediction_C"], places=9)


if __name__ == "__main__":
    unittest.main()
