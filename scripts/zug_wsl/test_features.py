"""Offline checks of the rolling feature store: eligibility, reuse, append-only registry, sharding, resume."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

import features as F


def candidates():
    return pd.DataFrame([
        dict(provider="mapillary", provider_id="m1", status="downloaded", held=0, is_pano=0, e=2680100., n=1220100.),
        dict(provider="mapillary", provider_id="m2", status="downloaded", held=0, is_pano=0, e=2680200., n=1220100.),  # missing asset
        dict(provider="apple", provider_id="a1_7", status="downloaded", held=0, is_pano=1, e=2680300., n=1220100.),   # 3 faces only
        dict(provider="apple", provider_id="a2_7", status="downloaded", held=0, is_pano=1, e=2680400., n=1220100.),   # held nationally by base id
        dict(provider="flickr", provider_id="f1", status="downloaded", held=0, is_pano=0, e=2680500., n=1220100.),
        dict(provider="google", provider_id="g1", status="downloaded", held=0, is_pano=1, e=2680600., n=1220100.),
        dict(provider="mapillary", provider_id="m3", status="candidate", held=0, is_pano=0, e=2680700., n=1220100.),  # not downloaded
        dict(provider="mapillary", provider_id="m4", status="downloaded", held=1, is_pano=0, e=2680800., n=1220100.),  # held flag
        dict(provider="commons", provider_id="c1", status="downloaded", held=0, is_pano=0, e=2680900., n=1220100.),   # unsupported provider
    ])


def assets():
    rows = [("mapillary", "m1", "native_2048"), ("apple", "a1_7", "face0"), ("apple", "a1_7", "face1"), ("apple", "a1_7", "face2"),
            ("apple", "a2_7", "face0"), ("apple", "a2_7", "face1"), ("apple", "a2_7", "face2"), ("apple", "a2_7", "face3"),
            ("flickr", "f1", "original"), ("google", "g1", "equirect_zoom3")]
    return pd.DataFrame([dict(provider=p, provider_id=i, part=q, path=f"{p}/{i}/{q}", sha256="0" * 64, bytes=1) for p, i, q in rows])


class Eligibility(unittest.TestCase):
    def test_eligibility_excludes_held_undownloaded_catalogue_and_missing_assets(self):
        good, refused = F.eligible(candidates(), assets(), lambda p, i: p == "apple" and i == "a2_7")
        self.assertEqual(sorted(good.provider_id), ["f1", "g1", "m1"])
        reasons = dict(zip(refused.provider_id, refused.reason))
        self.assertEqual(reasons, {"m2": "incomplete_asset_parts", "a1_7": "incomplete_asset_parts", "a2_7": "national_identity_catalogue"})

    def test_shards_partition_views(self):
        keys = [f"view{i}" for i in range(500)]
        shards = [F.shard_of(k, 4) for k in keys]
        self.assertEqual(set(shards), {0, 1, 2, 3})
        self.assertEqual(shards, [F.shard_of(k, 4) for k in keys])
        self.assertEqual(sum(1 for s in shards if s == 0) + sum(1 for s in shards if s != 0), 500)
        self.assertTrue(max(np.bincount(shards)) < 200)


class Views(unittest.TestCase):
    def test_flickr_native_view_is_one_unchanged_file(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "original.jpg"
            Image.fromarray(np.full((48, 64, 3), 90, np.uint8)).save(p, format="JPEG")
            a = dict(path=str(p), sha256=F.sha(p), bytes=p.stat().st_size)
            row = SimpleNamespace(provider="flickr", provider_id="f1", is_pano=0, e=1., n=2., captured_at=None, sequence_id=None)
            views = F.make_views(row, {"original": a}, {}, Path(tmp) / "crops", None)
            self.assertEqual(len(views), 1)
            self.assertEqual(views[0]["input_sha256"], a["sha256"])
            self.assertEqual(F.sha(p), a["sha256"])
            record = F.view_record(row, views[0], "snap")
            self.assertEqual(record["source_family"], "flickr_ugc")
            self.assertTrue(record["ground_level_unverified"])
            self.assertEqual(record["view_key"], F.digest(["flickr", "f1", "native"]))

    def test_mapillary_spherical_conflict_is_refused(self):
        row = SimpleNamespace(provider="mapillary", provider_id="m1", is_pano=0)
        with self.assertRaisesRegex(ValueError, "spherical"):
            F.make_views(row, {}, {"exact_image_metadata": {"camera_type": "spherical"}}, Path("/nonexistent"), None)


class Registry(unittest.TestCase):
    def test_store_is_append_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "views.parquet"
            first = [dict(view_key="k1", capture_key="c1", provider="mapillary", provider_id="1", view="native",
                          input_path="/x", input_sha256="s", e=1., n=2., snapshot_id="a", added_utc="t")]
            old = F.append_rows(path, pd.DataFrame(columns=F.VIEW_COLUMNS), first, F.VIEW_COLUMNS)
            before = pd.read_parquet(path)
            second = [dict(view_key="k2", capture_key="c2", provider="apple", provider_id="2_1", view="face0_fov_capped",
                           input_path="/y", input_sha256="t", e=3., n=4., snapshot_id="b", added_utc="u")]
            F.append_rows(path, old, second, F.VIEW_COLUMNS)
            after = pd.read_parquet(path)
            self.assertEqual(len(after), 2)
            self.assertTrue(after.iloc[:1].astype(str).equals(before.astype(str)))
            self.assertEqual(after.view_key.tolist(), ["k1", "k2"])
            with self.assertRaisesRegex(ValueError, "existing rows"):
                F.append_rows(path, old.assign(view_key=["changed"]), second, F.VIEW_COLUMNS)

    def test_development_captures_are_reused_byte_identically(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            cohort = work / "new_images" / "development009"
            (cohort / "national" / "vk").mkdir(parents=True)
            (cohort / "native7b" / "vk").mkdir(parents=True)
            crop = cohort / "crop.jpg"
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(crop, format="JPEG")
            score = np.arange(2112, dtype=np.float64)
            vector = (np.ones(4096, np.float32) / 64.)
            (cohort / "national" / "vk" / "result.json").write_text(json.dumps(dict(
                input_sha256=F.sha(crop), model=F.MODEL, status="complete", n_usable=5, scores=score.tolist())))
            (cohort / "native7b" / "vk" / "native7b.json").write_text(json.dumps(dict(input_sha256=F.sha(crop), vector=vector.tolist())))
            F.write(cohort / "PREPARED.json", dict(complete=True, views=[dict(
                capture_key="mapillary:77", view_key="vk", view="native", input_path=str(crop), input_sha256=F.sha(crop),
                e=1., n=2., captured_at="2024-01-01", sequence_id="s")]))
            store = work / "features"
            store.mkdir()
            (work / "candidates.parquet").write_bytes(b"")
            empty_c = pd.DataFrame(columns=["provider", "provider_id", "status", "held", "is_pano", "e", "n"])
            empty_a = pd.DataFrame(columns=["provider", "provider_id", "part", "path", "sha256", "bytes"])
            with patch.object(F, "read_snapshot", return_value=(empty_c, empty_a, dict(snapshot_id="snap", candidates_sha256="x", assets_sha256="y"))), \
                 patch.object(F, "held_lookup_factory", return_value=(lambda p, i: False, "held")), \
                 patch.object(F.importlib.metadata, "version", return_value="0"):
                receipt = F.prepare(SimpleNamespace(store=store, work=work, bulk=work, limit=0, retry_refused=False))
            self.assertEqual(receipt["counts"]["reused_development_views"], 1)
            views = pd.read_parquet(store / "views.parquet")
            self.assertEqual(views.reused_from.tolist(), ["development009"])
            self.assertEqual(views.national_dir.tolist(), [str(cohort / "national" / "vk")])
            ledger = F.ledger(SimpleNamespace(store=store, card=None, threads=4, strict=True))
            self.assertTrue(ledger["complete"])
            self.assertTrue(np.array_equal(np.load(store / "national_scores.npy")[0], score))
            self.assertTrue(np.array_equal(np.load(store / "native7b_scores.npy")[0], vector))
            self.assertEqual(ledger["reused_development_views"], 1)
            # a second prepare with the same inputs adds nothing
            with patch.object(F, "read_snapshot", return_value=(empty_c, empty_a, dict(snapshot_id="snap", candidates_sha256="x", assets_sha256="y"))), \
                 patch.object(F, "held_lookup_factory", return_value=(lambda p, i: False, "held")), \
                 patch.object(F.importlib.metadata, "version", return_value="0"):
                again = F.prepare(SimpleNamespace(store=store, work=work, bulk=work, limit=0, retry_refused=False))
            self.assertEqual(again["counts"]["new_views"], 0)
            self.assertEqual(len(pd.read_parquet(store / "views.parquet")), 1)

    def test_ledger_reports_pending_and_strict_refuses(self):
        with TemporaryDirectory() as tmp:
            store = Path(tmp)
            crop = store / "c.jpg"
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(crop, format="JPEG")
            rows = [dict(view_key="k1", capture_key="c1", provider="mapillary", provider_id="1", view="native", input_path=str(crop),
                         input_sha256=F.sha(crop), e=1., n=2., national_dir=str(store / "n" / "k1"), native_dir=str(store / "v" / "k1"),
                         snapshot_id="s", added_utc="t")]
            F.append_rows(store / "views.parquet", pd.DataFrame(columns=F.VIEW_COLUMNS), rows, F.VIEW_COLUMNS)
            receipt = F.ledger(SimpleNamespace(store=store, card=None, threads=4, strict=False))
            self.assertFalse(receipt["complete"])
            self.assertEqual(receipt["pending"], {"pending_both": 1})
            self.assertFalse((store / "views_complete.parquet").exists())
            with self.assertRaisesRegex(ValueError, "lack an encoder receipt"):
                F.ledger(SimpleNamespace(store=store, card=None, threads=4, strict=True))


class BatchedReceipts(unittest.TestCase):
    def binding(self):
        return dict(source_sha256={"native7b_query.py": "q", "native7b_worker.py": "w", "gpu_admission.py": "g"},
                    weights_identity=dict(path="p", size=1, mtime_ns=2), card_uuid="GPU-X")

    def doc(self, vector):
        import hashlib
        v = np.asarray(vector, np.float32)
        return dict(schema=F.BATCH_SCHEMA, contract=F.NB.CONTRACT, dim=4096, vector=v.tolist(),
                    vector_sha256=hashlib.sha256(v.tobytes()).hexdigest(), input_sha256="in", query_code_sha256="q",
                    weights_identity=dict(path="p", size=1, mtime_ns=2), admission=dict(uuid="GPU-X"), device="cuda")

    def test_batched_receipt_validation_binds_code_weights_card_and_bytes(self):
        with TemporaryDirectory() as tmp:
            row = SimpleNamespace(native_dir=tmp, input_sha256="in")
            good = self.doc(np.ones(4096) / 64.)
            Path(tmp, "native7b.json").write_text(json.dumps(good))
            self.assertIsNotNone(F.batched_receipt_valid(row, self.binding()))
            self.assertIsNotNone(F.any_native_receipt(row, self.binding()))
            for change in (dict(query_code_sha256="other"), dict(weights_identity=dict(path="p", size=9, mtime_ns=2)),
                           dict(admission=dict(uuid="GPU-Y")), dict(input_sha256="x"), dict(device="cpu"), dict(schema="other")):
                Path(tmp, "native7b.json").write_text(json.dumps(dict(good, **change)))
                self.assertIsNone(F.batched_receipt_valid(row, self.binding()), change)
            bad = self.doc(np.ones(4096))          # not unit norm
            Path(tmp, "native7b.json").write_text(json.dumps(bad))
            self.assertIsNone(F.batched_receipt_valid(row, self.binding()))
            tampered = dict(good, vector=(np.ones(4096) / 64.).tolist()[:-1] + [0.5])
            Path(tmp, "native7b.json").write_text(json.dumps(tampered))
            self.assertIsNone(F.batched_receipt_valid(row, self.binding()))


class Resume(unittest.TestCase):
    def test_national_skips_valid_receipts_and_refuses_changed_bytes(self):
        with TemporaryDirectory() as tmp:
            store = Path(tmp)
            crop = store / "c.jpg"
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(crop, format="JPEG")
            good = dict(view_key="k1", capture_key="c1", provider="mapillary", provider_id="1", view="native", input_path=str(crop),
                        input_sha256=F.sha(crop), e=1., n=2., national_dir=str(store / "n" / "k1"), native_dir=str(store / "v" / "k1"),
                        snapshot_id="s", added_utc="t")
            (store / "n" / "k1").mkdir(parents=True)
            (store / "n" / "k1" / "result.json").write_text(json.dumps(dict(input_sha256=F.sha(crop), model=F.MODEL, status="complete", n_usable=1, scores=[0.] * 2112)))
            F.append_rows(store / "views.parquet", pd.DataFrame(columns=F.VIEW_COLUMNS), [good], F.VIEW_COLUMNS)
            calls = []
            fake = SimpleNamespace(MODEL=F.MODEL, COMPATIBILITY=dict(status="x"), encode=lambda p, d: calls.append(p) or dict(input_sha256=F.sha(crop), status="complete", n_usable=1))
            with patch.dict("sys.modules", {"unseen": fake}):
                receipt = F.national(SimpleNamespace(store=store, shard="0/1", limit=0))
            self.assertEqual(receipt["skipped_valid"], 1)
            self.assertEqual(calls, [])
            # a receipt for different bytes is not valid: the view is re-encoded
            (store / "n" / "k1" / "result.json").write_text(json.dumps(dict(input_sha256="other", model=F.MODEL, status="complete", n_usable=1, scores=[0.] * 2112)))
            with patch.dict("sys.modules", {"unseen": fake}):
                receipt = F.national(SimpleNamespace(store=store, shard="0/1", limit=0))
            self.assertEqual(receipt["encoded"], 1)
            self.assertEqual(calls, [str(crop)])
            # changed source bytes stop the shard
            crop.write_bytes(b"different")
            with patch.dict("sys.modules", {"unseen": fake}), self.assertRaisesRegex(ValueError, "Prepared image changed"):
                F.national(SimpleNamespace(store=store, shard="0/1", limit=0))

    def test_label_blind(self):
        import geopandas
        with patch.object(geopandas, "read_file", side_effect=AssertionError("WSL file read during feature production")):
            good, refused = F.eligible(candidates(), assets(), lambda p, i: False)
            self.assertEqual(sorted(good.provider_id), ["a2_7", "f1", "g1", "m1"])


if __name__ == "__main__":
    unittest.main()
