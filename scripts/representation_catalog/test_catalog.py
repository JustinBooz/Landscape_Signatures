from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
from .catalog import Catalog, build_catalog, sha256, storage_check


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root/'store').mkdir()
        self.path = self.root/'index.sqlite'
        self.side = self.root/'store/a.sidecar.parquet'
        self.receipt = self.root/'store/a.receipt.json'
        self.rows = [dict(global_index=57,image_uid='uid57',embedding_file='a.pt',
                         row_index_in_file=45,array_row=0,source='google',sample_key='sample',
                         image_type='img1',status='ok')]
        self.write(self.rows)
        self.disk = patch('scripts.representation_catalog.catalog.storage_check',return_value={})
        self.disk.start()

    def tearDown(self):
        self.disk.stop(); self.tmp.cleanup()

    def write(self, rows, stem='a'):
        side = self.root/'store'/f'{stem}.sidecar.parquet'
        receipt = self.root/'store'/f'{stem}.receipt.json'
        pq.write_table(pa.Table.from_pylist(rows),side)
        receipt.write_text(json.dumps({'complete':True,'schema':'scene_graph_v2_20260928',
                                       'sidecar_sha256':sha256(side),'rows':len(rows)}))

    def add_shard(self, stem):
        self.write([dict(self.rows[0], global_index=58, image_uid='uid58',
                         embedding_file=stem+'.pt')], stem)

    def test_partial_resume_and_removed_or_replaced_shard(self):
        self.add_shard('b')
        partial = build_catalog(self.root, self.path, max_shards=1)
        self.assertEqual((partial['images'], partial['shards'], partial['source_sidecars']), (1, 1, 2))
        self.assertFalse(partial['complete_source_index'])
        self.assertTrue(build_catalog(self.root, self.path)['complete_source_index'])
        (self.root/'store/b.sidecar.parquet').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing source checkpoint b'):
            build_catalog(self.root, self.path)
        self.add_shard('c')
        with self.assertRaisesRegex(ValueError, 'Missing source checkpoint b'):
            build_catalog(self.root, self.path)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM shards').fetchone()[0], 2)

    def test_resume_checks_partial_and_per_shard_row_counts(self):
        self.add_shard('b')
        build_catalog(self.root, self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE images SET embedding_file='a.pt' WHERE global_index=58")
        for limit in (1, None):
            with self.assertRaisesRegex(ValueError, 'Indexed row count mismatch'):
                build_catalog(self.root, self.path, max_shards=limit)

    def test_incomplete_metadata_rejected_on_resume_and_read(self):
        build_catalog(self.root, self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM meta WHERE key='identity_namespace'")
        with self.assertRaisesRegex(ValueError, 'namespace'):
            build_catalog(self.root, self.path)
        with self.assertRaisesRegex(ValueError, 'namespace'):
            Catalog(self.path)
        self.path.unlink()

    def test_wrong_database_and_wrong_payload(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE unrelated (id INTEGER)")
        with self.assertRaisesRegex(ValueError, 'not a representation catalog'):
            build_catalog(self.root, self.path)
        self.path.unlink()
        build_catalog(self.root, self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE images SET image_uid='other'")
        with closing(Catalog(self.path)) as catalog:
            with self.assertRaisesRegex(ValueError, 'identity'):
                catalog.resolve(image_uid='other')

    def test_missing_volume(self):
        with patch.object(Path, 'exists', return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, 'accessible volume'):
                storage_check(self.path)

    def test_resume_and_identity_namespaces(self):
        a=build_catalog(self.root,self.path); b=build_catalog(self.root,self.path)
        self.assertEqual(a,b)
        c=Catalog(self.path)
        r=c.resolve(image_uid='uid57')
        self.assertEqual((r['global_index'],r['array_row'],r['row_index_in_file']),(57,0,45))
        self.assertEqual(r['stream_key'],'sample::img1')
        self.assertEqual(c.select(),[57])
        with self.assertRaises(KeyError): c.resolve(global_index=0)
        with self.assertRaises(ValueError): c.resolve(global_index=57,image_uid='uid57')
        for index in (True,57.9,-1):
            with self.assertRaises(ValueError): c.resolve(global_index=index)
        c.close()

    def test_changed_source_rejected_on_resume_and_read(self):
        build_catalog(self.root,self.path)
        r=dict(self.rows[0]);r['image_uid']='changed';self.write([r])
        with self.assertRaises(ValueError):build_catalog(self.root,self.path)
        c=Catalog(self.path)
        with self.assertRaises(ValueError):c.resolve(global_index=57)
        c.close()

    def test_bad_receipt_and_duplicate_identity(self):
        self.receipt.write_text(json.dumps({'complete':True,'schema':'scene_graph_v2_20260928',
                                           'sidecar_sha256':'0'*64,'rows':1}))
        with self.assertRaises(ValueError):build_catalog(self.root,self.path)
        other=dict(self.rows[0]);other['global_index']=58;other['array_row']=1
        self.write(self.rows+[other])
        with self.assertRaises(sqlite3.IntegrityError):build_catalog(self.root,self.path)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('select count(*) from images').fetchone()[0],0)


if __name__=='__main__':unittest.main()
