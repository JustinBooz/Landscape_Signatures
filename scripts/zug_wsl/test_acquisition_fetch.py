"""Offline regression checks for bounded fetches, resume and export snapshots."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock

import test_acquisition as fixture

A=fixture.A


class FetchOffline(unittest.TestCase):
    setUp=fixture.Offline.setUp
    tearDown=fixture.Offline.tearDown
    position=fixture.Offline.position

    def add(self,pid,status='candidate',e=2670500,n=1220500):
        self.app.add('commons',pid,*self.position(e,n),{'img_url':f'https://upload.wikimedia.org/{pid}.jpg'})
        self.app.db.execute('update candidates set status=? where provider_id=?',(status,pid))
        self.app.db.commit()

    def test_untouched_candidates_precede_failed_and_spread_across_cells(self):
        rows=[]
        for pid,status,e in [('failed','failed',1000),('one','candidate',1000),('two','candidate',1001),('other','candidate',2000),('old','downloaded',3000),('excluded','excluded',3000)]:
            rows.append(dict(provider='commons',provider_id=pid,status=status,e=e,n=1000))
        ordered=A.spatial_download_order(rows)
        self.assertEqual([r['status'] for r in ordered],['candidate']*3+['failed'])
        self.assertEqual(len({int(r['e']//500) for r in ordered[:2]}),2)
        self.assertEqual({r['provider_id'] for r in ordered},{'failed','one','two','other'})
        self.assertEqual(ordered,A.spatial_download_order(list(reversed(rows))))

    def test_bounded_fetch_does_not_scan_or_redownload_completed_bytes(self):
        self.args.include_held=True; self.args.limit=1
        ids=sorted(['id0','id1','id2'],key=lambda x:A.digest(('commons:'+x).encode()))
        failed,new,old=ids
        self.add(failed,'failed'); self.add(new); self.add(old,'downloaded')
        oldrow=self.app.db.execute('select * from candidates where provider_id=?',(old,)).fetchone()
        self.app.asset(oldrow,'original',b'already downloaded bytes','bin')
        asset=self.app.db.execute('select * from assets where provider_id=?',(old,)).fetchone()
        path=self.app.bulk/asset['path']
        before=path.stat().st_mtime_ns
        from PIL import Image
        buf=io.BytesIO(); Image.new('RGB',(32,32)).save(buf,format='JPEG')
        queries=[]; self.app.db.set_trace_callback(queries.append)
        with patch.object(self.app,'verify_assets',side_effect=AssertionError('Unexpected full archive scan')) as verify:
            with patch.object(self.app.session,'get',return_value=SimpleNamespace(content=buf.getvalue())) as remote:
                self.app.fetch('commons')
        self.assertFalse(verify.called)
        remote.assert_called_once_with(f'https://upload.wikimedia.org/{new}.jpg')
        self.assertEqual(path.read_bytes(),b'already downloaded bytes')
        self.assertEqual(path.stat().st_mtime_ns,before)
        statuses=dict(self.app.db.execute('select provider_id,status from candidates'))
        self.assertEqual(statuses,{old:'downloaded',new:'downloaded',failed:'failed'})
        metadata_reads=[q for q in queries if q.lower().startswith('select * from candidates')]
        self.assertEqual(len(metadata_reads),1)
        self.assertIn("provider_id='"+new+"'",metadata_reads[0])
        self.assertTrue(any(q.startswith('select provider,provider_id,e,n,status from candidates') for q in queries))

    def test_explicit_completed_verification_rejects_corruption_and_missing_manifest(self):
        self.args.include_held=True; self.args.verify_completed=True
        self.add('old','downloaded')
        with patch.object(self.app.session,'get',side_effect=AssertionError('No network needed')):
            with self.assertRaisesRegex(A.Stop,'no asset manifest'): self.app.fetch('commons')
            row=self.app.db.execute('select * from candidates').fetchone()
            self.app.asset(row,'original',b'good','bin')
            self.app.fetch('commons')
            asset=self.app.db.execute('select * from assets').fetchone()
            (self.app.bulk/asset['path']).write_bytes(b'corrupt')
            with self.assertRaisesRegex(A.Stop,'missing or corrupt'): self.app.fetch('commons')

    def test_snapshot_throttle_keeps_live_counts_and_forced_final_export(self):
        import pandas as pd
        self.add('one')
        with patch.object(A.time,'monotonic',return_value=1000): self.app.export()
        self.add('two')
        with patch.object(A.time,'monotonic',return_value=1020): self.app.export()
        self.assertEqual(len(pd.read_parquet(self.app.work/'candidates.parquet')),1)
        self.assertEqual(json.loads((self.app.work/'acquisition_counts.json').read_text())['rows'],2)
        with patch.object(A.time,'monotonic',return_value=1020): self.app.export(force=True)
        self.assertEqual(len(pd.read_parquet(self.app.work/'candidates.parquet')),2)
        self.add('three')
        with patch.object(A.time,'monotonic',return_value=1081): self.app.export()
        self.assertEqual(len(pd.read_parquet(self.app.work/'candidates.parquet')),3)

    def test_main_forces_final_snapshot_on_stop_and_success(self):
        for failure in (None,A.Stop('bounded limit')):
            fake=MagicMock(); fake.fetch.side_effect=failure
            with patch.object(A,'parse_args',return_value=SimpleNamespace(stage='fetch',providers='commons')):
                with patch.object(A,'Acquisition',return_value=fake):
                    if failure:
                        with self.assertRaises(SystemExit) as raised: A.main()
                        self.assertEqual(raised.exception.code,2)
                    else: A.main()
            fake.export.assert_called_once_with(force=True)


if __name__=='__main__': unittest.main()
