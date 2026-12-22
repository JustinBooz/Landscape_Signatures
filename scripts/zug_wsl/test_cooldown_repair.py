"""Regression for Nov2 Commons429 incorrectly deferring every provider."""
import json
import unittest
from unittest.mock import patch
from test_acquisition import A, Offline, Response

class ThrottledResponse(Response):
    def __init__(self):
        super().__init__();self.status_code=429;self.headers['Retry-After']='600'

class CooldownRepair(unittest.TestCase):
    setUp=Offline.setUp
    tearDown=Offline.tearDown
    def test_one_provider_429_does_not_block_other_and_cache_still_replays(self):
        session=self.app.session;session.provider='commons'
        with patch.object(A.time,'time',return_value=1000),patch.object(A.time,'sleep'),patch.object(session.client,'get',side_effect=[Response(),ThrottledResponse(),Response()]) as remote:
            cached=session.get('https://example.test/cached').content
            with self.assertRaises(A.Deferred):session.get('https://example.test/throttled')
            self.assertEqual(float(self.app.db.execute("select value from state where key='not_before:commons'").fetchone()[0]),1600)
            session.provider='mapillary'
            self.assertEqual(session.get('https://example.test/unrelated').status_code,200)
            session.provider='commons'
            self.assertEqual(session.get('https://example.test/cached').content,cached)
            with self.assertRaises(A.Deferred):session.get('https://example.test/new')
            self.assertEqual(remote.call_count,3)
        self.assertEqual(self.app.db.execute('select count(*) from cooldown_events').fetchone()[0],1)
        self.assertEqual(session.budget_attempts,3)
    def test_expired_legacy_global_is_audit_only(self):
        self.app.db.execute("insert into state values('not_before','100')");self.app.db.commit()
        with patch.object(A.time,'time',return_value=1000): session=A.Session(self.app.db,self.app.bulk,self.args)
        audit=json.loads(self.app.db.execute("select value from state where key='legacy_cooldown_migration'").fetchone()[0])
        self.assertTrue(audit['expired_at_migration']);self.assertEqual(audit['action'],'expired_retained_audit_only')
        self.assertEqual(self.app.db.execute("select value from state where key='not_before'").fetchone()[0],'100')
        self.assertEqual(self.app.db.execute("select count(*) from state where key like 'not_before:%'").fetchone()[0],0)
    def test_active_legacy_global_migrates_only_own_provider(self):
        self.app.db.execute("insert into state values('not_before','1600')")
        self.app.db.execute("insert into requests(key,attempt,url,status,charged_bytes,created,provider) values('legacy',1,'https://example.test/',429,20,'2026-11-02T22:49:46','commons')");self.app.db.commit()
        with patch.object(A.time,'time',return_value=1000): A.Session(self.app.db,self.app.bulk,self.args)
        rows=self.app.db.execute("select key,value from state where key like 'not_before:%'").fetchall()
        self.assertEqual([r['key'] for r in rows],['not_before:commons']);self.assertEqual(float(rows[0]['value']),1600)
    def test_deferred_exit75_and_hardstop_exit2(self):
        self.args.stage='fetch';self.args.providers='commons'
        for error,code in [(A.Deferred('provider cooldown'),75),(A.Stop('Persistent request/byte ceiling reached'),2)]:
            with patch.object(A,'parse_args',return_value=self.args),patch.object(A,'Acquisition',return_value=self.app),patch.object(self.app,'fetch',side_effect=error),patch.object(self.app,'export'):
                with self.assertRaises(SystemExit) as raised:A.main()
                self.assertEqual(raised.exception.code,code)

if __name__=='__main__': unittest.main()
