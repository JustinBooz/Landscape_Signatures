"""Independent known-answer checks for exploratory national conjunctions."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from national_pattern_engine import (PatternEngine, canonical_conditions,
    conditional_expected, geographic_split, digest)


def fixture(directory, nan_check=False):
    rng = np.random.default_rng(63)
    count, dimensions = 800, 6
    ids = np.arange(1000, 1000 + count, dtype=np.int64)
    block = np.arange(count) // 20
    meta = pd.DataFrame(dict(capture_id=ids,
        capture_e=2480500. + (block % 10) * 10000,
        capture_n=1100500. + (block // 10) * 10000,
        group_id=ids + 9000, n_supported_views=1 + np.arange(count) % 4,
        source_code=np.arange(count) % 8,
        support_fraction=(32 + np.arange(count) % 33) / 64.,
        n_canonical_views=np.full(count, 4), canonical_cell_fraction=np.full(count, .5)))
    split, _, _, _ = geographic_split(meta.capture_e, meta.capture_n, meta.group_id)
    disc, check = np.flatnonzero(split == 0), np.flatnonzero(split == 1)
    meta.loc[check[:3], 'group_id'] = meta.loc[disc[:3], 'group_id'].to_numpy()
    meta.loc[check[3], 'group_id'] = -1
    x = rng.normal(size=(count, dimensions)).astype(np.float32)
    x[:, 1] += .6*x[:, 0]
    x[:, -1] = x[:, 0] + rng.normal(0, .02, count)
    if nan_check:
        x[check] = np.nan
    v = np.zeros((2112, dimensions)); v[:dimensions, :] = np.eye(dimensions)
    v[dimensions-1, dimensions-1] = 0.; v[2048, dimensions-1] = 1.
    app = SimpleNamespace(x=x, ids=ids, meta=meta, V=v, cache=Path(directory),
        provenance=dict(model='synthetic', profiles_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                        reference_sha256=digest(meta.to_dict('list'))))
    def capture(row):
        r = meta.iloc[row]
        return dict(capture_id=int(r.capture_id), group_id=int(r.group_id),
                    e=float(r.capture_e), n=float(r.capture_n), source_code=int(r.source_code),
                    supported_views=int(r.n_supported_views), support_fraction=float(r.support_fraction))
    app.capture = capture
    words = Path(directory) / 'words.json'; replication = Path(directory) / 'replication.json'
    words.parent.mkdir(parents=True, exist_ok=True)
    words.write_text(json.dumps(dict(meta=dict(model='synthetic'), axes={str(i): dict(variance_share=.1,
        high=dict(terms=[dict(term=f'measured-{i}', z=3.)], themes=[]), low=dict(terms=[], themes=[]))
        for i in range(dimensions)})))
    replication.write_text(json.dumps(dict(meta={}, axes={str(i): dict(high=dict(
        term_replicated=[True], cross_half_top_terms_replicated=.7)) for i in range(dimensions)})))
    return app, dict(words_path=words, replication_path=replication)


class PatternTests(unittest.TestCase):
    def test_geographic_blocks_and_group_exclusion(self):
        with tempfile.TemporaryDirectory() as p:
            app, _ = fixture(p)
            s, bi, _, info = geographic_split(app.meta.capture_e, app.meta.capture_n, app.meta.group_id)
            self.assertEqual(info['check_excluded_acquisition_rows'], 3)
            self.assertEqual(info['check_unknown_group_n'], 1)
            self.assertEqual(set(bi[s == 0]) & set(bi[s == 1]), set())
            g = app.meta.group_id.to_numpy()
            self.assertEqual(set(g[(s == 0) & (g >= 0)]) & set(g[(s == 1) & (g >= 0)]), set())
            order = np.arange(len(s))[::-1]
            sr, _, _, _ = geographic_split(app.meta.capture_e.to_numpy()[order],
                app.meta.capture_n.to_numpy()[order], g[order])
            np.testing.assert_array_equal(sr[::-1], s)

    def test_stratification_removes_simpson_nomination(self):
        # Stratum 0: A=90, B=90, joint=81; stratum 1: A=10, B=10, joint=1.
        a = np.zeros(200, bool); b = a.copy()
        a[:90] = True; a[100:110] = True
        b[:81] = True; b[90:99] = True; b[100] = True; b[110:119] = True
        strata = np.repeat([0, 1], 100)
        expected = conditional_expected([a, b], np.ones(200, bool), strata, 2)
        self.assertAlmostEqual(expected, 82.)
        self.assertEqual(int((a & b).sum()), 82)
        self.assertEqual(a.sum()*b.sum()/200, 50.) # pooled baseline would mislead
        self.assertEqual(conditional_expected([a,b], np.zeros(200,bool),strata,2), 0.)

    def test_catalog_is_lazy_and_configuration_orientation(self):
        with tempfile.TemporaryDirectory() as p:
            app, kwargs = fixture(p)
            engine = PatternEngine(app, **kwargs)
            c = engine.catalog()
            self.assertIsNone(engine.thresholds)
            self.assertFalse((engine.cache/'THRESHOLDS.json').exists())
            self.assertEqual(len(c['axes']), app.x.shape[1])
            self.assertEqual(c['axes'][-1]['configuration_loading_fraction'], 1.)
            self.assertEqual(c['axes'][0]['configuration_loading_fraction'], 0.)
            self.assertEqual(c['axes'][-1]['high']['terms'][0]['term'], 'measured-5')

    def test_suggestion_never_reads_check_scores_and_scans_last_axis(self):
        with tempfile.TemporaryDirectory() as p:
            app, kwargs = fixture(p, nan_check=True)
            engine = PatternEngine(app, **kwargs)
            r = engine.suggest(0, 'high', tail=.2, limit=100, min_count=1)
            self.assertEqual(r['axes_scanned'], app.x.shape[1] - 1)
            self.assertTrue(any(c['axis'] == 5 and c['pole'] == 'high' for c in r['candidates']))
            self.assertTrue(all(c['axis'] != 0 for c in r['candidates']))
            rows = np.flatnonzero(engine.discovery)
            np.testing.assert_allclose(engine.thresholds[1,0], np.quantile(app.x[rows], .1, axis=0))
            np.testing.assert_allclose(engine.thresholds[1,1], np.quantile(app.x[rows], .9, axis=0))
            for c in r['candidates']:
                a = app.x[rows,0] >= r['anchor']['threshold']
                b = app.x[rows,c['axis']] >= c['threshold'] if c['pole']=='high' else app.x[rows,c['axis']] <= c['threshold']
                self.assertEqual(c['joint_count'], int((a & b).sum()))
                expected = 0.
                for s in np.unique(engine.strata[rows]):
                    keep = engine.strata[rows] == s
                    expected += int(a[keep].sum()) * int(b[keep].sum()) / int(keep.sum())
                self.assertAlmostEqual(c['expected_count'], expected)
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                engine.analyze([dict(axis=0,pole='high'),dict(axis=5,pole='high')])

    def test_definition_precedes_check_and_three_condition_controls(self):
        with tempfile.TemporaryDirectory() as p:
            app, kwargs = fixture(p)
            engine = PatternEngine(app, **kwargs)
            original = engine._masks
            def audit(frozen):
                self.assertTrue(list((engine.cache/'definitions').glob('*.json')))
                return original(frozen)
            engine._masks = audit
            conditions=[dict(axis=0,pole='high'),dict(axis=1,pole='high'),dict(axis=2,pole='low')]
            result = engine.analyze(conditions, tail=.2)
            self.assertEqual(digest(result['definition']), result['definition_hash'])
            for role, examples in result['examples'].items():
                groups=[]
                for item in examples:
                    passes=item['condition_passes']
                    self.assertTrue(passes[2]) # common third condition in every card
                    if role.startswith('joint'): self.assertTrue(all(passes))
                    if role=='a_only': self.assertEqual(passes[:2],[True,False])
                    if role=='b_only': self.assertEqual(passes[:2],[False,True])
                    if item['group_id'] >= 0: groups.append(item['group_id'])
                self.assertEqual(len(groups),len(set(groups)))
            for split in ('discovery','check'):
                cells=[r for r in result['geographic_blocks'] if r['split']==split]
                self.assertEqual(sum(r['n'] for r in cells),result['splits'][split]['n'])
                self.assertEqual(sum(r['matched'] for r in cells),result['splits'][split]['joint_count'])
            again=engine.analyze(list(reversed(conditions)),tail=.2)
            self.assertEqual(result['definition_hash'],again['definition_hash'])
            self.assertEqual(result['examples'],again['examples'])
            self.assertTrue(again['timing']['cached'])
            self.assertEqual([s['tail'] for s in result['sensitivity']],[.05,.1,.2])

    def test_cached_threshold_and_result_corruption_refused(self):
        with tempfile.TemporaryDirectory() as p:
            app, kwargs=fixture(p);engine=PatternEngine(app,**kwargs)
            engine.suggest(0,'high',min_count=1)
            sp=next((engine.cache/'suggestions').glob('*.json'))
            data=json.loads(sp.read_text());data['total']+=1;sp.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'payload changed'):engine.suggest(0,'high',min_count=1)
            th=engine.cache/'THRESHOLDS.json';data=json.loads(th.read_text());data['thresholds'][0][0][0]+=1
            th.write_text(json.dumps(data))
            other=PatternEngine(app,**kwargs)
            with self.assertRaisesRegex(ValueError,'payload changed'):other.suggest(0,'high',min_count=1)

    def test_example_pages_preserve_prefix_and_allow_more_than_eight(self):
        with tempfile.TemporaryDirectory() as p:
            app,kwargs=fixture(p);engine=PatternEngine(app,**kwargs)
            result=engine.analyze([dict(axis=0,pole='high'),dict(axis=5,pole='high')],tail=.2)
            definition=result['definition']
            first=engine.example_page(definition,'joint_discovery',offset=0,limit=8)
            second=engine.example_page(definition,'joint_discovery',offset=8,limit=8)
            both=engine.example_page(definition,'joint_discovery',offset=0,limit=16)
            self.assertEqual(first['examples'],result['examples']['joint_discovery'])
            self.assertEqual(first['examples']+second['examples'],both['examples'])
            self.assertEqual(len(second['examples']),8)
            self.assertEqual(first['total_eligible'],result['splits']['discovery']['joint_count'])
            self.assertTrue(first['has_more'])
            self.assertEqual(first['next_offset'],8)
            self.assertEqual(len({e['capture_id'] for e in both['examples']}),16)
            bad=dict(definition,tail=.1)
            with self.assertRaisesRegex(ValueError,'does not match'):engine.example_page(bad,'joint_discovery')
            with self.assertRaises(ValueError):engine.example_page(definition,'secret')
            with self.assertRaises(ValueError):engine.example_page(definition,'joint_discovery',offset=1001)

    def test_immutable_definition_and_input_binding(self):
        with tempfile.TemporaryDirectory() as p:
            app,kwargs=fixture(p);engine=PatternEngine(app,**kwargs)
            conditions=[dict(axis=0,pole='low'),dict(axis=1,pole='high')]
            result=engine.analyze(conditions)
            path=engine.cache/'definitions'/(result['definition_hash']+'.json')
            data=json.loads(path.read_text());data['definition']['tail']=.2;path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Immutable'):engine.analyze(conditions)
            app.provenance['profiles_sha256']='changed-input'
            other=PatternEngine(app,**kwargs)
            self.assertNotEqual(engine.cache,other.cache)

    def test_invalid_definitions(self):
        for c in [[dict(axis=0,pole='high')],
                  [dict(axis=0,pole='high'),dict(axis=0,pole='low')],
                  [dict(axis=0,pole='high'),dict(axis=6,pole='low')],
                  [dict(axis=True,pole='high'),dict(axis=1,pole='low')]]:
            with self.assertRaises(ValueError):canonical_conditions(c,6)


if __name__=='__main__':unittest.main()
