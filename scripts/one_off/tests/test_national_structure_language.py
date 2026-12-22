"""Known-answer checks for frozen capture-level caption evidence."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from national_structure_language import prepare_caption_bank, summarize_candidate


def fixture(directory):
    root = Path(directory)
    ids = np.arange(100, 120, dtype=np.int64)
    groups = 1000 + np.arange(20, dtype=np.int64)//2
    sources = np.arange(20, dtype=np.int64)%2
    rows, terms = [], []

    def add(i, model, words, *, eligible=True, track=0):
        uid = f'uid-{i}-{model}-{len(rows)}'
        rows.append(dict(capture_id=int(ids[i]), group_id=int(groups[i]),
            source_code=int(sources[i]), association_eligible=eligible,
            capture_track=track, image_uid=uid, model=model, lang='en',
            cache='', global_index=10_000+len(rows)))
        terms.append(dict(image_uid=uid, model=model, terms=words))

    # Discovery joint: five captioned captures; the sixth has no caption.
    for i in range(5): add(i, 'm1', ['forest', 'sky'] + (['rare'] if i == 0 else []))
    add(0, 'm2', ['forest'])
    add(1, 'm2', ['sky'])  # m2 did not say "forest" on this capture.
    for i in range(6, 12): add(i, 'm1', ['road', 'sky'] + (['forest'] if i == 6 else []))
    for i in range(12, 16): add(i, 'm1', ['forest', 'sky'] if i < 15 else ['sky'])
    for i in range(16, 20): add(i, 'm1', ['road', 'sky'])
    add(2, 'm1', ['sealed-secret'], track=3)
    add(3, 'm1', ['ineligible-secret'], eligible=False)

    temporary = root/'snapshot.parquet'
    pd.DataFrame(terms).to_parquet(temporary, index=False)
    sha = hashlib.sha256(temporary.read_bytes()).hexdigest()
    snapshot = root/f'{sha}.parquet'
    temporary.rename(snapshot)
    for row in rows: row['cache'] = str(snapshot)
    index = root/'caption_index.parquet'
    pd.DataFrame(rows).to_parquet(index, index=False)
    inventory = root/'inventory.json'
    inventory.write_text(json.dumps(dict(stores=[dict(snapshot=str(snapshot), sha256=sha)])))
    split = np.array([0]*12 + [1]*8, dtype=np.int8)
    joint = np.array([True]*6 + [False]*6 + [True]*4 + [False]*4)
    a_only = np.array([False]*6 + [True]*3 + [False]*7 + [True]*2 + [False]*2)
    b_only = np.array([False]*9 + [True]*3 + [False]*6 + [True]*2)
    return ids, groups, sources, index, inventory, split, joint, a_only, b_only


class CaptionBankTests(unittest.TestCase):
    def test_discovery_selection_check_counts_and_model_attribution(self):
        with tempfile.TemporaryDirectory() as directory:
            ids, groups, sources, index, inventory, split, joint, a_only, b_only = fixture(directory)
            bank = prepare_caption_bank(ids, Path(directory)/'cache', group_ids=groups,
                source_codes=sources, index_path=index, inventory_path=inventory)
            self.assertEqual(bank.presence.shape[0], len(ids))
            self.assertEqual(bank.captioned.sum(), 19)
            self.assertNotIn('sealed-secret', bank.terms)
            self.assertNotIn('ineligible-secret', bank.terms)
            result = summarize_candidate(bank, joint, a_only, b_only, split)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual([term['term'] for term in result['terms']], ['forest'])
            self.assertEqual(result['coverage']['discovery']['joint']['captioned_captures'], 5)
            self.assertEqual(result['coverage']['discovery']['joint']['captures'], 6)
            evidence = result['terms'][0]['support']
            self.assertEqual(evidence['discovery']['joint']['captures_with_term'], 5)
            self.assertEqual(evidence['discovery']['controls']['captures_with_term'], 1)
            self.assertEqual(evidence['check']['joint']['captures_with_term'], 3)
            self.assertEqual(evidence['check']['controls']['captures_with_term'], 0)
            by_model = {item['model']: item for item in evidence['discovery']['joint']['by_caption_model']}
            self.assertEqual(by_model['m1']['captures_with_term'], 5)
            self.assertEqual(by_model['m2']['captures_with_term'], 1)
            self.assertEqual(by_model['m2']['captioned_captures'], 2)
            self.assertEqual(evidence['discovery']['joint']['groups_with_term']['known_distinct_groups'], 3)
            self.assertIs(bank.presence_csc, bank.presence_csc)
            # A candidate summary must not materialize a bank-length term column.
            with (patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense CSR column')),
                  patch.object(sparse.csc_matrix, 'toarray', side_effect=AssertionError('dense CSC column'))):
                no_dense = summarize_candidate(bank, joint, a_only, b_only, split)
            self.assertEqual(no_dense['terms'][0]['support'], evidence)
            # Cache hit preserves the same aligned sparse evidence.
            again = prepare_caption_bank(ids, Path(directory)/'cache', group_ids=groups,
                source_codes=sources, index_path=index, inventory_path=inventory)
            self.assertEqual((bank.presence != again.presence).nnz, 0)
            self.assertEqual(bank.cache_path, again.cache_path)

    def test_ids_and_masks_reject_mismatch_or_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            ids, groups, sources, index, inventory, split, joint, a_only, b_only = fixture(directory)
            bank = prepare_caption_bank(ids, Path(directory)/'cache', group_ids=groups,
                source_codes=sources, index_path=index, inventory_path=inventory)
            by_id = summarize_candidate(bank, ids[joint], ids[a_only], ids[b_only], split)
            self.assertEqual(by_id['terms'][0]['term'], 'forest')
            without_controls = summarize_candidate(bank, ids[joint], [], [], split)
            self.assertEqual(without_controls['status'], 'insufficient_control_captioned')
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                summarize_candidate(bank, joint, joint, b_only, split)
            with self.assertRaisesRegex(ValueError, 'outside'):
                summarize_candidate(bank, [999999], ids[a_only], ids[b_only], split)


if __name__ == '__main__':
    unittest.main()
