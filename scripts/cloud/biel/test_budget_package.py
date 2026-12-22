"""Small correctness checks; no cloud access or expensive model training."""
import json
from pathlib import Path
import tempfile
import unittest
import torch

from common import save_json, sha
from export_budget_checkpoint import export_best
from prepare_budget_run import recipe, safe_path
from run_budget_fit import package_check
from upload_budget_bundle import ssh_command
from checkpoint_backup import snapshot, verify_and_promote


class PackageChecks(unittest.TestCase):
    def test_snapshot_survives_atomic_writer_and_failed_copy_preserves_backup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'remote'; root.mkdir(); (root / 'fit').mkdir()
            (root / 'fit/latest.pt').write_bytes(b'old-good')
            snapshot(root)
            snap = root / 'backup_snapshot'
            (root / 'fit/tmp').write_bytes(b'new-checkpoint')
            (root / 'fit/tmp').replace(root / 'fit/latest.pt')
            self.assertEqual((snap / 'fit/latest.pt').read_bytes(), b'old-good')
            out = Path(d) / 'backup'; out.mkdir()
            # Replace the transfer copy, never mutate the hardlinked snapshot.
            import shutil
            incoming = Path(d) / 'incoming'; shutil.copytree(snap, incoming)
            verify_and_promote(incoming, out)
            shutil.copytree(snap, incoming)
            (incoming / 'fit/latest.pt').write_bytes(b'broken-transfer')
            with self.assertRaises(ValueError): verify_and_promote(incoming, out)
            self.assertEqual((out / 'current/fit/latest.pt').read_bytes(), b'old-good')
            shutil.copyfile(snap / 'fit/latest.pt', incoming / 'fit/latest.pt')
            verify_and_promote(incoming, out)
            self.assertEqual((out / 'current/fit/latest.pt').read_bytes(), b'old-good')

    def test_v3_recipe_corrects_content_not_stale_baseline(self):
        cfg = recipe({'arch': {'content_skip': True}, 'loss_weights': {'bands': 100}})
        self.assertEqual(cfg['recipe'], 'place_v3_20261012')
        self.assertEqual((cfg['d_content'], cfg['n_slots'], cfg['d_dec']), (64, 4, 256))
        self.assertNotIn('arch', cfg)
        self.assertEqual(cfg['loss_weights'], {})
        self.assertEqual(cfg['preserve_cells'], 2048)

    def test_no_unsafe_manifest_paths_or_host_command(self):
        for p in ('../outside', '/absolute', 'name\nother'):
            with self.assertRaises(ValueError): safe_path(p)
        with self.assertRaises(ValueError): ssh_command('host; exit', 22, Path('key'))
        self.assertEqual(ssh_command('31.2.3.4', 1234, Path('key'))[0], 'ssh')

    def test_package_change_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save_json(root / 'launch_plan.json', {'mode': 'place_v3'})
            save_json(root / 'package_manifest.json', {'files': {'launch_plan.json': {
                'bytes': (root / 'launch_plan.json').stat().st_size,
                'sha256': sha(root / 'launch_plan.json')}}})
            self.assertEqual(package_check(root)['mode'], 'place_v3')
            (root / 'launch_plan.json').write_text('{"mode":"broken!!"}')
            with self.assertRaises(ValueError): package_check(root)

    def test_budget_stop_exports_best_but_never_claims_convergence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoint = root / 'latest.pt'
            state = dict(cfg={'recipe': 'place_v3_20261012'}, mode='place_v3', grid=33,
                         vocab_atoms=[1, 2], binding='frozen', best_state={'w': torch.ones(2)},
                         best_epoch=1, best_loss=2., done=False, stopped_by='budget')
            torch.save(state, checkpoint)
            r = export_best(checkpoint, root)
            self.assertFalse(r['fit_complete'])
            self.assertEqual(r['human_validation'], 'not_run')
            self.assertEqual(r['status'], 'best_validation_selected_checkpoint_exported')
            exported = torch.load(root / 'best_model.pt', weights_only=False)
            self.assertTrue(torch.equal(exported['state']['w'], torch.ones(2)))
            self.assertEqual(exported['recipe'], 'place_v3_20261012')

    def test_before_first_validation_only_resume_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            torch.save(dict(cfg={}, mode='place_v3', grid=33, vocab_atoms=[], binding='frozen',
                            best_state=None, best_epoch=-1), root / 'latest.pt')
            r = export_best(root / 'latest.pt', root)
            self.assertEqual(r['status'], 'no_completed_validation_epoch')
            self.assertFalse((root / 'best_model.pt').exists())


if __name__ == '__main__':
    unittest.main()
