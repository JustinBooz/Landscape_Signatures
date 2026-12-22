import importlib.util
from pathlib import Path
import sqlite3
import unittest

spec = importlib.util.spec_from_file_location('zug_driver_state', Path(__file__).with_name('driver_state.py'))
state = importlib.util.module_from_spec(spec)
spec.loader.exec_module(state)


class CooldownScheduling(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.execute('create table state(key text primary key,value text)')
        # The legacy global value must never pause unrelated providers again.
        self.db.executemany('insert into state values(?,?)', [('not_before','99999'),
            ('not_before:commons','1600'), ('not_before:google','1300'), ('not_before:apple','900')])

    def test_one_provider_cannot_pause_another(self):
        self.assertEqual(state.cooldown_seconds(self.db,'commons',1000),600)
        self.assertEqual(state.cooldown_seconds(self.db,'mapillary',1000),0)
        self.assertEqual(state.cooldown_seconds(self.db,'apple',1000),0)

    def test_resume_at_first_provider_expiry(self):
        self.assertEqual(state.cooldown_seconds(self.db,current_time=1000),300)
        self.assertEqual(state.cooldown_seconds(self.db,current_time=1300),300)
        self.assertEqual(state.cooldown_seconds(self.db,current_time=1600),0)

    def test_fractional_wait_does_not_resume_early(self):
        self.assertEqual(state.cooldown_seconds(self.db,'google',1299.9),1)


if __name__ == '__main__':
    unittest.main()
