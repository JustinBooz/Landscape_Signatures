"""Reject accidental reuse of old graph bindings after an explicit union build."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from bodily_network_domain import validate_graph_manifest

class GraphGenerationBindingTests(unittest.TestCase):
    def test_new_generation_needs_exact_complete_binding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root/'manifest.json'
            p.write_text(json.dumps({'status':'complete','segments':24_851_295}))
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            with self.assertRaises(RuntimeError): validate_graph_manifest(root)
            self.assertEqual(validate_graph_manifest(root,digest)['segments'],24_851_295)
            p.write_text(json.dumps({'status':'complete','segments':24_851_296}))
            with self.assertRaises(RuntimeError): validate_graph_manifest(root,digest)
            p.write_text(json.dumps({'status':'building','segments':24_851_295}))
            with self.assertRaises(RuntimeError):
                validate_graph_manifest(root,hashlib.sha256(p.read_bytes()).hexdigest())

if __name__ == '__main__': unittest.main()
