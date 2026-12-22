#!/usr/bin/env python3
"""Run a study scoring script in the dinotxt env (the env that extracted the corpus ViT-L patch stream, torch 2.11), so new
panoramas pass through the image tower exactly as the corpus did. That env lacks scikit-learn, which
evaluate_within_image_atom_validation imports at module level for roc_auc_score; the scoring scripts only use its atom_fields().
A stub sklearn.metrics that raises on use is installed instead of modifying any environment.
Usage: <dinotxt python> run_in_dinotxt_env_20261010.py <script.py> <args...>
"""
import runpy, sys, types


def _unavailable(*args, **kwargs):
    raise RuntimeError('scikit-learn is not installed in the dinotxt env; roc_auc_score is not used by the scoring path')


sk = types.ModuleType('sklearn'); metrics = types.ModuleType('sklearn.metrics'); metrics.roc_auc_score = _unavailable; sk.metrics = metrics
sys.modules.setdefault('sklearn', sk); sys.modules.setdefault('sklearn.metrics', metrics)
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')
