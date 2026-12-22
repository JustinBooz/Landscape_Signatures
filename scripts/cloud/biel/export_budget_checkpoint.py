"""Export the best completed validation checkpoint; budget stop is not convergence."""
import argparse
import json
from pathlib import Path
import os

from common import save_json, sha


def export_best(checkpoint, out):
    import torch
    checkpoint, out = Path(checkpoint), Path(out)
    # Call after the trainer has exited, or use a stable hardlink snapshot.
    s = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for k in ('cfg', 'mode', 'grid', 'vocab_atoms', 'binding'):
        if k not in s:
            raise ValueError('checkpoint lacks export metadata: ' + k)
    if s.get('best_state') is None or s.get('best_epoch', -1) < 0:
        rec = dict(status='no_completed_validation_epoch', checkpoint_sha256=sha(checkpoint),
                   resumable=True, empirical_validation='not_run', human_validation='not_run')
        save_json(out / 'export.json', rec)
        return rec
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'best_model.pt'
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(dict(state=s['best_state'], cfg=s['cfg'], mode=s['mode'], grid=s['grid'],
                    recipe=s['cfg'].get('recipe'),
                    vocab_atoms=s['vocab_atoms'], binding=s['binding'],
                    best_epoch=s['best_epoch'], completed=s.get('done', False),
                    stopped_by=s.get('stopped_by'), empirical_validation='not_run', human_validation='not_run'), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    rec = dict(status='best_validation_selected_checkpoint_exported', model_sha256=sha(target),
               checkpoint_sha256=sha(checkpoint), best_epoch=s['best_epoch'], best_val=s['best_loss'],
               fit_complete=bool(s.get('done', False)), stopped_by=s.get('stopped_by'),
               empirical_validation='not_run', human_validation='not_run')
    save_json(out / 'export.json', rec)
    return rec


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(export_best(a.checkpoint, a.out)))
