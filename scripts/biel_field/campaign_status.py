#!/usr/bin/env python
"""One-glance status of the Biel field campaign (heartbeat): per fit its epoch / phase / position, best epoch, epoch time and a remaining-time
estimate; the stage decision once written; card memory / utilisation. Reads progress files only."""
import json, subprocess, time
from pathlib import Path
C = Path('/home/jubooz/landscape_signatures/v2_data/biel_field_campaign_20261015')


def j(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None


def main():
    out = [f"heartbeat {time.strftime('%m-%d %H:%M')}"]
    for f in sorted((C / 'fits').glob('*')) if (C / 'fits').exists() else []:
        st, pr, cv, la = j(f / 'status.json'), j(f / 'progress.json'), j(f / 'curves.json') or [], j(f / 'launch.json') or {}
        cap = (la.get('cfg') or {}).get('epochs', 200); dev = bool((la.get('cfg') or {}).get('development_fold')); refit = (la.get('cfg') or {}).get('density_refit_epochs', 3)
        if st and st.get('status') == 'fit_complete':
            out.append(f"  {f.name}: DONE best epoch {st['best_epoch']} (val {st['best_val']:.3f}), {st['epochs_run']} epochs, {st['seconds'] / 3600:.1f} h"); continue
        if not pr: out.append(f"  {f.name}: starting"); continue
        ep_t = (cv[-1]['seconds'] - cv[-2]['seconds']) if len(cv) >= 2 else (cv[-1]['seconds'] if cv else None)
        pos = f"epoch {pr['epoch']} {pr['phase']} {pr['cursor'] * 100 // max(pr['total_rows'], 1)}%"
        best = f", best epoch {pr['best_epoch']}" + (f" (val {cv[pr['best_epoch']]['val']['objective']:.3f})" if cv and 0 <= pr['best_epoch'] < len(cv) else '')
        if ep_t and pr['phase'] != 'refit':
            frac = pr['cursor'] / max(pr['total_rows'], 1) * (0.85 if pr['phase'] == 'train' else 1.0) if pr['phase'] == 'train' else 0.85 + 0.15 * pr['cursor'] / max(pr['total_rows'], 1)
            if dev: rem = (cap - pr['epoch'] - frac) * ep_t + refit * 0.8 * ep_t; eta = f", ~{rem / 3600:.1f} h left (12-epoch cap + refit)"
            else: patience_left = 8 - (pr['epoch'] - pr['best_epoch'] - 1) if pr['best_epoch'] >= 0 else 8; eta = f", epoch {ep_t / 60:.0f} min; stop rule: at least {max(patience_left, 0)} more epochs unless val improves"
        elif pr['phase'] == 'refit': eta = ', density refit'
        else: eta = ''
        out.append(f"  {f.name}: {pos}{best}{eta}")
    d = j(C / 'decisions' / 'stage_A.json')
    if d: out.append(f"  stage A decision: {d['decision']} ({d['reason'][:90]})")
    try:
        g = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.used,utilization.gpu', '--format=csv,noheader'], text=True).strip().splitlines()
        out.append('  cards: ' + ' | '.join(x.replace('NVIDIA GeForce ', '') for x in g))
    except Exception: pass
    try: out.append('  campaign: ' + [l for l in (C / 'logs' / 'campaign.log').read_text().splitlines() if l.startswith('[campaign')][-1][10:])
    except Exception: pass
    print('\n'.join(out), flush=True)


if __name__ == '__main__': main()
