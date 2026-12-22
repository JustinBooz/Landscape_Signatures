"""Side-by-side of the grid-free measures from finished arm runs on identical rows (contract §5 'common yardsticks'):
matched-exposure margins (full minus prior / geometry-only / content-scrambled / reassignment controls), image-code depth
margins, perturbation sensitivities, withheld-relation probes, pattern reproduction / dependence / stability — read from each
arm's main receipts — plus the common-target probe (eval2.common_targets) when its JSON is given. Per-grid head scores are
listed per arm and marked 'per-grid, not contrasted'. Writes JSON + a markdown table.
Usage: python -m eval2.arm_contrast --arm A=<run dir> --arm B=<run dir> [--common <common_targets.json>] --out <prefix>
"""
import argparse, json
from pathlib import Path


def margins(rdir):
    R = json.load(open(rdir / 'paired_differences_refit.json')) if (rdir / 'paired_differences_refit.json').exists() else {}; P = json.load(open(rdir / 'paired_differences.json')) if (rdir / 'paired_differences.json').exists() else {}; full = json.load(open(rdir / 'full.json')); pat = json.load(open(rdir / 'patterns.json')) if (rdir / 'patterns.json').exists() else None; S = json.load(open(rdir / 'summary.json')); refit_full = json.load(open(rdir / 'full_refit.json'))
    NA = dict(estimate=float('nan'), ci95=[float('nan'), float('nan')])   # a run without that control condition (S1 trains the full condition only)
    def mr(c): d = (R.get(c) or {}).get('depth_deviation_r2_heads_full_minus'); return dict(estimate=d['estimate'], ci95=d['ci95']) if d else NA
    def mc(c): d = (P.get(c) or {}).get('depth_deviation_r2_code_full_minus'); return dict(estimate=d['estimate'], ci95=d['ci95']) if d else NA
    out = dict(rows=S['rows'], grid_head_scores_per_grid_not_contrasted=dict(full_refit_withheld_depth=refit_full['depth']['deviation_r2']['estimate'], full_withheld_position_acc=refit_full['pos_acc']),
               refit_margin=dict(prior=mr('content_nuisance'), geometry_only=mr('geometry_only'), content_scrambled=mr('scrambled_train'), relations_reassigned=mr('relations_reassigned'), attention_reassigned=mr('attention_reassigned')),
               code_margin=dict(prior=mc('content_nuisance'), geometry_only=mc('geometry_only'), content_scrambled=mc('scrambled_train')),
               image_code_depth_full=full['depth']['image_code']['deviation_r2']['estimate'],
               sensitivity=dict(arrangement=full['perturbation']['arrangement_reassignment'], content=full['perturbation']['content_replacement'], geometry=full['perturbation']['geometry_replacement']),
               relations_full={k: v['balanced_accuracy'] for k, v in full['relations'].items()},
               patterns=dict(fvu_val=pat['fvu']['inner_val'], fvu_test=pat['fvu']['outer_test'], depend_on_both=pat['content_arrangement']['share_depend_on_both'], arrangement_only=pat['content_arrangement']['share_arrangement_only'], content_only=pat['content_arrangement']['share_content_only'], stability=pat['stability']['matched_cosine'], stability_null_max=pat['stability']['null_max'], within_seq=pat['repeated_frames']['within_sequence_cosine'], across_seq=pat['repeated_frames']['across_sequence_same_block_cosine']) if pat else None)
    return out


def cross_arm_paired(runs, seed=20260930):
    """Paired block bootstraps of arm minus reference on the shared test rows, from the saved per-image sensitivities and the
    per-pair relation predictions of the full model (grid-free measures)."""
    import sys, numpy as np, pandas as pd
    sys.path.insert(0, str(Path(__file__).parents[1])); from eval2 import boot as BT
    names = list(runs); ref = names[0]; data = {}
    for nm in names:
        rdir = Path(runs[nm]) / 'main'; z = np.load(rdir / 'predictions' / 'full.npz'); pdf = pd.read_parquet(rdir / 'partition.parquet'); part = pdf.set_index('global_index'); pos = {int(g): i for i, g in enumerate(pdf.global_index.to_numpy())}   # population order of this run
        gi = z['global_index']; rows_pop = np.array([pos[int(g)] for g in gi]); pop_gi = pdf.global_index.to_numpy()   # relation pair records carry POPULATION row indices (image = index into the population), mapped to global indices through pop_gi
        data[nm] = dict(gi=gi, pop_gi=pop_gi, blocks=part.loc[gi].block.to_numpy(), sens={k: z[k] for k in ('arrangement_reassignment', 'content_replacement', 'geometry_replacement')}, rel_img={r: np.load(rdir / 'predictions' / f'full_relation_{r}_per_image.npy')[rows_pop] for r in ('depth', 'occlusion', 'touch')}, rel={r: (np.load(rdir / 'predictions' / f'full_relation_{r}_pairs.npz') if (rdir / 'predictions' / f'full_relation_{r}_pairs.npz').exists() else None) for r in ('depth', 'occlusion', 'touch')})   # per-image arrays are in population order; re-indexed to the test order
    shared = sorted(set.intersection(*[set(int(g) for g in data[nm]['gi']) for nm in names])); out = dict(shared_test_rows=len(shared), per_arm_minus_reference={})
    for ref, nm in [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]:   # every ordered pair, later minus earlier
        pa = {int(g): i for i, g in enumerate(data[ref]['gi'])}; pb = {int(g): i for i, g in enumerate(data[nm]['gi'])}; ia = np.array([pa[g] for g in shared]); ib = np.array([pb[g] for g in shared]); blocks = data[ref]['blocks'][ia]; d = {}; te_set = set(shared); blk_of = dict(zip(shared, blocks))
        for k in data[ref]['sens']: d[f'sensitivity_{k}'] = BT.paired_difference(data[nm]['sens'][k][ib], data[ref]['sens'][k][ia], blocks, seed=seed)
        for r in ('depth', 'occlusion', 'touch'):
            d[f'relation_{r}_per_image_correctness'] = BT.paired_difference(data[nm]['rel_img'][r][ib], data[ref]['rel_img'][r][ia], blocks, seed=seed)   # secondary: per-image mean correctness
            # primary (directive 2026-10-01 item 4): identical eligible records (image, a, b) with the same label in both arms
            A = data[ref]['rel'].get(r); B = data[nm]['rel'].get(r)
            if A is None or B is None or 'pair' not in A.files or 'pair' not in B.files or (A['pair'] < 0).all(): d[f'relation_{r}_identical_records'] = dict(note='pair identities absent in one arm; run --relations-only first'); continue
            ka = {(int(data[ref]['pop_gi'][i]), int(k)): (int(l), int(pr)) for i, k, l, pr in zip(A['image'], A['pair'], A['label'], A['pred'])}; kb = {(int(data[nm]['pop_gi'][i]), int(k)): (int(l), int(pr)) for i, k, l, pr in zip(B['image'], B['pair'], B['label'], B['pred'])}
            keys = [k_ for k_ in ka if k_ in kb and ka[k_][0] == kb[k_][0] and k_[0] in te_set]; lab = np.array([ka[k_][0] for k_ in keys]); pa_ = np.array([ka[k_][1] for k_ in keys]); pb_ = np.array([kb[k_][1] for k_ in keys]); grp = np.array([blk_of[k_[0]] for k_ in keys])
            from sklearn.metrics import balanced_accuracy_score
            d[f'relation_{r}_identical_records'] = dict(n_records=int(len(keys)), n_records_ref_only=int(sum(1 for k_ in ka if k_[0] in te_set) - len(keys)), n_records_arm_only=int(sum(1 for k_ in kb if k_[0] in te_set) - len(keys)),
                ref=dict(balanced_accuracy=float(balanced_accuracy_score(lab, pa_)), accuracy=float((pa_ == lab).mean())), arm=dict(balanced_accuracy=float(balanced_accuracy_score(lab, pb_)), accuracy=float((pb_ == lab).mean())),
                paired_balanced_accuracy_arm_minus_ref=BT.paired_balanced_accuracy_difference(lab, pb_, pa_, grp, seed=seed), paired_accuracy_arm_minus_ref=BT.paired_difference((pb_ == lab).astype(float), (pa_ == lab).astype(float), grp, seed=seed)) if len(keys) else dict(n_records=0)
        out['per_arm_minus_reference'][f'{nm}_minus_{ref}'] = d
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', action='append', required=True); ap.add_argument('--common', default=None); ap.add_argument('--out', required=True); a = ap.parse_args()
    arms = {}; runs = {}
    for spec in a.arm: name, run = spec.split('=', 1); arms[name] = margins(Path(run) / 'main'); arms[name]['run'] = run; runs[name] = run
    common = json.load(open(a.common)) if a.common and Path(a.common).exists() else None
    try: xarm = cross_arm_paired(runs)
    except Exception as ex: xarm = dict(error=str(ex)[:200])
    out = dict(arms=arms, common_targets=common, cross_arm_paired=xarm); Path(a.out + '.json').write_text(json.dumps(out, indent=1, default=float))
    f = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    L = ['# Arm contrast on identical rows (grid-free measures; per-grid head scores listed, never contrasted)', '', '| measure | ' + ' | '.join(arms) + ' |', '|---|' + '---|' * len(arms)]
    rows = [('test rows', lambda A: str(A['rows']['test'])), ('full model withheld depth, matched exposure (PER-GRID)', lambda A: f"{A['grid_head_scores_per_grid_not_contrasted']['full_refit_withheld_depth']:.3f}"),
            ('refit margin full − prior', lambda A: f(A['refit_margin']['prior'])), ('refit margin full − geometry-only', lambda A: f(A['refit_margin']['geometry_only'])), ('refit margin full − content-scrambled', lambda A: f(A['refit_margin']['content_scrambled'])), ('refit margin full − relations reassigned', lambda A: f(A['refit_margin']['relations_reassigned'])), ('refit margin full − attention reassigned', lambda A: f(A['refit_margin']['attention_reassigned'])),
            ('image-code depth (own grid targets), full', lambda A: f"{A['image_code_depth_full']:.3f}"), ('code margin full − prior', lambda A: f(A['code_margin']['prior'])), ('code margin full − geometry-only', lambda A: f(A['code_margin']['geometry_only'])),
            ('sensitivity arrangement / content / geometry', lambda A: f"{A['sensitivity']['arrangement']:.2f} / {A['sensitivity']['content']:.2f} / {A['sensitivity']['geometry']:.2f}"),
            ('relation probes depth / occlusion / touch', lambda A: ' / '.join(f"{A['relations_full'][k]:.3f}" for k in ('depth', 'occlusion', 'touch'))),
            ('patterns FVU val / test', lambda A: f"{A['patterns']['fvu_val']:.3f} / {A['patterns']['fvu_test']:.3f}" if A['patterns'] else '-'), ('patterns depend on both / arrangement only / content only', lambda A: f"{A['patterns']['depend_on_both']:.3f} / {A['patterns']['arrangement_only']:.3f} / {A['patterns']['content_only']:.3f}" if A['patterns'] else '-'), ('patterns stability (null max)', lambda A: f"{A['patterns']['stability']:.3f} ({A['patterns']['stability_null_max']:.3f})" if A['patterns'] else '-'), ('patterns within / across sequence cosine', lambda A: f"{A['patterns']['within_seq']:.3f} / {A['patterns']['across_seq']:.3f}" if A['patterns'] else '-')]
    for label, fn in rows: L.append(f'| {label} | ' + ' | '.join(fn(arms[n]) for n in arms) + ' |')
    if common:
        L += ['', '## Common-target probe (image code → the 8 × 8 depth targets of the same photographs)', '', '| arm | grid | deviation R² | scale-free R² |', '|---|---|---|---|']
        for n, v in common['arms'].items(): L.append(f"| {n} | {v['grid']} | {v['image_code_depth_deviation_r2_on_8x8_targets']['estimate']:.3f} [{v['image_code_depth_deviation_r2_on_8x8_targets']['ci95'][0]:.3f}, {v['image_code_depth_deviation_r2_on_8x8_targets']['ci95'][1]:.3f}] | {v['scalefree_r2']['estimate']:.3f} |")
        for k, v in common['paired'].items(): L.append(f"\npaired {k}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    if isinstance(xarm, dict) and 'per_arm_minus_reference' in xarm:
        L += ['', f"## Cross-arm paired block bootstraps on the {xarm['shared_test_rows']} shared test rows (arm minus reference)", '']
        for k, d in xarm['per_arm_minus_reference'].items():
            for m, v in d.items():
                if isinstance(v, dict) and 'estimate' in v: L.append(f"- {k} {m}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
                elif isinstance(v, dict) and 'n_records' in v and v['n_records']: pb_ = v['paired_balanced_accuracy_arm_minus_ref']; pacc = v['paired_accuracy_arm_minus_ref']; L.append(f"- {k} {m}: {v['n_records']} identical records (ref-only {v['n_records_ref_only']}, arm-only {v['n_records_arm_only']}); balanced acc ref {v['ref']['balanced_accuracy']:.3f} arm {v['arm']['balanced_accuracy']:.3f}, paired {pb_['estimate']:+.3f} [{pb_['ci95'][0]:+.3f}, {pb_['ci95'][1]:+.3f}]; ordinary acc ref {v['ref']['accuracy']:.3f} arm {v['arm']['accuracy']:.3f}, paired {pacc['estimate']:+.3f} [{pacc['ci95'][0]:+.3f}, {pacc['ci95'][1]:+.3f}]")
                else: L.append(f"- {k} {m}: {v}")
    Path(a.out + '.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__': main()
