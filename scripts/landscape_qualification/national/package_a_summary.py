"""Descriptive report tables from completed Package A outputs; no new score reads."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr


def main():
    root = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_20261231')
    results = json.loads((root / 'analysis/results.json').read_text())
    pairs = pq.read_table(root / 'analysis/pairs.parquet').to_pandas()
    pairs = pairs[pairs.split == 'evaluation'].copy()
    support = pq.read_table(root / 'preparation/support.parquet').to_pandas()
    support = support[support.radius_m == 500].set_index('anchor_id')
    random = pairs[pairs.arms.str.split('|').apply(lambda x: 'random_eval' in x)]
    approximate = pairs[pairs.anchor_a_id.map(support.donor_count).gt(128) |
                        pairs.anchor_b_id.map(support.donor_count).gt(128)]
    prefix_changed = pairs[pairs.anchor_a_id.map(support.donor_count).gt(64) |
                           pairs.anchor_b_id.map(support.donor_count).gt(64)]
    out = {'scope': 'descriptive summaries of frozen tables; no new experiment or independent-pair inference',
           'random_n': len(random),
           'random_spearman_local_context': float(spearmanr(random.local_distance, random.context_500).statistic),
           'random_spearman_mean_energy': float(spearmanr(random.context_mean_l2_500, random.context_500).statistic)}
    out['random_all_nine_cells'] = random['case'].value_counts().sort_index().to_dict()
    out['random_case_participation'] = {}
    for case, df in random.groupby('case'):
        counts = pd.concat([df.anchor_a_id, df.anchor_b_id]).value_counts()
        out['random_case_participation'][case] = {
            'pairs': len(df), 'distinct_anchors': len(counts),
            'max_single_anchor_pairs': int(counts.max())}
    out['changed_distribution_sensitivity'] = {}
    for variant, df in [('repeat_500', approximate), ('prefix64_500', prefix_changed)]:
        out['changed_distribution_sensitivity'][variant] = {
            'n': len(df), 'spearman': float(spearmanr(df.context_500, df[variant]).statistic),
            'same_nine_cell': float((df['case'] == df[variant + '_case']).mean()),
            'median_abs_delta': float(np.median(abs(df.context_500 - df[variant])))}
    out['local_calibration'] = {
        k: {'n': len(v), 'q25': float(np.quantile(v, .25)), 'median': float(np.median(v)),
            'q75': float(np.quantile(v, .75))}
        for k, v in results['local_calibration'].items() if isinstance(v, list)}
    out['random_cases_by_provider_relation'] = {}
    for label, df in [('same_family', random[random.same_provider_family]),
                      ('cross_family', random[~random.same_provider_family])]:
        out['random_cases_by_provider_relation'][label] = df['case'].value_counts().to_dict()
    path = root / 'review/report_readout.json'
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
