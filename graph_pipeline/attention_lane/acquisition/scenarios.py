"""Conditional scenario arithmetic (a35; Codex a34 review A34-P1 / P3). Replaces the a34 forecast wording; sizing.py is unchanged and frozen.

What a34 got wrong, and what this module states instead:
  * the 1,776 historically checked pairs are a convenience sample: they share captures and settings (several pairs per setting), the views were
    chosen through heading conventions some of which later failed, and they share no pair with the routed camera-ready pool. Their establishment
    frequency is NOT a calibrated yield for that pool, and a Jeffreys interval on it is not a calibrated uncertainty interval;
  * 1 - (1 - y)^m is the union probability only under INDEPENDENT pairs; it is not a general bound. With per-pair probabilities p_i the general
    (Frechet) bounds of P(at least one) are max(p_i) <= P <= min(1, sum p_i), and every value in between is attainable by some dependence;
  * settings and campaigns are CROSSED in the accepted comparison. Single-level paired-t counts and one-level design effects are illustrations,
    not the registered experiment's power.
Every scenario therefore names its transfer assumption (which per-pair probability is assumed for the pool) and reports the Frechet range, with
independence shown as one dependence assumption among many. Nothing here is a forecast or an exhaustion decision; the tranche outcome is the
measurement."""
import numpy as np


def frechet_union(p):
    """General bounds of P(at least one success) for marginal probabilities p (any dependence), plus the independence value."""
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    if not len(p): return dict(lower=0.0, upper=0.0, independent=0.0)
    return dict(lower=float(p.max()), upper=float(min(1.0, p.sum())), independent=float(1.0 - np.prod(1.0 - p)))


def setting_scenarios(pairs_per_setting, y):
    """Per-setting and total ranges of 'the setting holds at least one established pair' if every pool pair had marginal probability y (a TRANSFER
    assumption, stated by the caller)."""
    rows = [dict(setting=s, pairs=int(m), **frechet_union([y] * int(m))) for s, m in sorted(pairs_per_setting.items())]
    tot = dict(lower=sum(r['lower'] for r in rows), upper=sum(r['upper'] for r in rows), independent=sum(r['independent'] for r in rows))
    return rows, {k: round(v, 3) for k, v in tot.items()}


def sample_dependence(K, pool_unordered=None):
    """Descriptive dependence of a checked-pair sample K (unordered rows with capture_a / capture_b / setting / qualification)."""
    caps = set(K.capture_a) | set(K.capture_b); per = K.groupby('setting').size()
    out = dict(unordered_pairs=int(len(K)), settings=int(K.setting.nunique()), distinct_captures=int(len(caps)), max_pairs_per_setting=int(per.max()) if len(per) else 0,
               settings_with_several_pairs=int((per > 1).sum()), established=int((K.qualification == 'established').sum()), settings_with_established=int(K[K.qualification == 'established'].setting.nunique()))
    if pool_unordered is not None: out['overlap_with_pool'] = int(len(set(K.unordered) & set(pool_unordered)))
    return out
