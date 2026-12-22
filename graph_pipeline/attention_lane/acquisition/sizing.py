"""Evaluation sensitivity and capture-demand arithmetic (a34; Codex a33 review). Pure functions; no data, no fitting.

The independent unit is the SETTING, nested in acquisition CAMPAIGNS. The design brief's primary comparison is paired (spatial model minus pooled
context, per setting). Let d_s be the setting-mean paired difference, with between-setting SD sigma_d. Settings in one campaign share an
intra-campaign correlation rho; with k settings per campaign the design effect is
    DEFF = 1 + (k - 1) * rho,
and n_settings / DEFF is the effective number of independent settings. Then:
  - minimum detectable standardized effect: delta_min = (z_{1-alpha/2} + z_{power}) * sqrt(DEFF / n);
  - required settings for delta: n = ceil(((z_a + z_b) / delta)^2 * DEFF), and campaigns = ceil(n / k);
  - 95 % CI half-width (precision) in sigma_d units: z_{0.975} * sqrt(DEFF / n).
These are statements over a stated range of assumptions. No sigma_d, rho or effect has been measured: there is no fitted model and no learning
curve. Crops, views, directions and reversed pairs are never independent units. Training-data sufficiency is NOT computed here, since no learning
curve exists.

The exact small-sample count for independent units (rho = 0) is the smallest n whose two-sided one-sample (paired) t-test reaches the
power under the noncentral t (scipy); the normal formula above is about 2 units lower.

Capture demand converts a setting target into captures through yields. Each yield is a binomial proportion with a Beta(0.5, 0.5) (Jeffreys)
interval (scipy); demand bounds are reported at the interval ends."""
import math
from statistics import NormalDist

Z = NormalDist().inv_cdf


def deff(k, rho):
    if k < 1 or not (0 <= rho <= 1): raise ValueError('k >= 1 and 0 <= rho <= 1 required')
    return 1.0 + (k - 1) * rho


def mde(n_settings, k, rho, alpha=0.05, power=0.8):
    """Minimum detectable standardized paired effect (sigma_d units)."""
    return (Z(1 - alpha / 2) + Z(power)) * math.sqrt(deff(k, rho) / n_settings)


def required_settings(delta, k, rho, alpha=0.05, power=0.8):
    n = math.ceil(((Z(1 - alpha / 2) + Z(power)) / delta) ** 2 * deff(k, rho)); return dict(settings=n, campaigns=math.ceil(n / k), deff=round(deff(k, rho), 4))


def paired_t_power(n, delta, alpha=0.05):
    """Power of the two-sided paired t-test with n independent units at standardized effect delta (noncentral t)."""
    from scipy.stats import nct, t
    c = t.ppf(1 - alpha / 2, n - 1); nc = delta * math.sqrt(n); return float(nct.cdf(-c, n - 1, nc) + nct.sf(c, n - 1, nc))


def paired_t_units(delta, power=0.8, alpha=0.05):
    n = 2
    while paired_t_power(n, delta, alpha) < power: n += 1
    return n


def halfwidth(n_settings, k, rho, conf=0.95): return Z(0.5 + conf / 2) * math.sqrt(deff(k, rho) / n_settings)


def jeffreys(x, n, conf=0.95):
    """Jeffreys interval of a binomial proportion (x successes in n)."""
    from scipy.stats import beta
    if n <= 0: return (0.0, 1.0)
    lo = 0.0 if x == 0 else float(beta.ppf((1 - conf) / 2, x + 0.5, n - x + 0.5)); hi = 1.0 if x == n else float(beta.ppf(1 - (1 - conf) / 2, x + 0.5, n - x + 0.5)); return (lo, hi)


def setting_usable_probability(pair_yield, candidate_pairs):
    """P(a setting with `candidate_pairs` unordered candidate pairs holds >= 1 qualified pair), treating pairs as independent trials (an upper
    bound: pairs of one setting share captures and conditions)."""
    return 1.0 - (1.0 - pair_yield) ** candidate_pairs


def capture_demand(target_settings, p_usable, captures_per_setting):
    """Captures needed so that, in expectation, target_settings settings are usable: target / p_usable settings, each with its captures."""
    if p_usable <= 0: return math.inf
    s = math.ceil(target_settings / p_usable); return dict(settings_to_acquire=s, captures=s * captures_per_setting)
