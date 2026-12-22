"""Known-answer tests of the sizing arithmetic (sizing; a34, Codex a33 review): closed forms of the design effect, minimum detectable effect,
required settings / campaigns and CI half-width; the Jeffreys interval against the Beta quantile; setting usability and capture demand."""
import math, sys
from pathlib import Path
import pytest
from scipy.stats import beta, norm
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import sizing as SZ


def test_closed_forms():
    za, zb = norm.ppf(0.975), norm.ppf(0.8)
    assert SZ.deff(1, 0.9) == 1.0 and SZ.deff(4, 0.1) == pytest.approx(1.3)
    assert SZ.mde(20, 4, 0.1) == pytest.approx((za + zb) * math.sqrt(1.3 / 20)) and SZ.mde(20, 4, 0.1) == pytest.approx(0.714, abs=1e-3)
    r = SZ.required_settings(0.5, 4, 0.1); assert r == dict(settings=41, campaigns=11, deff=1.3)
    assert SZ.required_settings(0.2, 1, 0.0)['settings'] == math.ceil(((za + zb) / 0.2) ** 2) == 197
    assert SZ.halfwidth(20, 1, 0.0) == pytest.approx(za / math.sqrt(20))
    with pytest.raises(ValueError): SZ.deff(0, 0.1)
    with pytest.raises(ValueError): SZ.deff(2, 1.5)


def test_jeffreys_and_demand():
    lo, hi = SZ.jeffreys(2, 482); assert lo == pytest.approx(beta.ppf(0.025, 2.5, 480.5)) and hi == pytest.approx(beta.ppf(0.975, 2.5, 480.5))
    assert SZ.jeffreys(0, 10)[0] == 0.0 and SZ.jeffreys(10, 10)[1] == 1.0
    assert SZ.setting_usable_probability(0.1, 2) == pytest.approx(0.19) and SZ.setting_usable_probability(0.0, 5) == 0.0
    assert SZ.capture_demand(20, 0.19, 2) == dict(settings_to_acquire=106, captures=212) and SZ.capture_demand(20, 0.0, 2) == math.inf


def test_exact_t_units_match_the_reviewer_basis():   # Codex reviews/a33/sizing_basis.json (noncentral t, alpha 0.05)
    assert [SZ.paired_t_units(d, pw) for d, pw in ((0.1, 0.8), (0.1, 0.9), (0.2, 0.8), (0.2, 0.9), (0.3, 0.8), (0.3, 0.9))] == [787, 1053, 199, 265, 90, 119]
    assert SZ.paired_t_power(20, 0.2) == pytest.approx(0.13595628876736895) and SZ.paired_t_power(198, 0.2) < 0.8 <= SZ.paired_t_power(199, 0.2)
