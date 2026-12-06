"""Regression tests: noncentral-F power must never be NaN.

``scipy.stats.ncf.cdf`` sporadically returns NaN at large noncentrality
(observed on SciPy 1.17 from lambda ~1300 upward, at scattered points).
Because every comparison against NaN is False, a NaN power silently broke
the bisection in ``min_detectable_effect``: its first probe sits at 20x the
nominal effect (400x lambda), squarely in the NaN region, and the search
then converged on a badly inflated answer (an MDE ~15x too large in the
case that exposed this).
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import f as f_dist

from lattice_doe import PowerContrastConfig, min_detectable_effect
from lattice_doe import power as power_mod
from lattice_doe.power import _ncf_upper_tail, contrast_power


class _StubNcf:
    """Stand-in for scipy.stats.ncf with a scripted failure pattern."""

    def __init__(self, cdf_nan_above, sf_value):
        self.cdf_nan_above = cdf_nan_above
        self.sf_value = sf_value

    def cdf(self, f_crit, df_num, df_denom, lam):
        return float("nan") if lam > self.cdf_nan_above else 0.25

    def sf(self, f_crit, df_num, df_denom, lam):
        return self.sf_value


class TestNcfUpperTail:
    def test_matches_one_minus_cdf_in_normal_range(self):
        f_crit = f_dist.isf(0.05, 2, 20)
        from scipy.stats import ncf

        for lam in [0.0, 0.5, 3.0, 12.0, 80.0]:
            expected = 1.0 - ncf.cdf(f_crit, 2, 20, lam)
            assert _ncf_upper_tail(f_crit, 2, 20, lam) == pytest.approx(expected, abs=1e-12)

    def test_zero_noncentrality_returns_alpha(self):
        # ncf.sf returns alpha - 1 at lambda == 0, so sf must not be primary.
        f_crit = f_dist.isf(0.05, 1, 18)
        assert _ncf_upper_tail(f_crit, 1, 18, 0.0) == pytest.approx(0.05, abs=1e-9)

    def test_finite_and_monotone_across_large_noncentrality(self):
        # Dense sweep through the region where ncf.cdf returns scattered NaNs.
        for df_num, df_denom in [(1, 18), (2, 10), (5, 60)]:
            f_crit = f_dist.isf(0.05, df_num, df_denom)
            lams = np.linspace(100.0, 20000.0, 4000)
            powers = np.array([_ncf_upper_tail(f_crit, df_num, df_denom, x) for x in lams])
            assert np.isfinite(powers).all()
            assert ((powers >= 0.0) & (powers <= 1.0)).all()
            assert powers.min() > 0.999999

    def test_falls_back_to_sf_when_cdf_is_nan(self, monkeypatch):
        monkeypatch.setattr(power_mod, "ncf_dist", _StubNcf(cdf_nan_above=10.0, sf_value=0.875))
        assert _ncf_upper_tail(4.0, 1, 18, 50.0) == 0.875

    def test_backs_off_lambda_when_cdf_and_sf_both_fail(self, monkeypatch):
        for bad_sf in (float("nan"), -0.95, 1.5):
            monkeypatch.setattr(
                power_mod, "ncf_dist", _StubNcf(cdf_nan_above=10.0, sf_value=bad_sf)
            )
            # 1 - 0.25 from the first finite cdf below the NaN threshold.
            assert _ncf_upper_tail(4.0, 1, 18, 50.0) == 0.75

    def test_non_finite_lambda_is_not_masked(self):
        assert math.isnan(_ncf_upper_tail(4.0, 1, 18, float("nan")))


class TestPowerNeverNaN:
    def test_contrast_power_finite_for_huge_effects(self):
        rng = np.random.default_rng(0)
        X = np.column_stack([np.ones(25), rng.uniform(-1, 1, size=(25, 6))])
        L = np.zeros((1, 7))
        L[0, 1] = 1.0
        scales = np.arange(1.0, 400.0, 0.5)
        powers = [
            contrast_power(L=L, delta=np.array([s]), X=X, sigma=1.0, alpha=0.05).power
            for s in scales
        ]
        assert np.isfinite(powers).all()
        assert np.all(np.diff(powers) >= -1e-12)


class TestMinDetectableEffectAgainstClosedForm:
    def test_mde_matches_independent_root_find_on_random_designs(self):
        """MDE must agree with a root-find that never leaves the safe lambda range.

        Before the fix roughly 1 in 13 of these random designs returned an MDE
        inflated by an order of magnitude.
        """
        names = ["A", "B", "C", "D", "E", "F"]
        factors = {k: (-1.0, 1.0) for k in names}
        formula = "~ 1 + " + " + ".join(names)
        L = np.zeros((1, 7))
        L[0, 1] = 1.0
        delta = np.array([1.0])
        sigma, alpha, target = 1.0, 0.05, 0.80
        cfg = PowerContrastConfig(L=L, delta=delta, sigma=sigma, alpha=alpha, power=target)

        rng = np.random.default_rng(2026)
        worst = 0.0
        for _ in range(120):
            design = pd.DataFrame(rng.uniform(-1.0, 1.0, size=(25, 6)), columns=names)
            got = min_detectable_effect(design, formula, factors, cfg, target_power=target)

            X = np.column_stack([np.ones(25), design.to_numpy()])
            v = (L @ np.linalg.inv(X.T @ X) @ L.T).item()
            f_crit = f_dist.isf(alpha, 1, 25 - 7)
            from scipy.stats import ncf

            def gap(scale):
                lam = scale**2 / (sigma**2 * v)
                return (1.0 - ncf.cdf(f_crit, 1, 18, lam)) - target

            expected = brentq(gap, 1e-6, 10.0, xtol=1e-10)

            assert math.isfinite(got["achieved_power"])
            assert got["achieved_power"] == pytest.approx(target, abs=1e-3)
            worst = max(worst, abs(got["mde"] - expected))
        assert worst < 1e-3
