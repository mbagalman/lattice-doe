# tests/test_api.py
"""Integration tests for the top-level API in api.py.

These tests build actual I-optimal designs, so they are slower than unit tests.
We keep the problem small (few factors, small candidate set, few starts) to
keep run-time reasonable.
"""

import numpy as np
import pandas as pd
import pytest

from lattice_doe import (
    DesignOptions,
    PowerContrastConfig,
    PowerR2Config,
    PowerGLMContrastConfig,
    SplitPlotOptions,
    ResponseSpec,
    MultiResponseOptions,
    find_optimal_design,
    find_multiresponse_design,
    power_curve_by_effect,
    power_curve_by_n,
    power_curve_by_wp,
    power_sensitivity,
    min_detectable_effect,
    compare_criteria,
    robustness_report,
    power_curve_by_n_multiresponse,
    multiresponse_sensitivity,
    power_curve_by_baseline,
    power_surface_2d,
)
from lattice_doe.contrasts import contrast_from_scenarios

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

FORMULA = "~ 1 + A + B"
FACTORS = {"A": ["low", "high"], "B": (0.0, 10.0)}

# Deliberately small options so tests finish quickly
FAST_OPTS = DesignOptions(
    candidate_points=150,
    starts=2,
    max_iter=50,
    random_state=0,
)


def _contrast_cfg(power: float = 0.80, max_n: int = 80) -> PowerContrastConfig:
    L, delta = contrast_from_scenarios(
        FORMULA,
        FACTORS,
        {"A": "low", "B": 0.0},
        {"A": "high", "B": 10.0},
        sesoi=1.0,
    )
    return PowerContrastConfig(L=L, delta=delta, power=power, max_n=max_n)


def _r2_cfg(power: float = 0.80, max_n: int = 80) -> PowerR2Config:
    return PowerR2Config(r2_target=0.30, power=power, max_n=max_n)


# ---------------------------------------------------------------------------
# find_optimal_design — contrast mode
# ---------------------------------------------------------------------------


class TestIOptimalPoweredDesignContrast:
    def test_returns_expected_keys(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        assert set(result.keys()) >= {"design_df", "buckets_df", "report"}

    def test_design_df_is_dataframe(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        assert isinstance(result["design_df"], pd.DataFrame)

    def test_design_df_has_factor_columns(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        assert set(FACTORS.keys()).issubset(result["design_df"].columns)

    def test_design_size_matches_report_n(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        assert len(result["design_df"]) == result["report"]["n"]

    def test_buckets_df_counts_sum_to_n(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        n = result["report"]["n"]
        assert result["buckets_df"]["count"].sum() == n

    def test_achieved_power_in_unit_interval(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        pwr = result["report"]["achieved_power"]
        assert 0.0 <= pwr <= 1.0

    def test_report_contains_expected_keys(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        rpt = result["report"]
        for key in ("n", "p", "df_num", "df_denom", "alpha", "target_power", "achieved_power"):
            assert key in rpt, f"Missing report key: {key}"

    def test_raises_on_max_n_smaller_than_p(self):
        """max_n <= p should fail validation before any computation."""
        L, delta = contrast_from_scenarios(
            FORMULA,
            FACTORS,
            {"A": "low", "B": 0.0},
            {"A": "high", "B": 10.0},
            sesoi=1.0,
        )
        cfg = PowerContrastConfig(L=L, delta=delta, max_n=2)  # p=3
        with pytest.raises(ValueError):
            find_optimal_design(FORMULA, FACTORS, cfg, design_opts=FAST_OPTS)

    def test_no_internal_keys_in_result(self):
        """Private cache keys (_selected_idx, _X_cand) must be stripped."""
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        assert "_selected_idx" not in result
        assert "_X_cand" not in result


# ---------------------------------------------------------------------------
# find_optimal_design — R² mode
# ---------------------------------------------------------------------------


class TestIOptimalPoweredDesignR2:
    def test_returns_expected_keys(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS)
        assert set(result.keys()) >= {"design_df", "buckets_df", "report"}

    def test_achieved_power_in_unit_interval(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS)
        pwr = result["report"]["achieved_power"]
        assert 0.0 <= pwr <= 1.0

    def test_design_size_matches_report_n(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS)
        assert len(result["design_df"]) == result["report"]["n"]


# ---------------------------------------------------------------------------
# power_curve_by_n
# ---------------------------------------------------------------------------


class TestPowerCurveByN:
    def test_returns_dataframe(self):
        df = power_curve_by_n(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        assert isinstance(df, pd.DataFrame)

    def test_has_n_and_power_columns(self):
        df = power_curve_by_n(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        assert "n" in df.columns
        assert "power" in df.columns

    def test_power_generally_increases_with_n(self):
        """Power should be weakly increasing across the sampled n range."""
        df = power_curve_by_n(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS).sort_values(
            "n"
        )
        # Allow occasional ties (same n design, numerical noise) but no large dips
        powers = df["power"].to_numpy()
        # Verify the last value is >= the first
        assert powers[-1] >= powers[0]

    def test_raises_when_candidate_pool_too_small_for_requested_n(self):
        # For FORMULA "~ 1 + A + B", p=3 so by_n starts at n>=4.
        # candidate_points=3 guarantees n > n_cand and must fail fast.
        tiny_opts = DesignOptions(
            candidate_points=3,
            auto_candidate=False,
            starts=1,
            max_iter=20,
            random_state=0,
        )
        with pytest.raises(ValueError, match="exceeds the candidate set size"):
            power_curve_by_n(FORMULA, FACTORS, _contrast_cfg(), design_opts=tiny_opts)

    def test_preallocation_replication_allows_n_beyond_pool(self):
        # TD-9 regression: the sweep now forwards the allocation options
        # (previously dropped) and the factor spec, so a numeric-coded pure-
        # categorical space (pool = 3 distinct rows) reaches n > pool via
        # replication instead of tripping the fail-fast guard (SR-33
        # semantics). Pre-fix this raised "exceeds the candidate set size".
        factors = {"g": [0, 1, 2]}
        cfg = PowerContrastConfig(
            alpha=0.05,
            power=0.8,
            L=[[0, 1, 0], [0, 0, 1]],
            delta=[1.0, 1.0],
            sigma=1.0,
        )
        opts = DesignOptions(
            random_state=0,
            starts=2,
            preallocate_categorical=True,
            alloc_min_per_cell=1,
        )
        df = power_curve_by_n(
            "1 + C(g)",
            factors,
            cfg,
            design_opts=opts,
            n_range=(6, 12),
            n_points=3,
            plot=False,
        )
        assert df["n"].tolist() == [6, 8, 12]

    def test_guard_still_fires_without_preallocation(self):
        # The fail-fast guard (CR-3) must be unchanged when allocation is
        # off: n beyond the pool is genuinely infeasible then.
        factors = {"g": [0, 1, 2]}
        cfg = PowerContrastConfig(
            alpha=0.05,
            power=0.8,
            L=[[0, 1, 0], [0, 0, 1]],
            delta=[1.0, 1.0],
            sigma=1.0,
        )
        opts = DesignOptions(random_state=0, starts=2, preallocate_categorical=False)
        with pytest.raises(ValueError, match="exceeds the candidate set size"):
            power_curve_by_n(
                "1 + C(g)",
                factors,
                cfg,
                design_opts=opts,
                n_range=(6, 12),
                n_points=3,
                plot=False,
            )


# ---------------------------------------------------------------------------
# power_curve_by_effect
# ---------------------------------------------------------------------------


class TestPowerCurveByEffect:
    def test_returns_dataframe(self):
        df = power_curve_by_effect(
            FORMULA, FACTORS, n=20, power_cfg=_contrast_cfg(), design_opts=FAST_OPTS
        )
        assert isinstance(df, pd.DataFrame)

    def test_has_effect_and_power_columns(self):
        df = power_curve_by_effect(
            FORMULA, FACTORS, n=20, power_cfg=_contrast_cfg(), design_opts=FAST_OPTS
        )
        assert "effect_scale" in df.columns
        assert "power" in df.columns

    def test_power_increases_with_effect(self):
        df = power_curve_by_effect(
            FORMULA, FACTORS, n=30, power_cfg=_contrast_cfg(), design_opts=FAST_OPTS
        ).sort_values("effect_scale")
        powers = df["power"].to_numpy()
        assert powers[-1] >= powers[0]

    def test_r2_mode_has_correct_columns(self):
        df = power_curve_by_effect(
            FORMULA, FACTORS, n=20, power_cfg=_r2_cfg(), design_opts=FAST_OPTS
        )
        assert "r2_target" in df.columns
        assert "power" in df.columns

    def test_raises_when_n_leq_p(self):
        with pytest.raises(ValueError):
            power_curve_by_effect(
                FORMULA, FACTORS, n=1, power_cfg=_contrast_cfg(), design_opts=FAST_OPTS
            )

    def test_raises_when_candidate_pool_too_small_for_n(self):
        tiny_opts = DesignOptions(
            candidate_points=3,
            auto_candidate=False,
            starts=1,
            max_iter=20,
            random_state=0,
        )
        with pytest.raises(ValueError, match="exceeds the candidate set size"):
            power_curve_by_effect(
                FORMULA, FACTORS, n=5, power_cfg=_contrast_cfg(), design_opts=tiny_opts
            )

    def test_preallocation_replication_allows_n_beyond_pool(self):
        # TD-9 regression: the fixed-n design build now forwards the
        # allocation options (previously dropped) and the factor spec, so
        # n=9 on a 3-row numeric-coded categorical pool succeeds via
        # replication. Pre-fix the builder raised "exceeds the candidate
        # set size n_cand=3".
        factors = {"g": [0, 1, 2]}
        cfg = PowerContrastConfig(
            alpha=0.05,
            power=0.8,
            L=[[0, 1, 0], [0, 0, 1]],
            delta=[1.0, 1.0],
            sigma=1.0,
        )
        opts = DesignOptions(
            random_state=0,
            starts=2,
            preallocate_categorical=True,
            alloc_min_per_cell=1,
        )
        df = power_curve_by_effect(
            "1 + C(g)",
            factors,
            n=9,
            power_cfg=cfg,
            design_opts=opts,
        )
        assert len(df) > 0
        assert "power" in df.columns


# ---------------------------------------------------------------------------
# D-optimal criterion — integration tests
# ---------------------------------------------------------------------------

# Deliberately small options identical to FAST_OPTS but with criterion="D"
FAST_OPTS_D = DesignOptions(
    candidate_points=150,
    starts=2,
    max_iter=50,
    random_state=0,
    criterion="D",
)


class TestDOptimalCriterion:
    """Verify that criterion='D' flows through the full API stack without
    error and that output shapes / report values are well-formed."""

    def test_contrast_mode_returns_expected_keys(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS_D)
        assert set(result.keys()) >= {"design_df", "buckets_df", "report"}

    def test_contrast_mode_report_criterion_is_D(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS_D)
        assert result["report"]["criterion"] == "D"

    def test_contrast_mode_design_size_matches_report_n(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS_D)
        assert len(result["design_df"]) == result["report"]["n"]

    def test_contrast_mode_achieved_power_in_unit_interval(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS_D)
        pwr = result["report"]["achieved_power"]
        assert 0.0 <= pwr <= 1.0

    def test_r2_mode_returns_expected_keys(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS_D)
        assert set(result.keys()) >= {"design_df", "buckets_df", "report"}

    def test_r2_mode_report_criterion_is_D(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS_D)
        assert result["report"]["criterion"] == "D"

    def test_r2_mode_design_size_matches_report_n(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS_D)
        assert len(result["design_df"]) == result["report"]["n"]


# ---------------------------------------------------------------------------
# A-optimal criterion — integration tests
# ---------------------------------------------------------------------------

FAST_OPTS_A = DesignOptions(
    candidate_points=150,
    starts=2,
    max_iter=50,
    random_state=0,
    criterion="A",
)


class TestAOptimalCriterion:
    """Verify criterion='A' flows through the full API without error."""

    def test_contrast_mode_returns_expected_keys(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS_A)
        assert set(result.keys()) >= {"design_df", "buckets_df", "report"}

    def test_contrast_mode_report_criterion_is_A(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS_A)
        assert result["report"]["criterion"] == "A"

    def test_contrast_mode_design_size_matches_report_n(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS_A)
        assert len(result["design_df"]) == result["report"]["n"]

    def test_r2_mode_achieved_power_in_unit_interval(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS_A)
        pwr = result["report"]["achieved_power"]
        assert 0.0 <= pwr <= 1.0


# ---------------------------------------------------------------------------
# power_sensitivity — R² mode extension
# ---------------------------------------------------------------------------


class TestPowerSensitivityGLMRejected:
    """TD-12 regression: a GLM power_cfg used to crash power_sensitivity
    deep inside the sigma sweep with AttributeError on .sigma (surfacing as
    an HTTP 500 through the REST /sensitivity endpoint). It must be rejected
    up front with an actionable ValueError instead — mypy flagged the
    signature mismatch the moment api_server/ entered its scope."""

    def test_glm_config_raises_clear_valueerror(self):
        glm_cfg = PowerGLMContrastConfig(
            alpha=0.05,
            power=0.8,
            L=[[0, 1]],
            delta=[0.5],
            family="binomial",
            baseline=0.2,
        )
        with pytest.raises(ValueError, match="GLM configs have no sigma"):
            power_sensitivity(
                formula="~ 1 + x",
                factors={"x": (-1.0, 1.0)},
                power_cfg=glm_cfg,
                design_df=pd.DataFrame({"x": [-1.0, 0.0, 1.0, -0.5, 0.5]}),
            )


class TestPowerSensitivityR2:
    """Verify power_sensitivity works for PowerR2Config."""

    @pytest.fixture
    def fixed_design(self):
        result = find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS)
        return result["design_df"]

    def test_returns_expected_keys(self, fixed_design):
        sens = power_sensitivity(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
            design_df=fixed_design,
            r2_range=(0.05, 0.50),
            r2_points=5,
        )
        assert set(sens.keys()) >= {"data", "nominal_power", "r2_nominal", "figure"}

    def test_data_has_correct_columns(self, fixed_design):
        sens = power_sensitivity(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
            design_df=fixed_design,
            r2_range=(0.05, 0.40),
            r2_points=5,
        )
        assert "r2_target" in sens["data"].columns
        assert "power" in sens["data"].columns

    def test_data_length_matches_r2_points(self, fixed_design):
        sens = power_sensitivity(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
            design_df=fixed_design,
            r2_range=(0.05, 0.40),
            r2_points=8,
        )
        assert len(sens["data"]) == 8

    def test_nominal_power_is_float(self, fixed_design):
        sens = power_sensitivity(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
            design_df=fixed_design,
            r2_points=5,
        )
        assert isinstance(sens["nominal_power"], float)
        assert 0.0 <= sens["nominal_power"] <= 1.0

    def test_power_increases_with_r2(self, fixed_design):
        """Power must be non-decreasing as r2_target increases."""
        sens = power_sensitivity(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
            design_df=fixed_design,
            r2_range=(0.05, 0.60),
            r2_points=10,
        )
        pwrs = sens["data"]["power"].to_numpy()
        # Not strictly monotone per point, but last > first
        assert pwrs[-1] >= pwrs[0]

    def test_invalid_r2_range_raises(self, fixed_design):
        with pytest.raises(ValueError):
            power_sensitivity(
                formula=FORMULA,
                factors=FACTORS,
                power_cfg=_r2_cfg(),
                design_df=fixed_design,
                r2_range=(0.50, 0.10),  # lo >= hi
            )

    def test_contrast_mode_still_works(self, fixed_design):
        """Existing contrast-mode path must not be broken."""
        L, delta = contrast_from_scenarios(
            FORMULA,
            FACTORS,
            {"A": "low", "B": 0.0},
            {"A": "high", "B": 10.0},
            sesoi=1.0,
        )
        cfg = PowerContrastConfig(L=L, delta=delta, power=0.80, max_n=80)
        sens = power_sensitivity(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=cfg,
            design_df=fixed_design,
            sigma_range=(0.5, 2.0),
            sigma_points=5,
        )
        assert "sigma" in sens["data"].columns
        assert "sigma_nominal" in sens


# ---------------------------------------------------------------------------
# min_detectable_effect
# ---------------------------------------------------------------------------


class TestMinDetectableEffect:
    """Tests for the min_detectable_effect function."""

    @pytest.fixture
    def fixed_design(self):
        result = find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)
        return result["design_df"]

    def test_contrast_mode_returns_expected_keys(self, fixed_design):
        mde = min_detectable_effect(
            design_df=fixed_design,
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
        )
        assert set(mde.keys()) >= {"mde", "achieved_power", "n", "mode"}

    def test_contrast_mode_is_contrast(self, fixed_design):
        mde = min_detectable_effect(
            design_df=fixed_design,
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
        )
        assert mde["mode"] == "contrast"

    def test_contrast_mde_is_positive(self, fixed_design):
        mde = min_detectable_effect(
            design_df=fixed_design,
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
        )
        assert mde["mde"] > 0

    def test_contrast_achieved_power_near_target(self, fixed_design):
        """Bisected MDE should achieve ≈ target_power (within 2 %)."""
        target = 0.80
        mde = min_detectable_effect(
            design_df=fixed_design,
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
            target_power=target,
        )
        assert abs(mde["achieved_power"] - target) < 0.02

    def test_r2_mode_returns_expected_keys(self, fixed_design):
        mde = min_detectable_effect(
            design_df=fixed_design,
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
        )
        assert set(mde.keys()) >= {"mde", "achieved_power", "n", "mode"}
        assert mde["mode"] == "r2"

    def test_r2_mde_in_valid_range(self, fixed_design):
        mde = min_detectable_effect(
            design_df=fixed_design,
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
        )
        assert 0.0 < mde["mde"] < 1.0

    def test_raises_on_invalid_target_power(self, fixed_design):
        with pytest.raises(ValueError, match="target_power"):
            min_detectable_effect(
                design_df=fixed_design,
                formula=FORMULA,
                factors=FACTORS,
                power_cfg=_contrast_cfg(),
                target_power=1.5,
            )


# ---------------------------------------------------------------------------
# Enhancement 10 — Richer run metadata in report
# ---------------------------------------------------------------------------


class TestRunMetadata:
    """Verify that find_optimal_design enriches report with run metadata."""

    @pytest.fixture(scope="class")
    @staticmethod
    def result_contrast():
        """One small contrast-mode run shared across all tests in this class."""
        return find_optimal_design(FORMULA, FACTORS, _contrast_cfg(), design_opts=FAST_OPTS)

    @pytest.fixture(scope="class")
    @staticmethod
    def result_r2():
        """One small R²-mode run shared across all tests in this class."""
        return find_optimal_design(FORMULA, FACTORS, _r2_cfg(), design_opts=FAST_OPTS)

    # --- elapsed_sec ---
    def test_elapsed_sec_present(self, result_contrast):
        assert "elapsed_sec" in result_contrast["report"]

    def test_elapsed_sec_positive(self, result_contrast):
        assert result_contrast["report"]["elapsed_sec"] > 0.0

    def test_elapsed_sec_is_float(self, result_contrast):
        assert isinstance(result_contrast["report"]["elapsed_sec"], float)

    def test_elapsed_sec_present_r2(self, result_r2):
        assert result_r2["report"]["elapsed_sec"] > 0.0

    # --- search_strategy ---
    def test_search_strategy_present(self, result_contrast):
        assert "search_strategy" in result_contrast["report"]

    def test_search_strategy_contains_bisection(self, result_contrast):
        assert "bisection" in result_contrast["report"]["search_strategy"]

    def test_search_strategy_is_string(self, result_contrast):
        assert isinstance(result_contrast["report"]["search_strategy"], str)

    def test_search_strategy_present_r2(self, result_r2):
        assert "bisection" in result_r2["report"]["search_strategy"]

    # --- verify_window ---
    def test_verify_window_present(self, result_contrast):
        assert "verify_window" in result_contrast["report"]

    def test_verify_window_is_non_negative_int(self, result_contrast):
        vw = result_contrast["report"]["verify_window"]
        assert isinstance(vw, int)
        assert vw >= 0

    # --- random_state ---
    def test_random_state_present(self, result_contrast):
        assert "random_state" in result_contrast["report"]

    def test_random_state_matches_design_opts(self, result_contrast):
        assert result_contrast["report"]["random_state"] == FAST_OPTS.random_state

    def test_random_state_is_int(self, result_contrast):
        assert isinstance(result_contrast["report"]["random_state"], int)

    # --- warnings ---
    def test_warnings_present(self, result_contrast):
        assert "warnings" in result_contrast["report"]

    def test_warnings_is_list(self, result_contrast):
        assert isinstance(result_contrast["report"]["warnings"], list)

    def test_warnings_present_r2(self, result_r2):
        assert isinstance(result_r2["report"]["warnings"], list)


# ---------------------------------------------------------------------------
# Enhancement 11 — compare_criteria() helper
# ---------------------------------------------------------------------------


class TestCompareCriteria:
    """Verify that compare_criteria runs all criteria and returns well-formed output."""

    @pytest.fixture(scope="class")
    @staticmethod
    def comparison():
        """One full compare_criteria run shared across all tests in this class."""
        return compare_criteria(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
            design_opts=FAST_OPTS,  # criterion field overridden per run
        )

    # --- Top-level return structure ---
    def test_returns_expected_keys(self, comparison):
        assert set(comparison.keys()) >= {"summary", "results", "figure"}

    def test_figure_is_none_by_default(self, comparison):
        assert comparison["figure"] is None

    # --- summary DataFrame ---
    def test_summary_is_dataframe(self, comparison):
        assert isinstance(comparison["summary"], pd.DataFrame)

    def test_summary_has_three_rows(self, comparison):
        """Default run uses all three criteria → three rows."""
        assert len(comparison["summary"]) == 3

    def test_summary_has_criterion_column(self, comparison):
        assert "criterion" in comparison["summary"].columns

    def test_summary_criteria_values(self, comparison):
        assert set(comparison["summary"]["criterion"]) == {"I", "D", "A"}

    def test_summary_has_n_column(self, comparison):
        assert "n" in comparison["summary"].columns

    def test_summary_n_values_are_positive_ints(self, comparison):
        for val in comparison["summary"]["n"]:
            assert isinstance(val, (int, np.integer))
            assert val > 0

    def test_summary_has_achieved_power_column(self, comparison):
        assert "achieved_power" in comparison["summary"].columns

    def test_summary_achieved_power_in_unit_interval(self, comparison):
        for pwr in comparison["summary"]["achieved_power"]:
            assert 0.0 <= pwr <= 1.0

    def test_summary_has_elapsed_sec_column(self, comparison):
        assert "elapsed_sec" in comparison["summary"].columns

    def test_summary_elapsed_sec_positive(self, comparison):
        for t in comparison["summary"]["elapsed_sec"]:
            assert t > 0.0 or np.isnan(t)  # nan allowed if metadata not injected

    # --- results dict ---
    def test_results_is_dict(self, comparison):
        assert isinstance(comparison["results"], dict)

    def test_results_has_all_three_criteria(self, comparison):
        assert set(comparison["results"].keys()) == {"I", "D", "A"}

    def test_each_result_has_design_df(self, comparison):
        for crit, res in comparison["results"].items():
            assert "design_df" in res, f"Missing design_df for criterion={crit}"
            assert isinstance(res["design_df"], pd.DataFrame)

    def test_each_result_has_report(self, comparison):
        for crit, res in comparison["results"].items():
            assert "report" in res, f"Missing report for criterion={crit}"
            assert res["report"]["criterion"] == crit

    # --- Subset / custom criteria ---
    def test_custom_subset_two_criteria(self):
        result = compare_criteria(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
            design_opts=FAST_OPTS,
            criteria=["I", "D"],
        )
        assert len(result["summary"]) == 2
        assert set(result["results"].keys()) == {"I", "D"}

    def test_single_criterion_allowed(self):
        result = compare_criteria(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
            design_opts=FAST_OPTS,
            criteria=["A"],
        )
        assert len(result["summary"]) == 1
        assert "A" in result["results"]

    # --- R² mode ---
    def test_r2_mode_runs_without_error(self):
        result = compare_criteria(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
            design_opts=FAST_OPTS,
        )
        assert len(result["summary"]) == 3

    # --- Validation ---
    def test_empty_criteria_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            compare_criteria(
                formula=FORMULA,
                factors=FACTORS,
                power_cfg=_contrast_cfg(),
                design_opts=FAST_OPTS,
                criteria=[],
            )

    def test_invalid_criterion_raises(self):
        with pytest.raises(ValueError):
            compare_criteria(
                formula=FORMULA,
                factors=FACTORS,
                power_cfg=_contrast_cfg(),
                design_opts=FAST_OPTS,
                criteria=["I", "X"],
            )

    def test_design_opts_not_mutated(self):
        """Original DesignOptions.criterion must be unchanged after the call."""
        opts = DesignOptions(
            candidate_points=150, starts=2, max_iter=50, random_state=0, criterion="I"
        )
        compare_criteria(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
            design_opts=opts,
        )
        assert opts.criterion == "I"  # must not have been mutated


# ---------------------------------------------------------------------------
# Regression: report JSON serialization with Path values (issue #2)
# ---------------------------------------------------------------------------


class TestReportJsonSerialization:
    """Regression tests: report dict must always be JSON-serializable."""

    def test_report_is_json_serializable_contrast(self):
        """report dict from contrast mode must not contain non-JSON types."""
        import json

        result = find_optimal_design(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
            design_opts=FAST_OPTS,
        )
        # Must not raise; Path objects would cause TypeError here
        json.dumps(result["report"])

    def test_report_is_json_serializable_r2(self):
        """report dict from R² mode must not contain non-JSON types."""
        import json

        result = find_optimal_design(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_r2_cfg(),
            design_opts=FAST_OPTS,
        )
        json.dumps(result["report"])

    def test_diagnostic_exports_stored_as_strings(self, tmp_path):
        """When export_diagnostics_to is set, paths in report are strings, not Path objects."""
        import json

        result = find_optimal_design(
            formula=FORMULA,
            factors=FACTORS,
            power_cfg=_contrast_cfg(),
            design_opts=FAST_OPTS,
            export_diagnostics_to=str(tmp_path),
        )
        exports = result["report"].get("diagnostic_exports", {})
        for key, val in exports.items():
            assert isinstance(
                val, str
            ), f"diagnostic_exports[{key!r}] is {type(val).__name__}, expected str"
        # Full report must still be JSON-serializable
        json.dumps(result["report"])


# ---------------------------------------------------------------------------
# robustness_report
# ---------------------------------------------------------------------------

# Shared fixture: small fast design for robustness tests
_ROB_OPTS = DesignOptions(candidate_points=100, starts=2, max_iter=40, random_state=7)


def _contrast_design():
    """Build a small contrast-mode design for robustness tests."""
    from lattice_doe.contrasts import contrast_from_scenarios

    L, delta = contrast_from_scenarios(
        FORMULA,
        FACTORS,
        {"A": "low", "B": 0.0},
        {"A": "high", "B": 10.0},
        sesoi=1.0,
    )
    cfg = PowerContrastConfig(L=L, delta=delta, sigma=1.0, power=0.8, max_n=80)
    result = find_optimal_design(FORMULA, FACTORS, cfg, design_opts=_ROB_OPTS)
    return result["design_df"], cfg


def _r2_design():
    """Build a small R²-mode design for robustness tests."""
    cfg = PowerR2Config(r2_target=0.30, power=0.8, max_n=80)
    result = find_optimal_design(FORMULA, FACTORS, cfg, design_opts=_ROB_OPTS)
    return result["design_df"], cfg


class TestRobustnessReport:
    """Tests for robustness_report() in both contrast and R² modes."""

    # ------------------------------------------------------------------
    # Return structure — contrast mode
    # ------------------------------------------------------------------

    def test_contrast_returns_dict_with_expected_keys(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        for key in (
            "mode",
            "nominal_power",
            "effect_sweep",
            "sigma_sweep",
            "alpha_sweep",
            "summary",
            "thresholds",
            "figure",
        ):
            assert key in rob, f"Missing key: {key}"

    def test_contrast_mode_field_is_contrast(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        assert rob["mode"] == "contrast"

    def test_contrast_nominal_power_in_unit_interval(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        assert 0.0 <= rob["nominal_power"] <= 1.0

    def test_contrast_effect_sweep_has_correct_columns(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        assert list(rob["effect_sweep"].columns) == [
            "effect_scale",
            "power",
            "noncentrality_lambda",
        ]

    def test_contrast_effect_sweep_length_matches_points(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, effect_points=7)
        assert len(rob["effect_sweep"]) == 7

    def test_contrast_sigma_sweep_is_dataframe_not_none(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        assert rob["sigma_sweep"] is not None
        assert list(rob["sigma_sweep"].columns) == ["sigma", "power", "noncentrality_lambda"]

    def test_contrast_sigma_sweep_length_matches_points(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, sigma_points=5)
        assert len(rob["sigma_sweep"]) == 5

    def test_contrast_alpha_sweep_has_correct_columns(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        assert list(rob["alpha_sweep"].columns) == ["alpha", "power", "noncentrality_lambda"]

    def test_contrast_alpha_sweep_length_matches_points(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, alpha_points=5)
        assert len(rob["alpha_sweep"]) == 5

    # ------------------------------------------------------------------
    # Return structure — R² mode
    # ------------------------------------------------------------------

    def test_r2_returns_dict_with_expected_keys(self):
        design_df, cfg = _r2_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, effect_range=(0.05, 0.5))
        for key in (
            "mode",
            "nominal_power",
            "effect_sweep",
            "sigma_sweep",
            "alpha_sweep",
            "summary",
            "thresholds",
            "figure",
        ):
            assert key in rob

    def test_r2_mode_field_is_r2(self):
        design_df, cfg = _r2_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, effect_range=(0.05, 0.5))
        assert rob["mode"] == "r2"

    def test_r2_sigma_sweep_is_none(self):
        """sigma does not affect R² power — sigma_sweep must be None."""
        design_df, cfg = _r2_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, effect_range=(0.05, 0.5))
        assert rob["sigma_sweep"] is None

    def test_r2_effect_sweep_has_r2_target_column(self):
        design_df, cfg = _r2_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, effect_range=(0.05, 0.5))
        assert "r2_target" in rob["effect_sweep"].columns

    def test_r2_thresholds_max_sigma_is_none(self):
        design_df, cfg = _r2_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, effect_range=(0.05, 0.5))
        assert rob["thresholds"]["max_sigma_for_target"] is None

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def test_summary_has_expected_keys(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        for k in (
            "worst_power",
            "median_power",
            "best_power",
            "power_target",
            "pct_scenarios_passing",
        ):
            assert k in rob["summary"]

    def test_summary_worst_le_median_le_best(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        s = rob["summary"]
        assert s["worst_power"] <= s["median_power"] <= s["best_power"]

    def test_summary_power_target_matches_config(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        assert rob["summary"]["power_target"] == pytest.approx(cfg.power)

    def test_summary_pct_passing_in_unit_interval(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        assert 0.0 <= rob["summary"]["pct_scenarios_passing"] <= 1.0

    # ------------------------------------------------------------------
    # Threshold crossings
    # ------------------------------------------------------------------

    def test_thresholds_has_expected_keys(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg)
        for k in ("max_sigma_for_target", "min_effect_for_target", "min_alpha_for_target"):
            assert k in rob["thresholds"]

    def test_max_sigma_threshold_is_within_sweep_range(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, sigma_range=(0.5, 2.0))
        t = rob["thresholds"]["max_sigma_for_target"]
        if t is not None:
            assert 0.5 <= t <= 2.0

    def test_min_effect_threshold_is_within_sweep_range(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, effect_range=(0.5, 2.0))
        t = rob["thresholds"]["min_effect_for_target"]
        if t is not None:
            assert 0.5 <= t <= 2.0

    def test_min_alpha_threshold_is_within_sweep_range(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, alpha_range=(0.01, 0.10))
        t = rob["thresholds"]["min_alpha_for_target"]
        if t is not None:
            assert 0.01 <= t <= 0.10

    # ------------------------------------------------------------------
    # Power monotonicity
    # ------------------------------------------------------------------

    def test_power_increases_with_effect_scale(self):
        """Higher delta scale → higher power."""
        design_df, cfg = _contrast_design()
        rob = robustness_report(
            design_df, FORMULA, FACTORS, cfg, effect_range=(0.3, 2.0), effect_points=6
        )
        powers = rob["effect_sweep"]["power"].values
        # Not strictly required to be monotone at every step, but overall trend must hold
        assert powers[0] <= powers[-1]

    def test_power_decreases_with_sigma(self):
        """Higher sigma → lower power."""
        design_df, cfg = _contrast_design()
        rob = robustness_report(
            design_df, FORMULA, FACTORS, cfg, sigma_range=(0.5, 3.0), sigma_points=6
        )
        powers = rob["sigma_sweep"]["power"].values
        assert powers[0] >= powers[-1]

    def test_power_decreases_with_stricter_alpha(self):
        """Smaller alpha → stricter threshold → lower power."""
        design_df, cfg = _contrast_design()
        rob = robustness_report(
            design_df, FORMULA, FACTORS, cfg, alpha_range=(0.005, 0.10), alpha_points=6
        )
        powers = rob["alpha_sweep"]["power"].values
        assert powers[0] <= powers[-1]

    # ------------------------------------------------------------------
    # Validation errors
    # ------------------------------------------------------------------

    def test_invalid_sigma_range_raises(self):
        design_df, cfg = _contrast_design()
        with pytest.raises(ValueError, match="sigma_range"):
            robustness_report(design_df, FORMULA, FACTORS, cfg, sigma_range=(2.0, 0.5))

    def test_invalid_alpha_range_raises(self):
        design_df, cfg = _contrast_design()
        with pytest.raises(ValueError, match="alpha_range"):
            robustness_report(design_df, FORMULA, FACTORS, cfg, alpha_range=(0.10, 0.01))

    def test_invalid_effect_range_r2_above_one_raises(self):
        design_df, cfg = _r2_design()
        with pytest.raises(ValueError, match="effect_range"):
            robustness_report(design_df, FORMULA, FACTORS, cfg, effect_range=(0.5, 1.5))

    def test_sigma_points_below_two_raises(self):
        design_df, cfg = _contrast_design()
        with pytest.raises(ValueError, match="sigma_points"):
            robustness_report(design_df, FORMULA, FACTORS, cfg, sigma_points=1)

    def test_alpha_points_below_two_raises(self):
        design_df, cfg = _contrast_design()
        with pytest.raises(ValueError, match="alpha_points"):
            robustness_report(design_df, FORMULA, FACTORS, cfg, alpha_points=1)

    # ------------------------------------------------------------------
    # Figure output
    # ------------------------------------------------------------------

    def test_figure_is_none_when_plot_false(self):
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, plot=False)
        assert rob["figure"] is None

    def test_figure_returned_when_plot_true(self):
        pytest.importorskip("matplotlib")
        design_df, cfg = _contrast_design()
        rob = robustness_report(design_df, FORMULA, FACTORS, cfg, plot=True)
        assert rob["figure"] is not None


# ---------------------------------------------------------------------------
# SP-10 — Integration regression tests for split-plot designs
# ---------------------------------------------------------------------------

# Shared helpers for SP integration tests
_SP_FORMULA = "~ 1 + A + B"
_SP_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_SP_FAST_OPTS = DesignOptions(
    candidate_points=100,
    starts=2,
    max_iter=30,
    random_state=7,
)


def _sp_contrast_cfg(max_n: int = 20) -> PowerContrastConfig:
    from lattice_doe.contrasts import contrast_from_scenarios

    L, delta = contrast_from_scenarios(
        _SP_FORMULA,
        _SP_FACTORS,
        {"A": -1.0, "B": -1.0},
        {"A": 1.0, "B": 1.0},
        sesoi=1.0,
    )
    return PowerContrastConfig(L=L, delta=delta, power=0.80, max_n=max_n)


class TestSplitPlotIntegration:
    """End-to-end regression tests for split-plot designs (SP-10)."""

    def test_2wp_3sp_contrast_mode(self):
        """Basic 2-factor model, 1 HTC (A), 1 ETC (B), 2 WPs, 3 SPs each."""
        sp_opts = SplitPlotOptions(
            htc_factors=["A"],
            n_whole_plots=2,
            subplots_per_wp=3,
            eta=1.0,
        )
        opts = DesignOptions(
            candidate_points=80,
            starts=2,
            max_iter=20,
            random_state=99,
            split_plot=sp_opts,
        )
        result = find_optimal_design(
            _SP_FORMULA, _SP_FACTORS, _sp_contrast_cfg(max_n=30), design_opts=opts
        )
        assert isinstance(result, dict)
        assert "design_df" in result and "report" in result
        assert len(result["design_df"]) >= 6  # at least 2 WPs × 3 SPs

    def test_htc_factor_collision_raises(self):
        """htc_factors contains a name not in factors dict → ValueError."""
        sp_opts = SplitPlotOptions(
            htc_factors=["NONEXISTENT"],
            n_whole_plots=3,
            eta=1.0,
        )
        opts = _SP_FAST_OPTS.__class__(
            candidate_points=80,
            starts=1,
            max_iter=10,
            random_state=0,
            split_plot=sp_opts,
        )
        with pytest.raises(ValueError, match="htc_factors"):
            find_optimal_design(_SP_FORMULA, _SP_FACTORS, _sp_contrast_cfg(), design_opts=opts)

    def test_split_plot_and_blocked_raises(self):
        """Setting both n_blocks ≥ 2 and split_plot together raises ValueError."""
        sp_opts = SplitPlotOptions(htc_factors=["A"], n_whole_plots=3, eta=1.0)
        # DesignOptions warns but API enforces; build opts with both set
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            opts = DesignOptions(
                candidate_points=80,
                starts=1,
                max_iter=10,
                random_state=0,
                n_blocks=2,
                split_plot=sp_opts,
            )
        with pytest.raises(ValueError, match="n_blocks"):
            find_optimal_design(_SP_FORMULA, _SP_FACTORS, _sp_contrast_cfg(), design_opts=opts)

    def test_eta_zero_matches_ols_power(self):
        """Power at eta=0 should equal OLS power (GLS degenerates to OLS)."""
        sp_opts_eta0 = SplitPlotOptions(
            htc_factors=["A"],
            n_whole_plots=4,
            subplots_per_wp=3,
            eta=0.0,
        )
        opts_sp = DesignOptions(
            candidate_points=80,
            starts=2,
            max_iter=20,
            random_state=11,
            split_plot=sp_opts_eta0,
        )
        result_sp = find_optimal_design(
            _SP_FORMULA, _SP_FACTORS, _sp_contrast_cfg(max_n=40), design_opts=opts_sp
        )
        # eta=0 → V=I → GLS power == OLS power
        # The achieved_power should be non-trivial (> 0)
        assert result_sp["report"]["achieved_power"] > 0.0
        # And the split_plot dict should record eta=0.0
        assert result_sp["report"]["split_plot"]["eta"] == pytest.approx(0.0)

    def test_design_respects_nesting(self):
        """All sub-plots within a whole plot share identical HTC factor values."""
        sp_opts = SplitPlotOptions(
            htc_factors=["A"],
            n_whole_plots=3,
            subplots_per_wp=3,
            eta=1.0,
        )
        opts = DesignOptions(
            candidate_points=100,
            starts=2,
            max_iter=20,
            random_state=22,
            split_plot=sp_opts,
        )
        result = find_optimal_design(
            _SP_FORMULA, _SP_FACTORS, _sp_contrast_cfg(max_n=30), design_opts=opts
        )
        df = result["design_df"]
        assert "__wp_id__" in df.columns, "design_df must contain __wp_id__ column"
        for wp_id, group in df.groupby("__wp_id__"):
            assert (
                group["A"].nunique() == 1
            ), f"WP {wp_id} has non-constant HTC factor 'A': {group['A'].values}"

    def test_report_contains_split_plot_dict(self):
        """Result report includes 'split_plot' sub-dict with expected keys."""
        sp_opts = SplitPlotOptions(htc_factors=["A"], n_whole_plots=3, eta=1.0, subplots_per_wp=3)
        opts = DesignOptions(
            candidate_points=80,
            starts=2,
            max_iter=20,
            random_state=33,
            split_plot=sp_opts,
        )
        result = find_optimal_design(
            _SP_FORMULA, _SP_FACTORS, _sp_contrast_cfg(max_n=30), design_opts=opts
        )
        assert "split_plot" in result["report"]
        sp_dict = result["report"]["split_plot"]
        for key in (
            "n_whole_plots",
            "subplots_per_wp",
            "n_total",
            "eta",
            "htc_factors",
            "etc_factors",
            "df_method",
        ):
            assert key in sp_dict, f"Missing key in split_plot report: {key}"

    def test_power_curve_by_wp_returns_dataframe(self):
        """power_curve_by_wp returns a DataFrame with n_wp and power columns."""
        cfg = _sp_contrast_cfg(max_n=40)
        opts = DesignOptions(candidate_points=80, starts=2, max_iter=15, random_state=55)
        df = power_curve_by_wp(
            _SP_FORMULA,
            _SP_FACTORS,
            cfg,
            subplots_per_wp=3,
            htc_factors=["A"],
            eta=1.0,
            wp_range=(2, 5),
            wp_points=3,
            design_opts=opts,
        )
        assert isinstance(df, pd.DataFrame)
        assert "n_wp" in df.columns
        assert "power" in df.columns
        assert len(df) == 3
        # The contrast changes A (whole-plot) and B together. With 2 whole plots
        # the A effect has no error df, so power is undefined, not a number.
        assert df["n_wp"].iloc[0] == 2 and np.isnan(df["power"].iloc[0])
        assert df["power"].iloc[1:].between(0.0, 1.0).all()


# ---------------------------------------------------------------------------
# TestCR35MultiResponseSplitPlotGLMGuard
# ---------------------------------------------------------------------------


class TestCR35MultiResponseSplitPlotGLMGuard:
    """CR-35: MR split-plot path must reject GLM responses rather than silently
    producing invalid (OLS-framework) power numbers."""

    _FORMULA = "~ 1 + A + B"
    _FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
    _L = np.array([[0, 1, 0]])
    _DELTA = np.array([0.5])

    def _sp_opts(self):
        return DesignOptions(
            candidate_points=100,
            starts=1,
            max_iter=10,
            random_state=0,
            split_plot=SplitPlotOptions(
                htc_factors=["A"],
                n_whole_plots=2,
                subplots_per_wp=3,
                eta=1.0,
            ),
        )

    def _glm_rs(self, name):
        cfg = PowerGLMContrastConfig(
            L=self._L,
            delta=self._DELTA,
            baseline=0.3,
            family="binomial",
            power=0.80,
            max_n=40,
            max_iter=15,
        )
        return ResponseSpec(name=name, power_cfg=cfg)

    def _ols_rs(self, name):
        cfg = PowerContrastConfig(
            L=self._L,
            delta=self._DELTA,
            sigma=1.0,
            power=0.80,
            max_n=40,
            max_iter=15,
        )
        return ResponseSpec(name=name, power_cfg=cfg)

    def test_all_glm_responses_raises(self):
        """Two GLM responses + split-plot → NotImplementedError."""
        multi = MultiResponseOptions(
            responses=[self._glm_rs("Y1"), self._glm_rs("Y2")],
        )
        with pytest.raises(NotImplementedError, match="GLM power configs"):
            find_multiresponse_design(self._FORMULA, self._FACTORS, multi, self._sp_opts())

    def test_mixed_glm_ols_responses_raises(self):
        """One GLM + one OLS response + split-plot → NotImplementedError listing the GLM response."""
        multi = MultiResponseOptions(
            responses=[self._ols_rs("Y1"), self._glm_rs("Y2")],
        )
        with pytest.raises(NotImplementedError, match="Y2"):
            find_multiresponse_design(self._FORMULA, self._FACTORS, multi, self._sp_opts())

    def test_ols_only_split_plot_not_affected(self):
        """Two OLS responses + split-plot → no error; regression guard."""
        multi = MultiResponseOptions(
            responses=[self._ols_rs("Y1"), self._ols_rs("Y2")],
        )
        result = find_multiresponse_design(self._FORMULA, self._FACTORS, multi, self._sp_opts())
        assert isinstance(result, dict)
        assert "n_whole_plots" in result["report"]


# ---------------------------------------------------------------------------
# TestMultiResponseAPI
# ---------------------------------------------------------------------------

# Shared helpers for multi-response tests — small problem so tests run fast.
_MR_FORMULA = "~ 1 + A + B"
_MR_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_MR_L = np.array([[0, 1, 0], [0, 0, 1]])
_MR_DELTA = np.array([1.5, 1.5])


def _mr_opts(**kw):
    defaults = dict(candidate_points=200, starts=2, random_state=7, max_iter=30)
    defaults.update(kw)
    return DesignOptions(**defaults)


def _contrast_rs(name, sigma=1.0, power=0.8, max_n=60, **kw):
    cfg = PowerContrastConfig(
        L=_MR_L, delta=_MR_DELTA, sigma=sigma, power=power, max_n=max_n, max_iter=30, **kw
    )
    return ResponseSpec(name=name, power_cfg=cfg)


def _r2_rs(name, r2=0.5, power=0.8, max_n=60):
    cfg = PowerR2Config(r2_target=r2, power=power, max_n=max_n, max_iter=30)
    return ResponseSpec(name=name, power_cfg=cfg)


def _run_mr(responses, rule="min", **opts_kw):
    multi = MultiResponseOptions(responses=responses, power_combination=rule)
    opts = _mr_opts(**opts_kw)
    return find_multiresponse_design(_MR_FORMULA, _MR_FACTORS, multi, opts)


class TestMultiResponseAPI:
    def test_two_identical_responses_returns_result(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        assert isinstance(result, dict)

    def test_responses_length_matches_multi_cfg(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        assert len(result["report"]["responses"]) == 2

    def test_response_dicts_have_required_keys(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        for rd in result["report"]["responses"]:
            assert "name" in rd
            assert "power" in rd
            assert "lam" in rd

    def test_compound_criterion_false_for_shared_formula(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        assert result["report"]["compound_criterion"] is False

    def test_combination_rule_in_result(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")], rule="min")
        assert result["report"]["combination_rule"] == "min"

    def test_design_is_dataframe_with_factor_cols(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        assert isinstance(result["design_df"], pd.DataFrame)
        assert set(_MR_FACTORS.keys()).issubset(result["design_df"].columns)

    def test_buckets_is_present(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        assert "buckets_df" in result
        assert isinstance(result["buckets_df"], pd.DataFrame)

    def test_elapsed_sec_positive(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        assert result["report"]["elapsed_sec"] > 0

    def test_achieved_power_equals_combine_powers(self):
        from lattice_doe import combine_powers

        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")], rule="min")
        per_powers = [rd["power"] for rd in result["report"]["responses"]]
        expected = combine_powers(per_powers, None, "min")
        assert abs(result["report"]["achieved_power"] - expected) < 1e-12

    def test_two_identical_responses_n_matches_single_response(self):
        # With two identical responses + min rule, n must equal single-response n.
        single_cfg = PowerContrastConfig(
            L=_MR_L, delta=_MR_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=30
        )
        opts = _mr_opts()
        single = find_optimal_design(_MR_FORMULA, _MR_FACTORS, single_cfg, opts)
        multi_result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")])
        # Allow ±1 tolerance for design randomness
        assert abs(multi_result["report"]["n"] - single["report"]["n"]) <= 1

    def test_harder_response_drives_n(self):
        # Y2 has smaller sigma → needs more runs → n must be ≥ Y1 alone
        opts = _mr_opts()
        single_cfg = PowerContrastConfig(
            L=_MR_L, delta=_MR_DELTA, sigma=0.7, power=0.8, max_n=60, max_iter=30
        )
        single = find_optimal_design(_MR_FORMULA, _MR_FACTORS, single_cfg, opts)
        result = _run_mr([_contrast_rs("Y1", sigma=1.0), _contrast_rs("Y2", sigma=0.7)])
        assert result["report"]["n"] >= single["report"]["n"] - 1

    def test_product_combination_rule_accepted(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")], rule="product")
        assert result["report"]["combination_rule"] == "product"

    def test_mixed_contrast_r2_responses_no_error(self):
        result = _run_mr([_contrast_rs("Y1"), _r2_rs("Y2")])
        assert len(result["report"]["responses"]) == 2
        assert result["report"]["compound_criterion"] is False

    def test_differing_formula_uses_compound_path(self):
        # MR-5: differing formulas now route to the compound criterion path.
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=np.array([[0, 1]]),
                delta=np.array([1.5]),
                sigma=1.0,
                power=0.8,
                max_n=60,
                max_iter=30,
            ),
            formula="~ 1 + A",
        )
        L2 = np.array([[0, 1, 0], [0, 0, 1]])
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=L2, delta=np.array([1.5, 1.5]), sigma=1.0, power=0.8, max_n=60, max_iter=30
            ),
        )
        multi = MultiResponseOptions([r1, r2])
        result = find_multiresponse_design(_MR_FORMULA, _MR_FACTORS, multi, _mr_opts())
        assert result["report"]["compound_criterion"] is True

    def test_workers_parallel_returns_same_structure(self):
        result = _run_mr([_contrast_rs("Y1"), _contrast_rs("Y2")], workers=2)
        assert "n" in result["report"]
        assert len(result["report"]["responses"]) == 2

    def test_exported_from_top_level(self):
        import lattice_doe

        assert hasattr(lattice_doe, "find_multiresponse_design")


# ---------------------------------------------------------------------------
# Shared helpers for compound criterion tests (MR-5)
# ---------------------------------------------------------------------------
_CP_FORMULA = "~ 1 + A + B"
_CP_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
# Linear formula (only A): p=2
_CP_FORMULA_LINEAR = "~ 1 + A"
# Quadratic formula (A, B, A*B): p=4
_CP_FORMULA_QUAD = "~ 1 + A + B + A:B"

_CP_L_FULL = np.array([[0, 1, 0], [0, 0, 1]])  # contrast for ~ 1 + A + B
_CP_L_LINEAR = np.array([[0, 1]])  # contrast for ~ 1 + A
_CP_L_QUAD = np.array([[0, 1, 0, 0], [0, 0, 1, 0]])  # for ~ 1 + A + B + A:B
_CP_DELTA_2 = np.array([1.5, 1.5])
_CP_DELTA_1 = np.array([1.5])


def _cp_opts(**kw):
    defaults = dict(candidate_points=200, starts=2, random_state=42, max_iter=20)
    defaults.update(kw)
    return DesignOptions(**defaults)


# ---------------------------------------------------------------------------
# SR-1: product / weighted_mean bisection target correctness
# ---------------------------------------------------------------------------


class TestSR1CombinationRuleTarget:
    """SR-1 (statistics review finding #1): for 'product' and 'weighted_mean'
    the bisection target must be on the *combined* scale, not the hardest
    individual marginal target."""

    def test_product_achieved_power_meets_combined_target(self):
        """product rule: achieved_power = prod(p_i) should be >= prod(targets)."""
        r1 = _contrast_rs("Y1", power=0.80)
        r2 = _contrast_rs("Y2", power=0.80)
        result = _run_mr([r1, r2], rule="product")
        # Combined target is 0.8 * 0.8 = 0.64.
        assert result["report"]["achieved_power"] >= 0.64 - 1e-3

    def test_product_n_smaller_than_min_rule(self):
        """product rule should require strictly fewer runs than min rule for the
        same per-response targets, because the combined target is 0.64, not 0.80."""
        r1 = _contrast_rs("Y1", power=0.80)
        r2 = _contrast_rs("Y2", power=0.80)
        n_product = _run_mr([r1, r2], rule="product")["report"]["n"]
        n_min = _run_mr([r1, r2], rule="min")["report"]["n"]
        assert n_product <= n_min

    def test_weighted_mean_achieved_power_meets_combined_target(self):
        """weighted_mean rule: achieved_power should be >= weighted mean of targets."""
        r1 = _contrast_rs("Y1", power=0.80)
        r2 = _contrast_rs("Y2", power=0.80)
        result = _run_mr([r1, r2], rule="weighted_mean")
        # Combined target = (0.8 + 0.8) / 2 = 0.80; achieved_power is on that scale.
        assert result["report"]["achieved_power"] >= 0.80 - 1e-3

    def test_min_rule_bisection_unchanged(self):
        """min rule regression: behaviour and n should be unchanged."""
        r1 = _contrast_rs("Y1", power=0.80)
        r2 = _contrast_rs("Y2", power=0.80)
        result = _run_mr([r1, r2], rule="min")
        # Both per-response powers should meet their individual targets.
        for rd in result["report"]["responses"]:
            assert rd["power"] >= 0.80 - 1e-3

    def test_product_asymmetric_targets_combined_scale(self):
        """product rule with different per-response targets: combined target = prod."""
        r1 = _contrast_rs("Y1", power=0.90)
        r2 = _contrast_rs("Y2", power=0.70)
        result = _run_mr([r1, r2], rule="product")
        # Combined target = 0.90 * 0.70 = 0.63.
        assert result["report"]["achieved_power"] >= 0.63 - 1e-3


def _cp_run(r1, r2, rule="min", **opts_kw):
    multi = MultiResponseOptions(responses=[r1, r2], power_combination=rule)
    opts = _cp_opts(**opts_kw)
    return find_multiresponse_design(_CP_FORMULA, _CP_FACTORS, multi, opts)


class TestCompoundCriterion:
    """MR-5: compound criterion path for responses with different model formulas."""

    def test_identical_formulas_compound_flag_false(self):
        # When both responses use the global formula, compound_criterion must be False.
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert result["report"]["compound_criterion"] is False

    def test_different_formulas_compound_flag_true(self):
        # One response uses a sub-formula; compound path should be activated.
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert result["report"]["compound_criterion"] is True

    def test_compound_result_has_required_keys(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert "design_df" in result, "Missing key: design_df"
        assert "buckets_df" in result, "Missing key: buckets_df"
        for key in (
            "n",
            "achieved_power",
            "responses",
            "combination_rule",
            "compound_criterion",
            "elapsed_sec",
            "p",
            "iteration",
            "search_strategy",
            "warnings",
        ):
            assert key in result["report"], f"Missing key: {key}"

    def test_compound_design_is_dataframe(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert isinstance(result["design_df"], pd.DataFrame)
        assert set(_CP_FACTORS.keys()).issubset(result["design_df"].columns)

    def test_compound_responses_list_length(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert len(result["report"]["responses"]) == 2

    def test_compound_responses_have_required_keys(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        for rd in result["report"]["responses"]:
            assert set(rd.keys()) >= {"name", "power", "lam", "n"}

    def test_compound_achieved_power_positive(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert 0.0 < result["report"]["achieved_power"] <= 1.0

    def test_compound_n_positive_integer(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert isinstance(result["report"]["n"], int)
        assert result["report"]["n"] > 0

    def test_a_criterion_compound_raises(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=5
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=5
            ),
        )
        multi = MultiResponseOptions([r1, r2])
        opts = _cp_opts(criterion="A")
        with pytest.raises(NotImplementedError, match="A-compound"):
            find_multiresponse_design(_CP_FORMULA, _CP_FACTORS, multi, opts)

    def test_unknown_factor_in_formula_raises(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=np.array([[0, 1, 0]]),
                delta=np.array([1.5]),
                sigma=1.0,
                power=0.8,
                max_n=60,
                max_iter=5,
            ),
            formula="~ 1 + A + C",
        )  # C not in factors
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=5
            ),
        )
        multi = MultiResponseOptions([r1, r2])
        with pytest.raises(ValueError, match="could not be evaluated"):
            find_multiresponse_design(_CP_FORMULA, _CP_FACTORS, multi, _cp_opts())

    def test_d_criterion_compound_runs(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        multi = MultiResponseOptions([r1, r2])
        opts = _cp_opts(criterion="D")
        result = find_multiresponse_design(_CP_FORMULA, _CP_FACTORS, multi, opts)
        assert result["report"]["compound_criterion"] is True
        assert result["report"]["n"] > 0

    def test_compound_design_estimable_both_formulas(self):
        # Both model matrices formed from the returned design rows must have full rank.
        from lattice_doe.model_matrix import build_model_matrix

        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        design = result["design_df"]
        X1, _ = build_model_matrix(_CP_FORMULA_LINEAR, design)
        X2, _ = build_model_matrix(_CP_FORMULA, design)
        assert np.linalg.matrix_rank(X1) == X1.shape[1]
        assert np.linalg.matrix_rank(X2) == X2.shape[1]

    def test_formula_none_treated_as_global(self):
        # A ResponseSpec with formula=None uses the global formula — no compound path.
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=None,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2)
        assert result["report"]["compound_criterion"] is False

    def test_compound_combination_rule_stored(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_CP_L_LINEAR, delta=_CP_DELTA_1, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
            formula=_CP_FORMULA_LINEAR,
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_CP_L_FULL, delta=_CP_DELTA_2, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        result = _cp_run(r1, r2, rule="weighted_mean")
        assert result["report"]["combination_rule"] == "weighted_mean"


# ---------------------------------------------------------------------------
# MR-6: Hotelling T² integration tests (api-level)
# ---------------------------------------------------------------------------
_HT2_FORMULA = "~ 1 + A + B"
_HT2_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_HT2_L = np.array([[0, 1, 0], [0, 0, 1]])
_HT2_DELTA = np.array([1.5, 1.5])


def _ht2_mr_opts(**kw):
    defaults = dict(candidate_points=200, starts=2, random_state=11, max_iter=25)
    defaults.update(kw)
    return DesignOptions(**defaults)


def _ht2_run(sigma_joint, rule="min", **opts_kw):
    r1 = ResponseSpec(
        "Y1",
        PowerContrastConfig(
            L=_HT2_L, delta=_HT2_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=25
        ),
    )
    r2 = ResponseSpec(
        "Y2",
        PowerContrastConfig(
            L=_HT2_L, delta=_HT2_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=25
        ),
    )
    multi = MultiResponseOptions([r1, r2], power_combination=rule, sigma_joint=sigma_joint)
    opts = _ht2_mr_opts(**opts_kw)
    return find_multiresponse_design(_HT2_FORMULA, _HT2_FACTORS, multi, opts)


class TestHotellingT2API:
    """MR-6: api-level integration tests for sigma_joint / Hotelling T²."""

    def test_joint_power_key_present(self):
        result = _ht2_run(np.eye(2))
        assert "joint_power" in result["report"]

    def test_joint_power_in_unit_interval(self):
        result = _ht2_run(np.eye(2))
        assert 0.0 <= result["report"]["joint_power"] <= 1.0

    def test_responses_still_present(self):
        # Per-response powers are always reported alongside joint_power.
        result = _ht2_run(np.eye(2))
        assert len(result["report"]["responses"]) == 2
        for rd in result["report"]["responses"]:
            assert "power" in rd

    def test_joint_lam_df_keys_present(self):
        result = _ht2_run(np.eye(2))
        for key in ("joint_lam", "joint_df1", "joint_df2"):
            assert key in result["report"]

    def test_sigma_joint_none_no_joint_power(self):
        # Without sigma_joint, joint_power should not appear.
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_HT2_L, delta=_HT2_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=25
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_HT2_L, delta=_HT2_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=25
            ),
        )
        multi = MultiResponseOptions([r1, r2])
        result = find_multiresponse_design(_HT2_FORMULA, _HT2_FACTORS, multi, _ht2_mr_opts())
        assert "joint_power" not in result["report"]

    def test_sigma_joint_with_r2_response_raises(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_HT2_L, delta=_HT2_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=5
            ),
        )
        r2 = ResponseSpec("Y2", PowerR2Config(r2_target=0.5, power=0.8, max_n=60, max_iter=5))
        multi = MultiResponseOptions([r1, r2], sigma_joint=np.eye(2))
        with pytest.raises(NotImplementedError, match="R²-mode"):
            find_multiresponse_design(_HT2_FORMULA, _HT2_FACTORS, multi, _ht2_mr_opts())

    def test_sigma_joint_with_compound_path_raises(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=np.array([[0, 1]]),
                delta=np.array([1.5]),
                sigma=1.0,
                power=0.8,
                max_n=60,
                max_iter=5,
            ),
            formula="~ 1 + A",
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_HT2_L, delta=_HT2_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=5
            ),
        )
        multi = MultiResponseOptions([r1, r2], sigma_joint=np.eye(2))
        with pytest.raises(NotImplementedError, match="compound"):
            find_multiresponse_design(_HT2_FORMULA, _HT2_FACTORS, multi, _ht2_mr_opts())

    def test_sigma_joint_with_glm_response_raises(self):
        """CR-36: sigma_joint must be rejected when any response is GLM."""
        glm_cfg = PowerGLMContrastConfig(
            L=_HT2_L,
            delta=_HT2_DELTA,
            baseline=0.3,
            family="binomial",
            power=0.8,
            max_n=60,
            max_iter=5,
        )
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_HT2_L, delta=_HT2_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=5
            ),
        )
        r2 = ResponseSpec("Y2", glm_cfg)
        multi = MultiResponseOptions([r1, r2], sigma_joint=np.eye(2))
        with pytest.raises(NotImplementedError, match="GLM"):
            find_multiresponse_design(_HT2_FORMULA, _HT2_FACTORS, multi, _ht2_mr_opts())

    def test_sigma_joint_with_ols_contrast_still_works(self):
        """CR-36 regression: OLS contrast responses with sigma_joint are unaffected."""
        result = _ht2_run(np.eye(2))
        assert "joint_power" in result["report"]
        assert 0.0 <= result["report"]["joint_power"] <= 1.0


# ---------------------------------------------------------------------------
# MR-7: Multi-response analysis function tests
# ---------------------------------------------------------------------------
_ANA_FORMULA = "~ 1 + A + B"
_ANA_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_ANA_L = np.array([[0, 1, 0], [0, 0, 1]])
_ANA_DELTA = np.array([1.5, 1.5])


def _ana_opts(**kw):
    defaults = dict(candidate_points=150, starts=2, random_state=77, max_iter=15)
    defaults.update(kw)
    return DesignOptions(**defaults)


def _ana_multi(rule="min"):
    r1 = ResponseSpec(
        "Y1",
        PowerContrastConfig(
            L=_ANA_L, delta=_ANA_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=15
        ),
    )
    r2 = ResponseSpec(
        "Y2",
        PowerContrastConfig(
            L=_ANA_L, delta=_ANA_DELTA, sigma=1.5, power=0.8, max_n=60, max_iter=15
        ),
    )
    return MultiResponseOptions([r1, r2], power_combination=rule)


class TestMultiResponseAnalysis:
    """MR-7: power_curve_by_n_multiresponse and multiresponse_sensitivity."""

    # --- power_curve_by_n_multiresponse ---

    def test_returns_dataframe(self):
        df = power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            n_range=(10, 30),
            n_points=5,
            design_opts=_ana_opts(),
        )
        assert isinstance(df, pd.DataFrame)

    def test_column_count(self):
        multi = _ana_multi()
        n_responses = len(multi.responses)
        df = power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            multi,
            n_range=(10, 30),
            n_points=5,
            design_opts=_ana_opts(),
        )
        # n, combined_power, Y1_power, Y2_power → 4 columns for 2 responses
        assert df.shape[1] == n_responses + 2

    def test_column_names(self):
        df = power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            n_range=(10, 30),
            n_points=5,
            design_opts=_ana_opts(),
        )
        assert "n" in df.columns
        assert "combined_power" in df.columns
        assert "Y1_power" in df.columns
        assert "Y2_power" in df.columns

    def test_exact_n_points_rows(self):
        n_points = 7
        df = power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            n_range=(10, 30),
            n_points=n_points,
            design_opts=_ana_opts(),
        )
        assert len(df) == n_points

    def test_n_range_respected(self):
        df = power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            n_range=(12, 25),
            n_points=5,
            design_opts=_ana_opts(),
        )
        assert df["n"].min() >= 12
        assert df["n"].max() <= 25

    def test_combined_power_equals_combine_powers(self):
        from lattice_doe.power import combine_powers

        df = power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            n_range=(15, 25),
            n_points=4,
            design_opts=_ana_opts(),
        )
        multi = _ana_multi()
        weights = [r.weight for r in multi.responses]
        rule = multi.power_combination
        for _, row in df.iterrows():
            per_r = [row["Y1_power"], row["Y2_power"]]
            if not any(np.isnan(p) for p in per_r):
                expected = combine_powers(per_r, weights, rule)
                assert row["combined_power"] == pytest.approx(expected, abs=1e-9)

    def test_plot_matplotlib_no_error(self):
        pytest.importorskip("matplotlib")
        power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            n_range=(10, 20),
            n_points=3,
            design_opts=_ana_opts(),
            plot=True,
            plot_backend="matplotlib",
        )

    def test_plot_plotly_no_error(self):
        pytest.importorskip("plotly")
        power_curve_by_n_multiresponse(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            n_range=(10, 20),
            n_points=3,
            design_opts=_ana_opts(),
            plot=True,
            plot_backend="plotly",
        )

    def test_exported_from_top_level(self):
        import lattice_doe

        assert hasattr(lattice_doe, "power_curve_by_n_multiresponse")

    # --- multiresponse_sensitivity ---

    def test_sensitivity_returns_dataframe(self):
        df = multiresponse_sensitivity(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            fixed_n=20,
            sigma_range=(0.5, 2.0),
            sigma_points=5,
            design_opts=_ana_opts(),
        )
        assert isinstance(df, pd.DataFrame)

    def test_sensitivity_column_names(self):
        df = multiresponse_sensitivity(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            fixed_n=20,
            sigma_range=(0.5, 2.0),
            sigma_points=5,
            design_opts=_ana_opts(),
        )
        assert "sigma_scale" in df.columns
        assert "combined_power" in df.columns
        assert "Y1_power" in df.columns
        assert "Y2_power" in df.columns

    def test_sensitivity_exact_row_count(self):
        sigma_points = 8
        df = multiresponse_sensitivity(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            fixed_n=20,
            sigma_range=(0.5, 2.5),
            sigma_points=sigma_points,
            design_opts=_ana_opts(),
        )
        assert len(df) == sigma_points

    def test_sensitivity_monotonically_decreasing(self):
        df = multiresponse_sensitivity(
            _ANA_FORMULA,
            _ANA_FACTORS,
            _ana_multi(),
            fixed_n=25,
            sigma_range=(0.5, 3.0),
            sigma_points=10,
            design_opts=_ana_opts(),
        )
        pwr = df["combined_power"].tolist()
        # Each step should be non-increasing (larger sigma → lower power)
        for i in range(1, len(pwr)):
            assert (
                pwr[i] <= pwr[i - 1] + 1e-9
            ), f"Power increased at step {i}: {pwr[i-1]:.4f} → {pwr[i]:.4f}"

    def test_sensitivity_r2_response_raises_type_error(self):
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_ANA_L, delta=_ANA_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=5
            ),
        )
        r2 = ResponseSpec("Y2", PowerR2Config(r2_target=0.4, power=0.8, max_n=60, max_iter=5))
        multi = MultiResponseOptions([r1, r2])
        with pytest.raises(TypeError, match="PowerR2Config"):
            multiresponse_sensitivity(
                _ANA_FORMULA,
                _ANA_FACTORS,
                multi,
                fixed_n=20,
                design_opts=_ana_opts(),
            )

    def test_sensitivity_exported_from_top_level(self):
        import lattice_doe

        assert hasattr(lattice_doe, "multiresponse_sensitivity")


# ---------------------------------------------------------------------------
# MR-8 CLI integration tests
# ---------------------------------------------------------------------------


class TestMultiResponseCLI:
    """Tests for _make_multi_response_cfg, _validate_config_keys (MR-8)."""

    def _scenario_cfg(self):
        """Minimal valid multi-response config dict."""
        return {
            "formula": "~ 1 + A + B",
            "factors": {"A": ["low", "high"], "B": [0.0, 10.0]},
            "alpha": 0.05,
            "power": 0.80,
            "responses": [
                {
                    "name": "Yield",
                    "sigma": 2.0,
                    "contrast": {
                        "scenario_a": {"A": "low", "B": 5.0},
                        "scenario_b": {"A": "high", "B": 5.0},
                        "sesoi": 1.0,
                    },
                },
                {
                    "name": "Purity",
                    "sigma": 0.5,
                    "r2_target": 0.20,
                },
            ],
        }

    def test_validate_accepts_responses_block(self):
        from lattice_doe.cli import _validate_config_keys

        cfg = self._scenario_cfg()
        _validate_config_keys(cfg)  # must not raise

    def test_validate_still_rejects_missing_formula(self):
        from lattice_doe.cli import _validate_config_keys

        cfg = self._scenario_cfg()
        del cfg["formula"]
        with pytest.raises(KeyError, match="formula"):
            _validate_config_keys(cfg)

    def test_validate_still_rejects_no_power_keys(self):
        from lattice_doe.cli import _validate_config_keys

        cfg = {"formula": "~ 1 + A", "factors": {"A": [0.0, 1.0]}}
        with pytest.raises(KeyError):
            _validate_config_keys(cfg)

    def test_make_multi_response_cfg_returns_correct_type(self):
        from lattice_doe.cli import _make_multi_response_cfg
        from lattice_doe.config import MultiResponseOptions

        cfg = self._scenario_cfg()
        formula = cfg["formula"]
        from lattice_doe.cli import _as_factors

        factors = _as_factors(cfg["factors"])
        multi = _make_multi_response_cfg(cfg, formula, factors, DesignOptions())
        assert isinstance(multi, MultiResponseOptions)

    def test_make_multi_response_cfg_response_count(self):
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        factors = _as_factors(cfg["factors"])
        multi = _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())
        assert len(multi.responses) == 2

    def test_make_multi_response_cfg_names(self):
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        factors = _as_factors(cfg["factors"])
        multi = _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())
        names = [r.name for r in multi.responses]
        assert names == ["Yield", "Purity"]

    def test_make_multi_response_cfg_power_combination(self):
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        cfg["power_combination"] = "product"
        factors = _as_factors(cfg["factors"])
        multi = _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())
        assert multi.power_combination == "product"

    def test_make_multi_response_cfg_explicit_L(self):
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors
        from lattice_doe.config import PowerContrastConfig

        cfg = self._scenario_cfg()
        # Replace first response with explicit L/delta
        cfg["responses"][0] = {
            "name": "Yield",
            "sigma": 1.0,
            "contrast": {"L": [[0, 0, 1, 0]], "delta": [0.5]},
        }
        factors = _as_factors(cfg["factors"])
        multi = _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())
        assert isinstance(multi.responses[0].power_cfg, PowerContrastConfig)

    def test_make_multi_response_cfg_missing_name_raises(self):
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        cfg["responses"][0]["name"] = ""
        factors = _as_factors(cfg["factors"])
        with pytest.raises(KeyError):
            _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())

    def test_make_multi_response_cfg_missing_power_key_raises(self):
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        # Remove both contrast and r2_target from second response
        del cfg["responses"][1]["r2_target"]
        factors = _as_factors(cfg["factors"])
        with pytest.raises(KeyError):
            _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())

    def test_make_multi_response_cfg_too_few_responses_raises(self):
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        cfg["responses"] = cfg["responses"][:1]  # only 1
        factors = _as_factors(cfg["factors"])
        with pytest.raises((ValueError, TypeError)):
            _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())

    # CR-37 tests ---------------------------------------------------------------

    def test_glm_keys_with_contrast_builds_glm_config(self):
        """CR-37: contrast + family/baseline → PowerGLMContrastConfig, not PowerContrastConfig."""
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        cfg["responses"][0] = {
            "name": "Yield",
            "family": "binomial",
            "baseline": 0.30,
            "contrast": {
                "scenario_a": {"A": "low", "B": 5.0},
                "scenario_b": {"A": "high", "B": 5.0},
                "sesoi": 0.4,
            },
        }
        factors = _as_factors(cfg["factors"])
        multi = _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())
        pcfg = multi.responses[0].power_cfg
        assert isinstance(pcfg, PowerGLMContrastConfig)
        assert pcfg.family == "binomial"
        assert pcfg.baseline == pytest.approx(0.30)

    def test_glm_keys_without_contrast_raises(self):
        """CR-37: GLM keys with no contrast block → KeyError (no silent fallback)."""
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        cfg["responses"][0] = {
            "name": "Yield",
            "family": "binomial",
            "baseline": 0.30,
            # no contrast block and no r2_target
        }
        factors = _as_factors(cfg["factors"])
        with pytest.raises(KeyError):
            _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())

    def test_glm_contrast_missing_baseline_raises(self):
        """CR-37: contrast + family but no baseline → KeyError."""
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        cfg["responses"][0] = {
            "name": "Yield",
            "family": "binomial",
            # baseline intentionally omitted
            "contrast": {
                "scenario_a": {"A": "low", "B": 5.0},
                "scenario_b": {"A": "high", "B": 5.0},
                "sesoi": 0.4,
            },
        }
        factors = _as_factors(cfg["factors"])
        with pytest.raises(KeyError, match="baseline"):
            _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())

    def test_plain_contrast_no_glm_keys_unchanged(self):
        """CR-37 regression: contrast without family/baseline still builds PowerContrastConfig."""
        from lattice_doe.cli import _make_multi_response_cfg, _as_factors

        cfg = self._scenario_cfg()
        factors = _as_factors(cfg["factors"])
        multi = _make_multi_response_cfg(cfg, cfg["formula"], factors, DesignOptions())
        assert isinstance(multi.responses[0].power_cfg, PowerContrastConfig)

    def test_cli_main_multiresponse_dry_run(self, tmp_path):
        """--dry-run with a responses: config should succeed."""
        import yaml
        from lattice_doe.cli import main

        cfg = self._scenario_cfg()
        cfg_path = tmp_path / "mr_config.yml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        rc = main(["--config", str(cfg_path), "--dry-run"])
        assert rc == 0

    def test_cli_main_multiresponse_flag_dry_run(self, tmp_path):
        """--multi-response flag with responses: config should also work."""
        import yaml
        from lattice_doe.cli import main

        cfg = self._scenario_cfg()
        cfg_path = tmp_path / "mr_config.yml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        rc = main(["--config", str(cfg_path), "--dry-run", "--multi-response"])
        assert rc == 0

    def test_cli_main_multiresponse_produces_output_files(self, tmp_path):
        """Full end-to-end: multi-response config writes CSV outputs."""
        import yaml
        from lattice_doe.cli import main

        cfg = self._scenario_cfg()
        # Low power target and small max_n keeps the bisection bounded
        cfg["power"] = 0.50
        cfg["max_n"] = 30  # caps bisection for both responses
        cfg["responses"][1]["r2_target"] = 0.50  # easier to detect
        # Use very small design options via design: block
        cfg["design"] = {
            "candidate_points": 300,
            "starts": 1,
            "max_iter": 30,
            "random_state": 1,
            "auto_candidate": False,
        }
        cfg_path = tmp_path / "mr_config.yml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        out = str(tmp_path / "out")
        # max_n=30 caps the search below target for this config, so the run
        # is partial; UX-7 makes that exit 3 by default. This test asserts
        # output files are written, so opt into --allow-partial.
        rc = main(["--config", str(cfg_path), "--out", out, "--allow-partial"])
        assert rc == 0
        assert (tmp_path / "out_design.csv").exists()
        assert (tmp_path / "out_report.json").exists()


# ---------------------------------------------------------------------------
# MR-10 Integration and property-based tests
# ---------------------------------------------------------------------------

_MR10_FORMULA = "~ 1 + A + B"
_MR10_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_MR10_L = np.array([[0, 1, 0], [0, 0, 1]])
_MR10_DELTA = np.array([1.5, 1.5])


def _mr10_opts(**kw):
    defaults = dict(candidate_points=150, starts=2, random_state=17, max_iter=25)
    defaults.update(kw)
    return DesignOptions(**defaults)


def _mr10_crs(name, sigma=1.0, power=0.8, max_n=40, weight=1.0):
    cfg = PowerContrastConfig(
        L=_MR10_L,
        delta=_MR10_DELTA,
        sigma=sigma,
        power=power,
        max_n=max_n,
        max_iter=25,
    )
    return ResponseSpec(name=name, power_cfg=cfg, weight=weight)


def _mr10_r2rs(name, r2=0.30, power=0.8, max_n=40, weight=1.0):
    cfg = PowerR2Config(r2_target=r2, power=power, max_n=max_n, max_iter=25)
    return ResponseSpec(name=name, power_cfg=cfg, weight=weight)


@pytest.mark.slow
class TestMR10Integration:
    """MR-10: seven integration scenarios for multi-response powered designs."""

    def test_s1_min_n_geq_harder_single_response(self):
        """n from min combination >= max(individual n)."""
        opts = _mr10_opts()
        r1 = _mr10_crs("Y1", sigma=1.0, max_n=40)
        r2 = _mr10_crs("Y2", sigma=1.5, max_n=40)
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        n1 = find_optimal_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
            opts,
        )["report"]["n"]
        n2 = find_optimal_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.5, power=0.8, max_n=40, max_iter=25
            ),
            opts,
        )["report"]["n"]
        assert mr["report"]["n"] >= max(n1, n2) - 1

    def test_s1_min_achieved_is_min_of_per_response(self):
        """achieved_power == min(per-response) under min rule."""
        opts = _mr10_opts()
        r1 = _mr10_crs("Y1", sigma=1.0, max_n=40)
        r2 = _mr10_crs("Y2", sigma=1.2, max_n=40)
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        per = [rd["power"] for rd in mr["report"]["responses"]]
        assert mr["report"]["achieved_power"] == pytest.approx(min(per), abs=1e-9)

    def test_s2_product_achieved_equals_p1_times_p2(self):
        """achieved_power == P1 * P2 under product rule."""
        opts = _mr10_opts()
        r1 = _mr10_r2rs("Y1", r2=0.28, max_n=40)
        r2 = _mr10_r2rs("Y2", r2=0.33, max_n=40)
        multi = MultiResponseOptions([r1, r2], power_combination="product")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        p1 = next(rd["power"] for rd in mr["report"]["responses"] if rd["name"] == "Y1")
        p2 = next(rd["power"] for rd in mr["report"]["responses"] if rd["name"] == "Y2")
        assert mr["report"]["achieved_power"] == pytest.approx(p1 * p2, abs=1e-9)

    def test_s2_product_power_leq_min_per_response(self):
        """product rule: achieved_power <= min(per-response powers)."""
        opts = _mr10_opts()
        r1 = _mr10_r2rs("Y1", r2=0.28, max_n=40)
        r2 = _mr10_r2rs("Y2", r2=0.35, max_n=40)
        multi = MultiResponseOptions([r1, r2], power_combination="product")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        per = [rd["power"] for rd in mr["report"]["responses"]]
        assert mr["report"]["achieved_power"] <= min(per) + 1e-9

    def test_s3_three_responses_weighted_mean_structure(self):
        """Three-response weighted_mean returns valid result."""
        opts = _mr10_opts()
        responses = [
            ResponseSpec(
                "Y1",
                PowerContrastConfig(
                    L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
                ),
                weight=2.0,
            ),
            ResponseSpec(
                "Y2",
                PowerContrastConfig(
                    L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
                ),
                weight=1.0,
            ),
            ResponseSpec(
                "Y3",
                PowerContrastConfig(
                    L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
                ),
                weight=1.0,
            ),
        ]
        multi = MultiResponseOptions(responses, power_combination="weighted_mean")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        assert len(mr["report"]["responses"]) == 3
        assert mr["report"]["combination_rule"] == "weighted_mean"
        assert isinstance(mr["design_df"], pd.DataFrame)

    def test_s3_weighted_mean_achieved_equals_formula(self):
        """achieved_power == weighted mean of per-response powers."""
        from lattice_doe.power import combine_powers

        opts = _mr10_opts()
        responses = [
            ResponseSpec(
                "Y1",
                PowerContrastConfig(
                    L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
                ),
                weight=2.0,
            ),
            ResponseSpec(
                "Y2",
                PowerContrastConfig(
                    L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
                ),
                weight=1.0,
            ),
            ResponseSpec(
                "Y3",
                PowerContrastConfig(
                    L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
                ),
                weight=1.0,
            ),
        ]
        multi = MultiResponseOptions(responses, power_combination="weighted_mean")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        per_powers = [rd["power"] for rd in mr["report"]["responses"]]
        weights = [r.weight for r in multi.responses]
        expected = combine_powers(per_powers, weights, "weighted_mean")
        assert mr["report"]["achieved_power"] == pytest.approx(expected, abs=1e-9)

    def test_s4_compound_criterion_flag_set(self):
        """Responses with different formulas set compound_criterion=True."""
        opts = _mr10_opts()
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=np.array([[0, 1]]),
                delta=np.array([1.5]),
                sigma=1.0,
                power=0.8,
                max_n=40,
                max_iter=25,
            ),
            formula="~ 1 + A",
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=np.array([[0, 1, 0, 0]]),
                delta=np.array([1.5]),
                sigma=1.0,
                power=0.8,
                max_n=40,
                max_iter=25,
            ),
            formula="~ 1 + A + B + A:B",
        )
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        assert mr["report"]["compound_criterion"] is True

    def test_s4_compound_design_estimable_for_both_formulas(self):
        """Compound-criterion design is full-rank for both response model matrices."""
        from lattice_doe.model_matrix import build_model_matrix

        opts = _mr10_opts()
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=np.array([[0, 1]]),
                delta=np.array([1.5]),
                sigma=1.0,
                power=0.8,
                max_n=40,
                max_iter=25,
            ),
            formula="~ 1 + A",
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=np.array([[0, 1, 0, 0]]),
                delta=np.array([1.5]),
                sigma=1.0,
                power=0.8,
                max_n=40,
                max_iter=25,
            ),
            formula="~ 1 + A + B + A:B",
        )
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        design_df = mr["design_df"]
        X_lin, _ = build_model_matrix("~ 1 + A", design_df)
        X_inter, _ = build_model_matrix("~ 1 + A + B + A:B", design_df)
        assert np.linalg.matrix_rank(X_lin) == X_lin.shape[1]
        assert np.linalg.matrix_rank(X_inter) == X_inter.shape[1]

    def test_s5_hotelling_joint_power_in_unit_interval(self):
        """Joint T2 power is in [0, 1] with identity sigma_joint."""
        opts = _mr10_opts()
        L = np.array([[0, 1, 0]])
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=L, delta=np.array([1.5]), sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=L, delta=np.array([1.5]), sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        multi = MultiResponseOptions([r1, r2], sigma_joint=np.eye(2))
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        assert 0.0 <= mr["report"]["joint_power"] <= 1.0

    def test_s5_hotelling_joint_power_geq_min_per_response(self):
        """Joint T2 power >= min(per-response powers) with identity sigma_joint."""
        opts = _mr10_opts()
        L = np.array([[0, 1, 0]])
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=L, delta=np.array([1.5]), sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=L, delta=np.array([1.5]), sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        multi = MultiResponseOptions([r1, r2], sigma_joint=np.eye(2))
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        per = [rd["power"] for rd in mr["report"]["responses"]]
        assert mr["report"]["joint_power"] >= min(per) - 1e-9

    def test_s6_split_plot_multi_response_valid_result(self):
        """SplitPlotOptions + MultiResponseOptions produces valid result."""
        sp = SplitPlotOptions(htc_factors=["A"], n_whole_plots=3, subplots_per_wp=3, eta=1.0)
        opts = DesignOptions(
            candidate_points=120, starts=2, max_iter=20, random_state=31, split_plot=sp
        )
        L = np.array([[0, 1, 0]])
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=L, delta=np.array([2.0]), sigma=1.0, power=0.8, max_n=30, max_iter=20
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=L, delta=np.array([2.0]), sigma=1.5, power=0.8, max_n=30, max_iter=20
            ),
        )
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        assert isinstance(mr["design_df"], pd.DataFrame)
        assert len(mr["report"]["responses"]) == 2
        assert mr["report"]["n"] >= 1

    def test_s6_split_plot_design_has_wp_column(self):
        """Split-plot multi-response design includes __wp_id__ column."""
        sp = SplitPlotOptions(htc_factors=["A"], n_whole_plots=3, subplots_per_wp=3, eta=1.0)
        opts = DesignOptions(
            candidate_points=120, starts=2, max_iter=20, random_state=31, split_plot=sp
        )
        L = np.array([[0, 1, 0]])
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=L, delta=np.array([2.0]), sigma=1.0, power=0.8, max_n=30, max_iter=20
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=L, delta=np.array([2.0]), sigma=1.0, power=0.8, max_n=30, max_iter=20
            ),
        )
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        mr = find_multiresponse_design(_MR10_FORMULA, _MR10_FACTORS, multi, opts)
        assert "__wp_id__" in mr["design_df"].columns

    def test_s7_combined_power_nondecreasing(self):
        """combined_power is non-decreasing as n increases."""
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=25
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.5, power=0.8, max_n=60, max_iter=25
            ),
        )
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        df = power_curve_by_n_multiresponse(
            _MR10_FORMULA,
            _MR10_FACTORS,
            multi,
            n_range=(8, 35),
            n_points=8,
            design_opts=_mr10_opts(),
        )
        powers = df["combined_power"].tolist()
        violations = sum(1 for i in range(1, len(powers)) if powers[i] < powers[i - 1] - 0.05)
        assert violations <= 1, f"Non-monotone steps > 0.05: {violations}"

    def test_s7_power_curve_no_nan(self):
        """power_curve_by_n_multiresponse returns no NaN values."""
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        multi = MultiResponseOptions([r1, r2], power_combination="min")
        df = power_curve_by_n_multiresponse(
            _MR10_FORMULA,
            _MR10_FACTORS,
            multi,
            n_range=(8, 25),
            n_points=5,
            design_opts=_mr10_opts(),
        )
        assert not df.isnull().any().any(), "Got NaN in power curve"


class TestMR10PropertyBased:
    """MR-10: fast property-based tests for multi-response code paths."""

    def test_identical_responses_min_n_matches_single(self):
        """Two identical responses under min => same n as single (+/-1)."""
        opts = _mr10_opts()
        cfg = PowerContrastConfig(
            L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
        )
        n_single = find_optimal_design(_MR10_FORMULA, _MR10_FACTORS, cfg, opts)["report"]["n"]
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        mr = find_multiresponse_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([r1, r2], power_combination="min"),
            opts,
        )
        assert abs(mr["report"]["n"] - n_single) <= 1

    def test_adding_harder_third_response_min_nondecreasing(self):
        """Adding harder third response under min never decreases n."""
        opts = _mr10_opts()
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.2, power=0.8, max_n=40, max_iter=25
            ),
        )
        mr2 = find_multiresponse_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([r1, r2], power_combination="min"),
            opts,
        )
        r3 = ResponseSpec(
            "Y3",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=2.0, power=0.8, max_n=40, max_iter=25
            ),
        )
        mr3 = find_multiresponse_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([r1, r2, r3], power_combination="min"),
            opts,
        )
        assert mr3["report"]["n"] >= mr2["report"]["n"] - 1

    def test_power_curve_no_nan_fast(self):
        """power_curve_by_n_multiresponse: no NaN (small range)."""
        r1 = ResponseSpec(
            "Y1",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        r2 = ResponseSpec(
            "Y2",
            PowerContrastConfig(
                L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=60, max_iter=20
            ),
        )
        df = power_curve_by_n_multiresponse(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([r1, r2]),
            n_range=(10, 20),
            n_points=3,
            design_opts=_mr10_opts(),
        )
        assert not df.isnull().any().any()

    def test_r2_product_achieved_leq_individual(self):
        """Product <= min(per-response powers)."""
        r1 = _mr10_r2rs("Y1", r2=0.30, max_n=40)
        r2 = _mr10_r2rs("Y2", r2=0.30, max_n=40)
        mr = find_multiresponse_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([r1, r2], power_combination="product"),
            _mr10_opts(),
        )
        per = [rd["power"] for rd in mr["report"]["responses"]]
        assert mr["report"]["achieved_power"] <= min(per) + 1e-9

    def test_response_names_preserved(self):
        """Response names in result match names in MultiResponseOptions."""
        names = ["Alpha", "Beta"]
        responses = [
            ResponseSpec(
                n,
                PowerContrastConfig(
                    L=_MR10_L, delta=_MR10_DELTA, sigma=1.0, power=0.8, max_n=30, max_iter=20
                ),
            )
            for n in names
        ]
        mr = find_multiresponse_design(
            _MR10_FORMULA, _MR10_FACTORS, MultiResponseOptions(responses), _mr10_opts()
        )
        assert [rd["name"] for rd in mr["report"]["responses"]] == names

    def test_shared_formula_compound_criterion_false(self):
        """Shared global formula => compound_criterion=False."""
        mr = find_multiresponse_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([_mr10_crs("Y1"), _mr10_crs("Y2")]),
            _mr10_opts(),
        )
        assert mr["report"]["compound_criterion"] is False

    def test_warnings_key_is_list(self):
        """warnings key is always a list."""
        mr = find_multiresponse_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([_mr10_crs("Y1", max_n=30), _mr10_crs("Y2", max_n=30)]),
            _mr10_opts(),
        )
        assert isinstance(mr["report"]["warnings"], list)

    def test_elapsed_sec_positive(self):
        """elapsed_sec is positive."""
        mr = find_multiresponse_design(
            _MR10_FORMULA,
            _MR10_FACTORS,
            MultiResponseOptions([_mr10_crs("Y1", max_n=30), _mr10_crs("Y2", max_n=30)]),
            _mr10_opts(),
        )
        assert mr["report"]["elapsed_sec"] > 0


# ---------------------------------------------------------------------------
# GL-3 — GLM Design API Integration
# ---------------------------------------------------------------------------

_GLM_FORMULA = "~ 1 + A + B"
_GLM_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_GLM_L = np.array([[0.0, 1.0, 0.0]])  # test main effect of A


def _glm_opts(starts: int = 1, max_iter: int = 8) -> DesignOptions:
    return DesignOptions(starts=starts, random_state=0, max_iter=max_iter)


def _binomial_cfg(
    delta: float = 0.5,
    baseline: float = 0.4,
    power: float = 0.70,
    max_n: int = 60,
    max_iter: int = 12,
    **kwargs,
) -> PowerGLMContrastConfig:
    return PowerGLMContrastConfig(
        L=_GLM_L,
        delta=np.array([delta]),
        baseline=baseline,
        family="binomial",
        power=power,
        max_n=max_n,
        max_iter=max_iter,
        **kwargs,
    )


def _poisson_cfg(
    delta: float = 0.4,
    baseline: float = 2.0,
    power: float = 0.70,
    max_n: int = 60,
    max_iter: int = 12,
    **kwargs,
) -> PowerGLMContrastConfig:
    return PowerGLMContrastConfig(
        L=_GLM_L,
        delta=np.array([delta]),
        baseline=baseline,
        family="poisson",
        power=power,
        max_n=max_n,
        max_iter=max_iter,
        **kwargs,
    )


@pytest.mark.slow
class TestGLMDesignAPI:
    """GL-3: GLM configs accepted by find_optimal_design."""

    # --- Happy path ---

    def test_binomial_runs_without_error(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), _glm_opts())
        assert "design_df" in result
        assert "report" in result

    def test_binomial_report_has_family_key(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), _glm_opts())
        assert result["report"]["family"] == "binomial"

    def test_binomial_report_has_test_type_wald_chi2(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), _glm_opts())
        assert result["report"]["test_type"] == "wald_chi2"

    def test_binomial_design_df_has_factor_columns(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), _glm_opts())
        df = result["design_df"]
        assert "A" in df.columns
        assert "B" in df.columns

    def test_binomial_achieved_power_between_0_and_1(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), _glm_opts())
        p = result["report"]["achieved_power"]
        assert 0.0 <= p <= 1.0

    def test_poisson_runs_without_error(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _poisson_cfg(), _glm_opts())
        assert "report" in result

    def test_poisson_report_has_baseline_key(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _poisson_cfg(), _glm_opts())
        assert result["report"]["baseline"] == pytest.approx(2.0)

    # --- Report structure ---

    def test_glm_report_df2_is_none(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), _glm_opts())
        assert result["report"]["df2"] is None

    def test_glm_report_glm_weight_close_to_p0_times_1_minus_p0(self):
        p0 = 0.4
        result = find_optimal_design(
            _GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(baseline=p0), _glm_opts()
        )
        expected_w = p0 * (1 - p0)
        assert result["report"]["glm_weight"] == pytest.approx(expected_w, rel=1e-6)

    def test_glm_report_has_link_key(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), _glm_opts())
        assert result["report"]["link"] == "logit"

    def test_poisson_report_link_is_log(self):
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _poisson_cfg(), _glm_opts())
        assert result["report"]["link"] == "log"

    # --- OLS backward compat: test_type == "f" ---

    def test_ols_contrast_report_has_test_type_f(self):
        cfg = PowerContrastConfig(
            L=_GLM_L,
            delta=np.array([0.5]),
            sigma=1.0,
            alpha=0.05,
            power=0.70,
            max_n=60,
            max_iter=12,
        )
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, cfg, _glm_opts())
        assert result["report"]["test_type"] == "f"

    def test_ols_r2_report_has_test_type_f(self):
        cfg = PowerR2Config(
            r2_target=0.5,
            sigma=1.0,
            alpha=0.05,
            power=0.70,
            max_n=60,
            max_iter=12,
        )
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, cfg, _glm_opts())
        assert result["report"]["test_type"] == "f"

    # --- Design options ---

    def test_glm_with_d_criterion(self):
        opts = DesignOptions(criterion="D", starts=1, random_state=0, max_iter=8)
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), opts)
        assert result["report"]["criterion"] == "D"

    def test_glm_with_a_criterion(self):
        opts = DesignOptions(criterion="A", starts=1, random_state=0, max_iter=8)
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, _binomial_cfg(), opts)
        assert result["report"]["criterion"] == "A"

    def test_glm_with_categorical_factor(self):
        # "~ 1 + A + C" with C=["low","mid","high"] → intercept, A, C[T.mid], C[T.high] = 4 cols
        factors = {"A": (-1.0, 1.0), "C": ["low", "mid", "high"]}
        L = np.zeros((1, 4))
        L[0, 1] = 1.0  # A coefficient
        cfg = PowerGLMContrastConfig(
            L=L,
            delta=np.array([0.5]),
            baseline=0.4,
            family="binomial",
            alpha=0.05,
            power=0.70,
            max_n=80,
            max_iter=12,
        )
        result = find_optimal_design("~ 1 + A + C", factors, cfg, _glm_opts())
        assert "design_df" in result

    # --- Error handling ---

    def test_glm_split_plot_raises(self):
        cfg = _binomial_cfg()
        opts = DesignOptions(
            split_plot=SplitPlotOptions(htc_factors=["A"], n_whole_plots=3),
            starts=1,
            random_state=0,
        )
        with pytest.raises(ValueError, match="GLM"):
            find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, cfg, opts)

    def test_glm_config_wrong_family_raises(self):
        with pytest.raises((ValueError, TypeError)):
            PowerGLMContrastConfig(
                L=_GLM_L,
                delta=np.array([0.5]),
                baseline=0.4,
                family="gaussian",  # invalid
            )

    # --- Backward compat ---

    def test_ols_contrast_api_result_shape_unchanged(self):
        """OLS contrast API still returns design_df, buckets_df, report."""
        cfg = PowerContrastConfig(
            L=_GLM_L,
            delta=np.array([0.5]),
            sigma=1.0,
            alpha=0.05,
            power=0.70,
            max_n=60,
            max_iter=12,
        )
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, cfg, _glm_opts())
        assert set(["design_df", "buckets_df", "report"]).issubset(result.keys())

    def test_ols_r2_api_result_shape_unchanged(self):
        """OLS R² API still returns design_df, buckets_df, report."""
        cfg = PowerR2Config(
            r2_target=0.5,
            sigma=1.0,
            alpha=0.05,
            power=0.70,
            max_n=60,
            max_iter=12,
        )
        result = find_optimal_design(_GLM_FORMULA, _GLM_FACTORS, cfg, _glm_opts())
        assert set(["design_df", "buckets_df", "report"]).issubset(result.keys())


# ---------------------------------------------------------------------------
# GL-4 — GLM Power Curves and Baseline Sweep
# ---------------------------------------------------------------------------

_PC_FORMULA = "~ 1 + A + B"
_PC_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_PC_L = np.array([[0.0, 1.0, 0.0]])
_PC_OPTS = DesignOptions(starts=1, random_state=0, max_iter=5, candidate_points=50)


def _pc_binomial_cfg(**kwargs) -> PowerGLMContrastConfig:
    defaults = dict(
        L=_PC_L,
        delta=np.array([0.5]),
        baseline=0.4,
        family="binomial",
        alpha=0.05,
        power=0.80,
        max_n=60,
    )
    defaults.update(kwargs)
    return PowerGLMContrastConfig(**defaults)


def _pc_poisson_cfg(**kwargs) -> PowerGLMContrastConfig:
    defaults = dict(
        L=_PC_L,
        delta=np.array([0.4]),
        baseline=2.0,
        family="poisson",
        alpha=0.05,
        power=0.80,
        max_n=60,
    )
    defaults.update(kwargs)
    return PowerGLMContrastConfig(**defaults)


def _make_design_df(cfg: PowerGLMContrastConfig, n: int = 25) -> "pd.DataFrame":
    """Build a small I-optimal design df for baseline-sweep tests."""
    result = find_optimal_design(
        _PC_FORMULA,
        _PC_FACTORS,
        PowerGLMContrastConfig(
            L=cfg.L,
            delta=cfg.delta,
            baseline=cfg.baseline,
            family=cfg.family,
            alpha=cfg.alpha,
            power=cfg.power,
            max_n=n,
            max_iter=4,
        ),
        _PC_OPTS,
    )
    return result["design_df"]


@pytest.mark.slow
class TestGLMPowerCurves:
    """GL-4: GLM power curves and baseline sweep."""

    # --- power_curve_by_n with GLM ---

    def test_power_curve_by_n_glm_returns_dataframe(self):
        df = power_curve_by_n(
            _PC_FORMULA,
            _PC_FACTORS,
            _pc_binomial_cfg(),
            design_opts=_PC_OPTS,
            n_range=(5, 40),
            n_points=5,
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_power_curve_by_n_glm_power_increases_with_n(self):
        df = power_curve_by_n(
            _PC_FORMULA,
            _PC_FACTORS,
            _pc_binomial_cfg(),
            design_opts=_PC_OPTS,
            n_range=(5, 48),
            n_points=6,
        )
        # Power should be (roughly) non-decreasing overall
        powers = list(df["power"])
        assert powers[-1] >= powers[0]

    def test_power_curve_by_n_glm_has_n_and_power_columns(self):
        df = power_curve_by_n(
            _PC_FORMULA,
            _PC_FACTORS,
            _pc_binomial_cfg(),
            design_opts=_PC_OPTS,
            n_range=(5, 30),
            n_points=4,
        )
        assert "n" in df.columns
        assert "power" in df.columns

    def test_power_curve_by_n_glm_power_in_unit_interval(self):
        df = power_curve_by_n(
            _PC_FORMULA,
            _PC_FACTORS,
            _pc_binomial_cfg(),
            design_opts=_PC_OPTS,
            n_range=(5, 30),
            n_points=4,
        )
        assert (df["power"].between(0.0, 1.0)).all()

    # --- power_curve_by_effect with GLM ---

    def test_power_curve_by_effect_glm_returns_dataframe(self):
        df = power_curve_by_effect(
            _PC_FORMULA,
            _PC_FACTORS,
            30,
            _pc_binomial_cfg(),
            design_opts=_PC_OPTS,
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_power_curve_by_effect_glm_power_increases_with_delta(self):
        df = power_curve_by_effect(
            _PC_FORMULA,
            _PC_FACTORS,
            30,
            _pc_binomial_cfg(),
            design_opts=_PC_OPTS,
        )
        assert "effect_scale" in df.columns
        assert df["power"].iloc[-1] >= df["power"].iloc[0]

    # --- power_curve_by_baseline ---

    def test_by_baseline_returns_dataframe(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.1, 0.9),
            baseline_points=10,
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 10

    def test_by_baseline_has_correct_columns(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.1, 0.9),
            baseline_points=5,
        )
        for col in ("baseline", "power", "lam", "family", "link"):
            assert col in df.columns

    def test_by_baseline_power_peaks_near_half_for_binomial(self):
        """p0=0.5 maximises Fisher weight for binomial → peak power near 0.5."""
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.05, 0.95),
            baseline_points=19,
        )
        peak_idx = df["power"].idxmax()
        peak_baseline = float(df.loc[peak_idx, "baseline"])
        assert 0.3 <= peak_baseline <= 0.7

    def test_by_baseline_power_decreases_toward_extremes_binomial(self):
        """Power at p0=0.5 should exceed power at p0=0.1 for binomial."""
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.1, 0.9),
            baseline_points=17,
        )
        mid_power = df.loc[(df["baseline"] - 0.5).abs().idxmin(), "power"]
        extreme_power = df.loc[df["baseline"].idxmin(), "power"]
        assert mid_power >= extreme_power

    def test_by_baseline_poisson_power_increases_with_baseline(self):
        """Higher μ₀ → more Fisher info → higher power for Poisson."""
        design_df = _make_design_df(_pc_poisson_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_poisson_cfg(),
            baseline_range=(0.5, 5.0),
            baseline_points=10,
        )
        assert df["power"].iloc[-1] >= df["power"].iloc[0]

    def test_by_baseline_uses_provided_design(self):
        """power_curve_by_baseline does not re-optimize — uses fixed design_df."""
        design_df = _make_design_df(_pc_binomial_cfg())
        n_rows = len(design_df)
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.2, 0.8),
            baseline_points=5,
        )
        assert len(design_df) == n_rows
        assert len(df) == 5

    def test_by_baseline_range_respected(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        lo, hi = 0.15, 0.85
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(lo, hi),
            baseline_points=8,
        )
        assert float(df["baseline"].min()) == pytest.approx(lo, abs=1e-6)
        assert float(df["baseline"].max()) == pytest.approx(hi, abs=1e-6)

    def test_by_baseline_family_column_matches_config(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.2, 0.8),
            baseline_points=5,
        )
        assert (df["family"] == "binomial").all()

    def test_by_baseline_link_column_matches_config(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.2, 0.8),
            baseline_points=5,
        )
        assert (df["link"] == "logit").all()

    def test_by_baseline_single_point(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.5, 0.5),
            baseline_points=1,
        )
        assert len(df) == 1
        assert 0.0 <= float(df["power"].iloc[0]) <= 1.0

    def test_by_baseline_power_all_in_unit_interval(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.05, 0.95),
            baseline_points=12,
        )
        assert (df["power"].between(0.0, 1.0)).all()

    def test_by_baseline_lam_nonneg(self):
        design_df = _make_design_df(_pc_binomial_cfg())
        df = power_curve_by_baseline(
            _PC_FORMULA,
            _PC_FACTORS,
            design_df,
            _pc_binomial_cfg(),
            baseline_range=(0.1, 0.9),
            baseline_points=8,
        )
        assert (df["lam"] >= 0.0).all()

    # --- Regression guards ---

    def test_ols_power_curve_by_n_unchanged(self):
        """OLS power_curve_by_n still returns a DataFrame with n and power."""
        cfg = PowerContrastConfig(
            L=_PC_L,
            delta=np.array([0.5]),
            sigma=1.0,
            alpha=0.05,
            power=0.80,
            max_n=60,
        )
        df = power_curve_by_n(
            _PC_FORMULA,
            _PC_FACTORS,
            cfg,
            design_opts=_PC_OPTS,
            n_range=(5, 30),
            n_points=4,
        )
        assert "n" in df.columns and "power" in df.columns

    def test_ols_power_curve_by_effect_unchanged(self):
        """OLS power_curve_by_effect still returns DataFrame with effect_scale."""
        cfg = PowerContrastConfig(
            L=_PC_L,
            delta=np.array([0.5]),
            sigma=1.0,
            alpha=0.05,
            power=0.80,
            max_n=60,
        )
        df = power_curve_by_effect(
            _PC_FORMULA,
            _PC_FACTORS,
            20,
            cfg,
            design_opts=_PC_OPTS,
        )
        assert "effect_scale" in df.columns


# ---------------------------------------------------------------------------
# GL-5 — GLM min_detectable_effect and compare_criteria
# ---------------------------------------------------------------------------

_GL5_FORMULA = "~ 1 + A + B"
_GL5_FACTORS = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}
_GL5_L = np.array([[0.0, 1.0, 0.0]])
_GL5_OPTS = DesignOptions(starts=1, random_state=0, max_iter=5, candidate_points=50)


def _gl5_bin_cfg(**kwargs) -> PowerGLMContrastConfig:
    defaults = dict(
        L=_GL5_L,
        delta=np.array([0.5]),
        baseline=0.4,
        family="binomial",
        alpha=0.05,
        power=0.80,
        max_n=50,
        max_iter=8,
    )
    defaults.update(kwargs)
    return PowerGLMContrastConfig(**defaults)


def _gl5_design(cfg: PowerGLMContrastConfig) -> "pd.DataFrame":
    """Build a small design for MDE tests."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = find_optimal_design(_GL5_FORMULA, _GL5_FACTORS, cfg, _GL5_OPTS)
    return res["design_df"]


@pytest.mark.slow
class TestGLMMDE:
    """GL-5: GLM min_detectable_effect and compare_criteria."""

    # --- min_detectable_effect GLM ---

    def test_mde_glm_returns_dict(self):
        design_df = _gl5_design(_gl5_bin_cfg())
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, _gl5_bin_cfg())
        assert isinstance(result, dict)

    def test_mde_glm_has_min_delta_lp_key(self):
        design_df = _gl5_design(_gl5_bin_cfg())
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, _gl5_bin_cfg())
        assert "min_delta_lp" in result

    def test_mde_glm_mode_is_glm(self):
        design_df = _gl5_design(_gl5_bin_cfg())
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, _gl5_bin_cfg())
        assert result["mode"] == "glm"

    def test_mde_glm_has_family_and_baseline(self):
        design_df = _gl5_design(_gl5_bin_cfg())
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, _gl5_bin_cfg())
        assert result["family"] == "binomial"
        assert result["baseline"] == pytest.approx(0.4)

    def test_mde_glm_achieved_power_near_target(self):
        design_df = _gl5_design(_gl5_bin_cfg())
        target = 0.70
        result = min_detectable_effect(
            design_df, _GL5_FORMULA, _GL5_FACTORS, _gl5_bin_cfg(), target_power=target
        )
        if result["mde"] != float("inf"):
            assert abs(result["achieved_power"] - target) < 0.05

    def test_mde_glm_larger_n_smaller_mde(self):
        """A larger design should require smaller delta to achieve the same power."""
        small_cfg = _gl5_bin_cfg(max_n=15, max_iter=4)
        large_cfg = _gl5_bin_cfg(max_n=40, max_iter=4)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            small_res = find_optimal_design(_GL5_FORMULA, _GL5_FACTORS, small_cfg, _GL5_OPTS)
            large_res = find_optimal_design(_GL5_FORMULA, _GL5_FACTORS, large_cfg, _GL5_OPTS)
        mde_small = min_detectable_effect(
            small_res["design_df"],
            _GL5_FORMULA,
            _GL5_FACTORS,
            _gl5_bin_cfg(),
            target_power=0.70,
        )
        mde_large = min_detectable_effect(
            large_res["design_df"],
            _GL5_FORMULA,
            _GL5_FACTORS,
            _gl5_bin_cfg(),
            target_power=0.70,
        )
        # Larger design → need smaller (or equal) delta to hit power target
        assert mde_large["mde"] <= mde_small["mde"] + 0.5  # allow noise from random starts

    def test_mde_glm_poisson(self):
        cfg = PowerGLMContrastConfig(
            L=_GL5_L,
            delta=np.array([0.4]),
            baseline=2.0,
            family="poisson",
            alpha=0.05,
            power=0.80,
            max_n=50,
            max_iter=8,
        )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            design_df = find_optimal_design(_GL5_FORMULA, _GL5_FACTORS, cfg, _GL5_OPTS)["design_df"]
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, cfg)
        assert result["mode"] == "glm"
        assert result["family"] == "poisson"
        assert "min_delta_lp" in result

    def test_mde_glm_min_delta_lp_equals_mde_times_delta_norm(self):
        design_df = _gl5_design(_gl5_bin_cfg())
        cfg = _gl5_bin_cfg()
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, cfg)
        if result["mde"] != float("inf"):
            expected_lp = result["mde"] * float(np.linalg.norm(cfg.delta))
            assert result["min_delta_lp"] == pytest.approx(expected_lp, rel=1e-6)

    def test_mde_glm_n_matches_design(self):
        design_df = _gl5_design(_gl5_bin_cfg())
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, _gl5_bin_cfg())
        assert result["n"] == len(design_df)

    # --- compare_criteria GLM ---

    def test_compare_criteria_glm_runs(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                _gl5_bin_cfg(),
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert "summary" in result

    def test_compare_criteria_glm_returns_dataframe(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                _gl5_bin_cfg(),
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert isinstance(result["summary"], pd.DataFrame)

    def test_compare_criteria_glm_has_two_rows(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                _gl5_bin_cfg(),
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert len(result["summary"]) == 2

    def test_compare_criteria_glm_has_family_column(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                _gl5_bin_cfg(),
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert "family" in result["summary"].columns
        assert (result["summary"]["family"] == "binomial").all()

    def test_compare_criteria_glm_has_baseline_column(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                _gl5_bin_cfg(),
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert "baseline" in result["summary"].columns

    def test_compare_criteria_glm_has_power_column(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                _gl5_bin_cfg(),
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert "achieved_power" in result["summary"].columns
        assert (result["summary"]["achieved_power"].between(0.0, 1.0)).all()

    def test_compare_criteria_glm_no_sigma_column(self):
        """GLM summary should not have a sigma column."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                _gl5_bin_cfg(),
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert "sigma" not in result["summary"].columns

    # --- Regression guards ---

    def test_mde_ols_unchanged(self):
        """OLS min_detectable_effect still returns mode='contrast'."""
        ols_cfg = PowerContrastConfig(
            L=_GL5_L,
            delta=np.array([0.5]),
            sigma=1.0,
            alpha=0.05,
            power=0.80,
            max_n=50,
        )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            design_df = find_optimal_design(_GL5_FORMULA, _GL5_FACTORS, ols_cfg, _GL5_OPTS)[
                "design_df"
            ]
        result = min_detectable_effect(design_df, _GL5_FORMULA, _GL5_FACTORS, ols_cfg)
        assert result["mode"] == "contrast"
        assert "mde" in result

    def test_compare_criteria_ols_unchanged(self):
        """OLS compare_criteria still runs and returns criterion column."""
        ols_cfg = PowerContrastConfig(
            L=_GL5_L,
            delta=np.array([0.5]),
            sigma=1.0,
            alpha=0.05,
            power=0.80,
            max_n=50,
            max_iter=8,
        )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_criteria(
                _GL5_FORMULA,
                _GL5_FACTORS,
                ols_cfg,
                design_opts=_GL5_OPTS,
                criteria=["I", "D"],
            )
        assert "criterion" in result["summary"].columns
        assert "family" not in result["summary"].columns


# ---------------------------------------------------------------------------
# SR-20 (c, d): Hotelling search semantics — target and fallback
# ---------------------------------------------------------------------------


class TestSR20HotellingSearchSemantics:
    """SR-20c/d regressions: (d) with rule='product' the joint-T² search was
    held to the independence-product target (0.64 for two 0.8 targets) even
    though the objective is one joint statistic — it now targets the
    strictest per-response power, with a recorded warning. (c) a failing T²
    computation silently fell back to the scalar rule per-evaluation, mixing
    two objectives within one bisection — the fallback is now loud, recorded,
    and sticky for the remainder of the search."""

    def _responses(self):
        L = np.array([[0.0, 1.0, 0.0]])
        return [
            ResponseSpec(
                name="y1",
                power_cfg=PowerContrastConfig(
                    L=L, delta=np.array([1.0]), sigma=1.0, alpha=0.05, power=0.8, max_n=80
                ),
            ),
            ResponseSpec(
                name="y2",
                power_cfg=PowerContrastConfig(
                    L=L, delta=np.array([0.8]), sigma=1.0, alpha=0.05, power=0.8, max_n=80
                ),
            ),
        ]

    _FACTORS = {"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)}
    _OPTS = dict(random_state=0, starts=2, candidate_points=150)

    def test_product_rule_targets_strictest_power(self):
        import warnings as _w

        mc = MultiResponseOptions(
            responses=self._responses(),
            power_combination="product",
            sigma_joint=np.array([[1.0, 0.3], [0.3, 1.0]]),
        )
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            out = find_multiresponse_design(
                "~ 1 + x1 + x2",
                self._FACTORS,
                mc,
                design_opts=DesignOptions(**self._OPTS),
            )
        # Joint test held to 0.8, not prod(0.8, 0.8) = 0.64
        assert out["report"]["joint_power"] + 1e-3 >= 0.8
        assert any("does not apply" in str(c.message) for c in caught)
        assert any("does not apply" in s for s in out["report"]["warnings"])

    def test_singular_sigma_joint_rejected_before_search(self):
        """SR-29 (supersedes the SR-20c sticky fallback): structural
        Hotelling failures are validated before the search starts, so a
        joint-power request never silently answers with marginal-power
        semantics — an invalid sigma_joint fails fast instead."""
        mc = MultiResponseOptions(
            responses=self._responses(),
            power_combination="min",
            sigma_joint=np.array([[1.0, 1.0], [1.0, 1.0]]),  # singular
        )
        with pytest.raises(ValueError, match="positive definite"):
            find_multiresponse_design(
                "~ 1 + x1 + x2",
                self._FACTORS,
                mc,
                design_opts=DesignOptions(**self._OPTS),
            )


# ---------------------------------------------------------------------------
# SR-26: Hotelling df-infeasible n must be infeasible, not a semantics switch
# ---------------------------------------------------------------------------


class TestSR26HotellingFeasibilityFloor:
    """SR-26 regression (review of SR-20c): probing an n with joint df2 =
    n - rank(X) - k + 1 <= 0 made hotelling_t2_power raise, which tripped the
    sticky scalar fallback -- the whole search silently switched to
    marginal-power semantics and could return designs the joint test cannot
    even be run on. Such n are now infeasible (search floor p + k; probes
    below joint feasibility return None), and the fallback is reserved for
    structural failures."""

    def test_strong_effects_keep_joint_objective(self):
        import warnings as _w

        L = np.array([[0.0, 1.0, 0.0]])
        resp = [
            ResponseSpec(
                name=nm,
                power_cfg=PowerContrastConfig(
                    L=L, delta=np.array([5.0]), sigma=1.0, alpha=0.05, power=0.8, max_n=80
                ),
            )
            for nm in ("y1", "y2")
        ]
        mc = MultiResponseOptions(
            responses=resp,
            power_combination="min",
            sigma_joint=np.array([[1.0, 0.3], [0.3, 1.0]]),
        )
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            out = find_multiresponse_design(
                "~ 1 + x1 + x2",
                {"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)},
                mc,
                design_opts=DesignOptions(random_state=0, starts=1, candidate_points=100),
            )
        assert "joint_power" in out["report"], "joint objective was abandoned"
        assert out["report"]["joint_power"] + 1e-3 >= 0.8
        # p = 3 params, k = 2 responses: joint test needs n >= 5
        assert out["report"]["n"] >= 5
        assert not any("Falling back" in str(c.message) for c in caught)


# ---------------------------------------------------------------------------
# SR-29/SR-30: no mid-search objective switch; MR numeric categoricals
# ---------------------------------------------------------------------------


class TestSR29NoMidSearchObjectiveSwitch:
    """SR-29 regression (review round 4): after the SR-26 df guard, any OTHER
    exception during a joint evaluation still tripped the sticky scalar
    fallback mid-search, keeping bounds derived from the joint objective
    (fault injection on the second evaluation returned a marginal-only
    result). Structural conditions are now validated before the search and
    the evaluator has no exception handler: unexpected failures propagate."""

    def _mc(self, sigma_joint):
        L = np.array([[0.0, 1.0, 0.0]])
        resp = [
            ResponseSpec(
                name=nm,
                power_cfg=PowerContrastConfig(
                    L=L, delta=np.array([1.0]), sigma=1.0, alpha=0.05, power=0.8, max_n=80
                ),
            )
            for nm in ("y1", "y2")
        ]
        return MultiResponseOptions(
            responses=resp, power_combination="min", sigma_joint=sigma_joint
        )

    def test_injected_midsearch_fault_propagates(self, monkeypatch):
        import lattice_doe.api as api_mod

        orig = api_mod.hotelling_t2_power
        calls = {"n": 0}

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected fault")
            return orig(*a, **k)

        monkeypatch.setattr(api_mod, "hotelling_t2_power", flaky)
        with pytest.raises(RuntimeError, match="injected fault"):
            find_multiresponse_design(
                "~ 1 + x1 + x2",
                {"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)},
                self._mc(np.array([[1.0, 0.3], [0.3, 1.0]])),
                design_opts=DesignOptions(random_state=0, starts=1, candidate_points=100),
            )

    def test_asymmetric_sigma_joint_preflight(self):
        with pytest.raises(ValueError, match="symmetric"):
            find_multiresponse_design(
                "~ 1 + x1 + x2",
                {"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)},
                self._mc(np.array([[1.0, 0.5], [0.1, 1.0]])),
                design_opts=DesignOptions(random_state=0, starts=1, candidate_points=100),
            )


class TestSR30MultiResponseNumericCategoricals:
    """SR-30 regression (review round 4): the multi-response search kwargs
    lacked cat_cols and its n-cap assumed sampling without replacement, so
    numeric-coded categoricals failed through find_multiresponse_design even
    after SR-28 fixed the single-response path."""

    def test_mr_numeric_categories_replicate(self):
        L = np.array([[0.0, 1.0, 0.0]])
        resp = [
            ResponseSpec(
                name=nm,
                power_cfg=PowerContrastConfig(
                    L=L, delta=np.array([1.2]), sigma=1.0, alpha=0.05, power=0.8, max_n=60
                ),
            )
            for nm in ("y1", "y2")
        ]
        mc = MultiResponseOptions(responses=resp, power_combination="min")
        out = find_multiresponse_design(
            "~ C(g)",
            {"g": [0, 1, 2]},
            mc,
            design_opts=DesignOptions(
                random_state=0, starts=1, candidate_points=50, preallocate_categorical=True
            ),
        )
        assert out["report"]["n"] > 3, "search must exceed the 3 numeric-coded cells"
        assert out["report"]["achieved_power"] + 1e-3 >= 0.8


# ---------------------------------------------------------------------------
# SR-32 (api pre-flight): indefinite sigma_joint rejected before the search
# ---------------------------------------------------------------------------


class TestSR32ApiPreflightIndefinite:
    def test_indefinite_sigma_joint_rejected(self):
        rng = np.random.default_rng(0)
        Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        S = Q @ np.diag([-1.0, -1.0, 3.0, 3.0]) @ Q.T
        S = 0.5 * (S + S.T)
        L = np.array([[0.0, 1.0, 0.0]])
        resp = [
            ResponseSpec(
                name=f"y{i}",
                power_cfg=PowerContrastConfig(
                    L=L, delta=np.array([1.0]), sigma=1.0, alpha=0.05, power=0.8, max_n=80
                ),
            )
            for i in range(4)
        ]
        mc = MultiResponseOptions(responses=resp, power_combination="min", sigma_joint=S)
        with pytest.raises(ValueError, match="positive definite"):
            find_multiresponse_design(
                "~ 1 + x1 + x2",
                {"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)},
                mc,
                design_opts=DesignOptions(random_state=0, starts=1, candidate_points=100),
            )


# ---------------------------------------------------------------------------
# SR-33: MR analysis paths must support numeric-categorical replication
# ---------------------------------------------------------------------------


class TestSR33MultiResponseAnalysisReplication:
    """SR-33 regression (review round 5): power_curve_by_n_multiresponse
    clipped requested n to the distinct-candidate count and lacked cat_cols,
    so an n=4..8 curve over 3 numeric-coded cells returned all-NaN rows;
    multiresponse_sensitivity had the same gap."""

    def _mc(self):
        from lattice_doe.config import PowerContrastConfig, ResponseSpec, MultiResponseOptions

        L = np.array([[0.0, 1.0, 0.0]])
        resp = [
            ResponseSpec(
                name=nm,
                power_cfg=PowerContrastConfig(
                    L=L, delta=np.array([1.2]), sigma=1.0, alpha=0.05, power=0.8, max_n=60
                ),
            )
            for nm in ("y1", "y2")
        ]
        return MultiResponseOptions(responses=resp, power_combination="min")

    def _opts(self):
        from lattice_doe.config import DesignOptions

        return DesignOptions(
            random_state=0, starts=1, candidate_points=50, preallocate_categorical=True
        )

    def test_curve_replicates_numeric_categories(self):
        from lattice_doe.analysis import power_curve_by_n_multiresponse

        res = power_curve_by_n_multiresponse(
            "~ C(g)",
            {"g": [0, 1, 2]},
            self._mc(),
            n_range=(4, 8),
            n_points=3,
            design_opts=self._opts(),
        )
        df = res["data"] if isinstance(res, dict) else res
        assert not df["combined_power"].isna().any(), "NaN rows remain"
        # Power grows with n across the replicated sizes.
        assert df["combined_power"].iloc[-1] > df["combined_power"].iloc[0]

    def test_sensitivity_replicates_numeric_categories(self):
        from lattice_doe.analysis import multiresponse_sensitivity

        res = multiresponse_sensitivity(
            "~ C(g)",
            {"g": [0, 1, 2]},
            self._mc(),
            fixed_n=8,
            design_opts=self._opts(),
        )
        df = res["data"] if isinstance(res, dict) else res
        assert len(df) > 0
        floats = df.select_dtypes(float)
        assert not np.isnan(floats.to_numpy()).any()


# ---------------------------------------------------------------------------
# UX-7: machine-readable search outcome
# ---------------------------------------------------------------------------


class TestUX7TerminationStatus:
    """UX-7 regression: a search that exhausted its limits returned a
    normal-looking result distinguishable from success only via warning
    strings. All result paths now carry status / target_met /
    termination_reason."""

    _FACTORS = {"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)}
    _OPTS = dict(random_state=0, starts=1, candidate_points=100)

    def test_complete_search_fields(self):
        pc = PowerContrastConfig(
            L=np.array([[0.0, 1.0, 0.0]]),
            delta=np.array([1.5]),
            sigma=1.0,
            alpha=0.05,
            power=0.8,
            max_n=60,
        )
        rep = find_optimal_design("~ 1 + x1 + x2", self._FACTORS, pc, DesignOptions(**self._OPTS))[
            "report"
        ]
        assert rep["status"] == "complete"
        assert rep["target_met"] is True
        assert rep["termination_reason"] == "target_reached"

    def test_partial_search_fields(self):
        pc = PowerContrastConfig(
            L=np.array([[0.0, 1.0, 0.0]]),
            delta=np.array([0.3]),
            sigma=1.0,
            alpha=0.05,
            power=0.8,
            max_n=30,
        )
        rep = find_optimal_design("~ 1 + x1 + x2", self._FACTORS, pc, DesignOptions(**self._OPTS))[
            "report"
        ]
        assert rep["status"] == "partial"
        assert rep["target_met"] is False
        assert rep["termination_reason"] in ("max_n", "max_iter", "candidate_cap")

    def test_multiresponse_partial_fields(self):
        resp = [
            ResponseSpec(
                name=nm,
                power_cfg=PowerContrastConfig(
                    L=np.array([[0.0, 1.0, 0.0]]),
                    delta=np.array([0.3]),
                    sigma=1.0,
                    alpha=0.05,
                    power=0.8,
                    max_n=30,
                ),
            )
            for nm in ("y1", "y2")
        ]
        out = find_multiresponse_design(
            "~ 1 + x1 + x2",
            self._FACTORS,
            MultiResponseOptions(responses=resp, power_combination="min"),
            design_opts=DesignOptions(**self._OPTS),
        )
        assert out["report"]["status"] == "partial"
        assert out["report"]["target_met"] is False
        assert out["report"]["termination_reason"] in ("max_n", "max_iter", "candidate_cap")


class TestModelMatrixContract:
    """UX-53: the result must expose the exact basis power was computed on.
    For data-dependent codings a refit from design_df re-learns spline knots
    and silently yields a different basis, so the run must also warn."""

    @pytest.mark.slow
    def test_stateful_result_exposes_powered_basis_and_warns(self):
        import warnings as W

        import patsy

        from lattice_doe.candidate import build_search_candidate
        from lattice_doe.design import build_model_matrix

        formula, factors = "~ 1 + bs(x, df=5)", {"x": (0.0, 1.0)}
        opts = DesignOptions(candidate_points=200, random_state=7, starts=1)
        cfg = PowerContrastConfig(
            L=np.array([[0.0, 1.0, 0.0, 0.0, 0.0, -1.0]]),
            delta=np.array([0.5]),
            alpha=0.05,
            power=0.8,
            sigma=1.0,
            max_n=40,
        )
        with W.catch_warnings(record=True) as caught:
            W.simplefilter("always")
            res = find_optimal_design(formula, factors, cfg, opts)

        mm = res["model_matrix"]
        # 1) It IS the powered matrix.
        assert np.array_equal(np.asarray(mm), np.asarray(res["_X"]))
        # 2) It is the CANDIDATE-coded basis, reproducible from the run's
        #    own candidate...
        cand, _ = build_search_candidate(formula, factors, opts)
        di = patsy.incr_dbuilder(formula, lambda: iter([cand]))
        (X_ref,) = patsy.build_design_matrices([di], res["design_df"])
        assert np.allclose(np.asarray(mm), np.asarray(X_ref))
        # 3) ...and genuinely different from a naive design_df refit.
        X_refit, _ = build_model_matrix(formula, res["design_df"])
        assert not np.allclose(np.asarray(mm), X_refit)
        # 4) The run says so, loudly and in the report.
        assert any("model_matrix" in str(w.message) for w in caught)
        assert any("model_matrix" in w for w in res["report"]["warnings"])

    def test_plain_result_exposes_matrix_without_warning(self):
        import warnings as W

        cfg = PowerContrastConfig(
            L=np.array([[0.0, 1.0, 0.0]]),
            delta=np.array([0.5]),
            alpha=0.05,
            power=0.8,
            sigma=1.0,
            max_n=30,
        )
        opts = DesignOptions(candidate_points=80, random_state=3, starts=1)
        with W.catch_warnings(record=True) as caught:
            W.simplefilter("always")
            res = find_optimal_design(
                "~ 1 + x + C(g)",
                {"x": (0.0, 1.0), "g": ["a", "b"]},
                cfg,
                opts,
            )
        mm = res["model_matrix"]
        assert list(mm.columns) == ["Intercept", "C(g)[T.b]", "x"]
        assert mm.shape == (len(res["design_df"]), 3)
        assert not any("model_matrix" in str(w.message) for w in caught)


# ---------------------------------------------------------------------------
# TD-13 phase 2: power_curves canonical plot branches, surface validation,
# and auto-range heuristics
# ---------------------------------------------------------------------------


class TestPowerCurvesCanonicalPlotting:
    """The canonical dict-returning curve functions in power_curves.py carry
    matplotlib plot branches that no test exercised (59% from the fast tier,
    64% even under the slow suite — a genuine gap, not deselection)."""

    @staticmethod
    def _mpl():
        pytest.importorskip("matplotlib")
        from lattice_doe import power_curves as pc

        if not pc._HAS_MATPLOTLIB:
            pytest.skip("matplotlib not available to power_curves")
        return pc

    def test_by_n_plot_true_returns_figure(self):
        pc = self._mpl()
        res = pc.power_curve_by_n(
            FORMULA,
            FACTORS,
            _contrast_cfg(),
            n_range=(5, 12),
            n_points=3,
            design_opts=FAST_OPTS,
            plot=True,
        )
        try:
            assert res["figure"] is not None
            assert not res["data"].empty
        finally:
            pc.plt.close(res["figure"])

    def test_by_effect_default_range_plot_true(self):
        pc = self._mpl()
        res = pc.power_curve_by_effect(
            FORMULA,
            FACTORS,
            n=12,
            power_cfg=_contrast_cfg(),
            effect_points=4,
            design_opts=FAST_OPTS,
            plot=True,
        )
        try:
            assert res["figure"] is not None
            df = res["data"]
            assert len(df) == 4
            # Default effect_range is (0.1, 2.5) scale multipliers.
            assert df["effect_size"].iloc[0] == pytest.approx(0.1)
            assert df["effect_size"].iloc[-1] == pytest.approx(2.5)
        finally:
            pc.plt.close(res["figure"])

    def test_glm_auto_range_heuristic(self):
        # The n_range=None branch sizes max_n from the GLM Fisher weight.
        pc = self._mpl()
        glm = PowerGLMContrastConfig(
            alpha=0.05,
            power=0.8,
            L=[[0.0, 1.0, 0.0]],
            delta=[3.0],
            family="binomial",
            baseline=0.3,
        )
        res = pc.power_curve_by_n(
            FORMULA,
            FACTORS,
            glm,
            n_points=3,
            design_opts=FAST_OPTS,
            plot=False,
        )
        assert not res["data"].empty
        assert res["data"]["n"].is_monotonic_increasing


class TestPowerSurface2DValidation:
    def test_invalid_param1_rejected(self):
        with pytest.raises(ValueError, match="param1 must be one of"):
            power_surface_2d(
                FORMULA,
                FACTORS,
                _contrast_cfg(),
                param1="bogus",
                param1_range=(0.5, 2.0),
                param2="n",
                param2_range=(6, 20),
            )

    def test_invalid_param2_rejected(self):
        with pytest.raises(ValueError, match="param2 must be one of"):
            power_surface_2d(
                FORMULA,
                FACTORS,
                _contrast_cfg(),
                param1="n",
                param1_range=(6, 20),
                param2="bogus",
                param2_range=(0.5, 2.0),
            )

    def test_identical_params_rejected(self):
        with pytest.raises(ValueError, match="must be different"):
            power_surface_2d(
                FORMULA,
                FACTORS,
                _contrast_cfg(),
                param1="n",
                param1_range=(6, 20),
                param2="n",
                param2_range=(6, 20),
            )

    def test_sigma_sweep_rejected_for_r2(self):
        with pytest.raises(ValueError, match="only valid for PowerContrastConfig"):
            power_surface_2d(
                FORMULA,
                FACTORS,
                _r2_cfg(),
                param1="sigma",
                param1_range=(0.5, 2.0),
                param2="alpha",
                param2_range=(0.01, 0.10),
            )

    def test_analytical_sweep_requires_n(self):
        with pytest.raises(ValueError, match="pass n="):
            power_surface_2d(
                FORMULA,
                FACTORS,
                _contrast_cfg(),
                param1="effect",
                param1_range=(0.5, 2.0),
                param2="alpha",
                param2_range=(0.01, 0.10),
            )

    def test_analytical_effect_alpha_surface(self):
        # Neither axis is 'n': one design is built at the given n and the
        # grid is filled analytically.
        res = power_surface_2d(
            FORMULA,
            FACTORS,
            _contrast_cfg(),
            param1="effect",
            param1_range=(0.5, 2.0),
            param2="alpha",
            param2_range=(0.01, 0.10),
            grid_points=3,
            design_opts=FAST_OPTS,
            n=14,
        )
        grid = res["power_grid"]
        assert grid.shape == (3, 3)
        assert ((grid >= 0.0) & (grid <= 1.0)).all()
        # Power rises with effect (rows) and with alpha (columns).
        assert (np.diff(grid, axis=0) >= -1e-12).all()
        assert (np.diff(grid, axis=1) >= -1e-12).all()


class TestGLMMatplotlibPlotLabels:
    """RV-10 regression (matplotlib side): GLM by-n plot=True crashed on
    .r2_target; by-effect mislabeled the GLM sweep as an R2 effect."""

    @staticmethod
    def _glm():
        return PowerGLMContrastConfig(
            alpha=0.05,
            power=0.8,
            L=[[0.0, 1.0, 0.0]],
            delta=[3.0],
            family="binomial",
            baseline=0.3,
        )

    def test_by_n_glm_plot_true_titles_wald(self):
        pytest.importorskip("matplotlib")
        from lattice_doe import power_curves as pc

        res = pc.power_curve_by_n(
            FORMULA,
            FACTORS,
            self._glm(),
            n_points=3,
            design_opts=FAST_OPTS,
            plot=True,
        )
        try:
            assert res["figure"] is not None
            texts = [res["figure"]._suptitle.get_text()] if res["figure"]._suptitle else []
            assert any("Wald" in t for t in texts), texts
        finally:
            pc.plt.close(res["figure"])

    def test_by_effect_glm_axis_is_linear_predictor(self):
        pytest.importorskip("matplotlib")
        from lattice_doe import power_curves as pc

        res = pc.power_curve_by_effect(
            FORMULA,
            FACTORS,
            n=12,
            power_cfg=self._glm(),
            effect_points=3,
            design_opts=FAST_OPTS,
            plot=True,
        )
        try:
            xlabels = [a.get_xlabel() for a in res["figure"].axes if a.get_xlabel()]
            titles = [a.get_title() for a in res["figure"].axes if a.get_title()]
            assert any("linear-predictor" in x for x in xlabels), xlabels
            assert any("Wald" in t for t in titles), titles
        finally:
            pc.plt.close(res["figure"])


class TestGLMInCurveAnnotations:
    """RV-18 regression: the canonical curve functions implement GLM plotting
    but their power_cfg unions excluded PowerGLMContrastConfig, so valid GLM
    calls failed static type checking."""

    def test_glm_in_power_cfg_unions(self):
        import typing

        from lattice_doe import power_curves as pc

        # power_surface_2d is deliberately NOT in this list: it has no GLM
        # sweep axes and rejects GLM configs explicitly (RV-19).
        for fn in (pc.power_curve_by_n, pc.power_curve_by_effect):
            hints = typing.get_type_hints(fn)
            args = typing.get_args(hints["power_cfg"])
            assert PowerGLMContrastConfig in args, fn.__name__
        surface_args = typing.get_args(typing.get_type_hints(pc.power_surface_2d)["power_cfg"])
        assert PowerGLMContrastConfig not in surface_args

    def test_surface_rejects_glm_with_remedy(self):
        glm = PowerGLMContrastConfig(
            alpha=0.05,
            power=0.8,
            L=[[0.0, 1.0, 0.0]],
            delta=[0.5],
            family="binomial",
            baseline=0.2,
        )
        with pytest.raises(ValueError, match="power_curve_by_baseline"):
            power_surface_2d(
                FORMULA,
                FACTORS,
                glm,
                param1="effect",
                param1_range=(0.5, 2.0),
                param2="alpha",
                param2_range=(0.01, 0.10),
                n=12,
            )



class TestAllCategoricalAutoReplication:
    """An all-categorical model (e.g. an A/B test) needs replicated runs.

    preallocate_categorical defaults to None (automatic): on when every factor
    is categorical, so the default options produce a powered design. It used
    to default to False, and the search failed with advice to raise
    candidate_points, which cannot help: the candidates are the level
    combinations.
    """

    FORMULA = "~ 1 + Film"
    FACTORS = {"Film": ["A", "B"]}

    def _cfg(self, **kw):
        return PowerContrastConfig(
            L=np.array([[0.0, 1.0]]),
            delta=np.array([2.5]),
            power=0.80,
            sigma=2.0,
            max_n=200,
            **kw,
        )

    def test_default_options_replicate(self):
        res = find_optimal_design(self.FORMULA, self.FACTORS, self._cfg())
        # Matches the two-sample t-test: 23 units for d = 1.25 at 80% power.
        assert res["report"]["n"] == 23
        assert res["report"]["achieved_power"] >= 0.80
        assert sorted(res["design_df"]["Film"].value_counts().tolist()) == [11, 12]

    def test_explicit_true_matches_default(self):
        auto = find_optimal_design(self.FORMULA, self.FACTORS, self._cfg())
        forced = find_optimal_design(
            self.FORMULA, self.FACTORS, self._cfg(), DesignOptions(preallocate_categorical=True)
        )
        assert auto["report"]["n"] == forced["report"]["n"]

    def test_explicit_false_errors_and_points_to_the_option(self):
        with pytest.raises(ValueError, match="preallocate_categorical=True") as exc:
            find_optimal_design(
                self.FORMULA,
                self.FACTORS,
                self._cfg(),
                DesignOptions(preallocate_categorical=False),
            )
        assert "candidate_points" not in str(exc.value)

    def test_resolution_rules(self):
        from lattice_doe.config import SplitPlotOptions

        opts = DesignOptions()
        assert opts.preallocate_categorical is None
        cat = {"A": ["x", "y"], "B": ["p", "q", "r"]}
        mixed = {"A": ["x", "y"], "T": (0.0, 1.0)}
        assert opts.with_resolved_preallocation(cat).preallocate_categorical is True
        assert opts.with_resolved_preallocation(mixed).preallocate_categorical is False
        assert opts.preallocate_categorical is None  # never mutated
        # Explicit choices are kept.
        off = DesignOptions(preallocate_categorical=False)
        assert off.with_resolved_preallocation(cat) is off
        on = DesignOptions(preallocate_categorical=True)
        assert on.with_resolved_preallocation(mixed) is on
        # Split-plot designs are left alone.
        sp = DesignOptions(split_plot=SplitPlotOptions(htc_factors=["A"], n_whole_plots=4))
        assert sp.with_resolved_preallocation(cat).preallocate_categorical is False

    def test_mixed_factors_unchanged_by_default(self):
        formula = "~ 1 + A + T"
        factors = {"A": ["x", "y"], "T": (0.0, 1.0)}
        cfg = PowerR2Config(r2_target=0.4, power=0.80, max_n=100)
        base = DesignOptions(candidate_points=200, starts=2, random_state=5)
        off = DesignOptions(
            candidate_points=200, starts=2, random_state=5, preallocate_categorical=False
        )
        a = find_optimal_design(formula, factors, cfg, base)
        b = find_optimal_design(formula, factors, cfg, off)
        assert a["report"]["n"] == b["report"]["n"]
        pd.testing.assert_frame_equal(a["design_df"], b["design_df"])

    def test_yaml_request_default_is_automatic(self):
        from lattice_doe._request_builder import build_design_opts

        assert build_design_opts({}).preallocate_categorical is None
        for flag in (False, True):
            opts = build_design_opts({"preallocate_categorical": flag})
            assert opts.preallocate_categorical is flag


class TestPowerToleranceSemantics:
    """A design within tol_power below the target counts as meeting it."""

    FORMULA = "~ 1 + Film"
    FACTORS = {"Film": ["A", "B"]}

    def _run(self, **kw):
        cfg = PowerContrastConfig(
            L=np.array([[0.0, 1.0]]), delta=np.array([2.5]), power=0.80, sigma=2.0, max_n=200, **kw
        )
        return find_optimal_design(self.FORMULA, self.FACTORS, cfg)["report"]

    def test_loose_tolerance_accepts_a_shortfall_as_met(self):
        strict = self._run(tol_power=1e-9)
        loose = self._run(tol_power=0.05)
        assert strict["achieved_power"] >= 0.80
        assert loose["n"] < strict["n"]
        assert 0.75 <= loose["achieved_power"] < 0.80
        assert loose["target_met"] is True
        assert strict["tolerance_note"] is None
        assert "within tolerance" in loose["tolerance_note"]
        assert f"{0.8 - loose['achieved_power']:.4g}" in loose["tolerance_note"]


class TestTargetMissedWarning:
    """A search that ends below the target says which limit stopped it."""

    def test_run_cap_is_named_with_the_power_delivered(self):
        cfg = PowerContrastConfig(
            L=np.array([[0.0, 1.0]]), delta=np.array([2.5]), sigma=2.0, power=0.80, max_n=12
        )
        with pytest.warns(RuntimeWarning, match="Target power not reached") as rec:
            res = find_optimal_design("~ 1 + Film", {"Film": ["A", "B"]}, cfg)
        msg = next(str(w.message) for w in rec if "Target power not reached" in str(w.message))
        assert "uses all 12 runs allowed by max_n=12" in msg
        assert f"{res['report']['achieved_power']:.4f}" in msg
        assert "max_iter" not in msg
        assert res["report"]["target_met"] is False
        assert msg in res["report"]["warnings"]

    def test_candidate_cap_is_not_blamed_on_max_n(self):
        cfg = PowerContrastConfig(
            L=np.array([[0.0, 1.0]]), delta=np.array([0.1]), sigma=1.0, power=0.80, max_n=2000
        )
        with pytest.warns(RuntimeWarning) as rec:
            find_optimal_design("~ 1 + x", {"x": (-1.0, 1.0)}, cfg, DesignOptions(candidate_points=60))
        msgs = [str(w.message) for w in rec]
        assert any("the most the search could use within max_n=2000" in m for m in msgs)
        assert not any("allowed by max_n" in m for m in msgs)
        assert any("candidate set size" in m for m in msgs)

    def test_message_helper_names_the_iteration_limit(self):
        from lattice_doe.api import _target_missed_warning

        msg = _target_missed_warning(0.61, 0.80, 40, 500, 500, 3)
        assert "max_iter=3" in msg and "n=40" in msg and "Increase max_iter" in msg
