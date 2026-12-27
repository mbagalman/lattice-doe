# api.py
# License: MIT
"""
Lattice DOE — orchestration entry point
======================================

This module exposes a single public function:

    find_optimal_design(formula, factors, power_cfg, design_opts, ...)

It orchestrates:
  1) Candidate set sizing (fixed or adaptive) and construction
  2) Model matrix building from Patsy formula
  3) I-optimal design selection (multi-start, optional parallel)
  4) Power evaluation:
        - global R² target OR
        - linear contrast target (via L, δ)
  5) Optional diagnostics export

All analysis utilities (power_curve_by_n, power_curve_by_effect,
generate_power_curves, power_sensitivity, min_detectable_effect,
compare_criteria) live in ``analysis.py`` and are re-exported via
``lattice_doe.__init__``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Tuple, Union, Any, Literal, Callable, cast
import math
import time
import numpy as np
import pandas as pd
import warnings

from .config import (
    PowerContrastConfig,
    PowerR2Config,
    PowerGLMContrastConfig,
    DesignOptions,
    MultiResponseOptions,
)
from .config import glm_fisher_weight
from .candidate import (
    build_candidate,
    build_split_plot_candidate,
    build_search_candidate,
)
from .contrasts import coding_is_data_dependent
from .model_matrix import build_model_matrix, align_contrast_to_columns
from .iopt_search import build_i_opt_design_with_idx, build_split_plot_design, build_compound_design
from .split_plot import (
    build_whole_plot_indicator,
    htc_factor_cols_from_names,
    classify_contrasts,
    split_plot_df_denom,
    split_plot_r2_df_denom,
)
from .diag_metrics import compute_design_metrics
from .diag_export import export_diagnostics
from .power import (
    contrast_power,
    global_r2_power,
    _r2_df_num,
    contrast_power_sp,
    global_r2_power_sp,
    eval_response_power,
    combine_powers,
    hotelling_t2_power,
    glm_contrast_power,
)
from .utils import validate_factors, normalize_factors, model_matrix_preview, FactorSpec
from .blocked import blocked_formula, build_blocked_design
from .progress import Phase, ProgressEvent, ProgressReporter, _coerce_reporter


def _buckets_df(design_df: pd.DataFrame) -> pd.DataFrame:
    """Frequency of unique rows with a pandas-version-safe fallback."""
    if hasattr(pd.DataFrame, "value_counts"):
        return design_df.value_counts(dropna=False).rename("count").reset_index()
    # fallback for older pandas
    return design_df.groupby(list(design_df.columns), dropna=False).size().reset_index(name="count")


def _validate_api_inputs(
    formula: str,
    factors: Dict[str, Any],
    power_cfg: Union[PowerContrastConfig, PowerR2Config, PowerGLMContrastConfig],
) -> int:
    """
    Validate formula, factors, and configuration before expensive computations.
    Returns 'p' (number of model parameters) if successful.
    """
    # 1. Validate formula syntax and get 'p'.
    #    Count parameters over the FULL categorical-level cross via
    #    model_matrix_preview (UX-1). A single first-level sample row would make
    #    Patsy silently drop the remaining dummy columns, undercounting p (e.g.
    #    a three-level C(g) reported as p=1), which later triggers a misleading
    #    "parameter count changed / levels had 0 candidates" warning (P2).
    try:
        p, _col_names = model_matrix_preview(formula, factors)
    except Exception as e:
        raise ValueError(
            f"Formula validation failed: '{formula}'. "
            f"Ensure all factors in formula are defined in 'factors' "
            f"and syntax is correct. Original error: {e}"
        ) from e

    if p <= 0:
        raise ValueError(f"Model formula '{formula}' resulted in p=0 parameters.")

    # 2. Check n > p constraint
    if power_cfg.max_n <= p:
        raise ValueError(
            f"power_cfg.max_n ({power_cfg.max_n}) must be greater than "
            f"the number of model parameters p ({p})."
        )

    return p


def _validate_htc_factors(htc_factors: List[str], factors: Dict[str, Any]) -> None:
    """Raise ValueError if any HTC factor name is not a key in factors."""
    bad = [f for f in htc_factors if f not in factors]
    if bad:
        raise ValueError(
            f"htc_factors {bad} not found in factors dict. " f"Valid factor names: {list(factors)}."
        )


def _auto_subplots_per_wp(p: int, n_wp: int) -> int:
    """Default subplots per whole plot: max(2, ceil(p / n_wp) + 1)."""
    return max(2, math.ceil(p / n_wp) + 1)


def _is_split_plot(design_opts: Optional[DesignOptions]) -> bool:
    """True if split-plot options are configured."""
    return design_opts is not None and design_opts.split_plot is not None


def _capped_search_max_n(
    max_n: int, n_ceiling: int, lo: int, factors: Optional[FactorSpec] = None
) -> int:
    """Cap the n-search upper bound at what the candidate set can support.

    The exchange algorithms select design rows from the candidate set without
    replacement, so no search may request more runs than the candidate pool
    provides (``n_ceiling``: the candidate count, times ``n_blocks`` for
    blocked designs since each block draws independently). Without this cap,
    a bisection midpoint can exceed the pool and crash — e.g. the default
    ``max_n=2000`` with a 1000-point candidate set requests n≈1003 on the
    very first iteration.

    Raises an actionable error if even the smallest estimable design (``lo``)
    does not fit in the candidate pool (typically after heavy constraint
    filtering).
    """
    if n_ceiling < lo:
        from .candidate import spec_cat_cols

        if factors and len(spec_cat_cols(factors)) == len(factors):
            # Every factor is categorical, so the candidate set is just the
            # level combinations and cannot grow: the design needs replication.
            # Reached only when replication was switched off explicitly (or for
            # split-plot designs); the automatic default allows it.
            raise ValueError(
                f"All factors are categorical, so there are only {n_ceiling} distinct "
                f"factor combinations, and without replication each is used at most "
                f"once. The model needs at least n={lo} runs, so combinations must be "
                f"repeated. Set DesignOptions(preallocate_categorical=True), or leave "
                f"it unset, to allow replicated runs."
            )
        raise ValueError(
            f"The candidate set supports at most n={n_ceiling} runs, but the "
            f"model needs at least n={lo} to be estimable. Increase "
            f"candidate_points (or raise cand_max with auto_candidate=True), "
            f"or relax constraint_expr if it filters out most candidates."
        )
    return min(max_n, n_ceiling)


def _termination_fields(
    achieved: float,
    target: float,
    tolerance: float,
    capped: bool,
    it_count: int,
    max_iter: int,
) -> Dict[str, Any]:
    """Machine-readable search-outcome fields (UX-7).

    A search that exhausts its limits used to be distinguishable from a
    successful one only by parsing warning strings; UIs and automation need
    structured ``status`` / ``target_met`` / ``termination_reason`` instead.
    """
    target_met = achieved + tolerance >= target
    if target_met:
        reason = "target_reached"
    elif capped:
        reason = "candidate_cap"
    elif it_count >= max_iter:
        reason = "max_iter"
    else:
        reason = "max_n"
    return {
        "status": "complete" if target_met else "partial",
        "target_met": bool(target_met),
        "termination_reason": reason,
        "tolerance_note": (
            f"Target met within tolerance. Achieved power is {target - achieved:.4g} below target."
            if target_met and achieved < target
            else None
        ),
    }


def _attach_model_matrix(
    result: Dict[str, Any],
    X: "np.ndarray",
    col_names: Optional[List[str]],
    formula: str,
    factors: "FactorSpec",
    run_warnings: Optional[List[str]] = None,
    warn: bool = True,
) -> Dict[str, Any]:
    """Attach the authoritative model matrix and its coding caveat (UX-53).

    Every public result — single-response, split-plot, blocked, and the
    multi-response envelope — passes through here (UX-57): power was computed
    on *X*, coded from the run's own data, and for data-dependent codings a
    downstream refit from ``design_df`` re-learns those parameters and yields
    a numerically different basis.

    *col_names* is used when its length matches; otherwise generic ``x0..``
    names are substituted. When *run_warnings* is given the caveat is appended
    there (the caller folds it into the report later); otherwise it is
    appended directly to ``result["report"]["warnings"]``.
    """
    X = np.asarray(X)
    cols = (
        list(col_names)
        if col_names is not None and len(col_names) == X.shape[1]
        else [f"x{j}" for j in range(X.shape[1])]
    )
    result["model_matrix"] = pd.DataFrame(X, columns=cols, index=result["design_df"].index)
    coding_note = coding_is_data_dependent(formula, factors) if warn else None
    if coding_note is not None:
        msg = (
            "The model coding is learned from the run's own data: "
            + coding_note
            + " Rebuilding the model matrix from design_df (e.g. a patsy/"
            "statsmodels refit of the exported design) re-learns those "
            "parameters and yields a numerically different basis than the "
            "one this power calculation used. Analyze against "
            "result['model_matrix'], or make the coding explicit in the "
            "formula (bs(x, knots=[...], lower_bound=..., upper_bound=...); "
            "C(..., levels=[...]))."
        )
        warnings.warn(msg, RuntimeWarning)
        if run_warnings is not None:
            run_warnings.append(msg)
        else:
            result["report"].setdefault("warnings", []).append(msg)
    return result


def _names_for(formula: str, design_df: "pd.DataFrame", width: int) -> Optional[List[str]]:
    """Parameter names for a width-*width* matrix of *formula* over *design_df*.

    Names do not depend on learned coding values, so deriving them from the
    design rows is safe; the width check guards the level-subset case. Returns
    None when the names cannot be derived or do not match."""
    try:
        _, names = build_model_matrix(formula, design_df)
    except Exception:
        return None
    return list(names) if len(names) == width else None


def _mr_envelope(
    design_df: "pd.DataFrame",
    report: Dict[str, Any],
    X: "Optional[np.ndarray]" = None,
    formula: Optional[str] = None,
    factors: "Optional[FactorSpec]" = None,
    responses: "Optional[List[Tuple[str, str, np.ndarray, Optional[List[str]]]]]" = None,
) -> Dict[str, Any]:
    """Wrap a multi-response result in the unified envelope (UX-6).

    Both ``find_optimal_design`` and ``find_multiresponse_design`` return
    the same envelope (``design_df``, ``model_matrix``, ``buckets_df``,
    ``report``). The multi-response metadata that used to live at the top
    level (``n``, ``achieved_power``, ``responses``, joint/split-plot fields,
    …) now lives inside ``report``, so every consumer reads
    ``result["design_df"]`` and ``result["report"][...]`` regardless of mode.

    ``X`` is the GLOBAL-formula model matrix; it becomes ``model_matrix``.
    *responses* is ``[(name, effective_formula, X_k, names_k), ...]`` — the
    per-response bases each response's power was actually computed on. They
    become ``model_matrices[name]`` (ordered as configured), which is the
    authority for a response whose formula differs from the global one
    (compound mode, UX-63): the global matrix is NOT what such a response
    was powered on. The data-dependent-coding check runs over EVERY
    effective formula, and one consolidated warning names the affected
    responses.
    """
    env: Dict[str, Any] = {
        "design_df": design_df,
        "buckets_df": _buckets_df(design_df),
        "report": report,
    }
    if X is not None and formula is not None and factors is not None:
        _attach_model_matrix(
            env,
            X,
            _names_for(formula, design_df, np.asarray(X).shape[1]),
            formula,
            factors,
            warn=responses is None,  # consolidated per-response warning below
        )
    if responses is not None and factors is not None:
        mats: Dict[str, pd.DataFrame] = {}
        _note_cache: Dict[str, Optional[str]] = {}
        affected: List[Tuple[str, str]] = []
        for name, f_k, X_k, names_k in responses:
            X_k = np.asarray(X_k)
            cols = (
                list(names_k)
                if names_k is not None and len(names_k) == X_k.shape[1]
                else [f"x{j}" for j in range(X_k.shape[1])]
            )
            mats[name] = pd.DataFrame(X_k, columns=cols, index=design_df.index)
            if f_k not in _note_cache:
                _note_cache[f_k] = coding_is_data_dependent(f_k, factors)
            if _note_cache[f_k] is not None:
                affected.append((name, f_k))
        env["model_matrices"] = mats
        if affected:
            _resp_desc = "; ".join(f"'{n}' ({f!r})" for n, f in affected)
            msg = (
                "The model coding for response(s) "
                + _resp_desc
                + " is learned from the run's own data. Rebuilding a model "
                "matrix from design_df re-learns those parameters and yields "
                "a numerically different basis than the one each response's "
                "power calculation used. Analyze each response against "
                "result['model_matrices'][name], or make the coding explicit "
                "in the formula (bs(x, knots=[...], lower_bound=..., "
                "upper_bound=...); C(..., levels=[...]))."
            )
            warnings.warn(msg, RuntimeWarning)
            env["report"].setdefault("warnings", []).append(msg)
    return env


def _target_missed_warning(
    final_power: float,
    target: float,
    final_n: int,
    run_limit: int,
    max_n: int,
    max_iter: int,
    kind: str = "Design",
) -> str:
    """Warning text for a search that ended below the target power.

    Names the limit that actually stopped the search. ``run_limit`` is the
    largest n the search could use: ``max_n``, or less when the candidate set
    or the whole-plot size caps it.
    """
    _power = f"estimated power is {final_power:.4f} (target {target:.4f})"
    if final_n >= run_limit:
        if run_limit >= max_n:
            return (
                f"Target power not reached. {kind} uses all {final_n} runs allowed by "
                f"max_n={max_n}; {_power}. Increase max_n to let the search add runs, or "
                "plan for the lower power."
            )
        return (
            f"Target power not reached. {kind} uses {final_n} runs, the most the search "
            f"could use within max_n={max_n}; {_power}."
        )
    return (
        f"Target power not reached. The search stopped after max_iter={max_iter} steps "
        f"at n={final_n} without reaching max_n={max_n}; {_power}. Increase max_iter."
    )


def _candidate_cap_warning(max_n: int, capped_max_n: int, n_cand: int) -> str:
    """Warning text for when the candidate-set cap truncated a failed search."""
    return (
        f"The sample-size search was capped at n={capped_max_n} by the "
        f"candidate set size (n_cand={n_cand}) before reaching "
        f"max_n={max_n}, and the target power was not achieved. Increase "
        f"candidate_points (or cand_max with auto_candidate=True) so the "
        f"search can explore larger n, or reduce max_n to silence this "
        f"warning."
    )


def find_optimal_design(
    formula: str,
    factors: FactorSpec,
    power_cfg: Union[PowerContrastConfig, PowerR2Config, PowerGLMContrastConfig],
    design_opts: Optional[DesignOptions] = None,
    export_diagnostics_to: Optional[str] = None,
    export_report_to: Optional[str] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,  # ADDED
    on_progress: "Optional[Union[Callable[[ProgressEvent], None], ProgressReporter]]" = None,
) -> Dict[str, Any]:
    """
    Build an I-optimal design and ensure (or approach) the requested power.

    Parameters
    ----------
    formula : str
        Patsy model formula (e.g., "~ 1 + A + B + A:B").
    factors : dict
        Factor specifications:
          • continuous: (low, high) tuples
          • categorical: list of levels
    power_cfg : PowerContrastConfig or PowerR2Config
        Target test configuration (contrast-based or global R²).
    design_opts : DesignOptions, optional
        Design generation and numerical options.
    export_diagnostics_to : str, optional
        If provided, exports diagnostics (plots/tables) to this path.
    export_report_to : str, optional
        If provided, writes a self-contained HTML report to this path (or
        directory).  Requires ``jinja2``; install with
        ``pip install "lattice-doe[report]"``.  A failure here does
        **not** prevent the design result from being returned.
    progress_callback : callable, optional
        Function to call after each iteration, passing the current 'report' dict.
        Useful for logging or progress bars. (Legacy; prefer ``on_progress``.)
    on_progress : callable or ProgressReporter, optional
        Unified progress sink (UX-3). Receives :class:`~lattice_doe.progress.
        ProgressEvent` objects describing phase transitions and each bisection
        iteration. Pass a :class:`~lattice_doe.progress.ProgressReporter` to
        control throttling or supply a cancellation predicate; a bare callable
        is wrapped in a default reporter. Raising
        :class:`~lattice_doe.progress.SearchCancelled` (via the reporter's
        cancellation predicate) aborts the search.

    Returns
    -------
    dict with keys:
      - design_df (DataFrame)     : chosen design (n x k), factor space
      - model_matrix (DataFrame)  : the design's model matrix (n x p), coded
        from the run's candidate set — the exact basis this power calculation
        used. When the formula's coding is learned from the data (spline
        knots, derived categorical levels), re-deriving the matrix from
        design_df re-learns those parameters and yields a numerically
        different basis (UX-53); downstream analysis must use this matrix, or
        the formula must fix its parameters explicitly (``bs(x, knots=[...],
        lower_bound=..., upper_bound=...)``, ``C(..., levels=[...])``). A
        RuntimeWarning (also recorded in ``report["warnings"]``) flags such
        formulas.
      - buckets_df (DataFrame)    : frequency of unique rows
      - report (dict)             : iteration info, dfs, power, λ, diagnostics, etc.
    """
    if design_opts is None:
        design_opts = DesignOptions()

    _reporter = _coerce_reporter(on_progress)

    # --- 1. Validate factors and inputs (early exit) ---
    if _reporter is not None:
        _reporter.emit(Phase.VALIDATING, message="Validating inputs", force=True)
    # Resolve discriminated {"type": ...} factor specs and warn on the
    # ambiguous [a, b]-under-C(...) case (UX-5) before anything consumes them.
    factors = normalize_factors(factors, formula)
    design_opts = design_opts.with_resolved_preallocation(factors)
    validate_factors(factors)
    p = _validate_api_inputs(formula, factors, power_cfg)

    # --- Blocking setup ---
    is_blocked = design_opts.n_blocks is not None and design_opts.n_blocks >= 2
    is_sp = _is_split_plot(design_opts)
    if is_sp and is_blocked:
        raise ValueError(
            "n_blocks and split_plot cannot both be set. "
            "Blocked split-plot (three-stratum) designs are not yet supported."
        )
    if is_blocked:
        if design_opts.block_factor_name in factors:
            raise ValueError(
                f"block_factor_name={design_opts.block_factor_name!r} collides with "
                f"an existing treatment factor. Choose a name not in: {list(factors)}."
            )
        aug_formula = blocked_formula(formula, design_opts.block_factor_name)
    else:
        aug_formula = formula
    p_treat = p  # treatment-only parameter count (for L validation)

    # --- 2/3. Build candidate set & cached model matrix ---
    # Sizing and generation both live in build_search_candidate so that
    # interfaces constructing a scenario contrast up front can reproduce this
    # run's exact coding by calling it with the same design_opts (UX-48).
    def _announce_candidate_size(n: int) -> None:
        if _reporter is not None:
            _reporter.emit(
                Phase.GENERATING_CANDIDATES,
                message=f"Generating {n} candidate points",
                target_power=power_cfg.power,
                force=True,
            )

    cand, candidate_points = build_search_candidate(
        formula,
        factors,
        design_opts,
        on_size=_announce_candidate_size,
    )
    X_cand, _treat_col_names = build_model_matrix(formula, cand)

    # Re-check p against the realized candidate set — the authoritative model
    # dimension. The preview p is exact whenever the categorical cross fits
    # under the preview cap; above the cap it is a provisional compact count
    # that derived cross-factor terms (e.g. C(a + b)) can undercount, so a
    # realized p that is LARGER is expected there and adopted silently. A
    # realized p that is SMALLER means the candidate set genuinely lost a
    # factor level — e.g. a constraint or cat_cells_cap left some level with
    # 0 candidate rows — which deserves a warning.
    if X_cand.shape[1] != p:
        if X_cand.shape[1] < p:
            warnings.warn(
                f"Model parameter count dropped from p={p} (full model) to "
                f"p={X_cand.shape[1]} (realized candidate set). Using new p. "
                "Some factor levels received 0 candidate rows (check "
                "constraints or cat_cells_cap)."
            )
        p = X_cand.shape[1]
        p_treat = p  # keep p_treat in sync after candidate set update
        if power_cfg.max_n <= p:
            raise ValueError(
                f"power_cfg.max_n ({power_cfg.max_n}) must be > p ({p}). "
                "p changed after building full candidate set."
            )

    # For blocked designs: compute p_full from augmented formula.
    # Use the full candidate set (so every categorical treatment level appears),
    # augmented with cyclic block labels (so every block level appears at least
    # once). Pinning categorical treatment factors to a single level instead
    # would cause Patsy to omit their dummy columns, undercount p_full relative
    # to p_treat, and trigger a false "no block dummy columns" error.
    if is_blocked:
        _blk_labels = [f"B{i + 1}" for i in range(design_opts.n_blocks)]
        _cand_aug_tmp = cand.copy()
        _n_cand_tmp = len(_cand_aug_tmp)
        # Ensure every block label appears at least once (pad if candidate is tiny)
        if _n_cand_tmp < design_opts.n_blocks:
            _pad = pd.concat(
                [cand.iloc[[0]]] * (design_opts.n_blocks - _n_cand_tmp),
                ignore_index=True,
            )
            _cand_aug_tmp = pd.concat([_cand_aug_tmp, _pad], ignore_index=True)
        _cand_aug_tmp[design_opts.block_factor_name] = [
            _blk_labels[i % design_opts.n_blocks] for i in range(len(_cand_aug_tmp))
        ]
        try:
            _X_aug_sample, _aug_col_names = build_model_matrix(aug_formula, _cand_aug_tmp)
            p_full = _X_aug_sample.shape[1]
        except Exception as _e:
            raise ValueError(
                f"Failed to build augmented blocked formula {aug_formula!r}: {_e}"
            ) from _e
        p_block_cols = p_full - p_treat
        if p_block_cols < 1:
            raise ValueError(
                f"Blocked model has no block dummy columns "
                f"(p_full={p_full}, p_treat={p_treat}). "
                "Check that block_factor_name does not conflict with existing factors."
            )
    else:
        p_full = p_treat
        p_block_cols = 0

    # --- 4. Two-phase search for minimum n that meets the power target ---
    # Phase 1 — bisection: narrows the feasible range in O(log max_n) iterations.
    # Phase 2 — linear verification: because each n rebuilds an independent
    # I-optimal design via random starts, achieved power can be non-monotone.
    # After bisection finds a candidate n*, we scan linearly downward through a
    # small window to catch any smaller feasible n that bisection may have jumped.
    if isinstance(power_cfg, PowerGLMContrastConfig):
        mode: Literal["contrast", "r2", "glm"] = "glm"
    elif isinstance(power_cfg, PowerContrastConfig):
        mode = "contrast"
    else:
        mode = "r2"
    target = power_cfg.power
    tol = power_cfg.tol_power

    # Validate mode-specific contrast dimensions up front (before the loop)
    if mode in ("contrast", "glm"):
        if power_cfg.L.shape[1] != p_treat:
            raise ValueError(
                f"Contrast L has {power_cfg.L.shape[1]} columns but model has "
                f"p_treat={p_treat} treatment parameters."
            )
        q = power_cfg.L.shape[0]
        if power_cfg.delta.shape != (q,):
            raise ValueError(f"delta must be shape ({q},), got {power_cfg.delta.shape}.")
        # Align L to the augmented (blocked) model matrix by column name —
        # shared with the fixed-design analysis functions so the two can
        # never disagree (UX-62).
        if is_blocked and p_block_cols > 0:
            L_eff = align_contrast_to_columns(
                power_cfg.L, list(_treat_col_names), list(_aug_col_names)
            )
        else:
            L_eff = power_cfg.L
    else:
        L_eff = None

    # GLM power reads L from its config object; give it the aligned L when blocked.
    if mode == "glm" and L_eff is not None and L_eff is not power_cfg.L:
        glm_cfg = cast(PowerGLMContrastConfig, power_cfg)
        ref = glm_cfg.reference
        if ref is not None:
            ref = align_contrast_to_columns(
                ref[None, :], list(_treat_col_names), list(_aug_col_names)
            )[0]
        glm_cfg_eff: Any = replace(glm_cfg, L=L_eff, reference=ref)
    else:
        glm_cfg_eff = power_cfg

    # =========================================================================
    # Split-plot path — bisection over n_whole_plots, then Phase 2 scan
    # =========================================================================
    if is_sp and mode == "glm":
        raise ValueError(
            "GLM power configs (PowerGLMContrastConfig) are not supported with "
            "split-plot designs in Phase 1. Use a non-split-plot design, or "
            "await Phase 2 support (weighted GLS exchange)."
        )
    if is_sp:
        sp_opts = design_opts.split_plot
        _validate_htc_factors(sp_opts.htc_factors, factors)
        subplots_per_wp = (
            sp_opts.subplots_per_wp
            if sp_opts.subplots_per_wp is not None
            else _auto_subplots_per_wp(p, sp_opts.n_whole_plots)
        )
        etc_factors = [f for f in factors if f not in sp_opts.htc_factors]
        sigma_sp = power_cfg.sigma if mode == "contrast" else 1.0

        # Split candidate budget proportionally across WP and SP strata.
        _n_htc = len(sp_opts.htc_factors)
        _n_etc = len(etc_factors)
        _n_all = max(1, _n_htc + _n_etc)
        _n_wp_cand = max(10, int(candidate_points * _n_htc / _n_all))
        _n_sp_cand = max(10, int(candidate_points * _n_etc / _n_all)) if _n_etc > 0 else 1

        max_n_wp = power_cfg.max_n // subplots_per_wp
        lo_wp = sp_opts.n_whole_plots  # user's minimum
        hi_wp = max_n_wp + 1  # exclusive sentinel

        best: Optional[Dict[str, Any]] = None
        it = 0
        _run_warnings: List[str] = []
        _strategy_parts: List[str] = ["bisection"]
        _ran_phase2 = False
        _verify_window = 0
        t_start = time.perf_counter()

        def _sp_eval(n_wp_: int) -> Optional[Dict[str, Any]]:
            """Build SP design at n_wp_, compute power; return result dict or None."""
            n_total_ = n_wp_ * subplots_per_wp
            sp_cand_ = build_split_plot_candidate(
                factors,
                sp_opts.htc_factors,
                n_wp_,
                subplots_per_wp,
                random_state=design_opts.random_state,
                candidate_points=candidate_points,
                constraint_func=design_opts.constraint_func,
            )
            design_df_, X_ = build_split_plot_design(
                sp_cand_,
                formula,
                n_wp_,
                subplots_per_wp,
                sp_opts.htc_factors,
                sp_opts.eta,
                factors=factors,
                criterion=design_opts.criterion,
                starts=design_opts.starts,
                max_iter=design_opts.max_iter,
                random_state=design_opts.random_state,
                jitter=design_opts.xtx_jitter,
                constraint_func=design_opts.constraint_func,
                n_wp_cand=_n_wp_cand,
                n_sp_cand=_n_sp_cand,
            )
            Z_ = build_whole_plot_indicator(n_total_, n_wp_, subplots_per_wp)
            if mode == "contrast":
                _, _p_names = build_model_matrix(formula, design_df_)
                _all_fcols = [c for c in design_df_.columns if c != "__wp_id__"]
                _htc_cols = htc_factor_cols_from_names(
                    _p_names,
                    sp_opts.htc_factors,
                    _all_fcols,
                )
                try:
                    pr_ = contrast_power_sp(
                        cast(np.ndarray, L_eff),
                        power_cfg.delta,
                        X_,
                        Z_,
                        sigma_sp=sigma_sp,
                        eta=sp_opts.eta,
                        alpha=power_cfg.alpha,
                        df_method=sp_opts.df_method,
                        jitter=design_opts.xtx_jitter,
                        htc_factor_cols=_htc_cols,
                    )
                except ValueError as _e:
                    if "no error degrees of freedom" in str(_e):
                        # Saturated stratum at this n_wp (SR-15): the design
                        # cannot support the test — search higher.
                        return None
                    raise
                df_num_ = int(np.linalg.matrix_rank(power_cfg.L))
            else:
                _, _p_names = build_model_matrix(formula, design_df_)
                _all_fcols = [c for c in design_df_.columns if c != "__wp_id__"]
                _htc_cols = htc_factor_cols_from_names(
                    _p_names,
                    sp_opts.htc_factors,
                    _all_fcols,
                )
                try:
                    pr_ = global_r2_power_sp(
                        power_cfg.r2_target,
                        X_,
                        Z_,
                        sigma_sp=sigma_sp,
                        eta=sp_opts.eta,
                        alpha=power_cfg.alpha,
                        df_method=sp_opts.df_method,
                        lambda_mode=power_cfg.lambda_mode,
                        jitter=design_opts.xtx_jitter,
                        htc_factor_cols=_htc_cols,
                    )
                except ValueError:
                    # Sub-plot stratum df <= 0 at this n_wp: the design cannot
                    # support the test — treat as infeasible and search higher.
                    return None
                df_num_ = _r2_df_num(X_)
            if np.isnan(pr_.power):
                return None
            # Report the df actually used by the power computation (SR-22):
            # stratum df for eta > 0, pooled OLS df at the eta = 0 shortcut
            # (which delegates to the OLS power functions).
            if sp_opts.eta == 0.0:
                df_denom_ = int(n_total_ - np.linalg.matrix_rank(X_))
            elif mode == "contrast":
                _is_wp_r = classify_contrasts(
                    np.atleast_2d(np.asarray(L_eff, dtype=float)),
                    _htc_cols,
                    X_.shape[1],
                )
                _dfs_r = split_plot_df_denom(X_, Z_, _is_wp_r, sp_opts.df_method, _htc_cols or None)
                if np.all(_dfs_r == _dfs_r[0]):
                    df_denom_ = int(_dfs_r[0])
                else:
                    # Stratum-spanning per-row fallback: 1-df tests; report
                    # the conservative (smallest) denominator df.
                    df_denom_ = int(_dfs_r.min())
                    df_num_ = 1
            else:
                df_denom_ = int(split_plot_r2_df_denom(X_, Z_, _htc_cols or None))
            return {
                "design_df": design_df_,
                "buckets_df": _buckets_df(design_df_),
                "_X": X_,
                "_n_wp": n_wp_,
                "report": {
                    "n": int(n_total_),
                    "p": int(p),
                    "df_num": int(df_num_),
                    "df_denom": int(df_denom_),
                    "alpha": float(power_cfg.alpha),
                    "target_power": float(target),
                    "achieved_power": float(pr_.power),
                    "noncentrality_lambda": float(pr_.lam),
                    "diagnostics": compute_design_metrics(X_),
                    "criterion": design_opts.criterion,
                    "algo": design_opts.algo,
                    "starts": design_opts.starts,
                    "workers": design_opts.workers,
                    "candidate_points": int(candidate_points),
                    "block_structure": None,
                    "p_treat": int(p_treat),
                    "split_plot": {
                        "n_whole_plots": int(n_wp_),
                        "subplots_per_wp": int(subplots_per_wp),
                        "n_total": int(n_total_),
                        "eta": float(sp_opts.eta),
                        "htc_factors": list(sp_opts.htc_factors),
                        "etc_factors": list(etc_factors),
                        "df_method": str(sp_opts.df_method),
                    },
                },
            }

        if _reporter is not None:
            _reporter.emit(
                Phase.OPTIMIZING,
                message="Searching over whole-plot count for target power",
                target_power=target,
                force=True,
            )

        # Phase 1 — bisection over n_whole_plots
        while lo_wp < hi_wp and it < power_cfg.max_iter:
            n_wp = (lo_wp + hi_wp) // 2
            it += 1
            # Pre-build event (forced): never throttled behind the preceding
            # forced phase event, so the current trial is visible and
            # cancellation is honored before the expensive GLS build.
            if _reporter is not None:
                _reporter.emit(
                    Phase.OPTIMIZING,
                    message=f"Building split-plot design at n_wp={n_wp}",
                    iteration=it,
                    trial_n=int(n_wp * subplots_per_wp),
                    target_power=target,
                    force=True,
                )
            ev = _sp_eval(n_wp)
            if ev is None:
                _run_warnings.append(f"Power is NaN at n_wp={n_wp}. Searching higher.")
                lo_wp = n_wp + 1
                continue
            ev["report"]["iteration"] = it
            if _reporter is not None:
                _reporter.emit(
                    Phase.OPTIMIZING,
                    message=(
                        f"n_wp={n_wp}: power="
                        f"{ev['report']['achieved_power']:.4f} (target {target:.4f})"
                    ),
                    iteration=it,
                    trial_n=int(ev["report"]["n"]),
                    current_power=float(ev["report"]["achieved_power"]),
                    target_power=target,
                )
            if progress_callback:
                try:
                    progress_callback(ev["report"])
                except Exception as e:
                    warnings.warn(f"Progress callback failed: {e}", RuntimeWarning)
            if ev["report"]["achieved_power"] + tol >= target:
                # Achiever replaces any non-achiever fallback (SR-25).
                _best_achieves = (
                    best is not None and best["report"]["achieved_power"] + tol >= target
                )
                if not _best_achieves or n_wp <= best["_n_wp"]:
                    best = ev
                hi_wp = n_wp
            else:
                if best is None or (
                    best["report"]["achieved_power"] + tol < target
                    and ev["report"]["achieved_power"] > best["report"]["achieved_power"]
                ):
                    best = ev
                lo_wp = n_wp + 1

        # Phase 2 — linear scan downward
        if best is not None and best["report"]["achieved_power"] + tol >= target:
            n_wp_star = best["_n_wp"]
            verify_window = min(max(3, n_wp_star // 5), max(0, power_cfg.max_iter - it))
            _verify_window = verify_window
            if _reporter is not None:
                _reporter.emit(
                    Phase.VERIFYING,
                    message=f"Verifying smaller whole-plot counts below n_wp={n_wp_star}",
                    trial_n=int(best["report"]["n"]),
                    current_power=float(best["report"]["achieved_power"]),
                    target_power=target,
                    force=True,
                )
            # Exclusive stop: subtract 1 from the user minimum so the scan
            # can re-check n_whole_plots itself (SR-19).
            for n_wp_chk in range(
                n_wp_star - 1,
                max(max(2, sp_opts.n_whole_plots) - 1, n_wp_star - verify_window - 1),
                -1,
            ):
                if it >= power_cfg.max_iter:
                    break
                _ran_phase2 = True
                it += 1
                # Per-check forced event: cancellation honored between builds.
                if _reporter is not None:
                    _reporter.emit(
                        Phase.VERIFYING,
                        message=f"Verifying at n_wp={n_wp_chk}",
                        iteration=it,
                        trial_n=int(n_wp_chk * subplots_per_wp),
                        target_power=target,
                        force=True,
                    )
                ev = _sp_eval(n_wp_chk)
                if ev is None or ev["report"]["achieved_power"] + tol < target:
                    continue
                ev["report"]["iteration"] = it
                if progress_callback:
                    try:
                        progress_callback(ev["report"])
                    except Exception as e:
                        warnings.warn(f"Progress callback failed: {e}", RuntimeWarning)
                best = ev

        if _ran_phase2:
            _strategy_parts.append("verification")
        elapsed_sec = time.perf_counter() - t_start

        if best is None:
            raise RuntimeError(
                "Failed to generate any valid split-plot design. "
                "Try increasing power_cfg.max_n or max_iter."
            )

        final_power = best["report"]["achieved_power"]
        if final_power + power_cfg.tol_power < target:
            _msg = _target_missed_warning(
                final_power,
                target,
                int(best["report"]["n"]),
                max_n_wp * subplots_per_wp,
                power_cfg.max_n,
                power_cfg.max_iter,
                kind="Split-plot design",
            )
            warnings.warn(_msg, RuntimeWarning)
            _run_warnings.append(_msg)

        best["report"].update(
            {
                "iteration": it,
                "elapsed_sec": round(float(elapsed_sec), 4),
                "search_strategy": "+".join(_strategy_parts),
                "verify_window": int(_verify_window),
                "random_state": (
                    int(design_opts.random_state) if design_opts.random_state is not None else None
                ),
                "warnings": list(_run_warnings),
                **_termination_fields(
                    achieved=final_power,
                    target=target,
                    tolerance=power_cfg.tol_power,
                    capped=False,
                    it_count=it,
                    max_iter=power_cfg.max_iter,
                ),
            }
        )

        if export_diagnostics_to:
            try:
                export_paths = export_diagnostics(
                    X=best["_X"],
                    design_df=best["design_df"],
                    output_path=export_diagnostics_to,
                    feature_names=None,
                    formats=["html", "csv"],
                    include_data=True,
                )
                best["report"]["diagnostic_exports"] = {k: str(v) for k, v in export_paths.items()}
            except Exception as e:
                best["report"]["diagnostic_exports_error"] = str(e)

        if export_report_to is not None:
            try:
                from .report import generate_report

                report_path = generate_report(
                    result=best,
                    formula=formula,
                    factors=factors,
                    power_cfg=power_cfg,
                    output_path=export_report_to,
                    include_power_curve=False,
                )
                best["report"]["report_path"] = str(report_path)
            except Exception as e:
                best["report"]["report_path_error"] = str(e)

        if _reporter is not None:
            _rep = best["report"]
            _reporter.emit(
                Phase.DONE,
                message=(
                    f"Done: n={_rep.get('n')}, power="
                    f"{_rep.get('achieved_power', float('nan')):.4f} "
                    f"({_rep.get('status', 'complete')})"
                ),
                trial_n=_rep.get("n"),
                current_power=_rep.get("achieved_power"),
                target_power=target,
                force=True,
            )

        # Same four-key contract as every other mode (UX-57): the split-plot
        # GLS matrix is the basis power used, and it comes from separately
        # built WP/SP pools — a design_df refit re-learns any data-dependent
        # coding from just these n rows.
        _attach_model_matrix(
            best,
            best["_X"],
            _names_for(formula, best["design_df"], np.asarray(best["_X"]).shape[1]),
            formula,
            factors,
        )
        best.pop("_n_wp", None)
        best.pop("_X", None)
        return best
    # =========================================================================
    # End split-plot path
    # =========================================================================

    lo = max(p_full + 1, design_opts.n_blocks if is_blocked else 1)
    # Blocked designs draw each block independently from the candidate set, so
    # they support up to n_blocks * n_cand total runs; unblocked designs draw
    # all n runs from the pool at once.
    # Blocked R² mode: the tested predictors are the treatment slopes only;
    # block dummies are adjustment columns (reduce error df, not tested).
    # X_cand is the treatment-only model matrix, so _r2_df_num(X_cand) gives
    # the correct numerator df including implicit-intercept handling (SR-17).
    _blocked_r2_df_num: Optional[int] = (
        _r2_df_num(X_cand) if (is_blocked and mode == "r2") else None
    )

    # Categorical columns from the factor SPEC, not dtype inference (SR-28):
    # numeric-coded categories like {"g": [0, 1, 2]} have numeric dtype but
    # are categorical factors.
    from .candidate import spec_cat_cols

    _spec_cat_cols = spec_cat_cols(factors)

    _n_cand = len(cand)
    # Blocked designs replicate too since the per-block searches thread the
    # factor spec (TD-9): with auto-balanced blocks the reachable n is not
    # bounded by the candidate pool.
    _prealloc_replicates = (
        design_opts.preallocate_categorical
        and bool(_spec_cat_cols)
        and (not is_blocked or design_opts.block_sizes is None)
    )
    # Explicit block_sizes pin the total run count to their sum: the only n
    # build_blocked_design can realize. A bisection over other sizes would
    # probe layouts the blocks cannot produce and crash on the sum check
    # (RV-3 — pre-fix, block_sizes=[4,4] probed n=6 and raised). Degenerate
    # the search to exactly that n and report its achieved power.
    _fixed_block_layout = is_blocked and design_opts.block_sizes is not None
    if is_blocked and design_opts.block_sizes is not None:  # restated so mypy narrows
        _fixed_total = int(sum(design_opts.block_sizes))
        if _fixed_total < lo:
            raise ValueError(
                f"sum(block_sizes)={_fixed_total} is too small to estimate the "
                f"blocked model (needs at least {lo} runs: p_full + 1, and one "
                "run per block). Increase the block sizes."
            )
        # Conflicting caps are a config error, not a search outcome: without
        # this check the loop exits unentered and the unrelated "power
        # calculation failed repeatedly" RuntimeError surfaces (RV-6).
        if _fixed_total > power_cfg.max_n:
            raise ValueError(
                f"sum(block_sizes)={_fixed_total} exceeds max_n={power_cfg.max_n}: "
                "a fixed block layout is evaluated exactly at its total run "
                "count. Raise max_n or shrink the block sizes."
            )
        lo = _fixed_total
        _capped_max_n = _fixed_total
    elif _prealloc_replicates:
        # Pre-allocation treats per-cell allocation counts as replication
        # counts (SR-6), so the reachable n is not bounded by the candidate
        # pool — exact optimal designs replicate categorical cells.
        _capped_max_n = power_cfg.max_n
    else:
        _n_ceiling = _n_cand * design_opts.n_blocks if is_blocked else _n_cand
        _capped_max_n = _capped_search_max_n(power_cfg.max_n, _n_ceiling, lo, factors)
    hi = _capped_max_n + 1  # exclusive sentinel — hi is only updated to evaluated achievers

    best: Optional[Dict[str, Any]] = None
    grew_candidates_once = False
    it = 0  # iteration counter

    # --- Run-metadata tracking (enriches the final report) ---
    t_start = time.perf_counter()
    _run_warnings: List[str] = []  # compact list of warning messages issued
    _verify_window: int = 0  # Phase 2 window size (0 if Phase 2 didn't run)
    _ran_phase2: bool = False  # True if at least one Phase 2 iteration executed
    _strategy_parts: List[str] = ["bisection"]  # build search_strategy string incrementally

    # Common kwargs forwarded to every build_i_opt_design_with_idx call
    _search_kwargs: Dict[str, Any] = dict(
        cand=cand,
        formula=formula,
        criterion=design_opts.criterion,
        n_start=design_opts.starts,
        algo=design_opts.algo,
        max_iter=design_opts.max_iter,
        random_state=design_opts.random_state,
        workers=design_opts.workers,
        parallel_seed_stride=design_opts.parallel_seed_stride,
        jitter=design_opts.xtx_jitter,
        preallocate_categorical=bool(design_opts.preallocate_categorical),
        alloc_min_per_cell=design_opts.alloc_min_per_cell,
        alloc_max_per_cell=design_opts.alloc_max_per_cell,
        alloc_wynn_max_iter=design_opts.alloc_wynn_max_iter,
        alloc_wynn_tol=design_opts.alloc_wynn_tol,
        cat_cells_cap=design_opts.cat_cells_cap,
        factors=factors,
    )

    # Kwargs for build_blocked_design (blocked mode only)
    _blocked_kwargs: Dict[str, Any] = (
        dict(
            cand=cand,
            formula=formula,
            n_blocks=design_opts.n_blocks,
            block_sizes=design_opts.block_sizes,
            block_factor_name=design_opts.block_factor_name,
            aug_formula=aug_formula,
            criterion=design_opts.criterion,
            n_start=design_opts.starts,
            algo=design_opts.algo,
            max_iter=design_opts.max_iter,
            random_state=design_opts.random_state,
            workers=design_opts.workers,
            parallel_seed_stride=design_opts.parallel_seed_stride,
            jitter=design_opts.xtx_jitter,
            preallocate_categorical=bool(design_opts.preallocate_categorical),
            alloc_min_per_cell=design_opts.alloc_min_per_cell,
            alloc_max_per_cell=design_opts.alloc_max_per_cell,
            alloc_wynn_max_iter=design_opts.alloc_wynn_max_iter,
            alloc_wynn_tol=design_opts.alloc_wynn_tol,
            cat_cells_cap=design_opts.cat_cells_cap,
            factors=factors,
        )
        if is_blocked
        else {}
    )

    if _reporter is not None:
        _reporter.emit(
            Phase.OPTIMIZING,
            message="Searching for the minimum n meeting target power",
            target_power=target,
            force=True,
        )

    while lo < hi and it < power_cfg.max_iter:
        n = (lo + hi) // 2
        if n > power_cfg.max_n:
            lo = hi  # out of range; exit
            break
        it += 1

        # Pre-build event (UX-3): fires before the potentially long design
        # build so pollers see "building n=…" immediately, bounding the
        # silent interval to one build cycle. Forced so it is never throttled
        # behind the immediately-preceding forced phase event (a build can then
        # run for a long time without exposing the current trial n).
        if _reporter is not None:
            _reporter.emit(
                Phase.OPTIMIZING,
                message=f"Building design at n={n}",
                iteration=it,
                trial_n=int(n),
                target_power=target,
                force=True,
            )

        # 1) Build I-optimal design at n
        if is_blocked:
            design_df, X = build_blocked_design(n=n, **_blocked_kwargs)
            selected_idx = None
        else:
            design_df, selected_idx, _ = build_i_opt_design_with_idx(n=n, **_search_kwargs)
            X = X_cand[selected_idx, :]

        # 2) Compute power
        if mode == "glm":
            _glm_res = glm_contrast_power(glm_cfg_eff, X, jitter=design_opts.xtx_jitter)
            power, lam = _glm_res.power, _glm_res.lam
            df_num = int(np.linalg.matrix_rank(power_cfg.L))
        elif mode == "contrast":
            power, lam = contrast_power(
                L=cast(np.ndarray, L_eff),
                delta=power_cfg.delta,
                X=X,
                sigma=power_cfg.sigma,
                alpha=power_cfg.alpha,
                jitter=design_opts.xtx_jitter,
            )
            df_num = int(np.linalg.matrix_rank(power_cfg.L))
        else:
            power, lam = global_r2_power(
                r2_target=power_cfg.r2_target,
                X=X,
                alpha=power_cfg.alpha,
                lambda_mode=power_cfg.lambda_mode,
                df_num=_blocked_r2_df_num,
            )
            df_num = (
                _blocked_r2_df_num
                if _blocked_r2_df_num is not None
                else _r2_df_num(X)  # slopes only, matching global_r2_power
            )

        # NaN → singular design at this n; treat as insufficient and search higher
        if np.isnan(power):
            _msg = f"Power is NaN at n={n} (singular design). Searching higher n."
            warnings.warn(_msg, RuntimeWarning)
            _run_warnings.append(_msg)
            lo = n + 1
            continue

        df_denom = int(X.shape[0] - np.linalg.matrix_rank(X))
        diags = compute_design_metrics(X, X_cand=X_cand if not is_blocked else None)

        # Optional one-time candidate growth if conditioning is poor; re-evaluate at same n
        if (
            design_opts.allow_candidate_growth
            and not is_blocked
            and not grew_candidates_once
            and diags.get("condition_number", np.inf) > 1e3  # κ(X) scale (SR-21)
        ):
            grew_candidates_once = True
            _grown_points = min(
                int(candidate_points * design_opts.growth_factor),
                design_opts.cand_max,
            )
            _cand_new = build_candidate(
                factors=factors,
                candidate_points=_grown_points,
                seed=design_opts.random_state,
                constraint_func=design_opts.constraint_func,
                cat_cells_cap=design_opts.cat_cells_cap,
            )
            # Growth must never shrink the pool: the capped search bound (hi)
            # was computed from the original candidate count, and later
            # iterations may request up to that bound. Constraint filtering
            # can in principle retain fewer rows despite more requested
            # points; keep the pre-growth evaluation for this n in that case.
            if len(_cand_new) >= _n_cand:
                _strategy_parts.append("growth")
                candidate_points = _grown_points
                cand = _cand_new
                _n_cand = len(cand)
                X_cand, _ = build_model_matrix(formula, cand)
                p = X_cand.shape[1]
                it += 1  # count the re-evaluation
                # Update cand in shared kwargs after candidate growth
                _search_kwargs["cand"] = cand
                design_df, selected_idx, _ = build_i_opt_design_with_idx(n=n, **_search_kwargs)
                X = X_cand[selected_idx, :]
                if mode == "glm":
                    _glm_res = glm_contrast_power(glm_cfg_eff, X, jitter=design_opts.xtx_jitter)
                    power, lam = _glm_res.power, _glm_res.lam
                    df_num = int(np.linalg.matrix_rank(power_cfg.L))
                elif mode == "contrast":
                    power, lam = contrast_power(
                        L=cast(np.ndarray, L_eff),
                        delta=power_cfg.delta,
                        X=X,
                        sigma=power_cfg.sigma,
                        alpha=power_cfg.alpha,
                        jitter=design_opts.xtx_jitter,
                    )
                    df_num = int(np.linalg.matrix_rank(power_cfg.L))
                else:
                    power, lam = global_r2_power(
                        r2_target=power_cfg.r2_target,
                        X=X,
                        alpha=power_cfg.alpha,
                        lambda_mode=power_cfg.lambda_mode,
                    )
                    df_num = _r2_df_num(X)
                if np.isnan(power):
                    _msg = f"Power is NaN at n={n} after candidate growth. Searching higher n."
                    warnings.warn(_msg, RuntimeWarning)
                    _run_warnings.append(_msg)
                    lo = n + 1
                    continue
                df_denom = int(X.shape[0] - np.linalg.matrix_rank(X))
                diags = compute_design_metrics(X, X_cand=X_cand if not is_blocked else None)

        buckets = _buckets_df(design_df)
        report = {
            "iteration": it,
            "n": int(n),
            "p": int(p),
            "df_num": int(df_num),
            "df_denom": int(df_denom),
            "alpha": float(power_cfg.alpha),
            "target_power": float(target),
            "achieved_power": float(power),
            "noncentrality_lambda": float(lam),
            "test_type": "wald_chi2" if mode == "glm" else "f",
            "diagnostics": diags,
            "criterion": design_opts.criterion,
            "algo": design_opts.algo,
            "starts": design_opts.starts,
            "workers": design_opts.workers,
            "candidate_points": int(candidate_points),
            "block_structure": (
                {
                    "n_blocks": design_opts.n_blocks,
                    "block_factor_name": design_opts.block_factor_name,
                }
                if is_blocked
                else None
            ),
            "p_treat": int(p_treat),
        }
        if mode == "glm":
            report["family"] = power_cfg.family
            report["link"] = power_cfg.link
            report["baseline"] = float(power_cfg.baseline)
            report["glm_weight"] = float(glm_fisher_weight(power_cfg))
            report["df2"] = None

        if progress_callback:
            try:
                progress_callback(report)
            except Exception as e:
                warnings.warn(f"Progress callback failed: {e}", RuntimeWarning)

        if _reporter is not None:
            _reporter.emit(
                Phase.OPTIMIZING,
                message=f"n={n}: power={power:.4f} (target {target:.4f})",
                iteration=it,
                trial_n=int(n),
                current_power=float(power),
                target_power=target,
            )

        # Bisection step: if power achieved, record minimum-n achiever and search lower;
        # otherwise record best non-achiever as fallback and search higher.
        if power + tol >= target:
            # An achiever always replaces a non-achiever fallback (SR-25:
            # comparing n against a non-achiever's n discarded every achiever
            # found after an initial failing probe); among achievers, keep
            # the smallest n.
            _best_achieves = best is not None and best["report"]["achieved_power"] + tol >= target
            if not _best_achieves or int(n) <= int(best["report"]["n"]):
                best = {
                    "design_df": design_df,
                    "buckets_df": buckets,
                    "report": report,
                    "_selected_idx": selected_idx,
                    "_X_cand": X_cand,
                    "_X": X,
                }
            hi = n  # search for smaller achiever
        else:
            if best is None or (
                best["report"]["achieved_power"] + tol < target
                and power > best["report"]["achieved_power"]
            ):
                best = {
                    "design_df": design_df,
                    "buckets_df": buckets,
                    "report": report,
                    "_selected_idx": selected_idx,
                    "_X_cand": X_cand,
                    "_X": X,
                }
            lo = n + 1  # need more runs

    # --- Phase 2: Linear verification scan ---
    # If bisection found an achiever at n*, scan n*-1, n*-2, … down to
    # max(p+1, n*-verify_window) to find any smaller n that also achieves target.
    # Fixed block layouts admit exactly one n (= sum(block_sizes)), so there is
    # no smaller n to verify — scanning would probe sizes the layout cannot
    # realize and crash on the sum check (RV-3).
    if (
        best is not None
        and best["report"]["achieved_power"] + tol >= target
        and not _fixed_block_layout
    ):
        n_star = int(best["report"]["n"])
        if _reporter is not None:
            _reporter.emit(
                Phase.VERIFYING,
                message=f"Verifying no smaller n below n={n_star} achieves target",
                trial_n=n_star,
                target_power=target,
                force=True,
            )
        verify_window = min(max(5, n_star // 10), max(0, power_cfg.max_iter - it))
        _verify_window = verify_window  # record for final report
        # Floor mirrors Phase 1's lower bound: n must exceed p_full (else
        # df_denom = 0 in blocked mode) and be at least n_blocks. The range
        # stop is exclusive, so the smallest scanned n is _scan_floor + 1.
        _scan_floor = max(
            p_full,
            (design_opts.n_blocks - 1) if is_blocked else 0,
            n_star - verify_window - 1,
        )
        for n_check in range(n_star - 1, _scan_floor, -1):
            if it >= power_cfg.max_iter:
                break
            _ran_phase2 = True
            it += 1
            # Per-check forced event: keeps the current trial n visible and
            # honors cancellation between the scan's expensive builds.
            if _reporter is not None:
                _reporter.emit(
                    Phase.VERIFYING,
                    message=f"Verifying at n={n_check}",
                    iteration=it,
                    trial_n=int(n_check),
                    target_power=target,
                    force=True,
                )
            if is_blocked:
                design_df_v, X_v = build_blocked_design(n=n_check, **_blocked_kwargs)
                sel_idx_v = None
            else:
                design_df_v, sel_idx_v, _ = build_i_opt_design_with_idx(n=n_check, **_search_kwargs)
                X_v = X_cand[sel_idx_v, :]
            if mode == "glm":
                _glm_res_v = glm_contrast_power(glm_cfg_eff, X_v, jitter=design_opts.xtx_jitter)
                power_v, lam_v = _glm_res_v.power, _glm_res_v.lam
                df_num_v = int(np.linalg.matrix_rank(power_cfg.L))
            elif mode == "contrast":
                power_v, lam_v = contrast_power(
                    L=cast(np.ndarray, L_eff),
                    delta=power_cfg.delta,
                    X=X_v,
                    sigma=power_cfg.sigma,
                    alpha=power_cfg.alpha,
                    jitter=design_opts.xtx_jitter,
                )
                df_num_v = int(np.linalg.matrix_rank(power_cfg.L))
            else:
                power_v, lam_v = global_r2_power(
                    r2_target=power_cfg.r2_target,
                    X=X_v,
                    alpha=power_cfg.alpha,
                    lambda_mode=power_cfg.lambda_mode,
                    df_num=_blocked_r2_df_num,
                )
                df_num_v = _blocked_r2_df_num if _blocked_r2_df_num is not None else _r2_df_num(X_v)
            if np.isnan(power_v) or power_v + tol < target:
                continue  # not feasible; keep scanning
            df_denom_v = int(X_v.shape[0] - np.linalg.matrix_rank(X_v))
            diags_v = compute_design_metrics(X_v, X_cand=X_cand if not is_blocked else None)
            report_v = {
                "iteration": it,
                "n": int(n_check),
                "p": int(p),
                "df_num": int(df_num_v),
                "df_denom": int(df_denom_v),
                "alpha": float(power_cfg.alpha),
                "target_power": float(target),
                "achieved_power": float(power_v),
                "noncentrality_lambda": float(lam_v),
                "test_type": "wald_chi2" if mode == "glm" else "f",
                "diagnostics": diags_v,
                "criterion": design_opts.criterion,
                "algo": design_opts.algo,
                "starts": design_opts.starts,
                "workers": design_opts.workers,
                "candidate_points": int(candidate_points),
                "block_structure": (
                    {
                        "n_blocks": design_opts.n_blocks,
                        "block_factor_name": design_opts.block_factor_name,
                    }
                    if is_blocked
                    else None
                ),
                "p_treat": int(p_treat),
            }
            if mode == "glm":
                report_v["family"] = power_cfg.family
                report_v["link"] = power_cfg.link
                report_v["baseline"] = float(power_cfg.baseline)
                report_v["glm_weight"] = float(glm_fisher_weight(power_cfg))
                report_v["df2"] = None
            if progress_callback:
                try:
                    progress_callback(report_v)
                except Exception as e:
                    warnings.warn(f"Progress callback failed: {e}", RuntimeWarning)
            best = {
                "design_df": design_df_v,
                "buckets_df": _buckets_df(design_df_v),
                "report": report_v,
                "_selected_idx": sel_idx_v,
                "_X_cand": X_cand,
                "_X": X_v,
            }
            # Found a smaller achiever; keep scanning downward for an even smaller one

    # Record Phase 2 in strategy before computing final metadata
    if _ran_phase2:
        _strategy_parts.append("verification")

    # Compute total elapsed time (covers bisection + Phase 2; export excluded)
    elapsed_sec = time.perf_counter() - t_start

    # --- 5. Validate results and warn on non-convergence ---
    if best is None:
        raise RuntimeError(
            "Failed to generate any valid design. "
            "This can happen if power calculation failed repeatedly."
        )

    final_power = best["report"]["achieved_power"]
    target_power = best["report"]["target_power"]
    final_n = best["report"]["n"]

    if final_power + power_cfg.tol_power < target_power:
        if _fixed_block_layout:
            # A fixed layout is evaluated only at sum(block_sizes): neither
            # max_n/max_iter nor the candidate pool is the limiting factor,
            # so the generic messages below would misdiagnose it (RV-7 —
            # the cap warning even recommended raising candidate_points).
            _msg = (
                f"Target power not achieved at the requested block sizes: "
                f"achieved {final_power:.4f} (target {target_power:.4f}) at "
                f"n=sum(block_sizes)={final_n}. A fixed block layout is "
                "evaluated only at its total run count — increase the block "
                "sizes, or pass block_sizes=None to let the sample-size "
                "search choose n."
            )
            warnings.warn(_msg, RuntimeWarning)
            _run_warnings.append(_msg)
        else:
            _msg = _target_missed_warning(
                final_power,
                target_power,
                final_n,
                _capped_max_n,
                power_cfg.max_n,
                power_cfg.max_iter,
            )
            warnings.warn(_msg, RuntimeWarning)
            _run_warnings.append(_msg)
            if _capped_max_n < power_cfg.max_n:
                _cap_msg = _candidate_cap_warning(power_cfg.max_n, _capped_max_n, _n_cand)
                warnings.warn(_cap_msg, RuntimeWarning)
                _run_warnings.append(_cap_msg)

    if len(best["design_df"]) != final_n:
        raise RuntimeError(
            f"Result validation failed: Final design_df has {len(best['design_df'])} rows, "
            f"but report indicates n={final_n}."
        )

    if is_blocked:
        final_X = best["_X"]
        # For blocked designs, p_full was estimated from the full candidate set.
        # The actual X_full from build_blocked_design is the ground truth for
        # column count — it can differ when n_b < p_treat within a block, causing
        # Patsy to omit columns for unseen factor levels.
        p_full = final_X.shape[1]
    else:
        final_X = best["_X_cand"][best["_selected_idx"], :]

    if final_X.shape != (final_n, p_full):
        raise RuntimeError(
            f"Result validation failed: Final design matrix X has shape {final_X.shape}, "
            f"but report indicates (n, p_full) = ({final_n}, {p_full})."
        )

    if np.isnan(best["report"]["achieved_power"]):
        raise RuntimeError("Result validation failed: Final reported power is NaN.")
    # --- End validation ---

    # --- Expose the authoritative model matrix (UX-53/UX-57) ---
    # Blocked runs power the AUGMENTED model (treatment + block dummies), so
    # their parameter names come from the augmented formula (UX-60).
    if is_blocked:
        _mm_names: Optional[List[str]] = (
            list(_aug_col_names)
            if len(_aug_col_names) == final_X.shape[1]
            else _names_for(aug_formula, best["design_df"], final_X.shape[1])
        )
    else:
        _mm_names = list(_treat_col_names) if len(_treat_col_names) == final_X.shape[1] else None
    _attach_model_matrix(
        best,
        final_X,
        _mm_names,
        formula,
        factors,
        run_warnings=_run_warnings,
    )
    if is_blocked and _mm_names is not None:
        # Tested-versus-nuisance metadata (UX-62): the block dummies are
        # adjustment columns, never tested predictors. Analysis functions
        # separate them by name; this records the split for external readers.
        best["report"]["nuisance_columns"] = [
            c for c in _mm_names if c not in list(_treat_col_names)
        ]

    # --- Enrich final report with run-metadata ---
    best["report"].update(
        {
            "elapsed_sec": round(float(elapsed_sec), 4),
            "search_strategy": "+".join(_strategy_parts),
            "verify_window": int(_verify_window),
            "random_state": (
                int(design_opts.random_state) if design_opts.random_state is not None else None
            ),
            "warnings": list(_run_warnings),
            **_termination_fields(
                achieved=final_power,
                target=target_power,
                tolerance=power_cfg.tol_power,
                capped=_capped_max_n < power_cfg.max_n,
                it_count=it,
                max_iter=power_cfg.max_iter,
            ),
        }
    )

    # 6. Optional export
    if (export_diagnostics_to or export_report_to) and _reporter is not None:
        _reporter.emit(Phase.WRITING_OUTPUT, message="Writing exports", force=True)

    if export_diagnostics_to:
        try:
            export_paths = export_diagnostics(
                X=final_X,
                design_df=best["design_df"],
                output_path=export_diagnostics_to,
                feature_names=None,
                formats=["html", "csv"],
                include_data=True,
            )
            best["report"]["diagnostic_exports"] = {k: str(v) for k, v in export_paths.items()}
        except Exception as e:
            # Don’t fail main computation due to export issues
            best["report"]["diagnostic_exports_error"] = str(e)

    # 7. Optional HTML report export
    if export_report_to is not None:
        try:
            from .report import generate_report

            report_path = generate_report(
                result=best,
                formula=formula,
                factors=factors,
                power_cfg=power_cfg,
                output_path=export_report_to,
                include_power_curve=False,  # skip curve to keep API call fast
            )
            best["report"]["report_path"] = str(report_path)
        except Exception as e:
            best["report"]["report_path_error"] = str(e)

    # Strip internal cache
    best.pop("_selected_idx", None)
    best.pop("_X_cand", None)

    if _reporter is not None:
        _rep = best["report"]
        _reporter.emit(
            Phase.DONE,
            message=(
                f"Done: n={_rep.get('n')}, power={_rep.get('achieved_power', float('nan')):.4f}"
                f" ({_rep.get('status', 'complete')})"
            ),
            trial_n=_rep.get("n"),
            current_power=_rep.get("achieved_power"),
            target_power=target_power,
            force=True,
        )
    return best


def find_multiresponse_design(
    formula: str,
    factors: FactorSpec,
    multi_cfg: MultiResponseOptions,
    design_opts: Optional[DesignOptions] = None,
    on_progress: "Optional[Union[Callable[[ProgressEvent], None], ProgressReporter]]" = None,
) -> Dict[str, Any]:
    """Find the minimum-n I-optimal design achieving target power for all responses.

    Parameters
    ----------
    formula : str
        Global Patsy formula (right-hand side, e.g. ``"~ 1 + A + B + A:B"``).
        Individual responses may override this via ``ResponseSpec.formula``
        (compound path, MR-5).
    factors : dict
        Factor definitions (same format as ``find_optimal_design``).
    multi_cfg : MultiResponseOptions
        Per-response power requirements and combination rule.
    design_opts : DesignOptions or None
        Design search options.  Defaults to ``DesignOptions()`` when None.
    on_progress : callable or ProgressReporter or None
        Optional progress sink invoked with :class:`ProgressEvent` updates as
        the search proceeds (validating → generating candidates → optimizing →
        verifying → done). A bare callback is wrapped in a throttled
        :class:`ProgressReporter`; pass a configured reporter to control
        throttling or cancellation.

    Returns
    -------
    dict
        A result envelope with the same top-level shape as
        ``find_optimal_design``:

        ``"design_df"`` : pandas.DataFrame
            The selected design, one row per run.
        ``"buckets_df"`` : pandas.DataFrame
            Distinct design points with their replication counts.
        ``"report"`` : dict
            All run metadata: ``"n"``, ``"p"``, ``"achieved_power"`` (the
            combined power), ``"responses"`` (per-response powers),
            ``"combination_rule"``, ``"compound_criterion"``,
            ``"elapsed_sec"``, ``"iteration"``, ``"search_strategy"``,
            ``"warnings"``, the termination fields ``"status"`` /
            ``"target_met"`` / ``"termination_reason"``, and ``"split_plot"``
            for split-plot runs.

    .. versionchanged:: 0.1.0
        The result envelope replaced the previous *flat* top-level keys
        (``result["design"]``, ``result["responses"]``, ``result["n"]``, …).
        The design is now ``result["design_df"]`` and every metadata field
        moved under ``result["report"]`` (e.g. ``result["report"]["n"]`` and
        ``result["report"]["responses"]``). This makes the multi-response
        result consumable exactly like the single-response one; code reading
        the old flat keys must be updated.
    """
    # 1. Detect compound path — any response formula differs from the global formula.
    _compound = any(r.formula is not None and r.formula != formula for r in multi_cfg.responses)

    if design_opts is None:
        design_opts = DesignOptions()

    _reporter = _coerce_reporter(on_progress)
    if _reporter is not None:
        _reporter.emit(Phase.VALIDATING, message="Validating inputs", force=True)

    factors = normalize_factors(factors, formula)  # UX-5
    design_opts = design_opts.with_resolved_preallocation(factors)
    validate_factors(factors)
    is_sp = _is_split_plot(design_opts)

    # 2. Candidate set — sized and generated by the shared helper so a
    # scenario contrast built up front can reproduce this coding (UX-48).
    def _announce_mr_candidate_size(n: int) -> None:
        if _reporter is not None:
            _reporter.emit(
                Phase.GENERATING_CANDIDATES,
                message=f"Generating {n} candidate points",
                force=True,
            )

    cand, candidate_points = build_search_candidate(
        formula,
        factors,
        design_opts,
        on_size=_announce_mr_candidate_size,
    )
    X_cand, p_names_global = build_model_matrix(formula, cand)
    p = X_cand.shape[1]

    rule = multi_cfg.power_combination
    weights = [r.weight for r in multi_cfg.responses]

    # 3. Bisection parameters — target is evaluated on the combined-power scale.
    #
    # For "min":  combined = min(p_i).  We need min(p_i) >= max(target_i) to
    #   guarantee every individual response meets its own target, so:
    #   target = max(target_i).
    #
    # For "product" / "weighted_mean":  bisect directly on the combined scale, so
    #   target = combine(target_i), e.g. prod(0.8, 0.8) = 0.64 for "product".
    #   Using max(target_i) here would overstate the required n and cause misleading
    #   convergence warnings (SR-1 / statistics review finding #1).
    if rule == "min":
        target = max(r.power_cfg.power for r in multi_cfg.responses)
    else:
        target = combine_powers([r.power_cfg.power for r in multi_cfg.responses], weights, rule)
    tol = min(r.power_cfg.tol_power for r in multi_cfg.responses)
    max_iter = min(r.power_cfg.max_iter for r in multi_cfg.responses)
    max_n = min(r.power_cfg.max_n for r in multi_cfg.responses)
    sp_opts = design_opts.split_plot if is_sp else None

    if _compound and design_opts.criterion == "A":
        raise NotImplementedError("A-compound not supported; use 'I' or 'D'.")

    if _compound and is_sp:
        raise NotImplementedError(
            "Compound criterion with split-plot designs is not yet supported."
        )

    # Validate sigma_joint usage: only supported for shared-formula contrast path.
    _use_hotelling = multi_cfg.sigma_joint is not None
    if _use_hotelling:
        if _compound:
            raise NotImplementedError(
                "sigma_joint (Hotelling T²) is not supported with the compound "
                "criterion path (different response formulas)."
            )
        if is_sp:
            raise NotImplementedError(
                "sigma_joint (Hotelling T²) is not supported with split-plot designs."
            )
        from .config import PowerR2Config as _PowerR2Config
        from .config import PowerGLMContrastConfig as _PowerGLMContrastConfig

        for r in multi_cfg.responses:
            if isinstance(r.power_cfg, _PowerR2Config):
                raise NotImplementedError(
                    f"sigma_joint (Hotelling T²) is not supported for R²-mode "
                    f"response '{r.name}'. Use PowerContrastConfig for all responses."
                )
            if isinstance(r.power_cfg, _PowerGLMContrastConfig):
                raise NotImplementedError(
                    f"sigma_joint (Hotelling T²) is not supported for GLM response "
                    f"'{r.name}'. Hotelling T² is an OLS linear-model approximation "
                    "and is not valid for the Wald chi-square GLM power model."
                )
        # All L matrices must be identical (same contrast for all responses).
        _L0 = np.asarray(multi_cfg.responses[0].power_cfg.L)
        for r in multi_cfg.responses[1:]:
            _Lr = np.asarray(r.power_cfg.L)
            if _Lr.shape != _L0.shape or not np.allclose(_Lr, _L0):
                raise ValueError(
                    f"All responses must share the same contrast matrix L when "
                    f"sigma_joint is provided. Response '{r.name}' has L with "
                    f"shape {_Lr.shape} or different values from response "
                    f"'{multi_cfg.responses[0].name}'."
                )
        # Joint-objective target (SR-20d): in Hotelling mode the bisection
        # objective is the power of ONE joint test statistic, so a combined
        # target like prod(0.8, 0.8) = 0.64 (an independence product) would
        # hold the joint test to a lower bar than any response's own target.
        # Target the strictest per-response power instead; the combination
        # rule then only governs the scalar fallback objective (see the
        # fallback warning) and the reported per-response powers.
        _ht2_target_note: Optional[str] = None
        if rule != "min":
            _old_target = target
            target = max(r.power_cfg.power for r in multi_cfg.responses)
            _ht2_target_note = (
                f"sigma_joint (Hotelling T²) uses a single joint test "
                f"statistic; the '{rule}' combined target ({_old_target:.4f}) "
                f"does not apply to it. Targeting the strictest per-response "
                f"power ({target:.4f}) for the joint test instead."
            )
            warnings.warn(_ht2_target_note, UserWarning)

    # =========================================================================
    # Split-plot path
    # =========================================================================
    if is_sp:
        _glm_sp_responses = [
            r.name for r in multi_cfg.responses if isinstance(r.power_cfg, PowerGLMContrastConfig)
        ]
        if _glm_sp_responses:
            raise NotImplementedError(
                "GLM power configs (PowerGLMContrastConfig) are not supported with "
                "split-plot designs in multi-response mode. Affected responses: "
                f"{_glm_sp_responses}. Use a non-split-plot design, or await Phase 2 "
                "support (weighted GLS exchange)."
            )
        _validate_htc_factors(sp_opts.htc_factors, factors)
        subplots_per_wp = (
            sp_opts.subplots_per_wp
            if sp_opts.subplots_per_wp is not None
            else _auto_subplots_per_wp(p, sp_opts.n_whole_plots)
        )
        etc_factors = [f for f in factors if f not in sp_opts.htc_factors]
        _n_htc = len(sp_opts.htc_factors)
        _n_etc = len(etc_factors)
        _n_all = max(1, _n_htc + _n_etc)
        _n_wp_cand = max(10, int(candidate_points * _n_htc / _n_all))
        _n_sp_cand = max(10, int(candidate_points * _n_etc / _n_all)) if _n_etc > 0 else 1

        max_n_wp = max_n // subplots_per_wp
        lo_wp = sp_opts.n_whole_plots
        hi_wp = max_n_wp + 1

        best: Optional[Dict[str, Any]] = None
        it = 0
        _run_warnings: List[str] = []
        _strategy_parts: List[str] = ["bisection"]
        _ran_phase2 = False
        _verify_window = 0
        t_start = time.perf_counter()

        def _sp_eval_mr(n_wp_: int) -> Optional[Dict[str, Any]]:
            n_total_ = n_wp_ * subplots_per_wp
            sp_cand_ = build_split_plot_candidate(
                factors,
                sp_opts.htc_factors,
                n_wp_,
                subplots_per_wp,
                random_state=design_opts.random_state,
                candidate_points=candidate_points,
                constraint_func=design_opts.constraint_func,
            )
            design_df_, X_ = build_split_plot_design(
                sp_cand_,
                formula,
                n_wp_,
                subplots_per_wp,
                sp_opts.htc_factors,
                sp_opts.eta,
                factors=factors,
                criterion=design_opts.criterion,
                starts=design_opts.starts,
                max_iter=design_opts.max_iter,
                random_state=design_opts.random_state,
                jitter=design_opts.xtx_jitter,
                constraint_func=design_opts.constraint_func,
                n_wp_cand=_n_wp_cand,
                n_sp_cand=_n_sp_cand,
            )
            Z_ = build_whole_plot_indicator(n_total_, n_wp_, subplots_per_wp)
            _, p_names_ = build_model_matrix(formula, design_df_)
            all_fcols_ = [c for c in design_df_.columns if c != "__wp_id__"]
            try:
                per_r_ = [
                    eval_response_power(
                        r,
                        X_,
                        p_names_,
                        jitter=design_opts.xtx_jitter,
                        split_plot_opts=sp_opts,
                        Z=Z_,
                        all_factor_names=all_fcols_,
                    )
                    for r in multi_cfg.responses
                ]
            except ValueError as _e:
                if "no error degrees of freedom" in str(_e) or (
                    "denominator df must be positive" in str(_e)
                ):
                    # Saturated stratum at this n_wp (SR-15): infeasible here.
                    return None
                raise
            combined_ = combine_powers([d["power"] for d in per_r_], weights, rule)
            if np.isnan(combined_):
                return None
            return {
                "_design_df": design_df_,
                "_X": X_,
                "_n_wp": n_wp_,
                "_n_total": n_total_,
                "_per_r": per_r_,
                "_combined": combined_,
            }

        if _reporter is not None:
            _reporter.emit(
                Phase.OPTIMIZING,
                message="Searching for the minimum whole-plot count meeting combined target",
                target_power=target,
                force=True,
            )

        while lo_wp < hi_wp and it < max_iter:
            n_wp = (lo_wp + hi_wp) // 2
            it += 1
            # Pre-build event (forced): trial size is visible and cancellation
            # is honored before the expensive GLS evaluation begins. trial_n
            # is always the TOTAL run count (n_wp × subplots) so consumers see
            # a consistent n across pre-build, post-build, and verify events;
            # the whole-plot count lives in the message.
            if _reporter is not None:
                _reporter.emit(
                    Phase.OPTIMIZING,
                    message=f"Building split-plot design at n_wp={n_wp}",
                    iteration=it,
                    trial_n=int(n_wp * subplots_per_wp),
                    target_power=target,
                    force=True,
                )
            ev = _sp_eval_mr(n_wp)
            if ev is None:
                _run_warnings.append(f"Combined power is NaN at n_wp={n_wp}. Searching higher.")
                lo_wp = n_wp + 1
                continue
            if _reporter is not None:
                _reporter.emit(
                    Phase.OPTIMIZING,
                    message=(
                        f"n_wp={n_wp} (n={ev['_n_total']}): combined power="
                        f"{ev['_combined']:.4f} (target {target:.4f})"
                    ),
                    iteration=it,
                    trial_n=int(ev["_n_total"]),
                    current_power=float(ev["_combined"]),
                    target_power=target,
                )
            if ev["_combined"] + tol >= target:
                # Achiever replaces any non-achiever fallback (SR-25).
                _best_achieves = best is not None and best["_combined"] + tol >= target
                if not _best_achieves or n_wp <= best["_n_wp"]:
                    best = ev
                hi_wp = n_wp
            else:
                if best is None or (
                    best["_combined"] + tol < target and ev["_combined"] > best["_combined"]
                ):
                    best = ev
                lo_wp = n_wp + 1

        if best is not None and best["_combined"] + tol >= target:
            n_wp_star = best["_n_wp"]
            verify_window = min(max(3, n_wp_star // 5), max(0, max_iter - it))
            _verify_window = verify_window
            if _reporter is not None:
                _reporter.emit(
                    Phase.VERIFYING,
                    message=f"Verifying smaller whole-plot counts below n_wp={n_wp_star}",
                    trial_n=int(best["_n_total"]),
                    current_power=float(best["_combined"]),
                    target_power=target,
                    force=True,
                )
            # Exclusive stop: subtract 1 from the user minimum so the scan
            # can re-check n_whole_plots itself (SR-19).
            for n_wp_chk in range(
                n_wp_star - 1,
                max(max(2, sp_opts.n_whole_plots) - 1, n_wp_star - verify_window - 1),
                -1,
            ):
                if it >= max_iter:
                    break
                _ran_phase2 = True
                it += 1
                if _reporter is not None:
                    _reporter.emit(
                        Phase.VERIFYING,
                        message=f"Verifying at n_wp={n_wp_chk}",
                        iteration=it,
                        trial_n=int(n_wp_chk * subplots_per_wp),
                        target_power=target,
                        force=True,
                    )
                ev = _sp_eval_mr(n_wp_chk)
                if ev is None or ev["_combined"] + tol < target:
                    continue
                best = ev

        if _ran_phase2:
            _strategy_parts.append("verification")
        elapsed_sec = time.perf_counter() - t_start

        if best is None:
            raise RuntimeError(
                "Failed to generate a valid split-plot multi-response design. "
                "Try increasing max_n or max_iter in the power configs."
            )

        n_final = best["_n_total"]
        combined_final = best["_combined"]
        _per_r_final = best["_per_r"]

        if combined_final + tol < target:
            _msg = (
                f"Multi-response split-plot design did not converge to target power "
                f"{target:.4f}. Final combined power: {combined_final:.4f}."
            )
            warnings.warn(_msg, RuntimeWarning)
            _run_warnings.append(_msg)

        for resp, rd in zip(multi_cfg.responses, _per_r_final):
            if rd["power"] > resp.power_cfg.power + 0.1:
                _run_warnings.append(
                    f"Response '{rd['name']}' achieved power {rd['power']:.3f}, "
                    f"well above its individual target {resp.power_cfg.power:.3f}. "
                    "A smaller n may suffice for this response alone."
                )

        if _reporter is not None:
            _reporter.emit(
                Phase.DONE,
                message=f"Done: n={int(n_final)}, combined power={float(combined_final):.4f}",
                trial_n=int(n_final),
                current_power=float(combined_final),
                target_power=target,
                force=True,
            )
        return _mr_envelope(
            best["_design_df"],
            {
                "n": int(n_final),
                "p": int(p),
                "achieved_power": float(combined_final),
                "target_power": float(target),
                "responses": [
                    {"name": rd["name"], "power": rd["power"], "lam": rd["lam"], "n": int(n_final)}
                    for rd in _per_r_final
                ],
                "combination_rule": rule,
                "compound_criterion": False,
                "criterion": design_opts.criterion,
                "elapsed_sec": round(float(elapsed_sec), 4),
                "search_strategy": "+".join(_strategy_parts),
                "n_whole_plots": int(best["_n_wp"]),
                "subplots_per_wp": int(subplots_per_wp),
                "iteration": int(it),
                "warnings": list(_run_warnings),
                **_termination_fields(
                    achieved=combined_final,
                    target=target,
                    tolerance=tol,
                    capped=False,
                    it_count=it,
                    max_iter=max_iter,
                ),
            },
            X=best["_X"],
            formula=formula,
            factors=factors,
            responses=[
                (
                    r.name,
                    formula,
                    best["_X"],
                    _names_for(formula, best["_design_df"], np.asarray(best["_X"]).shape[1]),
                )
                for r in multi_cfg.responses
            ],
        )

    # =========================================================================
    # OLS compound-criterion path (responses with different formulas)
    # =========================================================================
    if _compound:
        # Build per-formula model matrices from the shared candidate set.
        candidates_list: List[np.ndarray] = []
        p_names_list: List[List[str]] = []
        for r in multi_cfg.responses:
            f_k = r.formula if r.formula is not None else formula
            try:
                X_cand_k, p_names_k = build_model_matrix(f_k, cand)
            except Exception as exc:
                raise ValueError(
                    f"Response '{r.name}': formula {f_k!r} could not be evaluated "
                    f"over the candidate set. "
                    f"Check that all factors in the formula exist in 'factors'. "
                    f"Original error: {exc}"
                ) from exc
            candidates_list.append(X_cand_k)
            p_names_list.append(list(p_names_k))

        # Lower bound: must be estimable under the largest formula.
        p_compound = max(X_cand_k.shape[1] for X_cand_k in candidates_list)
        lo_c = p_compound + 1
        # All per-response model matrices share the candidate rows, so the
        # shared pool bounds the largest reachable n (see _capped_search_max_n).
        _n_cand_c = len(cand)
        _capped_max_n_c = _capped_search_max_n(max_n, _n_cand_c, lo_c, factors)
        hi_c = _capped_max_n_c + 1
        best_c: Optional[Dict[str, Any]] = None
        it_c = 0
        _run_warnings_c: List[str] = []
        _strategy_parts_c: List[str] = ["bisection"]
        _ran_phase2_c = False
        _verify_window_c = 0
        t_start_c = time.perf_counter()

        def _compound_eval_mr(n_: int) -> Optional[Dict[str, Any]]:
            idx_ = build_compound_design(
                candidates_list,
                weights,
                n_,
                criterion=design_opts.criterion,
                n_start=design_opts.starts,
                max_iter=design_opts.max_iter,
                random_state=design_opts.random_state,
                jitter=design_opts.xtx_jitter,
            )
            df_ = cand.iloc[idx_].reset_index(drop=True)
            per_r_: List[Dict[str, Any]] = []
            for r_k, X_cand_k, p_names_k in zip(multi_cfg.responses, candidates_list, p_names_list):
                X_k = X_cand_k[idx_]
                per_r_.append(
                    eval_response_power(r_k, X_k, p_names_k, jitter=design_opts.xtx_jitter)
                )
            combined_ = combine_powers([d["power"] for d in per_r_], weights, rule)
            if np.isnan(combined_):
                return None
            return {"_design_df": df_, "_idx": idx_, "_per_r": per_r_, "_combined": combined_}

        # Phase 1 — bisection
        if _reporter is not None:
            _reporter.emit(
                Phase.OPTIMIZING,
                message="Searching for the minimum n meeting combined target (compound criterion)",
                target_power=target,
                force=True,
            )
        while lo_c < hi_c and it_c < max_iter:
            n_c = (lo_c + hi_c) // 2
            if n_c > max_n:
                lo_c = hi_c
                break
            it_c += 1
            # Pre-build event (forced): trial n is visible and cancellation is
            # honored before the expensive compound-optimal build begins.
            if _reporter is not None:
                _reporter.emit(
                    Phase.OPTIMIZING,
                    message=f"Building compound design at n={n_c}",
                    iteration=it_c,
                    trial_n=int(n_c),
                    target_power=target,
                    force=True,
                )
            ev_c = _compound_eval_mr(n_c)
            if ev_c is None:
                _msg = f"Combined power is NaN at n={n_c} (compound path). Searching higher."
                warnings.warn(_msg, RuntimeWarning)
                _run_warnings_c.append(_msg)
                lo_c = n_c + 1
                continue
            ev_c["_n"] = n_c
            if _reporter is not None:
                _reporter.emit(
                    Phase.OPTIMIZING,
                    message=(
                        f"n={n_c}: combined power={ev_c['_combined']:.4f} " f"(target {target:.4f})"
                    ),
                    iteration=it_c,
                    trial_n=int(n_c),
                    current_power=float(ev_c["_combined"]),
                    target_power=target,
                )
            if ev_c["_combined"] + tol >= target:
                # Achiever replaces any non-achiever fallback (SR-25).
                _best_achieves_c = best_c is not None and best_c["_combined"] + tol >= target
                if not _best_achieves_c or n_c <= best_c["_n"]:
                    best_c = ev_c
                hi_c = n_c
            else:
                if best_c is None or (
                    best_c["_combined"] + tol < target and ev_c["_combined"] > best_c["_combined"]
                ):
                    best_c = ev_c
                lo_c = n_c + 1

        # Phase 2 — linear verification scan
        if best_c is not None and best_c["_combined"] + tol >= target:
            n_star_c = best_c["_n"]
            verify_window_c = min(max(5, n_star_c // 10), max(0, max_iter - it_c))
            _verify_window_c = verify_window_c
            if _reporter is not None:
                _reporter.emit(
                    Phase.VERIFYING,
                    message=f"Verifying smaller n below n={n_star_c}",
                    trial_n=int(n_star_c),
                    current_power=float(best_c["_combined"]),
                    target_power=target,
                    force=True,
                )
            for n_check_c in range(
                n_star_c - 1, max(p_compound, n_star_c - verify_window_c - 1), -1
            ):
                if it_c >= max_iter:
                    break
                _ran_phase2_c = True
                it_c += 1
                if _reporter is not None:
                    _reporter.emit(
                        Phase.VERIFYING,
                        message=f"Verifying at n={n_check_c}",
                        iteration=it_c,
                        trial_n=int(n_check_c),
                        target_power=target,
                        force=True,
                    )
                ev_c = _compound_eval_mr(n_check_c)
                if ev_c is None or ev_c["_combined"] + tol < target:
                    continue
                ev_c["_n"] = n_check_c
                best_c = ev_c

        if _ran_phase2_c:
            _strategy_parts_c.append("verification")
        elapsed_sec_c = time.perf_counter() - t_start_c

        if best_c is None:
            raise RuntimeError(
                "Failed to generate any valid compound multi-response design. "
                "Try increasing max_n or max_iter in the power configs."
            )

        n_final_c = best_c["_n"]
        combined_final_c = best_c["_combined"]
        _per_r_final_c = best_c["_per_r"]

        if combined_final_c + tol < target:
            _msg = (
                f"Multi-response compound design did not converge to target power {target:.4f}. "
                f"Final combined power: {combined_final_c:.4f}."
            )
            warnings.warn(_msg, RuntimeWarning)
            _run_warnings_c.append(_msg)
            if _capped_max_n_c < max_n:
                _cap_msg_c = _candidate_cap_warning(max_n, _capped_max_n_c, _n_cand_c)
                warnings.warn(_cap_msg_c, RuntimeWarning)
                _run_warnings_c.append(_cap_msg_c)

        for resp, rd in zip(multi_cfg.responses, _per_r_final_c):
            if rd["power"] > resp.power_cfg.power + 0.1:
                _run_warnings_c.append(
                    f"Response '{rd['name']}' achieved power {rd['power']:.3f}, "
                    f"well above its individual target {resp.power_cfg.power:.3f}. "
                    "A smaller n may suffice for this response alone."
                )

        if _reporter is not None:
            _reporter.emit(
                Phase.DONE,
                message=f"Done: n={int(n_final_c)}, combined power={float(combined_final_c):.4f}",
                trial_n=int(n_final_c),
                current_power=float(combined_final_c),
                target_power=target,
                force=True,
            )
        return _mr_envelope(
            best_c["_design_df"],
            {
                "n": int(n_final_c),
                "p": int(p_compound),
                "achieved_power": float(combined_final_c),
                "target_power": float(target),
                "responses": [
                    {
                        "name": rd["name"],
                        "power": rd["power"],
                        "lam": rd["lam"],
                        "n": int(n_final_c),
                    }
                    for rd in _per_r_final_c
                ],
                "combination_rule": rule,
                "compound_criterion": True,
                "criterion": design_opts.criterion,
                "elapsed_sec": round(float(elapsed_sec_c), 4),
                "search_strategy": "+".join(_strategy_parts_c),
                "iteration": int(it_c),
                "warnings": list(_run_warnings_c),
                **_termination_fields(
                    achieved=combined_final_c,
                    target=target,
                    tolerance=tol,
                    capped=_capped_max_n_c < max_n,
                    it_count=it_c,
                    max_iter=max_iter,
                ),
            },
            X=X_cand[best_c["_idx"], :],
            formula=formula,
            factors=factors,
            responses=[
                (
                    r.name,
                    r.formula if r.formula is not None else formula,
                    candidates_list[_k][best_c["_idx"], :],
                    p_names_list[_k],
                )
                for _k, r in enumerate(multi_cfg.responses)
            ],
        )

    # =========================================================================
    # OLS path (shared formula)
    # =========================================================================
    # Spec-derived categorical names, not dtype inference (SR-28/SR-30):
    # numeric-coded categories like {"g": [0, 1, 2]} have numeric dtype but
    # are categorical factors.
    from .candidate import spec_cat_cols as _spec_cat_cols_fn

    _spec_cat_cols_mr = _spec_cat_cols_fn(factors)
    _search_kwargs: Dict[str, Any] = dict(
        cand=cand,
        formula=formula,
        criterion=design_opts.criterion,
        n_start=design_opts.starts,
        algo=design_opts.algo,
        max_iter=design_opts.max_iter,
        random_state=design_opts.random_state,
        workers=design_opts.workers,
        parallel_seed_stride=design_opts.parallel_seed_stride,
        jitter=design_opts.xtx_jitter,
        preallocate_categorical=bool(design_opts.preallocate_categorical),
        alloc_min_per_cell=design_opts.alloc_min_per_cell,
        alloc_max_per_cell=design_opts.alloc_max_per_cell,
        alloc_wynn_max_iter=design_opts.alloc_wynn_max_iter,
        alloc_wynn_tol=design_opts.alloc_wynn_tol,
        cat_cells_cap=design_opts.cat_cells_cap,
        factors=factors,
    )

    # Hotelling T² pre-computation: extract shared L and joint Delta
    if _use_hotelling:
        _L_common = np.asarray(multi_cfg.responses[0].power_cfg.L, dtype=float)
        if _L_common.ndim == 1:
            _L_common = _L_common.reshape(1, -1)
        _Delta_joint = np.column_stack([np.asarray(r.power_cfg.delta) for r in multi_cfg.responses])
        _sigma_joint_arr = np.asarray(multi_cfg.sigma_joint, dtype=float)

        # Pre-flight structural validation (SR-29): every n-independent
        # failure mode of hotelling_t2_power is checked HERE, before any
        # bisection state exists. This lets the evaluator call it without an
        # exception handler — a mid-search fallback to the scalar rule would
        # silently switch the search objective while keeping bounds derived
        # from the joint objective (reviewer fault-injection returned a
        # marginal-only n=4 that way). Any exception surviving this
        # validation is a genuine bug and now propagates.
        if not np.allclose(_sigma_joint_arr, _sigma_joint_arr.T, atol=1e-8):
            raise ValueError(
                "sigma_joint must be symmetric; max asymmetry = "
                f"{float(np.max(np.abs(_sigma_joint_arr - _sigma_joint_arr.T))):.3e}."
            )
        # Cholesky is the definitive PD test (SR-32): a determinant-sign
        # check passes indefinite matrices with an even number of negative
        # eigenvalues.
        try:
            np.linalg.cholesky(_sigma_joint_arr)
        except np.linalg.LinAlgError:
            raise ValueError(
                "sigma_joint is singular or not positive definite. The "
                "inter-response covariance must be positive definite for "
                "Hotelling T² joint power."
            ) from None
        # Delta-consistency for rank-deficient L is X-independent for the
        # full-rank designs the search evaluates: check against range(L Lᵀ).
        from .power import _check_delta_consistency as _check_dc

        _V0 = _L_common @ _L_common.T
        _check_dc(_V0, np.linalg.pinv(_V0), _Delta_joint)
    else:
        _L_common = _Delta_joint = _sigma_joint_arr = None  # type: ignore[assignment]

    lo = p + 1
    if _use_hotelling:
        # Joint T² feasibility floor (SR-26): the multivariate error df is
        # n − rank(X) − k + 1, so the joint test needs n ≥ p + k. Without
        # this floor, small probes made the T² computation raise and the
        # search silently switched to marginal-power semantics.
        _k_resp = len(multi_cfg.responses)
        lo = max(lo, p + _k_resp)
    # The shared candidate pool bounds the largest reachable n (see
    # _capped_search_max_n) — unless pre-allocation makes replication
    # available for categorical factor spaces (SR-6/SR-30).
    _n_cand_mr = len(cand)
    if design_opts.preallocate_categorical and _spec_cat_cols_mr:
        _capped_max_n_mr = max_n
    else:
        _capped_max_n_mr = _capped_search_max_n(max_n, _n_cand_mr, lo, factors)
    hi = _capped_max_n_mr + 1
    best = None
    it = 0
    _run_warnings = []
    if _use_hotelling and _ht2_target_note is not None:
        _run_warnings.append(_ht2_target_note)
    _strategy_parts = ["bisection"]
    _ran_phase2 = False
    _verify_window = 0
    t_start = time.perf_counter()

    def _ols_eval_mr(n_: int) -> Optional[Dict[str, Any]]:
        df_, idx_, _ = build_i_opt_design_with_idx(n=n_, **_search_kwargs)
        X_ = X_cand[idx_, :]
        per_r_ = [
            eval_response_power(r, X_, p_names_global, jitter=design_opts.xtx_jitter)
            for r in multi_cfg.responses
        ]
        if _use_hotelling:
            # df-infeasibility at THIS n is not a reason to abandon the
            # joint objective (SR-26): treat the size as infeasible and let
            # the search move higher, exactly like a NaN power.
            _k_resp_eval = _Delta_joint.shape[1]
            if n_ - int(np.linalg.matrix_rank(X_)) - _k_resp_eval + 1 <= 0:
                return None
            # No exception handler here (SR-29): all n-independent failure
            # modes were validated before the search started, so anything
            # raised now is a real error and must propagate rather than
            # silently switch the search objective mid-bisection.
            ht2_ = hotelling_t2_power(
                _L_common,
                _Delta_joint,
                X_,
                _sigma_joint_arr,
                alpha=multi_cfg.responses[0].power_cfg.alpha,
                jitter=design_opts.xtx_jitter,
            )
            combined_ = ht2_.power
            _ht2_result = ht2_
        else:
            combined_ = combine_powers([d["power"] for d in per_r_], weights, rule)
            _ht2_result = None
        if np.isnan(combined_):
            return None
        return {
            "_design_df": df_,
            "_idx": idx_,
            "_X": X_,
            "_per_r": per_r_,
            "_combined": combined_,
            "_ht2": _ht2_result,
        }

    if _reporter is not None:
        _reporter.emit(
            Phase.OPTIMIZING,
            message="Searching for the minimum n meeting combined target",
            target_power=target,
            force=True,
        )

    # Phase 1 — bisection
    while lo < hi and it < max_iter:
        n = (lo + hi) // 2
        if n > max_n:
            lo = hi
            break
        it += 1
        if _reporter is not None:
            _reporter.emit(
                Phase.OPTIMIZING,
                message=f"Building multi-response design at n={n}",
                iteration=it,
                trial_n=int(n),
                target_power=target,
                force=True,
            )
        ev = _ols_eval_mr(n)
        if ev is None:
            _msg = f"Combined power is NaN at n={n}. Searching higher."
            warnings.warn(_msg, RuntimeWarning)
            _run_warnings.append(_msg)
            lo = n + 1
            continue
        ev["_n"] = n
        if _reporter is not None:
            _reporter.emit(
                Phase.OPTIMIZING,
                message=f"n={n}: combined power={ev['_combined']:.4f} (target {target:.4f})",
                iteration=it,
                trial_n=int(n),
                current_power=float(ev["_combined"]),
                target_power=target,
            )
        if ev["_combined"] + tol >= target:
            # Achiever replaces any non-achiever fallback (SR-25).
            _best_achieves = best is not None and best["_combined"] + tol >= target
            if not _best_achieves or n <= best["_n"]:
                best = ev
            hi = n
        else:
            if best is None or (
                best["_combined"] + tol < target and ev["_combined"] > best["_combined"]
            ):
                best = ev
            lo = n + 1

    # Phase 2 — linear verification scan
    if best is not None and best["_combined"] + tol >= target:
        n_star = best["_n"]
        verify_window = min(max(5, n_star // 10), max(0, max_iter - it))
        _verify_window = verify_window
        if _reporter is not None:
            _reporter.emit(
                Phase.VERIFYING,
                message=f"Verifying no smaller n below n={n_star} achieves target",
                trial_n=int(n_star),
                current_power=float(best["_combined"]),
                target_power=target,
                force=True,
            )
        # Scan floor mirrors Phase 1's lower bound; in Hotelling mode the
        # joint test additionally needs n ≥ p + k (SR-26).
        _scan_floor_mr = max(
            p,
            (p + len(multi_cfg.responses) - 1) if _use_hotelling else 0,
            n_star - verify_window - 1,
        )
        for n_check in range(n_star - 1, _scan_floor_mr, -1):
            if it >= max_iter:
                break
            _ran_phase2 = True
            it += 1
            # Per-check forced event: cancellation honored between builds.
            if _reporter is not None:
                _reporter.emit(
                    Phase.VERIFYING,
                    message=f"Verifying at n={n_check}",
                    iteration=it,
                    trial_n=int(n_check),
                    target_power=target,
                    force=True,
                )
            ev = _ols_eval_mr(n_check)
            if ev is None or ev["_combined"] + tol < target:
                continue
            ev["_n"] = n_check
            best = ev

    if _ran_phase2:
        _strategy_parts.append("verification")
    elapsed_sec = time.perf_counter() - t_start

    if best is None:
        raise RuntimeError(
            "Failed to generate any valid multi-response design. "
            "Try increasing max_n or max_iter in the power configs."
        )

    n_final = best["_n"]
    combined_final = best["_combined"]
    _per_r_final = best["_per_r"]

    if combined_final + tol < target:
        _msg = (
            f"Multi-response design did not converge to target power {target:.4f}. "
            f"Final combined power: {combined_final:.4f}."
        )
        warnings.warn(_msg, RuntimeWarning)
        _run_warnings.append(_msg)
        if _capped_max_n_mr < max_n:
            _cap_msg_mr = _candidate_cap_warning(max_n, _capped_max_n_mr, _n_cand_mr)
            warnings.warn(_cap_msg_mr, RuntimeWarning)
            _run_warnings.append(_cap_msg_mr)

    for resp, rd in zip(multi_cfg.responses, _per_r_final):
        if rd["power"] > resp.power_cfg.power + 0.1:
            _run_warnings.append(
                f"Response '{rd['name']}' achieved power {rd['power']:.3f}, "
                f"well above its individual target {resp.power_cfg.power:.3f}. "
                "A smaller n may suffice for this response alone."
            )

    _ht2_final = best.get("_ht2")
    _report: Dict[str, Any] = {
        "n": int(n_final),
        "p": int(p),
        "achieved_power": float(combined_final),
        "target_power": float(target),
        "responses": [
            {"name": rd["name"], "power": rd["power"], "lam": rd["lam"], "n": int(n_final)}
            for rd in _per_r_final
        ],
        "combination_rule": rule,
        "compound_criterion": False,
        "criterion": design_opts.criterion,
        "elapsed_sec": round(float(elapsed_sec), 4),
        "search_strategy": "+".join(_strategy_parts),
        "iteration": int(it),
        "warnings": list(_run_warnings),
        **_termination_fields(
            achieved=combined_final,
            target=target,
            tolerance=tol,
            capped=_capped_max_n_mr < max_n,
            it_count=it,
            max_iter=max_iter,
        ),
    }
    if _use_hotelling and _ht2_final is not None:
        _report["joint_power"] = float(_ht2_final.power)
        _report["joint_lam"] = float(_ht2_final.lam)
        _report["joint_df1"] = int(_ht2_final.df1)
        _report["joint_df2"] = int(_ht2_final.df2)
    if _reporter is not None:
        _reporter.emit(
            Phase.DONE,
            message=(
                f"Done: n={_report['n']}, combined power={_report['achieved_power']:.4f} "
                f"({_report.get('status', 'complete')})"
            ),
            trial_n=_report["n"],
            current_power=_report["achieved_power"],
            target_power=target,
            force=True,
        )
    return _mr_envelope(
        best["_design_df"],
        _report,
        X=best["_X"],
        formula=formula,
        factors=factors,
        responses=[
            (r.name, formula, best["_X"], list(p_names_global)) for r in multi_cfg.responses
        ],
    )


__all__ = ["find_optimal_design", "find_multiresponse_design"]
