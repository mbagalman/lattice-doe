# split_plot.py
# License: MIT
"""
Two-stratum covariance utilities for split-plot designs.

This module provides the matrix-algebra building blocks for split-plot (hard-to-change
factor) experiments.  All functions operate on NumPy arrays and have no dependency on
the rest of the package beyond this module, making them independently testable.

Two-stratum variance model
--------------------------
The observations in a balanced split-plot experiment with n_wp whole plots of
subplots_per_wp sub-plots each satisfy::

    y_ij = X β + τ_i + ε_ij

    τ_i  ~ N(0, σ²_wp)    (whole-plot error, shared within WP i)
    ε_ij ~ N(0, σ²_sp)    (sub-plot error, independent)

The full variance-covariance matrix is::

    V = σ²_sp · (η Z Z' + I_n)   where η = σ²_wp / σ²_sp

All functions that return V⁻¹ return the *scaled* inverse::

    Ṽ⁻¹ = (η Z Z' + I_n)⁻¹

so that σ²_sp cancels when the caller computes e.g. M = X' Ṽ⁻¹ X / σ²_sp.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, List, Optional, Tuple
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Whole-plot indicator matrix
# ---------------------------------------------------------------------------


def whole_plot_indicator_from_ids(wp_ids: Any) -> np.ndarray:
    """Build the whole-plot indicator matrix Z from a design's ``__wp_id__`` column.

    Unlike :func:`build_whole_plot_indicator`, this makes no assumption about
    row order or balance: each run is assigned to the whole plot its id names,
    so it is the right builder for a design supplied by the caller.

    Returns
    -------
    Z : ndarray, shape (n, n_wp), dtype float64
        ``Z[i, k] = 1`` if run *i* belongs to the *k*-th distinct whole plot
        (in order of first appearance), else 0.
    """
    codes, uniques = pd.factorize(np.asarray(wp_ids), sort=False)
    if (codes < 0).any():
        raise ValueError("__wp_id__ contains missing values; every run needs a whole-plot id.")
    Z = np.zeros((len(codes), len(uniques)), dtype=float)
    Z[np.arange(len(codes)), codes] = 1.0
    return Z


def warn_split_plot_ignored(func_name: str, design_opts: Any) -> None:
    """Warn that a design-building power helper does not honour ``split_plot``.

    The n / effect / surface power curves build a fresh *completely
    randomized* design at each point. Given split-plot options they used to
    ignore them silently, reporting power as if every run were an independent
    reset of the hard-to-change factors, which overstates power for those
    factors.
    """
    if design_opts is None or getattr(design_opts, "split_plot", None) is None:
        return
    warnings.warn(
        f"{func_name}() does not support split-plot designs: it builds completely "
        "randomized designs and ignores design_opts.split_plot, so the power it reports "
        "is too high for hard-to-change (whole-plot) factors. Use power_curve_by_wp() to "
        "see how power grows with the number of whole plots, or evaluate a specific "
        "split-plot design with power_sensitivity(), min_detectable_effect() or "
        "robustness_report(), which do account for the structure.",
        UserWarning,
        stacklevel=3,
    )


def build_whole_plot_indicator(n_total: int, n_wp: int, subplots_per_wp: int) -> np.ndarray:
    """Build the n_total × n_wp whole-plot indicator matrix Z.

    Assumes a **balanced** layout: runs 0 .. subplots_per_wp-1 belong to WP 0,
    runs subplots_per_wp .. 2*subplots_per_wp-1 belong to WP 1, and so on.

    Parameters
    ----------
    n_total : int
        Total number of observations (must equal n_wp * subplots_per_wp).
    n_wp : int
        Number of whole plots.
    subplots_per_wp : int
        Number of sub-plots per whole plot.

    Returns
    -------
    Z : ndarray, shape (n_total, n_wp), dtype float64
        Z[i, k] = 1 if observation i belongs to whole plot k, else 0.

    Raises
    ------
    ValueError
        If n_total != n_wp * subplots_per_wp.
    """
    expected = n_wp * subplots_per_wp
    if n_total != expected:
        raise ValueError(
            f"n_total ({n_total}) must equal n_wp * subplots_per_wp "
            f"({n_wp} × {subplots_per_wp} = {expected})."
        )
    Z = np.zeros((n_total, n_wp), dtype=np.float64)
    for k in range(n_wp):
        start = k * subplots_per_wp
        Z[start : start + subplots_per_wp, k] = 1.0
    return Z


# ---------------------------------------------------------------------------
# Scaled covariance inverse using the Woodbury identity
# ---------------------------------------------------------------------------


def build_split_plot_covariance_inv(Z: np.ndarray, eta: float) -> np.ndarray:
    """Compute Ṽ⁻¹ = (η Z Z' + I_n)⁻¹ using the Woodbury matrix identity.

    Uses the identity::

        (I + η Z Z')⁻¹ = I − η Z (I_{n_wp} + η Z'Z)⁻¹ Z'

    Because Z is a block-indicator matrix, Z'Z is diagonal with entries equal
    to the size of each whole plot.  This makes the inner n_wp × n_wp inverse
    trivial (diagonal inversion), avoiding any full n × n matrix inverse.

    For balanced designs (all WPs the same size s)::

        Ṽ⁻¹[i, i] = 1 − η / (1 + η s)         (diagonal)
        Ṽ⁻¹[i, j] = −η / (1 + η s)             (same WP, off-diagonal)
        Ṽ⁻¹[i, j] = 0                           (different WPs)

    Parameters
    ----------
    Z : ndarray, shape (n, n_wp)
        Whole-plot indicator matrix (output of ``build_whole_plot_indicator``).
    eta : float
        Variance ratio σ²_wp / σ²_sp.  Must be ≥ 0.
        When eta = 0 the function returns the identity matrix exactly.

    Returns
    -------
    V_inv : ndarray, shape (n, n), dtype float64
        The scaled inverse (η Z Z' + I_n)⁻¹.

    Raises
    ------
    ValueError
        If eta < 0.
    """
    if eta < 0:
        raise ValueError(f"eta must be ≥ 0, got {eta}.")

    n = Z.shape[0]

    if eta == 0.0:
        return np.eye(n, dtype=np.float64)

    # D = I_{n_wp} + η Z'Z  →  diagonal entries = 1 + η * (wp_size_i)
    ZtZ_diag = np.sum(Z**2, axis=0)  # shape (n_wp,); wp_sizes
    D_diag = 1.0 + eta * ZtZ_diag  # shape (n_wp,)
    D_inv_diag = 1.0 / D_diag  # shape (n_wp,)

    # Ṽ⁻¹ = I − η Z diag(D_inv) Z'
    # = I − η (Z * D_inv_diag) Z'   [broadcast scale each column of Z]
    ZD = Z * D_inv_diag[np.newaxis, :]  # shape (n, n_wp)
    correction = eta * (ZD @ Z.T)  # shape (n, n)

    V_inv = np.eye(n, dtype=np.float64) - correction
    return V_inv


# ---------------------------------------------------------------------------
# GLS information matrix
# ---------------------------------------------------------------------------


def gls_information_matrix(
    X: np.ndarray,
    V_inv: np.ndarray,
    jitter: float = 1e-8,
) -> np.ndarray:
    """Compute the GLS information matrix M = X' V⁻¹ X with a relative ridge.

    The ridge added to each diagonal entry is ``jitter * M_ii`` (with 1.0
    substituted for zero diagonal entries), i.e. relative to each column's
    own scale. An absolute ridge ``jitter * I`` dominated columns expressed
    in small physical units, silently inflating GLS noncentrality parameters
    (anti-conservative power); the relative ridge makes results
    invariant to factor-column units.

    Parameters
    ----------
    X : ndarray, shape (n, p)
        Model (design) matrix.
    V_inv : ndarray, shape (n, n)
        Scaled inverse covariance (η Z Z' + I_n)⁻¹.  Pass ``np.eye(n)``
        to recover the standard OLS information matrix X'X.
    jitter : float, default 1e-8
        Relative ridge magnitude; each diagonal entry is inflated by the
        factor ``(1 + jitter)``.

    Returns
    -------
    M : ndarray, shape (p, p), dtype float64
        Symmetric positive semi-definite GLS information matrix.
    """
    M = X.T @ V_inv @ X
    M = 0.5 * (M + M.T)  # enforce symmetry
    diag = np.diag(M)
    ridge = np.where(diag > 0, diag, 1.0)
    M += jitter * np.diag(ridge)
    return M


# ---------------------------------------------------------------------------
# Map HTC factor names → model-matrix column indices
# ---------------------------------------------------------------------------


def htc_factor_cols_from_names(
    p_names: List[str],
    htc_factors: List[str],
    all_factor_names: List[str],
) -> List[int]:
    """Return model-matrix column indices that involve only HTC (whole-plot) factors.

    A column is classified as WP-pure when its Patsy/dmatrix label contains no
    ETC (sub-plot) factor name as a word token.  The ``"Intercept"`` column is
    always classified as WP.

    Bracketed level suffixes are stripped before tokenizing: Patsy
    labels categorical dummies as ``Factor[T.level]``, so the treatment-coding
    marker ``T`` and the level strings would otherwise collide with factor
    names — an ETC factor named ``T`` (or sharing a name with an HTC level)
    silently flipped pure-WP dummy columns to SP, corrupting the stratum df.
    Tokens therefore come only from factor and transform names; note that a
    factor named after a transform function used in the formula (e.g. ``log``
    with ``np.log(...)`` terms) can still collide.

    Parameters
    ----------
    p_names : list of str
        Column names returned by ``build_model_matrix`` (length p).
    htc_factors : list of str
        Names of the hard-to-change (whole-plot) factors.
    all_factor_names : list of str
        All factor names present in the design (HTC + ETC).  Used to derive
        which identifier tokens in column labels are ETC factors.

    Returns
    -------
    list of int
        Zero-based column indices of WP-pure model-matrix columns.
    """
    if not htc_factors:
        return []

    htc_set = set(htc_factors)
    etc_set = {f for f in all_factor_names if f not in htc_set}

    result: List[int] = []
    for i, name in enumerate(p_names):
        if name == "Intercept":
            result.append(i)
            continue
        # Strip bracketed level suffixes ("Machine[T.m2]" → "Machine") so
        # neither the treatment-coding token "T" nor level strings can match
        # a factor name, then extract identifier tokens from what remains.
        stripped = re.sub(r"\[[^\]]*\]", "", name)
        tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stripped))
        # A column is WP-pure when none of its tokens match an ETC factor name.
        if not tokens.intersection(etc_set):
            result.append(i)
    return result


# ---------------------------------------------------------------------------
# Contrast classification (WP vs SP)
# ---------------------------------------------------------------------------


def classify_contrasts(
    L: np.ndarray,
    htc_factor_cols: List[int],
    p: int,
) -> np.ndarray:
    """Classify each row of L as a whole-plot (WP) or sub-plot (SP) contrast.

    A contrast row is classified as **pure WP** if every non-zero entry falls
    within the columns corresponding to HTC (whole-plot) factors.  SP effects
    include any contrast involving an ETC factor column.

    Parameters
    ----------
    L : ndarray, shape (q, p)
        Contrast matrix.
    htc_factor_cols : list of int
        Column indices of the model matrix X that correspond to HTC factors
        (and the intercept, if you want intercept contrasts treated as WP).
    p : int
        Total number of model-matrix columns (used only for shape validation).

    Returns
    -------
    is_wp : ndarray, shape (q,), dtype bool
        ``True`` for rows that involve only WP factor columns.
    """
    L = np.asarray(L, dtype=float)
    if L.ndim == 1:
        L = L.reshape(1, -1)

    htc_set = set(htc_factor_cols)
    is_wp = np.zeros(L.shape[0], dtype=bool)
    for i, row in enumerate(L):
        nonzero_cols = set(int(j) for j in np.where(np.abs(row) > 1e-12)[0])
        is_wp[i] = nonzero_cols.issubset(htc_set)
    return is_wp


# ---------------------------------------------------------------------------
# Whole-plot model sub-matrix rank
# ---------------------------------------------------------------------------


def split_plot_rank_wp(
    X: np.ndarray,
    Z: np.ndarray,
    htc_factor_cols: Optional[List[int]] = None,
) -> int:
    """Rank of the whole-plot model sub-matrix X_wp.

    X_wp is X restricted to the HTC factor columns, with one representative
    row per whole plot.  This rank enters both stratum df formulas:
    ``df_wp = n_wp − rank(X_wp)`` and
    ``df_sp = n − n_wp − (rank(X) − rank(X_wp))``.

    When *htc_factor_cols* is ``None`` or empty, returns the approximation 1
    (intercept only) — conservative for sub-plot df, anti-conservative for
    whole-plot df.

    Parameters
    ----------
    X : ndarray, shape (n, p)
        Full model matrix.
    Z : ndarray, shape (n, n_wp)
        Whole-plot indicator matrix.
    htc_factor_cols : list of int or None
        Column indices of HTC factors in X (intercept included if desired).

    Returns
    -------
    int
        rank(X_wp), or 1 when no HTC column mapping is available.
    """
    if htc_factor_cols is None or len(htc_factor_cols) == 0:
        return 1
    n_wp = Z.shape[1]
    wp_rep_rows = [int(np.where(Z[:, k] > 0)[0][0]) for k in range(n_wp)]
    X_wp = X[np.ix_(wp_rep_rows, list(htc_factor_cols))]
    return int(np.linalg.matrix_rank(X_wp))


def split_plot_r2_df_denom(
    X: np.ndarray,
    Z: np.ndarray,
    htc_factor_cols: Optional[List[int]] = None,
) -> int:
    """Denominator df used by ``global_r2_power_sp``.

    Whole-plot stratum df (``n_wp − rank(X_wp)``) when every predictor is a
    whole-plot term (rank(X) = rank(X_wp), detectable only when
    *htc_factor_cols* is provided); otherwise the sub-plot stratum df
    ``n − n_wp − (rank(X) − rank(X_wp))``. Mirrors the branch inside
    ``global_r2_power_sp`` so report metadata matches the computation.
    """
    n_total, n_wp = Z.shape
    rank_X = int(np.linalg.matrix_rank(X))
    rank_X_wp = split_plot_rank_wp(X, Z, htc_factor_cols)
    if htc_factor_cols and rank_X == rank_X_wp:
        return n_wp - rank_X_wp
    return n_total - n_wp - (rank_X - rank_X_wp)


# ---------------------------------------------------------------------------
# Per-contrast denominator degrees of freedom
# ---------------------------------------------------------------------------


def split_plot_df_denom(
    X: np.ndarray,
    Z: np.ndarray,
    is_wp_contrast: np.ndarray,
    df_method: str,
    htc_factor_cols: Optional[List[int]] = None,
) -> np.ndarray:
    """Compute per-contrast denominator degrees of freedom for a split-plot design.

    Two error strata are available:

    * **WP df** — ``df_wp = n_wp − rank(X_wp)`` where X_wp is the submatrix of
      X restricted to HTC-factor columns, with one representative row per WP.

    * **SP df** — ``df_sp = n_total − n_wp − (rank(X) − rank(X_wp))``.

    When *htc_factor_cols* is ``None``, ``rank(X_wp)`` is approximated as 1
    (intercept only), giving ``df_wp = n_wp − 1`` and
    ``df_sp = n_total − n_wp − (rank(X) − 1)`` (this fallback is
    conservative for sub-plot contrasts and anti-conservative for whole-plot
    contrasts — supply *htc_factor_cols* whenever possible).

    Parameters
    ----------
    X : ndarray, shape (n, p)
        Full model matrix.
    Z : ndarray, shape (n, n_wp)
        Whole-plot indicator matrix.
    is_wp_contrast : ndarray, shape (q,), dtype bool
        Output of ``classify_contrasts`` — True for pure WP contrasts.
    df_method : {"auto", "conservative", "sp_only"}
        How to assign df:

        * ``"auto"`` — WP df for pure-WP contrasts, SP df for all others.
          Contrasts that mix both strata need ``split_plot_contrast_df``.
        * ``"conservative"`` — always WP df.
        * ``"sp_only"`` — always SP df.
    htc_factor_cols : list of int or None
        Column indices of HTC factors in X (used for rank computation).
        When ``None``, simpler approximations are used.

    Returns
    -------
    df : ndarray, shape (q,), dtype int
        Denominator df for each contrast row.

    Raises
    ------
    ValueError
        If df_method is not one of the accepted values, or if a stratum
        actually used by a contrast row has no error degrees of freedom
        (a saturated stratum makes its contrasts untestable — this
        previously clamped silently to df = 1 and reported plausible-looking
        power for designs that cannot support the test).
    """
    if df_method not in ("auto", "conservative", "sp_only"):
        raise ValueError(
            f"df_method must be 'auto', 'conservative', or 'sp_only'; " f"got {df_method!r}."
        )

    n_total, n_wp = Z.shape
    rank_X = int(np.linalg.matrix_rank(X))
    rank_X_wp = split_plot_rank_wp(X, Z, htc_factor_cols)

    df_wp = n_wp - rank_X_wp
    df_sp = n_total - n_wp - (rank_X - rank_X_wp)

    is_wp = np.asarray(is_wp_contrast, dtype=bool)
    q = len(is_wp)

    def _require_positive(df_val: int, stratum: str) -> None:
        if df_val <= 0:
            raise ValueError(
                f"The {stratum} stratum has no error degrees of freedom "
                f"(df = {df_val}; n = {n_total}, n_wp = {n_wp}, "
                f"rank(X) = {rank_X}, rank(X_wp) = {rank_X_wp}): contrasts "
                "assigned to this stratum are untestable. Increase the "
                "number of whole plots / subplots per plot, or reduce the "
                "model size."
            )

    if df_method == "conservative":
        _require_positive(df_wp, "whole-plot")
        return np.full(q, df_wp, dtype=int)
    if df_method == "sp_only":
        _require_positive(df_sp, "sub-plot")
        return np.full(q, df_sp, dtype=int)
    # "auto" — only strata actually used by a contrast row must be testable.
    if bool(np.any(is_wp)):
        _require_positive(df_wp, "whole-plot")
    if bool(np.any(~is_wp)):
        _require_positive(df_sp, "sub-plot")
    df = np.where(is_wp, df_wp, df_sp).astype(int)
    return df


def _within_plot_estimable(L: np.ndarray, X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Return, per row of L, whether variation inside whole plots alone estimates it.

    A row is estimable from within-plot variation when it lies in the row space
    of X after subtracting each whole plot's mean.
    """
    scale = np.linalg.norm(X, axis=0)
    scale[scale == 0] = 1.0
    X_s = X / scale
    X_within = X_s - Z @ ((Z.T @ X_s) / Z.sum(axis=0)[:, None])
    _, sv, vt = np.linalg.svd(X_within, full_matrices=False)
    basis = vt[sv > 1e-8]
    L_s = L / scale
    resid = L_s - (L_s @ basis.T) @ basis
    return np.asarray(np.linalg.norm(resid, axis=1) <= 1e-6 * np.linalg.norm(L_s, axis=1))


def _satterthwaite_df(L: np.ndarray, X: np.ndarray, Z: np.ndarray, eta: float) -> np.ndarray:
    """Satterthwaite denominator df for each row of L at variance ratio *eta*.

    Uses ``2 v² / (g' A g)``, where v is the GLS variance of the contrast, g its
    gradient in (σ²_wp, σ²_sp) and A the inverse REML information of those two
    components. Rows get df 0 when the components cannot both be estimated.
    """
    scale = np.linalg.norm(X, axis=0)
    scale[scale == 0] = 1.0
    X_s, L_s = X / scale, L / scale
    V_inv = build_split_plot_covariance_inv(Z, eta)
    ViX = V_inv @ X_s
    C = np.linalg.pinv(X_s.T @ ViX, hermitian=True)
    P = V_inv - ViX @ C @ ViX.T
    PZ = P @ Z
    i_ws = 0.5 * float(np.sum(PZ**2))
    info = np.array(
        [[0.5 * float(np.sum((Z.T @ PZ) ** 2)), i_ws], [i_ws, 0.5 * float(np.sum(P**2))]]
    )
    if np.linalg.cond(info) > 1e10:
        return np.zeros(L.shape[0])
    A = np.linalg.inv(info)
    W = ViX @ C @ L_s.T  # (n, q): GLS weights of each contrast on the runs
    g = np.vstack([np.sum((Z.T @ W) ** 2, axis=0), np.sum(W**2, axis=0)])
    v = eta * g[0] + g[1]
    denom = np.einsum("iq,ij,jq->q", g, A, g)
    return np.asarray(np.where(denom > 0, 2.0 * v**2 / np.where(denom > 0, denom, 1.0), 0.0))


def split_plot_contrast_df(
    L: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    eta: float,
    df_method: str,
    htc_factor_cols: Optional[List[int]] = None,
) -> Tuple[np.ndarray, bool]:
    """Denominator df for each contrast row, and whether a joint F-test applies.

    ``"conservative"`` and ``"sp_only"`` behave as in ``split_plot_df_denom``.
    Under ``"auto"`` a row gets:

    * whole-plot df if it involves only whole-plot columns;
    * sub-plot df if variation inside whole plots is enough to estimate it;
    * otherwise a Satterthwaite df, rounded down and capped at the sub-plot df.
      Such a row, for example a whole-plot factor compared at one level of a
      sub-plot factor, carries error from both strata.

    When rows are tested jointly and any of them mixes strata, every row gets
    the smallest df found among the rows and the principal directions of the
    joint contrast, so the result does not hide a whole-plot component.

    Without *htc_factor_cols* every row is treated as a sub-plot contrast.

    Returns
    -------
    df : ndarray, shape (q,), dtype int
    joint : bool
        ``False`` when whole-plot rows are combined with rows that have a
        different df, in which case rows are tested one at a time.

    Raises
    ------
    ValueError
        If df_method is invalid or a row has no error degrees of freedom.
    """
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)
    L = np.atleast_2d(np.asarray(L, dtype=float))
    cols = list(htc_factor_cols) if htc_factor_cols is not None else []
    is_wp = classify_contrasts(L, cols, X.shape[1])

    mixed = np.zeros(L.shape[0], dtype=bool)
    if df_method == "auto" and cols and not np.all(is_wp):
        mixed = ~is_wp & ~_within_plot_estimable(L, X, Z)
    if not np.any(mixed):
        df = split_plot_df_denom(X, Z, is_wp, df_method, cols or None)
        return df, bool(np.all(df == df[0]))

    # A mixed row needs error df in both strata.
    df_wp, df_sp = split_plot_df_denom(X, Z, np.array([True, False]), "auto", cols)

    def _mixed_df(rows: np.ndarray) -> np.ndarray:
        out = np.minimum(np.floor(_satterthwaite_df(rows, X, Z, eta) + 1e-6), df_sp).astype(int)
        if np.any(out < 1):
            raise ValueError(
                "A contrast that combines whole-plot and sub-plot error has "
                "no error degrees of freedom in this design. Increase the "
                "number of whole plots or reduce the model size."
            )
        return np.asarray(out)

    df = np.full(L.shape[0], df_sp, dtype=int)
    df[is_wp] = df_wp
    df[mixed] = _mixed_df(L[mixed])
    if np.any(is_wp):
        return df, bool(np.all(df == df[0]))
    if L.shape[0] > 1:
        M = gls_information_matrix(X, build_split_plot_covariance_inv(Z, eta))
        vals, vecs = np.linalg.eigh(L @ np.linalg.pinv(M, hermitian=True) @ L.T)
        directions = vecs[:, vals > 1e-10 * vals.max()].T @ L
        df[:] = min(int(df.min()), int(_mixed_df(directions).min()))
    return df, True


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------

__all__ = [
    "build_whole_plot_indicator",
    "build_split_plot_covariance_inv",
    "gls_information_matrix",
    "classify_contrasts",
    "split_plot_rank_wp",
    "split_plot_r2_df_denom",
    "split_plot_df_denom",
    "split_plot_contrast_df",
    "htc_factor_cols_from_names",
]
