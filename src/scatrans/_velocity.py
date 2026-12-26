"""
scATrans internal velocity delta computation (heuristic + advanced scVelo moments track).

Reference gamma (U/S ratio) estimation supports multiple robust methods, including
"empirical_bayes" which implements hierarchical gamma shrinkage: per-gene
log-ratios in the reference group are shrunk toward a robust data-driven prior
(estimated via trimmed median + MAD on log-ratios). This borrows strength across
genes and improves stability especially for small reference groups.
"""

from __future__ import annotations

import logging
from typing import Any

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse, special, stats

from ._utils import _get_group_mean, _matrix_shape, _matrix_sum_axis0

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_EPS = 1e-8
_DEFAULT_PSEUDOCOUNT = 0.5
_MIN_GENES_FOR_EB_PRIOR = 10
_DEFAULT_TRIM_FRACTION = 0.05


def _robust_mad_scale(x: np.ndarray) -> float:
    """MAD-based robust scale estimate (≈ std for Gaussian)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return 0.5
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return max(1e-3, float(mad * 1.4826))


def _estimate_eb_prior_from_reference(
    U_r: np.ndarray,
    S_r: np.ndarray,
    *,
    n_ref: float = 1.0,
    pseudocount: float = _DEFAULT_PSEUDOCOUNT,
    eps: float = _EPS,
    trim_fraction: float = _DEFAULT_TRIM_FRACTION,
    count_pseudocount: float = 1.0,
    min_genes_for_prior: int = _MIN_GENES_FOR_EB_PRIOR,
    prior_weight: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Estimate log-ratio empirical-Bayes prior hyperparameters from reference-group means.

    Uses count-scale pseudocount (default 0.5) so zero-unspliced genes do not produce
    extreme ``log(1e-8) ≈ -18.4`` outliers that inflate ``tau``, and prefers genes with
    positive unspliced and spliced counts for estimating the prior distribution.
    """
    U_r = np.asarray(U_r, dtype=float).ravel()
    S_r = np.asarray(S_r, dtype=float).ravel()
    n_ref = max(1.0, float(n_ref))
    pc = max(float(pseudocount), eps)
    U_cnt = n_ref * U_r
    S_cnt = n_ref * S_r
    ratio0 = (float(np.sum(U_r)) + eps) / (float(np.sum(S_r)) + eps)
    # Half-count offset scaled by the global U/S ratio on the total-count scale:
    # avoids log(1e-8) ~ -18.4 when U_r = 0 and keeps zero-count ratios anchored at ratio0.
    r_g = np.log((U_cnt + pc * ratio0) / (S_cnt + pc))
    # Ratios with a zero numerator/denominator say little about the spread of true ratios.
    expressed = (U_r > 0) & (S_r > 0)
    r_valid = r_g[expressed & np.isfinite(r_g)]

    fallback_triggered = False
    n_genes_used = int(r_valid.size)

    if n_genes_used < min_genes_for_prior:
        # Too few expressed genes for any per-gene ratio prior -> global sum ratio fallback.
        fallback_triggered = True
        global_ratio = (float(np.sum(U_cnt)) + pc) / (float(np.sum(S_cnt)) + pc)
        prior_mean_log = float(np.log(global_ratio))
        tau = max(0.25, _robust_mad_scale(r_valid) if r_valid.size else 0.5)
        method_detail = "empirical_bayes_fallback_global_ratio"
        n_genes_used = max(n_genes_used, int(expressed.sum()))
    else:
        lo, hi = np.quantile(r_valid, [trim_fraction, 1.0 - trim_fraction])
        trim_mask = (r_valid >= lo) & (r_valid <= hi)
        n_trimmed = int(trim_mask.sum())
        if n_trimmed >= min_genes_for_prior:
            r_trim = r_valid[trim_mask]
            method_detail = "empirical_bayes_trimmed_median_mad"
        else:
            # Quantile trim would leave too few genes; use all valid ratios instead.
            r_trim = r_valid
            method_detail = "empirical_bayes_median_mad"
        prior_mean_log = float(np.median(r_trim))
        tau = _robust_mad_scale(r_trim)
        n_genes_used = int(r_trim.size)

    # prior_weight scales observation-precision pseudocount (not direct shrinkage like
    # heuristic_shrink). Use a low floor so the default tunable range (0.5–5.0) is not
    # flattened by the legacy count_pseudocount=1.0 ceiling.
    _count_pseudo_floor = 0.05
    count_pseudo = max(_count_pseudo_floor, prior_weight * 0.2) * float(count_pseudocount)

    eb_prior = {
        "prior_mean_log": prior_mean_log,
        "tau_squared": float(tau**2),
        "count_pseudocount": float(count_pseudo),
        "pseudocount": float(pc),
        "global_ratio": float(ratio0),
        "eps": float(eps),
        "trim_fraction": float(trim_fraction),
    }
    meta: dict[str, Any] = {
        "gamma_prior_mean": prior_mean_log,
        "gamma_prior_scale": float(tau),
        "gamma_prior_tau_squared": float(tau**2),
        "n_genes_used_for_prior": n_genes_used,
        "gamma_method_detailed": method_detail,
        "fallback_triggered": fallback_triggered,
        "count_pseudocount": float(count_pseudo),
        "pseudocount": float(pc),
        "eb_prior": eb_prior,
    }
    return eb_prior, meta


def _apply_empirical_bayes_gamma(
    U_r: np.ndarray,
    S_r: np.ndarray,
    eb_prior: dict[str, Any],
    *,
    n_ref: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Shrink per-gene reference log-ratios toward a fixed prior.

    n_ref: number of observations in the reference group. Required for correct
           count-scale pseudocount and delta-method variance:
           Var(log(Ū/S̄)) ≈ 1/(n_r * Ū + c) + 1/(n_r * S̄ + c).

    Returns (gamma_ref, shrinkage_weight, posterior_log_sd).
    """
    prior_mean = float(eb_prior["prior_mean_log"])
    tau2 = float(eb_prior["tau_squared"])
    c = float(eb_prior.get("count_pseudocount", 1.0))

    U_r = np.asarray(U_r, dtype=float).ravel()
    S_r = np.asarray(S_r, dtype=float).ravel()

    n_ref = max(1.0, float(n_ref))
    raw_ratio0 = eb_prior.get("global_ratio")
    ratio0 = float(raw_ratio0) if raw_ratio0 is not None else float(np.exp(prior_mean))
    raw_pc = eb_prior.get("pseudocount")
    pc = max(float(raw_pc) if raw_pc is not None else _DEFAULT_PSEUDOCOUNT, _EPS)
    r_g = np.log((n_ref * U_r + pc * ratio0) / (n_ref * S_r + pc))
    sigma2 = 1.0 / (n_ref * U_r + c) + 1.0 / (n_ref * S_r + c)
    sigma2 = np.maximum(sigma2, 1e-12)

    w_g = tau2 / (tau2 + sigma2)
    w_g = np.clip(w_g, 0.0, 1.0)
    r_post = w_g * r_g + (1.0 - w_g) * prior_mean
    gamma_ref = np.exp(r_post)

    post_var = tau2 * sigma2 / (tau2 + sigma2)
    posterior_log_sd = np.sqrt(np.maximum(post_var, 0.0))

    return (
        np.nan_to_num(gamma_ref),
        np.nan_to_num(w_g),
        np.nan_to_num(posterior_log_sd),
    )


def _shrinkage_summary(weights: np.ndarray) -> dict[str, float]:
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w)]
    if w.size == 0:
        return {
            "mean": np.nan,
            "q10": np.nan,
            "q25": np.nan,
            "q50": np.nan,
            "q75": np.nan,
            "q90": np.nan,
        }
    qs = np.quantile(w, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "mean": float(np.mean(w)),
        "q10": float(qs[0]),
        "q25": float(qs[1]),
        "q50": float(qs[2]),
        "q75": float(qs[3]),
        "q90": float(qs[4]),
    }


def _gamma_stats(
    gamma_ref: np.ndarray, posterior_log_sd: np.ndarray | None = None
) -> dict[str, Any]:
    g = np.asarray(gamma_ref, dtype=float)
    g_fin = g[np.isfinite(g)]
    stats: dict[str, Any] = {
        "median": float(np.median(g_fin)) if g_fin.size else np.nan,
        "mean": float(np.mean(g_fin)) if g_fin.size else np.nan,
        "min": float(np.min(g_fin)) if g_fin.size else np.nan,
        "max": float(np.max(g_fin)) if g_fin.size else np.nan,
        "n_finite": int(np.isfinite(g).sum()),
    }
    if posterior_log_sd is not None:
        sd = np.asarray(posterior_log_sd, dtype=float)
        sd_fin = sd[np.isfinite(sd)]
        stats["posterior_log_sd_median"] = float(np.median(sd_fin)) if sd_fin.size else np.nan
        stats["posterior_log_sd_mean"] = float(np.mean(sd_fin)) if sd_fin.size else np.nan
    return stats


def _group_us_second_moments(
    uns_layer: Any,
    spl_layer: Any,
    mask: np.ndarray,
    U_mean: np.ndarray,
    S_mean: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Compute sample Var(U), Var(S), Cov(U, S) within a group without densifying."""
    n = int(np.sum(mask))
    if n <= 1:
        zeros = np.full_like(U_mean, np.nan, dtype=float)
        return n, zeros, zeros, zeros
    U_sub = uns_layer[mask]
    S_sub = spl_layer[mask]
    if sparse.issparse(U_sub) and sparse.issparse(S_sub):
        EU2 = np.asarray(U_sub.multiply(U_sub).mean(axis=0)).ravel().astype(float, copy=False)
        ES2 = np.asarray(S_sub.multiply(S_sub).mean(axis=0)).ravel().astype(float, copy=False)
        EUS = np.asarray(U_sub.multiply(S_sub).mean(axis=0)).ravel().astype(float, copy=False)
    else:
        U_arr = np.asarray(U_sub.toarray() if sparse.issparse(U_sub) else U_sub, dtype=float)
        S_arr = np.asarray(S_sub.toarray() if sparse.issparse(S_sub) else S_sub, dtype=float)
        EU2 = np.mean(U_arr * U_arr, axis=0).ravel()
        ES2 = np.mean(S_arr * S_arr, axis=0).ravel()
        EUS = np.mean(U_arr * S_arr, axis=0).ravel()
    scale = n / (n - 1.0)
    var_U = np.maximum(0.0, EU2 - U_mean * U_mean) * scale
    var_S = np.maximum(0.0, ES2 - S_mean * S_mean) * scale
    cov_US = (EUS - U_mean * S_mean) * scale
    return n, var_U, var_S, cov_US


def _compute_delta_se(
    uns_layer: Any,
    spl_layer: Any,
    t_mask: np.ndarray,
    r_mask: np.ndarray,
    U_t: np.ndarray,
    S_t: np.ndarray,
    U_r: np.ndarray,
    S_r: np.ndarray,
    gamma_ref: np.ndarray,
    gamma_info: dict[str, Any],
) -> np.ndarray:
    """Delta-method standard error of delta_g = U_t - gamma_ref * S_t.

    Combines target-group sampling variance of (U - gamma_ref * S) with
    reference-group uncertainty in gamma_ref. Sparse-safe (O(nnz)).
    """
    n_t, var_Ut, var_St, cov_USt = _group_us_second_moments(uns_layer, spl_layer, t_mask, U_t, S_t)
    if n_t <= 1:
        return np.full_like(gamma_ref, np.nan, dtype=float)
    var_Dt = np.maximum(0.0, var_Ut + (gamma_ref**2) * var_St - 2.0 * gamma_ref * cov_USt) / n_t

    n_r, var_Ur, var_Sr, cov_USr = _group_us_second_moments(uns_layer, spl_layer, r_mask, U_r, S_r)
    var_ref_term = np.zeros_like(gamma_ref, dtype=float)
    if n_r > 1:
        var_Dr = np.maximum(0.0, var_Ur + (gamma_ref**2) * var_Sr - 2.0 * gamma_ref * cov_USr) / n_r
        # Shrinkage weight scales how sensitive gamma_ref is to reference sample noise.
        w_g = gamma_info.get("shrinkage_weights")
        w2 = np.asarray(w_g, dtype=float) ** 2 if w_g is not None else 1.0
        has_sr = S_r > 0
        ratio_s = np.zeros_like(gamma_ref, dtype=float)
        ratio_s[has_sr] = S_t[has_sr] / S_r[has_sr]
        var_ref_term = w2 * (ratio_s**2) * var_Dr
        # Fallback to EB posterior variance when S_r == 0.
        post_sd = gamma_info.get("posterior_log_sd")
        if post_sd is not None:
            zero_sr = ~has_sr
            if np.any(zero_sr):
                psd = np.asarray(post_sd, dtype=float)
                var_ref_term[zero_sr] = (gamma_ref[zero_sr] * psd[zero_sr] * S_t[zero_sr]) ** 2

    total_var = var_Dt + var_ref_term
    se = np.sqrt(np.maximum(total_var, 0.0))
    se[~np.isfinite(se) | (se <= 0)] = np.nan
    return se


def _compute_velocity_delta(
    uns_layer: Any,
    spl_layer: Any,
    t_mask: np.ndarray,
    r_mask: np.ndarray,
    prior_weight: float = 5.0,
    gamma_method: str = "empirical_bayes",
    eb_prior: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Groupwise velocity delta (U_t - gamma_ref * S_t) on arbitrary expression layers.

    Used by the heuristic track (normalized unspliced/spliced) and, after scVelo
    moments smoothing, by the advanced track (Mu/Ms).

    gamma_method:
        - "heuristic_shrink": original global ratio + additive shrinkage using prior_weight
        - "robust_median": variant of heuristic_shrink that uses the *median of per-gene*
          U/S ratios (instead of global sum ratio) as the anchor for additive pseudo-count
          shrinkage. This is *not* a Bayesian/empirical-Bayes method; documented as a
          robust heuristic alternative for small reference groups.
        - "empirical_bayes": hierarchical gamma estimation via robust log-ratio
          empirical Bayes shrinkage (see module docstring). Recommended for small ref.
        - "raw" or other: minimal/no shrinkage (per-gene raw ratio)

    eb_prior:
        When ``gamma_method="empirical_bayes"``, pass a fixed prior dict (from the main
        analysis) to reuse the same hyperparameters during permutation shuffles.

    Returns
    -------
    delta_velocity, total_us, gamma_ref, gamma_info
        gamma_info carries diagnostics (empty for legacy methods except basic stats).
    """
    U_t = _get_group_mean(uns_layer, t_mask)
    S_t = _get_group_mean(spl_layer, t_mask)
    U_r = _get_group_mean(uns_layer, r_mask)
    S_r = _get_group_mean(spl_layer, r_mask)

    eps = _EPS
    gamma_info: dict[str, Any] = {"gamma_method": gamma_method}

    n_ref = float(np.sum(r_mask)) if r_mask is not None else 1.0

    if gamma_method == "empirical_bayes":
        if eb_prior is None:
            eb_prior, prior_meta = _estimate_eb_prior_from_reference(
                U_r, S_r, n_ref=n_ref, prior_weight=prior_weight
            )
            gamma_info.update(prior_meta)
        else:
            gamma_info.update(
                {
                    "used_fixed_prior": True,
                    "gamma_method_detailed": "empirical_bayes_fixed_prior",
                    "fallback_triggered": False,
                    "eb_prior": eb_prior,
                    "gamma_prior_mean": eb_prior.get("prior_mean_log"),
                    "gamma_prior_tau_squared": eb_prior.get("tau_squared"),
                }
            )
        gamma_ref, w_g, post_sd = _apply_empirical_bayes_gamma(U_r, S_r, eb_prior, n_ref=n_ref)
        gamma_info["shrinkage_summary"] = _shrinkage_summary(w_g)
        gamma_info["shrinkage_weights"] = w_g
        gamma_info["posterior_log_sd"] = post_sd
        gamma_info["effective_gamma_stats"] = _gamma_stats(gamma_ref, post_sd)
        gamma_info["eb_prior"] = eb_prior
    elif gamma_method == "robust_median":
        # Exclude zero-expression genes from the median anchor: (eps/eps)≈1 would
        # otherwise dominate on sparse scRNA-seq and pull base_gamma toward 1.
        raw_ratios = (U_r + eps) / (S_r + eps)
        expressed = (U_r + S_r) > 0
        ratios_use = raw_ratios[expressed] if np.any(expressed) else raw_ratios
        base_gamma = (
            float(np.median(ratios_use))
            if ratios_use.size > 0
            else (float(np.sum(U_r)) + eps) / (float(np.sum(S_r)) + eps)
        )
        beta = prior_weight
        alpha = base_gamma * beta
        gamma_ref = (U_r + alpha) / (S_r + beta)
        gamma_info["effective_gamma_stats"] = _gamma_stats(gamma_ref)
        gamma_info["gamma_method_detailed"] = "robust_median_additive_shrink"
        gamma_info["n_genes_used_for_median_anchor"] = int(ratios_use.size)
    elif gamma_method in ("heuristic_shrink", None, ""):
        global_gamma = (np.sum(U_r) + eps) / (np.sum(S_r) + eps)
        beta = prior_weight
        alpha = global_gamma * beta
        gamma_ref = (U_r + alpha) / (S_r + beta)
        gamma_info["effective_gamma_stats"] = _gamma_stats(gamma_ref)
        gamma_info["gamma_method_detailed"] = "heuristic_shrink_additive"
    else:
        # raw: per-gene U/S using ratio-matched half-count stabilization on total counts
        # so S_r == 0 & U_r > 0 never explodes to 1e8; zero-expression genes get global_gamma.
        expressed = (U_r + S_r) > 0
        global_gamma = (float(np.sum(U_r)) + eps) / (float(np.sum(S_r)) + eps)
        gamma_ref = np.full_like(U_r, global_gamma, dtype=float)
        if np.any(expressed):
            gamma_ref[expressed] = (n_ref * U_r[expressed] + 0.5 * global_gamma) / (
                n_ref * S_r[expressed] + 0.5
            )
        gamma_info["effective_gamma_stats"] = _gamma_stats(gamma_ref)
        gamma_info["gamma_method_detailed"] = "raw_ratio"
        gamma_info["n_genes_raw_ratio"] = int(np.sum(expressed))
        gamma_info["n_genes_global_ratio_fallback"] = int(np.sum(~expressed))
        gamma_info["global_ratio_fallback"] = float(global_gamma)

    delta_velocity = U_t - (gamma_ref * S_t)
    gamma_info["delta_se"] = _compute_delta_se(
        uns_layer, spl_layer, t_mask, r_mask, U_t, S_t, U_r, S_r, gamma_ref, gamma_info
    )

    total_uns = np.asarray(uns_layer.sum(axis=0)).ravel()
    total_spl = np.asarray(spl_layer.sum(axis=0)).ravel()
    total_us = total_uns + total_spl
    return (
        np.nan_to_num(delta_velocity),
        np.nan_to_num(total_us),
        np.nan_to_num(gamma_ref),
        gamma_info,
    )


def _compute_moments_velocity_delta(
    adata_comp: ad.AnnData,
    t_mask: np.ndarray,
    r_mask: np.ndarray,
    prior_weight: float = 5.0,
    gamma_method: str = "empirical_bayes",
    eb_prior: dict[str, Any] | None = None,
    n_neighbors: int = 30,
    n_pcs: int = 30,
    use_precomputed: bool = False,
    recompute_neighbors: bool = True,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Advanced track: use scVelo moments (Mu/Ms) for local smoothing before delta.

    Supports gamma_method for reference gamma estimation robustness.
    """
    try:
        import scvelo as scv
    except ImportError as e:
        raise ImportError(
            "mode='advanced' requires the 'scvelo' package. "
            "Please install it with: pip install scvelo or 'scatrans[advanced]'"
        ) from e

    info: dict[str, Any] = {}
    had_moments_before = "Mu" in adata_comp.layers and "Ms" in adata_comp.layers

    if use_precomputed and "Mu" in adata_comp.layers and "Ms" in adata_comp.layers:
        logger.info("Using precomputed Mu/Ms layers.")
        used_precomputed = True
        neighbors_source = "precomputed"
        n_neighbors_eff = None
        n_pcs_eff = None

        if _matrix_shape(adata_comp.layers["Mu"]) != tuple(adata_comp.shape):
            raise ValueError("Layer 'Mu' shape does not match adata shape.")
        if _matrix_shape(adata_comp.layers["Ms"]) != tuple(adata_comp.shape):
            raise ValueError("Layer 'Ms' shape does not match adata shape.")
    else:
        used_precomputed = False
        if "spliced" not in adata_comp.layers or "unspliced" not in adata_comp.layers:
            raise ValueError(
                "Advanced mode requires 'spliced' and 'unspliced' layers "
                "(after any automatic kb_python 'mature'/'nascent' remapping)."
            )

        n_obs = adata_comp.n_obs
        if n_obs < 5:
            raise ValueError(f"Advanced mode requires at least 5 observations (got {n_obs}).")

        if n_obs < 30:
            logger.warning(
                "Advanced mode has only %d observations; scVelo moments may be unstable.", n_obs
            )

        # Smooth within each condition separately so target and reference cells never
        # borrow spliced/unspliced counts across the condition boundary.
        t_mask_arr = np.asarray(t_mask, dtype=bool)
        r_mask_arr = np.asarray(r_mask, dtype=bool)
        Mu_full = np.zeros(adata_comp.shape, dtype=np.float32)
        Ms_full = np.zeros(adata_comp.shape, dtype=np.float32)

        n_neighbors_eff = min(n_neighbors, max(2, n_obs - 1))
        n_pcs_eff = min(n_pcs, max(1, n_obs - 1), max(1, adata_comp.n_vars - 1))
        if n_pcs_eff < 2:
            raise ValueError("Too few observations/genes for reliable PCA in advanced mode.")

        neighbors_source = "computed_by_scatrans_within_condition"
        for grp_mask in (t_mask_arr, r_mask_arr):
            n_g = int(np.sum(grp_mask))
            if n_g == 0:
                continue
            sub = adata_comp[grp_mask].copy()
            if n_g < 4:
                # Too few cells in this group for kNN smoothing; keep normalized layers directly.
                u_s = sub.layers["unspliced"]
                s_s = sub.layers["spliced"]
                Mu_full[grp_mask] = np.asarray(
                    u_s.toarray() if sparse.issparse(u_s) else u_s, dtype=np.float32
                )
                Ms_full[grp_mask] = np.asarray(
                    s_s.toarray() if sparse.issparse(s_s) else s_s, dtype=np.float32
                )
                continue
            nn_g = min(n_neighbors, max(2, n_g - 1))
            npcs_g = min(n_pcs, max(2, n_g - 1), max(2, sub.n_vars - 1))
            sc.pp.neighbors(
                sub,
                n_neighbors=nn_g,
                n_pcs=npcs_g,
                random_state=random_state,
            )
            scv.pp.moments(sub, n_pcs=npcs_g, n_neighbors=nn_g)
            Mu_full[grp_mask] = np.asarray(
                sub.layers["Mu"].toarray()
                if sparse.issparse(sub.layers["Mu"])
                else sub.layers["Mu"],
                dtype=np.float32,
            )
            Ms_full[grp_mask] = np.asarray(
                sub.layers["Ms"].toarray()
                if sparse.issparse(sub.layers["Ms"])
                else sub.layers["Ms"],
                dtype=np.float32,
            )

        adata_comp.layers["Mu"] = Mu_full
        adata_comp.layers["Ms"] = Ms_full

        if _matrix_shape(adata_comp.layers["Mu"]) != tuple(adata_comp.shape):
            raise ValueError("Layer 'Mu' shape does not match adata shape after moments.")
        if _matrix_shape(adata_comp.layers["Ms"]) != tuple(adata_comp.shape):
            raise ValueError("Layer 'Ms' shape does not match adata shape after moments.")

        info.update(
            {
                "n_neighbors_effective": n_neighbors_eff,
                "n_pcs_effective": n_pcs_eff,
                "within_condition_smoothing": True,
            }
        )

    delta_velocity, total_us, gamma_ref, gamma_info = _compute_velocity_delta(
        adata_comp.layers["Mu"],
        adata_comp.layers["Ms"],
        t_mask,
        r_mask,
        prior_weight,
        gamma_method=gamma_method,
        eb_prior=eb_prior,
    )

    info.update(
        {
            "used_precomputed_moments": used_precomputed,
            "neighbors_source": neighbors_source,
            "had_moments_before": had_moments_before,
            "n_neighbors_requested": n_neighbors,
            "n_pcs_requested": n_pcs,
            "recompute_neighbors": recompute_neighbors,
            "random_state": random_state,
            "Mu_sparse": sparse.issparse(adata_comp.layers["Mu"]),
            "Ms_sparse": sparse.issparse(adata_comp.layers["Ms"]),
            "moments_shape": tuple(adata_comp.shape),
            "gamma_info": gamma_info,
        }
    )

    return delta_velocity, total_us, gamma_ref, info


def _inv_trigamma(y: float) -> float:
    """Solve ``polygamma(1, x) = y`` for ``x > 0`` (Smyth 2004, limma ``trigammaInverse``)."""
    if not np.isfinite(y) or y <= 0.0:
        return float("inf")
    if y > 1e7:
        return 1.0 / np.sqrt(y)
    if y < 1e-6:
        return 1.0 / y
    # Initial guess from asymptotic expansion trigamma(x) ~ 1/x + 1/(2x^2)
    x = 0.5 + 1.0 / y
    for _ in range(30):
        tri = float(special.polygamma(1, x))
        tetra = float(special.polygamma(2, x))
        if not np.isfinite(tri) or not np.isfinite(tetra) or tetra == 0.0:
            break
        # Newton step on 1/trigamma(x) = 1/y (monotone, globally convergent)
        diff = tri * (1.0 - tri / y) / tetra
        x_new = x + diff
        if x_new <= 0.0:
            x_new = 0.5 * x
        if abs(x_new - x) <= 1e-10 * max(1.0, x):
            x = x_new
            break
        x = x_new
    return float(max(x, 1e-8))


def _limma_squeeze_var(
    s2: np.ndarray,
    df: float,
    valid_mask: np.ndarray | None = None,
    covariate: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Limma-trend empirical Bayes variance moderation (Smyth 2004; Phipson et al. 2016).

    Shrinks per-gene sample variances ``s2`` (with residual degrees of freedom ``df``)
    toward an abundance-dependent prior variance ``s0_sq(x_g)`` (when ``covariate`` is
    provided, e.g. ``log1p(min(U_tot, S_tot))``) or a constant prior variance ``s0_sq``,
    with prior degrees of freedom ``d0``.

    Returns ``(s2_post, d0, median_s0_sq, df_total)``.
    """
    s2 = np.asarray(s2, dtype=float)
    if not np.isfinite(df) or df <= 0.0:
        return np.full_like(s2, np.nan), np.nan, np.nan, np.nan

    use = np.isfinite(s2) & (s2 > 0.0)
    if valid_mask is not None:
        use = use & np.asarray(valid_mask, dtype=bool)
    s2_valid = s2[use]
    if s2_valid.size < 3:
        return s2.copy(), 0.0, float(np.nanmedian(s2_valid)) if s2_valid.size else np.nan, float(df)

    z = np.log(s2_valid)
    e = z - float(special.digamma(0.5 * df)) + np.log(0.5 * df)

    use_trend = False
    trend_all = np.zeros_like(s2, dtype=float)
    e_resid = e

    if covariate is not None:
        cov_all = np.asarray(covariate, dtype=float).ravel()
        cov_valid = cov_all[use]
        cov_fin = np.isfinite(cov_valid)
        if int(cov_fin.sum()) >= 15 and float(np.std(cov_valid[cov_fin])) > 1e-6:
            x_fit = cov_valid[cov_fin]
            s2_fit = s2_valid[cov_fin]
            e_fit = e[cov_fin]
            # Mild 99th-percentile winsorization on s2 to protect against single-gene outliers
            # while keeping E[s2] unbiased for discrete low-count Poisson/NB variances.
            s2_cap = float(np.quantile(s2_fit, 0.99))
            s2_win = np.minimum(s2_fit, s2_cap)
            x_med = float(np.median(x_fit))
            x_sd = float(np.std(x_fit)) + 1e-9
            cov_clean = np.where(np.isfinite(cov_all), cov_all, x_med)
            bw = max(0.35, 0.45 * x_sd)
            x_min_f, x_max_f = float(np.min(x_fit)), float(np.max(x_fit))
            grid_x = np.linspace(x_min_f, x_max_f, 64)
            diff = (grid_x[:, None] - x_fit[None, :]) / bw
            w_mat = np.exp(-0.5 * np.minimum(diff * diff, 100.0))
            w_sum = w_mat.sum(axis=1)
            grid_s2 = np.where(
                w_sum > 1e-12,
                (w_mat @ s2_win) / np.maximum(w_sum, 1e-12),
                float(np.mean(s2_win)),
            )
            grid_log_s2 = np.log(np.maximum(grid_s2, 1e-12))
            trend_all = np.interp(cov_clean, grid_x, grid_log_s2)
            trend_fit = np.interp(x_fit, grid_x, grid_log_s2)
            e_resid = e_fit - trend_fit
            use_trend = True

    if not use_trend:
        if e.size >= 20:
            lo, hi = np.quantile(e, [0.05, 0.95])
            e_fit = e[(e >= lo) & (e <= hi)]
            if e_fit.size < 5:
                e_fit = e
        else:
            e_fit = e
        emean = float(np.mean(e_fit))
        trend_all = np.full_like(s2, emean, dtype=float)
        e_resid = e_fit - emean

    evar = float(np.var(e_resid, ddof=1)) if e_resid.size > 1 else 0.0
    tri_df = float(special.polygamma(1, 0.5 * df))
    evar_prior = evar - tri_df

    if evar_prior <= 1e-8:
        d0 = float("inf")
        s0_sq_vec = np.exp(trend_all)
        s2_post = np.where(np.isfinite(s2), s0_sq_vec, np.nan)
        df_total = float("inf")
    else:
        d0 = 2.0 * _inv_trigamma(evar_prior)
        d0 = float(np.clip(d0, 1e-4, 1e6))
        s0_sq_vec = np.exp(trend_all + float(special.digamma(0.5 * d0)) - np.log(0.5 * d0))
        s2_post = np.where(
            np.isfinite(s2),
            (d0 * s0_sq_vec + df * np.maximum(s2, 0.0)) / (d0 + df),
            np.nan,
        )
        df_total = float(d0 + df)

    s0_med = float(np.nanmedian(s0_sq_vec[use])) if np.any(use) else float(np.nanmedian(s0_sq_vec))
    return s2_post, d0, s0_med, df_total


def _normalize_layer_independently(mat: np.ndarray) -> np.ndarray:
    """Normalize each row of a dense non-negative matrix to the median positive row sum."""
    row_totals = np.asarray(mat.sum(axis=1), dtype=float).ravel()
    pos = row_totals > 0
    if not np.any(pos):
        return mat.copy()
    target = float(np.median(row_totals[pos]))
    factors = np.ones_like(row_totals, dtype=float)
    factors[pos] = target / row_totals[pos]
    return mat * factors[:, None]


def _compute_log_us_contrast(
    uns_layer: Any,
    spl_layer: Any,
    t_mask: np.ndarray,
    r_mask: np.ndarray,
    *,
    is_pseudobulk: bool = False,
    layer_size_factors: bool = True,
    midpoint: float = 0.5,
    pseudocount: float = _DEFAULT_PSEUDOCOUNT,
    min_u_counts: float = 10.0,
    min_s_counts: float = 20.0,
    uns_raw_totals: np.ndarray | None = None,
    spl_raw_totals: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    sample_ids: np.ndarray | None = None,
    paired_replicates: bool = False,
) -> dict[str, Any]:
    """Log-scale unspliced/spliced contrast with Haldane-Anscombe stabilization and limma-trend.

    Uses Haldane-Anscombe ``0.5`` count-scale stabilization on both U and S (which has zero
    first-order ``O(1/lambda)`` Poisson log bias) and independent layer normalization when
    ``layer_size_factors=True``. On pseudobulk, variance moderation uses limma-trend
    (abundance-dependent prior variance as a smooth function of ``log1p(min(U_tot, S_tot))``)
    so Type I error stays uniform across count bins.

    When ``strata`` is provided (e.g. cell types for composition-adjusted analysis),
    contrasts are estimated within each stratum containing >= 2 observations in both target
    and reference and combined via inverse-variance weighting; raises ``ValueError`` if no
    stratum spans both groups.
    """
    t_mask = np.asarray(t_mask, dtype=bool)
    r_mask = np.asarray(r_mask, dtype=bool)
    n_t = int(np.sum(t_mask))
    n_r = int(np.sum(r_mask))
    if n_t == 0 or n_r == 0:
        raise ValueError("Both target and reference groups must be non-empty.")

    if strata is not None:
        strata_arr = np.asarray(strata, dtype=object)
        uniq_strata = [
            s
            for s in dict.fromkeys(strata_arr)
            if s is not None and not (isinstance(s, float) and np.isnan(s))
        ]
        stratum_results = []
        for s_val in uniq_strata:
            sm = strata_arr == s_val
            tm_s = t_mask & sm
            rm_s = r_mask & sm
            if int(np.sum(tm_s)) >= 2 and int(np.sum(rm_s)) >= 2:
                stratum_results.append(
                    _compute_log_us_contrast(
                        uns_layer,
                        spl_layer,
                        tm_s,
                        rm_s,
                        is_pseudobulk=is_pseudobulk,
                        layer_size_factors=layer_size_factors,
                        midpoint=midpoint,
                        pseudocount=pseudocount,
                        min_u_counts=min_u_counts,
                        min_s_counts=min_s_counts,
                        uns_raw_totals=uns_raw_totals,
                        spl_raw_totals=spl_raw_totals,
                        strata=None,
                    )
                )
        if not stratum_results:
            raise ValueError(
                "No stratum in stratify_by contains >= 2 observations in both target and "
                "reference groups (stratify_by may be completely confounded with groupby)."
            )
        if stratum_results:
            n_genes = len(stratum_results[0]["delta_u"])

            def _ivw_combine(est_key: str, se_key: str) -> tuple[np.ndarray, np.ndarray]:
                w_sum = np.zeros(n_genes, dtype=float)
                we_sum = np.zeros(n_genes, dtype=float)
                for res in stratum_results:
                    est = np.asarray(res[est_key], dtype=float)
                    se = np.asarray(res[se_key], dtype=float)
                    ok = np.isfinite(est) & np.isfinite(se) & (se > 0.0)
                    w = np.zeros(n_genes, dtype=float)
                    w[ok] = 1.0 / (se[ok] * se[ok])
                    w_sum += w
                    we_sum += w * np.where(ok, est, 0.0)
                est_out = np.where(w_sum > 0, we_sum / w_sum, 0.0)
                se_out = np.where(w_sum > 0, np.sqrt(1.0 / w_sum), np.nan)
                return est_out, se_out

            R_comb, se_R_comb = _ivw_combine("log_us_ratio", "log_us_ratio_se")
            c_comb, se_c_comb = _ivw_combine("mechanism_contrast", "mechanism_contrast_se")
            # Derive dU and dS consistently from the combined R and contrast when midpoint != 1
            denom_m = 1.0 - float(midpoint)
            dS_comb = (c_comb - R_comb) / denom_m if abs(denom_m) > 1e-8 else np.zeros(n_genes)
            dU_comb = R_comb + dS_comb
            df_comb = float(
                np.nansum(
                    [
                        float(r["mechanism_contrast_df"])
                        for r in stratum_results
                        if np.isfinite(r["mechanism_contrast_df"])
                    ]
                )
            )
            if not np.isfinite(df_comb) or df_comb <= 0:
                df_comb = float(max(n_t + n_r - 2 * len(stratum_results), 1))
            with np.errstate(divide="ignore", invalid="ignore"):
                phi_comb = np.where(
                    np.isfinite(dS_comb) & (np.abs(dS_comb) >= 0.1), dU_comb / dS_comb, np.nan
                )
                t_R_comb = np.where(
                    np.isfinite(se_R_comb) & (se_R_comb > 0), R_comb / se_R_comb, np.nan
                )
                t_c_comb = np.where(
                    np.isfinite(se_c_comb) & (se_c_comb > 0), c_comb / se_c_comb, np.nan
                )
            pval_R = np.where(
                np.isfinite(t_R_comb), 2.0 * stats.t.sf(np.abs(t_R_comb), df=df_comb), np.nan
            )
            pval_c = np.where(
                np.isfinite(t_c_comb), 2.0 * stats.t.sf(np.abs(t_c_comb), df=df_comb), np.nan
            )
            return {
                "delta_u": np.nan_to_num(dU_comb, nan=0.0),
                "delta_s": np.nan_to_num(dS_comb, nan=0.0),
                "log_us_ratio": np.nan_to_num(R_comb, nan=0.0),
                "log_us_ratio_se": se_R_comb,
                "log_us_ratio_t": t_R_comb,
                "log_us_ratio_df": df_comb,
                "log_us_ratio_pval": pval_R,
                "mechanism_contrast": np.nan_to_num(c_comb, nan=0.0),
                "mechanism_contrast_se": se_c_comb,
                "mechanism_contrast_t": t_c_comb,
                "mechanism_contrast_df": df_comb,
                "mechanism_contrast_pval": pval_c,
                "transcription_fraction": phi_comb,
                "diagnostics": {
                    "residual_scale": "log",
                    "layer_size_factors": bool(layer_size_factors),
                    "midpoint": float(midpoint),
                    "pseudocount": float(pseudocount),
                    "stratified": True,
                    "n_strata_used": len(stratum_results),
                    "df_residual": df_comb,
                },
            }

    if uns_raw_totals is None:
        uns_raw_totals = np.nan_to_num(_matrix_sum_axis0(uns_layer))
    else:
        uns_raw_totals = np.asarray(uns_raw_totals, dtype=float).ravel()
    if spl_raw_totals is None:
        spl_raw_totals = np.nan_to_num(_matrix_sum_axis0(spl_layer))
    else:
        spl_raw_totals = np.asarray(spl_raw_totals, dtype=float).ravel()

    n_genes = int(uns_raw_totals.size)
    pc = max(float(pseudocount), 1e-8)

    u_expr = uns_raw_totals >= float(min_u_counts)
    if int(u_expr.sum()) < 10:
        u_expr = uns_raw_totals > 0
    s_expr = spl_raw_totals >= float(min_s_counts)
    if int(s_expr.sum()) < 10:
        s_expr = spl_raw_totals > 0
    both_expr = u_expr & s_expr

    u_shift = 0.0
    s_shift = 0.0
    limma_info: dict[str, Any] = {}

    if is_pseudobulk:
        U_mat = np.asarray(
            uns_layer.toarray() if sparse.issparse(uns_layer) else uns_layer, dtype=float
        )
        S_mat = np.asarray(
            spl_layer.toarray() if sparse.issparse(spl_layer) else spl_layer, dtype=float
        )
        if layer_size_factors:
            U_use = _normalize_layer_independently(U_mat)
            S_use = _normalize_layer_independently(S_mat)
        else:
            U_use = U_mat
            S_use = S_mat

        yU = np.log(np.maximum(U_use, 0.0) + pc)
        yS = np.log(np.maximum(S_use, 0.0) + pc)

        # Paired donor path: compute within-donor differences so donor-specific
        # intron capture efficiency cancels out before variance moderation.
        paired_used = False
        paired_dU_mat: np.ndarray | None = None
        paired_dS_mat: np.ndarray | None = None
        if paired_replicates and sample_ids is not None:
            sids = np.asarray(sample_ids, dtype=object)
            t_idx_map = {str(sids[i]): i for i in np.flatnonzero(t_mask)}
            r_idx_map = {str(sids[i]): i for i in np.flatnonzero(r_mask)}
            common_donors = [d for d in t_idx_map if d in r_idx_map]
            if len(common_donors) >= 2:
                paired_used = True
                t_pos = [t_idx_map[d] for d in common_donors]
                r_pos = [r_idx_map[d] for d in common_donors]
                paired_dU_mat = yU[t_pos] - yU[r_pos]
                paired_dS_mat = yS[t_pos] - yS[r_pos]
                dU = paired_dU_mat.mean(axis=0)
                dS = paired_dS_mat.mean(axis=0)

        if not paired_used:
            dU = yU[t_mask].mean(axis=0) - yU[r_mask].mean(axis=0)
            dS = yS[t_mask].mean(axis=0) - yS[r_mask].mean(axis=0)

        if layer_size_factors:
            if np.any(u_expr):
                u_shift = float(np.nanmedian(dU[u_expr]))
                if np.isfinite(u_shift):
                    dU = dU - u_shift
                else:
                    u_shift = 0.0
            if np.any(s_expr):
                s_shift = float(np.nanmedian(dS[s_expr]))
                if np.isfinite(s_shift):
                    dS = dS - s_shift
                else:
                    s_shift = 0.0

        R = dU - dS
        contrast = dU - float(midpoint) * dS

        if paired_used and paired_dU_mat is not None and paired_dS_mat is not None:
            n_pairs = int(paired_dU_mat.shape[0])
            df_resid = float(n_pairs - 1)

            trend_cov = np.log1p(np.minimum(uns_raw_totals, spl_raw_totals))

            def _pb_paired_mod_se(a: float, b: float) -> tuple[np.ndarray, float, float, float]:
                D = a * paired_dU_mat + b * paired_dS_mat
                s2 = np.var(D, axis=0, ddof=1)
                s2_mod, d0, s0_sq, df_tot = _limma_squeeze_var(
                    s2, df_resid, valid_mask=both_expr, covariate=trend_cov
                )
                se = np.sqrt(np.maximum(s2_mod / n_pairs, 0.0))
                se[~np.isfinite(se) | (se <= 0.0)] = np.nan
                return se, d0, s0_sq, df_tot

            se_R, d0_R, s0_R, df_R = _pb_paired_mod_se(1.0, -1.0)
            se_c, d0_c, s0_c, df_c = _pb_paired_mod_se(1.0, -float(midpoint))
            limma_info = {
                "moderated_t": True,
                "paired": True,
                "n_paired_donors": n_pairs,
                "df_residual": df_resid,
                "ratio_d0": d0_R,
                "ratio_s0_sq": s0_R,
                "ratio_df_total": df_R,
                "contrast_d0": d0_c,
                "contrast_s0_sq": s0_c,
                "contrast_df_total": df_c,
            }
        else:
            df_resid = float(n_t + n_r - 2)
            if df_resid >= 1.0:
                inv_n = 1.0 / n_t + 1.0 / n_r
                trend_cov = np.log1p(np.minimum(uns_raw_totals, spl_raw_totals))

                def _pb_mod_se(a: float, b: float) -> tuple[np.ndarray, float, float, float]:
                    C = a * yU + b * yS
                    Ct = C[t_mask]
                    Cr = C[r_mask]
                    ss_t = np.sum((Ct - Ct.mean(axis=0, keepdims=True)) ** 2, axis=0)
                    ss_r = np.sum((Cr - Cr.mean(axis=0, keepdims=True)) ** 2, axis=0)
                    s2 = (ss_t + ss_r) / df_resid
                    s2_mod, d0, s0_sq, df_tot = _limma_squeeze_var(
                        s2, df_resid, valid_mask=both_expr, covariate=trend_cov
                    )
                    se = np.sqrt(np.maximum(s2_mod * inv_n, 0.0))
                    se[~np.isfinite(se) | (se <= 0.0)] = np.nan
                    return se, d0, s0_sq, df_tot

                se_R, d0_R, s0_R, df_R = _pb_mod_se(1.0, -1.0)
                se_c, d0_c, s0_c, df_c = _pb_mod_se(1.0, -float(midpoint))
                limma_info = {
                    "moderated_t": True,
                    "paired": False,
                    "df_residual": df_resid,
                    "ratio_d0": d0_R,
                    "ratio_s0_sq": s0_R,
                    "ratio_df_total": df_R,
                    "contrast_d0": d0_c,
                    "contrast_s0_sq": s0_c,
                    "contrast_df_total": df_c,
                }
            else:
                se_R = np.full(n_genes, np.nan, dtype=float)
                se_c = np.full(n_genes, np.nan, dtype=float)
                df_R = np.nan
                df_c = np.nan
                limma_info = {"moderated_t": False, "paired": False, "df_residual": df_resid}
    else:
        U_t = _get_group_mean(uns_layer, t_mask)
        S_t = _get_group_mean(spl_layer, t_mask)
        U_r = _get_group_mean(uns_layer, r_mask)
        S_r = _get_group_mean(spl_layer, r_mask)

        mu_ut = np.maximum(U_t, 0.0) + pc / n_t
        mu_st = np.maximum(S_t, 0.0) + pc / n_t
        mu_ur = np.maximum(U_r, 0.0) + pc / n_r
        mu_sr = np.maximum(S_r, 0.0) + pc / n_r

        dU = np.log(mu_ut / mu_ur)
        dS = np.log(mu_st / mu_sr)

        if layer_size_factors:
            if np.any(u_expr):
                u_shift = float(np.nanmedian(dU[u_expr]))
                if np.isfinite(u_shift):
                    dU = dU - u_shift
                else:
                    u_shift = 0.0
            if np.any(s_expr):
                s_shift = float(np.nanmedian(dS[s_expr]))
                if np.isfinite(s_shift):
                    dS = dS - s_shift
                else:
                    s_shift = 0.0

        R = dU - dS
        contrast = dU - float(midpoint) * dS

        _, var_Ut, var_St, cov_USt = _group_us_second_moments(
            uns_layer, spl_layer, t_mask, U_t, S_t
        )
        _, var_Ur, var_Sr, cov_USr = _group_us_second_moments(
            uns_layer, spl_layer, r_mask, U_r, S_r
        )

        def _cell_se(a: float, b: float) -> np.ndarray:
            v = np.zeros(n_genes, dtype=float)
            for n_g, var_u, var_s, cov_us, mu_u, mu_s in (
                (n_t, var_Ut, var_St, cov_USt, mu_ut, mu_st),
                (n_r, var_Ur, var_Sr, cov_USr, mu_ur, mu_sr),
            ):
                pois = (a * a / mu_u + b * b / mu_s) / n_g
                if n_g > 1:
                    emp = (
                        (a * a) * var_u / (mu_u * mu_u)
                        + (b * b) * var_s / (mu_s * mu_s)
                        + (2.0 * a * b) * cov_us / (mu_u * mu_s)
                    ) / n_g
                    v = v + np.maximum(np.maximum(emp, 0.0), pois)
                else:
                    v = v + pois
            se = np.sqrt(np.maximum(v, 0.0))
            se[~np.isfinite(se) | (se <= 0.0)] = np.nan
            return se

        se_R = _cell_se(1.0, -1.0)
        se_c = _cell_se(1.0, -float(midpoint))
        df_R = float(max(n_t + n_r - 2, 1))
        df_c = df_R
        limma_info = {"moderated_t": False, "df_residual": df_R}

    # All-zero genes (no unspliced and no spliced counts anywhere) carry no variance information
    all_zero = (uns_raw_totals <= 0.0) & (spl_raw_totals <= 0.0)
    if np.any(all_zero):
        se_R = np.where(all_zero, np.nan, se_R)
        se_c = np.where(all_zero, np.nan, se_c)

    # Transcription fraction phi = dU / dS (defined when |dS| >= 0.1 natural-log units)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(np.isfinite(dS) & (np.abs(dS) >= 0.1), dU / dS, np.nan)

    def _two_sided_t_p(stat: np.ndarray, df_val: float) -> np.ndarray:
        out = np.full(n_genes, np.nan, dtype=float)
        fin = np.isfinite(stat)
        if not np.any(fin) or not np.isfinite(df_val) or df_val <= 0.0:
            if np.isinf(df_val) and np.any(fin):
                out[fin] = 2.0 * stats.norm.sf(np.abs(stat[fin]))
            return out
        out[fin] = 2.0 * stats.t.sf(np.abs(stat[fin]), df=df_val)
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        t_R = np.where(np.isfinite(se_R) & (se_R > 0), R / se_R, np.nan)
        t_c = np.where(np.isfinite(se_c) & (se_c > 0), contrast / se_c, np.nan)

    pval_R = _two_sided_t_p(t_R, df_R)
    pval_c = _two_sided_t_p(t_c, df_c)

    return {
        "delta_u": np.nan_to_num(dU, nan=0.0),
        "delta_s": np.nan_to_num(dS, nan=0.0),
        "log_us_ratio": np.nan_to_num(R, nan=0.0),
        "log_us_ratio_se": se_R,
        "log_us_ratio_t": t_R,
        "log_us_ratio_df": df_R,
        "log_us_ratio_pval": pval_R,
        "mechanism_contrast": np.nan_to_num(contrast, nan=0.0),
        "mechanism_contrast_se": se_c,
        "mechanism_contrast_t": t_c,
        "mechanism_contrast_df": df_c,
        "mechanism_contrast_pval": pval_c,
        "transcription_fraction": phi,
        "diagnostics": {
            "residual_scale": "log",
            "layer_size_factors": bool(layer_size_factors),
            "midpoint": float(midpoint),
            "pseudocount": float(pc),
            "u_median_shift": float(u_shift),
            "s_median_shift": float(s_shift),
            **limma_info,
        },
    }
