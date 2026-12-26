from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _safe_matrix_nansum(mat) -> float:
    if sparse.issparse(mat):
        return float(np.nansum(mat.data))
    return float(np.nansum(np.asarray(mat)))


def unspliced_global(adata, spliced_key="spliced", unspliced_key="unspliced", warn_threshold=0.5):
    """
    Calculate the global fraction of unspliced reads across all cells.
    Generates a warning if the fraction is abnormally high (e.g., > 50-60%),
    which could indicate nuclear enrichment or genomic DNA contamination.
    """
    if spliced_key not in adata.layers or unspliced_key not in adata.layers:
        raise ValueError(f"Layers '{spliced_key}' and/or '{unspliced_key}' not found in adata.")

    S = adata.layers[spliced_key]
    U = adata.layers[unspliced_key]

    sum_s = _safe_matrix_nansum(S)
    sum_u = _safe_matrix_nansum(U)

    total = sum_s + sum_u
    if not np.isfinite(total) or total <= 0:
        logger.warning("Total counts in spliced and unspliced layers are zero or non-finite.")
        return 0.0

    unspliced_ratio = sum_u / total

    logger.info("Global Unspliced Fraction: %.2f%%", unspliced_ratio * 100)

    if unspliced_ratio > warn_threshold:
        logger.warning(
            "WARNING: The overall unspliced fraction (%.2f%%) is very high (> %.0f%%).",
            unspliced_ratio * 100,
            warn_threshold * 100,
        )
        logger.warning(
            "   This may indicate technical issues such as nuclear RNA enrichment or genomic DNA contamination."
        )

    return float(unspliced_ratio)


def _reliability_from_unspliced_fraction(
    f: float,
    *,
    low_floor: float = 0.02,
    low_ok: float = 0.10,
    high_ok: float = 0.45,
    high_ceil: float = 0.70,
) -> float:
    """Map the global unspliced fraction to a proxy-reliability scalar in [0, 1].

    U-shaped: the nascent proxy / gamma fit is more trustworthy in a normal
    unspliced band and degrades at both extremes — too LOW (little nascent
    signal) and too HIGH (possible nuclear/gDNA contamination and gamma mis-fit).
    Full reliability on ``[low_ok, high_ok]``; linear ramps to 0 at
    ``low_floor`` / ``high_ceil``.
    """
    if not (low_floor < low_ok <= high_ok < high_ceil):
        raise ValueError("require low_floor < low_ok <= high_ok < high_ceil")
    if not np.isfinite(f) or f <= low_floor or f >= high_ceil:
        return 0.0
    if low_ok <= f <= high_ok:
        return 1.0
    if f < low_ok:
        return (f - low_floor) / (low_ok - low_floor)
    return (high_ceil - f) / (high_ceil - high_ok)


def _unspliced_fraction_for_mask(S, U, mask: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return float("nan")
    sum_s = _safe_matrix_nansum(S[mask])
    sum_u = _safe_matrix_nansum(U[mask])
    tot = sum_s + sum_u
    if not np.isfinite(tot) or tot <= 0.0:
        return float("nan")
    return float(sum_u / tot)


def regime_diagnosis(
    adata,
    *,
    spliced_key: str = "spliced",
    unspliced_key: str = "unspliced",
    high_ok: float = 0.45,
    high_ceil: float = 0.70,
    low_ok: float = 0.10,
    groupby: str | None = None,
    target_group: str | None = None,
    reference_group: str | None = None,
    sample_col: str | None = None,
    group_diff_warn: float = 0.02,
    group_ratio_warn: float = 1.20,
    sample_range_warn: float = 0.05,
    sample_ratio_warn: float = 1.50,
) -> dict:
    """Pre-flight proxy-reliability diagnosis from global, group, and sample unspliced fractions.

    Returns a dataset-level verdict + a ``reliability`` scalar in [0, 1] suitable
    to pass to :func:`scatrans.tl.annotate_mechanism_class` (``reliability=``) so
    the per-gene mechanism confidence reflects data quality.

    When ``groupby`` + ``target_group`` + ``reference_group`` are supplied, also
    checks for **between-group unspliced fraction imbalance** (e.g. nuclear leakage,
    dissociation, or batch effects), which creates false mechanism calls under joint
    ``U+S`` normalization and motivates layer-specific size factors. When ``sample_col``
    is supplied, also checks **inter-sample unspliced fraction variation**.

    Returns
    -------
    dict with ``unspliced_fraction``, ``reliability``, ``regime``
    ("ok" / "low_unspliced" / "high_unspliced"), ``basis``, ``message``, plus
    group/sample imbalance diagnostics when ``groupby`` / ``sample_col`` are given.
    """
    from ._utils import _normalize_group_label

    if spliced_key not in adata.layers or unspliced_key not in adata.layers:
        raise ValueError(f"Layers '{spliced_key}' and/or '{unspliced_key}' not found in adata.")

    S = adata.layers[spliced_key]
    U = adata.layers[unspliced_key]
    obs = getattr(adata, "obs", None)

    contrast_mask: np.ndarray | None = None
    norm: np.ndarray | None = None
    t_norm: str | None = None
    r_norm: str | None = None
    if (
        obs is not None
        and groupby is not None
        and groupby in obs.columns
        and target_group is not None
        and reference_group is not None
    ):
        norm = obs[groupby].map(_normalize_group_label).to_numpy()
        t_norm = _normalize_group_label(target_group)
        r_norm = _normalize_group_label(reference_group)
        contrast_mask = (norm == t_norm) | (norm == r_norm)

    if contrast_mask is not None and np.any(contrast_mask):
        f = _unspliced_fraction_for_mask(S, U, contrast_mask)
        if not np.isfinite(f):
            f = 0.0
    else:
        f = unspliced_global(
            adata, spliced_key=spliced_key, unspliced_key=unspliced_key, warn_threshold=high_ok
        )

    frac_reliability = _reliability_from_unspliced_fraction(
        f, low_ok=low_ok, high_ok=high_ok, high_ceil=high_ceil
    )

    # Effective per-gene U/S count depth on the active cells:
    # fraction alone stays 1.0 even at 10% sequencing depth when power collapses.
    active_S = S[contrast_mask] if (contrast_mask is not None and np.any(contrast_mask)) else S
    active_U = U[contrast_mask] if (contrast_mask is not None and np.any(contrast_mask)) else U
    u_gene = np.nan_to_num(np.asarray(active_U.sum(axis=0), dtype=float).ravel())
    s_gene = np.nan_to_num(np.asarray(active_S.sum(axis=0), dtype=float).ravel())
    expr_s = s_gene >= 20.0
    if not np.any(expr_s):
        expr_s = (u_gene + s_gene) > 0.0
    median_u = float(np.median(u_gene[expr_s])) if np.any(expr_s) else 0.0
    median_s = float(np.median(s_gene[expr_s])) if np.any(expr_s) else 0.0
    n_passing_us = int(np.sum((u_gene >= 10.0) & (s_gene >= 20.0)))
    # Smooth count-depth reliability: 0 at median_u <= 1, linearly ramping to 1 at median_u >= 15
    count_reliability = float(np.clip((median_u - 1.0) / 14.0, 0.0, 1.0))
    reliability = float(frac_reliability * count_reliability)

    if f > high_ok:
        regime = "high_unspliced"
        msg = (
            f"unspliced fraction {f:.1%} is high (>= {high_ok:.0%}): possible nuclear/gDNA "
            "contamination -> gamma fit and the nascent proxy may be unreliable; "
            "mechanism annotations down-weighted."
        )
    elif f < low_ok:
        regime = "low_unspliced"
        msg = (
            f"unspliced fraction {f:.1%} is low (< {low_ok:.0%}): little nascent signal, "
            "the proxy is noise-dominated; mechanism annotations down-weighted."
        )
    else:
        regime = "ok"
        msg = f"unspliced fraction {f:.1%} is in the normal band; proxy not obviously corrupted."

    out: dict = {
        "unspliced_fraction": float(f),
        "reliability": float(reliability),
        "fraction_reliability": float(frac_reliability),
        "count_reliability": float(count_reliability),
        "median_gene_u_counts": float(median_u),
        "median_gene_s_counts": float(median_s),
        "n_genes_passing_us_min": n_passing_us,
        "regime": regime,
        "basis": "unspliced_fraction",
        "message": msg,
        "group_imbalance_warning": False,
        "sample_imbalance_warning": False,
    }

    if contrast_mask is not None and norm is not None:
        f_t = _unspliced_fraction_for_mask(S, U, norm == t_norm)
        f_r = _unspliced_fraction_for_mask(S, U, norm == r_norm)
        out["target_unspliced_fraction"] = f_t
        out["reference_unspliced_fraction"] = f_r
        if np.isfinite(f_t) and np.isfinite(f_r):
            diff = float(f_t - f_r)
            ratio = float(f_t / f_r) if f_r > 0 else float("inf")
            fold = max(ratio, 1.0 / ratio) if (ratio > 0 and np.isfinite(ratio)) else float("inf")
            imbalanced = (abs(diff) >= float(group_diff_warn)) or (fold >= float(group_ratio_warn))
            out["group_unspliced_diff"] = diff
            out["group_unspliced_ratio"] = ratio
            out["group_imbalance_warning"] = bool(imbalanced)
            if imbalanced:
                warn_msg = (
                    f"Between-group unspliced fraction imbalance detected: target={f_t:.1%} vs "
                    f"reference={f_r:.1%} (diff={diff:+.1%}, ratio={ratio:.2f}x). "
                    "Layer-specific size factors (default in log-contrast mode) remove this "
                    "technical offset; note that a true transcriptome-wide transcriptional shift "
                    "would also be absorbed."
                )
                logger.warning("regime_diagnosis: %s", warn_msg)
                out["group_imbalance_message"] = warn_msg

    if obs is not None and sample_col is not None and sample_col in obs.columns:
        samples = obs[sample_col].to_numpy()
        active_mask = (
            contrast_mask
            if (contrast_mask is not None and np.any(contrast_mask))
            else np.ones(len(samples), dtype=bool)
        )
        s_fracs: dict[str, float] = {}
        for s_val in np.unique(samples[active_mask & ~pd.isna(samples)]):
            sf = _unspliced_fraction_for_mask(S, U, active_mask & (samples == s_val))
            if np.isfinite(sf):
                s_fracs[str(s_val)] = sf
        if len(s_fracs) >= 2:
            vals = np.asarray(list(s_fracs.values()), dtype=float)
            s_min, s_max = float(np.min(vals)), float(np.max(vals))
            s_range = s_max - s_min
            s_ratio = (s_max / s_min) if s_min > 0 else float("inf")
            s_imbal = (s_range >= float(sample_range_warn)) or (s_ratio >= float(sample_ratio_warn))
            out["sample_unspliced_fractions"] = s_fracs
            out["sample_unspliced_min"] = s_min
            out["sample_unspliced_max"] = s_max
            out["sample_unspliced_range"] = float(s_range)
            out["sample_unspliced_ratio"] = float(s_ratio)
            out["sample_imbalance_warning"] = bool(s_imbal)
            if s_imbal:
                s_warn = (
                    f"Inter-sample unspliced fraction spread is large across {len(s_fracs)} "
                    f"samples: {s_min:.1%}–{s_max:.1%} (range={s_range:.1%}, ratio={s_ratio:.2f}x)."
                )
                logger.warning("regime_diagnosis: %s", s_warn)
                out["sample_imbalance_message"] = s_warn

    return out


__all__ = ["unspliced_global", "regime_diagnosis"]


def __dir__():
    return sorted(__all__)
