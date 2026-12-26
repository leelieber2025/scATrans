"""scatrans.tl.mechanism — transcription-vs-stabilization mechanism annotation.

Additive helpers for the "DE selects, proxy annotates" workflow (see
``run_default_pipeline(select_by="de")``). All operate on an ``active_score`` /
pipeline results table and never gate gene-list membership:

  * :func:`annotate_mechanism_class` — per-gene static mechanism label
    (transcription-driven / stabilization-driven / ambiguous) from the nascent
    residual. Per-gene labels are exploratory; pair with
    :func:`program_mechanism` / :func:`program_mechanism_induction_matched`.
  * :func:`threshold_sensitivity` — DE-selected list size and overlap versus a
    reference cut across padj / logFC grids.
  * :func:`program_mechanism` — threshold-free program-level inference: pool
    per-gene transcription support over each gene set and test against background
    (competitive Mann–Whitney + BH FDR).
  * :func:`program_mechanism_induction_matched` — induction-controlled program
    tests (OLS + nearest-logFC neighbors) that avoid the high-induction snapshot
    confound that misleads naive per-gene class enrichment.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .._utils import (
    LEGACY_VELOCITY_RESIDUAL_COL,
    UNSPLICED_EXCESS_RESIDUAL_COL,
    _normalize_group_label,
    _pseudobulk_with_layers,
)
from .bias import RESID_COL as ABNORM_RESID_COL

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

SUPPORT_COL = "transcription_support"
CLASS_COL = "mechanism_class"
CONF_COL = "mechanism_confidence"
INDUCTION_CONFOUND_COL = "induction_confounded"
CONTRAST_COL = "mechanism_contrast"
CONTRAST_SE_COL = "mechanism_contrast_se"
CONTRAST_DF_COL = "mechanism_contrast_df"

_PROGRAM_MECHANISM_COLUMNS = [
    "program",
    "n_genes",
    "mean_support",
    "bg_mean_support",
    "U",
    "p_value",
    "fdr",
    "significant",
    "direction",
]
_PROGRAM_INDUCTION_MATCHED_COLUMNS = [
    "program",
    "n_genes",
    "n_universe",
    "mean_support",
    "mean_logfc",
    "direction",
    "preferred_p",
    "fdr",
    "significant",
]
_MAPPING_RATE_WARN = 0.2


def _warn_gene_set_mapping(
    results_index: pd.Index,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    context: str,
) -> None:
    """Warn when gene-set symbols barely overlap the results index."""
    query = [str(g).strip() for genes in gene_sets.values() for g in genes if str(g).strip()]
    if not query:
        return
    ref = {str(g) for g in results_index}
    n_mapped = sum(1 for g in query if g in ref)
    rate = n_mapped / float(len(query))
    if rate >= _MAPPING_RATE_WARN:
        return
    warnings.warn(
        f"Low mapping rate ({rate:.1%}) in {context} "
        f"({n_mapped}/{len(query)} gene-set members found in the results index). "
        f"Gene-set examples: {query[:5]}; results index examples: "
        f"{list(map(str, results_index[:5]))}. "
        "Check gene identifiers and symbol case.",
        UserWarning,
        stacklevel=3,
    )


# Minimum number of induced genes needed to estimate the |logFC| percentile the
# induction-confound flag depends on; below this the flag is skipped (tiny tables,
# e.g. unit fixtures, are left untouched).
_MIN_INDUCED_FOR_FLAG = 50

# Below this reliability, hard per-gene mechanism labels are suppressed by default
# (regime high/low unspliced → proxy untrustworthy; confidence already ~0).
_DEFAULT_MIN_RELIABILITY_FOR_HARD_LABELS = 0.05

# Named parameter bundles for :func:`annotate_mechanism_class`.
# ``high_precision`` sets ``class_threshold=1.0`` (default is 0.5), which
# reduces transcription-driven false positives at the cost of recall.
# An explicit ``class_threshold`` argument overrides the preset.
_PRESETS: dict[str, dict[str, Any]] = {
    "high_precision": {"class_threshold": 1.0},
}

# Preference order for the residual used as the transcription-support signal:
# bias-corrected (demotes MALAT1/long-gene artifacts) > raw > legacy.
_RESID_PREFERENCE = (ABNORM_RESID_COL, UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL)


def _pick_residual_col(df: pd.DataFrame, residual_col: str | None) -> str:
    if residual_col is not None:
        if residual_col not in df.columns:
            raise KeyError(f"residual_col={residual_col!r} not in results columns")
        return residual_col
    for c in _RESID_PREFERENCE:
        if c in df.columns:
            return c
    raise KeyError(
        "no unspliced-excess residual column found; expected one of "
        f"{_RESID_PREFERENCE}. Run active_score (optionally bias_method=...)."
    )


def _robust_z(x: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Median/MAD standardization (robust to the heavy residual tails).

    ``reference`` marks the genes with an actual residual. Genes below the count
    threshold carry a placeholder residual of 0; including them pulls the MAD toward
    zero, so every other gene's support grew with the number of unexpressed genes in
    the matrix. They are excluded from the scale and get no support value (NaN).
    """
    x = np.asarray(x, dtype=float)
    use = np.ones(len(x), dtype=bool) if reference is None else np.asarray(reference, dtype=bool)
    ref = x[use & np.isfinite(x)]
    if ref.size == 0:
        return np.full(len(x), np.nan)
    med = np.median(ref)
    mad = np.median(np.abs(ref - med))
    scale = 1.4826 * mad if mad > 0 else (np.std(ref) + 1e-9)
    return np.where(use, (x - med) / scale, np.nan)


def _expressed_mask(df: pd.DataFrame) -> np.ndarray | None:
    """Genes that passed the count threshold, or None when the table does not say."""
    if "valid_expr" not in df.columns:
        return None
    mask = df["valid_expr"].map(lambda v: bool(v) if pd.notna(v) else False).to_numpy(bool)
    return mask if mask.any() else None


def _identifiability_assessment(post_stimulation_hours: float | None) -> dict[str, Any]:
    """Assess single-snapshot pulse-attenuation identifiability from post-stimulation time.

    Under a 2-compartment RNA ODE (dU/dt = alpha(t) - beta*U, dS/dt = beta*U - gamma*S),
    sustained transcriptional induction always satisfies phi = dU/dS >= 1 for all t > 0
    and is never misclassified as stabilization. The true single-snapshot confound is an
    attenuated transcriptional pulse that turned off before sampling while stable spliced
    mRNA remained elevated (phi -> 0).
    """
    if post_stimulation_hours is None:
        return {
            "post_stimulation_hours": None,
            "window": "unspecified",
            "pulse_attenuation_risk": "unknown",
            "sustained_induction_confounded": False,
            "note": (
                "Single-snapshot U/S contrasts cannot distinguish sustained stabilization "
                "from an attenuated transcriptional pulse that shut off prior to sampling "
                "(sustained induction always has phi >= 1). Provide post_stimulation_hours "
                "or multi-timepoint data to assess pulse-attenuation risk."
            ),
        }
    h = float(post_stimulation_hours)
    if not np.isfinite(h) or h < 0.0:
        raise ValueError("post_stimulation_hours must be a finite non-negative number or None")
    if h < 1.0:
        window = "early (<1h)"
        risk = "low"
        note = (
            f"Sampling at {h:.2g}h post-stimulation is in the early window: pulse attenuation "
            "is unlikely for most transcripts."
        )
    elif h <= 2.0:
        window = "intermediate (1-2h)"
        risk = "moderate"
        note = (
            f"Sampling at {h:.2g}h post-stimulation is in the intermediate window: rapid "
            "immediate-early transcriptional pulses may begin attenuating (phi -> 0)."
        )
    else:
        window = "late (>2h)"
        risk = "high"
        note = (
            f"Sampling at {h:.2g}h post-stimulation is in the late single-snapshot window: "
            "transcriptional pulses that shut off earlier are indistinguishable from "
            "stabilization (phi ~ 0). Confirm with multi-timepoint data or metabolic labeling."
        )
    return {
        "post_stimulation_hours": h,
        "window": window,
        "pulse_attenuation_risk": risk,
        "sustained_induction_confounded": False,
        "note": note,
    }


def annotate_mechanism_class(
    results: pd.DataFrame,
    *,
    residual_col: str | None = None,
    logfc_col: str = "logFC",
    class_threshold: float | None = None,
    preset: str | None = None,
    se_col: str | None = "unspliced_excess_se",
    uncertainty_z_threshold: float | None = 1.96,
    classify_downregulated: bool = True,
    post_stimulation_hours: float | None = None,
    reliability: float = 1.0,
    suppress_hard_labels_when_unreliable: bool = True,
    min_reliability_for_hard_labels: float = _DEFAULT_MIN_RELIABILITY_FOR_HARD_LABELS,
    flag_induction_confound: bool | None = None,
    induction_confound_quantile: float = 0.90,
    induction_confound_penalty: str = "graded",
    induction_logfc_floor: float = 1.0,
    padj_col: str = "p_adj",
    induction_padj_cutoff: float = 0.05,
    inplace: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add a STATIC transcription-vs-stabilization mechanism label per gene.

    Annotation only — does NOT change gene-list membership. On the log-contrast
    path (default), ``transcription_support`` is the signed log2 contrast
    ``sign(logFC) * (dU - 0.5*dS) / log(2)`` (scale-free effect size) and genes
    are gated by a Student-t / limma moderated-t test:

    - ``transcription-driven``   : significant positive contrast (``phi`` closer to 1)
    - ``stabilization-driven``   : significant negative contrast for up-regulated genes
      (a **post-transcriptional** signal encompassing mRNA stability, splicing/intron-
      retention release, and nuclear export; literal stabilization requires orthogonal
      decay or metabolic-labeling evidence)
    - ``destabilization-driven`` : significant negative contrast for down-regulated genes
      (post-transcriptional destabilization / accelerated decay)
    - ``ambiguous``              : within sampling uncertainty or intermediate mixed regime
    - ``unclassified_down``      : down-regulated gene when ``classify_downregulated=False``
      or legacy residual mode is used
    - ``unknown``                : missing contrast or gene failing U/S count minimums
      (``valid_expr=False``)

    Per-gene labels are exploratory. The ``"high_precision"`` preset raises the
    class threshold and lowers the transcription-driven false-positive rate.
    Prefer program-level tests (:func:`program_mechanism` /
    :func:`program_mechanism_induction_matched`) for claims.

    When ``reliability`` is below ``min_reliability_for_hard_labels`` (default
    0.05; typical of snRNA-seq or libraries with an extreme unspliced fraction),
    transcription-driven and stabilization-driven labels are reassigned to
    ``ambiguous``. Support values are unchanged.

    Parameters
    ----------
    results
        ``active_score`` / ``run_default_pipeline`` table (needs a residual column;
        bias-corrected ``unspliced_excess_residual_abnorm`` is preferred when present).
    residual_col
        Override the residual column; default auto-picks the best available.
    logfc_col
        Direction column. If absent, all genes are treated as up-regulated.
    class_threshold
        Support magnitude (robust-z units) separating a class call from ambiguous.
        Defaults to the ``preset`` value, or ``0.5`` when no preset is given.
        An explicit value always wins over the preset.
    preset
        Named parameter bundle. ``"high_precision"`` sets ``class_threshold=1.0``.
        An explicit ``class_threshold`` overrides the preset.
    reliability
        Dataset-level proxy reliability in [0, 1] (e.g. from the regime diagnosis);
        scales ``mechanism_confidence`` so steady-state runs report low confidence.
    suppress_hard_labels_when_unreliable
        When True (default), if ``reliability < min_reliability_for_hard_labels``,
        rewrite per-gene ``transcription-driven`` / ``stabilization-driven`` labels
        to ``ambiguous`` (support and continuous confidence still computed; down /
        unknown unchanged). Set False to keep hard labels at extreme regimes.
    min_reliability_for_hard_labels
        Reliability floor for hard labels when suppression is enabled (default 0.05).
    flag_induction_confound
        If True, mark high-induction stabilization calls and reduce their
        ``mechanism_confidence``. At a single snapshot, strong induction can
        make the residual more negative as mature mRNA accumulates, so the
        same pattern appears for both false stabilization (for example
        interferon-stimulated genes) and genuine high-induction stabilization
        (for example ARE-containing transcripts). The flag does not relabel
        genes and does not use the nascent detection score. Program-level
        tests that use ``transcription_support`` are unchanged. Requires
        ``logfc_col`` and at least 50 induced genes; otherwise it is skipped.
        ``induction_confounded=True`` is a reliability warning, not a
        corrected class. Defaults to True, which lowers
        ``mechanism_confidence`` for flagged genes relative to earlier
        releases. Set False to keep the previous confidence values.
    induction_confound_quantile
        A stabilization call is flagged when its ``|logFC|`` is at/above this quantile
        **within the induced genes** (``|logFC| >= induction_logfc_floor``). Default
        ``0.90`` (the top-decile of induction magnitude).
    induction_confound_penalty
        Confidence-discount shape for flagged stabilization calls. ``"graded"``
        (default): ``1 - 0.7 * clip((pct - q)/(0.99 - q), 0, 1)`` for genes in the
        flagged zone (1.0 at the quantile down to a 0.3 floor at the 99th percentile),
        leaving lower-induction stabilization calls untouched. ``"smooth"``: a
        thresholdless quadratic ramp ``1 - 0.7 * clip((pct - 0.5)/0.5, 0, 1)**2``
        applied across all induced stabilization calls (mid-induction calls are
        discounted mildly, extreme ones strongly). Note: under ``"smooth"`` a
        mid-induction gene can have discounted confidence while ``induction_confounded``
        is ``False`` — the boolean always marks the top-decile high-risk zone
        (``induction_confound_quantile``), whereas the smooth penalty starts below it.
        The penalty constants (0.7 weight, 0.3 floor, quantile 0.90) are heuristic
        defaults chosen from a threshold/shape sweep on GSE226488 + Kang, not a
        calibrated model; tune them for a specific dataset if needed.
    induction_logfc_floor
        ``|logFC|`` bar defining the "induced" reference population for the percentile
        (default ``1.0``, the standard effect-size gate). Prevents weakly-changed genes
        from setting the induction scale.
    inplace
        Modify and return the input frame instead of a copy.

    Returns
    -------
    (results, diagnostics)
    """
    preset_cfg: dict[str, Any] = {}
    if preset is not None:
        if preset not in _PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(_PRESETS)} or None")
        preset_cfg = _PRESETS[preset]
    if class_threshold is None:
        class_threshold = preset_cfg.get("class_threshold", 0.5)

    if class_threshold < 0:
        raise ValueError("class_threshold must be >= 0")
    if uncertainty_z_threshold is not None and uncertainty_z_threshold < 0:
        raise ValueError("uncertainty_z_threshold must be >= 0 or None")
    if not 0.0 <= reliability <= 1.0:
        raise ValueError("reliability must be in [0, 1]")
    if not 0.0 <= min_reliability_for_hard_labels <= 1.0:
        raise ValueError("min_reliability_for_hard_labels must be in [0, 1]")
    if induction_confound_penalty not in ("graded", "smooth"):
        raise ValueError("induction_confound_penalty must be 'graded' or 'smooth'")
    if not 0.0 < induction_confound_quantile < 1.0:
        raise ValueError("induction_confound_quantile must be in (0, 1)")

    identifiability = _identifiability_assessment(post_stimulation_hours)
    df = results if inplace else results.copy()
    expressed = _expressed_mask(df)

    # Use the log-scale mechanism contrast (dU - midpoint*dS) with Student-t / moderated-t
    # gating whenever available and no explicit residual_col override was requested.
    use_log_contrast = (
        residual_col is None and CONTRAST_COL in df.columns and CONTRAST_SE_COL in df.columns
    )

    if flag_induction_confound is None:
        # In the new log-contrast path, |logFC| top-10% does not capture pulse attenuation
        # (sustained induction has phi >= 1); default off while preserving legacy default True.
        flag_induction_confound_eff = not use_log_contrast
    else:
        flag_induction_confound_eff = bool(flag_induction_confound)

    # Direction (up / down) from logFC (preferred) or delta_s.
    if logfc_col in df.columns:
        lfc = pd.to_numeric(df[logfc_col], errors="coerce").to_numpy(float)
        up = np.isfinite(lfc) & (lfc > 0)
        down = np.isfinite(lfc) & (lfc < 0)
    elif use_log_contrast and "delta_s" in df.columns:
        lfc = pd.to_numeric(df["delta_s"], errors="coerce").to_numpy(float) / np.log(2.0)
        up = np.isfinite(lfc) & (lfc > 0)
        down = np.isfinite(lfc) & (lfc < 0)
    else:
        lfc = np.ones(len(df), dtype=float)
        up = np.ones(len(df), bool)
        down = np.zeros(len(df), bool)

    n_demoted_by_uncertainty = 0
    uncertainty_gate_skipped_reason: str | None = None
    uncertainty_conf_scale: np.ndarray | None = None
    effective_t_crit: float | None = None
    effective_df: float | None = None

    if use_log_contrast:
        rc = CONTRAST_COL
        contrast = pd.to_numeric(df[CONTRAST_COL], errors="coerce").to_numpy(float)
        se_c = pd.to_numeric(df[CONTRAST_SE_COL], errors="coerce").to_numpy(float)
        dir_sign = np.where(up, 1.0, np.where(down, -1.0, np.nan))
        signed_contrast = dir_sign * contrast
        # Continuous support in log2 units (>0 transcription-driven, <0 stability-driven)
        support = signed_contrast / np.log(2.0)
        if expressed is not None:
            support = np.where(expressed, support, np.nan)
        df[SUPPORT_COL] = support

        # Convert nominal z-threshold to Student-t critical value at effective df
        if CONTRAST_DF_COL in df.columns:
            df_vals = pd.to_numeric(df[CONTRAST_DF_COL], errors="coerce").to_numpy(float)
            fin_df = df_vals[np.isfinite(df_vals) & (df_vals > 0)]
            if fin_df.size:
                effective_df = float(np.median(fin_df))
            elif np.any(np.isinf(df_vals)):
                effective_df = float("inf")

        if uncertainty_z_threshold is not None and uncertainty_z_threshold > 0:
            z_eff = float(uncertainty_z_threshold)
            if preset == "high_precision" and uncertainty_z_threshold == 1.96:
                z_eff = 2.5758293035489004  # two-sided alpha = 0.01
            alpha_equiv = float(2.0 * stats.norm.sf(z_eff))
            if effective_df is not None and np.isfinite(effective_df) and effective_df > 0:
                effective_t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha_equiv, df=effective_df))
            else:
                effective_t_crit = z_eff
        else:
            effective_t_crit = 0.0

        finite = np.isfinite(support)
        se_valid = np.isfinite(se_c) & (se_c > 0) & finite
        t_stat = np.full(len(df), np.nan, dtype=float)
        t_stat[se_valid] = signed_contrast[se_valid] / se_c[se_valid]

        label = np.full(len(df), "unknown", dtype=object)
        active_dir = finite & (up | down) if classify_downregulated else (finite & up)
        if not classify_downregulated:
            label[finite & down] = "unclassified_down"
        label[active_dir] = "ambiguous"

        sig_txn = active_dir & se_valid & (t_stat > effective_t_crit)
        sig_stab = active_dir & se_valid & (t_stat < -effective_t_crit)
        label[sig_txn] = "transcription-driven"
        label[sig_stab & up] = "stabilization-driven"
        label[sig_stab & down] = "destabilization-driven"

        classified_mask = active_dir
        # Calibrated confidence from two-sided Student-t p-values & BH-FDR across classified genes
        p_t = np.full(len(df), np.nan, dtype=float)
        if np.any(se_valid):
            if effective_df is not None and np.isfinite(effective_df) and effective_df > 0:
                p_t[se_valid] = 2.0 * stats.t.sf(np.abs(t_stat[se_valid]), df=effective_df)
            else:
                p_t[se_valid] = 2.0 * stats.norm.sf(np.abs(t_stat[se_valid]))
        fdr_t = np.full(len(df), np.nan, dtype=float)
        p_fin_mask = classified_mask & np.isfinite(p_t)
        if np.any(p_fin_mask):
            pf = p_t[p_fin_mask]
            order = np.argsort(pf)
            ranked = pf[order]
            m = len(pf)
            fdr_sorted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
            fdr_vals = np.empty(m, dtype=float)
            fdr_vals[order] = np.clip(fdr_sorted, 0.0, 1.0)
            fdr_t[p_fin_mask] = fdr_vals
        df["mechanism_contrast_fdr"] = fdr_t
        conf = np.zeros(len(df), dtype=float)
        conf[p_fin_mask] = np.clip(1.0 - fdr_t[p_fin_mask], 0.0, 1.0) * reliability
        conf[~classified_mask] = np.nan
    else:
        rc = _pick_residual_col(results, residual_col)
        resid = pd.to_numeric(df[rc], errors="coerce").to_numpy(float)
        support = _robust_z(resid, expressed)
        df[SUPPORT_COL] = support

        finite = np.isfinite(support)
        label = np.full(len(df), "unknown", dtype=object)
        label[finite & down] = "unclassified_down"
        up_ok = finite & up
        classified_mask = up_ok
        label[up_ok & (support >= class_threshold)] = "transcription-driven"
        label[up_ok & (support <= -class_threshold)] = "stabilization-driven"
        label[up_ok & (np.abs(support) < class_threshold)] = "ambiguous"

        if (
            uncertainty_z_threshold is not None
            and uncertainty_z_threshold > 0
            and se_col is not None
            and se_col in df.columns
        ):
            raw_resid_for_se: np.ndarray | None = None
            if rc in (UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL):
                raw_resid_for_se = resid
            elif UNSPLICED_EXCESS_RESIDUAL_COL in df.columns:
                raw_resid_for_se = pd.to_numeric(
                    df[UNSPLICED_EXCESS_RESIDUAL_COL], errors="coerce"
                ).to_numpy(float)
            elif LEGACY_VELOCITY_RESIDUAL_COL in df.columns:
                raw_resid_for_se = pd.to_numeric(
                    df[LEGACY_VELOCITY_RESIDUAL_COL], errors="coerce"
                ).to_numpy(float)
            else:
                uncertainty_gate_skipped_reason = "residual_unit_mismatch"
                logger.warning(
                    "annotate_mechanism_class: skipping uncertainty gate because residual_col=%r "
                    "is not in the same units as %r and no raw residual column is present.",
                    rc,
                    se_col,
                )

            if raw_resid_for_se is not None:
                se = pd.to_numeric(df[se_col], errors="coerce").to_numpy(float)
                se_valid = np.isfinite(se) & (se > 0) & np.isfinite(raw_resid_for_se)
                z_unc = np.full(len(df), np.nan, dtype=float)
                z_unc[se_valid] = (
                    np.sign(support[se_valid]) * raw_resid_for_se[se_valid] / se[se_valid]
                )
                hard_mask = (label == "transcription-driven") | (label == "stabilization-driven")
                demote = hard_mask & (~se_valid | (z_unc < uncertainty_z_threshold))
                n_demoted_by_uncertainty = int(demote.sum())
                if n_demoted_by_uncertainty > 0:
                    label[demote] = "ambiguous"
                uncertainty_conf_scale = np.zeros(len(df), dtype=float)
                uncertainty_conf_scale[se_valid] = np.clip(
                    z_unc[se_valid] / float(uncertainty_z_threshold), 0.0, 1.0
                )

        conf = np.clip(np.abs(support) / (class_threshold + 1.0), 0.0, 1.0) * reliability
        if uncertainty_conf_scale is not None:
            conf = conf * uncertainty_conf_scale
        conf[~classified_mask] = np.nan

    # Low reliability: do not assign hard mechanism labels.
    n_hard_suppressed = 0
    hard_suppressed = bool(
        suppress_hard_labels_when_unreliable and reliability < min_reliability_for_hard_labels
    )
    if hard_suppressed:
        hard = np.isin(
            label, ("transcription-driven", "stabilization-driven", "destabilization-driven")
        )
        n_hard_suppressed = int(hard.sum())
        label[hard] = "ambiguous"
        logger.info(
            "mechanism: reliability=%.3f < %.3f — suppressed %d hard per-gene "
            "labels to ambiguous (support unchanged; set "
            "suppress_hard_labels_when_unreliable=False to keep hard labels).",
            reliability,
            min_reliability_for_hard_labels,
            n_hard_suppressed,
        )

    df[CLASS_COL] = label

    # Legacy induction-confound flag (opt-in for log-contrast mode; kept for backward compat).
    confounded = np.zeros(len(df), bool)
    n_confounded = 0
    if flag_induction_confound_eff and logfc_col in df.columns:
        absfc = np.abs(lfc)
        is_stab = label == "stabilization-driven"
        up_ok_flag = np.isfinite(support) & up
        ref = up_ok_flag & np.isfinite(absfc) & (absfc >= induction_logfc_floor)
        if padj_col in df.columns:
            padj = pd.to_numeric(df[padj_col], errors="coerce").to_numpy(float)
            ref = ref & np.isfinite(padj) & (padj < induction_padj_cutoff)
        if int(ref.sum()) >= _MIN_INDUCED_FOR_FLAG:
            ref_vals = np.sort(absfc[ref])
            pct = np.full(len(df), np.nan)
            fin = np.isfinite(absfc)
            pct[fin] = np.searchsorted(ref_vals, absfc[fin], side="right") / len(ref_vals)
            q = induction_confound_quantile
            in_zone = is_stab & np.isfinite(pct) & (pct >= q)
            confounded = in_zone
            if induction_confound_penalty == "graded":
                if q >= 0.99:
                    r = np.where(in_zone, 1.0, 0.0)
                else:
                    r = np.clip((pct - q) / (0.99 - q), 0.0, 1.0)
                pen = np.where(in_zone, 1.0 - 0.7 * r, 1.0)
            else:
                ramp = np.clip((pct - 0.5) / 0.5, 0.0, 1.0)
                pen = np.where(is_stab & np.isfinite(pct), 1.0 - 0.7 * ramp**2, 1.0)
            pen = np.where(np.isfinite(pen), pen, 1.0)
            conf = conf * pen
            n_confounded = int(confounded.sum())
    df[INDUCTION_CONFOUND_COL] = confounded
    df[CONF_COL] = conf

    counts = pd.Series(label).value_counts().to_dict()
    diagnostics = {
        "mode": "log_contrast" if use_log_contrast else "legacy_residual",
        "residual_col": rc,
        "class_threshold": class_threshold,
        "uncertainty_z_threshold": uncertainty_z_threshold,
        "effective_t_critical": effective_t_crit,
        "effective_df": effective_df,
        "classify_downregulated": bool(classify_downregulated),
        "n_demoted_by_uncertainty": n_demoted_by_uncertainty,
        "uncertainty_gate_skipped_reason": uncertainty_gate_skipped_reason,
        "preset": preset,
        "reliability": reliability,
        "suppress_hard_labels_when_unreliable": bool(suppress_hard_labels_when_unreliable),
        "min_reliability_for_hard_labels": float(min_reliability_for_hard_labels),
        "hard_labels_suppressed": hard_suppressed,
        "n_hard_labels_suppressed": n_hard_suppressed,
        "class_counts": counts,
        "n_classified": int(classified_mask.sum()),
        "flag_induction_confound": bool(flag_induction_confound_eff),
        "induction_confound_penalty": induction_confound_penalty,
        "induction_confound_quantile": induction_confound_quantile,
        "n_induction_confounded": n_confounded,
        "identifiability": identifiability,
    }
    logger.info(
        "mechanism annotation (support=%s, thr=%.2f, preset=%s, reliability=%.2f): %s",
        rc,
        class_threshold,
        preset,
        reliability,
        counts,
    )
    return df, diagnostics


def threshold_sensitivity(
    results: pd.DataFrame,
    *,
    padj_grid: Sequence[float] = (0.01, 0.05, 0.1),
    logfc_grid: Sequence[float] = (0.58, 1.0, 1.5),
    direction: str = "up",
    reference: tuple[float, float] = (0.05, 1.0),
) -> pd.DataFrame:
    """Tabulate DE-selected list size vs (padj, logFC) cutoffs.

    Re-runs the DE selection (``filter_active_genes(select_by="de")``) over the
    grid and reports, for each cell, the number selected and the Jaccard overlap
    with the ``reference`` (padj, logFC) cut — so a report can show robustness to
    the threshold instead of defending one number.

    Returns a long DataFrame: columns ``padj_cutoff``, ``logfc_cutoff``,
    ``n_selected``, ``jaccard_vs_reference``, ``is_reference``.
    """
    from .filter import filter_active_genes  # local import: avoid import cycle

    def _select(padj: float, logfc: float) -> pd.Index:
        sub = filter_active_genes(
            results,
            select_by="de",
            padj_cutoff=padj,
            logfc_cutoff=logfc,
            logfc_direction=direction,
        )
        return sub.index

    ref_padj, ref_logfc = reference
    ref_idx = _select(ref_padj, ref_logfc)
    rows = []
    for padj in padj_grid:
        for logfc in logfc_grid:
            idx = _select(padj, logfc)
            inter = len(idx.intersection(ref_idx))
            union = len(idx.union(ref_idx))
            rows.append(
                {
                    "padj_cutoff": padj,
                    "logfc_cutoff": logfc,
                    "n_selected": int(len(idx)),
                    "jaccard_vs_reference": (inter / union) if union else 1.0,
                    "is_reference": bool(
                        np.isclose(padj, ref_padj) and np.isclose(logfc, ref_logfc)
                    ),
                }
            )
    return pd.DataFrame(rows)


def _estimate_inter_gene_cor(
    adata: Any,
    genes: Sequence[str],
    *,
    groupby: str | None = None,
    target_group: str | None = None,
    reference_group: str | None = None,
    sample_col: str | None = None,
    midpoint: float = 0.5,
) -> float:
    """Estimate average pairwise inter-gene correlation (CAMERA, Wu & Smyth 2012) in O(n*m).

    Uses within-group residualized per-observation ``log(U + 0.5) - midpoint * log(S + 0.5)``
    (aggregated to pseudobulk when ``sample_col`` has >= 4 samples). For column-standardized
    residuals ``Z`` (mean 0, unit variance across ``n`` observations):

        rho_bar = (Var(sum_g Z_g) - m) / (m * (m - 1))

    which equals the exact mean of all m*(m-1)/2 pairwise Pearson correlations.
    """
    from scipy import sparse

    var_names = pd.Index(adata.var_names)
    idx = var_names.get_indexer([str(g) for g in genes])
    idx = idx[idx >= 0]
    if idx.size < 2:
        return 0.0

    # Restrict to contrast groups when provided
    obs_mask = np.ones(adata.n_obs, dtype=bool)
    group_arr: np.ndarray | None = None
    if groupby is not None and groupby in adata.obs.columns:
        norm = adata.obs[groupby].map(_normalize_group_label).to_numpy()
        if target_group is not None and reference_group is not None:
            t_norm = _normalize_group_label(target_group)
            r_norm = _normalize_group_label(reference_group)
            obs_mask = (norm == t_norm) | (norm == r_norm)
            group_arr = norm[obs_mask]
        else:
            group_arr = norm

    if int(np.sum(obs_mask)) < 4:
        return 0.0

    # Compute full-library depth totals BEFORE subsetting to program genes so we remove
    # sequencing-depth variation without dividing out the program's own co-regulation.
    sub_obs = adata[obs_mask]
    full_u_totals: np.ndarray | None = None
    full_s_totals: np.ndarray | None = None

    if (
        sample_col is not None
        and sample_col in sub_obs.obs.columns
        and groupby is not None
        and groupby in sub_obs.obs.columns
    ):
        try:
            pb_full = _pseudobulk_with_layers(
                sub_obs,
                sample_col=sample_col,
                groupby=groupby,
                layers=[ly for ly in ("spliced", "unspliced") if ly in sub_obs.layers],
                min_cells=1,
                min_counts=1,
            )
            if pb_full.n_obs >= 4:
                if "unspliced" in pb_full.layers and "spliced" in pb_full.layers:
                    full_u_totals = np.asarray(
                        pb_full.layers["unspliced"].sum(axis=1), dtype=float
                    ).ravel()
                    full_s_totals = np.asarray(
                        pb_full.layers["spliced"].sum(axis=1), dtype=float
                    ).ravel()
                sub = pb_full[:, idx]
                group_arr = pb_full.obs[groupby].map(_normalize_group_label).to_numpy()
            else:
                if "unspliced" in sub_obs.layers and "spliced" in sub_obs.layers:
                    full_u_totals = np.asarray(
                        sub_obs.layers["unspliced"].sum(axis=1), dtype=float
                    ).ravel()
                    full_s_totals = np.asarray(
                        sub_obs.layers["spliced"].sum(axis=1), dtype=float
                    ).ravel()
                sub = sub_obs[:, idx]
        except Exception:
            if "unspliced" in sub_obs.layers and "spliced" in sub_obs.layers:
                full_u_totals = np.asarray(
                    sub_obs.layers["unspliced"].sum(axis=1), dtype=float
                ).ravel()
                full_s_totals = np.asarray(
                    sub_obs.layers["spliced"].sum(axis=1), dtype=float
                ).ravel()
            sub = sub_obs[:, idx]
    else:
        if "unspliced" in sub_obs.layers and "spliced" in sub_obs.layers:
            full_u_totals = np.asarray(sub_obs.layers["unspliced"].sum(axis=1), dtype=float).ravel()
            full_s_totals = np.asarray(sub_obs.layers["spliced"].sum(axis=1), dtype=float).ravel()
        sub = sub_obs[:, idx]

    if "unspliced" in sub.layers and "spliced" in sub.layers:
        U = sub.layers["unspliced"]
        S = sub.layers["spliced"]
        U_arr = np.asarray(U.toarray() if sparse.issparse(U) else U, dtype=float)
        S_arr = np.asarray(S.toarray() if sparse.issparse(S) else S, dtype=float)
        if full_u_totals is not None and np.any(full_u_totals > 0):
            u_fac = np.where(
                full_u_totals > 0,
                float(np.median(full_u_totals[full_u_totals > 0]))
                / np.maximum(full_u_totals, 1e-12),
                1.0,
            )
            U_arr = U_arr * u_fac[:, None]
        if full_s_totals is not None and np.any(full_s_totals > 0):
            s_fac = np.where(
                full_s_totals > 0,
                float(np.median(full_s_totals[full_s_totals > 0]))
                / np.maximum(full_s_totals, 1e-12),
                1.0,
            )
            S_arr = S_arr * s_fac[:, None]
        X = np.log(np.maximum(U_arr, 0.0) + 0.5) - float(midpoint) * np.log(
            np.maximum(S_arr, 0.0) + 0.5
        )
    else:
        M = sub.X
        X = np.asarray(M.toarray() if sparse.issparse(M) else M, dtype=float)

    n_obs = X.shape[0]
    if n_obs < 4:
        return 0.0

    # Residualize group means so condition differences do not inflate within-group correlation
    if group_arr is not None and len(group_arr) == n_obs:
        X = X.copy()
        for g_val in pd.unique(group_arr):
            gm = group_arr == g_val
            if int(np.sum(gm)) > 0:
                X[gm] -= np.nanmean(X[gm], axis=0, keepdims=True)
        n_groups = len(pd.unique(group_arr))
        df_eff = max(n_obs - n_groups, 1)
    else:
        X = X - np.nanmean(X, axis=0, keepdims=True)
        df_eff = max(n_obs - 1, 1)

    X = np.nan_to_num(X, nan=0.0)
    sd = np.sqrt(np.sum(X * X, axis=0) / df_eff)
    good = np.isfinite(sd) & (sd > 1e-12)
    m = int(np.sum(good))
    if m < 2:
        return 0.0
    Z = X[:, good] / sd[good]
    row_sum = Z.sum(axis=1)
    var_sum = float(np.sum(row_sum * row_sum) / df_eff)
    rho_bar = (var_sum - m) / (m * (m - 1.0))
    return float(np.clip(rho_bar, -1.0 / max(m - 1, 1), 1.0))


def program_mechanism(
    results: pd.DataFrame,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    support_col: str | None = None,
    residual_col: str | None = None,
    min_genes: int = 5,
    restrict_index: Sequence[str] | None = None,
    alpha: float = 0.05,
    exclude_other_programs: bool = True,
    adata: Any | None = None,
    groupby: str | None = None,
    target_group: str | None = None,
    reference_group: str | None = None,
    sample_col: str | None = None,
    inter_gene_cor: float | None = None,
) -> pd.DataFrame:
    """THRESHOLD-FREE program-level transcription-vs-stabilization inference.

    For each gene set, pool the per-gene ``transcription_support`` and test it
    against the background (all other tested genes) with a competitive
    Mann–Whitney U. No per-gene hard cutoff — program-level pooling is preferred
    over single-gene mechanism claims.

    .. warning::
       Use gene sets that share a mechanism and are not confounded with gene
       length. The unspliced-excess support is correlated with gene length, and
       functional libraries such as KEGG and GO vary widely in length
       composition, so a naive pathway screen can rank sets by length rather
       than mechanism. Prefer curated mechanism sets (for example ARE-containing
       transcripts) or a length-matched background. Treat KEGG or GO
       ``program_mechanism`` output as descriptive. The competitive test is
       underpowered for mixed or weakly coherent sets.

    Parameters
    ----------
    results
        Results table. If it lacks ``transcription_support`` it is computed on the
        fly from the residual column (robust-z), same as
        :func:`annotate_mechanism_class`.
    gene_sets
        Mapping ``{program_name: [gene, ...]}`` (genes matched against
        ``results.index``).
    support_col
        Column holding the per-gene transcription support (default: auto).
    residual_col
        Residual column used to derive support when ``support_col`` is absent.
    min_genes
        Skip programs with fewer than this many tested genes.
    restrict_index
        Optional subset of genes (e.g. up-regulated / DE-tested) to use as the
        analysis universe for both foreground and background.
    alpha
        FDR level flagged in the ``significant`` column (BH across programs).
    exclude_other_programs
        When True (default), each program is compared against a "generic"
        background = tested genes in NONE of the provided gene sets. This avoids a
        strong program inflating another's background (which can make a null
        program read "stabilization-driven"). Set False for the plain competitive
        background (all tested genes outside the current set).

    Returns
    -------
    DataFrame per program: ``n_genes``, ``mean_support``, ``bg_mean_support``,
    ``direction`` (transcription-driven / stabilization-driven / ns), ``U``,
    ``p_value``, ``fdr``, ``significant``. Sorted by ``p_value``.
    """
    df = results
    _warn_gene_set_mapping(df.index, gene_sets, context="program_mechanism")
    has_du_ds = ("delta_u" in df.columns) and ("delta_s" in df.columns)
    du_ser = pd.to_numeric(df["delta_u"], errors="coerce") if has_du_ds else None
    ds_ser = pd.to_numeric(df["delta_s"], errors="coerce") if has_du_ds else None
    lfc_ser = pd.to_numeric(df["logFC"], errors="coerce") if "logFC" in df.columns else None

    use_phi_bg_contrast = bool(
        support_col is None
        and has_du_ds
        and du_ser is not None
        and ds_ser is not None
        and SUPPORT_COL in df.columns
        and CONTRAST_COL in df.columns
    )

    if support_col is not None:
        if support_col not in df.columns:
            raise KeyError(f"support_col={support_col!r} not in results columns")
        support = pd.to_numeric(df[support_col], errors="coerce").to_numpy(float)
    elif SUPPORT_COL in df.columns:
        support = pd.to_numeric(df[SUPPORT_COL], errors="coerce").to_numpy(float)
    else:
        rc = _pick_residual_col(df, residual_col)
        support = _robust_z(
            pd.to_numeric(df[rc], errors="coerce").to_numpy(float), _expressed_mask(df)
        )

    s = pd.Series(support, index=df.index)
    if restrict_index is not None:
        s = s.reindex(pd.Index(restrict_index).intersection(df.index))
    s = s[np.isfinite(s.to_numpy(float))]
    universe = s.index

    # union of all provided programs (for the generic background)
    all_set = universe.intersection(
        pd.Index([str(g) for genes in gene_sets.values() for g in genes])
    )

    rows = []
    for name, genes in gene_sets.items():
        uniq_input = list(dict.fromkeys(str(g) for g in genes))
        in_table = [g for g in uniq_input if g in df.index]
        in_set = universe.intersection(pd.Index(uniq_input))
        n = len(in_set)
        if n < min_genes:
            continue
        filtered_out = [g for g in in_table if g not in in_set]
        bg_idx = (
            universe.difference(all_set) if exclude_other_programs else universe.difference(in_set)
        )
        if len(bg_idx) == 0 and exclude_other_programs:
            logger.warning(
                "program_mechanism: generic background empty for %r (all tested genes "
                "are inside some program); falling back to competitive background.",
                name,
            )
            bg_idx = universe.difference(in_set)
        if len(bg_idx) == 0:
            continue

        if use_phi_bg_contrast and du_ser is not None and ds_ser is not None:
            du_fg = du_ser.loc[in_set].to_numpy(float)
            ds_fg = ds_ser.loc[in_set].to_numpy(float)
            du_bg = du_ser.loc[bg_idx].to_numpy(float)
            ds_bg = ds_ser.loc[bg_idx].to_numpy(float)
            # Direction sign (+1 up, -1 down) from logFC when available, else delta_s
            if lfc_ser is not None:
                lfc_fg = lfc_ser.loc[in_set].to_numpy(float)
                lfc_bg = lfc_ser.loc[bg_idx].to_numpy(float)
                sign_fg = np.where(
                    np.isfinite(lfc_fg) & (lfc_fg != 0), np.sign(lfc_fg), np.sign(ds_fg)
                )
                sign_bg = np.where(
                    np.isfinite(lfc_bg) & (lfc_bg != 0), np.sign(lfc_bg), np.sign(ds_bg)
                )
            else:
                sign_fg = np.sign(ds_fg)
                sign_bg = np.sign(ds_bg)
            # Background |dS|-weighted transcriptional fraction phi_bg estimated on
            # genuinely perturbed background genes: when p_adj is available require
            # padj < 0.05 and |dS| >= 0.2 (avoids estimating phi_bg from noise tails
            # when program_restrict_to_selected=False); otherwise require |dS| >= 0.5
            # in at least max(5, 5% of bg). Unperturbed backgrounds anchor at phi_bg = 1.0.
            if "p_adj" in df.columns:
                padj_bg = pd.to_numeric(df["p_adj"].loc[bg_idx], errors="coerce").to_numpy(float)
                bg_changed = (
                    np.isfinite(ds_bg)
                    & np.isfinite(du_bg)
                    & np.isfinite(padj_bg)
                    & (padj_bg < 0.05)
                    & (np.abs(ds_bg) >= 0.2)
                )
                min_bg_changed = 5
            else:
                bg_changed = np.isfinite(ds_bg) & np.isfinite(du_bg) & (np.abs(ds_bg) >= 0.5)
                min_bg_changed = max(5, int(np.ceil(0.05 * len(ds_bg))))
            denom_bg = float(np.nansum(np.abs(ds_bg[bg_changed]))) if np.any(bg_changed) else 0.0
            if int(np.sum(bg_changed)) >= min_bg_changed and denom_bg > 1e-8:
                phi_bg_raw = float(np.nansum(sign_bg[bg_changed] * du_bg[bg_changed]) / denom_bg)
                phi_bg_eff = float(np.clip(phi_bg_raw, 0.0, 1.5))
            else:
                phi_bg_raw = np.nan
                phi_bg_eff = 1.0
            # Direction-signed excess relative to background phi_bg:
            # > 0 = more transcriptional than background (for BOTH up and down programs),
            # and invariant to induction strength whenever program and background share the same phi!
            fg = sign_fg * (du_fg - phi_bg_eff * ds_fg) / np.log(2.0)
            bg = sign_bg * (du_bg - phi_bg_eff * ds_bg) / np.log(2.0)
            denom_fg = float(np.nansum(np.abs(ds_fg)))
            phi_fg_raw = float(np.nansum(sign_fg * du_fg) / denom_fg) if denom_fg > 1e-8 else np.nan
            maj_down = bool(np.mean(sign_fg < 0) > 0.5)
        else:
            fg = s.loc[in_set].to_numpy(float)
            bg = s.loc[bg_idx].to_numpy(float)
            phi_fg_raw = np.nan
            phi_bg_raw = np.nan
            maj_down = False
            if has_du_ds and du_ser is not None and ds_ser is not None:
                du_fg = du_ser.loc[in_set].to_numpy(float)
                ds_fg = ds_ser.loc[in_set].to_numpy(float)
                du_bg = du_ser.loc[bg_idx].to_numpy(float)
                ds_bg = ds_ser.loc[bg_idx].to_numpy(float)
                d_fg = float(np.nansum(np.abs(ds_fg)))
                d_bg = float(np.nansum(np.abs(ds_bg)))
                if d_fg > 1e-8:
                    phi_fg_raw = float(np.nansum(np.sign(ds_fg) * du_fg) / d_fg)
                if d_bg > 1e-8:
                    phi_bg_raw = float(np.nansum(np.sign(ds_bg) * du_bg) / d_bg)

        use_camera = (adata is not None) or (inter_gene_cor is not None)
        fg_mean, bg_mean = float(np.mean(fg)), float(np.mean(bg))
        U, p_mw = stats.mannwhitneyu(fg, bg, alternative="two-sided")
        if use_phi_bg_contrast and not use_camera:
            # Welch t-test on background-phi-centered directional excess e
            t_w, p_w = stats.ttest_ind(fg, bg, equal_var=False, nan_policy="omit")
            p_eff = float(p_w) if np.isfinite(p_w) else float(p_mw)
        else:
            p_eff = float(p_mw)
        row_rec: dict[str, Any] = {
            "program": name,
            "n_genes": int(n),
            "n_genes_input": int(len(in_table)),
            "n_genes_filtered": int(len(filtered_out)),
            "filtered_genes": ",".join(filtered_out[:20]),
            "mean_support": fg_mean,
            "bg_mean_support": bg_mean,
            "U": float(U),
            "p_value": p_eff,
            "_maj_down": maj_down,
        }
        if has_du_ds:
            row_rec["program_phi"] = phi_fg_raw
            row_rec["bg_phi"] = phi_bg_raw
        if use_camera:
            if inter_gene_cor is not None:
                rho = float(inter_gene_cor)
            else:
                rho = _estimate_inter_gene_cor(
                    adata,
                    list(in_set),
                    groupby=groupby,
                    target_group=target_group,
                    reference_group=reference_group,
                    sample_col=sample_col,
                )
            vif = 1.0 + (n - 1.0) * max(0.0, rho)
            n_bg = len(bg)
            v_fg = float(np.var(fg, ddof=1)) if n > 1 else 0.0
            v_bg = float(np.var(bg, ddof=1)) if n_bg > 1 else 0.0
            if use_phi_bg_contrast:
                # Welch-style VIF-inflated SE (respects unequal variance between fg and bg)
                se2_fg = vif * v_fg / max(n, 1)
                se2_bg = v_bg / max(n_bg, 1)
                se_cam = float(np.sqrt(max(se2_fg + se2_bg, 0.0)))
                denom_df = (se2_fg**2) / max(n - 1, 1) + (se2_bg**2) / max(n_bg - 1, 1)
                df_cam = (
                    float((se2_fg + se2_bg) ** 2 / denom_df)
                    if denom_df > 0
                    else float(n + n_bg - 2)
                )
            else:
                df_cam = float(n + n_bg - 2)
                ss_fg = float(np.sum((fg - fg_mean) ** 2))
                ss_bg = float(np.sum((bg - bg_mean) ** 2))
                sp = np.sqrt(max((ss_fg + ss_bg) / max(df_cam, 1.0), 0.0))
                se_cam = float(sp * np.sqrt(vif / n + 1.0 / n_bg))
            if np.isfinite(se_cam) and se_cam > 0 and df_cam >= 1.0:
                t_cam = (fg_mean - bg_mean) / se_cam
                p_cam = float(2.0 * stats.t.sf(abs(t_cam), df=df_cam))
            else:
                t_cam = np.nan
                p_cam = 1.0
            row_rec["inter_gene_cor"] = float(rho)
            row_rec["vif"] = float(vif)
            row_rec["camera_t"] = float(t_cam) if np.isfinite(t_cam) else np.nan
            row_rec["p_value"] = float(p_cam)
        rows.append(row_rec)
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=_PROGRAM_MECHANISM_COLUMNS)

    # BH FDR across programs
    p = out["p_value"].to_numpy(float)
    order = np.argsort(p)
    ranked = p[order]
    m = len(p)
    fdr_sorted = ranked * m / (np.arange(1, m + 1))
    fdr_sorted = np.minimum.accumulate(fdr_sorted[::-1])[::-1]
    fdr = np.empty(m)
    fdr[order] = np.clip(fdr_sorted, 0, 1)
    out["fdr"] = fdr
    out["significant"] = out["fdr"] < alpha
    diff = out["mean_support"] - out["bg_mean_support"]
    maj_down_arr = out.pop("_maj_down").to_numpy(bool)
    neg_label = np.where(maj_down_arr, "destabilization-driven", "stabilization-driven")
    out["direction"] = np.where(
        ~out["significant"] | (diff == 0),
        "ns",
        np.where(diff > 0, "transcription-driven", neg_label),
    )
    return out.sort_values("p_value").reset_index(drop=True)


def _winsorize_1d(x: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    """Clip finite values to the [lo_pct, hi_pct] percentiles (NaN preserved)."""
    out = np.asarray(x, dtype=float).copy()
    fin = np.isfinite(out)
    if int(fin.sum()) < 3:
        return out
    lo, hi = np.percentile(out[fin], [lo_pct, hi_pct])
    out[fin] = np.clip(out[fin], lo, hi)
    return out


def _ols_coef_se_p(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS with classical SE and two-sided t p-values. X includes intercept column."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(int(len(y) - X.shape[1]), 1)
    sigma2 = float(resid @ resid) / dof
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        tval = np.where(se > 0, beta / se, np.nan)
    pval = 2.0 * stats.t.sf(np.abs(tval), dof)
    return beta, se, pval


def program_mechanism_induction_matched(
    results: pd.DataFrame,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    support_col: str | None = None,
    residual_col: str | None = None,
    logfc_col: str = "logFC",
    padj_col: str = "p_adj",
    padj_cutoff: float = 0.05,
    logfc_min: float = 0.0,
    min_genes: int = 5,
    winsorize_support_pct: tuple[float, float] = (1.0, 99.0),
    nearest_k: int = 5,
    methods: Sequence[str] = ("regression", "nearest"),
    covariates: Sequence[str] | None = None,
    adata: Any | None = None,
    groupby: str | None = None,
    target_group: str | None = None,
    reference_group: str | None = None,
    sample_col: str | None = None,
    inter_gene_cor: float | None = None,
) -> pd.DataFrame:
    """Induction-controlled program mechanism tests (preferred for claims).

    Naive competitive pooling (:func:`program_mechanism`) and especially
    per-gene ``mechanism_class`` ORA can be **induction-confounded** at a single
    snapshot: highly induced genes accumulate mature mRNA and read
    stabilization-driven regardless of true mechanism. This function tests each
    curated program **at matched induction strength** on the induced universe.

    Methods (select with ``methods``; both run by default):

    * ``"regression"`` — OLS ``support ~ 1 + logFC + is_program`` on induced genes;
      the ``is_program`` coefficient is the induction-adjusted effect (negative ⇒
      more stabilization-weighted than induction alone predicts).
    * ``"nearest"`` — for each program gene, match ``k`` non-program induced genes
      by closest ``logFC``; paired Wilcoxon on ``support_prog - median(support_ctrl)``.

    Parameters
    ----------
    results
        Table with ``transcription_support`` (or a residual to derive it) and DE
        columns (``logFC``, ``p_adj``).
    gene_sets
        ``{program_name: [gene, ...]}`` — prefer mechanism-coherent curated sets,
        not arbitrary KEGG/GO pathways.
    padj_cutoff, logfc_min
        Induced universe: ``p_adj < padj_cutoff`` and ``logFC > logfc_min`` with
        finite support (default: significant up genes).
    winsorize_support_pct
        Percentile clip on support before tests (default 1–99; matches the
        GSE226488 induction-matched validation script). Set ``(0, 100)`` to skip.
    nearest_k
        Controls per program gene for the nearest-logFC test.
    methods
        Subset of ``{"regression", "nearest"}``.

    Returns
    -------
    DataFrame one row per program (programs below ``min_genes`` in the induced
    universe are omitted). Key columns include ``n_genes``, ``mean_support``,
    ``regression_beta`` / ``regression_p`` (if requested), ``nearest_median_delta``
    / ``nearest_p`` (if requested), and a summary ``direction`` /
    ``preferred_p`` from the first available method with a finite p-value
    (regression preferred when both run).
    """
    allowed = {"regression", "nearest"}
    methods_set = {str(m).lower() for m in methods}
    if not methods_set or not methods_set.issubset(allowed):
        raise ValueError(f"methods must be a non-empty subset of {sorted(allowed)}")
    if nearest_k < 1:
        raise ValueError("nearest_k must be >= 1")
    if logfc_col not in results.columns:
        raise KeyError(f"logfc_col={logfc_col!r} required for induction-matched tests")
    _warn_gene_set_mapping(results.index, gene_sets, context="program_mechanism_induction_matched")

    if support_col is not None:
        if support_col not in results.columns:
            raise KeyError(f"support_col={support_col!r} not in results columns")
        support = pd.to_numeric(results[support_col], errors="coerce")
    elif SUPPORT_COL in results.columns:
        support = pd.to_numeric(results[SUPPORT_COL], errors="coerce")
    else:
        rc = _pick_residual_col(results, residual_col)
        support = pd.Series(
            _robust_z(
                pd.to_numeric(results[rc], errors="coerce").to_numpy(float),
                _expressed_mask(results),
            ),
            index=results.index,
        )

    logfc = pd.to_numeric(results[logfc_col], errors="coerce")
    if padj_col in results.columns:
        padj = pd.to_numeric(results[padj_col], errors="coerce")
        padj_ok = np.isfinite(padj.to_numpy(float)) & (padj.to_numpy(float) < padj_cutoff)
    else:
        logger.warning(
            "program_mechanism_induction_matched: %r missing — induced universe "
            "uses logFC only (no padj gate).",
            padj_col,
        )
        padj_ok = np.ones(len(results), bool)

    ok = (
        np.isfinite(support.to_numpy(float))
        & np.isfinite(logfc.to_numpy(float))
        & (logfc.to_numpy(float) > logfc_min)
        & padj_ok
    )
    uni = results.index[ok]
    if len(uni) < min_genes + 2:
        return pd.DataFrame(columns=_PROGRAM_INDUCTION_MATCHED_COLUMNS)

    S = support.reindex(uni).to_numpy(float)
    L = logfc.reindex(uni).to_numpy(float)
    extra_cov_cols: list[np.ndarray] = []
    extra_cov_names: list[str] = []
    if covariates is not None:
        for cov_name in covariates:
            c_str = str(cov_name)
            if c_str == logfc_col:
                continue
            if c_str not in results.columns:
                raise KeyError(f"covariate column {c_str!r} not in results columns")
            c_vals = pd.to_numeric(results[c_str].reindex(uni), errors="coerce").to_numpy(float)
            fin_c = np.isfinite(c_vals)
            if not np.any(fin_c):
                continue
            # Impute any isolated NaNs to median and log1p-transform non-negative count/length covariates
            med_c = float(np.median(c_vals[fin_c]))
            c_vals = np.where(fin_c, c_vals, med_c)
            if float(np.min(c_vals)) >= 0.0 and float(np.max(c_vals)) > 10.0:
                c_vals = np.log1p(c_vals)
            extra_cov_cols.append(c_vals)
            extra_cov_names.append(c_str)
    if winsorize_support_pct is not None:
        lo_p, hi_p = winsorize_support_pct
        if not (0.0 <= lo_p < hi_p <= 100.0):
            raise ValueError("winsorize_support_pct must satisfy 0 <= lo < hi <= 100")
        if lo_p > 0.0 or hi_p < 100.0:
            S = _winsorize_1d(S, lo_p, hi_p)

    rows: list[dict[str, Any]] = []
    for name, genes in gene_sets.items():
        uniq_input = list(dict.fromkeys(str(g) for g in genes))
        in_table = [g for g in uniq_input if g in results.index]
        in_set = uni.intersection(pd.Index(uniq_input))
        n = len(in_set)
        if n < min_genes:
            continue
        filtered_out = [g for g in in_table if g not in in_set]
        is_prog = np.asarray(uni.isin(in_set), dtype=bool)
        fg = S[is_prog]
        row: dict[str, Any] = {
            "program": name,
            "n_genes": int(n),
            "n_genes_input": int(len(in_table)),
            "n_genes_filtered": int(len(filtered_out)),
            "filtered_genes": ",".join(filtered_out[:20]),
            "n_universe": int(len(uni)),
            "mean_support": float(np.mean(fg)),
            "mean_logfc": float(np.mean(L[is_prog])),
        }

        reg_p = np.nan
        if "regression" in methods_set:
            # need both classes present
            if is_prog.sum() >= min_genes and (~is_prog).sum() >= 3:
                cols_X = [np.ones(len(uni)), L, *extra_cov_cols, is_prog.astype(float)]
                X = np.column_stack(cols_X)
                prog_idx = X.shape[1] - 1
                beta, se, pval = _ols_coef_se_p(X, S)
                se_prog = float(se[prog_idx])
                p_prog = float(pval[prog_idx])
                if (adata is not None) or (inter_gene_cor is not None):
                    rho = (
                        float(inter_gene_cor)
                        if inter_gene_cor is not None
                        else _estimate_inter_gene_cor(
                            adata,
                            list(in_set),
                            groupby=groupby,
                            target_group=target_group,
                            reference_group=reference_group,
                            sample_col=sample_col,
                        )
                    )
                    vif = 1.0 + (n - 1.0) * max(0.0, rho)
                    se_prog = se_prog * float(np.sqrt(vif))
                    dof_reg = max(int(len(uni) - X.shape[1]), 1)
                    if np.isfinite(se_prog) and se_prog > 0:
                        p_prog = float(
                            2.0 * stats.t.sf(abs(float(beta[prog_idx]) / se_prog), df=dof_reg)
                        )
                    row["inter_gene_cor"] = float(rho)
                    row["vif"] = float(vif)
                row["regression_beta"] = float(beta[prog_idx])
                row["regression_se"] = se_prog
                row["regression_p"] = p_prog
                row["regression_logfc_beta"] = float(beta[1])
                if extra_cov_names:
                    row["regression_covariates"] = ",".join([logfc_col, *extra_cov_names])
                reg_p = p_prog
            else:
                row["regression_beta"] = np.nan
                row["regression_se"] = np.nan
                row["regression_p"] = np.nan
                row["regression_logfc_beta"] = np.nan

        nn_p = np.nan
        if "nearest" in methods_set:
            ctrl_mask = ~is_prog
            if int(ctrl_mask.sum()) >= nearest_k and int(is_prog.sum()) >= 1:
                L_ctrl = L[ctrl_mask]
                S_ctrl = S[ctrl_mask]
                deltas = []
                # plain zip for Python 3.9 (strict= is 3.10+); same-length masks
                for lg, sg in zip(L[is_prog], S[is_prog]):
                    d = np.abs(L_ctrl - lg)
                    k_idx = np.argpartition(d, min(nearest_k - 1, len(d) - 1))[:nearest_k]
                    ctrl = float(np.median(S_ctrl[k_idx]))
                    deltas.append(sg - ctrl)
                deltas_a = np.asarray(deltas, dtype=float)
                row["nearest_median_delta"] = float(np.median(deltas_a))
                row["nearest_mean_delta"] = float(np.mean(deltas_a))
                # two-sided Wilcoxon on paired deltas (zero-null)
                if len(deltas_a) >= 5 and np.any(deltas_a != 0):
                    try:
                        w = stats.wilcoxon(deltas_a, alternative="two-sided")
                        row["nearest_p"] = float(w.pvalue)
                        nn_p = float(w.pvalue)
                    except ValueError:
                        row["nearest_p"] = np.nan
                else:
                    row["nearest_p"] = np.nan
            else:
                row["nearest_median_delta"] = np.nan
                row["nearest_mean_delta"] = np.nan
                row["nearest_p"] = np.nan

        # Flag discordance when both OLS regression and nearest-logFC matching run
        if "regression" in methods_set and "nearest" in methods_set:
            both_fin = np.isfinite(reg_p) and np.isfinite(nn_p)
            if both_fin:
                reg_sig = reg_p < 0.05
                nn_sig = nn_p < 0.05
                same_dir = (
                    row.get("regression_beta", 0.0) * row.get("nearest_median_delta", 0.0)
                ) >= 0
                concordant = (reg_sig == nn_sig) and same_dir
                row["methods_concordant"] = bool(concordant)
                if not concordant:
                    logger.warning(
                        "program_mechanism_induction_matched: program %r shows discordance between "
                        "OLS regression (beta=%.3f, p=%.3g) and nearest-logFC matching "
                        "(median_delta=%.3f, p=%.3g). Inspect abundance/non-linearity before claiming significance.",
                        name,
                        row.get("regression_beta", np.nan),
                        reg_p,
                        row.get("nearest_median_delta", np.nan),
                        nn_p,
                    )
            else:
                row["methods_concordant"] = np.nan

        # Prefer regression effect for direction; fall back to nearest delta.
        effect = row.get("regression_beta", np.nan)
        if not np.isfinite(effect):
            effect = row.get("nearest_median_delta", np.nan)
        pref_p = reg_p if np.isfinite(reg_p) else nn_p
        if not np.isfinite(effect) or not np.isfinite(pref_p) or pref_p >= 0.05:
            direction = "ns"
        elif effect > 0:
            direction = "transcription-driven"
        elif effect < 0:
            direction = "stabilization-driven"
        else:
            direction = "ns"
        row["direction"] = direction
        row["preferred_p"] = pref_p if np.isfinite(pref_p) else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=_PROGRAM_INDUCTION_MATCHED_COLUMNS)
    # BH across programs on preferred_p
    p = out["preferred_p"].to_numpy(float)
    finite = np.isfinite(p)
    fdr = np.full(len(p), np.nan)
    if finite.any():
        pf = p[finite]
        order = np.argsort(pf)
        ranked = pf[order]
        m = len(pf)
        fdr_sorted = ranked * m / (np.arange(1, m + 1))
        fdr_sorted = np.minimum.accumulate(fdr_sorted[::-1])[::-1]
        fdr_f = np.empty(m)
        fdr_f[order] = np.clip(fdr_sorted, 0, 1)
        fdr[finite] = fdr_f
    out["fdr"] = fdr
    out["significant"] = out["fdr"] < 0.05
    # re-mark ns when FDR fails (keep direction only when significant)
    sig = out["significant"].fillna(False).to_numpy(bool)
    out.loc[~sig, "direction"] = "ns"
    return out.sort_values("preferred_p", na_position="last").reset_index(drop=True)


def program_mechanism_sample_level(
    adata: Any,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    groupby: str = "condition",
    target_group: str = "Disease",
    reference_group: str = "Control",
    sample_col: str,
    midpoint: float = 0.5,
    layer_size_factors: bool = True,
    pseudocount: float = 0.5,
    min_genes: int = 5,
    min_cells: int = 10,
    min_counts: int = 100,
    min_total_counts: int = 50,
    min_unspliced_counts: int = 10,
    min_spliced_counts: int = 20,
    alpha: float = 0.05,
    de: pd.DataFrame | None = None,
    logfc_col: str = "logFC",
    gene_signs: Mapping[str, float] | pd.Series | None = None,
) -> pd.DataFrame:
    """Sample-level program mechanism test (immune to inter-gene correlation).

    Aggregates ``unspliced`` and ``spliced`` counts per biological replicate
    (``sample_col``), applies layer-specific size factors, computes one scalar
    program score per sample (mean over program genes of
    ``sign_g * (log(U + 0.5) - midpoint * log(S + 0.5))``), and compares target
    vs reference samples via a two-sample Welch t-test.

    Because the unit of replication is the biological sample rather than the gene,
    inter-gene correlation cannot inflate Type I error.
    """
    from scipy import sparse

    from .._velocity import _normalize_layer_independently

    if sample_col not in adata.obs.columns:
        raise KeyError(f"sample_col={sample_col!r} not in adata.obs")
    if groupby not in adata.obs.columns:
        raise KeyError(f"groupby={groupby!r} not in adata.obs")
    if "spliced" not in adata.layers or "unspliced" not in adata.layers:
        raise ValueError("Both 'spliced' and 'unspliced' layers are required.")

    _warn_gene_set_mapping(adata.var_names, gene_sets, context="program_mechanism_sample_level")

    pb = _pseudobulk_with_layers(
        adata,
        sample_col=sample_col,
        groupby=groupby,
        layers=("spliced", "unspliced"),
        min_cells=min_cells,
        min_counts=min_counts,
    )
    norm_groups = pb.obs[groupby].map(_normalize_group_label).to_numpy()
    t_norm = _normalize_group_label(target_group)
    r_norm = _normalize_group_label(reference_group)
    t_mask = norm_groups == t_norm
    r_mask = norm_groups == r_norm
    n_t = int(np.sum(t_mask))
    n_r = int(np.sum(r_mask))
    if n_t < 2 or n_r < 2:
        raise ValueError(
            f"program_mechanism_sample_level requires >= 2 samples per group "
            f"(got target={n_t}, reference={n_r})."
        )

    U = pb.layers["unspliced"]
    S = pb.layers["spliced"]
    U_raw = np.asarray(U.toarray() if sparse.issparse(U) else U, dtype=float)
    S_raw = np.asarray(S.toarray() if sparse.issparse(S) else S, dtype=float)
    # Enforce the same per-gene U/S count minimums as active_score so U=0 genes do not
    # produce false stabilization calls when S increases while log(U+0.5) stays constant.
    u_tot_pb = np.nan_to_num(U_raw[t_mask | r_mask].sum(axis=0))
    s_tot_pb = np.nan_to_num(S_raw[t_mask | r_mask].sum(axis=0))
    valid_gene = (
        (u_tot_pb + s_tot_pb >= float(min_total_counts))
        & (u_tot_pb >= float(min_unspliced_counts))
        & (s_tot_pb >= float(min_spliced_counts))
    )

    if layer_size_factors:
        U_arr = _normalize_layer_independently(U_raw)
        S_arr = _normalize_layer_independently(S_raw)
    else:
        U_arr = U_raw
        S_arr = S_raw

    pc = max(float(pseudocount), 1e-8)
    yU = np.log(np.maximum(U_arr, 0.0) + pc)
    yS = np.log(np.maximum(S_arr, 0.0) + pc)
    # Per-sample, per-gene log2 contrast score
    C = (yU - float(midpoint) * yS) / np.log(2.0)

    # Per-gene direction signs (+1 up, -1 down). Auto-populate from de[logfc_col] when
    # provided; if neither gene_signs nor de is supplied, report numeric contrast only
    # (direction="unspecified_direction") so down-regulated programs are never silently inverted.
    var_names = pd.Index(pb.var_names)
    has_signs = False
    signs = np.ones(len(var_names), dtype=float)
    if gene_signs is not None:
        gs = pd.Series(gene_signs).reindex(var_names)
        signs = np.where(gs < 0, -1.0, 1.0)
        has_signs = True
    elif de is not None and logfc_col in de.columns:
        gs = pd.to_numeric(de[logfc_col], errors="coerce").reindex(var_names)
        signs = np.where(gs < 0, -1.0, 1.0)
        has_signs = True

    rows: list[dict[str, Any]] = []
    for name, genes in gene_sets.items():
        uniq_genes = [str(g) for g in dict.fromkeys(genes)]
        idx_all = var_names.get_indexer(uniq_genes)
        in_table_mask = idx_all >= 0
        idx_present = idx_all[in_table_mask]
        idx = idx_present[valid_gene[idx_present]]
        if idx.size < min_genes:
            continue
        filtered_out = [str(var_names[i]) for i in idx_present if not valid_gene[i]]
        scores = np.nanmean(C[:, idx] * signs[idx][None, :], axis=1)
        st = scores[t_mask]
        sr = scores[r_mask]
        t_stat, p_val = stats.ttest_ind(st, sr, equal_var=False, nan_policy="omit")
        diff = float(np.nanmean(st) - np.nanmean(sr))
        maj_down_sl = bool(has_signs and np.mean(signs[idx] < 0) > 0.5)
        rows.append(
            {
                "program": name,
                "n_genes": int(idx.size),
                "n_genes_input": int(idx_present.size),
                "n_genes_filtered": int(len(filtered_out)),
                "filtered_genes": ",".join(filtered_out[:20]),
                "n_target_samples": n_t,
                "n_reference_samples": n_r,
                "target_mean": float(np.nanmean(st)),
                "reference_mean": float(np.nanmean(sr)),
                "delta_score": diff,
                "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
                "p_value": float(p_val) if np.isfinite(p_val) else np.nan,
                "_maj_down": maj_down_sl,
            }
        )

    cols = [
        "program",
        "n_genes",
        "n_genes_input",
        "n_genes_filtered",
        "filtered_genes",
        "n_target_samples",
        "n_reference_samples",
        "target_mean",
        "reference_mean",
        "delta_score",
        "t_stat",
        "p_value",
        "fdr",
        "significant",
        "direction",
    ]
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=cols)

    p = out["p_value"].to_numpy(float)
    fin = np.isfinite(p)
    fdr = np.full(len(p), np.nan)
    if fin.any():
        pf = p[fin]
        order = np.argsort(pf)
        ranked = pf[order]
        m = len(pf)
        fdr_sorted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
        fdr_f = np.empty(m)
        fdr_f[order] = np.clip(fdr_sorted, 0.0, 1.0)
        fdr[fin] = fdr_f
    out["fdr"] = fdr
    out["significant"] = out["fdr"] < alpha
    maj_down_sl_arr = out.pop("_maj_down").to_numpy(bool)
    if has_signs:
        neg_lab = np.where(maj_down_sl_arr, "destabilization-driven", "stabilization-driven")
        out["direction"] = np.where(
            ~out["significant"] | (out["delta_score"] == 0),
            "ns",
            np.where(out["delta_score"] > 0, "transcription-driven", neg_lab),
        )
    else:
        logger.warning(
            "program_mechanism_sample_level: neither gene_signs nor de= was provided; "
            "omitting mechanism direction labels (direction='unspecified_direction') to "
            "avoid inverting down-regulated programs."
        )
        out["direction"] = "unspecified_direction"
    return out.sort_values("p_value", na_position="last").reset_index(drop=True)
