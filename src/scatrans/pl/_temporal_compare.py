"""Comparative temporal enrichment plots: dumbbell/lollipop, 2D scatter, and pattern heatmap.

Complements :mod:`scatrans.pl._temporal` (``compare_enrichment_map`` and
``enrich_sankey_plot``) with quantitative pathway-level comparison figures
for 2 timepoints (primary) as well as 3+ timepoints.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..enrich.temporal import (
    SIGNIFICANT_STATES,
    EnrichmentComparison,
    TemporalEnrichmentResult,
    _match_term_rank,
    _normalize_terms_filter,
    _pattern,
)
from ._palettes import get_cmap
from ._style import (
    _cbar_fs,
    _is_journal_context,
    _marker_scale,
    _maybe_repel_labels,
    _resolve_display_params,
    _style_context_if,
    _sub_fs,
    _use_constrained_layout,
)
from ._temporal import PATTERN_COLORS, _comparison
from ._utils import _save_and_maybe_show, _strip_term_id

# Nature NPG (ggsci::pal_npg) high-contrast publication palette for conditions
_CONDITION_PALETTE = (
    "#3C5488",  # Nature Navy
    "#E64B35",  # Nature Vermilion
    "#00A087",  # Nature Teal
    "#4DBBD5",  # Nature Cyan
    "#F39B7F",  # Nature Coral
    "#8491B4",  # Nature Slate Blue
    "#7E6148",  # Nature Umber
)
_DELTA_UP_COLOR = "#E64B35"
_DELTA_DOWN_COLOR = "#3C5488"
_DELTA_NEUTRAL_COLOR = "#8C929B"

_PATTERN_ORDER = (
    "Persistent positive",
    "Persistent enriched",
    "Early positive",
    "Early enriched",
    "Late positive",
    "Late enriched",
    "Negative-to-positive reversal",
    "Positive-to-negative reversal",
    "Early negative",
    "Late negative",
    "Persistent negative",
    "Non-significant",
    "Incomplete observation",
)


def _truncate_label(text: str, max_len: int | None) -> str:
    text = str(text)
    if max_len is None or len(text) <= max_len:
        return text
    return text[: max(max_len - 1, 1)].rstrip() + "…"


def _format_term_label(
    database: str,
    term_id: str,
    term_name: str,
    *,
    show_database: bool = False,
    max_label_len: int | None = 45,
) -> str:
    base = str(term_name) if pd.notna(term_name) and str(term_name).strip() else str(term_id)
    # The accession is in the returned table; in a label it only eats the space the
    # name needs ("cellular response to interleukin-1 (GO:00713…").
    stripped = _strip_term_id(base)
    base = stripped or base
    if show_database and database:
        base = f"[{database}] {base}"
    return _truncate_label(base, max_label_len)


def _resolve_metric(metric: str, analysis_type: str) -> str:
    norm = str(metric).lower().strip()
    aliases = {
        "auto": "auto",
        "nes": "nes",
        "fdr": "neg_log10_fdr",
        "pval": "neg_log10_fdr",
        "neg_log10_fdr": "neg_log10_fdr",
        "neg_log10_pval": "neg_log10_fdr",
        "signed_fdr": "signed_neg_log10_fdr",
        "signed_pval": "signed_neg_log10_fdr",
        "signed_neg_log10_fdr": "signed_neg_log10_fdr",
        "signed_neg_log10_pval": "signed_neg_log10_fdr",
    }
    if norm not in aliases:
        raise ValueError(
            "metric must be one of 'auto', 'nes', 'neg_log10_fdr', or 'signed_neg_log10_fdr'"
        )
    resolved = aliases[norm]
    if resolved == "auto":
        return "nes" if analysis_type == "gsea" else "neg_log10_fdr"
    if resolved in {"nes", "signed_neg_log10_fdr"} and analysis_type != "gsea":
        raise ValueError(
            f"metric={metric!r} requires GSEA results with NES; use metric='neg_log10_fdr' for ORA"
        )
    return resolved


def _metric_axis_label(resolved_metric: str, p_type: str) -> str:
    p_label = "p-value" if p_type == "nominal" else "FDR"
    if resolved_metric == "nes":
        return "NES"
    if resolved_metric == "neg_log10_fdr":
        return f"-log10({p_label})"
    return f"Signed -log10({p_label})"


def _prepare_comparison_input(
    results,
    *,
    condition_order=None,
    fdr_cutoff=None,
    p_type=None,
    terms=None,
    prepare_kwargs=None,
):
    """Resolve an EnrichmentComparison without mutating pre-prepared inputs."""
    kw = dict(prepare_kwargs or {})
    if isinstance(results, EnrichmentComparison):
        comp = _comparison(results, condition_order, fdr_cutoff, kw, p_type=p_type)
    elif isinstance(results, TemporalEnrichmentResult):
        if terms is not None and "terms" not in kw:
            kw["terms"] = terms
        comp = _comparison(results, condition_order, fdr_cutoff, kw, p_type=p_type)
    else:
        if terms is not None and "terms" not in kw:
            kw["terms"] = terms
        comp = _comparison(results, condition_order, fdr_cutoff, kw, p_type=p_type)
    return comp


def _extract_pathway_frame(
    comp: EnrichmentComparison,
    *,
    conditions=None,
    terms=None,
    module=None,
    metric: str = "auto",
    include_nonsignificant: bool = False,
):
    """Build per-pathway wide matrices for the requested conditions and terms.

    Returns ``(keys, conds, resolved_metric, metric_df, fdr_df, status_df, meta_df)``.
    """
    all_conds = list(comp.condition_order)
    if conditions is not None:
        conds = list(conditions)
        missing = [c for c in conds if c not in all_conds]
        if missing:
            raise ValueError(
                f"Unknown condition(s) in conditions: {missing}. Available: {all_conds}"
            )
        if len(conds) < 2:
            raise ValueError("conditions must contain at least 2 conditions")
        if len(set(conds)) != len(conds):
            raise ValueError("conditions must not contain duplicates")
    else:
        conds = all_conds

    analysis_type = comp.metadata.get("analysis_type", "gsea")
    resolved_metric = _resolve_metric(metric, analysis_type)

    # When explicit terms are requested on an already-prepared EnrichmentComparison,
    # search full_table so users can inspect any pathway in the comparison.
    term_filter = _normalize_terms_filter(terms)
    source = (
        comp.full_table if term_filter is not None or include_nonsignificant else comp.term_table
    )
    if source.empty:
        raise ValueError("No pathways available to plot")

    sub = source.loc[source["condition"].isin(conds)].copy()
    if sub.empty:
        raise ValueError("No pathway records match the requested conditions")

    def _pivot(col):
        return sub.pivot(index=["database", "term_id"], columns="condition", values=col).reindex(
            columns=conds
        )

    nes_df = _pivot("NES")
    fdr_df = _pivot("FDR")
    status_df = _pivot("status").fillna("Missing")

    meta = sub.groupby(["database", "term_id"], sort=False).agg(
        term_name=("term_name", "first"),
        gene_set_size=("gene_set_size", "max"),
        min_fdr=("FDR", "min"),
    )
    meta["pattern"] = [_pattern(tuple(status_df.loc[k, conds])) for k in meta.index]

    if not comp.module_table.empty:
        mod_col = (
            "module_id"
            if "module_id" in comp.module_table.columns
            else ("module" if "module" in comp.module_table.columns else None)
        )
        if mod_col is not None and {"database", "term_id", mod_col}.issubset(
            comp.module_table.columns
        ):
            mod_map = comp.module_table.set_index(["database", "term_id"])
            meta["module"] = meta.index.map(
                lambda k: mod_map.loc[k, mod_col] if k in mod_map.index else np.nan
            )
            meta["module_id"] = meta["module"]
            if "module_name" in mod_map.columns:
                meta["module_name"] = meta.index.map(
                    lambda k: mod_map.loc[k, "module_name"] if k in mod_map.index else ""
                )

    if module is not None:
        if "module" not in meta.columns:
            raise ValueError(
                "module filtering requires a comparison with a built network "
                "(call comp.with_network() first)"
            )
        mod_targets = [str(module)] if isinstance(module, str) else [str(m) for m in module]
        mod_set = set(mod_targets)
        mod_mask = meta["module"].astype(str).isin(mod_set)
        if "module_name" in meta.columns:
            mod_mask = mod_mask | meta["module_name"].astype(str).isin(mod_set)
        meta = meta.loc[mod_mask]
        if meta.empty:
            raise ValueError(f"None of the requested modules {mod_targets} matched this comparison")

    if term_filter is not None:
        ranks = [
            _match_term_rank(db, tid, name, term_filter)
            for (db, tid), name in zip(meta.index, meta["term_name"])
        ]
        meta["term_rank"] = ranks
        meta = meta.loc[meta["term_rank"].notna()].sort_values(
            ["term_rank", "min_fdr"], kind="stable", na_position="last"
        )
        if meta.empty:
            raise ValueError("None of the requested terms matched pathways in the comparison")
        keys = list(meta.index)
    else:
        # Preserve comp.nes_matrix order if available and not using full_table
        if not include_nonsignificant and len(comp.nes_matrix.index):
            keys = [k for k in comp.nes_matrix.index if k in meta.index]
        else:
            keys = list(meta.sort_values("min_fdr", kind="stable", na_position="last").index)
        if not keys:
            raise ValueError("No pathways available to plot")

    nes_df = nes_df.reindex(keys)
    fdr_df = fdr_df.reindex(keys)
    status_df = status_df.reindex(keys)
    meta = meta.reindex(keys)

    # Compute requested numeric metric matrix
    fdr_safe = fdr_df.astype(float).clip(lower=1e-300, upper=1.0)
    neg_log_fdr = -np.log10(fdr_safe)
    if resolved_metric == "nes":
        metric_df = nes_df.astype(float)
    elif resolved_metric == "neg_log10_fdr":
        metric_df = neg_log_fdr
    else:
        sign = np.sign(nes_df.astype(float))
        metric_df = sign * neg_log_fdr

    return keys, conds, resolved_metric, metric_df, fdr_df.astype(float), status_df, meta


def _compute_marker_sizes(
    values: np.ndarray,
    *,
    min_size: float = 36.0,
    max_size: float = 180.0,
    default_size: float = 75.0,
) -> tuple[np.ndarray, float, float]:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.full(arr.shape, default_size, dtype=float), 0.0, 0.0
    lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
    if np.isclose(lo, hi):
        sizes = np.where(np.isfinite(arr), 0.5 * (min_size + max_size), default_size)
        return sizes, lo, hi
    scaled = (arr - lo) / (hi - lo)
    sizes = np.where(np.isfinite(arr), min_size + scaled * (max_size - min_size), default_size)
    return sizes, lo, hi


def _resolve_condition_colors(conds: list, condition_colors=None) -> dict:
    if condition_colors is None:
        return {c: _CONDITION_PALETTE[i % len(_CONDITION_PALETTE)] for i, c in enumerate(conds)}
    if isinstance(condition_colors, dict):
        return {
            c: condition_colors.get(c, _CONDITION_PALETTE[i % len(_CONDITION_PALETTE)])
            for i, c in enumerate(conds)
        }
    color_list = list(condition_colors)
    return {c: color_list[i % len(color_list)] for i, c in enumerate(conds)}


def _significance_stars(fdr_val: float, fdr_cutoff: float) -> str:
    if not np.isfinite(fdr_val) or fdr_val > fdr_cutoff:
        return ""
    if fdr_val <= 1e-3:
        return "***"
    if fdr_val <= 1e-2:
        return "**"
    return "*"


def compare_lollipop_plot(
    results,
    *,
    condition_order=None,
    conditions=None,
    terms=None,
    module=None,
    top_n: int | None = 15,
    style: str = "auto",
    metric: str = "auto",
    sort_by: str | None = None,
    size_by: str | None = "fdr",
    show_arrows: bool = True,
    show_delta: bool = False,
    show_zero_line: bool = True,
    show_database: bool = False,
    max_label_len: int | None = 45,
    condition_colors=None,
    fdr_cutoff: float | None = None,
    p_type: str | None = None,
    figsize=None,
    dpi: int = 150,
    fontsize: float = 10,
    title: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
    context=None,
    return_data: bool = False,
    **prepare_kwargs,
):
    """Compare pathway enrichment across timepoints using dumbbell or lollipop plots.

    Supports three publication-ready styles:

    - ``"dumbbell"`` (default for 2 timepoints): connects T1 and T2 on a single
      horizontal track per pathway with optional directional arrows, making the
      magnitude and direction of change immediately visible.
    - ``"dodged"`` (default for 3+ timepoints): draws vertically offset lollipop
      stems from 0 for each timepoint so absolute scores across 2--5+ conditions
      can be compared directly.
    - ``"delta"`` (2 timepoints): diverging lollipop of ``metric(T2) - metric(T1)``
      around zero to spotlight the largest shifts.

    Significant observations are drawn as filled markers; non-significant
    observations are drawn as hollow (white-filled) markers with colored edges.

    Parameters
    ----------
    results : EnrichmentComparison, TemporalEnrichmentResult, or mapping
        Prepared comparison object or raw ``condition -> DataFrame`` mapping.
    condition_order : sequence of str, optional
        Canonical ordering of conditions when preparing from raw results.
    conditions : sequence of str, optional
        Subset of conditions to display (e.g. ``("0h", "24h")`` from a multi-
        timepoint comparison). Required to have length 2 for ``style="dumbbell"``
        or ``style="delta"``.
    terms : iterable, optional
        Explicit pathways to display (term IDs, term names, or ``(db, term_id)``
        tuples). Preserves the requested order when ``sort_by`` is None.
    top_n : int or None, default 15
        Maximum number of pathways to show when ``terms`` is not provided.
    style : {"auto", "dumbbell", "dodged", "delta"}, default "auto"
        ``"auto"`` chooses ``"dumbbell"`` for 2 conditions and ``"dodged"`` for
        3 or more conditions.
    metric : {"auto", "nes", "neg_log10_fdr", "signed_neg_log10_fdr"}, default "auto"
        Quantity plotted on the x-axis. ``"auto"`` uses ``"nes"`` for GSEA and
        ``"neg_log10_fdr"`` for ORA.
    sort_by : str, optional
        Ordering criterion: ``"input"``, ``"abs_delta"``, ``"delta"``, ``"t1"``,
        ``"t2"``, ``"min_fdr"``, ``"max_abs"``, or ``"pattern"``. Defaults to
        ``"input"`` if ``terms`` is supplied, ``"abs_delta"`` for 2-condition
        ``dumbbell``/``delta``, and ``"min_fdr"`` for multi-condition ``dodged``.
    size_by : {"fdr", "gene_set_size", None}, default "fdr"
        Optional visual encoding for marker area.
    show_arrows : bool, default True
        In ``dumbbell`` mode, draw a subtle directional arrowhead from T1 to T2.
    show_delta : bool, default False
        Annotate numeric ``Δ = T2 - T1`` values along the right side (2-condition
        ``dumbbell`` / ``delta`` modes).
    return_data : bool, default False
        If True, return ``(fig, ax, data_df)``.
    """
    comp = _prepare_comparison_input(
        results,
        condition_order=condition_order,
        fdr_cutoff=fdr_cutoff,
        p_type=p_type,
        terms=terms,
        prepare_kwargs=prepare_kwargs,
    )
    keys, conds, resolved_metric, metric_df, fdr_df, status_df, meta = _extract_pathway_frame(
        comp,
        conditions=conditions,
        terms=terms,
        module=module,
        metric=metric,
    )

    style_norm = str(style).lower().strip()
    if style_norm not in {"auto", "dumbbell", "dodged", "delta"}:
        raise ValueError("style must be one of 'auto', 'dumbbell', 'dodged', or 'delta'")
    if style_norm == "auto":
        resolved_style = "dumbbell" if len(conds) == 2 else "dodged"
    else:
        resolved_style = style_norm
    if resolved_style in {"dumbbell", "delta"} and len(conds) != 2:
        raise ValueError(
            f"style={resolved_style!r} requires exactly 2 conditions (got {len(conds)}: {conds}). "
            "Pass conditions=(t1, t2) or use style='dodged'."
        )

    size_norm = None if size_by is None else str(size_by).lower().strip()
    if size_norm in {"pval", "p_val", "neg_log10_fdr", "neg_log10_pval"}:
        size_norm = "fdr"
    if size_norm not in {None, "fdr", "gene_set_size"}:
        raise ValueError("size_by must be 'fdr', 'gene_set_size', or None")

    # Assemble working summary table for sorting & selection
    work = meta.copy()
    for c in conds:
        work[f"metric::{c}"] = metric_df[c]
        work[f"fdr::{c}"] = fdr_df[c]
        work[f"status::{c}"] = status_df[c]
    if len(conds) == 2:
        c1, c2 = conds[0], conds[1]
        work["delta"] = metric_df[c2] - metric_df[c1]
        work["abs_delta"] = work["delta"].abs()
    else:
        work["delta"] = metric_df[conds[-1]] - metric_df[conds[0]]
        work["abs_delta"] = work["delta"].abs()
    work["max_abs"] = metric_df[conds].abs().max(axis=1)

    if sort_by is None:
        if terms is not None:
            resolved_sort = "input"
        elif resolved_style in {"dumbbell", "delta"}:
            resolved_sort = "abs_delta"
        else:
            resolved_sort = "min_fdr"
    else:
        resolved_sort = str(sort_by).lower().strip()

    valid_sorts = {"input", "abs_delta", "delta", "t1", "t2", "min_fdr", "max_abs", "pattern"}
    if resolved_sort not in valid_sorts:
        raise ValueError(f"sort_by must be one of {sorted(valid_sorts)}")

    if resolved_style == "delta":
        work = work.loc[work["delta"].notna()]
        if work.empty:
            raise ValueError(
                "No pathways have finite metric values in both conditions for delta plot"
            )

    if resolved_sort == "abs_delta":
        work = work.sort_values(
            ["abs_delta", "min_fdr"], ascending=[False, True], na_position="last"
        )
    elif resolved_sort == "delta":
        work = work.sort_values(["delta", "min_fdr"], ascending=[False, True], na_position="last")
    elif resolved_sort == "t1":
        work = work.sort_values(f"metric::{conds[0]}", ascending=False, na_position="last")
    elif resolved_sort == "t2":
        work = work.sort_values(f"metric::{conds[-1]}", ascending=False, na_position="last")
    elif resolved_sort == "min_fdr":
        work = work.sort_values("min_fdr", ascending=True, na_position="last")
    elif resolved_sort == "max_abs":
        work = work.sort_values("max_abs", ascending=False, na_position="last")
    elif resolved_sort == "pattern":
        order_map = {p: i for i, p in enumerate(_PATTERN_ORDER)}
        work["_pat_ord"] = work["pattern"].map(lambda p: order_map.get(p, 99))
        work = work.sort_values(
            ["_pat_ord", "abs_delta"], ascending=[True, False], na_position="last"
        )
        work = work.drop(columns=["_pat_ord"])

    if terms is None and top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer or None")
        work = work.iloc[:top_n]

    if work.empty:
        raise ValueError("No pathways available to plot after filtering")

    n_terms = len(work)
    row_height = 0.42 if resolved_style != "dodged" else max(0.42, 0.24 * len(conds))
    default_figsize = (8.6, max(3.6, min(14.0, n_terms * row_height + 1.8)))
    figsize, dpi, fontsize, _ = _resolve_display_params(
        context,
        figsize=default_figsize if figsize is None else figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=None,
        default_figsize=default_figsize,
    )

    p_type_resolved = comp.metadata.get("p_type", "adj")
    metric_label = _metric_axis_label(resolved_metric, p_type_resolved)
    cond_color_map = _resolve_condition_colors(conds, condition_colors)

    labels = [
        _format_term_label(
            db,
            tid,
            name,
            show_database=show_database,
            max_label_len=max_label_len,
        )
        for (db, tid), name in zip(work.index, work["term_name"])
    ]
    # Plot top-to-bottom: first row at top (largest y)
    y_positions = np.arange(n_terms - 1, -1, -1, dtype=float)

    # Precompute marker sizes across all plotted points for consistent scaling.
    # Cap -log10(FDR) at 10 when encoding marker area so permutation FDR == 0
    # (clipped to 1e-300) does not compress all other significant dots to min_size.
    if size_norm == "fdr":
        raw_sizes = np.column_stack(
            [
                np.minimum(
                    -np.log10(
                        work[f"fdr::{c}"].astype(float).clip(lower=1e-300, upper=1.0).to_numpy()
                    ),
                    10.0,
                )
                for c in conds
            ]
        )
        size_matrix, size_lo, size_hi = _compute_marker_sizes(
            raw_sizes, min_size=42.0, max_size=145.0
        )
    elif size_norm == "gene_set_size":
        gs_col = work["gene_set_size"].astype(float).to_numpy()
        raw_sizes = np.repeat(gs_col[:, None], len(conds), axis=1)
        size_matrix, size_lo, size_hi = _compute_marker_sizes(
            raw_sizes, min_size=42.0, max_size=145.0
        )
    else:
        size_matrix = np.full((n_terms, len(conds)), 72.0, dtype=float)
        size_lo, size_hi = 0.0, 0.0

    with _style_context_if(use_style, context):
        created = ax is None
        if created:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        else:
            fig = ax.figure

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.55, color="#CCCCCC", zorder=0)
        ax.set_axisbelow(True)

        if show_zero_line and (
            resolved_metric in {"nes", "signed_neg_log10_fdr"} or resolved_style == "delta"
        ):
            ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.75, zorder=1)

        if resolved_style == "dumbbell":
            c1, c2 = conds[0], conds[1]
            v1 = work[f"metric::{c1}"].astype(float).to_numpy()
            v2 = work[f"metric::{c2}"].astype(float).to_numpy()
            s1 = work[f"status::{c1}"].to_numpy()
            s2 = work[f"status::{c2}"].to_numpy()

            finite_all = np.concatenate([v1[np.isfinite(v1)], v2[np.isfinite(v2)]])
            x_span = float(np.ptp(finite_all)) if finite_all.size > 1 else 1.0
            if x_span <= 0:
                x_span = 1.0

            for i in range(n_terms):
                y = y_positions[i]
                x1, x2 = v1[i], v2[i]
                if np.isfinite(x1) and np.isfinite(x2):
                    diff = x2 - x1
                    line_color = (
                        _DELTA_UP_COLOR
                        if diff > 1e-9
                        else _DELTA_DOWN_COLOR
                        if diff < -1e-9
                        else _DELTA_NEUTRAL_COLOR
                    )
                    ax.plot(
                        [x1, x2],
                        [y, y],
                        color=line_color,
                        linewidth=(2.0) * _marker_scale(fontsize) ** 0.5,
                        alpha=0.72,
                        zorder=2,
                        solid_capstyle="round",
                    )
                    if show_arrows and abs(diff) > 0.06 * x_span:
                        mid_x = x1 + 0.58 * diff
                        ax.annotate(
                            "",
                            xy=(mid_x, y),
                            xytext=(x1 + 0.42 * diff, y),
                            arrowprops={
                                "arrowstyle": "-|>",
                                "color": line_color,
                                "lw": 1.3,
                                "mutation_scale": 10,
                                "shrinkA": 0,
                                "shrinkB": 0,
                            },
                            zorder=2.5,
                        )
                # Draw endpoint markers
                for col_idx, (xv, st, cname) in enumerate(((x1, s1[i], c1), (x2, s2[i], c2))):
                    if not np.isfinite(xv):
                        continue
                    is_sig = st in SIGNIFICANT_STATES
                    col_hex = cond_color_map[cname]
                    ax.scatter(
                        [xv],
                        [y],
                        s=float(size_matrix[i, col_idx]) * _marker_scale(fontsize),
                        facecolor=col_hex if is_sig else "#FFFFFF",
                        edgecolor=col_hex,
                        linewidth=(1.5 if not is_sig else 0.9) * _marker_scale(fontsize) ** 0.5,
                        zorder=3.5 if col_idx == 1 else 3.0,
                    )

            ax.set_xlabel(metric_label, fontsize=fontsize)
            default_title = f"Pathway Shift: {c1} vs {c2}"

        elif resolved_style == "dodged":
            n_c = len(conds)
            offsets = np.linspace(0.24, -0.24, n_c) if n_c > 1 else np.array([0.0])
            for c_idx, cname in enumerate(conds):
                vals = work[f"metric::{cname}"].astype(float).to_numpy()
                statuses = work[f"status::{cname}"].to_numpy()
                col_hex = cond_color_map[cname]
                for i in range(n_terms):
                    xv = vals[i]
                    if not np.isfinite(xv):
                        continue
                    yi = y_positions[i] + offsets[c_idx]
                    is_sig = statuses[i] in SIGNIFICANT_STATES
                    ax.plot(
                        [0.0, xv],
                        [yi, yi],
                        color=col_hex,
                        linewidth=(1.6) * _marker_scale(fontsize) ** 0.5,
                        alpha=0.65 if is_sig else 0.35,
                        zorder=2,
                    )
                    ax.scatter(
                        [xv],
                        [yi],
                        s=float(size_matrix[i, c_idx]) * _marker_scale(fontsize),
                        facecolor=col_hex if is_sig else "#FFFFFF",
                        edgecolor=col_hex,
                        linewidth=(1.4 if not is_sig else 0.8) * _marker_scale(fontsize) ** 0.5,
                        zorder=3,
                    )
            ax.set_xlabel(metric_label, fontsize=fontsize)
            default_title = f"Pathway Comparison ({' vs '.join(map(str, conds))})"

        else:  # delta
            c1, c2 = conds[0], conds[1]
            deltas = work["delta"].astype(float).to_numpy()
            s1 = work[f"status::{c1}"].to_numpy()
            s2 = work[f"status::{c2}"].to_numpy()
            any_sig = np.array(
                [(a in SIGNIFICANT_STATES) or (b in SIGNIFICANT_STATES) for a, b in zip(s1, s2)]
            )
            max_sz = size_matrix.max(axis=1)
            for i in range(n_terms):
                dv = deltas[i]
                y = y_positions[i]
                col_hex = (
                    _DELTA_UP_COLOR
                    if dv > 1e-9
                    else _DELTA_DOWN_COLOR
                    if dv < -1e-9
                    else _DELTA_NEUTRAL_COLOR
                )
                ax.plot(
                    [0.0, dv],
                    [y, y],
                    color=col_hex,
                    linewidth=(2.0) * _marker_scale(fontsize) ** 0.5,
                    alpha=0.75,
                    zorder=2,
                )
                ax.scatter(
                    [dv],
                    [y],
                    s=float(max_sz[i]) * _marker_scale(fontsize),
                    facecolor=col_hex if any_sig[i] else "#FFFFFF",
                    edgecolor=col_hex,
                    linewidth=(1.5 if not any_sig[i] else 0.9) * _marker_scale(fontsize) ** 0.5,
                    zorder=3,
                )
            ax.set_xlabel(f"Δ {metric_label} ({c2} − {c1})", fontsize=fontsize)
            default_title = f"Pathway Change: Δ({c2} − {c1})"

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=_sub_fs(fontsize, 0.5))
        ax.set_ylim(-0.7, n_terms - 0.3)

        # Optional right-side delta text annotations
        if show_delta and len(conds) == 2:
            x_lo, x_hi = ax.get_xlim()
            pad = 0.04 * (x_hi - x_lo if x_hi > x_lo else 1.0)
            ax.set_xlim(x_lo, x_hi + 3.2 * pad)
            for i in range(n_terms):
                dv = work["delta"].iloc[i]
                if np.isfinite(dv):
                    txt_col = (
                        _DELTA_UP_COLOR if dv > 0 else _DELTA_DOWN_COLOR if dv < 0 else "#555555"
                    )
                    ax.text(
                        x_hi + 0.5 * pad,
                        y_positions[i],
                        f"{dv:+.2f}",
                        va="center",
                        ha="left",
                        fontsize=_sub_fs(fontsize, 1.5),
                        color=txt_col,
                    )

        ax.set_title(default_title if title is None else title, fontsize=fontsize + 0.5, pad=6)

        # Build clean legend outside right
        handles = []
        if resolved_style in {"dumbbell", "dodged"}:
            for cname in conds:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor=cond_color_map[cname],
                        markeredgecolor=cond_color_map[cname],
                        markersize=7 * _marker_scale(fontsize) ** 0.5,
                        label=str(cname),
                    )
                )
        else:
            handles.extend(
                [
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color=_DELTA_UP_COLOR,
                        linewidth=(1.8) * _marker_scale(fontsize) ** 0.5,
                        markersize=6.5 * _marker_scale(fontsize) ** 0.5,
                        label=f"Higher in {conds[1]}",
                    ),
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color=_DELTA_DOWN_COLOR,
                        linewidth=(1.8) * _marker_scale(fontsize) ** 0.5,
                        markersize=6.5 * _marker_scale(fontsize) ** 0.5,
                        label=f"Higher in {conds[0]}",
                    ),
                ]
            )
        # Significance key
        p_label = "p" if p_type_resolved == "nominal" else "FDR"
        cutoff = comp.metadata.get("fdr_cutoff", 0.05)
        handles.extend(
            [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="#555555",
                    markeredgecolor="#555555",
                    markersize=6.5 * _marker_scale(fontsize) ** 0.5,
                    label=f"Sig ({p_label} ≤ {cutoff:g})",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="#FFFFFF",
                    markeredgecolor="#555555",
                    markeredgewidth=1.4,
                    markersize=6.5 * _marker_scale(fontsize) ** 0.5,
                    label="Not significant",
                ),
            ]
        )
        if size_norm is not None and size_hi > size_lo:
            s_title = f"−log10({p_label})" if size_norm == "fdr" else "Gene set size"
            handles.append(Line2D([0], [0], color="none", label=s_title))
            for v in np.linspace(size_lo, size_hi, 3):
                area = 42.0 + (v - size_lo) / (size_hi - size_lo) * (145.0 - 42.0)
                shown = f"{v:.1f}" if size_norm == "fdr" else f"{v:.0f}"
                if size_norm == "fdr" and v >= 10.0:
                    shown = "≥10"
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor="#BBBBBB",
                        markeredgecolor="none",
                        markersize=float(np.sqrt(area * _marker_scale(fontsize))),
                        label=shown,
                    )
                )

        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            fontsize=_sub_fs(fontsize, 1.2),
            borderaxespad=0.0,
        )

        if created:
            _use_constrained_layout(fig)
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)

    if return_data:
        out = work.reset_index()
        return fig, ax, out
    return fig, ax


def compare_enrichment_scatter(
    results,
    *,
    condition_order=None,
    conditions=None,
    terms=None,
    module=None,
    metric: str = "auto",
    color_by: str = "pattern",
    size_by: str | None = "fdr",
    top_n_labels: int = 10,
    label_by: str = "delta",
    show_diagonal: bool = True,
    show_zero_lines: bool = True,
    show_quadrant_counts: bool = True,
    show_corr: bool = True,
    repel_labels: bool = True,
    include_nonsignificant: bool = False,
    show_database: bool = False,
    max_label_len: int | None = 36,
    fdr_cutoff: float | None = None,
    p_type: str | None = None,
    figsize=(7.6, 6.4),
    dpi: int = 150,
    fontsize: float = 10,
    title: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
    context=None,
    return_data: bool = False,
    **prepare_kwargs,
):
    """Plot a 2D pathway comparison scatter (quadrant) plot across two timepoints.

    Places ``metric(T1)`` on the x-axis and ``metric(T2)`` on the y-axis so that
    persistent pathways lie near the diagonal ``y = x`` while timepoint-specific
    or reversed pathways stand out in off-diagonal regions.

    Parameters
    ----------
    results : EnrichmentComparison, TemporalEnrichmentResult, or mapping
        Prepared comparison or raw enrichment mapping.
    conditions : tuple of (str, str), optional
        Pair of conditions ``(x_cond, y_cond)``. Required if the comparison
        contains more than 2 conditions.
    terms : iterable, optional
        Explicit pathways to highlight and always label on the scatter plot.
    metric : {"auto", "nes", "neg_log10_fdr", "signed_neg_log10_fdr"}, default "auto"
        Quantity plotted on both axes.
    color_by : {"pattern", "delta", "database"}, default "pattern"
        Point coloring scheme. ``"pattern"`` uses ``PATTERN_COLORS`` consistent
        with ``compare_enrichment_map`` and ``enrich_sankey_plot``.
    size_by : {"fdr", "gene_set_size", None}, default "fdr"
        Optional marker size encoding.
    top_n_labels : int, default 10
        Number of top pathways to auto-label in addition to any ``terms`` passed.
    label_by : {"delta", "min_fdr", "both"}, default "delta"
        Ranking criterion for automatic text labels.
    show_diagonal : bool, default True
        Draw reference ``y = x`` dashed line.
    show_zero_lines : bool, default True
        Draw ``x = 0`` and ``y = 0`` reference lines for signed metrics (or
        ``-log10(fdr_cutoff)`` threshold lines for ORA).
    show_quadrant_counts : bool, default True
        Annotate pathway counts in each quadrant (signed metrics).
    show_corr : bool, default True
        Display Spearman rank correlation (``rho``) in the upper-left corner.
    return_data : bool, default False
        If True, return ``(fig, ax, scatter_df)``.
    """
    comp = _prepare_comparison_input(
        results,
        condition_order=condition_order,
        fdr_cutoff=fdr_cutoff,
        p_type=p_type,
        terms=None,  # Keep full background for scatter; terms are highlighted & labeled
        prepare_kwargs=prepare_kwargs,
    )
    if conditions is None:
        if len(comp.condition_order) != 2:
            raise ValueError(
                f"compare_enrichment_scatter requires 2 conditions (got {len(comp.condition_order)}: "
                f"{list(comp.condition_order)}). Pass conditions=(cond_x, cond_y)."
            )
        cond_pair = list(comp.condition_order)
    else:
        cond_pair = list(conditions)
        if len(cond_pair) != 2:
            raise ValueError("conditions must be a pair of 2 condition names (cond_x, cond_y)")

    keys, conds, resolved_metric, metric_df, fdr_df, status_df, meta = _extract_pathway_frame(
        comp,
        conditions=cond_pair,
        terms=None,
        module=module,
        metric=metric,
        include_nonsignificant=include_nonsignificant,
    )
    c1, c2 = conds[0], conds[1]

    color_norm = str(color_by).lower().strip()
    if color_norm not in {"pattern", "delta", "database"}:
        raise ValueError("color_by must be 'pattern', 'delta', or 'database'")
    label_norm = str(label_by).lower().strip()
    if label_norm not in {"delta", "min_fdr", "both"}:
        raise ValueError("label_by must be 'delta', 'min_fdr', or 'both'")
    size_norm = None if size_by is None else str(size_by).lower().strip()
    if size_norm in {"pval", "p_val", "neg_log10_fdr", "neg_log10_pval"}:
        size_norm = "fdr"
    if size_norm not in {None, "fdr", "gene_set_size"}:
        raise ValueError("size_by must be 'fdr', 'gene_set_size', or None")

    df = meta.copy()
    df["x"] = metric_df[c1].astype(float)
    df["y"] = metric_df[c2].astype(float)
    df["fdr_x"] = fdr_df[c1].astype(float)
    df["fdr_y"] = fdr_df[c2].astype(float)
    df["status_x"] = status_df[c1]
    df["status_y"] = status_df[c2]
    df["delta"] = df["y"] - df["x"]
    df["abs_delta"] = df["delta"].abs()

    df = df.loc[df["x"].notna() & df["y"].notna()].copy()
    if df.empty:
        raise ValueError("No pathways have finite metric values in both conditions to scatter-plot")

    # Identify explicitly requested terms for highlighting + guaranteed labeling
    term_filter = _normalize_terms_filter(terms)
    if term_filter is not None:
        df["is_highlighted"] = [
            _match_term_rank(db, tid, name, term_filter) is not None
            for (db, tid), name in zip(df.index, df["term_name"])
        ]
    else:
        df["is_highlighted"] = False

    figsize, dpi, fontsize, _ = _resolve_display_params(
        context,
        figsize=figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=None,
        default_figsize=(7.6, 6.4),
    )
    p_type_resolved = comp.metadata.get("p_type", "adj")
    metric_label = _metric_axis_label(resolved_metric, p_type_resolved)
    cutoff = comp.metadata.get("fdr_cutoff", 0.05)

    # Marker sizes (cap -log10(FDR) at 10 for balanced visual scaling)
    if size_norm == "fdr":
        best_fdr = np.nanmin(
            np.column_stack([df["fdr_x"].to_numpy(), df["fdr_y"].to_numpy()]), axis=1
        )
        size_vals = np.minimum(-np.log10(np.clip(best_fdr, 1e-300, 1.0)), 10.0)
        sizes, _, _ = _compute_marker_sizes(size_vals, min_size=26.0, max_size=110.0)
    elif size_norm == "gene_set_size":
        sizes, _, _ = _compute_marker_sizes(
            df["gene_set_size"].astype(float).to_numpy(), min_size=26.0, max_size=110.0
        )
    else:
        sizes = np.full(len(df), 50.0, dtype=float)

    with _style_context_if(use_style, context):
        created = ax is None
        if created:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        else:
            fig = ax.figure

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.45, color="#CCCCCC", zorder=0)
        ax.set_axisbelow(True)

        xv = df["x"].to_numpy()
        yv = df["y"].to_numpy()
        hi_mask = df["is_highlighted"].to_numpy()

        # Draw points
        cbar_mappable = None
        legend_handles = []
        if color_norm == "pattern":
            patterns_present = list(dict.fromkeys(df["pattern"].tolist()))
            for pat in patterns_present:
                mask = (df["pattern"] == pat).to_numpy()
                col = PATTERN_COLORS.get(pat, "#777777")
                is_bg = pat in {"Non-significant", "Incomplete observation"}
                ax.scatter(
                    xv[mask],
                    yv[mask],
                    s=sizes[mask] * _marker_scale(fontsize),
                    c=col,
                    alpha=0.45 if is_bg else 0.85,
                    edgecolor="#FFFFFF",
                    linewidth=0.5,
                    zorder=2 if is_bg else 3,
                )
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor=col,
                        markeredgecolor="#FFFFFF",
                        markersize=7 * _marker_scale(fontsize) ** 0.5,
                        label=pat,
                    )
                )
        elif color_norm == "database":
            dbs = list(dict.fromkeys(df.index.get_level_values(0).tolist()))
            db_colors = {
                d: _CONDITION_PALETTE[i % len(_CONDITION_PALETTE)] for i, d in enumerate(dbs)
            }
            for db in dbs:
                mask = df.index.get_level_values(0) == db
                col = db_colors[db]
                ax.scatter(
                    xv[mask],
                    yv[mask],
                    s=sizes[mask] * _marker_scale(fontsize),
                    c=col,
                    alpha=0.82,
                    edgecolor="#FFFFFF",
                    linewidth=0.5,
                    zorder=3,
                )
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor=col,
                        markeredgecolor="#FFFFFF",
                        markersize=7 * _marker_scale(fontsize) ** 0.5,
                        label=str(db),
                    )
                )
        else:  # delta continuous colorbar
            max_abs_d = float(np.nanmax(np.abs(df["delta"].to_numpy()))) or 1.0
            norm = TwoSlopeNorm(vmin=-max_abs_d, vcenter=0.0, vmax=max_abs_d)
            cbar_mappable = ax.scatter(
                xv,
                yv,
                s=sizes * _marker_scale(fontsize),
                c=df["delta"].to_numpy(),
                cmap=get_cmap("scat_BuRd"),
                norm=norm,
                alpha=0.85,
                edgecolor="#FFFFFF",
                linewidth=0.5,
                zorder=3,
            )

        # Highlight explicitly requested terms with crisp dark ring
        if hi_mask.any():
            ax.scatter(
                xv[hi_mask],
                yv[hi_mask],
                s=sizes[hi_mask] * 1.35 * _marker_scale(fontsize),
                facecolor="none",
                edgecolor="#111111",
                linewidth=(1.5) * _marker_scale(fontsize) ** 0.5,
                zorder=4,
            )

        # Independent padded axis limits so skewed distributions keep full breathing room
        x_lo, x_hi = float(np.nanmin(xv)), float(np.nanmax(xv))
        y_lo, y_hi = float(np.nanmin(yv)), float(np.nanmax(yv))
        x_span = x_hi - x_lo if x_hi > x_lo else 1.0
        y_span = y_hi - y_lo if y_hi > y_lo else 1.0
        x_pad = 0.10 * x_span
        y_pad = 0.12 * y_span
        if resolved_metric == "neg_log10_fdr":
            xlim = (max(0.0, x_lo - x_pad), x_hi + x_pad)
            ylim = (max(0.0, y_lo - y_pad), y_hi + y_pad)
        else:
            xlim = (x_lo - x_pad, x_hi + x_pad)
            ylim = (y_lo - y_pad, y_hi + y_pad)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

        if show_diagonal:
            d_lo = max(xlim[0], ylim[0])
            d_hi = min(xlim[1], ylim[1])
            if d_hi > d_lo:
                ax.plot(
                    [d_lo, d_hi],
                    [d_lo, d_hi],
                    linestyle="--",
                    color="#888888",
                    linewidth=0.9,
                    alpha=0.7,
                    zorder=1,
                )

        if show_zero_lines:
            if resolved_metric in {"nes", "signed_neg_log10_fdr"}:
                if ylim[0] < 0.0 < ylim[1]:
                    ax.axhline(
                        0.0, color="#555555", linestyle="-", linewidth=0.75, alpha=0.55, zorder=1
                    )
                if xlim[0] < 0.0 < xlim[1]:
                    ax.axvline(
                        0.0, color="#555555", linestyle="-", linewidth=0.75, alpha=0.55, zorder=1
                    )
            else:
                thr = -np.log10(max(cutoff, 1e-300))
                if ylim[0] < thr < ylim[1]:
                    ax.axhline(
                        thr, color="#777777", linestyle=":", linewidth=0.85, alpha=0.7, zorder=1
                    )
                if xlim[0] < thr < xlim[1]:
                    ax.axvline(
                        thr, color="#777777", linestyle=":", linewidth=0.85, alpha=0.7, zorder=1
                    )

        # Quadrants only exist on the plot when an axis crosses zero.
        crosses_zero = xlim[0] < 0 < xlim[1] or ylim[0] < 0 < ylim[1]
        if (
            show_quadrant_counts
            and crosses_zero
            and resolved_metric in {"nes", "signed_neg_log10_fdr"}
        ):
            q_pp = int(((xv > 0) & (yv > 0)).sum())
            q_np = int(((xv < 0) & (yv > 0)).sum())
            q_nn = int(((xv < 0) & (yv < 0)).sum())
            q_pn = int(((xv > 0) & (yv < 0)).sum())
            q_kw = {"fontsize": _sub_fs(fontsize, 1.8), "color": "#555555", "alpha": 0.85}
            ax.text(
                0.98, 0.97, f"Both + : {q_pp}", transform=ax.transAxes, ha="right", va="top", **q_kw
            )
            ax.text(
                0.02,
                0.97,
                f"{c1}− / {c2}+ : {q_np}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                **q_kw,
            )
            ax.text(
                0.02,
                0.02,
                f"Both − : {q_nn}",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                **q_kw,
            )
            ax.text(
                0.98,
                0.02,
                f"{c1}+ / {c2}− : {q_pn}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                **q_kw,
            )

        if show_corr and len(df) >= 3:
            rho = float(pd.Series(xv).corr(pd.Series(yv), method="spearman"))
            if np.isfinite(rho):
                y_pos = (
                    0.90 if (show_quadrant_counts and resolved_metric != "neg_log10_fdr") else 0.96
                )
                ax.text(
                    0.02,
                    y_pos,
                    f"Spearman ρ = {rho:.2f} (n={len(df)})",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=_sub_fs(fontsize, 1.5),
                    color="#222222",
                    bbox={
                        "boxstyle": "round,pad=0.25",
                        "facecolor": "#FFFFFF",
                        "edgecolor": "#DDDDDD",
                        "alpha": 0.85,
                    },
                )

        # Select points to label: always highlighted terms + top_n_labels
        to_label = set(df.index[df["is_highlighted"]].tolist())
        if top_n_labels and top_n_labels > 0:
            if label_norm == "delta":
                cand = df.sort_values("abs_delta", ascending=False).index[:top_n_labels]
            elif label_norm == "min_fdr":
                cand = df.sort_values("min_fdr", ascending=True).index[:top_n_labels]
            else:
                half = max(1, top_n_labels // 2)
                c_delta = list(df.sort_values("abs_delta", ascending=False).index[:half])
                c_fdr = list(df.sort_values("min_fdr", ascending=True).index[: top_n_labels - half])
                cand = c_delta + c_fdr
            to_label.update(cand)

        texts = []
        labelled = [k for k in df.index if k in to_label]  # reproducible order
        for k in labelled:
            row = df.loc[k]
            lbl = _format_term_label(
                k[0],
                k[1],
                row["term_name"],
                show_database=show_database,
                max_label_len=max_label_len,
            )
            t = ax.text(
                float(row["x"]),
                float(row["y"]),
                lbl,
                fontsize=_sub_fs(fontsize, 2.0),
                color="#111111",
                fontweight="bold" if row["is_highlighted"] else "normal",
                bbox={
                    "boxstyle": "round,pad=0.16",
                    "facecolor": "white",
                    "edgecolor": "#D1D5DB" if row["is_highlighted"] else "none",
                    "linewidth": 0.5,
                    "alpha": 0.84,
                },
                zorder=5,
            )
            texts.append(t)
        ax.set_xlabel(f"{c1} ({metric_label})", fontsize=fontsize)
        ax.set_ylabel(f"{c2} ({metric_label})", fontsize=fontsize)
        ax.set_title(
            f"Pathway Comparison: {c1} vs {c2}" if title is None else title,
            fontsize=fontsize + 1,
            pad=10,
        )

        if cbar_mappable is not None:
            cbar = fig.colorbar(cbar_mappable, ax=ax, shrink=0.72, pad=0.03)
            cbar.set_label(f"Δ {metric_label} ({c2} − {c1})", fontsize=_cbar_fs(fontsize))
        elif legend_handles:
            ax.legend(
                handles=legend_handles,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                frameon=False,
                fontsize=_sub_fs(fontsize, 1.4),
                borderaxespad=0.0,
            )

        if created:
            _use_constrained_layout(fig)
        if texts and repel_labels:
            areas = np.asarray(sizes, dtype=float) * _marker_scale(fontsize)
            by_term = dict(zip(df.index, areas))
            _maybe_repel_labels(
                texts, xv, yv, ax, label_repel=True, marker_areas=[by_term[k] for k in labelled]
            )
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)

    if return_data:
        return fig, ax, df.reset_index()
    return fig, ax


def temporal_enrichment_heatmap(
    results,
    *,
    condition_order=None,
    conditions=None,
    terms=None,
    module=None,
    top_n: int | None = 30,
    metric: str = "auto",
    group_by: str | None = "auto",
    show_significance: bool = True,
    show_values: bool = False,
    value_fmt: str = ".2f",
    cmap=None,
    vmin: float | None = None,
    vmax: float | None = None,
    center: float | None = 0.0,
    show_database: bool = False,
    max_label_len: int | None = 45,
    fdr_cutoff: float | None = None,
    p_type: str | None = None,
    figsize=None,
    dpi: int = 150,
    fontsize: float = 10,
    title: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
    context=None,
    return_data: bool = False,
    **prepare_kwargs,
):
    """Plot a temporal pathway enrichment heatmap grouped by dynamic pattern.

    Works seamlessly for 2, 3, or more timepoints. Rows can be automatically
    grouped by temporal trajectory pattern (e.g. *Persistent positive*,
    *Early positive*, *Late positive*, *Reversal*) with a left-side color strip
    and block separators, while cells display enrichment scores and significance
    stars (``*``, ``**``, ``***``).

    Parameters
    ----------
    results : EnrichmentComparison, TemporalEnrichmentResult, or mapping
        Prepared comparison or raw enrichment mapping.
    condition_order : sequence of str, optional
        Canonical condition order when preparing from raw results.
    conditions : sequence of str, optional
        Subset/order of conditions to include as columns.
    terms : iterable, optional
        Explicit pathways to display. When provided and ``group_by="auto"``,
        preserves the user-specified order without regrouping.
    top_n : int or None, default 30
        Maximum number of pathways to show when ``terms`` is not supplied.
    metric : {"auto", "nes", "neg_log10_fdr", "signed_neg_log10_fdr"}, default "auto"
        Quantity encoded by cell color.
    group_by : {"auto", "pattern", "module", "database", None}, default "auto"
        Row grouping strategy. ``"auto"`` uses ``None`` when ``terms`` is
        explicitly provided and ``"pattern"`` otherwise.
    show_significance : bool, default True
        Overlay ``*`` (≤ fdr_cutoff), ``**`` (≤ 0.01), ``***`` (≤ 0.001) on cells.
    show_values : bool, default False
        Print numeric metric values inside cells.
    return_data : bool, default False
        If True, return ``(fig, ax, data_dict)`` with ``metric_matrix``,
        ``fdr_matrix``, and ``row_metadata``.
    """
    comp = _prepare_comparison_input(
        results,
        condition_order=condition_order,
        fdr_cutoff=fdr_cutoff,
        p_type=p_type,
        terms=terms,
        prepare_kwargs=prepare_kwargs,
    )
    keys, conds, resolved_metric, metric_df, fdr_df, status_df, meta = _extract_pathway_frame(
        comp,
        conditions=conditions,
        terms=terms,
        module=module,
        metric=metric,
    )

    if group_by == "auto":
        resolved_group = None if terms is not None else "pattern"
    elif group_by is None:
        resolved_group = None
    else:
        resolved_group = str(group_by).lower().strip()
        if resolved_group not in {"pattern", "module", "database"}:
            raise ValueError("group_by must be 'auto', 'pattern', 'module', 'database', or None")

    if resolved_group == "module" and "module" not in meta.columns:
        raise ValueError(
            "group_by='module' requires a comparison with a built network (call comp.with_network())"
        )

    work = meta.copy()
    work["max_abs"] = metric_df[conds].abs().max(axis=1)
    work["delta"] = metric_df[conds[-1]] - metric_df[conds[0]]

    if terms is None and top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer or None")
        work = work.iloc[:top_n]

    if work.empty:
        raise ValueError("No pathways available to plot")

    # Sort rows by group
    if resolved_group == "pattern":
        order_map = {p: i for i, p in enumerate(_PATTERN_ORDER)}
        work["_grp_ord"] = work["pattern"].map(lambda p: order_map.get(p, 99))
        work = work.sort_values(
            ["_grp_ord", "max_abs", "min_fdr"],
            ascending=[True, False, True],
            kind="stable",
            na_position="last",
        ).drop(columns=["_grp_ord"])
        group_labels = work["pattern"].tolist()
    elif resolved_group == "module":
        work = work.sort_values(
            ["module", "max_abs", "min_fdr"],
            ascending=[True, False, True],
            kind="stable",
            na_position="last",
        )
        if "module_name" in work.columns:
            group_labels = [
                f"{m if str(m).startswith('M') else f'M{m}'}: {mn}" if pd.notna(m) else "Unassigned"
                for m, mn in zip(work["module"], work["module_name"])
            ]
        else:
            group_labels = [
                f"{m if str(m).startswith('M') else f'Module {m}'}" if pd.notna(m) else "Unassigned"
                for m in work["module"]
            ]
    elif resolved_group == "database":
        work["_db"] = work.index.get_level_values(0)
        work = work.sort_values(
            ["_db", "max_abs", "min_fdr"],
            ascending=[True, False, True],
            kind="stable",
            na_position="last",
        )
        group_labels = work["_db"].tolist()
        work = work.drop(columns=["_db"])
    else:
        group_labels = None

    ordered_keys = list(work.index)
    mat = metric_df.reindex(ordered_keys)[conds].astype(float).to_numpy()
    fdr_mat = fdr_df.reindex(ordered_keys)[conds].astype(float).to_numpy()

    row_labels = [
        _format_term_label(db, tid, name, show_database=show_database, max_label_len=max_label_len)
        for (db, tid), name in zip(work.index, work["term_name"])
    ]

    n_rows, n_cols = mat.shape
    max_lbl_chars = max((len(lbl) for lbl in row_labels), default=20)
    label_width_in = min(4.6, max(1.8, 0.085 * max_lbl_chars))
    cells_width_in = max(2.2, 1.15 * n_cols)
    right_panel_in = 2.6 if group_labels is not None else 1.2
    default_w = label_width_in + cells_width_in + right_panel_in
    default_h = max(4.0, min(16.0, 0.44 * n_rows + 1.8))
    figsize, dpi, fontsize, _ = _resolve_display_params(
        context,
        figsize=(default_w, default_h) if figsize is None else figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=None,
        default_figsize=(default_w, default_h),
    )
    if _is_journal_context(context):
        shrink = float(fontsize) / 10.0
        label_width_in *= shrink * 0.8  # Arial runs narrower than the DejaVu estimate
        right_panel_in *= shrink

    p_type_resolved = comp.metadata.get("p_type", "adj")
    metric_label = _metric_axis_label(resolved_metric, p_type_resolved)
    cutoff = comp.metadata.get("fdr_cutoff", 0.05)

    # Colormap & normalization
    is_diverging = resolved_metric in {"nes", "signed_neg_log10_fdr"}
    cmap_obj: Colormap
    if cmap is None:
        if is_diverging:
            cmap_obj = LinearSegmentedColormap.from_list(
                "scatrans_div", ["#2E6DA4", "#F7F8FA", "#C84343"]
            )
        else:
            cmap_obj = get_cmap("scat_YlOrRd").copy()
    else:
        cmap_obj = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap
    if hasattr(cmap_obj, "with_extremes"):
        cmap_obj = cmap_obj.with_extremes(bad="#ECEEF0")
    else:
        cmap_obj.set_bad(color="#ECEEF0")

    finite_vals = mat[np.isfinite(mat)]
    if finite_vals.size == 0:
        raise ValueError("Metric matrix contains no finite values to plot")

    norm: Normalize
    if is_diverging:
        c_val = 0.0 if center is None else float(center)
        max_abs = float(np.nanmax(np.abs(finite_vals - c_val))) or 1.0
        lo = c_val - max_abs if vmin is None else float(vmin)
        hi = c_val + max_abs if vmax is None else float(vmax)
        if lo < c_val < hi:
            norm = TwoSlopeNorm(vmin=lo, vcenter=c_val, vmax=hi)
        else:
            norm = Normalize(vmin=lo, vmax=hi)
    else:
        lo = 0.0 if vmin is None else float(vmin)
        hi = float(np.nanmax(finite_vals)) if vmax is None else float(vmax)
        if hi <= lo:
            hi = lo + 1.0
        norm = Normalize(vmin=lo, vmax=hi)

    with _style_context_if(use_style, context):
        created = ax is None
        if created:
            # Reserve explicit margins so long row labels & right-side colorbar/legend
            # never compress the heatmap cells into a narrow sliver.
            fig = plt.figure(figsize=figsize, dpi=dpi)
            left_frac = min(0.50, max(0.22, label_width_in / figsize[0]))
            right_frac = max(left_frac + 0.22, 1.0 - (right_panel_in / figsize[0]))
            ax = fig.add_axes((left_frac, 0.09, right_frac - left_frac, 0.80))
        else:
            fig = ax.figure

        masked = np.ma.masked_invalid(mat)
        im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, norm=norm, interpolation="nearest")

        # Subtle cell gridlines
        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels([str(c) for c in conds], fontsize=fontsize)
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(row_labels, fontsize=_sub_fs(fontsize, 0.8))
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.1)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Cell annotations: stars and/or values, plus subtle x for missing
        for r in range(n_rows):
            for c in range(n_cols):
                val = mat[r, c]
                if not np.isfinite(val):
                    ax.text(
                        c,
                        r,
                        "×",
                        ha="center",
                        va="center",
                        fontsize=_sub_fs(fontsize, 1.5),
                        color="#9AA0A6",
                    )
                    continue
                rgba = cmap_obj(norm(val))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                txt_color = "#FFFFFF" if luminance < 0.52 else "#1A1A1A"

                stars = _significance_stars(fdr_mat[r, c], cutoff) if show_significance else ""
                if show_values and stars:
                    cell_text = f"{format(val, value_fmt)} {stars}"
                elif show_values:
                    cell_text = format(val, value_fmt)
                else:
                    cell_text = stars

                if cell_text:
                    ax.text(
                        c,
                        r,
                        cell_text,
                        ha="center",
                        va="center",
                        fontsize=max(fontsize - (1.8 if show_values else 0.5), 7.0),
                        color=txt_color,
                        fontweight="bold" if (stars and not show_values) else "normal",
                    )

        # Group separators & right-side color strip
        group_legend_handles = []
        if group_labels is not None:
            unique_groups = list(dict.fromkeys(group_labels))
            if resolved_group == "pattern":
                grp_colors = {g: PATTERN_COLORS.get(g, "#888888") for g in unique_groups}
            else:
                grp_colors = {
                    g: _CONDITION_PALETTE[i % len(_CONDITION_PALETTE)]
                    for i, g in enumerate(unique_groups)
                }

            # Draw thin colored annotation strip cleanly right next to the last column
            strip_x0 = n_cols - 0.44
            strip_w = 0.12
            ax.set_xlim(-0.5, n_cols - 0.5 + 0.22)
            for r, g in enumerate(group_labels):
                ax.add_patch(
                    plt.Rectangle(
                        (strip_x0, r - 0.48),
                        strip_w,
                        0.96,
                        facecolor=grp_colors[g],
                        edgecolor="none",
                        clip_on=False,
                        zorder=4,
                    )
                )
            # Horizontal dividers between groups
            for r in range(1, n_rows):
                if group_labels[r] != group_labels[r - 1]:
                    ax.axhline(
                        r - 0.5,
                        color="#222222",
                        linewidth=(1.3) * _marker_scale(fontsize) ** 0.5,
                        zorder=5,
                    )

            for g in unique_groups:
                group_legend_handles.append(
                    Patch(facecolor=grp_colors[g], edgecolor="none", label=str(g))
                )

        if created:
            pos = ax.get_position()
            # Place colorbar on the right panel (lower half if group legend is above, else centered)
            cbar_x = pos.x1 + 0.025
            cbar_w = min(0.024, 0.22 / figsize[0])
            if group_legend_handles:
                ax.legend(
                    handles=group_legend_handles,
                    title=resolved_group.capitalize() if resolved_group else None,
                    loc="upper left",
                    bbox_to_anchor=(1.04, 1.0),
                    frameon=False,
                    fontsize=_sub_fs(fontsize, 1.4),
                    title_fontsize=_sub_fs(fontsize, 0.8),
                    borderaxespad=0.0,
                )
                cbar_h = min(0.36, pos.height * 0.48)
                cbar_y = pos.y0 + 0.02
            else:
                cbar_h = pos.height * 0.65
                cbar_y = pos.y0 + 0.17 * pos.height
            cax = fig.add_axes((cbar_x, cbar_y, cbar_w, cbar_h))
            cbar = fig.colorbar(im, cax=cax)
        else:
            cbar = fig.colorbar(im, ax=ax, shrink=0.65, pad=0.04, fraction=0.045)
            if group_legend_handles:
                ax.legend(
                    handles=group_legend_handles,
                    title=resolved_group.capitalize() if resolved_group else None,
                    loc="upper left",
                    bbox_to_anchor=(1.22, 1.0),
                    frameon=False,
                    fontsize=_sub_fs(fontsize, 1.5),
                    title_fontsize=_sub_fs(fontsize, 1.0),
                    borderaxespad=0.0,
                )
        cbar.set_label(metric_label, fontsize=_cbar_fs(fontsize))

        p_label = "p" if p_type_resolved == "nominal" else "FDR"
        subtitle = f"  (* {p_label}≤{cutoff:g}, ** ≤0.01, *** ≤0.001)" if show_significance else ""
        default_title = f"Temporal Enrichment Heatmap{subtitle}"
        ax.set_title(default_title if title is None else title, fontsize=fontsize + 0.5, pad=10)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)

    if return_data:
        return (
            fig,
            ax,
            {
                "metric_matrix": metric_df.reindex(ordered_keys)[conds],
                "fdr_matrix": fdr_df.reindex(ordered_keys)[conds],
                "status_matrix": status_df.reindex(ordered_keys)[conds],
                "row_metadata": work.reset_index(),
            },
        )
    return fig, ax


def _format_module_label(
    row: pd.Series,
    *,
    label_style: str = "keywords",
    show_count: bool = True,
    show_module_id: bool = False,
    max_label_len: int | None = 44,
) -> str:
    mod_id = str(row["module_id"])
    kw = str(row.get("keywords", "") or "").strip()
    mod_name = str(row.get("module_name", "") or "").strip()
    rep = str(row.get("representative_term", "") or "").strip()
    if label_style == "keywords":
        core = kw or mod_name or rep
    elif label_style == "representative":
        core = rep or mod_name or kw
    elif label_style == "module_name":
        core = mod_name or kw or rep
    else:  # "both"
        core = (
            f"{kw} ({rep})" if kw and rep and kw.lower() != rep.lower() else (mod_name or rep or kw)
        )
    suffix = f" (n={int(row['n_terms'])})" if show_count else ""
    prefix = f"{mod_id}: " if show_module_id else ""
    if max_label_len is not None:
        budget = max(max_label_len - len(prefix) - len(suffix), 8)
        core = _truncate_label(core, budget)
    return f"{prefix}{core}{suffix}"


def compare_module_plot(
    results,
    *,
    condition_order=None,
    conditions=None,
    top_n: int | None = 18,
    min_module_size: int = 2,
    metric: str = "auto",
    agg: str = "median",
    style: str = "auto",
    sort_by: str = "pattern",
    show_iqr: bool = True,
    show_composition: bool = True,
    show_delta: bool = True,
    label_style: str = "keywords",
    show_module_id: bool = False,
    max_label_len: int | None = 44,
    sig_frac_cutoff: float = 0.25,
    condition_colors=None,
    cmap=None,
    network_kwargs=None,
    fdr_cutoff: float | None = None,
    p_type: str | None = None,
    figsize=None,
    dpi: int = 150,
    fontsize: float = 9.5,
    title: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
    context=None,
    return_data: bool = False,
    **prepare_kwargs,
):
    """Compare functional pathway modules across timepoints.

    Summarizes hundreds or thousands of redundant GO/KEGG pathways into
    coherent functional modules (via :meth:`EnrichmentComparison.summarize_modules`)
    and renders a publication-ready module-level temporal comparison:

    - **2 timepoints** (``style="dumbbell"``, default): paired dumbbell-bubble
      plot showing ``T1 -> T2`` shift for each module, optional within-module
      IQR whiskers across member terms, bubble area proportional to the fraction
      of significant member terms, and an aligned right-hand stacked bar showing
      each module's internal temporal pattern breakdown (Persistent / Early /
      Late / Reversal / NS).
    - **3+ timepoints** (``style="dotplot"``, default): Module x Timepoint
      bubble matrix encoding module score by color and significant term fraction
      by size, with an optional aligned term-composition sidebar.

    Parameters
    ----------
    results : EnrichmentComparison, TemporalEnrichmentResult, or mapping
        Prepared comparison (with or without a prebuilt network) or raw
        enrichment mapping.
    top_n : int or None, default 18
        Maximum number of modules to display (ranked by size and score).
    min_module_size : int, default 2
        Minimum number of pathways required for a module to be displayed.
    metric : {"auto", "nes", "neg_log10_fdr", "signed_neg_log10_fdr"}, default "auto"
        Per-term statistic aggregated within each module.
    agg : {"median", "mean", "max_abs"}, default "median"
        Aggregation function across member pathways in each module.
    style : {"auto", "dumbbell", "dotplot"}, default "auto"
        ``"auto"`` uses ``"dumbbell"`` for 2 conditions and ``"dotplot"`` for 3+.
    sort_by : {"pattern", "delta", "n_terms", "score"}, default "pattern"
        Module row ordering strategy.
    show_iqr : bool, default True
        In dumbbell mode, overlay translucent horizontal IQR whiskers showing
        the 25th--75th percentile spread across member terms in each module.
    show_composition : bool, default True
        Add an aligned right-hand stacked bar panel showing each module's
        internal term-level temporal pattern counts (only when ``ax is None``).
    label_style : {"keywords", "representative", "module_name", "both"}, default "keywords"
        How module rows are labeled.
    return_data : bool, default False
        If True, return ``(fig, ax, details_dict)``.
    """
    comp = _prepare_comparison_input(
        results,
        condition_order=condition_order,
        fdr_cutoff=fdr_cutoff,
        p_type=p_type,
        terms=None,
        prepare_kwargs=prepare_kwargs,
    )
    mod_df, details = comp.summarize_modules(
        conditions=conditions,
        metric=metric,
        agg=agg,
        min_module_size=min_module_size,
        sig_frac_cutoff=sig_frac_cutoff,
        auto_network=True,
        network_kwargs=network_kwargs,
        return_details=True,
    )
    conds = list(details["conditions"])
    resolved_metric = details["metric"]
    score_mat = details["score_matrix"]
    lo_mat = details["iqr_low_matrix"]
    hi_mat = details["iqr_high_matrix"]
    frac_mat = details["frac_sig_matrix"]
    status_mat = details["status_matrix"]
    pat_counts = details["pattern_counts"]

    style_norm = str(style).lower().strip()
    if style_norm not in {"auto", "dumbbell", "dotplot"}:
        raise ValueError("style must be 'auto', 'dumbbell', or 'dotplot'")
    resolved_style = (
        ("dumbbell" if len(conds) == 2 else "dotplot") if style_norm == "auto" else style_norm
    )
    if resolved_style == "dumbbell" and len(conds) != 2:
        raise ValueError(
            f"style='dumbbell' requires exactly 2 conditions (got {len(conds)}: {conds}). "
            "Pass conditions=(t1, t2) or use style='dotplot'."
        )
    sort_norm = str(sort_by).lower().strip()
    if sort_norm not in {"pattern", "delta", "n_terms", "score"}:
        raise ValueError("sort_by must be 'pattern', 'delta', 'n_terms', or 'score'")
    label_norm = str(label_style).lower().strip()
    if label_norm not in {"keywords", "representative", "module_name", "both"}:
        raise ValueError(
            "label_style must be 'keywords', 'representative', 'module_name', or 'both'"
        )

    work = mod_df.copy()
    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer or None")
        work = work.iloc[:top_n].copy()

    if sort_norm == "pattern":
        order_map = {p: i for i, p in enumerate(_PATTERN_ORDER)}
        work["_pat_ord"] = work["dominant_pattern"].map(lambda p: order_map.get(p, 99))
        work = work.sort_values(
            ["_pat_ord", "max_abs_score", "n_terms"],
            ascending=[True, False, False],
            kind="stable",
        ).drop(columns=["_pat_ord"])
    elif sort_norm == "delta" and "abs_delta" in work.columns:
        work = work.sort_values(["abs_delta", "n_terms"], ascending=[False, False], kind="stable")
    elif sort_norm == "n_terms":
        work = work.sort_values(
            ["n_terms", "max_abs_score"], ascending=[False, False], kind="stable"
        )
    else:
        work = work.sort_values(
            ["max_abs_score", "n_terms"], ascending=[False, False], kind="stable"
        )

    work = work.reset_index(drop=True)
    mod_ids = list(work["module_id"])
    n_rows = len(mod_ids)
    labels = [
        _format_module_label(
            work.iloc[i],
            label_style=label_norm,
            show_module_id=show_module_id,
            max_label_len=max_label_len,
        )
        for i in range(n_rows)
    ]

    use_comp_panel = bool(show_composition and ax is None)
    p_type_resolved = comp.metadata.get("p_type", "adj")
    metric_label = f"Module {agg} {_metric_axis_label(resolved_metric, p_type_resolved)}"
    cond_cmap = _resolve_condition_colors(conds, condition_colors)

    if figsize is None:
        base_h = max(4.2, min(14.0, 0.48 * n_rows + 2.0))
        max_lbl = max((len(s) for s in labels), default=20)
        if resolved_style == "dumbbell":
            base_w = min(13.5, max(8.2, 0.085 * max_lbl + (6.8 if use_comp_panel else 5.2)))
        else:
            base_w = min(
                13.5,
                max(7.5, 0.085 * max_lbl + 0.9 * len(conds) + (3.6 if use_comp_panel else 2.2)),
            )
        figsize = (base_w, base_h)
        auto_size = figsize
    else:
        auto_size = (0.0, 0.0)  # explicit size: never rescale

    figsize, dpi, fontsize, _ = _resolve_display_params(
        context,
        figsize=figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=None,
        default_figsize=auto_size,
        default_fontsize=9.5,
    )

    with _style_context_if(use_style, context):
        created = ax is None
        ax_comp = None
        if created:
            if use_comp_panel:
                fig, (ax, ax_comp) = plt.subplots(
                    1,
                    2,
                    figsize=figsize,
                    dpi=dpi,
                    sharey=True,
                    gridspec_kw={"width_ratios": [3.2, 1.15], "wspace": 0.06},
                )
            else:
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        else:
            fig = ax.figure

        y_pos = np.arange(n_rows, dtype=float)
        # Subtle alternating band & pattern group separators
        for yi in range(n_rows):
            if yi % 2 == 1:
                ax.axhspan(yi - 0.5, yi + 0.5, color="#F7F8FA", zorder=0, lw=0)
                if ax_comp is not None:
                    ax_comp.axhspan(yi - 0.5, yi + 0.5, color="#F7F8FA", zorder=0, lw=0)

        if sort_norm == "pattern" and n_rows > 1:
            pats = work["dominant_pattern"].tolist()
            for idx in range(1, n_rows):
                if pats[idx] != pats[idx - 1]:
                    ax.axhline(idx - 0.5, color="#CFD4DC", linestyle="-", linewidth=0.9, zorder=1)
                    if ax_comp is not None:
                        ax_comp.axhline(
                            idx - 0.5, color="#CFD4DC", linestyle="-", linewidth=0.9, zorder=1
                        )

        if resolved_style == "dumbbell":
            c1, c2 = conds[0], conds[1]
            x1 = score_mat.loc[mod_ids, c1].to_numpy(dtype=float)
            x2 = score_mat.loc[mod_ids, c2].to_numpy(dtype=float)
            fr1 = frac_mat.loc[mod_ids, c1].to_numpy(dtype=float)
            fr2 = frac_mat.loc[mod_ids, c2].to_numpy(dtype=float)
            st1 = status_mat.loc[mod_ids, c1].to_numpy()
            st2 = status_mat.loc[mod_ids, c2].to_numpy()

            # Compute data span for clean margins & annotations
            all_x = [x1, x2]
            if show_iqr:
                lo1 = lo_mat.loc[mod_ids, c1].to_numpy(dtype=float)
                hi1 = hi_mat.loc[mod_ids, c1].to_numpy(dtype=float)
                lo2 = lo_mat.loc[mod_ids, c2].to_numpy(dtype=float)
                hi2 = hi_mat.loc[mod_ids, c2].to_numpy(dtype=float)
                all_x.extend([lo1, hi1, lo2, hi2])
            flat_x = np.concatenate([a[np.isfinite(a)] for a in all_x if np.isfinite(a).any()])
            xmin = float(flat_x.min()) if flat_x.size else -1.0
            xmax = float(flat_x.max()) if flat_x.size else 1.0
            span = max(xmax - xmin, 1e-6)

            if resolved_metric in {"nes", "signed_neg_log10_fdr"}:
                ax.axvline(0.0, color="#9AA0A6", linestyle="--", linewidth=0.9, zorder=1)

            # Optional IQR whiskers (slightly offset vertically for T1 vs T2)
            if show_iqr:
                for i in range(n_rows):
                    if np.isfinite(lo1[i]) and np.isfinite(hi1[i]) and hi1[i] > lo1[i]:
                        ax.plot(
                            [lo1[i], hi1[i]],
                            [y_pos[i] - 0.14, y_pos[i] - 0.14],
                            color=cond_cmap[c1],
                            alpha=0.35,
                            linewidth=(2.2) * _marker_scale(fontsize) ** 0.5,
                            solid_capstyle="round",
                            zorder=2,
                        )
                    if np.isfinite(lo2[i]) and np.isfinite(hi2[i]) and hi2[i] > lo2[i]:
                        ax.plot(
                            [lo2[i], hi2[i]],
                            [y_pos[i] + 0.14, y_pos[i] + 0.14],
                            color=cond_cmap[c2],
                            alpha=0.35,
                            linewidth=(2.2) * _marker_scale(fontsize) ** 0.5,
                            solid_capstyle="round",
                            zorder=2,
                        )

            # Directional connectors
            for i in range(n_rows):
                if np.isfinite(x1[i]) and np.isfinite(x2[i]):
                    dx = x2[i] - x1[i]
                    col = (
                        _DELTA_UP_COLOR
                        if dx > 1e-6
                        else (_DELTA_DOWN_COLOR if dx < -1e-6 else _DELTA_NEUTRAL_COLOR)
                    )
                    if abs(dx) > 0.03 * span:
                        ax.annotate(
                            "",
                            xy=(x2[i], y_pos[i]),
                            xytext=(x1[i], y_pos[i]),
                            arrowprops={
                                "arrowstyle": "-|>,head_length=0.45,head_width=0.22",
                                "color": col,
                                "lw": 1.6,
                                "alpha": 0.78,
                                "shrinkA": 4,
                                "shrinkB": 5,
                            },
                            zorder=3,
                        )
                    else:
                        ax.plot(
                            [x1[i], x2[i]],
                            [y_pos[i], y_pos[i]],
                            color=col,
                            lw=(1.6) * _marker_scale(fontsize) ** 0.5,
                            alpha=0.75,
                            zorder=3,
                        )
                    if show_delta:
                        anchor = max(x1[i], x2[i])
                        if show_iqr:
                            hi_cand = [anchor]
                            if np.isfinite(hi1[i]):
                                hi_cand.append(hi1[i])
                            if np.isfinite(hi2[i]):
                                hi_cand.append(hi2[i])
                            anchor = max(hi_cand)
                        ax.text(
                            anchor + 0.025 * span,
                            y_pos[i],
                            f"{dx:+.2f}",
                            va="center",
                            ha="left",
                            fontsize=_sub_fs(fontsize, 2.0),
                            color=col,
                            fontweight="semibold",
                            zorder=5,
                        )

            # Paired bubbles: area proportional to fraction of significant member terms
            s1 = 42.0 + 165.0 * np.clip(fr1, 0.0, 1.0)
            s2 = 42.0 + 165.0 * np.clip(fr2, 0.0, 1.0)
            for vals, sizes, sts, col in (
                (x1, s1, st1, cond_cmap[c1]),
                (x2, s2, st2, cond_cmap[c2]),
            ):
                fin = np.isfinite(vals)
                sig_mask = fin & np.isin(sts, SIGNIFICANT_STATES)
                ns_mask = fin & (~sig_mask)
                if sig_mask.any():
                    ax.scatter(
                        vals[sig_mask],
                        y_pos[sig_mask],
                        s=sizes[sig_mask] * _marker_scale(fontsize),
                        color=col,
                        edgecolors="white",
                        linewidths=0.9,
                        zorder=4,
                    )
                if ns_mask.any():
                    ax.scatter(
                        vals[ns_mask],
                        y_pos[ns_mask],
                        s=sizes[ns_mask] * _marker_scale(fontsize),
                        facecolors="white",
                        edgecolors=col,
                        linewidths=1.4,
                        zorder=4,
                    )

            right_pad = 0.16 * span if show_delta else 0.08 * span
            ax.set_xlim(xmin - 0.08 * span, xmax + right_pad)
            ax.set_xlabel(metric_label, fontsize=fontsize)
            ax.grid(axis="x", linestyle=":", alpha=0.4, zorder=0)

            legend_handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=cond_cmap[c1],
                    markersize=7.5 * _marker_scale(fontsize) ** 0.5,
                    label=str(c1),
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=cond_cmap[c2],
                    markersize=7.5 * _marker_scale(fontsize) ** 0.5,
                    label=str(c2),
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="#555555",
                    markersize=5.0 * _marker_scale(fontsize) ** 0.5,
                    label="25% sig",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="#555555",
                    markersize=9.5 * _marker_scale(fontsize) ** 0.5,
                    label="100% sig",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="white",
                    markeredgecolor="#555555",
                    markeredgewidth=1.3,
                    markersize=6.5 * _marker_scale(fontsize) ** 0.5,
                    label="NS",
                ),
            ]
            ax.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=len(legend_handles),
                frameon=False,
                fontsize=_sub_fs(fontsize, 1.5),
                handletextpad=0.35,
                columnspacing=0.9,
            )
        else:
            # 3+ timepoints (or explicit dotplot): Module x Timepoint bubble matrix
            vals_2d = score_mat.loc[mod_ids, conds].to_numpy(dtype=float)
            fracs_2d = frac_mat.loc[mod_ids, conds].to_numpy(dtype=float)
            st_2d = status_mat.loc[mod_ids, conds].to_numpy()
            fin_vals = vals_2d[np.isfinite(vals_2d)]
            norm: Normalize
            if resolved_metric in {"nes", "signed_neg_log10_fdr"}:
                lim = max(float(np.abs(fin_vals).max()), 1e-6) if fin_vals.size else 1.0
                norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
                resolved_cmap = (
                    get_cmap("scat_BuRd")
                    if cmap is None
                    else (get_cmap(cmap) if isinstance(cmap, str) else cmap)
                )
            else:
                vmax_val = max(float(fin_vals.max()), 1.0) if fin_vals.size else 1.0
                norm = Normalize(vmin=0.0, vmax=vmax_val)
                resolved_cmap = (
                    get_cmap("scat_YlOrRd")
                    if cmap is None
                    else (get_cmap(cmap) if isinstance(cmap, str) else cmap)
                )

            sc_mappable = None
            for ci in range(len(conds)):
                col_v = vals_2d[:, ci]
                col_f = fracs_2d[:, ci]
                col_s = st_2d[:, ci]
                fin = np.isfinite(col_v)
                sizes = 45.0 + 210.0 * np.clip(col_f, 0.0, 1.0)
                edges = np.where(np.isin(col_s, SIGNIFICANT_STATES), "#1F2933", "#B0B7C3")
                lws = np.where(np.isin(col_s, SIGNIFICANT_STATES), 1.3, 0.8)
                sc_mappable = ax.scatter(
                    np.full(fin.sum(), ci, dtype=float),
                    y_pos[fin],
                    c=col_v[fin],
                    s=sizes[fin] * _marker_scale(fontsize),
                    cmap=resolved_cmap,
                    norm=norm,
                    edgecolors=edges[fin],
                    linewidths=lws[fin],
                    zorder=4,
                )
            ax.set_xticks(np.arange(len(conds)))
            ax.set_xticklabels([str(c) for c in conds], fontsize=fontsize)
            ax.set_xlim(-0.6, len(conds) - 0.4)
            ax.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
            if sc_mappable is not None:
                cbar = fig.colorbar(
                    sc_mappable,
                    ax=ax,
                    orientation="horizontal",
                    pad=0.10,
                    fraction=0.045,
                    aspect=28,
                )
                cbar.set_label(metric_label, fontsize=_cbar_fs(fontsize))

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=_sub_fs(fontsize, 0.5))
        ax.set_ylim(-0.6, n_rows - 0.4)
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Right-hand aligned panel: per-module internal term pattern breakdown
        if ax_comp is not None:
            present_pats = [
                p
                for p in _PATTERN_ORDER
                if p in pat_counts.columns and pat_counts.loc[mod_ids, p].sum() > 0
            ]
            other_pats = [
                p
                for p in pat_counts.columns
                if p not in present_pats and pat_counts.loc[mod_ids, p].sum() > 0
            ]
            ordered_pats = present_pats + other_pats
            lefts = np.zeros(n_rows, dtype=float)
            for pat in ordered_pats:
                counts = pat_counts.loc[mod_ids, pat].to_numpy(dtype=float)
                color = PATTERN_COLORS.get(pat, "#9E9E9E")
                ax_comp.barh(
                    y_pos,
                    counts,
                    left=lefts,
                    height=0.58,
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                    label=pat,
                    zorder=3,
                )
                lefts += counts
            max_cnt = max(float(lefts.max()), 1.0)
            for i in range(n_rows):
                ax_comp.text(
                    lefts[i] + 0.03 * max_cnt,
                    y_pos[i],
                    f"{int(lefts[i])}",
                    va="center",
                    ha="left",
                    fontsize=_sub_fs(fontsize, 1.8),
                    color="#374151",
                )
            ax_comp.set_xlim(0, max_cnt * 1.24)
            ax_comp.set_xlabel("Terms", fontsize=_sub_fs(fontsize, 0.5))
            ax_comp.set_title("Pattern mix", fontsize=_sub_fs(fontsize, 0.5), pad=6)
            ax_comp.tick_params(axis="y", left=False, labelleft=False)
            ax_comp.spines["top"].set_visible(False)
            ax_comp.spines["right"].set_visible(False)
            ax_comp.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
            if ordered_pats:
                pat_handles = [
                    Patch(facecolor=PATTERN_COLORS.get(p, "#9E9E9E"), edgecolor="none", label=p)
                    for p in ordered_pats[:6]
                ]
                ax_comp.legend(
                    handles=pat_handles,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    frameon=False,
                    fontsize=_sub_fs(fontsize, 2.0),
                    title="Term pattern",
                    title_fontsize=_sub_fs(fontsize, 1.5),
                    borderaxespad=0.0,
                )

        default_title = (
            f"Functional Module Comparison ({conds[0]} vs {conds[1]})"
            if len(conds) == 2
            else "Temporal Functional Module Comparison"
        )
        if created and ax_comp is not None:
            fig.suptitle(default_title if title is None else title, fontsize=fontsize + 0.5)
        else:
            ax.set_title(
                default_title if title is None else title,
                fontsize=fontsize + 0.8,
                pad=24 if resolved_style == "dumbbell" else 10,
            )

        if created:
            _use_constrained_layout(fig)
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)

    if return_data:
        details["displayed_modules"] = work
        return fig, (ax, ax_comp) if ax_comp is not None else ax, details
    return fig, (ax, ax_comp) if ax_comp is not None else ax


def compare_module_scatter(
    results,
    *,
    condition_order=None,
    conditions=None,
    top_n: int | None = 25,
    top_n_labels: int | None = 12,
    min_module_size: int = 2,
    metric: str = "auto",
    agg: str = "median",
    color_by: str = "pattern",
    show_iqr: bool = True,
    show_diagonal: bool = True,
    show_zero_lines: bool = True,
    show_quadrant_labels: bool = True,
    zoom_to_data: bool | str = "auto",
    repel_labels: bool = True,
    label_style: str = "keywords",
    show_module_id: bool = False,
    max_label_len: int | None = 30,
    sig_frac_cutoff: float = 0.25,
    cmap=None,
    network_kwargs=None,
    fdr_cutoff: float | None = None,
    p_type: str | None = None,
    figsize=(9.5, 6.8),
    dpi: int = 150,
    fontsize: float = 9.5,
    title: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
    context=None,
    return_data: bool = False,
    **prepare_kwargs,
):
    """Plot a 2D module-level quadrant scatter comparing two timepoints.

    Places ``module_score(T1)`` on the x-axis and ``module_score(T2)`` on the
    y-axis. Because hundreds of redundant GO terms are collapsed into ~10--25
    functional modules, every module can be cleanly labeled with bubble size
    encoding module term count and optional IQR crosshairs showing within-module
    consistency.
    """
    comp = _prepare_comparison_input(
        results,
        condition_order=condition_order,
        fdr_cutoff=fdr_cutoff,
        p_type=p_type,
        terms=None,
        prepare_kwargs=prepare_kwargs,
    )
    if conditions is None:
        if len(comp.condition_order) != 2:
            raise ValueError(
                f"compare_module_scatter requires 2 conditions (got {len(comp.condition_order)}: "
                f"{list(comp.condition_order)}). Pass conditions=(t1, t2)."
            )
        cond_pair = list(comp.condition_order)
    else:
        cond_pair = list(conditions)
        if len(cond_pair) != 2:
            raise ValueError("conditions must contain exactly 2 condition names (t1, t2)")

    color_norm = str(color_by).lower().strip()
    if color_norm not in {"pattern", "delta"}:
        raise ValueError("color_by must be 'pattern' or 'delta'")
    label_norm = str(label_style).lower().strip()
    if label_norm not in {"keywords", "representative", "module_name", "both"}:
        raise ValueError(
            "label_style must be 'keywords', 'representative', 'module_name', or 'both'"
        )

    mod_df, details = comp.summarize_modules(
        conditions=cond_pair,
        metric=metric,
        agg=agg,
        min_module_size=min_module_size,
        sig_frac_cutoff=sig_frac_cutoff,
        auto_network=True,
        network_kwargs=network_kwargs,
        return_details=True,
    )
    work = mod_df.copy()
    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer or None")
        work = work.iloc[:top_n].copy()

    c1, c2 = cond_pair[0], cond_pair[1]
    resolved_metric = details["metric"]
    p_type_resolved = comp.metadata.get("p_type", "adj")
    metric_label = f"Module {agg} {_metric_axis_label(resolved_metric, p_type_resolved)}"

    x = work[f"score_{c1}"].to_numpy(dtype=float)
    y = work[f"score_{c2}"].to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    work = work.loc[valid].reset_index(drop=True)
    if work.empty:
        raise ValueError("No modules with finite scores in both conditions")
    x = work[f"score_{c1}"].to_numpy(dtype=float)
    y = work[f"score_{c2}"].to_numpy(dtype=float)
    n_terms = work["n_terms"].to_numpy(dtype=float)
    sizes, _, _ = _compute_marker_sizes(
        np.sqrt(n_terms), min_size=55.0, max_size=290.0, default_size=110.0
    )

    figsize, dpi, fontsize, _ = _resolve_display_params(
        context,
        figsize=figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=None,
        default_figsize=(9.5, 6.8),
        default_fontsize=9.5,
    )

    with _style_context_if(use_style, context):
        created = ax is None
        if created:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        else:
            fig = ax.figure

        # Axis bounds: when all modules share the same sign, zoom tightly and
        # independently on x and y so bubbles spread generously across the canvas.
        x_lo_raw, x_hi_raw = float(np.nanmin(x)), float(np.nanmax(x))
        y_lo_raw, y_hi_raw = float(np.nanmin(y)), float(np.nanmax(y))
        lo_all = min(x_lo_raw, y_lo_raw)
        hi_all = max(x_hi_raw, y_hi_raw)
        all_same_sign = (lo_all > 0) or (hi_all < 0)
        do_zoom = all_same_sign if zoom_to_data == "auto" else bool(zoom_to_data)
        if resolved_metric in {"nes", "signed_neg_log10_fdr"} and not do_zoom:
            lim = max(abs(lo_all), abs(hi_all)) + max((hi_all - lo_all) * 0.16, 0.25)
            x_lo, x_hi = -lim, lim
            y_lo, y_hi = -lim, lim
        else:
            x_span_raw = max(x_hi_raw - x_lo_raw, 0.15)
            y_span_raw = max(y_hi_raw - y_lo_raw, 0.15)
            x_lo = x_lo_raw - x_span_raw * 0.16
            x_hi = x_hi_raw + x_span_raw * 0.16
            y_lo = y_lo_raw - y_span_raw * 0.20
            y_hi = y_hi_raw + y_span_raw * 0.20
            if resolved_metric == "neg_log10_fdr":
                x_lo = max(0.0, x_lo)
                y_lo = max(0.0, y_lo)
        lo_b, hi_b = y_lo, y_hi
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)

        if show_zero_lines and resolved_metric in {"nes", "signed_neg_log10_fdr"}:
            if y_lo < 0.0 < y_hi:
                ax.axhline(0.0, color="#B0B7C3", linestyle="-", linewidth=0.9, zorder=1)
            if x_lo < 0.0 < x_hi:
                ax.axvline(0.0, color="#B0B7C3", linestyle="-", linewidth=0.9, zorder=1)
        if show_diagonal:
            d_lo = max(x_lo, y_lo)
            d_hi = min(x_hi, y_hi)
            if d_hi > d_lo:
                ax.plot(
                    [d_lo, d_hi],
                    [d_lo, d_hi],
                    color="#8C929B",
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.8,
                    zorder=1,
                )

        if show_iqr:
            lx1 = work[f"iqr_low_{c1}"].to_numpy(dtype=float)
            hx1 = work[f"iqr_high_{c1}"].to_numpy(dtype=float)
            ly2 = work[f"iqr_low_{c2}"].to_numpy(dtype=float)
            hy2 = work[f"iqr_high_{c2}"].to_numpy(dtype=float)
            for i in range(len(work)):
                if np.isfinite(lx1[i]) and np.isfinite(hx1[i]):
                    ax.plot(
                        [lx1[i], hx1[i]],
                        [y[i], y[i]],
                        color="#9AA0A6",
                        alpha=0.45,
                        lw=(1.2) * _marker_scale(fontsize) ** 0.5,
                        zorder=2,
                    )
                if np.isfinite(ly2[i]) and np.isfinite(hy2[i]):
                    ax.plot(
                        [x[i], x[i]],
                        [ly2[i], hy2[i]],
                        color="#9AA0A6",
                        alpha=0.45,
                        lw=(1.2) * _marker_scale(fontsize) ** 0.5,
                        zorder=2,
                    )

        if color_norm == "pattern":
            pats = work["dominant_pattern"].tolist()
            colors = [PATTERN_COLORS.get(p, "#9E9E9E") for p in pats]
            ax.scatter(
                x,
                y,
                s=sizes * _marker_scale(fontsize),
                c=colors,
                alpha=0.9,
                edgecolors="white",
                linewidths=1.2,
                zorder=4,
            )
            seen_pats = [p for p in _PATTERN_ORDER if p in pats] + [
                p for p in dict.fromkeys(pats) if p not in _PATTERN_ORDER
            ]
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=PATTERN_COLORS.get(p, "#9E9E9E"),
                    markersize=7.5 * _marker_scale(fontsize) ** 0.5,
                    label=p,
                )
                for p in seen_pats
            ]
            ax.legend(
                handles=handles,
                title="Module pattern",
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                frameon=False,
                fontsize=_sub_fs(fontsize, 1.5),
                title_fontsize=_sub_fs(fontsize, 1.0),
            )
        else:
            delta_vals = work["delta"].to_numpy(dtype=float)
            dlim = max(float(np.abs(delta_vals[np.isfinite(delta_vals)]).max()), 1e-6)
            sc = ax.scatter(
                x,
                y,
                s=sizes * _marker_scale(fontsize),
                c=delta_vals,
                cmap=get_cmap("scat_BuRd")
                if cmap is None
                else (get_cmap(cmap) if isinstance(cmap, str) else cmap),
                norm=TwoSlopeNorm(vmin=-dlim, vcenter=0.0, vmax=dlim),
                alpha=0.92,
                edgecolors="#1F2933",
                linewidths=0.9,
                zorder=4,
            )
            cbar = fig.colorbar(sc, ax=ax, shrink=0.68, pad=0.03)
            cbar.set_label(f"Δ ({c2} − {c1})", fontsize=_cbar_fs(fontsize))

        # Subtle quadrant / diagonal corner annotations
        if show_quadrant_labels and resolved_metric in {"nes", "signed_neg_log10_fdr"}:
            q_kw = {
                "fontsize": _sub_fs(fontsize, 2.0),
                "color": "#6B7280",
                "alpha": 0.85,
                "zorder": 2,
            }
            if lo_b < 0.0 < hi_b:
                ax.text(
                    0.98, 0.98, "Persistent ↑", transform=ax.transAxes, ha="right", va="top", **q_kw
                )
                ax.text(
                    0.02,
                    0.02,
                    "Persistent ↓",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    **q_kw,
                )
                ax.text(
                    0.02,
                    0.98,
                    "Reversal (− → +)",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    **q_kw,
                )
                ax.text(
                    0.98,
                    0.02,
                    "Reversal (+ → −)",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    **q_kw,
                )
            else:
                ax.text(
                    0.03,
                    0.97,
                    f"Higher in {c2}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    **q_kw,
                )
                ax.text(
                    0.97,
                    0.03,
                    f"Higher in {c1}",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    **q_kw,
                )

        # Label top modules cleanly (prioritize largest shifts + largest modules)
        if top_n_labels is None or top_n_labels >= len(work):
            label_indices = list(range(len(work)))
        else:
            rank_score = work["abs_delta"].fillna(0.0).rank(pct=True) + work["n_terms"].rank(
                pct=True
            )
            label_indices = list(rank_score.nlargest(int(top_n_labels)).index)

        if repel_labels and label_indices:
            # Deterministic two-sided callout layout with guaranteed vertical spacing
            # and crisp leader lines so every label unambiguously points to its bubble.
            cx = float(np.median(x[label_indices]))
            left_idx = [i for i in label_indices if x[i] < cx]
            right_idx = [i for i in label_indices if x[i] >= cx]
            # Rebalance if one side is heavily skewed (e.g. tight cluster)
            ordered_by_x = sorted(label_indices, key=lambda i: (x[i], -y[i]))
            if abs(len(left_idx) - len(right_idx)) > 2 and len(label_indices) >= 4:
                half = len(ordered_by_x) // 2
                left_idx = ordered_by_x[:half]
                right_idx = ordered_by_x[half:]

            axis_span = y_hi - y_lo
            x_span_now = x_hi - x_lo
            # Expand x-limits so left/right callout columns stay well inside the frame
            x_pad_extra = x_span_now * 0.62
            ax.set_xlim(x_lo - x_pad_extra, x_hi + x_pad_extra)
            x_left_anchor = x_lo - x_pad_extra * 0.08
            x_right_anchor = x_hi + x_pad_extra * 0.08

            def _spread_y(indices: list[int]) -> list[tuple[int, float]]:
                if not indices:
                    return []
                # Sort bottom-to-top so leader lines stay uncrossed
                sorted_idx = sorted(indices, key=lambda i: (y[i], x[i]))
                k = len(sorted_idx)
                y_lo_slot = lo_b + axis_span * 0.08
                y_hi_slot = hi_b - axis_span * 0.08
                min_gap = min(axis_span * 0.085, (y_hi_slot - y_lo_slot) / max(k, 1))
                ys = [float(np.clip(y[i], y_lo_slot, y_hi_slot)) for i in sorted_idx]
                # Forward pass: enforce minimum gap going upward
                for j in range(1, k):
                    if ys[j] - ys[j - 1] < min_gap:
                        ys[j] = ys[j - 1] + min_gap
                # Shift down if top overflowed
                if ys[-1] > y_hi_slot:
                    shift = ys[-1] - y_hi_slot
                    ys = [v - shift for v in ys]
                # Backward pass: enforce minimum gap going downward
                for j in range(k - 2, -1, -1):
                    if ys[j + 1] - ys[j] < min_gap:
                        ys[j] = ys[j + 1] - min_gap
                # Final clamp to evenly spaced slots if still crowded
                if ys[0] < y_lo_slot:
                    ys = list(np.linspace(y_lo_slot, y_hi_slot, k))
                return list(zip(sorted_idx, ys))

            # Highlight labeled bubbles with a crisp dark ring
            ax.scatter(
                x[label_indices],
                y[label_indices],
                s=sizes[label_indices] * _marker_scale(fontsize),
                facecolors="none",
                edgecolors="#111827",
                linewidths=1.4,
                zorder=5,
            )

            bbox_kw = {
                "boxstyle": "round,pad=0.20",
                "facecolor": "white",
                "edgecolor": "#D1D5DB",
                "linewidth": 0.6,
                "alpha": 0.90,
            }
            for side_pairs, x_anc, ha in (
                (_spread_y(left_idx), x_left_anchor, "right"),
                (_spread_y(right_idx), x_right_anchor, "left"),
            ):
                for i, y_slot in side_pairs:
                    lbl = _format_module_label(
                        work.iloc[i],
                        label_style=label_norm,
                        show_count=True,
                        show_module_id=show_module_id,
                        max_label_len=max_label_len,
                    )
                    ax.annotate(
                        lbl,
                        xy=(x[i], y[i]),
                        xytext=(x_anc, y_slot),
                        ha=ha,
                        va="center",
                        fontsize=_sub_fs(fontsize, 1.6),
                        color="#111827",
                        bbox=bbox_kw,
                        arrowprops={
                            "arrowstyle": "-|>,head_length=0.35,head_width=0.18",
                            "color": "#4B5563",
                            "lw": 0.8,
                            "alpha": 0.85,
                            "shrinkA": 2,
                            "shrinkB": 5,
                            "connectionstyle": "arc3,rad=0.0",
                        },
                        zorder=6,
                    )
            ax.set_aspect("auto")
        else:
            for i in label_indices:
                lbl = _format_module_label(
                    work.iloc[i],
                    label_style=label_norm,
                    show_count=True,
                    show_module_id=show_module_id,
                    max_label_len=max_label_len,
                )
                ax.text(
                    x[i],
                    y[i],
                    lbl,
                    fontsize=_sub_fs(fontsize, 1.5),
                    color="#1F2933",
                    zorder=5,
                )
            ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel(f"{c1} — {metric_label}", fontsize=fontsize)
        ax.set_ylabel(f"{c2} — {metric_label}", fontsize=fontsize)
        ax.grid(linestyle=":", alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(
            f"Functional Module Shift ({c1} vs {c2})" if title is None else title,
            fontsize=fontsize + 0.8,
            pad=10,
        )
        if created:
            _use_constrained_layout(fig)
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)

    if return_data:
        details["displayed_modules"] = work
        return fig, ax, details
    return fig, ax
