"""Enrichment dotplots, barplots, GSEA running-score plots, and term networks."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from contextlib import suppress
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize

from ._palettes import (
    _DEFAULT_CMAP_DIVERGING,
    _DEFAULT_CMAP_SEQUENTIAL,
    BLUE,
    GRAY,
    INK,
    TEAL,
    _make_diverging_norm,
    _register_scat_colormaps,
    check_colornorm,
)
from ._style import (
    _DEFAULT_DPI,
    _DEFAULT_FIGSIZE,
    _DEFAULT_FIGSIZE_TALL,
    _DEFAULT_FONTSIZE,
    _DEFAULT_REF_LINE,
    _DEFAULT_TOP_N_ENRICH,
    _LABEL_NEGLOG10_PADJ,
    _cbar_fs,
    _format_p,
    _is_journal_context,
    _label_path_effects,
    _marker_scale,
    _maybe_repel_labels,
    _prettify_column_label,
    _rasterize_kwargs,
    _resolve_display_params,
    _style_colorbar,
    _style_context_if,
    _sub_fs,
    setup_ax,
)
from ._utils import (
    _as_text_series,
    _empty_placeholder_fig,
    _enrichment_color_values,
    _floor_permutation_p,
    _is_pvalue_color_column,
    _parse_gene_ratio,
    _safe_neg_log10,
    _save_and_maybe_show,
    _strip_term_id,
    _wrap_term,
)

logger = logging.getLogger("scatrans.pl")


def enrich_dotplot(
    enrich_df,
    top_n=_DEFAULT_TOP_N_ENRICH,
    show_terms: int | str | list[str] | tuple[str, ...] | None = None,
    title="Enrichment Dotplot",
    save_path=None,
    figsize=_DEFAULT_FIGSIZE_TALL,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    x="GeneRatio",
    color_by="Adjusted P-value",
    size_by="Count",
    cmap=_DEFAULT_CMAP_SEQUENTIAL,
    dot_max: float | None = None,
    dot_min: float | None = None,
    smallest_dot: float = 0.0,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    cluster_col: str | None = None,
    facet_by_cluster: bool = False,
    return_data: bool = False,
    context: str | None = None,
    color_vmin: float | None = None,
    color_vmax: float | None = None,
    vmin: float | str | None = None,
    vmax: float | str | None = None,
    vcenter: float | None = None,
    kw_scatter: dict | None = None,
):
    """
    Dotplot for enrichment results (clusterProfiler style).

    Common display choices (all columns from run_enrichment / run_kegg / run_gsea are available):
      - `x`: what to plot on the x-axis. Supported / nice values:
          "GeneRatio" (default for ORA), "FoldEnrichment", "Count", "-log10(p.adj)", "NES" (auto default for GSEA).
          You can also pass any other numeric column present in the dataframe.
          Example: `x="NES"` for GSEA results.
      - `size_by`: controls dot size (default "Count"). Common: "Count", "GeneRatio".
      - `color_by`: controls dot color (default "Adjusted P-value" or "p.adjust" for ORA;
        for GSEA results with "NES" it will default to "NES" with a diverging colormap).
        Smaller p-values are usually more interesting.
      - `dot_max`, `dot_min`, `smallest_dot`: omicverse-style controls for dot size range
        (see omicverse.pl.dotplot for the excellent reference implementation).

    Legend handling (colorbar for p-value + size legend for Count/GeneRatio) uses
    constrained_layout + careful bbox_to_anchor upper-right placement for the size legend.
    This follows the patterns from gseapy (zqfang/gseapy plot.DotPlot) and omicverse.pl.dotplot
    to avoid the two legend elements overlapping on the right side of the figure.

    `show_terms` gives clusterProfiler-like flexibility:
      - int: show top N terms (overrides top_n)
      - "auto": intelligently select terms with p.adjust < 0.05 and Count >= 2 (then top_n of those,
        sorted by significance + size). Falls back gracefully.
      - list/tuple of str: show exactly the matching terms (match on Term or Description;
        order of the list is respected when possible). This is analogous to
        `dotplot(..., showCategory = c("term1", "term2"))`.

    Multi-group / compare support (new):
      - If the input df contains a "Cluster" column (or you pass `cluster_col="Cluster"`),
        terms are automatically prefixed with "[Cluster] " so groups are visually distinct.
      - `show_terms="auto"` (and int) collects top terms **per cluster**, then takes the
        union so every cluster keeps representation (no global positional truncation that
        could drop later clusters entirely).
      - `facet_by_cluster=True` will produce a grid of subplots (one per cluster) using
        the same rich dotplot logic. Excellent for publication multi-panel figures.
      - The returned df from `scat.compare_enrichment(...)` or `concat_compare_results(...)`
        works directly.

    `top_n` is still supported for the common "top N" case (when show_terms is None).
    Supports `ax` for embedding in publication multi-panel figures.
    """
    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            label_fontsize=None,
            default_figsize=_DEFAULT_FIGSIZE_TALL,
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            logger.warning("Enrichment dataframe is empty. Nothing to plot.")
            if ax is None:
                fig, ax = _empty_placeholder_fig("No enrichment terms to plot")
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return fig, ax

        enrich_df = _floor_permutation_p(enrich_df)
        # --- Multi-cluster detection (compareCluster style) ---
        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group", "group"):
                if cand in enrich_df.columns:
                    cluster_col = cand
                    break

        has_cluster = bool(
            cluster_col
            and cluster_col in enrich_df.columns
            and enrich_df[cluster_col].nunique() > 1
        )

        # Facet support: delegate to subplots (reuses full logic, avoids code duplication)
        do_facet = bool(facet_by_cluster and has_cluster)
        ax_list = None
        if do_facet:
            clusters = [
                str(x) for x in pd.Series(enrich_df[cluster_col]).dropna().unique().tolist()
            ]
            n = len(clusters)
            if n <= 1:
                do_facet = False
            elif ax is not None:
                if isinstance(ax, (list, tuple, np.ndarray)):
                    ax_list = list(np.asarray(ax, dtype=object).ravel())
                    if len(ax_list) < n:
                        raise ValueError(
                            f"enrich_dotplot(facet_by_cluster=True) needs {n} axes "
                            f"(one per cluster); received {len(ax_list)}."
                        )
                else:
                    logger.warning(
                        "enrich_dotplot(facet_by_cluster=True) needs a grid of axes; "
                        "a single ax= was provided, so faceting is disabled and all "
                        "clusters are drawn on that axes."
                    )
                    do_facet = False
        if do_facet:
            import math as _math

            ncols = min(3, n)
            nrows = _math.ceil(n / ncols)
            fig_w = figsize[0] * min(ncols, 2.5)
            fig_h = figsize[1] * max(0.7, nrows * 0.85)
            if ax_list is not None:
                axes = ax_list
                fig = axes[0].figure
                _created_fig = False
            else:
                fig, axes = plt.subplots(
                    nrows, ncols, figsize=(fig_w, fig_h), constrained_layout=True, dpi=dpi
                )
                axes = np.asarray(axes).ravel().tolist() if hasattr(axes, "ravel") else [axes]
                _created_fig = True

            # Shared color scale across facets so colorbars are comparable.
            cvmin, cvmax = color_vmin, color_vmax
            if cvmin is None or cvmax is None:
                cands = [color_by, "p.adjust", "Adjusted P-value", "padj", "p_adj"]
                color_src = next((c for c in cands if c and c in enrich_df.columns), None)
                if color_src is not None:
                    plotted, _ = _enrichment_color_values(enrich_df[color_src], color_src)
                    finite = plotted[np.isfinite(plotted)]
                    if finite.size:
                        if cvmin is None:
                            cvmin = float(finite.min())
                        if cvmax is None:
                            cvmax = float(finite.max())

            for i, cl in enumerate(clusters):
                ax_i = axes[i] if i < len(axes) else axes[-1]
                sub = enrich_df[enrich_df[cluster_col].astype(str) == cl].copy()
                enrich_dotplot(
                    sub,
                    top_n=top_n,
                    show_terms=show_terms,
                    title=f"{title} — {cl}" if title else str(cl),
                    save_path=None,
                    figsize=(fig_w / ncols * 0.95, fig_h / nrows * 0.9),
                    dpi=dpi,
                    fontsize=fontsize,
                    x=x,
                    color_by=color_by,
                    size_by=size_by,
                    cmap=cmap,
                    dot_max=dot_max,
                    dot_min=dot_min,
                    smallest_dot=smallest_dot,
                    ax=ax_i,
                    show=False,
                    use_style=use_style,
                    cluster_col=cluster_col,
                    facet_by_cluster=False,
                    color_vmin=cvmin,
                    color_vmax=cvmax,
                )
            for j in range(n, len(axes)):
                axes[j].axis("off")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return fig, axes[0] if axes else fig

        if dot_min is not None and dot_max is not None and dot_min > dot_max:
            raise ValueError("dot_min must be <= dot_max.")
        if smallest_dot < 0 or smallest_dot > 1:
            raise ValueError("smallest_dot must be between 0 and 1 (inclusive).")
        if dot_min is not None and dot_min < 0:
            logger.warning(
                "dot_min < 0 may produce unexpected dot sizes for non-negative metrics like Count."
            )
        if dot_max is not None and dot_max < 0:
            logger.warning("dot_max < 0 may produce unexpected dot sizes.")

        logger.info("Generating enrichment dotplot...")

        # Auto defaults for GSEA results (NES present)
        is_gsea = ("NES" in enrich_df.columns) or ("ES" in enrich_df.columns)
        if x == "GeneRatio" and is_gsea and "NES" in enrich_df.columns:
            x = "NES"  # sensible default for GSEA
        if color_by in ("Adjusted P-value", "p.adjust") and is_gsea and "NES" in enrich_df.columns:
            color_by = "NES"

        # clusterProfiler-style term selection (show_terms takes precedence)
        if show_terms is not None:
            if isinstance(show_terms, int):
                if has_cluster:
                    # Per-cluster quota then union. Do not apply a global .head() that
                    # can drop entire later clusters (concat order is groupby iteration).
                    parts = []
                    for _cl, sub in enrich_df.groupby(cluster_col, sort=False):
                        parts.append(sub.head(show_terms))
                    plot_df = pd.concat(parts).drop_duplicates()
                else:
                    plot_df = enrich_df.head(show_terms).copy()
            elif isinstance(show_terms, str) and show_terms.lower() == "auto":
                # Auto: prefer statistically interesting terms (p.adjust + count)
                # When multi-cluster, collect interesting terms per cluster then union
                padj_col = None
                for cand in ("p.adjust", "Adjusted P-value", "p_adj", "padj"):
                    if cand in enrich_df.columns:
                        padj_col = cand
                        break
                if padj_col is None:
                    padj_col = "p.adjust"
                count_col = "Count" if "Count" in enrich_df.columns else None

                if has_cluster:
                    selected_idx = []
                    for _cl, sub in enrich_df.groupby(cluster_col, sort=False):
                        try:
                            padj = pd.to_numeric(sub.get(padj_col, 1.0), errors="coerce").fillna(
                                1.0
                            )
                        except Exception:
                            padj = pd.Series(1.0, index=sub.index)
                        cnt = (
                            pd.to_numeric(sub.get(count_col, 0), errors="coerce").fillna(0)
                            if count_col
                            else pd.Series(0, index=sub.index)
                        )
                        auto_mask = (padj < 0.05) & (cnt >= 2)
                        if auto_mask.any():
                            sub_cand = sub[auto_mask].copy()
                            if padj_col in sub_cand.columns:
                                sub_cand = sub_cand.sort_values(
                                    by=[padj_col, count_col or sub_cand.columns[0]],
                                    ascending=[True, False],
                                )
                            selected_idx.extend(sub_cand.head(top_n).index.tolist())
                        else:
                            selected_idx.extend(sub.head(top_n).index.tolist())
                    # Keep full per-cluster union (no global head that starves late clusters)
                    plot_df = enrich_df.loc[list(dict.fromkeys(selected_idx))].copy()
                else:
                    try:
                        padj = pd.to_numeric(enrich_df.get(padj_col, 1.0), errors="coerce").fillna(
                            1.0
                        )
                    except Exception:
                        padj = pd.Series(1.0, index=enrich_df.index)
                    cnt = (
                        pd.to_numeric(enrich_df.get(count_col, 0), errors="coerce").fillna(0)
                        if count_col
                        else pd.Series(0, index=enrich_df.index)
                    )
                    auto_mask = (padj < 0.05) & (cnt >= 2)
                    if auto_mask.sum() == 0:
                        if padj_col in enrich_df.columns:
                            tmp = enrich_df.copy()
                            tmp["_key"] = -np.log10(
                                pd.to_numeric(tmp[padj_col], errors="coerce").fillna(1) + 1e-300
                            )
                            plot_df = (
                                tmp.sort_values("_key", ascending=False)
                                .head(top_n)
                                .drop(columns=["_key"], errors="ignore")
                                .copy()
                            )
                        else:
                            plot_df = enrich_df.head(top_n).copy()
                    else:
                        cand = enrich_df[auto_mask].copy()
                        if padj_col in cand.columns:
                            cand = cand.sort_values(
                                by=[
                                    padj_col,
                                    "Count" if "Count" in cand.columns else cand.columns[0],
                                ],
                                ascending=[True, False],
                            )
                        plot_df = cand.head(top_n).copy()
            else:
                # list/tuple of explicit terms (guard single string against char iteration)
                show_terms_list = [show_terms] if isinstance(show_terms, str) else list(show_terms)
                wanted = {str(x).strip().lower() for x in show_terms_list}

                def _matches(row):
                    t = str(row.get("Term", "")).strip().lower()
                    d = str(row.get("Description", "")).strip().lower()
                    return any(w in t or w in d for w in wanted)

                mask = enrich_df.apply(_matches, axis=1)
                plot_df = enrich_df[mask].copy()
                # Try to preserve caller-specified order (exact or substring match)
                if not plot_df.empty and len(show_terms_list) > 0:
                    order_map = {str(x).strip().lower(): i for i, x in enumerate(show_terms_list)}

                    def _order_key(row):
                        t = str(row.get("Term", "")).strip().lower()
                        d = str(row.get("Description", "")).strip().lower()
                        exact = min(order_map.get(t, 10**9), order_map.get(d, 10**9))
                        if exact < 10**9:
                            return exact
                        for w, idx in order_map.items():
                            if w in t or w in d:
                                return idx
                        return 10**9

                    plot_df = plot_df.copy()
                    plot_df["_sel_order"] = plot_df.apply(_order_key, axis=1)
                    plot_df = plot_df.sort_values("_sel_order").drop(
                        columns=["_sel_order"], errors="ignore"
                    )
        else:
            if has_cluster:
                # Equal per-cluster quota so every group remains visible; no global
                # positional head that can erase later clusters entirely.
                n_cl = max(1, int(enrich_df[cluster_col].nunique()))
                per_cl = max(1, int(np.ceil(top_n / n_cl)))
                parts = []
                for _cl, sub in enrich_df.groupby(cluster_col, sort=False):
                    parts.append(sub.head(per_cl))
                plot_df = pd.concat(parts).drop_duplicates()
            else:
                plot_df = enrich_df.head(top_n).copy()

        plot_df = plot_df.iloc[::-1]  # visual: top at top of y axis for horizontal dotplot

        # Parse GeneRatio early (many sources emit "3/120" strings; max/min would fail otherwise)
        if "GeneRatio" in plot_df.columns:
            plot_df["GeneRatio"] = plot_df["GeneRatio"].apply(_parse_gene_ratio)

        def clean_term(text):
            return _wrap_term(_strip_term_id(text), width=36)

        # Robust term column selection (clusterProfiler/gseapy use Term or Description; some use ID)
        term_col = None
        for c in ["Term", "Description", "term", "description", "ID", "id"]:
            if c in plot_df.columns:
                term_col = c
                break
        if term_col is None:
            raise ValueError(
                "enrich_dotplot requires a term-like column. "
                "Expected one of: ['Term', 'Description', 'term', 'description', 'ID']. "
                f"Available: {list(plot_df.columns)}"
            )

        plot_df = plot_df.copy()  # ensure writable
        plot_df["Term_Clean"] = plot_df[term_col].astype(str).apply(clean_term)

        # Prefix with cluster for visual grouping (compareCluster style) when not faceting
        if has_cluster and cluster_col in plot_df.columns and not facet_by_cluster:
            cl_str = plot_df[cluster_col].astype(str)
            # avoid double prefix if user already has it
            if not plot_df["Term_Clean"].str.contains(r"^\[.*\]").any():
                plot_df["Term_Clean"] = "[" + cl_str + "] " + plot_df["Term_Clean"]

        pval_candidates = ["p.adjust", "Adjusted P-value", "p_adj", "padj", "FDR_qval", "pvalue"]
        pval_col = next((c for c in pval_candidates if c in plot_df.columns), None)

        # Only gate [0, 1] when the column is actually a p-value. Falling back to
        # columns[0] used to drop GSEA NES rows (|NES| > 1) as "invalid p".
        if pval_col is not None:
            plot_df[pval_col] = pd.to_numeric(plot_df[pval_col], errors="coerce")
            invalid_p = (plot_df[pval_col] < 0) | (plot_df[pval_col] > 1)
            if invalid_p.any():
                logger.warning(
                    "Dropping %d rows with %s outside [0, 1].", int(invalid_p.sum()), pval_col
                )
                plot_df = plot_df.loc[~invalid_p].copy()

        count_candidates = ["Count", "Size", "leadingEdge_count"]
        size_col = next((c for c in count_candidates if c in plot_df.columns), None)

        requested_x = x
        if x == "-log10(p.adj)" or x == "-log10(p.adjust)":
            if pval_col:
                plot_df["neg_log_padj"] = _safe_neg_log10(plot_df[pval_col])
                x_col = "neg_log_padj"
                x_label = f"-log10({pval_col})"
            else:
                x_col = x if x in plot_df.columns else "GeneRatio"
                x_label = _prettify_column_label(x_col)
        else:
            x_col = x if x in plot_df.columns else "GeneRatio"
            # Nice labels for the common x choices users care about (GeneRatio / FoldEnrichment / Count)
            if x_col == "GeneRatio":
                x_label = "Gene Ratio"
            elif x_col == "FoldEnrichment":
                x_label = "Fold Enrichment"
            elif x_col == "Count":
                x_label = "Count"
            else:
                x_label = _prettify_column_label(x_col)

        # Heuristic: if the *effective* x is GeneRatio ... (now safe after parse)
        if (
            x_col == "GeneRatio"
            and "FoldEnrichment" in plot_df.columns
            and requested_x in (None, "GeneRatio", "generatio", "gene_ratio")
        ):
            gene_ratio_range = plot_df["GeneRatio"].max() - plot_df["GeneRatio"].min()
            if pd.notna(gene_ratio_range) and gene_ratio_range < 0.08:
                logger.warning(
                    "⚠️ GeneRatio values have very low variation. Switching to 'FoldEnrichment'."
                )
                x_col = "FoldEnrichment"
                x_label = "Fold Enrichment"

        if size_by in plot_df.columns:
            size_col = size_by
        if size_col is None or size_col not in plot_df.columns:
            logger.warning(
                "No valid size column found (Count/Size/leadingEdge_count or size_by). Using constant dot size."
            )
            plot_df["_dot_size"] = 1.0
            size_col = "_dot_size"

        if color_by in plot_df.columns:
            color_col = color_by
        else:
            color_col = pval_col if pval_col else plot_df.columns[0]

        # Ensure color column is numeric for scatter c=
        if color_col in plot_df.columns and not pd.api.types.is_numeric_dtype(plot_df[color_col]):
            converted = pd.to_numeric(plot_df[color_col], errors="coerce")
            if converted.notna().any():
                plot_df[color_col] = converted
            else:
                logger.warning(
                    "Color column %s is not numeric. Using sequential values for coloring.",
                    color_col,
                )
                plot_df["_color_value"] = np.arange(len(plot_df), dtype=float)
                color_col = "_color_value"

        # For GSEA NES, prefer diverging colormap if user kept sequential default
        if color_col == "NES" and cmap in (
            "viridis_r",
            _DEFAULT_CMAP_SEQUENTIAL,
            "scat_YlGnBu",
        ):
            cmap = _DEFAULT_CMAP_DIVERGING

        # Ensure x_col is numeric (user may pass x="FoldEnrichment" that is string/NA in some outputs)
        if x_col in plot_df.columns:
            plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")

        # Force size_col to numeric + fillna + all-NaN fallback (defensive for "12" strings etc.)
        plot_df[size_col] = pd.to_numeric(plot_df[size_col], errors="coerce")
        if plot_df[size_col].isna().all():
            logger.warning(
                "Size column %s is non-numeric or all missing. Using constant dot size.", size_col
            )
            plot_df["_dot_size"] = 1.0
            size_col = "_dot_size"
        else:
            plot_df[size_col] = plot_df[size_col].fillna(plot_df[size_col].median())

        # Drop rows that would be unplottable (after all the safe conversions)
        essential = [c for c in [x_col, color_col, size_col] if c in plot_df.columns]
        if essential:
            before = len(plot_df)
            plot_df = plot_df.dropna(subset=essential)
            if len(plot_df) == 0 and before > 0:
                logger.warning(
                    "All rows dropped after requiring numeric x/size/color columns. Nothing to plot."
                )
                if ax is None:
                    fig, ax = _empty_placeholder_fig("No valid terms after filtering")
                    _created_fig = True
                else:
                    fig = ax.figure
                    _created_fig = False
                _save_and_maybe_show(
                    fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig
                )
                return fig, ax

        # Robust dot size scaling (the root cause of "all dots look the same size").
        # Previous formula `val * 18 + 30` produced almost no visual difference
        # when the chosen size variable (Count or GeneRatio) had modest range
        # in the selected terms. We now do a proper min-max normalization to a
        # fixed, clearly visible marker area range. This guarantees that as long
        # as the underlying size_by values are not all identical, the dots will
        # have obviously different sizes.
        def _scale_sizes(
            vals,
            min_s=50,
            max_s=280,
            dot_max=None,
            dot_min=None,
            smallest_dot=0.0,
            vmin=None,
            vmax=None,
        ):
            vals = pd.to_numeric(vals, errors="coerce").astype(float)
            # Apply omicverse-style dot size limits before scaling
            if dot_max is not None:
                vals = np.minimum(vals, dot_max)
            if dot_min is not None:
                vals = np.maximum(vals, dot_min)
            if vmin is None:
                vmin = vals.min()
            if vmax is None:
                vmax = vals.max()
            if pd.isna(vmin) or pd.isna(vmax) or vmax <= vmin or len(vals) == 0:
                return np.full(len(vals), (min_s + max_s) / 2.0)
            sizes = min_s + (max_s - min_s) * (vals - vmin) / (vmax - vmin)
            if smallest_dot > 0:
                # Cleaner semantics:
                # smallest_dot=0 -> min point size = min_s (original behavior)
                # smallest_dot=1 -> all points use nearly max_s (everything "large")
                # Values in (0,1] raise the floor for the smallest dots proportionally.
                frac = (vals - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                min_area = min_s + smallest_dot * (max_s - min_s)
                sizes = min_area + frac * (max_s - min_area)
            return np.clip(sizes, 20, 500)

        mscale = _marker_scale(fontsize)
        sizes = mscale * _scale_sizes(
            plot_df[size_col], dot_max=dot_max, dot_min=dot_min, smallest_dot=smallest_dot
        )

        if ax is None:
            # Use constrained_layout for robust automatic placement of colorbar + external size legend.
            # This is the approach used by high-quality implementations in gseapy and omicverse
            # and avoids the overlap issues that subplots_adjust + tight_layout combinations often cause.
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        _register_scat_colormaps()
        color_vals, cbar_from_scale = _enrichment_color_values(plot_df[color_col], color_col)
        eff_cmin = vmin if vmin is not None else color_vmin
        eff_cmax = vmax if vmax is not None else color_vmax
        eff_vcenter = vcenter
        if eff_vcenter is None and str(color_col).upper() == "NES":
            eff_vcenter = 0.0
        color_norm = (
            check_colornorm(vmin=eff_cmin, vmax=eff_cmax, vcenter=eff_vcenter, values=color_vals)
            if (eff_cmin is not None or eff_cmax is not None or eff_vcenter is not None)
            else None
        )
        # One row per (cluster, full term name). Plotting on the shortened label merged
        # different terms that share their first words into a single row.
        row_key = plot_df[term_col].astype(str)
        if has_cluster and cluster_col in plot_df.columns:
            row_key = plot_df[cluster_col].astype(str) + "\x1f" + row_key
        row_pos, row_names = pd.factorize(row_key)
        row_labels = plot_df["Term_Clean"].groupby(row_pos).first().tolist()
        scatter_kw: dict[str, Any] = {
            "x": plot_df[x_col],
            "y": row_pos,
            "s": sizes,
            "c": color_vals,
            "cmap": cmap,
            "norm": color_norm,
            "edgecolors": "#333333",
            "linewidths": 0.3,
            "alpha": 0.92,
            "zorder": 3,
        }
        if kw_scatter:
            scatter_kw.update(kw_scatter)
        scatter = ax.scatter(**scatter_kw)
        ax.set_yticks(range(len(row_names)))
        ax.set_yticklabels(row_labels, linespacing=1.05)

        ax.set_xlabel(x_label, fontsize=fontsize, labelpad=5)
        ax.set_ylabel("", fontsize=fontsize)
        ax.margins(x=0.10, y=0.06)

        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                pad=8,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )

        ax.xaxis.grid(True, linestyle=":", color="#E2E2E2", alpha=0.85, zorder=0)
        ax.yaxis.grid(True, linestyle=":", color="#F0F0F0", alpha=0.7, zorder=0)
        ax.set_axisbelow(True)

        # Unified right-hand legend stack (decoupler / Scanpy DotPlot style):
        # colorbar anchored cleanly in the lower-right half, size legend directly above it.
        cbar = fig.colorbar(
            scatter,
            ax=ax,
            shrink=0.38,
            aspect=12,
            pad=0.03,
            anchor=(0.0, 0.08),
        )
        cbar_label = cbar_from_scale if cbar_from_scale else color_col
        cbar.set_label(
            _prettify_column_label(cbar_label),
            fontsize=_cbar_fs(fontsize),
            rotation=270,
            labelpad=11,
        )
        _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 2))

        # Size legend using proxy artists (keeps accurate representation of our custom _scale_sizes
        # including dot_max / smallest_dot controls, which is more reliable than raw legend_elements).
        #
        # Positioned in the upper-right (bbox_to_anchor + upper left) so it sits above / beside
        # the colorbar rather than fighting it horizontally. This + constrained_layout eliminates
        # the overlap between the two legend elements that was reported.
        #
        # References for this layout strategy:
        # - gseapy.plot.DotPlot.scatter + add_colorbar (bbox_to_anchor for size legend at ~ (1.02, 0.9))
        # - omicverse.pl.dotplot (clean right-side dual legend handling)
        try:
            size_vals_raw = pd.to_numeric(plot_df[size_col], errors="coerce").dropna().astype(float)
            if len(size_vals_raw) > 0:
                # Compute effective range after dot_max / dot_min (for correct scaling)
                effective = size_vals_raw.copy()
                if dot_max is not None:
                    effective = np.minimum(effective, dot_max)
                if dot_min is not None:
                    effective = np.maximum(effective, dot_min)
                eff_vmin = effective.min()
                eff_vmax = effective.max()

                # Choose representative values (always numeric for size legend)
                reps: list[float]
                if size_col == "Count":
                    # Prefer nice round numbers (multiples of 5/10) instead of raw min/median/max
                    vmin_c = float(size_vals_raw.min())
                    vmax_c = float(size_vals_raw.max())
                    span = vmax_c - vmin_c
                    if span <= 5:
                        step = 1
                    elif span <= 15:
                        step = 5
                    elif span <= 50:
                        step = 10
                    else:
                        step = 20
                    lo_f = vmin_c
                    hi_f = vmax_c
                    low_v = max(step, int(np.ceil(lo_f / step) * step))
                    high_v = int(np.floor(hi_f / step) * step)
                    mid_v = int(round((low_v + high_v) / 2 / step) * step)
                    candidates = (float(low_v), float(mid_v), float(high_v))
                    reps = [c for c in candidates if lo_f <= c <= hi_f]
                    if len(reps) < 3:
                        # fallback to a few nice values in range
                        reps = [c for c in sorted(set(candidates)) if lo_f <= c <= hi_f]
                    if not reps:
                        reps = [float(round(lo_f))]
                    reps = sorted(set(reps))[:3]  # at most 3
                else:
                    # For GeneRatio etc. keep behavior similar but use actual values
                    reps = [float(size_vals_raw.min())]
                    if len(size_vals_raw) > 2:
                        reps.append(float(size_vals_raw.median()))
                    reps.append(float(size_vals_raw.max()))
                    reps = sorted(set(reps))

                handles = []
                labels: list[str] = []
                for rv in reps:
                    # Scale using the global effective vmin/vmax of the plotted data
                    # so that legend circle size is proportional and matches main plot dots
                    s_for_rv = (
                        mscale
                        * _scale_sizes(
                            pd.Series([rv]),
                            min_s=50,
                            max_s=280,
                            dot_max=dot_max,
                            dot_min=dot_min,
                            smallest_dot=smallest_dot,
                            vmin=eff_vmin,
                            vmax=eff_vmax,
                        )[0]
                    )
                    h = ax.scatter(
                        [],
                        [],
                        s=s_for_rv,
                        c=GRAY,
                        alpha=0.75,
                        edgecolors="white",
                        linewidths=0.4,
                    )
                    handles.append(h)
                    if size_col == "Count":
                        labels.append(str(int(rv)))
                    else:
                        labels.append(f"{rv:.2g}" if rv < 1 else f"{rv:.2f}")
                if handles:
                    if _created_fig:
                        # Standalone figure: park size legend cleanly above colorbar
                        # (decoupler.pl.dotplot / scanpy.pl.DotPlot unified right stack).
                        ax.legend(
                            handles,
                            labels,
                            title=_prettify_column_label(size_col),
                            loc="lower left",
                            bbox_to_anchor=(1.03, 0.56),
                            frameon=False,
                            alignment="left",
                            title_fontsize=_sub_fs(fontsize, 1.5),
                            labelspacing=0.95,
                            handletextpad=0.9,
                            fontsize=_sub_fs(fontsize, 2),
                        )
                    else:
                        # Embedded ax=: keep legend inside so multipanel layouts
                        # do not clip an exterior legend against neighboring axes.
                        ax.legend(
                            handles,
                            labels,
                            title=_prettify_column_label(size_col),
                            loc="best",
                            frameon=True,
                            fancybox=False,
                            framealpha=0.85,
                            edgecolor="#CCCCCC",
                            title_fontsize=_sub_fs(fontsize, 2),
                            labelspacing=0.8,
                            fontsize=_sub_fs(fontsize, 2),
                            borderpad=0.35,
                        )
        except Exception:
            # Never let legend problems break the main plot
            pass

        # Keep light grid (dotplot convention) but match journal spine/tick polish
        setup_ax(
            ax,
            labelsize=fontsize,
            ticksize=_sub_fs(fontsize, 2),
            outward=None,
            grid=False,
        )
        ax.xaxis.grid(True, linestyle="--", color="#E8E8E8", alpha=0.9, zorder=0)
        ax.yaxis.grid(True, linestyle=":", color="#F0F0F0", alpha=0.7, zorder=0)
        ax.set_axisbelow(True)

        # Do NOT call tight_layout() here. With constrained_layout + manual bbox_to_anchor legends
        # it frequently causes the colorbar and size legend to fight / overlap.
        # constrained_layout + bbox_inches="tight" on save (already done) + the upper-right placement
        # is the robust combination used by the referenced gseapy / omicverse implementations.

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)

        if return_data:
            return fig, ax, plot_df
        return fig, ax


def compare_dotplot(
    enrich_df,
    *,
    cluster_col: str | None = None,
    top_n: int = 5,
    show_terms=None,
    size_by: str = "GeneRatio",
    color_by: str = "p.adjust",
    cmap: str = "auto",
    cluster_order: list | None = None,
    show_cluster_size: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = _DEFAULT_DPI,
    fontsize: float = _DEFAULT_FONTSIZE,
    context: str | None = None,
    dot_size_range: tuple[float, float] = (40.0, 340.0),
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
    ax=None,
):
    """clusterProfiler ``compareCluster``-style grid dot plot.

    Groups (clusters/contrasts) are columns on the **x-axis**, enriched terms are
    rows on the **y-axis**, and a dot is drawn at each (group, term) cell where
    that term is enriched in that group — dot **size** encodes ``size_by``
    (``GeneRatio`` by default, or ``Count``) and dot **color** encodes ``color_by``
    (``p.adjust`` by default). This is the canonical multi-group comparison view
    produced by ``dotplot(compareCluster(...))`` in clusterProfiler.

    Works directly on the output of :func:`compare_enrichment` /
    :func:`concat_compare_results` (any table with a ``Cluster`` column plus
    ``Term``/``Description`` and ``p.adjust``). For a single-panel or per-facet
    dot plot use :func:`enrich_dotplot` instead.

    Parameters
    ----------
    cluster_col : str or None
        Column that defines the groups. Auto-detected (``Cluster``/``cluster``/
        ``Group``/``group``) if None.
    top_n : int
        Terms kept **per group** (by ascending ``color_by``) before taking the
        union across groups. Ignored when ``show_terms`` is provided.
    show_terms : int, list of str, or None
        ``int`` overrides ``top_n`` (per-group quota); a list selects exactly
        those terms (matched on ``Term``/``Description``); ``None`` uses ``top_n``.
    size_by : str
        Column mapped to dot size (``GeneRatio`` or ``Count``). ``GeneRatio``
        strings like ``"3/120"`` are parsed automatically.
    color_by : str
        Column mapped to dot color (default ``p.adjust``).
    cmap : str
        ``"auto"`` uses a clusterProfiler-style red→blue gradient for p-value-like
        color columns (red = most significant), else viridis. Any Matplotlib
        colormap name overrides this.
    cluster_order : list or None
        Explicit left-to-right order of the group columns.
    show_cluster_size : bool
        Append the number of shown terms to each x tick label, e.g. ``up\\n(5)``.
    """
    with _style_context_if(use_style, context):
        figsize0, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize or _DEFAULT_FIGSIZE, dpi=dpi, fontsize=fontsize
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            fig, ax0 = _empty_placeholder_fig("No enrichment data to compare")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        df = _floor_permutation_p(enrich_df.copy())

        # -- resolve columns -------------------------------------------------
        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group", "group"):
                if cand in df.columns:
                    cluster_col = cand
                    break
        if not cluster_col or cluster_col not in df.columns:
            logger.warning(
                "compare_dotplot: no Cluster column found; falling back to enrich_dotplot."
            )
            return enrich_dotplot(
                df,
                top_n=top_n,
                title=title,
                figsize=figsize or _DEFAULT_FIGSIZE,
                dpi=dpi,
                fontsize=fontsize,
                save_path=save_path,
                show=show,
                use_style=use_style,
                ax=ax,
            )

        term_c = next(
            (c for c in ("Term", "Description", "term", "description", "ID") if c in df.columns),
            None,
        )
        if term_c is None:
            raise ValueError("compare_dotplot requires a term column (Term/Description/ID).")
        p_c = next(
            (
                c
                for c in ("p.adjust", "Adjusted P-value", "p_adj", "padj", "pvalue")
                if c in df.columns
            ),
            None,
        )
        color_c = color_by if color_by in df.columns else (p_c or df.columns[0])
        df[color_c] = pd.to_numeric(df[color_c], errors="coerce")

        size_c = size_by if size_by in df.columns else None
        if size_c is None:
            size_c = (
                "GeneRatio"
                if "GeneRatio" in df.columns
                else ("Count" if "Count" in df.columns else None)
            )
        if size_c == "GeneRatio" and "GeneRatio" in df.columns:
            df["GeneRatio"] = df["GeneRatio"].apply(_parse_gene_ratio)
        if size_c is not None:
            df[size_c] = pd.to_numeric(df[size_c], errors="coerce")

        df[term_c] = df[term_c].astype(str)
        df[cluster_col] = df[cluster_col].astype(str)

        # -- pick clusters and terms ----------------------------------------
        clusters = cluster_order or list(dict.fromkeys(df[cluster_col].tolist()))
        clusters = [c for c in clusters if c in set(df[cluster_col])]

        sort_p = p_c or color_c
        per_group = show_terms if isinstance(show_terms, int) else top_n
        if isinstance(show_terms, (list, tuple, set)):
            wanted = {str(t).strip().lower() for t in show_terms}
            chosen = [t for t in df[term_c].unique() if str(t).strip().lower() in wanted]
        else:
            chosen = []
            for cl in clusters:
                sub = df[df[cluster_col] == cl]
                if sort_p in sub.columns:
                    sub = sub.sort_values(sort_p, ascending=True)
                chosen.extend(sub[term_c].head(per_group).tolist())
            chosen = list(dict.fromkeys(chosen))
        if not chosen:
            fig, ax0 = _empty_placeholder_fig("No terms to compare")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        # order terms most-significant-first (best across groups)
        sub_all = df[df[term_c].isin(chosen)]
        if sort_p in sub_all.columns:
            best = sub_all.groupby(term_c)[sort_p].min().sort_values(ascending=True)
            ordered = [t for t in best.index if t in chosen]
        else:
            ordered = chosen
        # keep union small enough to read
        ordered = ordered[: max(1, min(len(ordered), 60))]

        # -- assemble dot coordinates ---------------------------------------
        cell = {(r[cluster_col], r[term_c]): r for _, r in sub_all.iterrows()}
        xs: list[int] = []
        ys: list[int] = []
        svals_list: list[float] = []
        cvals_list: list[float] = []
        for ti, term in enumerate(ordered):
            y = len(ordered) - 1 - ti  # first term at top after we set limits
            for ci, cl in enumerate(clusters):
                row = cell.get((cl, term))
                if row is None:
                    continue
                xs.append(ci)
                ys.append(y)
                sv = row.get(size_c) if size_c else np.nan
                svals_list.append(float(sv) if pd.notna(sv) else np.nan)
                cvals_list.append(float(row.get(color_c)) if pd.notna(row.get(color_c)) else np.nan)
        if not xs:
            fig, ax0 = _empty_placeholder_fig("No enriched cells to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        svals = np.asarray(svals_list, dtype=float)
        cvals = np.asarray(cvals_list, dtype=float)

        # size scaling to a visible area range
        mscale = _marker_scale(fontsize)
        s_min, s_max = float(dot_size_range[0]) * mscale, float(dot_size_range[1]) * mscale
        finite_s = svals[np.isfinite(svals)]
        if finite_s.size == 0 or np.nanmax(finite_s) <= np.nanmin(finite_s):
            sizes = np.full(len(svals), (s_min + s_max) / 2.0)
        else:
            lo, hi = float(np.nanmin(finite_s)), float(np.nanmax(finite_s))
            sizes = s_min + (np.nan_to_num(svals, nan=lo) - lo) / (hi - lo) * (s_max - s_min)

        # -- colormap. p-value columns are shown as -log10(p) so high=sig ----
        is_pval_color = _is_pvalue_color_column(color_c)
        cbar_label = color_c
        if is_pval_color:
            cvals, cbar_label = _enrichment_color_values(cvals, color_c)
        _register_scat_colormaps()
        # One-sided -log10(p) must use a sequential perceptually uniform colormap
        # (never a white-centered diverging map where mid-significance dots vanish).
        eff_cmap = _DEFAULT_CMAP_SEQUENTIAL if cmap == "auto" else cmap
        finite_c = cvals[np.isfinite(cvals)]
        vmin = float(np.nanmin(finite_c)) if finite_c.size else 0.0
        vmax = float(np.nanmax(finite_c)) if finite_c.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1e-9
        norm = Normalize(vmin=vmin, vmax=vmax)

        # -- figure ---------------------------------------------------------
        if figsize is None:
            fig_w = max(3.6, 1.15 * len(clusters) + 2.6)
            fig_h = max(2.6, 0.34 * len(ordered) + 1.4)
            figsize0 = (fig_w, fig_h)
            if _is_journal_context(context):
                figsize0, _, _, _ = _resolve_display_params(
                    context,
                    figsize=figsize0,
                    dpi=dpi,
                    fontsize=fontsize,
                    default_figsize=figsize0,
                )
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize0, dpi=dpi, constrained_layout=True)
            _created = True
        else:
            fig = ax.figure
            _created = False

        ax.set_axisbelow(True)
        ax.grid(True, which="major", linestyle=":", color="#E2E2E2", alpha=0.85, zorder=0)
        scatter = ax.scatter(
            xs,
            ys,
            s=sizes,
            c=cvals,
            cmap=eff_cmap,
            norm=norm,
            edgecolors="#333333",
            linewidths=0.3,
            alpha=0.95,
            zorder=3,
        )

        ax.set_xlim(-0.5, len(clusters) - 0.5)
        ax.set_ylim(-0.5, len(ordered) - 0.5)
        ax.set_xticks(range(len(clusters)))
        if show_cluster_size:
            shown = {cl: sum(1 for t in ordered if (cl, t) in cell) for cl in clusters}
            ax.set_xticklabels([f"{cl}\n({shown[cl]})" for cl in clusters], fontsize=fontsize)
        else:
            ax.set_xticklabels(clusters, fontsize=fontsize)
        # Horizontal cluster labels collide once names are long or numerous (e.g.
        # "DE_pseudobulk", "pseudobulk_unique"). Auto-rotate so labels stay legible;
        # short, few labels are left horizontal. Compare estimated label width to
        # the width actually available per column (from the figure width used
        # above) rather than a flat character-count threshold: a fixed threshold
        # like ">6 chars" rotates ordinary short names (e.g. "Monocyte" vs "CD4T")
        # that fit fine unrotated with few clusters, and rotating a two-line
        # "name\n(count)" tick label at 30 degrees makes those cases collide worse,
        # not better.
        # Use the actual tick strings (including "name\n(count)") and subtract
        # space taken by y-tick labels and the right-side colorbar/legend from
        # the figure width; figsize0[0] / n_clusters overestimates column width
        # and left medium names like "Monocytes" unrotated.
        tick_labels = [lab.get_text() for lab in ax.get_xticklabels()]
        longest = max(
            (max((len(line) for line in str(s).splitlines()), default=0) for s in tick_labels),
            default=0,
        )
        y_label_lens = [min(36, len(str(t))) for t in ordered]
        ylabel_in = 0.5 * fontsize / 72.0 * (max(y_label_lens) if y_label_lens else 8)
        ylabel_in = min(max(ylabel_in, 1.0), figsize0[0] * 0.55)
        right_in = 0.13 * fontsize  # colorbar + size legend
        plot_w = max(figsize0[0] - ylabel_in - right_in, 0.8)
        avail_col_width_in = plot_w / max(len(clusters), 1)
        est_label_width_in = longest * fontsize * 0.55 / 72.0
        if len(clusters) > 4 or est_label_width_in > avail_col_width_in * 0.8:
            for lab in ax.get_xticklabels():
                lab.set_rotation(30)
                lab.set_ha("right")
                lab.set_rotation_mode("anchor")

        def _clean(t):
            return _wrap_term(_strip_term_id(t), width=36)

        ax.set_yticks(range(len(ordered)))
        # ordered[0] was placed at the highest y, so label rows top-to-bottom
        ax.set_yticklabels([_clean(t) for t in ordered][::-1], fontsize=_sub_fs(fontsize, 1))
        ax.set_xlabel("")
        if title:
            ax.set_title(title, fontsize=fontsize + 0.5, pad=6)
        setup_ax(
            ax,
            labelsize=fontsize,
            ticksize=_sub_fs(fontsize, 1),
            outward=None,
            grid=False,
        )
        ax.tick_params(length=0)
        ax.grid(True, which="major", linestyle="--", color="#E8E8E8", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)

        # colorbar anchored bottom-right so it never collides with top-right size legend
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.36, aspect=14, pad=0.025, anchor=(0.0, 0.0))
        cbar.set_label(cbar_label, fontsize=_cbar_fs(fontsize), rotation=270, labelpad=12)
        _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 2))

        # size legend anchored top-right (above colorbar)
        if size_c is not None and finite_s.size and np.nanmax(finite_s) > np.nanmin(finite_s):
            lo, hi = float(np.nanmin(finite_s)), float(np.nanmax(finite_s))
            reps = [lo, (lo + hi) / 2.0, hi]
            handles = []
            labels = []
            for rv in reps:
                s_rv = s_min + (rv - lo) / (hi - lo) * (s_max - s_min)
                handles.append(
                    ax.scatter([], [], s=s_rv, c=GRAY, edgecolors="#333333", linewidths=0.3)
                )
                labels.append(f"{int(round(rv))}" if size_c == "Count" else f"{rv:.2g}")
            ax.legend(
                handles,
                labels,
                title=_prettify_column_label(size_c),
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0) if _created else (1.01, 1.0),
                frameon=False,
                labelspacing=1.0,
                handletextpad=0.9,
                fontsize=_sub_fs(fontsize, 2),
                title_fontsize=_sub_fs(fontsize, 1.5),
            )

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax


def gseaplot(
    ranked_genes: pd.Series | Mapping | Iterable,
    gsea_result: pd.DataFrame | None = None,
    term: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (6.5, 5.5),
    dpi: int = _DEFAULT_DPI,
    color: str = TEAL,
    cmap: str = _DEFAULT_CMAP_DIVERGING,
    ax: Any | None = None,
    show: bool = True,
    use_style: bool = False,
    save_path: str | None = None,
    pheno_pos: str = "Pos",
    pheno_neg: str = "Neg",
    context: str | None = None,
    fontsize: float | None = None,
    **kwargs: Any,
) -> tuple[Any | None, Any | None]:
    """
    Classic GSEA plot: running enrichment score (RES) curve + hits + ranked list.

    Accepts results from `scat.run_gsea`.

    Prefer ``gsea_result`` from :func:`scatrans.run_gsea` so
    ``.attrs['gsea_details']`` supplies the exact RES curve. Without that
    payload the plot falls back to a signed weighted running-sum approximation
    (can go negative for downregulated sets; **not** min-max scaled to [0, 1]).

    Parameters
    ----------
    ranked_genes : pd.Series or list-like
        Gene scores (index=genes, values=scores). Same as passed to run_gsea.
    gsea_result : pd.DataFrame, optional
        Result from run_gsea(). If provided with `term`, will try to use pre-computed
        RES curve and hits stored in .attrs['gsea_details'] for pixel-perfect match.
    term : str, optional
        Term name to plot (must match a row in gsea_result["Term"]).
    title, figsize, dpi, save_path, show, use_style, ax : standard scATrans plot args.
    color : color for the RES curve and hit ticks.
    cmap : colormap for the ranked list bar at bottom.
    pheno_pos, pheno_neg : labels for phenotype (shown in plot).
    """
    with _style_context_if(use_style, context):
        figsize, dpi, fs, _ = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=8.5 if fontsize is None and context is None else fontsize,
            default_figsize=(6.5, 5.5),
            single_column=True,
        )
        nperm = getattr(gsea_result, "attrs", {}).get("nperm") if gsea_result is not None else None
        if isinstance(ranked_genes, pd.DataFrame):
            raise TypeError(
                "ranked_genes must be a one-dimensional pd.Series, dict, or gene list, "
                f"but received a DataFrame with shape {ranked_genes.shape}. "
                "Did you mean to pass the run_gsea() result as the second argument "
                "(gsea_result=...) instead of the first positional argument?"
            )
        # Normalize ranked input to Series
        if isinstance(ranked_genes, (list, tuple)):
            # assume order high->low, make scores
            ranked = pd.Series(
                range(len(ranked_genes), 0, -1), index=[str(x) for x in ranked_genes]
            )
        elif isinstance(ranked_genes, Mapping):
            ranked = pd.Series(ranked_genes)
        else:
            ranked = pd.Series(ranked_genes)

        ranked = ranked.dropna()
        ranked.index = ranked.index.astype(str)
        if len(ranked) == 0:
            logger.warning("No ranked genes for gseaplot")
            fig, ax = _empty_placeholder_fig("No ranked genes", figsize=figsize, dpi=dpi)
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # Prefer gseapy's post-sort ranking so RES/hits and the bottom bar share one axis.
        if gsea_result is not None:
            ranking_attr = getattr(gsea_result, "attrs", {}).get("ranking")
            if ranking_attr is not None:
                ranked = pd.Series(ranking_attr, dtype=float)
                ranked.index = ranked.index.astype(str)
                ranked = ranked.dropna()

        # Try to get precomputed data from gsea_result.attrs
        RES = None
        hits = None
        nes = np.nan
        pval = np.nan
        fdr = np.nan
        used_term = term

        if gsea_result is not None and term is not None:
            df = gsea_result
            # find the row
            mask = (
                df["Term"].astype(str).str.strip().str.lower() == str(term).strip().lower()
                if "Term" in df.columns
                else pd.Series(False, index=df.index)
            )
            if mask.any():
                row = df.loc[mask].iloc[0]
                if "NES" in row:
                    nes = row.get("NES", np.nan)
                if "pvalue" in row or "NOM p-val" in row:
                    pval = row.get("pvalue", row.get("NOM p-val", np.nan))
                if "p.adjust" in row or "FDR q-val" in row:
                    fdr = row.get("p.adjust", row.get("FDR q-val", np.nan))
                used_term = row.get("Term", term)

            # precomputed from our run_gsea
            if "gsea_details" in getattr(df, "attrs", {}):
                details = df.attrs["gsea_details"]
                key = None
                for k in details:
                    if str(k).strip().lower() == str(term).strip().lower():
                        key = k
                        break
                if key and isinstance(details[key], dict):
                    d = details[key]
                    RES = d.get("RES")
                    hits = d.get("hits", [])
                    if "nes" in d:
                        nes = d["nes"]
                    if "pval" in d:
                        pval = d["pval"]
                    if "fdr" in d:
                        fdr = d["fdr"]

        # (optional future: recompute via gseapy if needed)

        # If still no RES, compute a basic RES (approximation; for exact use run_gsea + stored)
        if RES is None:
            # Try to recover genes for the term (leading_edge / gene lists if present).
            # Note: leading_edge is only a subset of the full set — the curve is approximate.
            gene_set = set()
            if gsea_result is not None and term is not None and "Term" in gsea_result.columns:
                try:
                    row = gsea_result.loc[
                        gsea_result["Term"].astype(str).str.lower() == str(term).lower()
                    ].iloc[0]
                    for col in ("leading_edge", "Lead_genes", "geneID", "Genes", "genes"):
                        if col not in gsea_result.columns:
                            continue
                        raw = row.get(col)
                        if isinstance(raw, str) and raw.strip():
                            gene_set = {
                                g.strip() for g in raw.replace(",", ";").split(";") if g.strip()
                            }
                            break
                        if isinstance(raw, (list, tuple, set)):
                            gene_set = {str(g) for g in raw}
                            break
                except Exception:
                    pass
            if not gene_set:
                # last resort: empty plot
                logger.warning(
                    "Could not recover gene set or RES for term %s. Plotting empty.", term
                )
                fig, ax = _empty_placeholder_fig(
                    f"No data for term {term}", figsize=figsize, dpi=dpi
                )
                _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
                return fig, ax

            # Weighted KS running enrichment score (classic GSEA-style).
            # Prefer precomputed RES from run_gsea (.attrs["gsea_details"]); this path is
            # only a fallback when that payload is missing. Keep the raw signed curve
            # (can go negative for downregulated sets) — never min-max to [0, 1], which
            # would destroy sign and contradict the NES annotation.
            logger.warning(
                "gseaplot: no precomputed RES for term %r; computing an approximate "
                "running enrichment score. Prefer results from scat.run_gsea() so "
                "gsea_details stores the exact curve.",
                term,
            )
            # Classic prerank walks the list high→low by score; unsorted Series
            # (e.g. all_results['logFC'] still ordered by active_score) yields a
            # wrong running ES.
            ranked = ranked.astype(float)
            ranked = ranked.sort_values(ascending=False, kind="mergesort")
            N = len(ranked)
            k = len(gene_set & set(ranked.index))
            if k == 0:
                RES = [0.0] * N
                hits = []
            else:
                weights = np.abs(ranked.values.astype(float, copy=False))
                hit_idx = [i for i, g in enumerate(ranked.index) if g in gene_set]
                sum_hit = float(weights[hit_idx].sum()) or 1.0
                miss = 1.0 / (N - k) if k < N else 0.0
                running = 0.0
                RES = []
                hits = []
                for i, g in enumerate(ranked.index):
                    if g in gene_set:
                        running += weights[i] / sum_hit
                        hits.append(i)
                    else:
                        running -= miss
                    RES.append(running)

        # Now plot
        if ax is not None:
            logger.warning(
                "gseaplot creates a 3-panel figure and does not support single `ax`. "
                "Returning a new figure."
            )
        fig, axes = plt.subplots(
            3,
            1,
            figsize=figsize,
            dpi=dpi,
            gridspec_kw={"height_ratios": [0.52, 0.12, 0.36], "hspace": 0.03},
            sharex=True,
            constrained_layout=True,
        )
        ax1, ax2, ax3 = axes  # RES, hits, ranked
        _created = True

        # Align RES and ranked metric lengths defensively
        res_arr = np.asarray(RES, dtype=float)
        rank_vals = np.asarray(ranked.values, dtype=float)
        n_pts = min(len(res_arr), len(rank_vals))
        res_arr = res_arr[:n_pts]
        rank_vals = rank_vals[:n_pts]
        x = np.arange(n_pts)

        # 1. RES curve (+ decoupler-style peak ES marker line)
        _register_scat_colormaps()
        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        ax1.plot(x, res_arr, color=color, linewidth=1.35 if fs >= 8 else 1.0, zorder=3)
        ax1.axhline(0, color=_DEFAULT_REF_LINE, linewidth=0.6, linestyle="--", alpha=0.8, zorder=1)
        ax1.fill_between(x, res_arr, 0, alpha=0.14, color=color, zorder=2)
        if n_pts > 0 and np.isfinite(res_arr).any():
            peak_idx = int(np.nanargmax(np.abs(res_arr)))
            peak_val = float(res_arr[peak_idx])
            ax1.axvline(peak_idx, color=color, linestyle="--", linewidth=0.8, alpha=0.85, zorder=2)
            ax1.scatter(
                [peak_idx],
                [peak_val],
                s=22,
                color=color,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
        ax1.set_ylabel("Enrichment score (ES)", fontsize=fs)
        ax1.set_title(
            title or (_strip_term_id(used_term) if used_term else "GSEA"),
            fontsize=fs + 0.5,
            fontweight=title_fw,
            pad=5,
        )
        setup_ax(ax1, labelsize=fs, ticksize=_sub_fs(fs, 1), outward=None)
        ax1.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # Clean statistical annotation (skip NaN fields)
        stat_lines = []
        if np.isfinite(nes):
            stat_lines.append(f"NES = {nes:.2f}")
        if np.isfinite(pval):
            # A permutation P of 0 means "below the resolution of the permutations".
            if pval > 0:
                stat_lines.append(f"P = {pval:.2g}")
            elif nperm:
                stat_lines.append(_format_p(pval, floor=1.0 / float(nperm)))
            else:
                stat_lines.append("P below permutation resolution")
        if np.isfinite(fdr):
            if fdr > 0:
                stat_lines.append(f"FDR = {fdr:.2g}")
            elif nperm:
                stat_lines.append(_format_p(fdr, symbol="FDR", floor=1.0 / float(nperm)))
        if stat_lines:
            # Opposite corner from the peak: the curve is empty there.
            top_half = not (n_pts and np.isfinite(res_arr).any()) or peak_val >= 0
            ax1.text(
                0.98 if top_half else 0.02,
                0.95 if top_half else 0.05,
                "\n".join(stat_lines),
                transform=ax1.transAxes,
                ha="right" if top_half else "left",
                va="top" if top_half else "bottom",
                fontsize=_sub_fs(fs, 1),
                color=INK,
            )

        # 2. Hits barcode + rasterized 1D color strip
        ax2.set_ylim(-0.5, 0.5)
        if n_pts > 0:
            norm = _make_diverging_norm(rank_vals, vcenter=0.0)
            strip = rank_vals[np.newaxis, :]
            ax2.imshow(
                strip,
                aspect="auto",
                cmap=cmap,
                norm=norm,
                extent=(-0.5, n_pts - 0.5, -0.5, -0.18),
                interpolation="nearest",
                rasterized=True,
                zorder=1,
            )
        if hits:
            valid_hits = [h for h in hits if 0 <= h < n_pts]
            if valid_hits:
                ax2.vlines(
                    valid_hits, -0.15, 0.42, colors=INK, linewidth=0.55, alpha=0.85, zorder=2
                )
        ax2.set_yticks([])
        ax2.set_ylabel("Hits", fontsize=fs, rotation=0, ha="right", va="center")
        sns.despine(ax=ax2, top=True, right=True, left=True, bottom=True)
        ax2.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # 3. Ranked metric (bars for small sets; fast fill_between for genome-wide >500 genes)
        if n_pts > 0:
            if n_pts <= 500:
                norm_bar = _make_diverging_norm(rank_vals, vcenter=0.0)
                bar_colors = (
                    plt.get_cmap(cmap)(norm_bar(rank_vals)) if norm_bar is not None else color
                )
                ax3.bar(
                    x,
                    rank_vals,
                    color=bar_colors,
                    width=1.0,
                    edgecolor="none",
                    **_rasterize_kwargs(),
                )
            else:
                pos_mask = rank_vals >= 0
                ax3.fill_between(
                    x,
                    rank_vals,
                    0,
                    where=pos_mask,
                    color="#C84C3A",
                    alpha=0.55,
                    linewidth=0,
                    **_rasterize_kwargs(),
                )
                ax3.fill_between(
                    x,
                    rank_vals,
                    0,
                    where=~pos_mask,
                    color="#3B4992",
                    alpha=0.55,
                    linewidth=0,
                    **_rasterize_kwargs(),
                )
            # Mark zero-cross rank if metric changes sign
            sign_changes = np.where(np.diff(np.signbit(rank_vals)))[0]
            if sign_changes.size > 0:
                zc = int(sign_changes[0])
                ax3.axvline(zc, color=_DEFAULT_REF_LINE, linestyle=":", linewidth=0.7, alpha=0.9)
        ax3.axhline(0, color=INK, linewidth=0.5, alpha=0.75)
        ax3.set_ylabel("Ranked metric", fontsize=fs)
        ax3.set_xlabel("Rank in ordered dataset", fontsize=fs)
        ax3.set_xlim(-0.5, max(n_pts - 0.5, 0.5))

        ax3.text(
            0.02,
            0.94,
            pheno_pos,
            transform=ax3.transAxes,
            va="top",
            ha="left",
            fontsize=_sub_fs(fs, 1),
            color="#BB0021",
        )
        ax3.text(
            0.98,
            0.06,
            pheno_neg,
            transform=ax3.transAxes,
            va="bottom",
            ha="right",
            fontsize=_sub_fs(fs, 1),
            color="#3B4992",
        )

        setup_ax(ax3, labelsize=fs, ticksize=_sub_fs(fs, 1), outward=None)
        from matplotlib.ticker import MaxNLocator

        ax3.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        with suppress(Exception):
            fig.align_ylabels([ax1, ax2, ax3])

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax1


def enrich_barplot(
    enrich_df,
    top_n=_DEFAULT_TOP_N_ENRICH,
    title="Enrichment Barplot",
    save_path=None,
    *,
    x: str | None = None,
    color_by: str | None = None,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    fontsize: float | int = _DEFAULT_FONTSIZE,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    cmap: str | None = None,
    strip_go_id: bool = True,
    context: str | None = None,
    vmin: float | str | None = None,
    vmax: float | str | None = None,
    vcenter: float | None = None,
    kw_bar: dict | None = None,
    **kwargs,
):
    """Horizontal barplot of top enrichment terms (true bars, not a dotplot alias).

    Bars are ordered by significance (ascending ``p.adjust`` when present).
    Bar length defaults to ``-log10(p.adjust)`` (or ``Count`` / ``GeneRatio`` /
    ``NES`` when those are the only sensible numeric columns). Color encodes
    the same padj scale by default.

    Parameters
    ----------
    enrich_df : DataFrame
        Output of :func:`run_enrichment` / :func:`run_gsea` / :func:`compare_enrichment`.
    top_n : int
        Number of top terms to show.
    x : str, optional
        Numeric column for bar length. Auto: ``-log10(p.adjust)`` if padj exists,
        else ``NES``, ``Count``, or ``GeneRatio``.
    color_by : str, optional
        Column for bar colors (default: same as length metric when padj-based).
    """
    _ = kwargs  # absorb legacy kwargs from older call sites
    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
        )
        row_scale = min(1.0, float(fontsize) / _DEFAULT_FONTSIZE)
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            logger.warning("Enrichment dataframe is empty. Nothing to plot.")
            fig, ax0 = _empty_placeholder_fig("No enrichment terms to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        df = _floor_permutation_p(enrich_df.copy())
        # Term labels. Prefer Description per row, but only where it carries real
        # text. Bundled GO/KEGG libraries ship Description as an empty string OR as
        # NaN (the readable name and ID both live in Term). A bare ``.ne("")`` guard
        # is not enough: ``NaN`` becomes the literal string ``"nan"`` under
        # ``astype(str)`` and slips through, blanking every bar with "nan". Coalesce
        # to Term wherever Description is missing/empty (matching enrich_dotplot,
        # which prefers Term first).
        if "Description" not in df.columns and "Term" not in df.columns:
            raise ValueError("enrich_barplot requires a 'Term' or 'Description' column.")
        if "Description" in df.columns:
            # pandas 3: Series.astype(str) leaves NA as float nan (not "nan"),
            # so fill first or the coalescing mask never fires.
            desc = _as_text_series(df["Description"])
            desc_missing = desc.eq("") | desc.str.lower().isin(("nan", "none", "null"))
            if "Term" in df.columns:
                term = _as_text_series(df["Term"])
                df["_term_label"] = desc.where(~desc_missing, term)
            else:
                df["_term_label"] = desc.mask(desc_missing, "")
        else:
            df["_term_label"] = _as_text_series(df["Term"])
        term_col = "_term_label"

        padj_col = None
        for c in ("p.adjust", "padj", "Adjusted P-value", "FDR q-val"):
            if c in df.columns:
                padj_col = c
                break

        # Resolve bar length column / derived metric
        use_neglog = False
        if x is None:
            if padj_col is not None:
                use_neglog = True
                x_label = _LABEL_NEGLOG10_PADJ
            elif "NES" in df.columns:
                x = "NES"
                x_label = "NES"
            elif "Count" in df.columns:
                x = "Count"
                x_label = "Count"
            elif "GeneRatio" in df.columns:
                x = "GeneRatio"
                x_label = "GeneRatio"
            else:
                raise ValueError(
                    "enrich_barplot could not infer a numeric length column. "
                    "Pass x= explicitly (e.g. 'Count', 'GeneRatio', 'NES')."
                )
        else:
            x_label = str(x)
            if str(x).replace(" ", "").lower() in {
                "-log10(p.adjust)",
                "-log10(padj)",
                "neg_log10_padj",
            }:
                use_neglog = True
                x_label = _LABEL_NEGLOG10_PADJ

        sort_key: str
        ascending: bool
        if use_neglog:
            if padj_col is None:
                raise ValueError("Cannot compute -log10(p.adjust): no p.adjust column found.")
            df["_bar_x"] = -np.log10(
                pd.to_numeric(df[padj_col], errors="coerce").clip(lower=1e-300)
            )
            sort_key = padj_col
            ascending = True
        else:
            if x not in df.columns:
                raise ValueError(f"x={x!r} not found in enrichment columns: {list(df.columns)}")
            df["_bar_x"] = pd.to_numeric(df[x], errors="coerce")
            # x is validated above (in columns); keep str for mypy/sort_values.
            sort_key = x if isinstance(x, str) else "_bar_x"
            ascending = False if str(x).upper() == "NES" or str(x) == "Count" else False
            if padj_col is not None:
                sort_key = padj_col
                ascending = True

        df = df.dropna(subset=["_bar_x"])
        if df.empty:
            fig, ax0 = _empty_placeholder_fig("No numeric enrichment values to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        df = df.sort_values(sort_key, ascending=ascending).head(int(top_n))
        # Horizontal bar: most significant at top
        df = df.iloc[::-1]

        color_vals = None
        cbar_label = None
        color_src = None
        if color_by is None and padj_col is not None:
            color_src = padj_col
        elif color_by is not None and color_by in df.columns:
            color_src = color_by
        if color_src is not None:
            plotted, cbar_label = _enrichment_color_values(df[color_src], color_src)
            color_vals = pd.Series(plotted, index=df.index)
            if cbar_label is None:
                cbar_label = color_src

        _created = ax is None
        if ax is None:
            fig, ax = plt.subplots(
                figsize=(figsize[0], max(figsize[1], (0.35 * len(df) + 1.5) * row_scale)),
                dpi=dpi,
                constrained_layout=True,
            )
        else:
            fig = ax.figure

        y = np.arange(len(df))
        # Wrap instead of one long line: on a single column the names used to leave
        # almost no width for the bars.
        wrap_width = 30 if fig.get_size_inches()[0] < 4.5 else 40
        labels = [
            _wrap_term(_strip_term_id(lab) if strip_go_id else lab, width=wrap_width)
            for lab in df[term_col].astype(str).tolist()
        ]
        widths = df["_bar_x"].to_numpy(dtype=float)

        _register_scat_colormaps()
        extra_bar = dict(kw_bar) if kw_bar else {}
        if color_vals is not None and color_vals.notna().any():
            c_arr = color_vals.to_numpy(dtype=float)
            has_neg = bool(np.isfinite(c_arr).any() and np.nanmin(c_arr) < 0)
            is_diverging = has_neg or (vcenter is not None) or (str(color_src).upper() == "NES")
            resolved_cmap = (
                cmap
                if cmap is not None
                else (_DEFAULT_CMAP_DIVERGING if is_diverging else _DEFAULT_CMAP_SEQUENTIAL)
            )
            eff_vcenter = vcenter if vcenter is not None else (0.0 if is_diverging else None)
            norm = check_colornorm(vmin=vmin, vmax=vmax, vcenter=eff_vcenter, values=c_arr)
            if norm is None:
                norm = Normalize(vmin=0.0, vmax=1.0)
            cmap_obj = plt.get_cmap(resolved_cmap)
            colors = cmap_obj(norm(c_arr))
            bar_kw: dict[str, Any] = {
                "color": colors,
                "edgecolor": "white",
                "linewidth": 0.35,
                "height": 0.72,
                "zorder": 3,
            }
            bar_kw.update(extra_bar)
            bars = ax.barh(y, widths, **bar_kw)
            # When color repeats the bar length the axis already is the scale.
            redundant = np.allclose(c_arr, widths, equal_nan=True)
            if not redundant:
                sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
                sm.set_array([])
                cbar = fig.colorbar(sm, ax=ax, shrink=0.55, aspect=18, pad=0.025)
                cbar.set_label(
                    _prettify_column_label(str(cbar_label)),
                    fontsize=_cbar_fs(fontsize),
                    rotation=270,
                    labelpad=11,
                )
                _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 2.0))
        else:
            bar_kw = {
                "color": BLUE,
                "edgecolor": "white",
                "linewidth": 0.35,
                "height": 0.72,
                "zorder": 3,
            }
            bar_kw.update(extra_bar)
            bars = ax.barh(y, widths, **bar_kw)

        if np.any(widths < 0) and np.any(widths > 0):
            ax.axvline(0, color=INK, linewidth=0.6, alpha=0.8, zorder=2)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=_sub_fs(fontsize, 1), linespacing=1.05)
        ax.set_xlabel(_prettify_column_label(x_label), fontsize=fontsize)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=8,
            )
        ax.tick_params(axis="x", labelsize=_sub_fs(fontsize, 1))
        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5))
        ax.xaxis.grid(True, linestyle=":", color="#E0E0E0", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)
        _ = bars  # used for drawing; silence unused in some linters

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax


def _split_gene_cell(v: Any) -> list[str]:
    """Parse one enrichment-table gene-list cell into a clean gene list.

    Accepts a Python list/tuple/set already, or a delimited string (tries
    ``;``, then ``/``, then ``,`` — covers this package's own ``Genes`` /
    ``Genes_list`` / ``leading_edge`` columns as well as clusterProfiler-style
    ``geneID`` (``/``-joined) tables from elsewhere).
    """
    if isinstance(v, (list, tuple, set, np.ndarray, pd.Series)):
        return [str(g).strip() for g in v if str(g).strip()]
    s = "" if v is None else str(v)
    if not s or s.lower() in ("nan", "none"):
        return []
    for sep in (";", "/", ","):
        if sep in s:
            return [g.strip() for g in s.split(sep) if g.strip()]
    return [s.strip()] if s.strip() else []


def _spring_layout(
    n: int, edges: list[tuple[int, int]], weights: list[float], *, seed: int = 0, n_iter: int = 200
) -> np.ndarray:
    """Minimal Fruchterman-Reingold force-directed layout (numpy only, no
    networkx dependency — see :func:`enrich_network_plot`)."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1.0, 1.0, size=(n, 2))
    if n <= 1:
        return pos
    k = 1.0 / np.sqrt(n)
    edge_arr = np.asarray(edges, dtype=int) if edges else np.empty((0, 2), dtype=int)
    w_arr = np.asarray(weights, dtype=float) if weights else np.empty((0,), dtype=float)
    for it in range(n_iter):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(dist, 1e-3)
        rep = (k * k / dist**2)[..., None] * (delta / dist[..., None])
        disp = rep.sum(axis=1)
        if edge_arr.shape[0]:
            i_idx, j_idx = edge_arr[:, 0], edge_arr[:, 1]
            d = pos[i_idx] - pos[j_idx]
            dist_ij = np.linalg.norm(d, axis=1) + 1e-3
            f = (dist_ij**2 / k) * (0.4 + w_arr)
            step = (d / dist_ij[:, None]) * f[:, None]
            np.subtract.at(disp, i_idx, step)
            np.add.at(disp, j_idx, step)
        temp = 0.12 * (1.0 - it / max(n_iter, 1))
        disp_len = np.linalg.norm(disp, axis=1, keepdims=True)
        disp_len[disp_len < 1e-9] = 1.0
        pos = pos + disp / disp_len * np.minimum(disp_len, temp)
        pos = pos - pos.mean(axis=0)
    return pos


def _node_outline_points(ax, pos: np.ndarray, areas) -> tuple[np.ndarray, np.ndarray]:
    """Sample points on each marker disk (data coords) so labels avoid whole nodes."""
    fig = ax.figure
    if hasattr(fig, "draw_without_rendering"):
        fig.draw_without_rendering()
    radius = np.sqrt(np.asarray(areas, dtype=float) / np.pi) * fig.dpi / 72.0
    theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    centre = ax.transData.transform(pos)
    ring = [centre]
    for frac in (0.55, 1.0):
        offset = np.stack([np.cos(theta), np.sin(theta)], axis=1)[None] * radius[:, None, None]
        ring.append((centre[:, None, :] + offset * frac).reshape(-1, 2))
    points = ax.transData.inverted().transform(np.concatenate(ring))
    return points[:, 0], points[:, 1]


def enrich_network_plot(
    enrich_df,
    top_n: int = 30,
    *,
    gene_col: str | None = None,
    similarity: str = "jaccard",
    min_similarity: float = 0.2,
    size_by: str | None = None,
    color_by: str | None = None,
    cmap: str = _DEFAULT_CMAP_SEQUENTIAL,
    node_scale: float = 1.0,
    label_top_n: int | None = None,
    label_repel: bool = True,
    seed: int = 0,
    n_iter: int = 200,
    title: str = "Enrichment Map",
    figsize=_DEFAULT_FIGSIZE_TALL,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    context: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
):
    """
    Enrichment map: a term-similarity network for one enrichment table
    (:func:`run_enrichment` / :func:`run_go` / :func:`run_kegg` /
    :func:`run_gsea` output), inspired by SCP's / clusterProfiler's
    ``emapplot``.

    Nodes are the top-``top_n`` most significant terms; an edge is drawn
    between two terms when the Jaccard (or overlap) similarity of their gene
    sets is >= ``min_similarity``, so clusters of overlapping terms visually
    group together — this is usually more informative than a flat bar/dot
    list when many redundant GO terms pass significance. Node position uses a
    small built-in force-directed layout (pure numpy; no networkx dependency
    is required).

    Parameters
    ----------
    enrich_df
        Enrichment result table. Needs a term-name column (``Term`` /
        ``Description``) and a gene-list column (auto-detected among
        ``"Genes_list"``, ``"Genes"``, ``"leading_edge"``, ``"geneID"``,
        ``"genes"``, ``"core_enrichment"`` — override with ``gene_col``).
    top_n
        Number of most-significant terms to include as nodes.
    similarity : {"jaccard", "overlap"}
        Gene-set similarity metric for edges. ``"jaccard"`` = ``|A∩B|/|A∪B|``;
        ``"overlap"`` (overlap coefficient) = ``|A∩B|/min(|A|,|B|)``, which is
        more forgiving when term sizes differ a lot.
    min_similarity
        Minimum similarity to draw an edge between two terms.
    size_by, color_by
        Numeric columns for node size / color. Default: size by
        ``-log10(p.adjust)`` (else ``Count``), color by ``p.adjust`` (else
        ``NES``).
    label_top_n
        Only label the N most significant nodes (default: label all nodes
        shown — fine for the default ``top_n=30``; lower this for very
        crowded maps).

    Examples
    --------
    >>> go = scat.run_go(candidates.index.tolist(), organism="mouse", adata=adata)
    >>> scat.pl.enrich_network_plot(go, top_n=25, min_similarity=0.25)
    """
    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            label_fontsize=None,
            default_figsize=_DEFAULT_FIGSIZE_TALL,
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            logger.warning("Enrichment dataframe is empty. Nothing to plot.")
            fig, ax0 = _empty_placeholder_fig(
                "No enrichment terms to plot", figsize=figsize, dpi=dpi
            )
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        sim_norm = str(similarity).lower().strip()
        if sim_norm not in ("jaccard", "overlap"):
            raise ValueError(f"similarity must be 'jaccard' or 'overlap'; got {similarity!r}")

        df = _floor_permutation_p(enrich_df.copy())

        # Term label: prefer Description, coalesce to Term (bundled GO/KEGG
        # ship Description as "" — same convention as enrich_barplot).
        if "Description" not in df.columns and "Term" not in df.columns:
            raise ValueError("enrich_network_plot requires a 'Term' or 'Description' column.")
        if "Description" in df.columns:
            desc = _as_text_series(df["Description"])
            desc_missing = desc.eq("") | desc.str.lower().isin(("nan", "none", "null"))
            df["_term_label"] = (
                desc.where(~desc_missing, _as_text_series(df["Term"]))
                if "Term" in df.columns
                else desc.mask(desc_missing, "")
            )
        else:
            df["_term_label"] = _as_text_series(df["Term"])

        gene_col_resolved = gene_col
        if gene_col_resolved is None:
            for cand in (
                "Genes_list",
                "Genes",
                "leading_edge",
                "geneID",
                "genes",
                "core_enrichment",
            ):
                if cand in df.columns:
                    gene_col_resolved = cand
                    break
        if gene_col_resolved is None or gene_col_resolved not in df.columns:
            raise ValueError(
                "enrich_network_plot could not find a gene-list column. Pass gene_col= "
                f"explicitly (available columns: {list(df.columns)})."
            )

        padj_col = None
        for c in ("p.adjust", "padj", "Adjusted P-value", "FDR q-val"):
            if c in df.columns:
                padj_col = c
                break

        if size_by is None:
            if padj_col is not None:
                df["_size_val"] = -np.log10(
                    pd.to_numeric(df[padj_col], errors="coerce").clip(lower=1e-300)
                )
                size_label = _LABEL_NEGLOG10_PADJ
            elif "Count" in df.columns:
                df["_size_val"] = pd.to_numeric(df["Count"], errors="coerce")
                size_label = "Count"
            else:
                df["_size_val"] = 1.0
                size_label = None
        else:
            df["_size_val"] = pd.to_numeric(df[size_by], errors="coerce")
            size_label = size_by

        if color_by is None:
            color_by = (
                padj_col if padj_col is not None else ("NES" if "NES" in df.columns else None)
            )
        color_label = color_by

        sort_col = padj_col if padj_col is not None else "_size_val"
        sort_asc = padj_col is not None
        df = df.sort_values(sort_col, ascending=sort_asc).head(int(top_n)).reset_index(drop=True)
        df["_genes"] = df[gene_col_resolved].apply(_split_gene_cell)
        df = df[df["_genes"].map(len) > 0].reset_index(drop=True)

        if df.empty:
            fig, ax0 = _empty_placeholder_fig(
                "No terms with a usable gene list to plot", figsize=figsize, dpi=dpi
            )
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        n = len(df)
        gene_sets = [set(g) for g in df["_genes"]]
        edges: list[tuple[int, int]] = []
        weights: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(gene_sets[i] & gene_sets[j])
                if inter == 0:
                    continue
                if sim_norm == "jaccard":
                    denom = len(gene_sets[i] | gene_sets[j])
                else:
                    denom = min(len(gene_sets[i]), len(gene_sets[j]))
                sim = inter / denom if denom else 0.0
                if sim >= min_similarity:
                    edges.append((i, j))
                    weights.append(sim)

        pos = _spring_layout(n, edges, weights, seed=seed, n_iter=n_iter)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        if edges:
            from matplotlib.collections import LineCollection

            segs = [[pos[i], pos[j]] for i, j in edges]
            w_arr = np.asarray(weights, dtype=float)
            lc = LineCollection(
                segs,
                colors=GRAY,
                linewidths=0.4 + 2.2 * w_arr,
                alpha=0.35 + 0.35 * w_arr,
                zorder=1,
                **_rasterize_kwargs(),
            )
            ax.add_collection(lc)

        raw_size = df["_size_val"].to_numpy(dtype=float)
        raw_size = np.nan_to_num(
            raw_size, nan=np.nanmin(raw_size) if np.isfinite(raw_size).any() else 1.0
        )
        smin, smax = np.nanmin(raw_size), np.nanmax(raw_size)
        if smax > smin:
            node_sizes = 40.0 + (raw_size - smin) / (smax - smin) * 260.0
        else:
            node_sizes = np.full(n, 120.0)
        node_sizes = node_sizes * node_scale * _marker_scale(fontsize)

        _register_scat_colormaps()
        cbar_shown = None
        if color_label is not None and color_label in df.columns:
            color_vals, cbar_lab = _enrichment_color_values(df[color_label], color_label)
            if cbar_lab is None:
                cbar_lab = color_label
            sc = ax.scatter(
                pos[:, 0],
                pos[:, 1],
                s=node_sizes,
                c=color_vals,
                cmap=cmap,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
                **_rasterize_kwargs(),
            )
            cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02, aspect=20)
            cbar.set_label(cbar_lab, fontsize=_cbar_fs(fontsize), rotation=270, labelpad=12)
            cbar_shown = cbar_lab
            _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 2))
        else:
            ax.scatter(
                pos[:, 0],
                pos[:, 1],
                s=node_sizes,
                c=TEAL,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
                **_rasterize_kwargs(),
            )

        label_n = n if label_top_n is None else min(int(label_top_n), n)
        halo = _label_path_effects(linewidth=2.0)
        texts = []
        for i in range(label_n):
            txt = ax.text(
                pos[i, 0],
                pos[i, 1],
                _wrap_term(_strip_term_id(df.loc[i, "_term_label"]), width=24, max_lines=3),
                fontsize=_sub_fs(fontsize, 2.5),
                color=INK,
                ha="center",
                va="center",
                linespacing=1.05,
                path_effects=halo,
                zorder=5,
            )
            texts.append(txt)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        x_span = max(float(pos[:, 0].max() - pos[:, 0].min()), 1.0)
        y_span = max(float(pos[:, 1].max() - pos[:, 1].min()), 1.0)
        ax.set_xlim(pos[:, 0].min() - x_span * 0.14, pos[:, 0].max() + x_span * 0.14)
        ax.set_ylim(pos[:, 1].min() - y_span * 0.14, pos[:, 1].max() + y_span * 0.14)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=8,
            )
        if size_label is not None and smax > smin and size_label != cbar_shown:
            reps = [smin, (smin + smax) / 2.0, smax]
            ax.legend(
                handles=[
                    ax.scatter(
                        [],
                        [],
                        s=(40.0 + (v - smin) / (smax - smin) * 260.0)
                        * node_scale
                        * _marker_scale(fontsize),
                        c=GRAY,
                        edgecolors="white",
                        label=f"{v:.3g}",
                    )
                    for v in reps
                ],
                title=_prettify_column_label(size_label),
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                frameon=False,
                labelspacing=0.9,
                handletextpad=0.9,
                fontsize=_sub_fs(fontsize, 1.5),
                title_fontsize=_sub_fs(fontsize, 1.5),
            )
        # Last: labels are placed for the final axes size, clear of whole nodes.
        disk_x, disk_y = _node_outline_points(ax, pos, node_sizes)
        _maybe_repel_labels(
            texts,
            disk_x,
            disk_y,
            ax,
            label_repel=label_repel,
            marker_areas=np.asarray(node_sizes)[: len(texts)],
            drop_overlaps=label_top_n is None,
        )

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        return fig, ax
