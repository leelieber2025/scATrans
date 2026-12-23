"""Grouped differential-expression plots inspired by scRNAtoolVis jjVolcano.

The default displays comparison on x and log2 fold change on y. This is not a
series of conventional logFC-versus-significance volcano panels. See the guide
for the reference and the optional signed-significance display.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ._palettes import BLUE, GRAY, INK, RED
from ._sets import _GENE_ALIASES, _LOGFC_ALIASES, _PADJ_ALIASES, _PVAL_ALIASES, _match_column
from ._style import (
    _DEFAULT_DPI,
    _DEFAULT_FONTSIZE,
    _LABEL_LOG2FC,
    _LABEL_NEGLOG10,
    _label_path_effects,
    _marker_scale,
    _maybe_repel_labels,
    _rasterize_kwargs,
    _resolve_display_params,
    _style_context_if,
    _sub_fs,
    setup_ax,
)
from ._utils import _safe_neg_log10, _save_and_maybe_show
from ._volcano import _volcano_add_regulate


def _normalize_p_type(p_type):
    """Normalize p_type to 'adj' or 'nominal' (matching tl.filter conventions)."""
    if p_type is None:
        return "adj"
    key = str(p_type).lower().strip()
    if key in {"adj", "padj", "p_adj", "fdr", "adjusted", "qval"}:
        return "adj"
    if key in {"nominal", "pval", "p_val", "pvalue", "raw", "unadjusted", "p"}:
        return "nominal"
    raise ValueError(
        f"p_type must be 'adj' or 'nominal' (aliases: padj/p_adj/fdr, pval/p_val/raw), got {p_type!r}"
    )


def _prepare_grouped_de(
    results,
    *,
    group_col=None,
    group_order=None,
    gene_col=None,
    logfc_col=None,
    padj_col=None,
    pval_col=None,
    p_type="adj",
):
    """Normalize DE aliases without guessing missing significance or duplicates."""
    from ..enrich.temporal import TemporalEnrichmentResult
    from ..tl.compare import CompareDEResult

    metadata = {}
    if isinstance(results, TemporalEnrichmentResult):
        metadata["design"] = deepcopy(results.metadata)
        results = results.de_results
    if isinstance(results, CompareDEResult):
        metadata["de"] = deepcopy(results.meta)
        if results.failed:
            raise ValueError(
                f"Some comparisons failed: {results.failed}. Resolve them or explicitly pass results.results to plot only successful groups."
            )
        results = results.results
    if isinstance(results, pd.DataFrame):
        if results.empty:
            items = []
        else:
            group_col = group_col or _match_column(
                results.columns, ("group", "cluster", "condition", "comparison")
            )
            if group_col is None or group_col not in results:
                raise ValueError(
                    "Long-format input requires group_col (e.g. 'group', 'cluster', 'condition')"
                )
            if results[group_col].isna().any():
                raise ValueError("Comparison/group labels cannot be missing")
            items = [
                (group, results.loc[results[group_col].eq(group)])
                for group in pd.unique(results[group_col])
            ]
    elif isinstance(results, Mapping):
        items = list(results.items())
    else:
        raise TypeError(
            "results must be a mapping, long-format DataFrame, CompareDEResult, or TemporalEnrichmentResult"
        )
    groups = [str(group) for group, _ in items]
    if any(pd.isna(group) or not str(group).strip() for group, _ in items):
        raise ValueError("Comparison/group labels cannot be empty")
    if len(set(groups)) != len(groups):
        raise ValueError("Comparison names must have unique string representations")
    order = groups if group_order is None else list(map(str, group_order))
    if len(set(order)) != len(order) or set(order) != set(groups):
        raise ValueError("group_order must contain each comparison exactly once")
    frames = []
    for group, frame in items:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"Comparison {group!r} must be a DataFrame")
        if frame.empty:
            continue
        if not frame.columns.is_unique:
            raise ValueError("DE column names must be unique")
        gcol = gene_col or _match_column(frame.columns, _GENE_ALIASES)
        lcol = logfc_col or (
            "logFC" if "logFC" in frame else _match_column(frame.columns, _LOGFC_ALIASES)
        )
        if p_type == "nominal":
            pcol = pval_col or (
                "p_val" if "p_val" in frame else _match_column(frame.columns, _PVAL_ALIASES)
            )
            if pcol is None or pcol not in frame:
                raise ValueError(f"No nominal p-value column for {group!r}; set pval_col.")
        else:
            pcol = padj_col or (
                "p_adj" if "p_adj" in frame else _match_column(frame.columns, _PADJ_ALIASES)
            )
            if pcol is None or pcol not in frame:
                raise ValueError(
                    f"No adjusted p-value/FDR column for {group!r}; set padj_col. Raw p-values are not substituted automatically."
                )
        if lcol is None or lcol not in frame:
            raise ValueError(f"No log2 fold-change column for {group!r}; set logfc_col")
        if gcol is not None and gcol not in frame:
            raise ValueError(f"gene_col={gcol!r} is absent from {group!r}")
        if gcol is None and isinstance(frame.index, pd.RangeIndex):
            raise ValueError(
                "Gene identifiers are required: provide gene_col or a gene-indexed DataFrame"
            )
        raw_genes = pd.Series(frame[gcol].to_numpy() if gcol else frame.index.to_numpy())
        if raw_genes.isna().any() or raw_genes.astype(str).str.strip().eq("").any():
            raise ValueError("Gene identifiers cannot be empty or missing")
        genes = raw_genes.astype(str).str.strip()
        if genes.duplicated().any():
            raise ValueError(
                f"Duplicate gene IDs within comparison {group!r}; resolve duplicates explicitly"
            )
        p_key = "p_val" if p_type == "nominal" else "p_adj"
        numeric = {}
        for name, column in [("logFC", lcol), (p_key, pcol)]:
            source = frame[column].reset_index(drop=True)
            converted = pd.to_numeric(source, errors="coerce")
            if (source.notna() & converted.isna()).any():
                raise ValueError(f"Nonnumeric {column!r} values in {group!r}")
            numeric[name] = converted.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(numeric["logFC"]).any() or np.isinf(numeric[p_key]).any():
            raise ValueError("Infinite logFC or p-value/FDR values are invalid")
        if ((numeric[p_key] < 0) | (numeric[p_key] > 1)).any():
            raise ValueError(
                "Nominal p-values must lie in [0, 1]"
                if p_type == "nominal"
                else "Adjusted p-values/FDR must lie in [0, 1]"
            )
        frames.append(pd.DataFrame({"group": str(group), "gene": genes, **numeric}))
    p_key = "p_val" if p_type == "nominal" else "p_adj"
    table = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(
            {
                "group": pd.Series(dtype=str),
                "gene": pd.Series(dtype=str),
                "logFC": pd.Series(dtype=float),
                p_key: pd.Series(dtype=float),
            }
        )
    )
    rank = {group: i for i, group in enumerate(order)}
    table["group_index"] = table.group.map(rank).astype(int)
    table = table.sort_values(["group_index", "gene"], kind="stable").reset_index(drop=True)
    return table, order, metadata


def compare_volcano_plot(
    results,
    *,
    group_col=None,
    group_order=None,
    gene_col=None,
    logfc_col=None,
    padj_col=None,
    pval_col=None,
    p_type=None,
    y="logFC",
    logfc_cutoff=0.5,
    pval_cutoff=0.05,
    show_nonsignificant=True,
    show_counts=True,
    show_percentages=False,
    show_labels=True,
    top_n=None,
    label_genes=None,
    label_by="logFC",
    label_repel=True,
    label_fontsize=None,
    jitter=0.32,
    seed=42,
    s=9,
    alpha=0.75,
    up_color=RED,
    down_color=BLUE,
    nonsignificant_color=GRAY,
    group_colors=None,
    group_label_position="center",
    background=True,
    add_cutoff_lines=True,
    max_sign=None,
    max_stat=None,
    title=None,
    figsize=None,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    context=None,
    ax=None,
    save_path=None,
    show=True,
    use_style=False,
    return_data=False,
):
    """Compare gene-level DE across groups, with up above zero and down below.

    Parameters
    ----------
    results
        Mapping of comparison names to DE DataFrames, a long DataFrame with
        group_col, CompareDEResult, or run_temporal_enrichment output. All
        contrasts must have the same target/reference interpretation. This
        function never runs DE, recomputes FDR, or pools genes across groups.
    group_order
        Explicit order containing every supplied comparison exactly once.
    gene_col, logfc_col, padj_col, pval_col
        Optional external column names. scATrans, DESeq2, Seurat and limma/edgeR
        aliases are recognized. Gene IDs may be the index. logFC must already
        be log2-scaled. Missing statistics are excluded and returned separately;
        duplicate genes within a group and invalid probabilities raise errors.
    p_type : {'adj', 'nominal'} or None, default None
        Which significance column to use for thresholding, ranking, and signed
        significance display. Default ``None`` uses adjusted p-values (``'adj'``),
        or ``'nominal'`` when ``pval_col`` or ``y='signed_log10_pval'`` is
        explicitly provided. Aliases ``'padj'``/``'fdr'`` and
        ``'pval'``/``'p_val'``/``'raw'`` are accepted.
    y : {'logFC', 'signed_log10_padj', 'signed_log10_pval'}
        Default logFC matches scRNAtoolVis jjVolcano: groups on x, log2 fold
        change on y. Alternative ``signed_log10_padj`` / ``signed_log10_pval``
        displays ``sign(logFC) * -log10(p)`` (direction and significance, not
        effect magnitude). Jitter is horizontal only, reproducible by
        group/gene/seed; vertical values are not jittered.
    logfc_cutoff, pval_cutoff
        Same strict thresholds as volcano_plot: abs(logFC) > logfc_cutoff and
        significance < pval_cutoff. By default (``p_type='adj'``), ``pval_cutoff``
        applies to adjusted p-values; raw p-values are never guessed as FDR
        unless ``p_type='nominal'`` (or ``pval_col``) is requested explicitly.
    show_labels : bool, default True
        Whether to draw gene labels. Set ``False`` to hide all gene labels.
    top_n : int or None, default None
        Number of significant genes labeled PER group PER direction. Does not
        filter plotted genes. Defaults to ``3`` when ``label_genes`` is None,
        or ``0`` when ``label_genes`` is supplied (so passing ``label_genes``
        alone labels only the specified genes; pass ``top_n=3`` alongside
        ``label_genes`` to combine both). Zero disables automatic labels.
        ``label_genes`` accepts a global iterable of gene names or a mapping
        of ``group -> genes``.
    label_by : {'logFC', 'p_adj'}
        Rank automatic labels by absolute effect or smallest FDR respectively,
        with deterministic gene-ID tie breaking. Default follows jjVolcano.
    group_label_position : {'center', 'bottom'}
        Center draws colored group tiles at y=0, similar to jjVolcano. Bottom
        uses ordinary x ticks without obscuring points near zero.
    max_sign, max_stat
        Optional positive display caps, for signed significance and logFC
        respectively. Clipped points use outward triangles; raw statistics and
        y_raw are retained. Zero FDR is plotted using the shared 1e-300 floor.
    return_data
        False returns (Figure, Axes). True returns (Figure, Axes, data), where
        data has points, all_data, excluded, labels, summary, and metadata.
        Summary counts are computed before optional nonsignificant hiding.

    Examples
    --------
    >>> scat.pl.compare_volcano_plot({"Day 1": de_day1, "Week 1": de_week1})
    >>> scat.pl.compare_volcano_plot(run, group_order=["Day 1", "Week 1"])

    Notes
    -----
    Inspired by https://github.com/junjunlab/scRNAtoolVis/blob/master/R/jjVolcano.R.
    The plot compares within-group DE results; differences in significance do
    not constitute a direct between-timepoint interaction test.
    """
    if y not in {"logFC", "signed_log10_padj", "signed_log10_pval"}:
        raise ValueError("y must be 'logFC', 'signed_log10_padj', or 'signed_log10_pval'")
    if p_type is None:
        resolved_p_type = "nominal" if (pval_col is not None or y == "signed_log10_pval") else "adj"
    else:
        resolved_p_type = _normalize_p_type(p_type)
    if p_type is not None and y == "signed_log10_pval" and resolved_p_type == "adj":
        raise ValueError("y='signed_log10_pval' conflicts with p_type='adj'")
    is_signed_y = y in {"signed_log10_padj", "signed_log10_pval"}
    if label_by not in {"logFC", "p_adj", "p_val", "pval", "pvalue"}:
        raise ValueError("label_by must be 'logFC', 'p_adj', or 'p_val'")
    if group_label_position not in {"center", "bottom"}:
        raise ValueError("group_label_position must be 'center' or 'bottom'")
    if not np.isfinite(logfc_cutoff) or logfc_cutoff < 0 or not 0 < pval_cutoff <= 1:
        raise ValueError("Require finite logfc_cutoff >= 0 and 0 < pval_cutoff <= 1")
    resolved_top_n = (0 if label_genes is not None else 3) if top_n is None else top_n
    if (
        isinstance(resolved_top_n, bool)
        or not isinstance(resolved_top_n, (int, np.integer))
        or resolved_top_n < 0
    ):
        raise ValueError("top_n must be a nonnegative integer or None")
    if not 0 <= jitter < 0.5 or not 0 <= alpha <= 1 or not np.isfinite(s) or s <= 0:
        raise ValueError("Require 0 <= jitter < 0.5, 0 <= alpha <= 1 and finite s > 0")
    for cap in (max_sign, max_stat):
        if cap is not None and (not np.isfinite(cap) or cap <= 0):
            raise ValueError("Display caps must be positive finite numbers")
    if y == "logFC" and max_sign is not None:
        raise ValueError("Use max_stat to cap logFC; max_sign is for signed significance")
    if is_signed_y and max_stat is not None:
        raise ValueError("Use max_sign to cap significance; max_stat is for logFC")
    table, order, meta = _prepare_grouped_de(
        results,
        group_col=group_col,
        group_order=group_order,
        gene_col=gene_col,
        logfc_col=logfc_col,
        padj_col=padj_col,
        pval_col=pval_col,
        p_type=resolved_p_type,
    )
    p_key = "p_val" if resolved_p_type == "nominal" else "p_adj"
    neg_log_key = "neg_log10_pval" if resolved_p_type == "nominal" else "neg_log10_padj"
    table["valid"] = table[["logFC", p_key]].notna().all(axis=1)
    reg_input = table if p_key == "p_adj" else table.assign(p_adj=table[p_key])
    table["status"] = _volcano_add_regulate(
        reg_input, logfc_cutoff=logfc_cutoff, pval_cutoff=pval_cutoff
    ).replace({"Normal": "Not significant"})
    table.loc[~table.valid, "status"] = "Missing"
    table[neg_log_key] = _safe_neg_log10(table[p_key])
    table["y_raw"] = table.logFC if y == "logFC" else np.sign(table.logFC) * table[neg_log_key]
    cap = max_stat if y == "logFC" else max_sign
    table["clipped"] = table.y_raw.abs().gt(cap) if cap is not None else False
    table["y"] = table.y_raw.clip(-cap, cap) if cap is not None else table.y_raw

    # A keyed hash makes jitter invariant to row order, group order, and filtering.
    def offset(group, gene):
        key = repr((seed, group, gene)).encode("utf8")
        value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / 2**64
        return (value * 2 - 1) * jitter

    table["x"] = table.group_index.to_numpy() + np.array(
        [offset(g, gene) for g, gene in zip(table.group, table.gene)]
    )
    points = table.loc[
        table.valid & (show_nonsignificant | table.status.isin(["Up", "Down"]))
    ].copy()
    summaries = []
    for group in order:
        subset = table.loc[table.group.eq(group)]
        summaries.append(
            (
                group,
                len(subset),
                int(subset.valid.sum()),
                int((~subset.valid).sum()),
                int(subset.status.eq("Up").sum()),
                int(subset.status.eq("Down").sum()),
                int(subset.status.eq("Not significant").sum()),
            )
        )
    summary = pd.DataFrame(
        summaries,
        columns=["group", "n_input", "n_valid", "n_missing", "up", "down", "nonsignificant"],
    ).set_index("group")
    automatic = []
    if show_labels and resolved_top_n > 0:
        for _, subset in points.loc[points.status.isin(["Up", "Down"])].groupby(
            ["group", "status"], sort=False
        ):
            subset = subset.assign(abs_logFC=subset.logFC.abs())
            columns, ascending = (
                (["abs_logFC", p_key, "gene"], [False, True, True])
                if label_by == "logFC"
                else ([p_key, "abs_logFC", "gene"], [True, False, True])
            )
            automatic.extend(
                subset.sort_values(columns, ascending=ascending, kind="stable")
                .head(resolved_top_n)
                .index
            )

    def gene_set(values):
        return {values} if isinstance(values, str) else set(map(str, values))

    manual = set()
    if show_labels and isinstance(label_genes, Mapping):
        if set(map(str, label_genes)) - set(order):
            raise ValueError("label_genes contains unknown comparison names")
        for group, genes in label_genes.items():
            manual.update(
                points.index[points.group.eq(str(group)) & points.gene.isin(gene_set(genes))]
            )
    elif show_labels and label_genes is not None:
        manual.update(points.index[points.gene.isin(gene_set(label_genes))])
    labels = points.loc[sorted(set(automatic) | manual)].copy()
    default_figsize = (max(6.4, len(order) * 2.0), 5.6)
    figsize, dpi, fontsize, label_fontsize = _resolve_display_params(
        context,
        figsize=figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=label_fontsize,
        default_figsize=default_figsize,
    )
    colors = {"Up": up_color, "Down": down_color, "Not significant": nonsignificant_color}
    if group_colors is not None and (
        not isinstance(group_colors, Mapping) or set(order) - set(group_colors)
    ):
        raise ValueError("group_colors must map every comparison name to a color")
    band_colors = (
        dict(group_colors)
        if group_colors is not None
        else {group: plt.get_cmap("tab20")(i % 20) for i, group in enumerate(order)}
    )
    cutoff = logfc_cutoff if y == "logFC" else float(_safe_neg_log10(pval_cutoff))
    bound = max(
        float(points.y.abs().max()) if len(points) else 0.0,
        min(cutoff, cap) if cap is not None else cutoff,
        0.5,
    )
    limit = bound * 1.35
    created = ax is None
    with _style_context_if(use_style, context):
        if created:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
        else:
            fig = ax.figure
        ax.set_xlim(-0.6, max(len(order) - 0.4, 0.6))
        ax.set_ylim(-limit, limit)
        if background:
            for i, group in enumerate(order):
                values = points.loc[points.group.eq(group), "y"]
                if len(values):
                    lower, upper = min(float(values.min()), 0.0), max(float(values.max()), 0.0)
                    ax.add_patch(
                        Rectangle(
                            (i - 0.43, lower - bound * 0.035),
                            0.86,
                            upper - lower + bound * 0.07,
                            facecolor="#F0F1F3",
                            edgecolor="none",
                            zorder=0,
                        )
                    )
        if add_cutoff_lines and (cap is None or cutoff <= cap):
            for threshold in sorted({-cutoff, cutoff}):
                ax.axhline(threshold, color="#999999", lw=0.65, linestyle="--", zorder=1)
        ax.axhline(0, color="#888888", lw=0.7, zorder=1)
        for status in ["Not significant", "Down", "Up"]:
            subset = points.loc[points.status.eq(status)]
            for marker, mask in [
                ("o", ~subset.clipped),
                ("^", subset.clipped & subset.y.gt(0)),
                ("v", subset.clipped & subset.y.lt(0)),
            ]:
                part = subset.loc[mask]
                if len(part):
                    ax.scatter(
                        part.x,
                        part.y,
                        s=(s if marker == "o" else s * 1.5) * _marker_scale(fontsize),
                        color=colors[status],
                        marker=marker,
                        alpha=alpha if status != "Not significant" else alpha * 0.55,
                        edgecolors="none",
                        zorder=2,
                        **_rasterize_kwargs(),
                    )
        band = min(bound * 0.055, cutoff * 0.65) if cutoff > 0 else bound * 0.04
        if group_label_position == "center":
            for i, group in enumerate(order):
                ax.add_patch(
                    Rectangle(
                        (i - 0.43, -band),
                        0.86,
                        band * 2,
                        facecolor=band_colors[group],
                        alpha=0.22,
                        edgecolor="none",
                        zorder=3,
                    )
                )
                ax.text(
                    i,
                    0,
                    group,
                    ha="center",
                    va="center",
                    fontsize=_sub_fs(fontsize, 1),
                    color=INK,
                    zorder=5,
                    path_effects=_label_path_effects(linewidth=1.5),
                )
            ax.set_xticks([])
        else:
            ax.set_xticks(range(len(order)), order, fontsize=_sub_fs(fontsize, 1))
            ax.set_xlabel("Comparison", fontsize=fontsize)
        if show_counts or show_percentages:
            for i, group in enumerate(order):
                n_valid = int(summary.loc[group, "n_valid"])
                n_up = int(summary.loc[group, "up"])
                n_down = int(summary.loc[group, "down"])
                up_pct = 100.0 * n_up / n_valid if n_valid else 0.0
                down_pct = 100.0 * n_down / n_valid if n_valid else 0.0
                if show_counts and show_percentages:
                    up_txt = f"Up: {n_up} ({up_pct:.1f}%)"
                    down_txt = f"Down: {n_down} ({down_pct:.1f}%)"
                elif show_counts:
                    up_txt = f"Up: {n_up}"
                    down_txt = f"Down: {n_down}"
                else:
                    up_txt = f"Up: {up_pct:.1f}%"
                    down_txt = f"Down: {down_pct:.1f}%"
                ax.text(
                    i,
                    limit * 0.91,
                    up_txt,
                    color=up_color,
                    ha="center",
                    va="center",
                    fontsize=_sub_fs(fontsize, 1),
                )
                ax.text(
                    i,
                    -limit * 0.91,
                    down_txt,
                    color=down_color,
                    ha="center",
                    va="center",
                    fontsize=_sub_fs(fontsize, 1),
                )
        texts = [
            ax.text(
                row.x,
                row.y + np.sign(row.y) * bound * 0.025,
                row.gene,
                fontsize=label_fontsize,
                ha="center",
                va="bottom" if row.y >= 0 else "top",
                color=INK,
                fontstyle="italic",
                zorder=6,
                path_effects=_label_path_effects(linewidth=1.5),
            )
            for row in labels.itertuples()
        ]
        if not len(points):
            message = (
                "No genes to display at the selected thresholds"
                if len(table)
                else "No differential-expression results"
            )
            ax.text(0.5, 0.75, message, transform=ax.transAxes, ha="center", fontsize=fontsize)
        ax.set_ylabel(
            _LABEL_LOG2FC
            if y == "logFC"
            else (
                "sign(logFC) × " + _LABEL_NEGLOG10 + "(P-value)"
                if resolved_p_type == "nominal"
                else "sign(logFC) × " + _LABEL_NEGLOG10 + "(adjusted P)"
            ),
            fontsize=fontsize,
        )
        ax.set_title(
            title if title is not None else "Differential expression across comparisons",
            fontsize=fontsize + 0.5,
            pad=6 + 2.2 * fontsize,
        )
        handles = [
            Line2D(
                [], [], linestyle="", marker="o", markersize=4.5, color=colors[status], label=status
            )
            for status in ["Up", "Down", "Not significant"]
            if status != "Not significant" or show_nonsignificant
        ]
        if points.clipped.any():
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="",
                    marker="^",
                    markersize=4.5,
                    color="#555555",
                    label=f"Clipped at ±{cap:g}",
                )
            )
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=len(handles),
            frameon=False,
            fontsize=_sub_fs(fontsize, 1),
        )
        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1))
        if group_label_position == "center":
            ax.spines["bottom"].set_visible(False)
        if meta.get("design", {}).get("replicate_type") == "pseudo":
            ax.text(
                0.5,
                -0.1,
                "Exploratory: random cell pseudo-replicates",
                transform=ax.transAxes,
                ha="center",
                fontsize=fontsize - 2,
            )
        # Last: labels are placed for the final axes size, clear of counts and names.
        _maybe_repel_labels(
            texts, points.x.to_numpy(), points.y.to_numpy(), ax, label_repel=label_repel
        )
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)
    meta.update(
        group_order=tuple(order),
        y=y,
        p_type=resolved_p_type,
        logfc_cutoff=logfc_cutoff,
        pval_cutoff=pval_cutoff,
        threshold_rule=(
            "abs(logFC) > cutoff and nominal P < cutoff"
            if resolved_p_type == "nominal"
            else "abs(logFC) > cutoff and adjusted P < cutoff"
        ),
        seed=seed,
        show_labels=show_labels,
        top_n=resolved_top_n,
        label_by=label_by,
        zero_fdr_floor=1e-300,
        display_cap=cap,
        group_colors=band_colors,
    )
    data = {
        "points": points,
        "all_data": table,
        "excluded": table.loc[~table.valid].copy(),
        "labels": labels,
        "summary": summary,
        "metadata": meta,
    }
    return (fig, ax, data) if return_data else (fig, ax)
