"""UpSet plots, Venn diagrams, and multi-list gene membership utilities."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ._palettes import BLUE, INK, RED, TEAL, palette
from ._style import (
    _DEFAULT_DPI,
    _DEFAULT_FIGSIZE,
    _DEFAULT_FONTSIZE,
    _marker_scale,
    _resolve_display_params,
    _style_context_if,
    _sub_fs,
    setup_ax,
)
from ._utils import _empty_placeholder_fig, _save_and_maybe_show

logger = logging.getLogger("scatrans.pl")


def enrich_upsetplot(
    enrich_df,
    cluster_col: str | None = None,
    pval_cutoff: float = 0.05,
    min_count: int = 1,
    max_terms: int | None = None,
    title: str = "Enriched Term Overlap (UpSet-style)",
    set_color: str = BLUE,
    intersection_color: str = TEAL,
    dot_color: str = RED,
    inactive_color: str = "#E6E6E6",
    line_color: str = "#666666",
    figsize: tuple[float, float] = (8.5, 4.8),
    dpi: int = _DEFAULT_DPI,
    fontsize: float = _DEFAULT_FONTSIZE,
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
):
    """
    UpSet-style plot for term overlap across clusters/groups (compareCluster style).

    Works directly on the output of:
      - scat.compare_enrichment(...)
      - scat.concat_compare_results(...)
      - or any df that has a "Cluster" (or cluster_col) + "Term"/"p.adjust"

    It shows:
    - Which enriched terms (padj < cutoff) are shared between different clusters/contrasts.
    - Set sizes (number of significant terms per cluster).
    - Intersection sizes (classic UpSet matrix + bars).

    Useful when you used `extract_gene_lists(..., separate_directions=True)`
    so that "up" and "down" from different contrasts appear as separate sets.

    If no 'Cluster' column is present, the whole table is treated as a single set (degrades
    gracefully to a simple bar of top terms).

    Parameters
    ----------
    cluster_col : str or None
        Column that defines the groups. Auto-detected if None.
    pval_cutoff : float
        Only terms with p.adjust (or similar) < cutoff are considered "enriched" for this plot.
    min_count : int
        Minimum gene count in the enrichment row to include the term.
    max_terms : int or None
        Optional cap on unique terms, keeping the most shared ones. Default
        ``None`` counts every significant term: the panels show *counts*, so a cap
        makes set and intersection sizes smaller than they really are (a warning
        is logged when that happens).
    """
    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, default_figsize=(8.5, 4.8)
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            fig, ax = _empty_placeholder_fig("No enrichment data for upset")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        df = enrich_df.copy()

        # detect cluster
        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group", "group"):
                if cand in df.columns:
                    cluster_col = cand
                    break

        # p-value column
        p_col = None
        for c in ("p.adjust", "Adjusted P-value", "p_adj", "padj", "pvalue"):
            if c in df.columns:
                p_col = c
                break
        if p_col is None:
            p_col = df.columns[0]
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce").fillna(1.0)

        # count filter
        cnt_col = "Count" if "Count" in df.columns else None
        if cnt_col:
            df = df[pd.to_numeric(df[cnt_col], errors="coerce").fillna(0) >= min_count]

        # significant terms per cluster
        sig = df[df[p_col] < pval_cutoff].copy()
        if sig.empty:
            fig, ax = _empty_placeholder_fig("No significant terms at current cutoff")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # term column
        term_c = None
        for c in ["Term", "Description", "term", "description", "ID"]:
            if c in sig.columns:
                term_c = c
                break
        if term_c is None:
            term_c = sig.columns[0]

        if cluster_col and cluster_col in sig.columns:
            groups = sig[cluster_col].astype(str).unique().tolist()
            term_sets = {}
            for g in groups:
                terms = (
                    sig.loc[sig[cluster_col].astype(str) == g, term_c].astype(str).unique().tolist()
                )
                term_sets[g] = set(terms)
        else:
            # single group fallback
            terms = sig[term_c].astype(str).unique().tolist()[:max_terms]
            term_sets = {"all": set(terms)}

        # limit total terms shown for clarity
        all_terms = set()
        for s in term_sets.values():
            all_terms.update(s)
        if max_terms is not None and len(all_terms) > max_terms:
            logger.warning(
                "enrich_upsetplot: max_terms=%d keeps only %d of %d terms; "
                "displayed set and intersection sizes are truncated.",
                max_terms,
                max_terms,
                len(all_terms),
            )
            # keep the most frequent across sets
            from collections import Counter

            freq: Counter[str] = Counter()
            for s in term_sets.values():
                for t in s:
                    freq[t] += 1
            keep = {t for t, _ in freq.most_common(max_terms)}
            for g in list(term_sets.keys()):
                term_sets[g] = term_sets[g] & keep
            all_terms = keep

        if not all_terms:
            fig, ax = _empty_placeholder_fig("No terms after filtering")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # Build membership matrix (for UpSet)
        term_list = sorted(all_terms)
        clusters_sorted = sorted(term_sets.keys())
        membership = pd.DataFrame(0, index=term_list, columns=clusters_sorted, dtype=int)
        for cl, terms in term_sets.items():
            for t in terms:
                if t in membership.index:
                    membership.loc[t, cl] = 1

        # Intersection sizes
        # We group by the exact combination pattern
        combo = membership.apply(lambda r: tuple(r.values), axis=1)
        inter_sizes = combo.value_counts().sort_values(ascending=False)
        # Only show intersections with size >=1 (all do) and limit
        inter_sizes = inter_sizes.head(20)

        # Create figure layout with shared axes so bars and dot matrix align identically
        fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
        n_rows_ = len(clusters_sorted)
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.6, 3.5],
            height_ratios=[1.0, 1.25 if n_rows_ >= 4 else 0.9],
        )
        ax_set = fig.add_subplot(gs[1, 0])  # set size horizontal bars (left)
        ax_inter = fig.add_subplot(gs[0, 1])  # intersection sizes (top)
        ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_inter, sharey=ax_set)  # matrix

        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        tick_fs = _sub_fs(fontsize, 1.5)
        val_fs = _sub_fs(fontsize, 2.0)

        # 1. Set sizes (horizontal bars)
        set_sizes = {cl: len(term_sets[cl]) for cl in clusters_sorted}
        set_vals = [set_sizes[c] for c in clusters_sorted]
        y_pos = np.arange(len(clusters_sorted))
        ax_set.barh(
            y_pos,
            set_vals,
            color=set_color,
            edgecolor="none",
            height=0.62,
        )
        ax_set.set_yticks(y_pos)
        ax_set.set_yticklabels(clusters_sorted, fontsize=tick_fs)
        ax_set.set_xlabel("Terms per group", fontsize=fontsize)
        ax_set.set_title("Set size", fontsize=fontsize, fontweight=title_fw, pad=4)
        max_set = max(set_vals) if set_vals else 1
        ax_set.set_xlim(0, max_set * 1.22)
        ax_set.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
        for i, v in enumerate(set_vals):
            ax_set.text(v + max_set * 0.03, i, str(v), va="center", ha="left", fontsize=val_fs)
        setup_ax(ax_set, labelsize=fontsize, ticksize=tick_fs)

        # 2. Intersection size bars (top)
        inter_vals = [int(size) for _, size in inter_sizes.items()]
        x = np.arange(len(inter_vals))
        ax_inter.bar(x, inter_vals, width=0.68, color=intersection_color, edgecolor="none")
        ax_inter.set_ylabel("Intersection size", fontsize=fontsize)
        ax_inter.set_title(title, fontsize=fontsize + 0.5, fontweight=title_fw, pad=6)
        max_inter = max(inter_vals) if inter_vals else 1
        ax_inter.set_ylim(0, max_inter * 1.18)
        ax_inter.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, integer=True))
        for xi, v in zip(x, inter_vals):
            ax_inter.text(
                float(xi),
                float(v) + max_inter * 0.025,
                str(v),
                ha="center",
                va="bottom",
                fontsize=val_fs,
            )
        setup_ax(ax_inter, labelsize=fontsize, ticksize=tick_fs)
        ax_inter.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # 3. Matrix (lower right) with alternating zebra row shading
        ax_mat.set_xlim(-0.5, len(inter_sizes) - 0.5)
        ax_mat.set_ylim(len(clusters_sorted) - 0.5, -0.5)  # top-to-bottom row order
        ax_mat.set_yticks(y_pos)
        ax_mat.tick_params(axis="y", which="both", left=False, labelleft=False)
        ax_mat.set_xticks([])
        for row_idx in range(0, len(clusters_sorted), 2):
            ax_mat.axhspan(row_idx - 0.45, row_idx + 0.45, color="#F4F4F4", zorder=0)

        dot_s = min(95.0, max(36.0, 900.0 / max(len(inter_sizes), 6))) * _marker_scale(fontsize)
        for col_idx, (pattern, _) in enumerate(inter_sizes.items()):
            active = [i for i, v in enumerate(pattern) if v == 1]
            if len(active) > 1:
                ax_mat.plot(
                    [col_idx, col_idx],
                    [min(active), max(active)],
                    color=line_color,
                    lw=1.0,
                    zorder=2,
                )
            for row_idx in range(len(clusters_sorted)):
                if pattern[row_idx] == 1:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s,
                        color=dot_color,
                        zorder=3,
                        edgecolors="none",
                    )
                else:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s * 0.55,
                        color=inactive_color,
                        zorder=1,
                        edgecolors="none",
                    )

        ax_mat.set_xlabel("Intersections (sorted by size)", fontsize=fontsize)
        sns.despine(ax=ax_mat, top=True, right=True, bottom=True, left=True)
        ax_mat.tick_params(left=False, bottom=False)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, ax_mat


# ---------------------------------------------------------------------------
# Gene-level UpSet (multiple DE results / gene lists)
# ---------------------------------------------------------------------------

# Column-name aliases for external DE tables (DESeq2 / edgeR / Seurat / limma / ...).
# Matching is case-insensitive on the *stripped* column name.
_LOGFC_ALIASES: tuple[str, ...] = (
    "logfc",
    "log2foldchange",
    "log2fc",
    "log2_fc",
    "avg_log2fc",
    "avg_logfc",
    "avglog2fc",
    "lfc",
    "logfoldchanges",
    "logfoldchange",
    "log_fc",
    "log.fc",
)
_PADJ_ALIASES: tuple[str, ...] = (
    "p_adj",
    "padj",
    "p.adjust",
    "p_adjust",
    "fdr",
    "qval",
    "q_value",
    "qvalue",
    "pvals_adj",
    "p_val_adj",
    "p.adj",
    "adj.p.val",
    "adj_p_val",
    "adj.pvalue",
    "adj_pvalue",
    "adj_p_value",
    "fdr_qval",
)
_PVAL_ALIASES: tuple[str, ...] = (
    "p_val",
    "pval",
    "pvalue",
    "p_value",
    "p.value",
    "pvals",
    "p.val",
    "p",
)
_GENE_ALIASES: tuple[str, ...] = (
    "gene",
    "genes",
    "gene_name",
    "gene_symbol",
    "genesymbol",
    "symbol",
    "feature",
    "features",
    "names",
    "gene_id",
    "geneid",
)


def _match_column(columns: Iterable[Any], aliases: tuple[str, ...]) -> str | None:
    """Return the first column whose casefold name is in ``aliases``."""
    alias_set = {a.casefold() for a in aliases}
    for c in columns:
        key = str(c).strip().casefold().replace(" ", "_")
        # also try raw casefold without space->underscore for names like "P.Value"
        raw = str(c).strip().casefold()
        if key in alias_set or raw in alias_set:
            return str(c)
    return None


def normalize_external_de(
    de_df: pd.DataFrame,
    *,
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    copy: bool = True,
) -> pd.DataFrame:
    """Normalize an external DE table to scATrans conventions for UpSet / filtering.

    Accepts common DESeq2 / Seurat / limma / edgeR column names and returns a
    DataFrame with:

    - **index** = gene symbols (from ``gene_col`` or an existing gene-like index)
    - **logFC** column (required unless the table is already a pure gene list)
    - **p_adj** column when any adjusted-p column is found (or filled with 0 if
      ``already_filtered=True`` / no p-value columns, so magnitude-only filtering works)

    Parameters
    ----------
    de_df : pd.DataFrame
        External differential-expression table.
    gene_col, logfc_col, padj_col, pval_col : str or None
        Explicit column names. When ``None``, aliases are auto-detected.
    already_filtered : bool
        If True (or when no p-value column exists), missing ``p_adj`` is filled
        with 0 so every row passes the adjusted-p gate and only ``logFC`` /
        direction cutoffs apply. Useful for pre-thresholded DEG lists.
    copy : bool
        Return a copy (default). Set False only when you own the input frame.

    Returns
    -------
    pd.DataFrame
        Index = genes; columns at least ``logFC`` and usually ``p_adj``.

    Examples
    --------
    >>> # DESeq2 results.csv with gene in a column
    >>> de = normalize_external_de(raw, gene_col="gene", logfc_col="log2FoldChange")
    >>> mem = build_gene_membership({"A": de, "B": de2}, direction="separate")
    """
    if not isinstance(de_df, pd.DataFrame):
        raise TypeError(f"de_df must be a DataFrame, got {type(de_df).__name__}")
    if de_df.empty:
        out = de_df.copy() if copy else de_df
        if "logFC" not in out.columns:
            out = out.copy()
            out["logFC"] = pd.Series(dtype=float)
        if "p_adj" not in out.columns:
            out["p_adj"] = pd.Series(dtype=float)
        return out

    df = de_df.copy() if copy else de_df

    # --- gene index ---
    gcol = gene_col
    if gcol is None:
        gcol = _match_column(df.columns, _GENE_ALIASES)
    if gcol is not None:
        if gcol not in df.columns:
            raise KeyError(f"gene_col={gcol!r} not in columns {list(df.columns)}")
        genes = df[gcol].astype(str)
        # drop the gene column from values if it would collide, keep other cols
        df = df.drop(columns=[gcol], errors="ignore")
        df.index = genes
    else:
        # index already gene-like: keep it; warn if it looks like a RangeIndex of ints
        if isinstance(df.index, pd.RangeIndex) or (
            pd.api.types.is_integer_dtype(df.index) and "logFC" not in df.columns
        ):
            logger.warning(
                "normalize_external_de: no gene column detected and index looks numeric; "
                "pass gene_col=... (e.g. 'gene' / 'Gene') so membership uses symbols."
            )
        df.index = df.index.astype(str)

    # de-duplicate genes (keep first)
    if df.index.has_duplicates:
        n_dup = int(df.index.duplicated().sum())
        logger.warning(
            "normalize_external_de: dropping %d duplicate gene row(s) (keep first).", n_dup
        )
        df = df[~df.index.duplicated(keep="first")]

    # --- logFC ---
    lcol = logfc_col
    if lcol is None and "logFC" in df.columns:
        lcol = "logFC"
    if lcol is None:
        lcol = _match_column(df.columns, _LOGFC_ALIASES)
    if lcol is None:
        raise ValueError(
            "normalize_external_de: could not find a logFC column. "
            f"Columns={list(df.columns)}. Pass logfc_col= explicitly "
            "(e.g. 'log2FoldChange', 'avg_log2FC')."
        )
    if lcol != "logFC":
        if "logFC" in df.columns and lcol != "logFC":
            # prefer explicit / detected alias over a pre-existing empty logFC
            pass
        df["logFC"] = pd.to_numeric(df[lcol], errors="coerce")
    else:
        df["logFC"] = pd.to_numeric(df["logFC"], errors="coerce")

    # --- p_adj / p_val ---
    acol = padj_col
    if acol is None and "p_adj" in df.columns:
        acol = "p_adj"
    if acol is None:
        acol = _match_column(df.columns, _PADJ_ALIASES)
    vcol = pval_col
    if vcol is None and "p_val" in df.columns:
        vcol = "p_val"
    if vcol is None:
        vcol = _match_column(df.columns, _PVAL_ALIASES)

    if acol is not None:
        df["p_adj"] = pd.to_numeric(df[acol], errors="coerce")
    if vcol is not None:
        df["p_val"] = pd.to_numeric(df[vcol], errors="coerce")

    has_p = "p_adj" in df.columns or "p_val" in df.columns
    if not has_p or already_filtered:
        if "p_adj" not in df.columns:
            df["p_adj"] = 0.0
            logger.info(
                "normalize_external_de: no adjusted p-value column "
                "(or already_filtered=True); filled p_adj=0 so only logFC/direction filters apply."
            )
        elif already_filtered:
            # still ensure finite values
            df["p_adj"] = pd.to_numeric(df["p_adj"], errors="coerce").fillna(0.0)

    # fill non-finite with neutral DE values so filter_active_genes is robust
    df["logFC"] = df["logFC"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if "p_adj" in df.columns:
        df["p_adj"] = df["p_adj"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
        if already_filtered:
            # already_filtered means user trusts the rows; keep them past p gate
            df["p_adj"] = 0.0
    if "p_val" in df.columns:
        df["p_val"] = df["p_val"].replace([np.inf, -np.inf], np.nan).fillna(1.0)

    return df


def _dir_gene_set(
    de_df: pd.DataFrame,
    direction: str,
    *,
    pval_cutoff: float,
    padj_cutoff: float | None,
    logfc_cutoff: float,
    p_type: str = "auto",
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    normalize: bool = True,
) -> set[str]:
    """Filter one DE table to a directional gene set via :func:`filter_active_genes`.

    Lazily imported to avoid any pl<->tl import cycle. ``direction`` is one of
    ``"up"`` / ``"down"`` / ``"both"`` (mapped to ``logfc_direction``).
    External tables are normalized first (column aliases + gene index).
    ``p_type`` selects adjusted vs nominal p (see :func:`filter_active_genes`).
    """
    from ..tl.filter import filter_active_genes  # lazy: no circular import

    work = de_df
    if normalize:
        work = normalize_external_de(
            de_df,
            gene_col=gene_col,
            logfc_col=logfc_col,
            padj_col=padj_col,
            pval_col=pval_col,
            already_filtered=already_filtered,
        )

    kwargs: dict[str, Any] = {
        "logfc_direction": direction,
        "logfc_cutoff": logfc_cutoff,
        "p_type": p_type,
    }
    # Prefer explicit padj_cutoff; else fall back to the legacy pval_cutoff name.
    # Which column is gated is controlled by p_type (adj / nominal / auto).
    if padj_cutoff is not None:
        kwargs["padj_cutoff"] = padj_cutoff
    else:
        kwargs["pval_cutoff"] = pval_cutoff
    sub = filter_active_genes(work, **kwargs)
    return set(sub.index.astype(str))


def build_gene_membership(
    de_results: Mapping[str, Any],
    *,
    direction: str = "separate",
    pval_cutoff: float = 0.05,
    padj_cutoff: float | None = None,
    p_type: str = "auto",
    logfc_cutoff: float = 0.0,
    up_suffix: str = "::up",
    down_suffix: str = "::down",
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    normalize: bool = True,
) -> pd.DataFrame:
    """Turn several DE results (or ready-made gene lists) into a gene x set membership matrix.

    This is the data-wrangling front end for :func:`gene_upsetplot`: multiple DE
    tables cannot be fed to an UpSet plot directly, they must first be reduced to
    directional gene *sets* and stacked into a 0/1 membership matrix.

    **External tables are welcome.** By default each DataFrame is passed through
    :func:`normalize_external_de`, which maps common aliases
    (``log2FoldChange`` / ``avg_log2FC`` → ``logFC``, ``padj`` / ``p.adjust`` →
    ``p_adj``, ``gene`` / ``Gene`` → index) so DESeq2 / Seurat / limma exports
    work without manual rename.

    Parameters
    ----------
    de_results : Mapping[str, DataFrame | Iterable[str]]
        ``{name: de_df}`` (primary use) or ``{name: [gene, ...]}``. DE tables may
        be scATrans output **or** external tools (gene as index or column).
        A plain gene list/set is taken as-is (already filtered; ``direction`` is
        ignored for that entry and it becomes a single set under ``name``).
    direction : {"separate", "up", "down", "both"}

        - ``"separate"`` (default): each DE table becomes **two** sets,
          ``name{up_suffix}`` and ``name{down_suffix}`` -- so common-up and
          common-down genes are both visible in one UpSet plot.

        - ``"up"`` / ``"down"``: one set per table (upregulated / downregulated only).
        - ``"both"``: one set per table, differentially expressed either way (``|logFC|``).

    pval_cutoff, padj_cutoff, logfc_cutoff : float
        Thresholds forwarded to :func:`filter_active_genes` (only applied to
        DataFrame inputs). ``padj_cutoff`` wins when both p-value cutoffs are given.
    p_type : {"auto", "adj", "nominal"}
        Which p-value column to gate on (forwarded to :func:`filter_active_genes`):

        - ``"auto"`` (default): ``p_adj`` if present, else ``p_val``
        - ``"adj"``: always adjusted p (``p_adj``) — FDR-controlled lists
        - ``"nominal"``: always raw p (``p_val``) — exploratory / underpowered designs

        Aliases: ``padj`` / ``p_adj`` → adj; ``pval`` / ``p_val`` → nominal.
    up_suffix, down_suffix : str
        Column-name suffixes used in ``"separate"`` mode (also what
        :func:`common_genes` looks for when ``direction=`` is passed there).
    gene_col, logfc_col, padj_col, pval_col : str or None
        Optional explicit column names for external tables (forwarded to
        :func:`normalize_external_de`). Leave as ``None`` for auto-detect.
    already_filtered : bool
        If True, treat rows as pre-thresholded DEGs (p-value gate always passes;
        only logFC direction/magnitude is applied). Also useful when the table
        has no p-value column.
    normalize : bool
        If True (default), run :func:`normalize_external_de` on every DataFrame
        input. Set False only for already-normalized scATrans tables when you
        want to skip the (cheap) alias scan.

    Returns
    -------
    pd.DataFrame
        Membership matrix, index = gene, columns = sets, values in {0, 1}. The
        per-set gene lists are also stored under ``membership.attrs["gene_sets"]``.

    See Also
    --------
    normalize_external_de : standalone external-table normalizer.
    gene_upsetplot : plot the matrix as an UpSet figure.
    common_genes : pull the common-up / common-down intersection genes for enrichment.

    Examples
    --------
    >>> mem = build_gene_membership(
    ...     {"modelA": deA, "modelB": deB},
    ...     direction="separate", pval_cutoff=0.05, logfc_cutoff=0.3,
    ... )
    >>> gene_upsetplot(membership=mem, save_path="gene_upset.png")
    >>> up = common_genes(mem, direction="up")     # genes up in *every* model
    >>> enr = run_enrichment(up, adata=adata)       # feed straight into enrichment

    >>> # DESeq2-style CSV (gene column + log2FoldChange + padj)
    >>> mem = build_gene_membership(
    ...     {"fracture": deseq_df, "osteo": seurat_df},
    ...     direction="separate", pval_cutoff=0.05, logfc_cutoff=0.25,
    ... )
    """
    if not isinstance(de_results, Mapping):
        raise ValueError(
            "de_results must be a dict mapping name -> DE DataFrame or gene list, "
            f"got {type(de_results).__name__}."
        )
    direction = str(direction).lower()
    if direction not in {"separate", "up", "down", "both"}:
        raise ValueError(
            f"direction must be one of 'separate'/'up'/'down'/'both', got {direction!r}."
        )

    norm_kw: dict[str, Any] = {
        "gene_col": gene_col,
        "logfc_col": logfc_col,
        "padj_col": padj_col,
        "pval_col": pval_col,
        "already_filtered": already_filtered,
        "normalize": normalize,
        "p_type": p_type,
    }

    gene_sets: dict[str, set[str]] = {}
    for raw_name, val in de_results.items():
        name = str(raw_name)
        if isinstance(val, pd.DataFrame):
            if direction == "separate":
                gene_sets[f"{name}{up_suffix}"] = _dir_gene_set(
                    val,
                    "up",
                    pval_cutoff=pval_cutoff,
                    padj_cutoff=padj_cutoff,
                    logfc_cutoff=logfc_cutoff,
                    **norm_kw,
                )
                gene_sets[f"{name}{down_suffix}"] = _dir_gene_set(
                    val,
                    "down",
                    pval_cutoff=pval_cutoff,
                    padj_cutoff=padj_cutoff,
                    logfc_cutoff=logfc_cutoff,
                    **norm_kw,
                )
            else:
                gene_sets[name] = _dir_gene_set(
                    val,
                    direction,
                    pval_cutoff=pval_cutoff,
                    padj_cutoff=padj_cutoff,
                    logfc_cutoff=logfc_cutoff,
                    **norm_kw,
                )
        elif isinstance(val, pd.Series):
            gene_sets[name] = set(val.astype(str).tolist())
        elif isinstance(val, Iterable) and not isinstance(val, (str, bytes)):
            gene_sets[name] = {str(g) for g in val}
        else:
            raise ValueError(
                f"de_results[{name!r}] must be a DataFrame or an iterable of gene "
                f"names, got {type(val).__name__}."
            )

    all_genes = sorted(set().union(*gene_sets.values())) if gene_sets else []
    cols = list(gene_sets.keys())
    membership = pd.DataFrame(0, index=all_genes, columns=cols, dtype=int)
    for col, genes in gene_sets.items():
        if genes:
            membership.loc[sorted(genes), col] = 1
    membership.attrs["gene_sets"] = {c: sorted(g) for c, g in gene_sets.items()}
    return membership


def common_genes(
    membership: pd.DataFrame,
    *,
    direction: str | None = None,
    sets: list[str] | None = None,
    min_sets: int | None = None,
    up_suffix: str = "::up",
    down_suffix: str = "::down",
) -> list[str]:
    """Genes shared across the selected sets of a :func:`build_gene_membership` matrix.

    The bridge from the UpSet view to enrichment: pull the common-up (or
    common-down) genes and feed them straight into :func:`scatrans.run_enrichment`.

    Parameters
    ----------
    membership : pd.DataFrame
        Gene x set 0/1 matrix from :func:`build_gene_membership`.
    direction : {"up", "down", None}
        Convenience selector for ``"separate"`` matrices: ``"up"`` uses every
        column ending in ``up_suffix``, ``"down"`` every ``down_suffix`` column.
        Ignored when ``sets`` is given. ``None`` uses all columns.
    sets : list[str] or None
        Explicit list of columns to intersect (overrides ``direction``).
    min_sets : int or None
        If None (default) a gene must be present in **all** selected sets (strict
        intersection = "common"). Otherwise keep genes present in >= ``min_sets``
        of them (relaxed / core signature).

    Returns
    -------
    list[str]
        Gene names, in the matrix's index order.
    """
    if not isinstance(membership, pd.DataFrame):
        raise ValueError("membership must be the DataFrame from build_gene_membership().")
    cols = [str(c) for c in membership.columns]
    if sets is not None:
        chosen = [c for c in sets if c in membership.columns]
        missing = [c for c in sets if c not in membership.columns]
        if missing:
            logger.warning("common_genes: ignoring unknown set(s): %s", missing)
    elif direction in ("up", "down"):
        suffix = up_suffix if direction == "up" else down_suffix
        chosen = [c for c in cols if c.endswith(suffix)]
        if not chosen:
            logger.warning(
                "common_genes: no columns end with %r; is this a 'separate' matrix?",
                suffix,
            )
    elif direction is None:
        chosen = cols
    else:
        raise ValueError(f"direction must be 'up', 'down', or None, got {direction!r}.")

    if not chosen:
        return []
    block = membership[chosen]
    if min_sets is None:
        mask = block.astype(bool).all(axis=1)
    else:
        mask = block.astype(bool).sum(axis=1) >= int(min_sets)
    return membership.index[mask.values].astype(str).tolist()


def collect_gene_sets(
    membership: pd.DataFrame,
    *,
    include_common: bool = True,
    up_suffix: str = "::up",
    down_suffix: str = "::down",
    min_sets: int | None = None,
) -> dict[str, list[str]]:
    """Collect per-condition up/down gene lists (+ common) from a membership matrix.

    Designed for scATrans DE DataFrames after :func:`build_gene_membership`
    with ``direction="separate"``. Works for **2, 3, or any number** of conditions:
    each membership column ``name::up`` / ``name::down`` becomes a list under
    keys ``name_up`` / ``name_down``. When ``include_common=True``, also adds
    ``common_up`` and ``common_down`` (strict intersection across all conditions,
    or relaxed via ``min_sets``).

    Parameters
    ----------
    membership : pd.DataFrame
        Output of :func:`build_gene_membership` (0/1 gene x set).
    include_common : bool
        If True (default), append ``common_up`` / ``common_down``.
    up_suffix, down_suffix : str
        Must match the suffixes used in :func:`build_gene_membership`.
    min_sets : int or None
        Forwarded to :func:`common_genes` for the common_* lists only.
        ``None`` = gene must appear in every condition (strict common).

    Returns
    -------
    dict[str, list[str]]
        Ordered: each condition's up, each condition's down, then common_up /
        common_down (if requested).

    Examples
    --------
    >>> # two scATrans DE tables
    >>> mem = build_gene_membership(
    ...     {"fracture": de1, "osteomyelitis": de2}, direction="separate"
    ... )
    >>> gs = collect_gene_sets(mem)
    >>> gs.keys()
    dict_keys(['fracture_up', 'osteomyelitis_up', 'fracture_down',
               'osteomyelitis_down', 'common_up', 'common_down'])

    >>> # three tables — same API
    >>> mem3 = build_gene_membership(
    ...     {"D1": de_d1, "D7": de_d7, "D14": de_d14}, direction="separate"
    ... )
    >>> gs3 = collect_gene_sets(mem3)
    """
    if not isinstance(membership, pd.DataFrame):
        raise ValueError("membership must be the DataFrame from build_gene_membership().")

    cols = [str(c) for c in membership.columns]
    up_cols = [c for c in cols if c.endswith(up_suffix)]
    down_cols = [c for c in cols if c.endswith(down_suffix)]

    def _list_for(col: str) -> list[str]:
        if col not in membership.columns:
            return []
        return membership.index[membership[col].astype(bool)].astype(str).tolist()

    def _clean(col: str, suffix: str) -> str:
        base = col[: -len(suffix)] if col.endswith(suffix) else col
        tag = "up" if suffix == up_suffix else "down"
        return f"{base}_{tag}"

    out: dict[str, list[str]] = {}
    for c in up_cols:
        out[_clean(c, up_suffix)] = _list_for(c)
    for c in down_cols:
        out[_clean(c, down_suffix)] = _list_for(c)

    if include_common:
        out["common_up"] = common_genes(
            membership,
            direction="up",
            min_sets=min_sets,
            up_suffix=up_suffix,
            down_suffix=down_suffix,
        )
        out["common_down"] = common_genes(
            membership,
            direction="down",
            min_sets=min_sets,
            up_suffix=up_suffix,
            down_suffix=down_suffix,
        )
    return out


def gene_upsetplot(
    de_results: Mapping[str, Any] | None = None,
    *,
    membership: pd.DataFrame | None = None,
    direction: str = "separate",
    pval_cutoff: float = 0.05,
    padj_cutoff: float | None = None,
    p_type: str = "auto",
    logfc_cutoff: float = 0.0,
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    normalize: bool = True,
    min_subset_size: int = 1,
    max_intersections: int = 20,
    sort_by: str = "size",
    title: str = "Gene Overlap (UpSet)",
    set_color: str = BLUE,
    intersection_color: str = TEAL,
    dot_color: str = RED,
    inactive_color: str = "#E6E6E6",
    line_color: str = "#666666",
    figsize: tuple[float, float] = (8.5, 4.8),
    dpi: int = _DEFAULT_DPI,
    fontsize: float = _DEFAULT_FONTSIZE,
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
):
    """UpSet plot of gene overlap across multiple DE results / gene lists.

    Gene-level companion to :func:`enrich_upsetplot` (which is term-level). Pure
    matplotlib, no external ``upsetplot`` dependency.

    Provide **either** ``de_results`` (a ``{name: de_df}`` mapping, filtered and
    stacked internally via :func:`build_gene_membership`) **or** a pre-built
    ``membership`` matrix. In ``direction="separate"`` mode each DE result yields a
    ``name::up`` and ``name::down`` set, so common-up and common-down genes appear
    as their own intersection columns in one figure.

    External DE tables (DESeq2 / Seurat / limma, etc.) are auto-normalized unless
    ``normalize=False``. Pass ``gene_col`` / ``logfc_col`` / ``padj_col`` when
    auto-detect fails.

    Parameters
    ----------
    de_results, direction, pval_cutoff, padj_cutoff, p_type, logfc_cutoff
        Forwarded to :func:`build_gene_membership` when ``membership`` is None.
        ``p_type`` selects adjusted (``"adj"``) vs nominal (``"nominal"``) p,
        or ``"auto"`` (prefer ``p_adj``).
    gene_col, logfc_col, padj_col, pval_col, already_filtered, normalize
        Also forwarded to :func:`build_gene_membership` for external-table support.
    membership : pd.DataFrame or None
        Pre-built gene x set matrix; bypasses the internal build step.
    min_subset_size : int
        Hide intersections smaller than this (keeps the plot readable).
    max_intersections : int
        Cap on the number of intersection columns drawn.
    sort_by : {"size", "degree"}
        Order intersection columns by size (default) or by number of sets involved.
    set_color : str
        Color of the left-hand set-size bars. Any matplotlib color.
    intersection_color : str or list[str]
        Color of the top intersection bars. A single color applies to all; a list
        is used per column (cycled) so you can highlight specific intersections
        (e.g. the common-up / common-down columns).
    dot_color : str or list[str]
        Color of the *active* (filled) matrix dots. Single color or per-column list
        (cycled), matching ``intersection_color`` semantics.
    inactive_color : str
        Color of the empty matrix dots.
    line_color : str
        Color of the vertical connector lines in the dot matrix.

    Returns
    -------
    (fig, ax_mat)
        To also retrieve the gene lists, call :func:`build_gene_membership` /
        :func:`common_genes` (see their examples).

    Examples
    --------
    >>> # custom palette + highlight the first two intersection columns in orange
    >>> gene_upsetplot(
    ...     membership=mem, set_color="#8888CC", dot_color="#333333",
    ...     intersection_color=["#EE7733", "#EE7733"] + ["#999999"] * 18,
    ... )
    """

    def _color_at(spec, idx, n):
        """Resolve a single color from a str or per-column list (cycled).

        A string, or an RGB(A) tuple of numbers, is a *single* matplotlib color
        and is returned as-is; only a sequence of colors is indexed per column.
        """
        if isinstance(spec, (str, bytes)) or not isinstance(spec, Iterable):
            return spec
        seq = list(spec)
        if not seq:
            return dot_color if isinstance(dot_color, (str, bytes)) else "#CC3311"
        # An RGB/RGBA tuple (all numbers) is one color, not a per-column list.
        if all(isinstance(v, (int, float)) for v in seq):
            return spec
        return seq[idx % len(seq)]

    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, default_figsize=(8.5, 4.8)
        )
        if membership is None:
            if de_results is None:
                raise ValueError("Pass either de_results or membership.")
            membership = build_gene_membership(
                de_results,
                direction=direction,
                pval_cutoff=pval_cutoff,
                padj_cutoff=padj_cutoff,
                p_type=p_type,
                logfc_cutoff=logfc_cutoff,
                gene_col=gene_col,
                logfc_col=logfc_col,
                padj_col=padj_col,
                pval_col=pval_col,
                already_filtered=already_filtered,
                normalize=normalize,
            )

        if membership is None or membership.empty or membership.shape[1] == 0:
            fig, ax = _empty_placeholder_fig("No genes for UpSet at current cutoffs")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        mem = membership.astype(bool)
        # Drop genes that belong to no set (can occur with an external membership).
        mem = mem[mem.any(axis=1)]
        if mem.empty:
            fig, ax = _empty_placeholder_fig("No genes fall into any set")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        sets_sorted = sorted(mem.columns.astype(str))
        mem = mem[sets_sorted]
        set_sizes = {c: int(mem[c].sum()) for c in sets_sorted}

        # Intersection sizes: group genes by their exact 0/1 membership pattern.
        combo = mem.apply(lambda r: tuple(int(v) for v in r.values), axis=1)
        inter_sizes = combo.value_counts()
        inter_sizes = inter_sizes[inter_sizes >= max(1, min_subset_size)]
        if inter_sizes.empty:
            fig, ax = _empty_placeholder_fig("No intersections >= min_subset_size")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax
        if str(sort_by).lower() == "degree":
            inter_sizes = inter_sizes.sort_index(key=lambda idx: [sum(p) for p in idx])
        else:
            inter_sizes = inter_sizes.sort_values(ascending=False)
        inter_sizes = inter_sizes.head(max_intersections)

        fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
        n_rows_ = len(sets_sorted)
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.6, 3.5],
            height_ratios=[1.0, 1.25 if n_rows_ >= 4 else 0.9],
        )
        ax_set = fig.add_subplot(gs[1, 0])
        ax_inter = fig.add_subplot(gs[0, 1])
        ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_inter, sharey=ax_set)

        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        tick_fs = _sub_fs(fontsize, 1.5)
        val_fs = _sub_fs(fontsize, 2.0)

        # 1. Set sizes (left horizontal bars)
        y_pos = np.arange(len(sets_sorted))
        set_vals = [set_sizes[c] for c in sets_sorted]
        ax_set.barh(
            y_pos,
            set_vals,
            color=set_color,
            edgecolor="none",
            height=0.62,
        )
        ax_set.set_yticks(y_pos)
        ax_set.set_yticklabels(sets_sorted, fontsize=tick_fs)
        ax_set.set_xlabel("Genes per set", fontsize=fontsize)
        ax_set.set_title("Set size", fontsize=fontsize, fontweight=title_fw, pad=4)
        max_set = max(set_vals) if set_vals else 1
        ax_set.set_xlim(0, max_set * 1.22)
        ax_set.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
        for i, v in enumerate(set_vals):
            ax_set.text(v + max_set * 0.03, i, str(v), va="center", ha="left", fontsize=val_fs)
        setup_ax(ax_set, labelsize=fontsize, ticksize=tick_fs)

        # 2. Intersection size bars (top)
        inter_vals = [int(v) for v in inter_sizes.values]
        x = np.arange(len(inter_vals))
        bar_colors = [_color_at(intersection_color, i, len(inter_vals)) for i in x]
        ax_inter.bar(x, inter_vals, width=0.68, color=bar_colors, edgecolor="none")
        ax_inter.set_ylabel("Intersection size", fontsize=fontsize)
        ax_inter.set_title(title, fontsize=fontsize + 0.5, fontweight=title_fw, pad=6)
        max_inter = max(inter_vals) if inter_vals else 1
        ax_inter.set_ylim(0, max_inter * 1.18)
        ax_inter.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, integer=True))
        for xi, v in zip(x, inter_vals):
            ax_inter.text(
                float(xi),
                float(v) + max_inter * 0.025,
                str(v),
                ha="center",
                va="bottom",
                fontsize=val_fs,
            )
        setup_ax(ax_inter, labelsize=fontsize, ticksize=tick_fs)
        ax_inter.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # 3. Matrix (lower right) with alternating zebra row shading
        ax_mat.set_xlim(-0.5, len(inter_sizes) - 0.5)
        ax_mat.set_ylim(len(sets_sorted) - 0.5, -0.5)
        ax_mat.set_yticks(y_pos)
        ax_mat.tick_params(axis="y", which="both", left=False, labelleft=False)
        ax_mat.set_xticks([])
        for row_idx in range(0, len(sets_sorted), 2):
            ax_mat.axhspan(row_idx - 0.45, row_idx + 0.45, color="#F4F4F4", zorder=0)

        dot_s = min(95.0, max(36.0, 900.0 / max(len(inter_sizes), 6))) * _marker_scale(fontsize)
        for col_idx, pattern in enumerate(inter_sizes.index):
            active = [i for i, v in enumerate(pattern) if v == 1]
            if len(active) > 1:
                ax_mat.plot(
                    [col_idx, col_idx],
                    [min(active), max(active)],
                    color=line_color,
                    lw=1.0,
                    zorder=2,
                )
            active_c = _color_at(dot_color, col_idx, len(inter_sizes))
            for row_idx in range(len(sets_sorted)):
                if pattern[row_idx] == 1:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s,
                        color=active_c,
                        zorder=3,
                        edgecolors="none",
                    )
                else:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s * 0.55,
                        color=inactive_color,
                        zorder=1,
                        edgecolors="none",
                    )
        sort_label = "degree" if sort_by == "degree" else "size"
        ax_mat.set_xlabel(f"Intersections (sorted by {sort_label})", fontsize=fontsize)
        sns.despine(ax=ax_mat, top=True, right=True, bottom=True, left=True)
        ax_mat.tick_params(left=False, bottom=False)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, ax_mat


def enrich_vennplot(
    enrich_df,
    cluster_col: str | None = None,
    pval_cutoff: float = 0.05,
    min_count: int = 1,
    max_terms: int | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    fontsize: float = _DEFAULT_FONTSIZE,
    colors: list | None = None,
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
):
    """
    Simple multi-group Venn diagram for significant enriched terms across clusters.

    Useful companion to enrich_upsetplot when you have 2-3 (max 4) groups and
    want a classic overlapping-circles view of shared vs unique terms.

    Works on the DataFrame returned by compare_enrichment / concat_compare_results
    (must have a Cluster column and p.adjust / Term).

    For >4 groups it gracefully degrades to a warning + the first 4.

    Pure matplotlib (no extra deps).
    """
    ctx = _style_context_if(use_style, context)
    with ctx:
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, default_figsize=_DEFAULT_FIGSIZE
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            fig, ax = _empty_placeholder_fig("No data for Venn")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        df = enrich_df.copy()

        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group"):
                if cand in df.columns:
                    cluster_col = cand
                    break
        if not cluster_col or cluster_col not in df.columns:
            # single set fallback
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
            ax.text(
                0.5, 0.5, "No Cluster column - nothing to Venn", ha="center", transform=ax.transAxes
            )
            ax.axis("off")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # p col
        p_col = next(
            (c for c in ("p.adjust", "Adjusted P-value", "p_adj", "padj") if c in df.columns), None
        )
        if p_col is None:
            p_col = df.columns[0]
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce").fillna(1)

        if "Count" in df.columns:
            df = df[pd.to_numeric(df["Count"], errors="coerce").fillna(0) >= min_count]

        sig = df[df[p_col] < float(pval_cutoff)].copy()
        if sig.empty:
            fig, ax = _empty_placeholder_fig("No significant terms")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        term_col = next(
            (c for c in ["Term", "Description", "term", "ID"] if c in sig.columns), sig.columns[0]
        )

        clusters = [str(x) for x in sig[cluster_col].dropna().unique().tolist()]
        if len(clusters) > 4:
            logger.warning("enrich_vennplot supports up to 4 groups; using first 4.")
            clusters = clusters[:4]

        term_sets = {}
        for cl in clusters:
            terms = set(sig.loc[sig[cluster_col].astype(str) == cl, term_col].astype(str).tolist())
            term_sets[cl] = terms

        all_terms = set.union(*term_sets.values()) if term_sets else set()
        if max_terms is not None and len(all_terms) > max_terms:
            logger.warning(
                "enrich_vennplot: max_terms=%d < %d terms; displayed counts are truncated.",
                max_terms,
                len(all_terms),
            )
            # keep most recurrent
            from collections import Counter

            freq = Counter(t for s in term_sets.values() for t in s)
            keep = {t for t, _ in freq.most_common(max_terms)}
            for k in list(term_sets):
                term_sets[k] = term_sets[k] & keep

        # Draw
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=fontsize + 0.5)

        n = len(clusters)
        if n == 0:
            ax.text(0.5, 0.5, "No groups", ha="center", transform=ax.transAxes)
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # Simple circle positions for 2-3-4 sets
        default_colors = palette("nature", n=4)
        cols = colors or default_colors[:n]

        position_map: dict[int, list[tuple[float, float, float]]] = {
            1: [(0.0, 0.0, 0.9)],
            2: [(-0.35, 0.15, 0.75), (0.35, 0.15, 0.75)],
            3: [(-0.45, 0.25, 0.7), (0.45, 0.25, 0.7), (0.0, -0.45, 0.7)],
            4: [(-0.5, 0.4, 0.6), (0.5, 0.4, 0.6), (-0.5, -0.35, 0.6), (0.5, -0.35, 0.6)],
        }
        pos_list = position_map[n]

        from matplotlib.patches import Circle

        cluster_names = [str(c) for c in clusters]
        for (cx, cy, r), col, name in zip(pos_list, cols, cluster_names):
            circ = Circle((cx, cy), r, facecolor=col, alpha=0.25, edgecolor="none")
            ax.add_patch(circ)
            ax.add_patch(Circle((cx, cy), r, facecolor="none", edgecolor=col, linewidth=0.8))
            # Place each circle's name on its *outer* side (above circles in the
            # upper half, below the bottom circle) so names never land in the
            # central intersection zone on top of the region counts.
            if cy >= 0:
                label_y, label_va = cy + r + 0.12, "bottom"
            else:
                label_y, label_va = cy - r - 0.14, "top"
            ax.text(
                cx,
                label_y,
                name,
                ha="center",
                va=label_va,
                fontsize=_sub_fs(fontsize, 0),
            )

        # Region counts (exclusive set differences so unlabeled regions are not implied zero)
        if n >= 2:
            sets_list = [term_sets[c] for c in clusters]
            if n == 2:
                a, b = sets_list[0], sets_list[1]
                ax.text(
                    0,
                    0.15,
                    str(len(a & b)),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                )
                ax.text(
                    -0.7,
                    0.15,
                    str(len(a - b)),
                    ha="center",
                    fontsize=_sub_fs(fontsize, 0),
                    color="#333",
                )
                ax.text(
                    0.7,
                    0.15,
                    str(len(b - a)),
                    ha="center",
                    fontsize=_sub_fs(fontsize, 0),
                    color="#333",
                )
            elif n == 3:
                a, b, c = sets_list[0], sets_list[1], sets_list[2]
                only_a = a - b - c
                only_b = b - a - c
                only_c = c - a - b
                ab = (a & b) - c
                ac = (a & c) - b
                bc = (b & c) - a
                abc = a & b & c
                # Positions match the 3-circle layout above (approx.)
                ax.text(-0.75, 0.4, str(len(only_a)), ha="center", fontsize=_sub_fs(fontsize, 0.5))
                ax.text(0.75, 0.4, str(len(only_b)), ha="center", fontsize=_sub_fs(fontsize, 0.5))
                ax.text(0.0, -0.85, str(len(only_c)), ha="center", fontsize=_sub_fs(fontsize, 0.5))
                ax.text(0.0, 0.45, str(len(ab)), ha="center", fontsize=_sub_fs(fontsize, 0.5))
                ax.text(-0.35, -0.1, str(len(ac)), ha="center", fontsize=_sub_fs(fontsize, 0.5))
                ax.text(0.35, -0.1, str(len(bc)), ha="center", fontsize=_sub_fs(fontsize, 0.5))
                ax.text(
                    0.0,
                    0.05,
                    str(len(abc)),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                )
            else:
                # 4-set: label exclusive counts on circles + side legend for all
                # non-empty regions (pairwise / triple / all-four) so shared
                # terms are not invisible. Prefer enrich_upsetplot for dense overlap.
                from itertools import combinations as _comb

                region_lines: list[str] = []
                names = [str(c) for c in clusters]
                for rsize in range(1, n + 1):
                    for idxs in _comb(range(n), rsize):
                        inter = sets_list[idxs[0]].copy()
                        for j in idxs[1:]:
                            inter &= sets_list[j]
                        for j in range(n):
                            if j not in idxs:
                                inter -= sets_list[j]
                        if not inter:
                            continue
                        label = "∩".join(names[i] for i in idxs)
                        if rsize == 1:
                            label = f"only {names[idxs[0]]}"
                        region_lines.append(f"{label}: {len(inter)}")

                for i, s in enumerate(sets_list):
                    others = set.union(*(sets_list[j] for j in range(n) if j != i))
                    only = s - others
                    cx, cy, r = pos_list[i]
                    ax.text(
                        cx,
                        cy,
                        str(len(only)),
                        ha="center",
                        va="center",
                        fontsize=_sub_fs(fontsize, 0.5),
                        color="#333",
                    )
                if region_lines:
                    legend_txt = "Regions (exclusive):\n" + "\n".join(region_lines[:16])
                    if len(region_lines) > 16:
                        legend_txt += f"\n… +{len(region_lines) - 16} more"
                    ax.text(
                        1.02,
                        0.5,
                        legend_txt,
                        transform=ax.transAxes,
                        va="center",
                        ha="left",
                        fontsize=_sub_fs(fontsize, 3),
                        family="monospace",
                        bbox={
                            "boxstyle": "round,pad=0.3",
                            "facecolor": "white",
                            "edgecolor": "#ccc",
                        },
                    )
                logger.info(
                    "enrich_vennplot: %d groups — exclusive counts on circles; "
                    "full region sizes in side legend (%d non-empty). "
                    "Prefer enrich_upsetplot for dense multi-group overlaps.",
                    n,
                    len(region_lines),
                )

        caption = f"Significant enriched terms (adj. P < {pval_cutoff:.2g})"
        ax.text(
            0.5,
            -0.06,
            caption,
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=_sub_fs(fontsize, 2),
            color=INK,
        )

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, ax
