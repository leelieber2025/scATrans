"""Bias correction diagnostics, heatmaps, velocity phase portraits, and gamma shrinkage."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from ._palettes import (
    GRAY,
    INK,
    TEAL,
    _register_scat_colormaps,
    colors_from_uns,
    palette,
)
from ._style import (
    _DEFAULT_DPI,
    _DEFAULT_FIGSIZE,
    _DEFAULT_FIGSIZE_WIDE,
    _DEFAULT_REF_LINE,
    _format_p,
    _is_journal_context,
    _marker_scale,
    _rasterize_kwargs,
    _resolve_display_params,
    _style_colorbar,
    _style_context_if,
    _sub_fs,
    setup_ax,
)
from ._utils import (
    _empty_placeholder_fig,
    _excess_delta_col,
    _excess_residual_col,
    _require_columns,
    _save_and_maybe_show,
)

logger = logging.getLogger("scatrans.pl")


def bias_diagnostic_plot(
    results_df,
    save_path=None,
    title="Bias Correction Diagnostic",
    figsize=_DEFAULT_FIGSIZE_WIDE,
    dpi=_DEFAULT_DPI,
    fontsize: float | int | None = None,
    show_regression=True,
    point_size=10,
    raw_color="#3B4992",
    corrected_color="#008280",
    trend_color="#BB0021",
    axes=None,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
):
    """
    Diagnostic plot showing the effect of gene length / intron number bias
    correction on unspliced excess (before vs after), annotated with Spearman
    rank correlation statistics on both panels.

    Supports external `axes` (tuple of two Axes) for embedding in custom figures.
    """
    logger.info("Generating bias correction diagnostic plot...")
    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            default_figsize=_DEFAULT_FIGSIZE_WIDE,
        )
        delta_col = _excess_delta_col(results_df)
        residual_col = _excess_residual_col(results_df)
        _require_columns(
            results_df,
            [delta_col, residual_col, "gene_length", "intron_number"],
            "bias_diagnostic_plot",
        )

        plot_df = results_df.copy()
        for c in (delta_col, residual_col, "gene_length", "intron_number"):
            plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
        plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=[delta_col, residual_col, "gene_length", "intron_number"]
        )
        plot_df = plot_df[plot_df["gene_length"] >= 0]

        if len(plot_df) < 10:
            logger.warning("Too few genes with valid features for diagnostic plot.")
            if axes is None:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
                _created_empty = True
            else:
                if len(axes) != 2 or not all(isinstance(a, mpl.axes.Axes) for a in axes):
                    raise ValueError("axes must be a sequence of exactly two matplotlib Axes")
                ax1, ax2 = axes[0], axes[1]
                fig = ax1.figure
                _created_empty = False
            for a in (ax1, ax2):
                a.text(
                    0.5,
                    0.5,
                    "Too few genes for bias diagnostic",
                    ha="center",
                    va="center",
                    transform=a.transAxes,
                    fontsize=_sub_fs(fontsize, 1),
                )
                a.axis("off")
            _save_and_maybe_show(
                fig, save_path=save_path, dpi=dpi, show=show, created=_created_empty
            )
            return fig, (ax1, ax2)

        if axes is None:
            fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
            ax1 = axes[0]
            ax2 = axes[1]
        else:
            if len(axes) != 2 or not all(isinstance(a, mpl.axes.Axes) for a in axes):
                raise ValueError("axes must be a sequence of exactly two matplotlib Axes")
            fig = axes[0].figure
            _created_fig = False
            ax1 = axes[0]
            ax2 = axes[1]

        from scipy.stats import linregress, spearmanr

        def _fmt_corr(xv, yv) -> str | None:
            try:
                rho, pval = spearmanr(xv, yv)
                if not np.isfinite(rho):
                    return None
                rho = 0.0 if abs(rho) < 0.005 else rho  # avoid "-0.00"
                return f"Spearman ρ = {rho:.2f}, {_format_p(pval)}\nn = {len(xv):,} genes"
            except Exception:
                return None

        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        x = np.log1p(plot_df["gene_length"].to_numpy(dtype=float))
        y_raw = plot_df[delta_col].to_numpy(dtype=float)
        y_res = plot_df[residual_col].to_numpy(dtype=float)
        dense = 1.0 if len(plot_df) <= 2000 else 0.45  # avoid a solid blob
        x_line = np.linspace(float(x.min()), float(x.max()), 100)

        # Left: Before correction
        ax1.scatter(
            x,
            y_raw,
            s=point_size * _marker_scale(fontsize) * dense,
            alpha=0.45 if dense == 1.0 else 0.3,
            c=raw_color,
            edgecolors="none",
            **_rasterize_kwargs(),
        )
        if show_regression:
            try:
                slope, intercept, _, _, _ = linregress(x, y_raw)
                ax1.plot(
                    x_line,
                    slope * x_line + intercept,
                    "-",
                    color=trend_color,
                    lw=1.25,
                    label="Linear trend",
                )
            except Exception:
                pass
            ax1.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.2),
                frameon=False,
                fontsize=_sub_fs(fontsize, 1.5),
                handlelength=1.2,
            )
        corr_raw = _fmt_corr(x, y_raw)
        if corr_raw:
            ax1.text(
                0.03,
                0.96,
                corr_raw,
                transform=ax1.transAxes,
                ha="left",
                va="top",
                fontsize=_sub_fs(fontsize, 1.5),
                color=INK,
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                },
            )
        ax1.set_xlabel("ln(gene length + 1)", fontsize=fontsize)
        ax1.set_ylabel("Unspliced excess (raw)", fontsize=fontsize)
        ax1.set_title(
            "Before bias correction",
            fontsize=fontsize + 0.5,
            fontweight=title_fw,
            loc="left",
            pad=6,
        )
        setup_ax(ax1, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5))

        # Right: After correction
        ax2.scatter(
            x,
            y_res,
            s=point_size * _marker_scale(fontsize) * dense,
            alpha=0.45 if dense == 1.0 else 0.3,
            c=corrected_color,
            edgecolors="none",
            **_rasterize_kwargs(),
        )
        ax2.axhline(0, color=_DEFAULT_REF_LINE, linestyle="--", lw=0.75, alpha=0.85, label="Zero")
        if show_regression:
            try:
                slope2, intercept2, _, _, _ = linregress(x, y_res)
                ax2.plot(
                    x_line,
                    slope2 * x_line + intercept2,
                    "-",
                    color=trend_color,
                    lw=1.25,
                    label="Linear trend",
                )
            except Exception:
                pass
            ax2.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.2),
                ncol=2,
                frameon=False,
                fontsize=_sub_fs(fontsize, 1.5),
                handlelength=1.2,
                columnspacing=0.9,
            )
        corr_res = _fmt_corr(x, y_res)
        if corr_res:
            ax2.text(
                0.03,
                0.96,
                corr_res,
                transform=ax2.transAxes,
                ha="left",
                va="top",
                fontsize=_sub_fs(fontsize, 1.5),
                color=INK,
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                },
            )
        ax2.set_xlabel("ln(gene length + 1)", fontsize=fontsize)
        ax2.set_ylabel("Unspliced residual (bias-corrected)", fontsize=fontsize)
        ax2.set_title(
            "After bias correction",
            fontsize=fontsize + 0.5,
            fontweight=title_fw,
            loc="left",
            pad=6,
        )
        setup_ax(ax2, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5))

        if title:
            fig.suptitle(title, fontsize=fontsize + 1.0, fontweight=title_fw)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        return fig, axes


def active_genes_heatmap(
    adata,
    genes=None,
    groupby=None,
    *,
    gene_annotation: str | Mapping[str, Any] | pd.Series | None = None,
    annotation_order: Iterable[str] | None = None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
    **kwargs,
):
    """
    Convenience wrapper around scanpy heatmap for the active driver genes.

    Users are encouraged to call scanpy.pl.heatmap directly with the genes
    returned by active_score for full control.

    gene_annotation : str, Mapping, or pandas Series, optional
        Lightweight, SCP ``FeatureHeatmap``-inspired gene grouping: adds a
        labeled bracket above the heatmap grouping ``genes`` by a categorical
        annotation you already have (no bundled TF/pathway databases —
        just whatever categorical column or per-gene mapping you pass in).

        - str: an ``adata.var`` column name (e.g. a ``mechanism_class``
          column you stored there).
        - Mapping / pandas Series: an explicit ``{gene: category}`` lookup,
          e.g. built straight from a scored results table —
          ``dict(zip(gene_table["gene"], gene_table["mechanism_class"]))``.

        ``genes`` are reordered (grouped contiguously by category, stable
        order preserved within each category; genes with no annotation are
        grouped last under ``"NA"``) so the bracket renders as clean blocks,
        then passed to scanpy as ``var_group_positions``/``var_group_labels``
        (public, stable scanpy API — no custom heatmap engine, no per-block
        recoloring, since scanpy draws all brackets as a single black-line
        path that cannot be recolored per group). Pass ``annotation_order``
        to control the left-to-right category order.
    annotation_order
        Explicit left-to-right category order when ``gene_annotation`` is
        used. Default: first-seen order among the categories present
        (``"NA"`` always last).

    show/use_style are accepted for API consistency with other pl.* functions.
    """
    with _style_context_if(use_style, context):
        dpi = kwargs.pop("dpi", _DEFAULT_DPI)
        fontsize = None
        if _is_journal_context(context):
            n_genes = len(genes) if genes is not None else 20
            size, dpi, fontsize, _ = _resolve_display_params(
                context, figsize=None, dpi=None, fontsize=None
            )
            kwargs.setdefault("figsize", (max(size[0], 0.135 * n_genes + 1.0), size[1] * 1.15))

        if genes is None:
            # try to guess from var
            if "active_score" in adata.var.columns:
                genes = adata.var.nlargest(20, "active_score").index.tolist()
            else:
                logger.warning("No genes provided and no active_score column found.")
                fig, ax = _empty_placeholder_fig("No active genes to heatmap")
                _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
                return fig, ax

        if gene_annotation is not None:
            if isinstance(gene_annotation, str):
                ann_series = adata.var[gene_annotation]
            elif isinstance(gene_annotation, pd.Series):
                ann_series = gene_annotation
            else:
                ann_series = pd.Series(dict(gene_annotation))

            cats = ann_series.reindex(genes)
            cats = cats.where(cats.notna(), "NA").astype(str)

            if annotation_order is not None:
                cat_order = [c for c in annotation_order if c in set(cats)]
                cat_order += [c for c in dict.fromkeys(cats) if c not in cat_order]
            else:
                cat_order = [c for c in dict.fromkeys(cats) if c != "NA"]
                if "NA" in set(cats):
                    cat_order.append("NA")

            gene_by_cat: dict[str, list[str]] = {c: [] for c in cat_order}
            for g, c in zip(genes, cats):
                gene_by_cat[c].append(g)

            ordered_genes: list[str] = []
            var_group_positions: list[tuple[int, int]] = []
            var_group_labels: list[str] = []
            for c in cat_order:
                block = gene_by_cat[c]
                if not block:
                    continue
                start = len(ordered_genes)
                ordered_genes.extend(block)
                var_group_positions.append((start, len(ordered_genes) - 1))
                var_group_labels.append(c)
            genes = ordered_genes

            kwargs.setdefault("var_group_positions", var_group_positions)
            kwargs.setdefault("var_group_labels", var_group_labels)
            if min(b - a for a, b in var_group_positions) >= 5:
                kwargs.setdefault("var_group_rotation", 0)

        logger.info(
            "active_genes_heatmap: delegating to scanpy.pl.heatmap (recommended for full control)"
        )
        try:
            sc = __import__("scanpy", fromlist=["pl"])
            ret = sc.pl.heatmap(
                adata,
                var_names=genes,
                groupby=groupby,
                show=False,  # we control final show below for consistency
                save=None,
                **kwargs,
            )
            fig = plt.gcf()
            ax_or_dict = ret
            if isinstance(ret, plt.Figure):
                fig = ret
                ax_or_dict = fig.axes[0] if fig.axes else None
            elif isinstance(ret, dict):
                ax_or_dict = ret
                for v in ret.values():
                    if hasattr(v, "figure"):
                        fig = v.figure
                        break
            elif hasattr(ret, "figure"):
                fig = ret.figure
                ax_or_dict = ret
            if not isinstance(fig, plt.Figure):
                fig = plt.gcf()
            shown = {str(g) for g in genes}
            for text in fig.findobj(mpl.text.Text):
                if text.get_text() in shown:
                    text.set_fontstyle("italic")  # gene symbols
                if fontsize is not None:  # scanpy hard-codes some sizes
                    text.set_fontsize(min(text.get_fontsize(), _sub_fs(fontsize, 0.5)))
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax_or_dict
        except Exception as e:
            logger.warning("active_genes_heatmap could not render via scanpy: %s", e)
            fig, ax = _empty_placeholder_fig("active_genes_heatmap failed")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax


def velocity_phase_portraits(
    adata,
    genes,
    groupby=None,
    spliced_layer="spliced",
    unspliced_layer="unspliced",
    max_genes=6,
    figsize_per_gene=(2.4, 2.1),
    save_path=None,
    dpi=_DEFAULT_DPI,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
    fontsize: float | None = None,
    **kwargs,
):
    """
    Quick diagnostic grid of unspliced vs spliced (phase-portrait style) for selected genes.

    Useful for visually inspecting whether top active genes show the expected excess
    nascent RNA in the target group. Points are colored by the groupby column when provided.

    This is a lightweight diagnostic. For full control, write a custom
    unspliced-versus-spliced scatter.

    Supports `dpi`, `show`, `use_style` for consistency with other pl.* functions.
    When groupby is provided, uses a categorical colormap (tab20) + figure-level legend.

    Parameters
    ----------
    genes : list-like
        Gene names (index of adata.var) to plot.
    groupby : str, optional
        obs column used for coloring (e.g. the same contrast column used in active_score).
    max_genes : int
        Maximum number of genes to plot (grid will be truncated).
    dpi : int
        DPI for figure creation and save (default 300 for publication quality).
    show : bool
        Whether to call plt.show() (only relevant when function created the figure).
    """
    import math

    if isinstance(genes, str):
        genes = [genes]
    genes = list(genes)[:max_genes]
    if not genes:
        logger.warning("No genes provided for phase portraits.")
        fig, ax = _empty_placeholder_fig("No genes for phase portraits", figsize=(2, 2))
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, [ax]  # minimal list for axes compat; callers should check

    with _style_context_if(use_style, context):
        grid_w = figsize_per_gene[0] * min(3, len(genes))
        grid_h = figsize_per_gene[1] * math.ceil(len(genes) / 3)
        base_fs = 8.0 if fontsize is None else float(fontsize)
        grid_size = (grid_w, grid_h)
        if _is_journal_context(context):
            grid_size, dpi, base_fs, _ = _resolve_display_params(
                context,
                figsize=grid_size,
                dpi=dpi,
                fontsize=fontsize,
                default_figsize=grid_size,
            )
        # Validate layers early (clear error instead of opaque KeyError later)
        missing = [lyr for lyr in (spliced_layer, unspliced_layer) if lyr not in adata.layers]
        if missing:
            raise KeyError(
                f"velocity_phase_portraits: missing layers in adata.layers: {missing}. "
                f"Available layers: {list(adata.layers.keys())}"
            )

        n = len(genes)
        ncols = min(3, n)
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=grid_size,
            dpi=dpi,
            squeeze=False,
            constrained_layout=True,
        )
        axes = axes.flatten()

        for i, g in enumerate(genes):
            ax = axes[i]
            if g not in adata.var_names:
                ax.text(
                    0.5, 0.5, f"{g}\n(not found)", ha="center", va="center", transform=ax.transAxes
                )
                ax.axis("off")
                continue

            gidx = adata.var_names.get_loc(g)
            u = adata.layers[unspliced_layer][:, gidx]
            s = adata.layers[spliced_layer][:, gidx]
            # Robust to sparse, numpy matrix, 2D ndarray etc: always ensure 1D float array
            if sparse.issparse(u):
                u = u.toarray()
            if sparse.issparse(s):
                s = s.toarray()
            u = np.asarray(u).ravel()
            s = np.asarray(s).ravel()

            color = None
            cat_obj = None
            if groupby:
                if groupby not in adata.obs:
                    logger.warning(
                        "groupby='%s' not found in adata.obs. Available obs columns: %s. "
                        "Falling back to uniform color.",
                        groupby,
                        list(adata.obs.columns),
                    )
                else:
                    # codes uses -1 for NaN; do not feed those into ListedColormap
                    # scaling (max(-1, 0, 1, 2)+1 would make NaN look like a
                    # real category and collide two groups onto one color).
                    try:
                        cat_obj = pd.Categorical(adata.obs[groupby])
                        color = np.asarray(cat_obj.codes, dtype=int)
                    except Exception:
                        color = None
                        cat_obj = None

            if color is not None and np.asarray(color).size == len(s) and cat_obj is not None:
                from matplotlib.colors import ListedColormap

                n_cats = len(cat_obj.categories)
                cat_colors = colors_from_uns(
                    adata,
                    groupby,
                    categories=[str(c) for c in cat_obj.categories],
                    palette_name="nature",
                )
                if len(cat_colors) < max(n_cats, 1):
                    cat_colors = list(cat_colors) + palette(
                        "nature", n=max(n_cats, 1) - len(cat_colors)
                    )
                valid = color >= 0
                nan_mask = ~valid
                if nan_mask.any():
                    ax.scatter(
                        s[nan_mask],
                        u[nan_mask],
                        c=GRAY,
                        s=7,
                        alpha=0.55,
                        edgecolors="none",
                        zorder=1,
                        **_rasterize_kwargs(),
                    )
                if valid.any() and n_cats > 0:
                    # Fixed random order: otherwise the last group hides the first one.
                    drawn = np.random.default_rng(0).permutation(np.flatnonzero(valid))
                    ax.scatter(
                        s[drawn],
                        u[drawn],
                        c=color[drawn],
                        cmap=ListedColormap(cat_colors),
                        vmin=0,
                        vmax=max(n_cats - 1, 0),
                        s=7,
                        alpha=0.55,
                        edgecolors="none",
                        zorder=2,
                        **_rasterize_kwargs(),
                    )
                elif not valid.any():
                    pass
            else:
                ax.scatter(s, u, c=TEAL, s=7, alpha=0.55, edgecolors="none", **_rasterize_kwargs())
            ax.set_xlabel("Spliced", fontsize=base_fs)
            ax.set_ylabel("Unspliced", fontsize=base_fs)
            ax.set_title(
                str(g),
                fontsize=base_fs,
                fontstyle="italic",
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )
            setup_ax(ax, labelsize=base_fs, ticksize=_sub_fs(base_fs, 1))

        # Hide unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

        # Add a figure-level legend cleanly outside the subplots grid (never overlaps panels)
        if groupby and groupby in adata.obs:
            try:
                from matplotlib.lines import Line2D

                cat = pd.Categorical(adata.obs[groupby])
                groups = [str(c) for c in cat.categories]
                if len(groups) > 20:
                    logger.warning(
                        "velocity_phase_portraits: %d groups for '%s'; legend will show only the first 20.",
                        len(groups),
                        groupby,
                    )
                legend_colors = colors_from_uns(
                    adata, groupby, categories=groups, palette_name="nature"
                )
                handles = [
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=legend_colors[idx % len(legend_colors)],
                        markersize=5,
                        linestyle="None",
                        label=str(grp),
                    )
                    for idx, grp in enumerate(groups[: min(20, len(groups))])
                ]
                if pd.isna(adata.obs[groupby]).any():
                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker="o",
                            color="w",
                            markerfacecolor=GRAY,
                            markersize=5,
                            linestyle="None",
                            label="NA",
                        )
                    )
                if handles:
                    legend_labels: list[str] = [str(h.get_label()) for h in handles]
                    try:
                        fig.legend(
                            handles,
                            legend_labels,
                            loc="outside upper center",
                            ncol=min(len(handles), 5),
                            frameon=False,
                            fontsize=_sub_fs(base_fs, 0.5),
                            title=str(groupby),
                            title_fontsize=base_fs,
                        )
                    except ValueError:
                        # Matplotlib < 3.6 fallback
                        fig.legend(
                            handles,
                            legend_labels,
                            loc="upper left",
                            frameon=False,
                            fontsize=7.5,
                            title=str(groupby),
                            bbox_to_anchor=(1.01, 1.0),
                        )
            except Exception:
                # Legend is nice-to-have; never let it break the phase portraits
                pass

        # constrained_layout used at creation for the gene grid.

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, axes


def gamma_shrinkage_plot(
    results_df,
    *,
    x_col: str = "total_us_counts",
    save_path=None,
    title: str = "Empirical Bayes gamma shrinkage",
    cmap: str = "scat_ScienceBlue",
    color: str = "#3C5488",
    figsize=_DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
    fontsize: float | None = None,
):
    """
    Visualize per-gene shrinkage strength vs expression depth (empirical Bayes gamma).

    Requires ``gamma_shrinkage_weight`` in the results table (produced when
    ``gamma_method='empirical_bayes'``). Optionally colors by ``effective_gamma``
    when present.

    Returns
    -------
    (fig, ax)
    """
    with _style_context_if(use_style, context):
        figsize, dpi, fs, _ = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=8.5 if fontsize is None and context is None else fontsize,
        )
        logger.info("Generating gamma shrinkage plot...")

        if results_df is None or results_df.empty:
            fig, ax = _empty_placeholder_fig("No results to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        _require_columns(results_df, ["gamma_shrinkage_weight"], "gamma_shrinkage_plot")

        plot_df = results_df.copy()
        plot_df["gamma_shrinkage_weight"] = pd.to_numeric(
            plot_df["gamma_shrinkage_weight"], errors="coerce"
        )
        plot_x_col: str | None
        if x_col in plot_df.columns:
            plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
            plot_x_col = x_col
        else:
            plot_x_col = None

        plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["gamma_shrinkage_weight"]
        )
        if plot_x_col is not None:
            plot_df = plot_df.dropna(subset=[plot_x_col])
            plot_df = plot_df[plot_df[plot_x_col] >= 0]
        if plot_df.empty:
            if ax is None:
                fig, ax = _empty_placeholder_fig(
                    "No valid gamma_shrinkage_weight values", figsize=figsize, dpi=dpi
                )
                _created_empty = True
            else:
                fig = ax.figure
                ax.text(
                    0.5,
                    0.5,
                    "No valid gamma_shrinkage_weight values",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                )
                ax.axis("off")
                _created_empty = False
            _save_and_maybe_show(
                fig, save_path=save_path, dpi=dpi, show=show, created=_created_empty
            )
            return fig, ax

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created = True
        else:
            fig = ax.figure
            _created = False

        x_vals = (
            np.log1p(plot_df[plot_x_col].to_numpy(dtype=float))
            if plot_x_col is not None
            else np.arange(len(plot_df))
        )
        y_vals = plot_df["gamma_shrinkage_weight"].to_numpy(dtype=float)

        c_vals = None
        if "effective_gamma" in plot_df.columns:
            cand = pd.to_numeric(plot_df["effective_gamma"], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(cand).any():
                c_vals = cand

        _register_scat_colormaps()
        scatter = ax.scatter(
            x_vals,
            y_vals,
            c=c_vals if c_vals is not None else color,
            cmap=cmap if c_vals is not None else None,
            s=(10 if len(x_vals) <= 2000 else 5) * _marker_scale(fs),
            alpha=0.7,
            edgecolors="none",
            **_rasterize_kwargs(),
        )
        if c_vals is not None:
            cbar = fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.025, aspect=22)
            cbar.set_label(r"Effective $\gamma$", fontsize=fs, rotation=270, labelpad=11)
            _style_colorbar(cbar, labelsize=_sub_fs(fs, 1.5))

        xlabel = (
            "ln(total U+S counts + 1)"
            if plot_x_col == "total_us_counts"
            else (f"ln({plot_x_col} + 1)" if plot_x_col is not None else "Gene index")
        )
        ax.set_xlabel(xlabel, fontsize=fs)
        ax.set_ylabel(r"Shrinkage weight ($\mathregular{w}$)", fontsize=fs)
        ax.set_ylim(-0.02, 1.02)
        if title:
            ax.set_title(
                title,
                fontsize=fs + 0.5,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=6,
            )
        setup_ax(ax, labelsize=fs, ticksize=_sub_fs(fs, 1))

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax
