"""Volcano and comet plots for active transcription and differential expression."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from contextlib import suppress

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

from .._utils import (
    LEGACY_VELOCITY_RESIDUAL_COL,
    UNSPLICED_EXCESS_RESIDUAL_COL,
    _resolve_results_column,
)
from ._palettes import (
    _DEFAULT_CMAP_DIVERGING,
    BLUE,
    GRAY,
    INK,
    RED,
    _colorbar_extend,
    _make_diverging_norm,
    _register_scat_colormaps,
    check_colornorm,
)
from ._style import (
    _DEFAULT_DPI,
    _DEFAULT_FIGSIZE,
    _DEFAULT_FONTSIZE,
    _DEFAULT_REF_LINE,
    _DEFAULT_TOP_N_COMET,
    _DEFAULT_TOP_N_VOLCANO,
    _LABEL_LOG2FC,
    _LABEL_NEGLOG10_PADJ,
    _cbar_fs,
    _gene_label_fontsize,
    _label_path_effects,
    _marker_scale,
    _maybe_repel_labels,
    _rasterize_kwargs,
    _resolve_display_params,
    _scatter_edge_kwargs,
    _style_colorbar,
    _style_context_if,
    _sub_fs,
    setup_ax,
)
from ._utils import (
    _empty_placeholder_fig,
    _placeholder_for_unplottable,
    _safe_neg_log10,
    _save_and_maybe_show,
)

logger = logging.getLogger("scatrans.pl")

# White-centered maps hide near-zero points on a white page; points use gray instead.
_POINT_CMAP_DIVERGING = "scat_BuGyRd"
_DENSE_CLOUD_N = 400


def comet_plot(
    df,
    top_n=_DEFAULT_TOP_N_COMET,
    save_path=None,
    title="Active Transcription Drivers",
    point_scale=1.0,
    min_size=8,
    max_size=90,
    s: float
    | None = None,  # fixed point size (overrides variable sizing by active_score); common control in omicverse-style APIs
    alpha: float = 0.82,  # point transparency (soft clouds; Science-like density)
    figsize=_DEFAULT_FIGSIZE,
    dpi=_DEFAULT_DPI,
    fontsize: float | int | None = None,
    cmap: str | None = None,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    positive_logfc_only: bool = True,
    return_data: bool = False,
    label_repel: bool = True,
    label_fontsize: float | None = None,
    min_label_score: float | None = None,
    context: str | None = None,
    vmin: float | str | None = None,
    vmax: float | str | None = None,
    vcenter: float | None = None,
    kw_scatter: dict | None = None,
):
    """
    Comet plot of log fold change vs. bias-corrected unspliced residual.

    Point size and color are mapped to the active score. Designed to produce
    clear figures suitable for scientific publications with minimal further
    editing.

    Size control (referencing common patterns in omicverse.pl.* for direct control):
      - `s`: if provided, use a **fixed** point size for all points (in points^2).
        This is the simplest way to make everything small (e.g. s=3 or s=1).
      - `point_scale`: overall multiplier for the variable size calculation.
      - `min_size` / `max_size`: hard bounds. Use min_size=1 to allow the tiniest
        background points when using variable sizing by active_score.

    `positive_logfc_only=True` (default) keeps only logFC > 0 (classic "active drivers"
    comet view). Set False to see the full logFC vs residual scatter including
    negative logFC genes.

    Returns
    -------
    (fig, ax) : always a matplotlib figure and axes. If no valid genes remain
    after coercion / filtering, returns a placeholder figure with a message
    (instead of (None, None)) for better caller ergonomics.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        If provided, plot into this axes instead of creating a new figure.
        Useful for embedding in multi-panel publication figures.
    """
    with _style_context_if(use_style, context):
        logger.info("Generating comet plot...")
        figsize, dpi, fontsize, label_fontsize = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            label_fontsize=label_fontsize,
        )

        residual_col = _resolve_results_column(
            df, UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL, required=False
        )

        # Determine color/size score column: prefer active_score when finite; if all-NaN
        # (e.g. external de=DataFrame skipped internal DE), fall back to transcription_support
        # or the bias-corrected unspliced residual so comet_plot still renders meaningfully.
        color_col = "active_score"
        cbar_label = "Active score"
        has_active_score = (
            isinstance(df, pd.DataFrame)
            and "active_score" in df.columns
            and bool(np.isfinite(pd.to_numeric(df["active_score"], errors="coerce")).any())
        )
        if not has_active_score and isinstance(df, pd.DataFrame) and not df.empty:
            if (
                "transcription_support" in df.columns
                and np.isfinite(pd.to_numeric(df["transcription_support"], errors="coerce")).any()
            ):
                color_col = "transcription_support"
                cbar_label = "Transcription support (z)"
                logger.warning(
                    "comet_plot: 'active_score' is missing or all-NaN (e.g. external DE "
                    "table); mapping point color/size to 'transcription_support'."
                )
            elif residual_col is not None and residual_col in df.columns:
                color_col = residual_col
                cbar_label = "Unspliced residual"
                logger.warning(
                    "comet_plot: 'active_score' is missing or all-NaN; mapping point "
                    "color/size to %r.",
                    residual_col,
                )

        required_cols = list(dict.fromkeys(["logFC", residual_col, color_col]))
        placeholder = _placeholder_for_unplottable(
            df,
            required_cols,
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            message="No genes to plot after filtering",
        )
        if placeholder is not None:
            fig, ax, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, pd.DataFrame()
            return fig, ax

        if top_n <= 0:
            raise ValueError("top_n must be positive.")
        if min_size < 0 or max_size < min_size:
            raise ValueError("Require 0 <= min_size <= max_size.")
        if point_scale <= 0:
            raise ValueError("point_scale must be positive.")
        if s is not None and s <= 0:
            raise ValueError("s must be positive.")

        plot_df = df.copy()
        for c in required_cols:
            if c in plot_df.columns:
                plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
        plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(subset=required_cols)

        if positive_logfc_only:
            plot_df = plot_df[plot_df["logFC"] > 0].copy()

        if plot_df.empty:
            logger.warning(
                "No genes to plot after filtering (positive_logfc_only=%s or missing data).",
                positive_logfc_only,
            )
            if ax is None:
                fig, ax = _empty_placeholder_fig(
                    "No genes to plot after filtering", figsize=figsize, dpi=dpi
                )
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, plot_df
            return fig, ax

        # Sort ascending by score column so top drivers are always drawn on top.
        plot_df = plot_df.sort_values(color_col, ascending=True)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        # Size scaling: fixed `s` or smooth quantile-rescaled area in [min_size, max_size]
        # (avoids saturating all active genes at max_size when active_score > 3).
        if s is not None:
            sizes = np.full(len(plot_df), float(s) * point_scale)
            sizes = np.clip(sizes, min(float(s), float(min_size)), max_size)
        else:
            raw_score_vals = (
                pd.to_numeric(plot_df[color_col], errors="coerce").fillna(0).to_numpy(float)
            )
            score_vals = (
                np.clip(raw_score_vals, 0.0, None)
                if color_col == "active_score"
                else np.abs(raw_score_vals)
            )
            hi = float(np.nanpercentile(score_vals, 98)) if score_vals.size > 1 else 1.0
            lo = float(np.nanmin(score_vals)) if score_vals.size > 0 else 0.0
            span = max(hi - lo, 1e-9)
            frac = np.clip((score_vals - lo) / span, 0.0, 1.0)
            sizes = (min_size + (max_size - min_size) * (frac**1.35)) * point_scale
            sizes = np.clip(sizes, min_size, max_size) * _marker_scale(fontsize)

        _register_scat_colormaps()
        scores_arr = plot_df[color_col].to_numpy(dtype=float)
        has_neg = bool(np.nanmin(scores_arr) < 0)
        resolved_cmap = (
            cmap if cmap is not None else (_POINT_CMAP_DIVERGING if has_neg else "scat_ScienceRed")
        )
        if vmin is not None or vmax is not None or vcenter is not None:
            norm = check_colornorm(vmin=vmin, vmax=vmax, vcenter=vcenter, values=scores_arr)
        else:
            norm = (
                _make_diverging_norm(scores_arr, vcenter=0.0)
                if (has_neg and resolved_cmap in (_DEFAULT_CMAP_DIVERGING, _POINT_CMAP_DIVERGING))
                else None
            )
        extra_scatter = dict(kw_scatter) if kw_scatter else {}
        default_ec = "none" if len(plot_df) > 120 else "#444444"
        default_lw = 0.0 if len(plot_df) > 120 else 0.25
        scatter_kw = {
            "x": plot_df["logFC"],
            "y": plot_df[residual_col],
            "c": scores_arr,
            "s": sizes,
            "cmap": resolved_cmap,
            "norm": norm,
            "alpha": alpha,
            "zorder": 3,
            "edgecolors": default_ec,
            "linewidths": default_lw,
            **_rasterize_kwargs(),
        }
        scatter_kw.update(extra_scatter)
        scatter = ax.scatter(**scatter_kw)

        ax.axhline(0, color=_DEFAULT_REF_LINE, linestyle="--", linewidth=0.5, alpha=0.7, zorder=1)
        ax.axvline(0, color=_DEFAULT_REF_LINE, linestyle="--", linewidth=0.6, alpha=0.7, zorder=1)

        label_pool = plot_df
        if min_label_score is not None and color_col in label_pool.columns:
            label_pool = label_pool[label_pool[color_col] >= float(min_label_score)]
        top_genes = label_pool.nlargest(top_n, color_col)
        # Crisp highlight ring on labeled top drivers so they stand out cleanly
        if not top_genes.empty and "edgecolors" not in extra_scatter:
            top_pos = plot_df.index.get_indexer(top_genes.index)
            top_pos = top_pos[top_pos >= 0]
            if top_pos.size > 0:
                ax.scatter(
                    plot_df["logFC"].iloc[top_pos],
                    plot_df[residual_col].iloc[top_pos],
                    s=np.asarray(sizes)[top_pos],
                    facecolors="none",
                    edgecolors="#222222",
                    linewidths=0.65,
                    zorder=4,
                )
        lbl_fs = _gene_label_fontsize(label_fontsize, fontsize)
        halo = _label_path_effects(linewidth=2.3)
        texts = []
        for idx, row in top_genes.iterrows():
            txt = ax.text(
                row["logFC"],
                row[residual_col],
                f"{idx}",
                fontsize=lbl_fs,
                fontweight="normal",
                fontstyle="italic",
                color=INK,
                path_effects=halo,
                zorder=5,
            )
            texts.append(txt)

        ax.set_xlabel(_LABEL_LOG2FC, fontsize=fontsize)
        ax.set_ylabel("Bias-corrected unspliced residual", fontsize=fontsize)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                pad=6,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )

        cbar = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.03, aspect=22)
        cbar.set_label(
            cbar_label,
            fontsize=_cbar_fs(fontsize),
            rotation=270,
            labelpad=11,
        )
        _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 1.5))
        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5))

        ax.margins(x=0.07, y=0.08)  # room for labels of extreme genes
        # Last: labels are placed for the final axes size (after colorbar and title).
        _maybe_repel_labels(
            texts,
            plot_df["logFC"].values,
            plot_df[residual_col].values,
            ax,
            label_repel=label_repel,
            marker_areas=pd.Series(sizes, index=plot_df.index)[lambda q: ~q.index.duplicated()]
            .reindex(top_genes.index)
            .to_numpy(),
        )

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_data:
            return fig, ax, plot_df
        return fig, ax


def volcano_3d(
    df,
    top_n=6,
    save_path=None,
    point_scale=1.0,
    min_size=2,
    max_size=160,
    s: float | None = None,  # fixed point size (direct control, omicverse reference)
    alpha: float = 0.8,
    title="3D Active Volcano Plot",
    figsize=(6.5, 5.0),
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    cmap: str | None = None,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    return_data: bool = False,
    context: str | None = None,
):
    """
    3D volcano-style view (logFC, -log10(p_adj), velocity residual).

    If `ax` (a 3D axes) is provided, plot into it.

    Size control (omicverse-style):

      - `s`: fixed point size for all points.
      - `point_scale`, `min_size`, `max_size` for variable sizing by active_score.

    Use s=2 or min_size=1 + small point_scale for tiny background points.
    """
    with _style_context_if(use_style, context):
        logger.info("Generating 3D volcano plot...")
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, default_figsize=(6.5, 5.0)
        )

        residual_col = _resolve_results_column(
            df, UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL, required=False
        )
        placeholder = _placeholder_for_unplottable(
            df,
            ["logFC", "p_adj", residual_col, "active_score"],
            ax=ax,
            figsize=_DEFAULT_FIGSIZE,
            dpi=dpi,
            message="No valid genes to plot",
        )
        if placeholder is not None:
            fig, ax, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, pd.DataFrame()
            return fig, ax

        plot_df = df.copy()
        for c in ["logFC", "p_adj", residual_col, "active_score"]:
            if c in plot_df.columns:
                plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")

        # Filter invalid p_adj (<0 or >1)
        if "p_adj" in plot_df.columns:
            invalid_p = (plot_df["p_adj"] < 0) | (plot_df["p_adj"] > 1)
            if invalid_p.any():
                logger.warning("Dropping %d rows with p_adj outside [0, 1].", int(invalid_p.sum()))
                plot_df = plot_df.loc[~invalid_p].copy()

        plot_df = plot_df.dropna(subset=["logFC", "p_adj", residual_col, "active_score"])
        plot_df["neg_log_pval"] = _safe_neg_log10(plot_df["p_adj"])
        plot_df = plot_df.dropna(subset=["neg_log_pval"])

        if plot_df.empty:
            logger.warning("No valid genes to plot after numeric coercion/dropna in volcano_3d.")
            if ax is None:
                fig, ax = _empty_placeholder_fig("No valid genes to plot", figsize=_DEFAULT_FIGSIZE)
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return fig, ax

        if ax is None:
            fig = plt.figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111, projection="3d")
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        if s is not None:
            sizes = np.full(len(plot_df), float(s) * point_scale)
            effective_min = min(1.0, min_size)
            sizes = np.clip(sizes, effective_min, max_size)
        else:
            # clip active_score to >=0 before power to avoid NaN from negative ** exponent
            score_for_size = np.clip(
                pd.to_numeric(plot_df["active_score"], errors="coerce").fillna(0), 0, None
            )
            raw_sizes = score_for_size**1.4 * 18 * point_scale + 3 * point_scale
            sizes = np.clip(raw_sizes, min_size, max_size) * _marker_scale(fontsize)

        if len(plot_df) > 500 and (s is None) and point_scale > 0.3:
            logger.info(
                "3D volcano: %d points. For performance and clarity try s=2 or small point_scale + min_size=1.",
                len(plot_df),
            )

        _register_scat_colormaps()
        # A diverging map only makes sense around zero; active_score is usually >= 0.
        score_arr = plot_df["active_score"].to_numpy(dtype=float)
        has_neg = bool(np.nanmin(score_arr) < 0)
        if cmap is None:
            cmap = _POINT_CMAP_DIVERGING if has_neg else "scat_ScienceRed"
        order3d = np.argsort(np.abs(score_arr), kind="stable")
        plot_df = plot_df.iloc[order3d]
        sizes = np.asarray(sizes)[order3d]
        scatter = ax.scatter(
            plot_df["logFC"],
            plot_df["neg_log_pval"],
            plot_df[residual_col],
            c=plot_df["active_score"],
            s=sizes,
            cmap=cmap,
            norm=_make_diverging_norm(score_arr) if has_neg else None,
            alpha=alpha,
            zorder=3,
            **_scatter_edge_kwargs(),
            **_rasterize_kwargs(),
        )

        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            axis.line.set_color((1.0, 1.0, 1.0, 0.0))

        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            with suppress(
                Exception
            ):  # private API; future matplotlib may change this, ignore gracefully
                axis._axinfo["grid"].update({"color": "#E5E5E5", "linestyle": "-"})

        top_genes = plot_df.nlargest(top_n, "active_score").sort_values(
            residual_col, ascending=False
        )
        # Use data range for staggered offsets so clustered top genes do not overlap
        if len(plot_df) > 1:
            x_rng = plot_df["logFC"].max() - plot_df["logFC"].min()
            y_rng = plot_df["neg_log_pval"].max() - plot_df["neg_log_pval"].min()
            z_rng = plot_df[residual_col].max() - plot_df[residual_col].min()
            x_offset = (x_rng * 0.05) if x_rng > 0 else 0.15
            y_offset = (y_rng * 0.04) if y_rng > 0 else 0.15
            z_offset = (z_rng * 0.06) if z_rng > 0 else 0.25
        else:
            x_offset, y_offset, z_offset = 0.15, 0.15, 0.25

        fan_patterns = [
            (1.0, 0.0, 1.1),
            (-1.4, -0.4, 0.7),
            (1.3, 0.5, 0.2),
            (-1.5, 0.5, -0.5),
            (1.2, -0.6, -1.0),
        ]
        for rank_i, (idx, row) in enumerate(top_genes.iterrows()):
            px, py, pz = row["logFC"], row["neg_log_pval"], row[residual_col]
            fx, fy, fz = fan_patterns[rank_i % len(fan_patterns)]
            tier = 1.0 + 0.35 * (rank_i // len(fan_patterns))
            tx = px + fx * x_offset * tier
            ty = py + fy * y_offset * tier
            tz = pz + fz * z_offset * tier
            ax.plot([px, tx], [py, ty], [pz, tz], color="#777777", ls=":", lw=1.0, alpha=0.8)
            ax.text(
                tx,
                ty,
                tz,
                f"{idx}",
                fontsize=_sub_fs(fontsize, 1.5),
                fontstyle="italic",
                color="#111111",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                    "boxstyle": "round,pad=0.12",
                },
            )

        pad3d = 10.0 * min(1.0, fontsize / _DEFAULT_FONTSIZE) - (3.0 if fontsize < 9 else 0.0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.tick_params(labelsize=_sub_fs(fontsize, 1.5), pad=0 if fontsize < 9 else 2)
        ax.set_xlabel(_LABEL_LOG2FC, fontsize=fontsize, labelpad=pad3d)
        ax.set_ylabel(_LABEL_NEGLOG10_PADJ, fontsize=fontsize, labelpad=pad3d)
        ax.set_zlabel("Unspliced residual", fontsize=fontsize, labelpad=pad3d)

        if title:
            ax.set_title(title, fontsize=fontsize + 1, pad=10)

        ax.view_init(elev=20, azim=-55)
        with suppress(Exception):
            ax.set_box_aspect(None, zoom=0.84)

        cbar = fig.colorbar(scatter, ax=ax, shrink=0.52, pad=0.16, aspect=16)
        _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 2))
        cbar.set_label(
            "Active score",
            fontsize=_cbar_fs(fontsize),
            rotation=270,
            labelpad=14,
        )
        cbar.outline.set_visible(False)

        if _created_fig:
            fig.subplots_adjust(left=0.04, right=0.84, bottom=0.10, top=0.92)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_data:
            return fig, ax, plot_df
        return fig, ax


# ggVolcano palettes — https://github.com/BioSenior/ggVolcano (Down, Normal, Up)
GGVOLCANO_FILLS_DEFAULT: tuple[str, str, str] = ("#00AFBB", "#999999", "#FC4E07")
GGVOLCANO_GRADUAL_FILLS: tuple[str, ...] = (
    "#39489f",
    "#39bbec",
    "#f9ed36",
    "#f38466",
    "#b81f25",
)
GGVOLCANO_GRADUAL_COLORS: tuple[str, ...] = (
    "#17194e",
    "#68bfe7",
    "#f9ed36",
    "#a22f27",
    "#211f1f",
)
_GGVOLCANO_LEGEND_ANCHORS: dict[str, tuple[float, float, str, str]] = {
    "UL": (0.01, 0.99, "left", "top"),
    "UR": (0.99, 0.99, "right", "top"),
    "DL": (0.01, 0.01, "left", "bottom"),
    "DR": (0.99, 0.01, "right", "bottom"),
}


def _volcano_add_regulate(
    plot_df: pd.DataFrame, *, logfc_cutoff: float, pval_cutoff: float
) -> pd.Series:
    """Classify genes as Up / Down / Normal (ggVolcano ``add_regulate``)."""
    regulate = pd.Series("Normal", index=plot_df.index, dtype=object)
    up = (plot_df["logFC"] > logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
    down = (plot_df["logFC"] < -logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
    regulate.loc[up] = "Up"
    regulate.loc[down] = "Down"
    return regulate


def _apply_ggvolcano_theme(ax, *, show_grid: bool = True, labelsize: float | None = None) -> None:
    """Matplotlib equivalent of ggplot2 ``theme_bw()`` used by ggVolcano."""
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.55)
    ax.tick_params(length=2.0, width=0.55, colors="black", direction="out")
    if labelsize is not None:
        ax.tick_params(labelsize=labelsize)
    if show_grid:
        ax.grid(True, linestyle="-", linewidth=0.45, color="#EAEAEA", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def _volcano_ggvolcano_cutoff_lines(
    ax, *, logfc_cutoff: float, pval_cutoff: float, color: str = "#555555"
) -> None:
    y_cut = float(_safe_neg_log10(pval_cutoff))
    for x in (-logfc_cutoff, logfc_cutoff):
        ax.axvline(x, color=color, linestyle="--", linewidth=0.7, alpha=0.75, zorder=1)
    ax.axhline(y_cut, color=color, linestyle="--", linewidth=0.7, alpha=0.75, zorder=1)


def _volcano_collect_labels(
    plot_df: pd.DataFrame,
    *,
    top_n: int,
    label_genes: Iterable[str] | None,
    label_by: str,
    min_label_score: float | None,
) -> pd.DataFrame:
    genes_to_label: set[str] = set()
    if label_genes is not None:
        genes_to_label.update(str(g).strip() for g in label_genes if str(g).strip())
    label_pool = plot_df
    if min_label_score is not None and "active_score" in label_pool.columns:
        label_pool = label_pool[label_pool["active_score"] >= float(min_label_score)]
    if top_n > 0:
        if label_by == "active_score" and "active_score" in label_pool.columns:
            top_df = label_pool.nlargest(top_n, "active_score")
        else:
            top_df = label_pool.nsmallest(top_n, "p_adj")
        genes_to_label.update(str(g) for g in top_df.index)
    if not genes_to_label:
        return pd.DataFrame()
    return plot_df.loc[plot_df.index.astype(str).isin(genes_to_label)].copy()


def volcano_plot(
    df,
    top_n=_DEFAULT_TOP_N_VOLCANO,
    label_genes: Iterable[str] | None = None,
    save_path=None,
    title="Volcano Plot of Active Transcription",
    point_scale=1.0,
    min_size=2,
    max_size=160,
    s: float
    | None = None,  # fixed point size (overrides variable sizing by score or pval); direct control like in omicverse.pl
    alpha: float = 0.72,
    figsize=_DEFAULT_FIGSIZE,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    cmap=_DEFAULT_CMAP_DIVERGING,
    logfc_cutoff=0.5,
    pval_cutoff=0.05,
    color_by="unspliced_excess_residual",
    style: str = "auto",
    legend_position: str = "auto",
    fills: tuple[str, str, str] | None = None,
    colors: tuple[str, str, str] | None = None,
    add_cutoff_lines: bool = True,
    label_by: str = "p_adj",
    ax=None,
    show: bool = True,
    use_style: bool = False,
    return_data: bool = False,
    label_repel: bool = True,
    label_fontsize: float | None = None,
    min_label_score: float | None = None,
    context: str | None = None,
    vmin: float | str | None = None,
    vmax: float | str | None = None,
    vcenter: float | None = None,
    max_stat: float | None = None,
    max_sign: float | None = None,
    show_counts: bool = True,
    kw_scatter: dict | None = None,
):
    """
    2D volcano plot with ggVolcano-inspired flexibility and style options.

    - `top_n`: number of top genes (by active_score or p_adj) to label.
    - `label_genes`: iterable of gene names to *force* label (manual specification,
      even if not in top_n). This + top_n gives the common ggVolcano usage
      pattern (label_number + explicit genes). Duplicates are handled automatically.
    - `color_by`: default ``"unspliced_excess_residual"`` — colors by the nascent
      excess residual (legacy alias ``velocity_residual`` also accepted) with a
      continuous colormap when present. Set to any other column present in the data
      (e.g. the legacy ``"active_score"``) to color by that column instead (after
      numeric coercion). Otherwise falls back to classic up/down/ns significance
      categories (red/blue/gray) based on logfc_cutoff / pval_cutoff.
    - Cutoff lines are drawn with labels.
    - Supports `ax` for embedding.

    Size control (addresses "even smallest points are still too big"; modeled after flexible controls in omicverse.pl.volcano etc.):
      - `s`: if given, forces a **fixed** point size for all scatters (e.g. s=2 or s=1 for tiny points).
        This bypasses score-based variable sizing entirely — simplest for clean small-point volcanos.
      - `point_scale`: global multiplier.
      - `min_size` / `max_size`: bounds for the variable sizing case.
      - When no residual column is present (pure DE volcano), uses small p-value based base so points start small.

    style : {"auto", "ggvolcano", "gradual"}, default "auto"
        - ``"auto"``: legacy scATrans behavior (continuous colormap by the nascent
          excess residual when present).
        - ``"ggvolcano"``: classic three-color volcano from
          `ggVolcano <https://github.com/BioSenior/ggVolcano>`_ (teal Down /
          gray Normal / orange Up, ``theme_bw``, dashed cutoffs, labels by FDR).
        - ``"gradual"``: ``gradual_volcano`` gradient fill/size by ``-log10(FDR)``.
    legend_position : {"auto", "outside", "UL", "UR", "DL", "DR"}, default "auto"
        In-axes legend anchor (ggVolcano styles only). ``"auto"`` picks the
        emptiest quadrant, or ``"outside"`` when every corner is crowded.
        Explicit ``"UL"`` / ``"UR"`` / ``"DL"`` / ``"DR"`` / ``"outside"``
        still work as before.
    fills, colors : tuple of 3 hex colors, optional
        Override Down / Normal / Up fill and stroke (``style="ggvolcano"``).
    add_cutoff_lines : bool, default True
        Draw dashed logFC and FDR threshold lines.
    label_by : {"p_adj", "active_score"}, default "p_adj"
        Rank genes for automatic labels (``top_n``). ggVolcano uses smallest FDR.

    Style reference: https://github.com/BioSenior/ggVolcano

    Display defaults are notebook-oriented (``dpi=150``, modest figsize/fonts).
    Pass ``context="paper"`` for larger journal-style defaults, or set kwargs
    explicitly. ``save_path`` always writes at least 300 dpi. Default ``style``
    remains ``"auto"`` (nascent excess residual coloring when present); use
    ``"ggvolcano"`` for a classic two-sided teal/orange look.
    """
    style_norm = str(style).lower().strip()
    if style_norm not in ("auto", "ggvolcano", "gradual"):
        raise ValueError(f"style must be 'auto', 'ggvolcano', or 'gradual'; got {style!r}")

    with _style_context_if(use_style, context):
        logger.info("Generating 2D volcano plot...")
        figsize, dpi, fontsize, label_fontsize = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            label_fontsize=label_fontsize,
        )

        placeholder = _placeholder_for_unplottable(
            df,
            ["logFC", "p_adj"],
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            message="No valid genes to plot",
        )
        if placeholder is not None:
            fig, ax, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, pd.DataFrame()
            return fig, ax
        if pval_cutoff <= 0 or pval_cutoff >= 1:
            raise ValueError("pval_cutoff must be between 0 and 1 (exclusive).")
        if logfc_cutoff < 0:
            raise ValueError("logfc_cutoff must be non-negative.")

        plot_df = df.copy()
        for c in ["logFC", "p_adj", "velocity_residual", "active_score"]:
            if c in plot_df.columns:
                plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")

        # Filter invalid p_adj ( <0 or >1 are semantically invalid for adjusted p-values)
        if "p_adj" in plot_df.columns:
            invalid_p = (plot_df["p_adj"] < 0) | (plot_df["p_adj"] > 1)
            if invalid_p.any():
                logger.warning("Dropping %d rows with p_adj outside [0, 1].", int(invalid_p.sum()))
                plot_df = plot_df.loc[~invalid_p].copy()

        plot_df = plot_df.dropna(subset=["logFC", "p_adj"])
        plot_df["neg_log_pval"] = _safe_neg_log10(plot_df["p_adj"])
        plot_df = plot_df.dropna(
            subset=["neg_log_pval"]
        )  # in case p_adj produced NaN after coercion

        # Optional decoupler-style symmetric stat / significance bounds
        if max_stat is not None:
            if max_stat <= 0:
                raise ValueError("max_stat must be positive.")
            plot_df = plot_df[plot_df["logFC"].abs() <= float(max_stat)].copy()
        if max_sign is not None:
            if max_sign <= 0:
                raise ValueError("max_sign must be positive.")
            plot_df = plot_df[plot_df["neg_log_pval"] <= float(max_sign)].copy()

        if plot_df.empty:
            logger.warning("No valid genes to plot after numeric coercion/dropna in volcano_plot.")
            if ax is None:
                fig, ax = _empty_placeholder_fig("No valid genes to plot")
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, plot_df
            return fig, ax

        if style_norm in ("ggvolcano", "gradual"):
            if ax is None:
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False

            label_df = _volcano_collect_labels(
                plot_df,
                top_n=top_n,
                label_genes=label_genes,
                label_by=label_by if style_norm == "ggvolcano" else "p_adj",
                min_label_score=min_label_score,
            )

            extra_scatter = dict(kw_scatter) if kw_scatter else {}
            if style_norm == "ggvolcano":
                # Note: zip(..., strict=True) is 3.10+; keep plain zip for Python 3.9.
                fill_map = dict(
                    zip(
                        ("Down", "Normal", "Up"),
                        fills or GGVOLCANO_FILLS_DEFAULT,
                    )
                )
                stroke_map = dict(
                    zip(
                        ("Down", "Normal", "Up"),
                        colors or fills or GGVOLCANO_FILLS_DEFAULT,
                    )
                )
                regulate = _volcano_add_regulate(
                    plot_df, logfc_cutoff=logfc_cutoff, pval_cutoff=pval_cutoff
                )
                reg_counts = {c: int((regulate == c).sum()) for c in ("Down", "Normal", "Up")}
                pt_size = (
                    float(s) * point_scale
                    if s is not None
                    else max(8.0, 10.0 * point_scale) * _marker_scale(fontsize)
                )
                for cat in ("Normal", "Down", "Up"):
                    mask = regulate == cat
                    if not mask.any():
                        continue
                    sub = plot_df.loc[mask]
                    sc_kw = {
                        "s": pt_size,
                        "c": fill_map[cat],
                        "edgecolors": "none"
                        if (cat == "Normal" and len(plot_df) > 120)
                        else stroke_map[cat],
                        "linewidths": 0.0 if (cat == "Normal" and len(plot_df) > 120) else 0.3,
                        "alpha": alpha * (0.55 if cat == "Normal" else 0.92),
                        "zorder": 2 if cat == "Normal" else 3,
                        **_rasterize_kwargs(),
                    }
                    sc_kw.update(extra_scatter)
                    ax.scatter(sub["logFC"], sub["neg_log_pval"], **sc_kw)
                if add_cutoff_lines:
                    _volcano_ggvolcano_cutoff_lines(
                        ax, logfc_cutoff=logfc_cutoff, pval_cutoff=pval_cutoff
                    )
                legend_handles = [
                    mpl.lines.Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="",
                        markersize=5.5,
                        markerfacecolor=fill_map[c],
                        markeredgecolor=stroke_map[c],
                        markeredgewidth=0.4,
                        label=f"{c} ({reg_counts[c]})" if show_counts else c,
                    )
                    for c in ("Down", "Normal", "Up")
                ]
                leg_key = str(legend_position).strip().lower()
                if leg_key in ("auto", ""):
                    xpts = plot_df["logFC"].to_numpy(dtype=float)
                    ypts = plot_df["neg_log_pval"].to_numpy(dtype=float)
                    finite = np.isfinite(xpts) & np.isfinite(ypts)
                    xmid = 0.0
                    ymid = float(np.nanmedian(ypts[finite])) if finite.any() else 0.0
                    lbl_corners: set[str] = set()
                    if not label_df.empty:
                        lx = label_df["logFC"].to_numpy(dtype=float)
                        ly = label_df["neg_log_pval"].to_numpy(dtype=float)
                        if np.any((lx <= xmid) & (ly >= ymid)):
                            lbl_corners.add("UL")
                        if np.any((lx > xmid) & (ly >= ymid)):
                            lbl_corners.add("UR")
                    counts = {
                        "UL": int(np.sum(finite & (xpts <= xmid) & (ypts >= ymid))),
                        "UR": int(np.sum(finite & (xpts > xmid) & (ypts >= ymid))),
                        "DL": int(np.sum(finite & (xpts <= xmid) & (ypts < ymid))),
                        "DR": int(np.sum(finite & (xpts > xmid) & (ypts < ymid))),
                    }
                    free_upper = [c for c in ("UL", "UR") if c not in lbl_corners]
                    n_pts = int(finite.sum())
                    if free_upper:
                        best_u = min(free_upper, key=lambda c: counts[c])
                        leg_key = (
                            "outside"
                            if (n_pts and counts[best_u] > 0.25 * n_pts)
                            else best_u.lower()
                        )
                    else:
                        leg_key = "outside"
                if leg_key == "outside":
                    ax.legend(
                        handles=legend_handles,
                        frameon=False,
                        fontsize=_sub_fs(fontsize, 1.5),
                        loc="upper left",
                        bbox_to_anchor=(1.02, 1.0),
                        bbox_transform=ax.transAxes,
                    )
                else:
                    leg_pos = leg_key.upper()
                    anchor = _GGVOLCANO_LEGEND_ANCHORS.get(leg_pos, _GGVOLCANO_LEGEND_ANCHORS["UL"])
                    vloc = "upper" if anchor[3] == "top" else "lower"
                    hloc = "left" if anchor[2] == "left" else "right"
                    ax.legend(
                        handles=legend_handles,
                        frameon=True,
                        facecolor="white",
                        edgecolor="none",
                        fontsize=_sub_fs(fontsize, 1.5),
                        loc=f"{vloc} {hloc}",
                        bbox_to_anchor=(anchor[0], anchor[1]),
                        bbox_transform=ax.transAxes,
                    )
            else:  # gradual
                vals = plot_df["neg_log_pval"].to_numpy(dtype=float)
                g_norm = check_colornorm(vmin=vmin, vmax=vmax, vcenter=vcenter, values=vals)
                if g_norm is None:
                    g_vmin, g_vmax = 0.0, 1.0
                    g_norm = Normalize(vmin=g_vmin, vmax=g_vmax)
                else:
                    g_vmin = float(g_norm.vmin) if g_norm.vmin is not None else 0.0
                    g_vmax = float(g_norm.vmax) if g_norm.vmax is not None else 1.0
                if cmap != _DEFAULT_CMAP_DIVERGING:
                    # Explicit cmap=: e.g. a perceptually ordered map instead of
                    # ggVolcano's rainbow-like gradient.
                    _register_scat_colormaps()
                    fill_cmap = edge_cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
                else:
                    fill_cmap = LinearSegmentedColormap.from_list(
                        "ggvolcano_gradual_fill", list(GGVOLCANO_GRADUAL_FILLS), N=256
                    )
                    edge_cmap = LinearSegmentedColormap.from_list(
                        "ggvolcano_gradual_edge", list(GGVOLCANO_GRADUAL_COLORS), N=256
                    )
                if s is not None:
                    sizes = np.full(len(plot_df), float(s) * point_scale)
                else:
                    area = point_scale * _marker_scale(fontsize)
                    smin, smax = 5.0 * area, 40.0 * area
                    sizes = smin + (vals - g_vmin) / (g_vmax - g_vmin + 1e-12) * (smax - smin)
                sc_kw = {
                    "s": np.clip(sizes, min_size, max_size),
                    "c": vals,
                    "cmap": fill_cmap,
                    "norm": g_norm,
                    "edgecolors": edge_cmap(g_norm(vals)),
                    "linewidths": 0.35,
                    "alpha": alpha,
                    "zorder": 3,
                    **_rasterize_kwargs(),
                }
                sc_kw.update(extra_scatter)
                scatter = ax.scatter(plot_df["logFC"], plot_df["neg_log_pval"], **sc_kw)
                if add_cutoff_lines:
                    _volcano_ggvolcano_cutoff_lines(
                        ax, logfc_cutoff=logfc_cutoff, pval_cutoff=pval_cutoff
                    )
                cbar = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.02, aspect=20)
                cbar.set_label(
                    _LABEL_NEGLOG10_PADJ,
                    fontsize=_cbar_fs(fontsize),
                    rotation=270,
                    labelpad=12,
                )
                _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 1.5))

            lbl_fs = _gene_label_fontsize(label_fontsize, fontsize)
            halo = _label_path_effects(linewidth=2.2)
            texts = []
            for idx, row in label_df.iterrows():
                txt = ax.text(
                    row["logFC"],
                    row["neg_log_pval"],
                    str(idx),
                    fontsize=lbl_fs,
                    fontstyle="italic",
                    color=INK,
                    path_effects=halo,
                    zorder=5,
                )
                texts.append(txt)
            ax.margins(x=0.09, y=0.07)

            ax.set_xlabel(_LABEL_LOG2FC, fontsize=fontsize)
            ax.set_ylabel(_LABEL_NEGLOG10_PADJ, fontsize=fontsize)
            if title:
                ax.set_title(title, fontsize=fontsize + 0.5, pad=6)
            _apply_ggvolcano_theme(ax, show_grid=True, labelsize=_sub_fs(fontsize, 1.5))
            _maybe_repel_labels(
                texts,
                plot_df["logFC"].values,
                plot_df["neg_log_pval"].values,
                ax,
                label_repel=label_repel,
            )

            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, plot_df
            return fig, ax

        # auto style: legacy scATrans coloring. Default colors by the nascent
        # excess residual; explicit color_by="active_score" is still honored.
        _residual_col = next(
            (c for c in ("unspliced_excess_residual", "velocity_residual") if c in plot_df.columns),
            None,
        )
        if (
            color_by in ("unspliced_excess_residual", "velocity_residual")
            and _residual_col is not None
        ):
            plot_df[_residual_col] = pd.to_numeric(plot_df[_residual_col], errors="coerce")
            color_values = plot_df[_residual_col]
            cbar_label = "Nascent excess residual"
            colors_for_scatter = None
        elif color_by == "active_score" and "active_score" in plot_df.columns:
            color_values = plot_df["active_score"]
            cbar_label = "Active Score"
            colors_for_scatter = None
        elif color_by in plot_df.columns:
            # User requested a custom column for color (e.g. some other score)
            plot_df[color_by] = pd.to_numeric(plot_df[color_by], errors="coerce")
            if plot_df[color_by].notna().any():
                color_values = plot_df[color_by]
                cbar_label = color_by
                colors_for_scatter = None
            else:
                logger.warning(
                    "color_by=%s present but non-numeric after coercion. Falling back to significance categories.",
                    color_by,
                )
                # fall through to classic significance coloring
                up_mask = (plot_df["logFC"] > logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
                down_mask = (plot_df["logFC"] < -logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
                color_values = np.where(up_mask, 2, np.where(down_mask, 1, 0))
                cbar_label = None
                colors_for_scatter = [GRAY, BLUE, RED]
        else:
            if color_by not in ("active_score", "unspliced_excess_residual", "velocity_residual"):
                logger.warning(
                    "color_by=%s not found in data. Falling back to up/down/ns significance categories.",
                    color_by,
                )
            up_mask = (plot_df["logFC"] > logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
            down_mask = (plot_df["logFC"] < -logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
            color_values = np.where(up_mask, 2, np.where(down_mask, 1, 0))  # 2=up, 1=down, 0=ns
            cbar_label = None
            # Journal-inspired ns / down / up (cnsplots Ecotyper accents)
            colors_for_scatter = [GRAY, BLUE, RED]  # ns, down, up

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        # Size logic (omicverse-inspired direct `s` control + our variable + min/max).
        if s is not None:
            sizes = np.full(len(plot_df), float(s) * point_scale)
            effective_min = min(1.0, min_size)
            sizes = np.clip(sizes, effective_min, max_size)
        else:
            # variable
            # Defensively clip the size signal to >=0 before exponentiation.
            if _residual_col is not None:
                size_val = np.clip(
                    pd.to_numeric(plot_df[_residual_col], errors="coerce").fillna(0), 0, None
                )
            else:
                size_val = plot_df.get("neg_log_pval", pd.Series(4, index=plot_df.index))
            raw_sizes = size_val**1.3 * 8 * point_scale + 3 * point_scale
            sizes = np.clip(raw_sizes, min_size, max_size)
            # Up/Down/NS categories: a residual-driven size would be an unexplained
            # second encoding (it inflated Up genes). Dense clouds: large symbols merge
            # into a blob. Both get one size unless sizing was tuned by the caller.
            sizing_untouched = point_scale == 1.0 and min_size == 2 and max_size == 160
            if sizing_untouched and (
                colors_for_scatter is not None or len(plot_df) > _DENSE_CLOUD_N
            ):
                sizes = np.full(len(plot_df), 10.0 if len(plot_df) > _DENSE_CLOUD_N else 18.0)
            sizes = np.asarray(sizes, dtype=float) * _marker_scale(fontsize)

        _register_scat_colormaps()
        # Sort so high-signal / significant points draw on top of dense background points.
        # Magnitude, not signed value: strongly negative genes must not end up at the back.
        _order = np.argsort(
            np.nan_to_num(np.abs(np.asarray(color_values, dtype=float)), nan=-1.0)
            if colors_for_scatter is None
            else np.asarray(color_values, dtype=int),
            kind="mergesort",
        )
        plot_df_ord = plot_df.iloc[_order]
        sizes_ord = np.asarray(sizes)[_order]
        color_vals_ord = np.asarray(color_values)[_order]

        extra_scatter = dict(kw_scatter) if kw_scatter else {}
        default_ec = "none" if len(plot_df) > 150 else "#333333"
        default_lw = 0.0 if len(plot_df) > 150 else 0.2
        scatter_kwargs = {
            "x": plot_df_ord["logFC"],
            "y": plot_df_ord["neg_log_pval"],
            "s": sizes_ord,
            "alpha": alpha,
            "zorder": 3,
            "edgecolors": default_ec,
            "linewidths": default_lw,
            **_rasterize_kwargs(),
        }
        scatter_kwargs.update(extra_scatter)
        if colors_for_scatter is not None:
            # Classic up/down/ns: provide explicit color list (do not pass c= together with color=)
            scatter = ax.scatter(
                c=[colors_for_scatter[int(c)] for c in color_vals_ord], **scatter_kwargs
            )
        else:
            c_arr = np.asarray(color_vals_ord, dtype=float)
            # Matplotlib draws NaN colors fully transparent: genes without a residual
            # used to vanish from the volcano. Show them in gray and say so.
            missing = ~np.isfinite(c_arr)
            if missing.any() and "c" not in extra_scatter and "color" not in extra_scatter:
                miss_kw = {
                    **scatter_kwargs,
                    "x": plot_df_ord["logFC"][missing],
                    "y": plot_df_ord["neg_log_pval"][missing],
                    "s": sizes_ord[missing],
                    "zorder": 2,
                }
                ax.scatter(color="#C9C9C9", label=f"No value (n={int(missing.sum())})", **miss_kw)
                c_arr = c_arr[~missing]
                scatter_kwargs.update(
                    x=plot_df_ord["logFC"][~missing],
                    y=plot_df_ord["neg_log_pval"][~missing],
                    s=sizes_ord[~missing],
                )
                ax.legend(loc="lower left", frameon=False, fontsize=_sub_fs(fontsize, 1.5))
            has_neg = bool(np.isfinite(c_arr).any() and np.nanmin(c_arr) < 0)
            resolved_cmap = (
                cmap
                if cmap != _DEFAULT_CMAP_DIVERGING
                else (_POINT_CMAP_DIVERGING if has_neg else "scat_ScienceRed")
            )
            if vmin is not None or vmax is not None or vcenter is not None:
                color_norm = check_colornorm(vmin=vmin, vmax=vmax, vcenter=vcenter, values=c_arr)
            else:
                color_norm = (
                    _make_diverging_norm(
                        c_arr,
                        vcenter=0.0,
                        # One extreme gene should not wash out a genome-wide cloud.
                        robust=99.5 if c_arr.size > _DENSE_CLOUD_N else None,
                    )
                    if (has_neg and resolved_cmap == _POINT_CMAP_DIVERGING)
                    else None
                )
            scatter = ax.scatter(c=c_arr, cmap=resolved_cmap, norm=color_norm, **scatter_kwargs)

        if add_cutoff_lines:
            ax.axhline(
                float(_safe_neg_log10(pval_cutoff)),
                color=_DEFAULT_REF_LINE,
                linestyle="--",
                linewidth=0.65,
                alpha=0.85,
            )
            ax.axvline(
                logfc_cutoff,
                color=_DEFAULT_REF_LINE,
                linestyle="--",
                linewidth=0.65,
                alpha=0.85,
            )
            ax.axvline(
                -logfc_cutoff,
                color=_DEFAULT_REF_LINE,
                linestyle="--",
                linewidth=0.65,
                alpha=0.85,
            )

        # --- gene labeling: top_n + manual genes; respects label_by ---
        label_df = _volcano_collect_labels(
            plot_df,
            top_n=top_n,
            label_genes=label_genes,
            label_by=label_by,
            min_label_score=min_label_score,
        )

        # Highlight ring on labeled points when dense background has no edgecolors
        if not label_df.empty and default_ec == "none" and "edgecolors" not in extra_scatter:
            lbl_pos = plot_df_ord.index.get_indexer(label_df.index)
            lbl_pos = lbl_pos[lbl_pos >= 0]
            if lbl_pos.size > 0:
                ax.scatter(
                    plot_df_ord["logFC"].iloc[lbl_pos],
                    plot_df_ord["neg_log_pval"].iloc[lbl_pos],
                    s=np.maximum(sizes_ord[lbl_pos], 14.0 * _marker_scale(fontsize)),
                    facecolors="none",
                    edgecolors="#222222",
                    linewidths=0.6,
                    zorder=4,
                )

        lbl_fs = _gene_label_fontsize(label_fontsize, fontsize)
        halo = _label_path_effects(linewidth=2.2)
        texts = []
        for idx, row in label_df.iterrows():
            txt = ax.text(
                row["logFC"],
                row["neg_log_pval"],
                str(idx),
                fontsize=lbl_fs,
                fontweight="normal",
                fontstyle="italic",
                color=INK,
                path_effects=halo,
                zorder=5,
            )
            texts.append(txt)

        ax.set_xlabel(_LABEL_LOG2FC, fontsize=fontsize)
        ax.set_ylabel(_LABEL_NEGLOG10_PADJ, fontsize=fontsize)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                pad=6,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )

        if colors_for_scatter is None and cbar_label is not None:
            cbar = fig.colorbar(
                scatter,
                ax=ax,
                shrink=0.55,
                pad=0.025,
                aspect=22,
                extend=_colorbar_extend(scatter.norm, scatter.get_array()),
            )
            cbar.set_label(
                cbar_label,
                fontsize=_cbar_fs(fontsize),
                rotation=270,
                labelpad=11,
            )
            _style_colorbar(cbar, labelsize=_sub_fs(fontsize, 1.5))
        elif colors_for_scatter is not None:
            # colors_for_scatter is [GRAY (0=NS), BLUE (1=Down), RED (2=Up)]
            cat_meta = [(1, "Down"), (0, "NS"), (2, "Up")]
            cat_counts = {code: int(np.sum(color_vals_ord == code)) for code, _ in cat_meta}
            cat_handles = [
                mpl.lines.Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markersize=5.0,
                    markerfacecolor=colors_for_scatter[code],
                    markeredgecolor="none",
                    label=f"{lbl} ({cat_counts[code]})" if show_counts else lbl,
                )
                for code, lbl in cat_meta
                if code < len(colors_for_scatter)
            ]
            ax.legend(
                handles=cat_handles,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                frameon=False,
                fontsize=_sub_fs(fontsize, 1.5),
            )

        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5))

        # Last: labels are placed for the final axes size (after colorbar and legend).
        _maybe_repel_labels(
            texts,
            plot_df["logFC"].values,
            plot_df["neg_log_pval"].values,
            ax,
            label_repel=label_repel,
        )

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_data:
            return fig, ax, plot_df
        return fig, ax
