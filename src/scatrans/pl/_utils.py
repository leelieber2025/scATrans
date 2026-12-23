"""Shared plotting validation, math, term formatting, and save/show utilities."""

from __future__ import annotations

import logging
import re
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .._utils import (
    LEGACY_VELOCITY_DELTA_COL,
    LEGACY_VELOCITY_RESIDUAL_COL,
    UNSPLICED_EXCESS_DELTA_COL,
    UNSPLICED_EXCESS_RESIDUAL_COL,
    _resolve_results_column,
)
from ._style import (
    _DEFAULT_DPI,
    _DEFAULT_SAVE_DPI,
    _LABEL_NEGLOG10_PADJ,
    _finalize_figure,
    savefig,
)

logger = logging.getLogger("scatrans.pl")

_PVALUE_COLOR_ALIASES = {
    "p.adjust",
    "adjusted p-value",
    "padj",
    "p_adj",
    "pvalue",
    "p_value",
    "p.value",
    "pval",
    "p-value",
    "fdr",
    "fdr_qval",
    "fdr q-val",
    "qvalue",
    "q_value",
    "q.val",
}

_CBAR_NEGLOG10_PADJ = _LABEL_NEGLOG10_PADJ


def _as_text_series(s: pd.Series) -> pd.Series:
    """Stringify a label column, mapping NA to "" (pandas 3 leaves NA after astype(str))."""
    return s.map(lambda v: "" if pd.isna(v) else str(v)).astype(str).str.strip()


def _is_pvalue_color_column(name) -> bool:
    """True when *name* is a p / FDR / q-value column that should be plotted as -log10."""
    if name is None:
        return False
    return str(name).strip().lower() in _PVALUE_COLOR_ALIASES


def _enrichment_color_values(raw, source_name=None):
    """Return (array, colorbar_label) for enrichment coloring.

    p-value-like columns are converted to ``-log10(p)`` so larger values (darker
    on a sequential map such as ``scat_YlGnBu``) are more significant.
    """
    vals = pd.to_numeric(raw, errors="coerce")
    if _is_pvalue_color_column(source_name):
        plotted = np.asarray(_safe_neg_log10(vals), dtype=float)
        return plotted, _CBAR_NEGLOG10_PADJ
    return np.asarray(vals, dtype=float), (str(source_name) if source_name is not None else None)


def _excess_delta_col(df: pd.DataFrame) -> str:
    return _resolve_results_column(df, UNSPLICED_EXCESS_DELTA_COL, LEGACY_VELOCITY_DELTA_COL)


def _excess_residual_col(df: pd.DataFrame) -> str:
    return _resolve_results_column(df, UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL)


def _require_columns(df, columns, func_name="plot"):
    """Raise clear error if required columns are missing from df."""
    if df is None:
        raise ValueError(f"{func_name} requires a DataFrame but got None")
    missing = [c for c in columns if c not in getattr(df, "columns", [])]
    if missing:
        avail = list(df.columns) if hasattr(df, "columns") else []
        raise ValueError(
            f"{func_name} requires columns {columns}, missing: {missing}. "
            f"Available columns: {avail}"
        )


def _placeholder_for_unplottable(
    df,
    required_cols,
    *,
    ax=None,
    figsize=(6, 4),
    dpi=150,
    message="No valid data to plot",
):
    """Return (fig, ax, created_fig) placeholder when df cannot be plotted; else None."""
    if df is None:
        if ax is None:
            fig, ax = _empty_placeholder_fig(message, figsize=figsize, dpi=dpi)
            return fig, ax, True
        return ax.figure, ax, False
    missing = [c for c in required_cols if c not in getattr(df, "columns", [])]
    if missing or (hasattr(df, "empty") and df.empty):
        if ax is None:
            fig, ax = _empty_placeholder_fig(message, figsize=figsize, dpi=dpi)
            return fig, ax, True
        return ax.figure, ax, False
    return None


def _safe_neg_log10(x, minval=1e-300):
    """Safe -log10 with clipping for zero/near-zero p-values and non-numeric safety.

    Accepts scalar, list/Series/ndarray etc. NaN and negative inputs -> NaN outputs
    (callers dropna if wanted). For scalar/0-d input returns a python float;
    otherwise returns ndarray preserving the input shape.
    """
    was_scalar = (
        np.isscalar(x)
        or (isinstance(x, (int, float, np.number)) and not hasattr(x, "__len__"))
        or (hasattr(x, "ndim") and getattr(x, "ndim", 1) == 0)
        or (hasattr(x, "shape") and getattr(x, "shape", (1,)) == ())
    )
    raw_arr = np.asarray(x)
    orig_shape = raw_arr.shape
    arr = np.asarray(pd.to_numeric(raw_arr.ravel(), errors="coerce"), dtype=float)
    # Invalid negative p-values should become NaN rather than clipping to 1e-300 (+300).
    arr = np.where(arr < 0, np.nan, arr)
    clipped = np.clip(arr, a_min=minval, a_max=None)
    res = -np.log10(clipped)

    if was_scalar:
        return float(res[0]) if res.size > 0 else np.nan
    return res.reshape(orig_shape) if orig_shape else res


def _parse_gene_ratio(x):
    """Convert GeneRatio '3/120' strings (clusterProfiler etc.) or numeric to float."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, str) and "/" in x:
        try:
            a, b = x.split("/", 1)
            return float(a) / float(b)
        except Exception:
            return np.nan
    return pd.to_numeric(x, errors="coerce")


def _clean_go_term(label: str, *, strip_go_id: bool = True, max_len: int = 58) -> str:
    """Format an enrichment term label consistently across dotplot / barplot / network."""
    import re

    text = str(label).strip()
    if strip_go_id:
        text = re.sub(r"\s*\(GO:\d+\)\s*$", "", text).strip()
    if max_len > 3 and len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


_TERM_ID_RE = re.compile(r"\s*\((?:GO:\d+|KEGG[^)]*|WP\d+|R-[A-Z]{3}-[\d.]+|[a-z]{2,4}\d{5})\)\s*$")


def _floor_permutation_p(df: pd.DataFrame) -> pd.DataFrame:
    """Replace P = 0 in permutation (GSEA) tables by the permutation resolution.

    ``-log10`` of a zero FDR was drawn as 300, which hid every other bar or color.
    Uses ``attrs["nperm"]`` when available; after a CSV round trip or concat, the
    smallest nonzero value in the column (at most 0.001) stands in for it.
    """
    if "NES" not in df.columns:
        return df
    out = df.copy()
    nperm = getattr(df, "attrs", {}).get("nperm")
    for col in out.columns:
        if not _is_pvalue_color_column(col):
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        zero = vals == 0
        if not zero.any():
            continue
        if nperm:
            floor = 1.0 / float(nperm)
        else:
            positive = vals[vals > 0]
            floor = min(1e-3, float(positive.min())) if len(positive) else 1e-3
        out[col] = vals.mask(zero, floor)
    return out


def _strip_term_id(label) -> str:
    """Drop a trailing database accession such as ``(GO:0006955)``."""
    return _TERM_ID_RE.sub("", str(label)).strip()


def _wrap_term(label, width: int = 34, max_lines: int = 2) -> str:
    """Wrap a term name over at most ``max_lines`` lines, ellipsis only as a last resort."""
    lines = textwrap.wrap(str(label), width=width, break_long_words=True)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        lines[-1] = (last if len(last) < width else last[: width - 1].rstrip()) + "…"
    return "\n".join(lines)


def _save_and_maybe_show(fig, save_path=None, dpi=None, show=True, created=True, transparent=None):
    """Internal: centralized save + conditional show to keep behavior identical across plotters.

    Display figures use modest ``dpi`` (default 150). When ``save_path`` is set, the file
    is written at least at ``_DEFAULT_SAVE_DPI`` (300) so exports stay publication-sharp
    even if the on-screen figure is lighter. Vector formats embed editable text
    (see :func:`savefig`). ``transparent=None`` uses the format-aware default
    in :func:`savefig` (opaque white PNGs, transparent PDF/SVG).
    """
    _finalize_figure(fig, created=created)
    if save_path:
        fig_dpi = int(dpi) if dpi is not None else _DEFAULT_DPI
        save_dpi = max(fig_dpi, _DEFAULT_SAVE_DPI)
        savefig(
            fig,
            save_path,
            dpi=save_dpi,
            bbox_inches="tight",
            transparent=transparent,
        )
        logger.info("Figure saved to %s (dpi=%s)", save_path, save_dpi)
    if created and show:
        plt.show()


def _empty_placeholder_fig(message="No data to plot", figsize=(6, 4), dpi=150):
    """Create a minimal placeholder figure so callers always receive (fig, ax) even on empty data.
    This improves UX and return-type stability vs returning (None, None).
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, fontsize=10)
    ax.axis("off")
    sns.despine(ax=ax, top=True, right=True, left=True, bottom=True)
    return fig, ax
