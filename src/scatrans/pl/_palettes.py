"""Color palettes, continuous colormaps, and color normalization helpers."""

from __future__ import annotations

import logging
import warnings

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

logger = logging.getLogger("scatrans.pl")

_DEFAULT_CMAP_DIVERGING = "scat_BuRd"
_DEFAULT_CMAP_SEQUENTIAL = "scat_ScienceBlue"

# ---------------------------------------------------------------------------
# Color system inspired by cnsplots (journal qualitative + custom continuous)
# https://github.com/faridrashidi/cnsplots — BSD-3-Clause; hex values reimplemented
# here without the palettable dependency so scatrans stays lightweight.
# ---------------------------------------------------------------------------
# Named accents (Ecotyper1-adjacent; good for categorical highlights)
RED = "#D6372E"
BLUE = "#5189BB"
GREEN = "#70B460"
PURPLE = "#985EA8"
ORANGE = "#F08F35"
YELLOW = "#FADD4B"
GRAY = "#A3A3A3"
TEAL = "#00A087"
INK = "#111111"

_QUALITATIVE_PALETTES: dict[str, list[str]] = {
    # Default categorical cycle (Ecotyper1-like, cnsplots default)
    "default": [
        RED,
        BLUE,
        GREEN,
        PURPLE,
        ORANGE,
        YELLOW,
        GRAY,
        "#B7D3E5",
        "#E6D8C2",
    ],
    "ecotyper1": [
        RED,
        BLUE,
        GREEN,
        PURPLE,
        ORANGE,
        YELLOW,
        GRAY,
        "#B7D3E5",
        "#E6D8C2",
    ],
    # ggsci / journal-inspired qualitative sets
    "nature": [
        "#E64B35",
        "#4DBBD5",
        "#00A087",
        "#3C5488",
        "#F39B7F",
        "#8491B4",
        "#91D1C2",
        "#DC0000",
        "#7E6148",
        "#B09C85",
    ],
    "cell": [
        "#C84C3A",
        "#2F7E8F",
        "#E1A22E",
        "#4E5A8A",
        "#5F9862",
        "#D07A6A",
        "#8B6FA8",
        "#7B8C9E",
        "#B85F7A",
        "#6B6B6B",
    ],
    "science": [
        "#3B4992",
        "#EE0000",
        "#008B45",
        "#631879",
        "#008280",
        "#BB0021",
        "#5F559B",
        "#A20056",
        "#808180",
        "#1B1919",
    ],
    "nejm": [
        "#BC3C29",
        "#0072B5",
        "#E18727",
        "#20854E",
        "#7876B1",
        "#6F99AD",
        "#FFDC91",
        "#EE4C97",
    ],
    "lancet": [
        "#00468B",
        "#ED0000",
        "#42B540",
        "#0099B4",
        "#925E9F",
        "#FDAF91",
        "#AD002A",
        "#ADB6B6",
        "#1B1919",
    ],
    "jama": [
        "#374E55",
        "#DF8F44",
        "#00A1D5",
        "#B24745",
        "#79AF97",
        "#6A6599",
        "#80796B",
    ],
    "jco": [
        "#0073C2",
        "#EFC000",
        "#868686",
        "#CD534C",
        "#7AA6DC",
        "#003C67",
        "#8F7700",
        "#3B3B3B",
        "#A73030",
        "#4A6990",
    ],
    "okabe_ito": [
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#000000",
    ],
    "tol_bright": [
        "#4477AA",
        "#EE6677",
        "#228833",
        "#CCBB44",
        "#66CCEE",
        "#AA3377",
        "#BBBBBB",
    ],
    "tol_muted": [
        "#332288",
        "#88CCEE",
        "#44AA99",
        "#117733",
        "#999933",
        "#DDCC77",
        "#CC6677",
        "#882255",
        "#AA4499",
        "#DDDDDD",
    ],
    # scATrans domain: down / ns / up (volcano categories)
    "volcano": ["#5189BB", GRAY, RED],
    "mechanism": ["#D55E00", "#0072B2", "#009E73", "#AEB4BC", "#882255", "#DCE0E5"],
    # High-capacity single-cell palettes (Scanpy vega_20_scanpy & zeileis_28,
    # plus OmicVerse-style 28-color multi-omics categorical palette)
    "scanpy_20": [
        "#1f77b4",
        "#ff7f0e",
        "#279e68",
        "#d62728",
        "#aa40fc",
        "#8c564b",
        "#e377c2",
        "#b5bd61",
        "#17becf",
        "#aec7e8",
        "#ffbb78",
        "#98df8a",
        "#ff9896",
        "#c5b0d5",
        "#c49c94",
        "#f7b6d2",
        "#dbdb8d",
        "#9edae5",
        "#ad494a",
        "#8c6d31",
    ],
    "scanpy_28": [
        "#023fa5",
        "#7d87b9",
        "#bec1d4",
        "#d6bcc0",
        "#bb7784",
        "#8e063b",
        "#4a6fe3",
        "#8595e1",
        "#b5bbe3",
        "#e6afb9",
        "#e07b91",
        "#d33f6a",
        "#11c638",
        "#8dd593",
        "#c6dec7",
        "#ead3c6",
        "#f0b98d",
        "#ef9708",
        "#0fcfc0",
        "#9cded6",
        "#d5eae7",
        "#f3e1eb",
        "#f6c4e1",
        "#f79cd4",
        "#7f7f7f",
        "#c7c7c7",
        "#1ce6ff",
        "#336600",
    ],
    "omicverse_28": [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#F0E442",
        "#3C5488",
        "#E64B35",
        "#4DBBD5",
        "#00A087",
        "#F39B7F",
        "#8491B4",
        "#91D1C2",
        "#7E6148",
        "#B09C85",
        "#882255",
        "#44AA99",
        "#332288",
        "#DDCC77",
        "#117733",
        "#999933",
        "#CC6677",
        "#AA4499",
        "#6699CC",
        "#661100",
        "#888888",
        "#1B1919",
    ],
}

# Fixed label -> color mapping for scATrans mechanism_class values (same hexes
# as the "mechanism" qualitative palette, in the canonical order emitted by
# tl.annotate_mechanism_class). Plots that group/color by mechanism_class
# (e.g. group_stat_plot, composition_barplot) use this automatically so the
# same label always gets the same color across figures, independent of which
# subset of labels is present or what order they appear in the data.
MECHANISM_CLASS_COLORS: dict[str, str] = {
    "transcription-driven": "#D55E00",  # Okabe-Ito vermilion (positive U/S contrast pole)
    "stabilization-driven": "#0072B2",  # Okabe-Ito blue (post-transcriptional up pole)
    "destabilization-driven": "#009E73",  # Okabe-Ito bluish-green (post-transcriptional down pole)
    "ambiguous": "#AEB4BC",  # neutral medium-light gray (recedes into background)
    "unclassified_down": "#882255",  # Tol wine (stays apart from blue/vermilion under CVD)
    "unknown": "#DCE0E5",  # pale gray (unexpressed / missing)
}

_CONTINUOUS_CMAP_DATA: dict[str, list[list[float]]] = {
    # Blue–white–red diverging (cnsplots BuRd_custom style)
    "scat_BuRd": [
        [0.0588, 0.3412, 0.6157],
        [0.1843, 0.4471, 0.7059],
        [0.3451, 0.5529, 0.7843],
        [0.5412, 0.6902, 0.8667],
        [0.7294, 0.8275, 0.9333],
        [0.8863, 0.9255, 0.9765],
        [1.0000, 1.0000, 1.0000],
        [0.9882, 0.9020, 0.8863],
        [0.9412, 0.7412, 0.6980],
        [0.8745, 0.5255, 0.4706],
        [0.7961, 0.3137, 0.2784],
        [0.7137, 0.1216, 0.1686],
        [0.6196, 0.0588, 0.1373],
    ],
    # Same poles with a light-gray midpoint: near-zero *points* stay visible on white
    "scat_BuGyRd": [
        [0.0588, 0.3412, 0.6157],
        [0.2510, 0.4902, 0.7373],
        [0.5000, 0.6500, 0.8100],
        [0.7000, 0.7600, 0.8300],
        [0.8400, 0.8400, 0.8400],
        [0.8700, 0.7300, 0.7000],
        [0.8500, 0.5000, 0.4400],
        [0.7600, 0.2300, 0.2200],
        [0.6196, 0.0588, 0.1373],
    ],
    # Warm cream–yellow–orange–crimson sequential (visible low-end floor on white)
    "scat_YlOrRd": [
        [0.97, 0.94, 0.86],
        [0.99, 0.87, 0.62],
        [0.99, 0.72, 0.36],
        [0.96, 0.50, 0.18],
        [0.88, 0.24, 0.12],
        [0.73, 0.06, 0.13],
        [0.48, 0.01, 0.11],
    ],
    # Yellow–green–blue sequential (enrichment-friendly, visible floor on white)
    "scat_YlGnBu": [
        [0.91, 0.95, 0.84],
        [0.74, 0.89, 0.72],
        [0.48, 0.80, 0.74],
        [0.25, 0.68, 0.77],
        [0.14, 0.52, 0.75],
        [0.14, 0.35, 0.65],
        [0.05, 0.17, 0.48],
    ],
    # AAAS / Science-style sequential navy (crisp, high-contrast on white)
    "scat_ScienceBlue": [
        [0.88, 0.91, 0.96],
        [0.70, 0.78, 0.90],
        [0.49, 0.61, 0.81],
        [0.32, 0.44, 0.69],
        [0.23, 0.29, 0.57],
        [0.14, 0.17, 0.40],
        [0.07, 0.09, 0.24],
    ],
    # AAAS / Science-style sequential crimson (for unipolar positive scores)
    "scat_ScienceRed": [
        [0.96, 0.91, 0.88],
        [0.95, 0.77, 0.69],
        [0.91, 0.57, 0.46],
        [0.84, 0.34, 0.27],
        [0.73, 0.11, 0.15],
        [0.55, 0.02, 0.11],
        [0.36, 0.00, 0.08],
    ],
}

_CMAPS_REGISTERED = False


def _register_scat_colormaps() -> None:
    """Register scatrans continuous colormaps once (safe to call repeatedly)."""
    global _CMAPS_REGISTERED
    if _CMAPS_REGISTERED:
        return
    for name, data in _CONTINUOUS_CMAP_DATA.items():
        if name not in mpl.colormaps:
            cmap = LinearSegmentedColormap.from_list(name, data, N=256)
            mpl.colormaps.register(cmap, name=name)
            # reverse alias
            rev = f"{name}_r"
            if rev not in mpl.colormaps:
                mpl.colormaps.register(cmap.reversed(), name=rev)
    _CMAPS_REGISTERED = True


def list_palettes() -> list[str]:
    """Return available qualitative palette names (plus continuous cmap names)."""
    _register_scat_colormaps()
    return sorted(_QUALITATIVE_PALETTES) + sorted(_CONTINUOUS_CMAP_DATA)


def palette(name: str = "default", n: int | None = None) -> list[str]:
    """
    Return a qualitative hex color list by name.

    Names include journal-inspired sets also used by cnsplots / ggsci:
    ``nature``, ``cell``, ``science``, ``nejm``, ``lancet``, ``jama``, ``jco``,
    ``okabe_ito``, ``tol_bright``, ``tol_muted``, ``ecotyper1`` / ``default``,
    ``volcano``, ``mechanism``.

    Parameters
    ----------
    name
        Palette key (case-insensitive; hyphens/spaces accepted).
    n
        If given, cycle or truncate to this many colors.
    """
    key = str(name).lower().strip().replace("-", "_").replace(" ", "_")
    aliases = {
        "npg": "nature",
        "ggsci_npg": "nature",
        "eco": "ecotyper1",
        "cns": "nature",
        "okabeito": "okabe_ito",
        "colorblind": "okabe_ito",
        "tol": "tol_bright",
        "vega_20": "scanpy_20",
        "vega_20_scanpy": "scanpy_20",
        "default_20": "scanpy_20",
        "zeileis_28": "scanpy_28",
        "default_28": "scanpy_28",
        "omicverse": "omicverse_28",
    }
    key = aliases.get(key, key)
    if key not in _QUALITATIVE_PALETTES:
        raise ValueError(f"Unknown palette {name!r}. Available: {sorted(_QUALITATIVE_PALETTES)}")
    colors = list(_QUALITATIVE_PALETTES[key])
    if n is None:
        return colors
    if n <= 0:
        raise ValueError("n must be positive")
    if n <= len(colors):
        return colors[:n]
    warnings.warn(
        f"palette {name!r} has {len(colors)} colors but n={n} was requested; "
        "colors will cycle and some categories will share a color.",
        UserWarning,
        stacklevel=2,
    )
    return [colors[i % len(colors)] for i in range(n)]


def _resolve_vbound(bound: float | str | None, fin: np.ndarray, default: float) -> float:
    """Resolve a numeric bound or scanpy-style percentile string (e.g. ``'p98'``)."""
    if bound is None:
        return default
    if isinstance(bound, str):
        s = bound.strip().lower()
        if s.startswith("p"):
            q = float(s[1:])
            if not (0.0 <= q <= 100.0):
                raise ValueError(f"Percentile bound must be in [0, 100]; got {bound!r}")
            return float(np.nanpercentile(fin, q))
        return float(s)
    return float(bound)


def check_colornorm(
    vmin: float | str | None = None,
    vmax: float | str | None = None,
    vcenter: float | None = None,
    values=None,
) -> Normalize | None:
    """Build a Matplotlib ``Normalize`` / ``TwoSlopeNorm`` (Scanpy & decoupler style).

    Supports numeric ``vmin``/``vmax`` as well as Scanpy-style percentile strings
    such as ``"p2"`` / ``"p98"``. When ``vcenter`` is provided, returns a
    ``TwoSlopeNorm`` centered at ``vcenter`` (expanding symmetrically if data lie
    strictly on one side of ``vcenter``, matching ``decoupler.pl``).
    """
    fin = np.asarray([], dtype=float)
    if values is not None:
        arr = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
        fin = arr[np.isfinite(arr)]

    if fin.size == 0 and vmin is None and vmax is None:
        return None

    data_min = float(fin.min()) if fin.size > 0 else 0.0
    data_max = float(fin.max()) if fin.size > 0 else 1.0
    lo = _resolve_vbound(vmin, fin, data_min) if fin.size > 0 or vmin is not None else data_min
    hi = _resolve_vbound(vmax, fin, data_max) if fin.size > 0 or vmax is not None else data_max

    if vcenter is not None:
        vc = float(vcenter)
        if lo >= vc and hi <= vc:
            return Normalize(vmin=vc - 1.0, vmax=vc + 1.0)
        if lo >= vc:
            lo = vc - max(abs(hi - vc), 1e-9)
        if hi <= vc:
            hi = vc + max(abs(vc - lo), 1e-9)
        return TwoSlopeNorm(vmin=lo, vcenter=vc, vmax=hi)

    if lo >= hi:
        return Normalize(vmin=lo - 1.0, vmax=lo + 1.0)
    return Normalize(vmin=lo, vmax=hi)


def _make_diverging_norm(
    values,
    vcenter: float = 0.0,
    vmin: float | str | None = None,
    vmax: float | str | None = None,
    robust: float | None = None,
):
    """Diverging norm centered at *vcenter* when finite values span it.

    Automatic limits are symmetric, so equal distances from the center get equal
    color strength (separate limits per side made -1 look as strong as +3).
    ``robust`` clips automatic limits at that percentile of ``|value - vcenter|``.
    """
    arr = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return None
    lo = _resolve_vbound(vmin, fin, float(fin.min()))
    hi = _resolve_vbound(vmax, fin, float(fin.max()))
    if lo < vcenter < hi:
        dist = np.abs(fin - vcenter)
        bound = float(np.percentile(dist, robust)) if robust is not None else float(dist.max())
        bound = bound or float(dist.max())
        if vmin is None:
            lo = vcenter - bound
        if vmax is None:
            hi = vcenter + bound
        return TwoSlopeNorm(vmin=lo, vcenter=vcenter, vmax=hi)
    if lo >= hi:
        return Normalize(vmin=lo - 1.0, vmax=lo + 1.0)
    return Normalize(vmin=lo, vmax=hi)


def _colorbar_extend(norm, values) -> str:
    """``extend=`` for a colorbar whose norm clips some of *values*."""
    arr = np.asarray(values, dtype=float)
    fin = arr[np.isfinite(arr)]
    if norm is None or norm.vmin is None or norm.vmax is None or not fin.size:
        return "neither"
    low, high = bool(fin.min() < norm.vmin), bool(fin.max() > norm.vmax)
    return {(True, True): "both", (True, False): "min", (False, True): "max"}.get(
        (low, high), "neither"
    )


def colors_from_uns(
    adata,
    groupby: str,
    *,
    categories=None,
    palette_name: str = "default",
) -> list[str]:
    """Return per-category colors, preferring ``adata.uns[f"{groupby}_colors"]``.

    Follows the scanpy convention so plots stay consistent with UMAP / violin /
    dotplot coloring. Missing or incomplete uns colors fall back to
    :func:`palette`.
    """
    if categories is not None:
        cats = [str(c) for c in list(categories)]
    elif groupby in getattr(adata, "obs", {}):
        ser = adata.obs[groupby]
        if isinstance(ser.dtype, pd.CategoricalDtype):
            cats = [str(c) for c in ser.cat.categories]
        else:
            cats = [str(c) for c in pd.Index(ser.dropna().unique())]
    else:
        cats = []

    uns = getattr(adata, "uns", None) or {}
    stored = uns.get(f"{groupby}_colors")
    if stored is not None and len(list(stored)) > 0:
        stored_list = [str(c) for c in list(stored)]
        if not cats:
            return stored_list
        if len(stored_list) >= len(cats):
            return stored_list[: len(cats)]
        extra = palette(palette_name, n=len(cats) - len(stored_list))
        return stored_list + list(extra)
    if not cats:
        return []
    return palette(palette_name, n=len(cats))


def get_cmap(name: str | None = None):
    """Resolve a continuous colormap (registers scatrans maps on first use)."""
    _register_scat_colormaps()
    if name is None:
        name = _DEFAULT_CMAP_DIVERGING
    return mpl.colormaps[name]
