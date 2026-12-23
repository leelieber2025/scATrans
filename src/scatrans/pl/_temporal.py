"""Static comparative enrichment maps and identity-preserving alluvial plots.

Design references: enrichplot emapplot, GSEApy enrichment_map, and ggalluvial's
alluvium/lode model. Rendering uses native Matplotlib vector artists.
"""

from __future__ import annotations

import textwrap
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, PathPatch, Wedge
from matplotlib.path import Path

from ..enrich.temporal import (
    ALL_STATES,
    EnrichmentComparison,
    TemporalEnrichmentResult,
    _database_family,
    _match_term_rank,
    _normalize_p_type,
    _normalize_terms_filter,
    prepare_comparative_enrichment,
)
from ._style import (
    _LABEL_NEGLOG10,
    _maybe_repel_labels,
    _resolve_display_params,
    _style_context_if,
    _sub_fs,
)
from ._utils import _save_and_maybe_show, _strip_term_id, _wrap_term

PATTERN_COLORS = {
    "Persistent positive": "#C84343",
    "Persistent negative": "#2E6DA4",
    "Persistent enriched": "#C84343",
    "Early positive": "#E68A2E",
    "Early negative": "#D4B450",
    "Early enriched": "#E68A2E",
    "Late positive": "#1F9E89",
    "Late negative": "#56B4D3",
    "Late enriched": "#1F9E89",
    "Positive-to-negative reversal": "#7B4EA3",
    "Negative-to-positive reversal": "#C76B98",
    "Non-significant": "#B0B5BA",
    "Incomplete observation": "#D6D8DB",
}
STATE_COLORS = {
    "Positive": "#C84343",
    "Negative": "#2E6DA4",
    "Enriched": "#C84343",
    "Not significant": "#D9D9D9",
    "Missing": "#FFFFFF",
}
_DB_BORDER_PALETTE = ("#2B2D42", "#7A5230", "#4A5859", "#5B4B6B", "#6B705C")
_CONDITION_PALETTE = (
    "#3C5488",
    "#E64B35",
    "#00A087",
    "#F39B7F",
    "#8491B4",
    "#91D1C2",
    "#7E6148",
)


def _draw_sector_key(fig, order, fontsize, bbox, condition_colors=None):
    """Draw a compact diagrammatic key showing condition sector orientation."""
    key_ax = fig.add_axes(bbox)
    key_ax.set_aspect("equal")
    n_cond = len(order)
    for sector, cond in enumerate(order):
        if n_cond == 2:
            t1, t2 = (90, 270) if sector == 0 else (-90, 90)
        else:
            t1 = 90 - (sector + 1) * 360 / n_cond
            t2 = 90 - sector * 360 / n_cond
        fc = (
            condition_colors[cond]
            if condition_colors is not None and cond in condition_colors
            else ("#F2F3F5" if sector % 2 == 0 else "#E3E6EA")
        )
        key_ax.add_patch(
            Wedge(
                (0, 0),
                0.32,
                t1,
                t2,
                facecolor=fc,
                edgecolor="white" if condition_colors is not None else "#555555",
                linewidth=0.8 if condition_colors is not None else 0.65,
            )
        )
        mid = np.radians(0.5 * (t1 + t2))
        x_t, y_t = 0.44 * np.cos(mid), 0.44 * np.sin(mid)
        ha = "left" if np.cos(mid) > 0.25 else "right" if np.cos(mid) < -0.25 else "center"
        va = "bottom" if np.sin(mid) > 0.25 else "top" if np.sin(mid) < -0.25 else "center"
        key_ax.text(
            x_t,
            y_t,
            str(cond),
            ha=ha,
            va=va,
            fontsize=_sub_fs(fontsize, 1.5),
            color="#222222",
            fontweight="medium" if condition_colors is not None else "normal",
        )
    if condition_colors is not None:
        key_ax.add_patch(
            Circle((0, 0), 0.32, facecolor="none", edgecolor="#333333", linewidth=0.65)
        )
    key_ax.set_xlim(-1.45, 1.45)
    key_ax.set_ylim(-1.05, 1.05)
    key_ax.axis("off")
    return key_ax


def _bezier_point(x0, x1, y0, y1, t):
    """Evaluate cubic horizontal-tangent Bezier curve at parameter t in [0, 1]."""
    dx = (x1 - x0) * 0.45
    u = 1.0 - t
    x = u**3 * x0 + 3 * u**2 * t * (x0 + dx) + 3 * u * t**2 * (x1 - dx) + t**3 * x1
    y = (u**3 + 3 * u**2 * t) * y0 + (3 * u * t**2 + t**3) * y1
    return x, y


def _comparison(results, condition_order, fdr_cutoff, prepare_kwargs, p_type=None):
    resolved_p_type = _normalize_p_type(p_type) if p_type is not None else None
    if isinstance(results, EnrichmentComparison):
        if prepare_kwargs:
            raise ValueError(
                "Selection/preparation options must be set when preparing the comparison"
            )
        if condition_order is not None and tuple(condition_order) != results.condition_order:
            raise ValueError("condition_order conflicts with the prepared comparison")
        if fdr_cutoff is not None and fdr_cutoff != results.metadata["fdr_cutoff"]:
            raise ValueError("fdr_cutoff conflicts with the prepared comparison")
        existing_p_type = results.metadata.get("p_type", "adj")
        if resolved_p_type is not None and resolved_p_type != existing_p_type:
            raise ValueError("p_type conflicts with the prepared comparison")
        return results
    if isinstance(results, TemporalEnrichmentResult):
        base = results.comparison
        existing_p_type = base.metadata.get("p_type", "adj")
        needs_reprepare = (
            bool(prepare_kwargs)
            or (condition_order is not None and tuple(condition_order) != base.condition_order)
            or (fdr_cutoff is not None and fdr_cutoff != base.metadata["fdr_cutoff"])
            or (resolved_p_type is not None and resolved_p_type != existing_p_type)
        )
        if not needs_reprepare:
            return base
        selected_order = (
            list(base.condition_order) if condition_order is None else list(condition_order)
        )
        missing_conds = [c for c in selected_order if c not in results.enrichment_results]
        if missing_conds:
            raise ValueError(f"Unknown condition(s) in condition_order: {missing_conds}")
        subset_results = {c: results.enrichment_results[c] for c in selected_order}
        opts = {
            "condition_order": selected_order,
            "fdr_cutoff": base.metadata["fdr_cutoff"] if fdr_cutoff is None else fdr_cutoff,
            "p_type": existing_p_type if resolved_p_type is None else resolved_p_type,
            "gene_sets": base.gene_sets or None,
            "organism": base.metadata.get("organism") or results.metadata.get("organism"),
            "include_nonsignificant": base.metadata.get("include_nonsignificant", False),
            "top_n": base.metadata.get("top_n"),
            "rank_by": base.metadata.get("rank_by", "min_fdr"),
        }
        opts.update(prepare_kwargs)
        comp = prepare_comparative_enrichment(subset_results, **opts)
        if "design" in base.metadata:
            comp.metadata["design"] = deepcopy(base.metadata["design"])
        return comp
    return prepare_comparative_enrichment(
        results,
        condition_order=condition_order,
        fdr_cutoff=0.05 if fdr_cutoff is None else fdr_cutoff,
        p_type=resolved_p_type,
        **prepare_kwargs,
    )


def _deconflict_module_labels(fig, axis, annotations: list, pad_px: float = 5.0) -> None:
    """Iteratively separate overlapping module label bounding boxes in display space."""
    if len(annotations) < 2:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = axis.transData.inverted()
    for _ in range(100):
        boxes = [ann.get_window_extent(renderer) for ann in annotations]
        moved = False
        for i in range(len(annotations)):
            bi = boxes[i]
            for j in range(i + 1, len(annotations)):
                bj = boxes[j]
                ox = min(bi.x1, bj.x1) - max(bi.x0, bj.x0) + pad_px
                oy = min(bi.y1, bj.y1) - max(bi.y0, bj.y0) + pad_px
                if ox > 0.0 and oy > 0.0:
                    cix, ciy = 0.5 * (bi.x0 + bi.x1), 0.5 * (bi.y0 + bi.y1)
                    cjx, cjy = 0.5 * (bj.x0 + bj.x1), 0.5 * (bj.y0 + bj.y1)
                    # Prefer separating along the axis needing the smaller shift
                    if oy <= ox * 1.35:
                        sign = 1.0 if cjy >= ciy else -1.0
                        dx_px, dy_px = 0.0, sign * (0.55 * oy + 1.5)
                    else:
                        sign = 1.0 if cjx >= cix else -1.0
                        dx_px, dy_px = sign * (0.55 * ox + 1.5), 0.0
                    pi_disp = axis.transData.transform(annotations[i].get_position())
                    pj_disp = axis.transData.transform(annotations[j].get_position())
                    annotations[i].set_position(
                        tuple(inv.transform(pi_disp - np.array([dx_px, dy_px])))
                    )
                    annotations[j].set_position(
                        tuple(inv.transform(pj_disp + np.array([dx_px, dy_px])))
                    )
                    moved = True
        if not moved:
            break
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

    # Expand axis limits gently if any pushed-out label extends past the frame
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = axis.transData.inverted()
    xlim = list(axis.get_xlim())
    ylim = list(axis.get_ylim())
    changed = False
    for ann in annotations:
        b = ann.get_window_extent(renderer)
        p0 = inv.transform((b.x0 - 6.0, b.y0 - 6.0))
        p1 = inv.transform((b.x1 + 6.0, b.y1 + 6.0))
        if p0[0] < xlim[0]:
            xlim[0] = float(p0[0])
            changed = True
        if p1[0] > xlim[1]:
            xlim[1] = float(p1[0])
            changed = True
        if p0[1] < ylim[0]:
            ylim[0] = float(p0[1])
            changed = True
        if p1[1] > ylim[1]:
            ylim[1] = float(p1[1])
            changed = True
    if changed:
        axis.set_xlim(xlim)
        axis.set_ylim(ylim)


def _radius_to_area(fig, axis, radii) -> np.ndarray:
    """Convert node radii in data units to marker areas in points^2."""
    if hasattr(fig, "draw_without_rendering"):
        fig.draw_without_rendering()
    scale = axis.transData.transform([(0.0, 0.0), (1.0, 0.0)])
    pt_per_unit = (scale[1, 0] - scale[0, 0]) * 72.0 / fig.dpi
    return np.pi * (np.asarray(radii, dtype=float) * pt_per_unit) ** 2


def _term_priority_key(
    k: tuple[str, str],
    nodes: pd.DataFrame,
    comp: EnrichmentComparison,
    *,
    prefer_rep: bool = True,
) -> tuple:
    """Rank a pathway term by combined FDR and |NES| (with representative & strength tie-breakers)."""
    is_rep = (
        bool(nodes.loc[k, "representative"])
        if prefer_rep and "representative" in nodes.columns
        else False
    )
    fdr_vals = comp.fdr_matrix.loc[k].to_numpy(dtype=float)
    fin_fdr = fdr_vals[np.isfinite(fdr_vals)]
    min_fdr = float(fin_fdr.min()) if fin_fdr.size else 1.0
    neg_log10_fdr = float(-np.log10(np.clip(min_fdr, 1e-300, 1.0)))
    nes_vals = comp.nes_matrix.loc[k].to_numpy(dtype=float)
    fin_nes = np.abs(nes_vals[np.isfinite(nes_vals)])
    max_abs_nes = float(fin_nes.max()) if fin_nes.size else np.nan
    combined = max_abs_nes * neg_log10_fdr if np.isfinite(max_abs_nes) else neg_log10_fdr
    strength_val = (
        float(nodes.loc[k, "strength"])
        if "strength" in nodes.columns and pd.notna(nodes.loc[k, "strength"])
        else 0.0
    )
    return (
        not is_rep,
        -combined,
        min_fdr,
        -(max_abs_nes if np.isfinite(max_abs_nes) else 0.0),
        -strength_val,
        k,
    )


def _apply_top_n_visible(
    visible: list[tuple[str, str]],
    nodes: pd.DataFrame,
    comp: EnrichmentComparison,
    top_n: int | Mapping[str, int],
    *,
    level: str,
) -> list[tuple[str, str]]:
    """Cap displayed pathways on a prepared comparison while preserving module diversity."""
    if not visible:
        return visible
    if isinstance(top_n, Mapping):
        keep_set: set[tuple[str, str]] = set()
        by_db: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for k in visible:
            by_db[str(k[0])].append(k)
        for db, db_keys in by_db.items():
            cap = top_n.get(db)
            if cap is None:
                cap = top_n.get(_database_family(db))
            if cap is None or len(db_keys) <= int(cap):
                keep_set.update(db_keys)
            else:
                ranked = sorted(
                    db_keys,
                    key=lambda k: _term_priority_key(
                        k, nodes, comp, prefer_rep=(level == "module")
                    ),
                )
                keep_set.update(ranked[: int(cap)])
        return [k for k in visible if k in keep_set]

    cap_int = int(top_n)
    if len(visible) <= cap_int:
        return visible
    if level == "module" and "module_id" in nodes.columns:
        # Keep at least 1 anchor per module first (ordered by module size / priority),
        # then fill remaining budget across modules by combined FDR + |NES|.
        mod_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for k in visible:
            mod_groups[str(nodes.loc[k, "module_id"])].append(k)
        ranked_mods = {
            mid: sorted(m_keys, key=lambda k: _term_priority_key(k, nodes, comp, prefer_rep=True))
            for mid, m_keys in mod_groups.items()
        }
        mod_order = sorted(
            ranked_mods,
            key=lambda mid: (
                -len(ranked_mods[mid]),
                _term_priority_key(ranked_mods[mid][0], nodes, comp, prefer_rep=False),
            ),
        )
        chosen: set[tuple[str, str]] = set()
        for mid in mod_order:
            if len(chosen) >= cap_int:
                break
            chosen.add(ranked_mods[mid][0])
        if len(chosen) < cap_int:
            rest = [k for k in visible if k not in chosen]
            rest.sort(key=lambda k: _term_priority_key(k, nodes, comp, prefer_rep=False))
            chosen.update(rest[: cap_int - len(chosen)])
        return [k for k in visible if k in chosen]

    ranked_all = sorted(visible, key=lambda k: _term_priority_key(k, nodes, comp, prefer_rep=False))
    chosen_all = set(ranked_all[:cap_int])
    return [k for k in visible if k in chosen_all]


def _select_module_balanced_terms(
    visible: list[tuple[str, str]],
    nodes: pd.DataFrame,
    comp: EnrichmentComparison,
    max_terms_per_module: int,
    min_terms_per_module: int = 3,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Select up to ``max_terms_per_module`` terms per module using combined FDR and NES.

    Preserves every module (small modules keep all their terms; oversized modules
    keep their representative anchor plus top terms ranked by
    ``max(|NES|) * -log10(min_FDR)`` for GSEA or ``-log10(min_FDR)`` for ORA).
    """
    mod_members: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for k in visible:
        mod_members[str(nodes.loc[k, "module_id"])].append(k)
    module_total_counts = {mid: len(m_keys) for mid, m_keys in mod_members.items()}

    selected_set: set[tuple[str, str]] = set()
    has_strength = "strength" in nodes.columns
    max_mod_n = max(module_total_counts.values(), default=0)
    min_keep = min(min_terms_per_module, max_terms_per_module)
    for m_keys in mod_members.values():
        n_m = len(m_keys)
        if max_mod_n <= max_terms_per_module:
            k_target = n_m
        else:
            # Sublinear (sqrt) allocation: larger pathway families get proportionally more
            # displayed nodes up to max_terms_per_module, while small modules keep >=3 (or all).
            scaled = int(round(max_terms_per_module * np.sqrt(n_m / max_mod_n)))
            k_target = min(n_m, max(min_keep, min(max_terms_per_module, scaled)))
        if n_m <= k_target:
            selected_set.update(m_keys)
            continue

        def _rank_key(k: tuple[str, str]):
            is_rep = (
                bool(nodes.loc[k, "representative"]) if "representative" in nodes.columns else False
            )
            fdr_vals = comp.fdr_matrix.loc[k].to_numpy(dtype=float)
            fin_fdr = fdr_vals[np.isfinite(fdr_vals)]
            min_fdr = float(fin_fdr.min()) if fin_fdr.size else 1.0
            neg_log10_fdr = float(-np.log10(np.clip(min_fdr, 1e-300, 1.0)))
            nes_vals = comp.nes_matrix.loc[k].to_numpy(dtype=float)
            fin_nes = np.abs(nes_vals[np.isfinite(nes_vals)])
            max_abs_nes = float(fin_nes.max()) if fin_nes.size else np.nan
            combined = max_abs_nes * neg_log10_fdr if np.isfinite(max_abs_nes) else neg_log10_fdr
            strength_val = (
                float(nodes.loc[k, "strength"])
                if has_strength and pd.notna(nodes.loc[k, "strength"])
                else 0.0
            )
            return (
                not is_rep,
                -combined,
                min_fdr,
                -(max_abs_nes if np.isfinite(max_abs_nes) else 0.0),
                -strength_val,
                k,
            )

        ranked = sorted(m_keys, key=_rank_key)
        selected_set.update(ranked[:k_target])

    selected_visible = [k for k in visible if k in selected_set]
    return selected_visible, module_total_counts


def compare_enrichment_map(
    results,
    *,
    condition_order=None,
    terms=None,
    top_n=None,
    level="term",
    max_terms_per_module=None,
    min_terms_per_module=3,
    module_spacing=1.38,
    node_spacing=None,
    node_border_width=None,
    module_edge_cutoff=0.1,
    node_style="split",
    sector_size="equal",
    color_by=None,
    condition_colors=None,
    size_by="gene_set_size",
    similarity=None,
    gene_set_mode=None,
    min_similarity=None,
    outer_cutoff=None,
    top_k=None,
    cluster_method=None,
    module_label_by=None,
    min_cluster_size=1,
    show_modules=True,
    show_module_labels=None,
    show_module_id=False,
    module_names=None,
    distinguish_database=True,
    mask_nonsignificant=True,
    label_mode="representative",
    label_top_n=None,
    label_repel=True,
    show_isolates=True,
    cmap=None,
    vmin=None,
    vmax=None,
    node_scale=1.0,
    seed=None,
    fdr_cutoff=None,
    p_type=None,
    figsize=(12, 10),
    dpi=150,
    fontsize=9,
    title=None,
    ax=None,
    save_path=None,
    show=True,
    use_style=False,
    context=None,
    return_data=False,
    **prepare_kwargs,
):
    """Plot condition sectors on one fixed pathway network.

    Two conditions occupy left and right semicircles in condition_order. Three
    or more start at 12 o'clock and proceed clockwise. Set ``sector_size="equal"``
    (default) for equal-angle sectors or ``"proportional"`` / ``"nes"`` /
    ``"fdr"`` / ``"genes"`` to scale sector angles by ``|NES|``,
    ``-log10(FDR)``, or enriched leading-edge gene count (with single-condition
    significant pathways occupying 100% when ``mask_nonsignificant=True``).
    When ``level="module"`` or proportional sectors are used with ``color_by=None``,
    sectors default to solid per-condition hues (``color_by="condition"``) without
    a redundant continuous colorbar. Missing is hatched white; nonsignificant is
    gray when ``mask_nonsignificant=True``. Node area encodes annotated set size.

    Pass ``top_n`` (int or per-database mapping) to cap displayed pathways on
    either raw results or an already-prepared ``EnrichmentComparison``. Set
    ``level="term"`` (default) to display selected pathways, or ``level="module"``
    for a module-balanced pathway network that preserves every functional module
    while sublinearly scaling displayed terms per module between
    ``min_terms_per_module`` (default 3) and ``max_terms_per_module`` (default 10)
    ranked by combined ``|NES|`` and ``-log10(FDR)``. Layout and visual density
    can be tuned via ``module_spacing`` (default 1.38), ``node_spacing``,
    ``node_scale``, ``node_border_width``, ``condition_colors``, and
    ``label_top_n``. Use ``label_mode="module"`` to show boxed callouts with
    leader lines for multi-term modules (>=3 terms, named via GO DAG consensus
    LCA by default) and plain unboxed GO term names for 2-term pairs and
    singletons. Module labels omit internal ``M1:`` prefixes by default
    (``show_module_id=False``).

    Pass raw results plus prepare_comparative_enrichment options (gene_sets,
    top_n, organism), or a prepared EnrichmentComparison. A prepared network is
    reused unless network options are explicitly supplied. The default new
    network uses Louvain; cluster_method='none' disables clustering. Leiden and
    Louvain need optional dependencies: pip install 'scatrans[temporal]'.

    node_style='facet' shares topology, coordinates and color limits. For facets
    ax must be omitted. label_mode is all, representative, hub, or none.
    Returns (Figure, Axes), or (Figure, Axes, data) with return_data=True. data
    includes comparison, nodes, edges, modules, sectors and color limits. Input
    is unchanged.
    """
    figsize, dpi, fontsize, _ = _resolve_display_params(
        context,
        figsize=figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=None,
        default_figsize=(12, 10),
        default_fontsize=9,
    )
    if level not in {"term", "module"}:
        raise ValueError("level must be 'term' or 'module'")
    if not 0.0 <= module_edge_cutoff <= 1.0:
        raise ValueError("module_edge_cutoff must be between 0 and 1")
    if node_style not in {"split", "facet"}:
        raise ValueError("node_style must be 'split' or 'facet'")
    sector_size_raw = str(sector_size).lower().strip()
    if sector_size_raw == "equal":
        sector_size_norm = "equal"
        sector_metric_req = "equal"
    elif sector_size_raw in {"proportional", "score", "value"}:
        sector_size_norm = "proportional"
        sector_metric_req = "auto"
    elif sector_size_raw in {"nes", "abs_nes"}:
        sector_size_norm = "proportional"
        sector_metric_req = "nes"
    elif sector_size_raw in {"fdr", "neg_log10_fdr", "pval", "p", "significance", "sig"}:
        sector_size_norm = "proportional"
        sector_metric_req = "fdr"
    elif sector_size_raw in {"genes", "gene_count", "leading_edge", "count", "hits"}:
        sector_size_norm = "proportional"
        sector_metric_req = "genes"
    else:
        raise ValueError("sector_size must be 'equal', 'proportional', 'nes', 'fdr', or 'genes'")
    if (
        color_by not in {None, "NES", "neg_log10_fdr", "neg_log10_pval", "neg_log10_p", "condition"}
        or size_by != "gene_set_size"
    ):
        raise ValueError(
            "Use color_by in {None, 'NES', 'neg_log10_fdr', 'neg_log10_pval', 'condition'} "
            "and size_by='gene_set_size'"
        )
    if color_by in {"neg_log10_pval", "neg_log10_p"}:
        if p_type is None:
            p_type = "nominal"
        elif _normalize_p_type(p_type) != "nominal":
            raise ValueError("color_by='neg_log10_pval' conflicts with p_type='adj'")
        color_by = "neg_log10_fdr"
    term_filter = _normalize_terms_filter(terms)
    if label_mode == "modules":
        label_mode = "module"
    if label_mode not in {"all", "representative", "hub", "module", "none"}:
        raise ValueError("label_mode must be all, representative, hub, module, or none")
    if node_scale <= 0:
        raise ValueError("node_scale must be positive")
    if (
        isinstance(min_cluster_size, bool)
        or not isinstance(min_cluster_size, int)
        or min_cluster_size < 1
    ):
        raise ValueError("min_cluster_size must be a positive integer")
    if max_terms_per_module is not None and (
        isinstance(max_terms_per_module, bool)
        or not isinstance(max_terms_per_module, int)
        or max_terms_per_module < 1
    ):
        raise ValueError("max_terms_per_module must be a positive integer or None")
    if (
        isinstance(min_terms_per_module, bool)
        or not isinstance(min_terms_per_module, int)
        or min_terms_per_module < 1
    ):
        raise ValueError("min_terms_per_module must be a positive integer")
    if not np.isfinite(module_spacing) or float(module_spacing) <= 0:
        raise ValueError("module_spacing must be a positive finite number")
    if node_spacing is not None and (not np.isfinite(node_spacing) or float(node_spacing) <= 0):
        raise ValueError("node_spacing must be a positive finite number or None")
    if node_border_width is not None and (
        not np.isfinite(node_border_width) or float(node_border_width) < 0
    ):
        raise ValueError("node_border_width must be a nonnegative finite number or None")
    if label_top_n is not None and (
        isinstance(label_top_n, bool) or not isinstance(label_top_n, int) or label_top_n < 0
    ):
        raise ValueError("label_top_n must be a nonnegative integer")
    if top_n is not None:
        if isinstance(top_n, Mapping):
            for k_db, v_n in top_n.items():
                if isinstance(v_n, bool) or not isinstance(v_n, int) or v_n < 1:
                    raise ValueError(f"top_n[{k_db!r}] must be a positive integer")
        elif isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer, mapping, or None")
    effective_max_per_module = (
        10 if (level == "module" and max_terms_per_module is None) else max_terms_per_module
    )
    draw_module_labels = (
        (
            level == "module"
            or label_mode == "module"
            or module_names is not None
            or label_mode != "representative"
        )
        if show_module_labels is None
        else bool(show_module_labels)
    )
    use_module_callouts = level == "module" or label_mode == "module"
    if not isinstance(results, EnrichmentComparison):
        if term_filter is not None:
            prepare_kwargs["terms"] = term_filter
        if top_n is not None:
            prepare_kwargs["top_n"] = top_n
    comp = _comparison(results, condition_order, fdr_cutoff, prepare_kwargs, p_type=p_type)
    sig_label = "P-value" if comp.metadata.get("p_type", "adj") == "nominal" else "FDR"
    analysis_type = comp.metadata.get("analysis_type", "gsea")
    if color_by is None:
        if (
            node_style == "split"
            and len(comp.condition_order) >= 2
            and (level == "module" or sector_size_norm == "proportional")
        ):
            resolved_color_by = "condition"
        else:
            resolved_color_by = "neg_log10_fdr" if analysis_type == "ora" else "NES"
    else:
        resolved_color_by = color_by
    if resolved_color_by == "NES" and analysis_type == "ora":
        raise ValueError("color_by='NES' is unavailable for ORA comparisons; use 'neg_log10_fdr'")
    if sector_size_norm == "equal":
        sector_metric = "equal"
    elif sector_metric_req == "auto":
        sector_metric = (
            "fdr" if (resolved_color_by == "neg_log10_fdr" or analysis_type == "ora") else "nes"
        )
    elif sector_metric_req == "nes" and analysis_type == "ora":
        raise ValueError("sector_size='nes' is unavailable for ORA; use 'fdr' or 'genes'")
    else:
        sector_metric = sector_metric_req
    le_counts: dict[tuple[str, str, str], int] = {}
    if sector_metric == "genes" and "leading_edge_genes" in comp.term_table.columns:
        for row_le in comp.term_table.itertuples(index=False):
            le_counts[(str(row_le.database), str(row_le.term_id), str(row_le.condition))] = len(
                row_le.leading_edge_genes
            )
    resolved_cmap = (
        ("YlOrRd" if resolved_color_by == "neg_log10_fdr" else "RdBu_r") if cmap is None else cmap
    )
    overrides = {
        "similarity": similarity,
        "gene_set_mode": gene_set_mode,
        "min_similarity": min_similarity,
        "outer_cutoff": outer_cutoff,
        "top_k": top_k,
        "cluster_method": cluster_method,
        "module_label_by": module_label_by,
        "seed": seed,
        "module_names": module_names,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if comp.node_positions.empty or overrides:
        options = dict(comp.metadata.get("network_defaults", {}))
        options.update(comp.metadata.get("network", {}))
        options.update(overrides)
        if analysis_type == "ora" and not comp.gene_sets and "gene_set_mode" not in options:
            options["gene_set_mode"] = "leading_edge"
        comp = comp.with_network(**options)
    else:
        comp = deepcopy(comp)
    order = comp.condition_order
    keys = list(comp.nes_matrix.index)
    nodes = (
        comp.term_table.drop_duplicates(["database", "term_id"])
        .set_index(["database", "term_id"])
        .reindex(comp.nes_matrix.index)
    )
    nodes = nodes.drop(
        columns=[
            "condition",
            "NES",
            "FDR",
            "status",
            "missing_reason",
            "leading_edge_genes",
            "module_id",
            "module_name",
        ],
        errors="ignore",
    )
    nodes = nodes.join(comp.node_positions)
    modules = comp.module_table.set_index(["database", "term_id"])
    nodes = nodes.drop(columns=["module_id", "module_name"], errors="ignore").join(modules)
    connected = set(comp.edge_table.source) | set(comp.edge_table.target)
    visible = [k for k in keys if show_isolates or k in connected]
    if (
        min_cluster_size > 1
        and comp.metadata.get("network", {}).get("cluster_method") not in {None, "none"}
        and len(visible)
    ):
        mod_counts = nodes.loc[visible, "module_id"].value_counts()
        keep_mods = set(mod_counts[mod_counts >= min_cluster_size].index)
        visible = [k for k in visible if nodes.loc[k, "module_id"] in keep_mods]
    if term_filter is not None and isinstance(results, EnrichmentComparison):
        visible = [
            k
            for k in visible
            if _match_term_rank(k[0], k[1], nodes.loc[k, "term_name"], term_filter) is not None
        ]
    if effective_max_per_module is not None and len(visible):
        visible, module_total_counts = _select_module_balanced_terms(
            visible,
            nodes,
            comp,
            effective_max_per_module,
            min_terms_per_module=min_terms_per_module,
        )
    else:
        module_total_counts = (
            nodes.loc[visible, "module_id"].astype(str).value_counts().to_dict()
            if len(visible)
            else {}
        )
    if top_n is not None and isinstance(results, EnrichmentComparison) and len(visible):
        visible = _apply_top_n_visible(visible, nodes, comp, top_n, level=level)
    visible_set = set(visible)
    resolved_cond_colors: dict[str, str] | None = None
    if resolved_color_by == "condition":
        if isinstance(condition_colors, dict):
            resolved_cond_colors = {
                c: str(condition_colors.get(c, _CONDITION_PALETTE[i % len(_CONDITION_PALETTE)]))
                for i, c in enumerate(order)
            }
        elif isinstance(condition_colors, (list, tuple)):
            resolved_cond_colors = {
                c: str(condition_colors[i % len(condition_colors)]) for i, c in enumerate(order)
            }
        else:
            resolved_cond_colors = {
                c: _CONDITION_PALETTE[i % len(_CONDITION_PALETTE)] for i, c in enumerate(order)
            }
        if analysis_type == "ora":
            fdr_arr = comp.fdr_matrix.to_numpy(dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                s_arr = np.where(
                    np.isfinite(fdr_arr), -np.log10(np.clip(fdr_arr, 1e-300, 1.0)), np.nan
                )
        else:
            s_arr = np.abs(comp.nes_matrix.to_numpy(dtype=float))
        finite = s_arr[np.isfinite(s_arr)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = max(float(finite.max()), lo + 1e-6) if finite.size else 1.0
        color_bounds = (lo, hi)
        cbar_label = ""
    elif resolved_color_by == "NES":
        values = comp.nes_matrix.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if vmin is not None and vmax is not None:
            lo, hi = float(vmin), float(vmax)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                raise ValueError("Color bounds must define a finite increasing range")
            color_bounds = (lo, hi)
        elif (
            vmin is None
            and vmax is None
            and finite.size
            and (float(finite.min()) > 0.0 or float(finite.max()) < 0.0)
        ):
            d_lo, d_hi = float(finite.min()), float(finite.max())
            pad_c = max((d_hi - d_lo) * 0.08, 0.05)
            lo = max(0.0, d_lo - pad_c) if d_lo > 0 else d_lo - pad_c
            hi = min(0.0, d_hi + pad_c) if d_hi < 0 else d_hi + pad_c
            if cmap is None:
                resolved_cmap = "YlOrRd" if d_lo > 0 else "Blues_r"
            color_bounds = (lo, hi)
        else:
            limit = max(float(np.abs(finite).max()), 1e-6) if len(finite) else 1.0
            if vmin is not None or vmax is not None:
                limit = max(
                    abs(vmin if vmin is not None else vmax),
                    abs(vmax if vmax is not None else vmin),
                )
                if not np.isfinite(limit) or limit <= 0:
                    raise ValueError("Color bounds must define a finite positive symmetric range")
            color_bounds = (-limit, limit)
        cbar_label = "NES"
    else:
        fdr_arr = comp.fdr_matrix.to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            score_arr = np.where(
                np.isfinite(fdr_arr), -np.log10(np.clip(fdr_arr, 1e-300, 1.0)), np.nan
            )
        finite = score_arr[np.isfinite(score_arr)]
        lo = 0.0 if vmin is None else float(vmin)
        hi = (
            max(float(finite.max()), 1.0)
            if (vmax is None and len(finite))
            else (1.0 if vmax is None else float(vmax))
        )
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            raise ValueError("Color bounds must define a finite increasing range")
        color_bounds = (lo, hi)
        cbar_label = _LABEL_NEGLOG10 + (" P-value" if sig_label == "P-value" else " FDR")
    norm, color_map = Normalize(*color_bounds), plt.get_cmap(resolved_cmap)
    pos = nodes[["x", "y"]].to_numpy(dtype=float, copy=True)
    sizes = pd.to_numeric(nodes.gene_set_size, errors="coerce").to_numpy(dtype=float)
    if len(sizes) and (not np.isfinite(sizes).all() or (sizes <= 0).any()):
        raise ValueError("Positive gene_set_size is required; provide full annotated gene_sets")
    is_module_subset = (effective_max_per_module is not None or top_n is not None) and len(
        visible
    ) < len(nodes)
    if is_module_subset and len(visible):
        key_to_idx = {k: i for i, k in enumerate(nodes.index)}
        vis_idx = np.array([key_to_idx[k] for k in visible], dtype=int)
        vis_pos = pos[vis_idx].copy()
        vis_sizes = sizes[vis_idx]
        sqrt_vis = np.sqrt(vis_sizes)
        lo_sv, hi_sv = float(sqrt_vis.min()), float(sqrt_vis.max())
        size_factor = (
            np.ones_like(sqrt_vis)
            if np.isclose(lo_sv, hi_sv)
            else 0.52 + 0.48 * (sqrt_vis - lo_sv) / (hi_sv - lo_sv)
        )
        span = max(float(np.ptp(vis_pos, axis=0).max()), 1.0)
        vis_radii = (
            span
            * 0.044
            * min(1.0, np.sqrt(75 / max(len(vis_sizes), 1)))
            * size_factor
            * np.sqrt(node_scale)
        )
        from scipy.spatial import cKDTree

        # 1. Relax intra-module node overlaps first so each module's true footprint is known.
        resolved_node_spacing = 1.48 if node_spacing is None else float(node_spacing)
        vis_mods = nodes.iloc[vis_idx]["module_id"].astype(str).to_numpy()
        uniq_mods = list(dict.fromkeys(vis_mods))
        mod_local = {m_id: np.where(vis_mods == m_id)[0] for m_id in uniq_mods}
        for idxs in mod_local.values():
            if len(idxs) < 2:
                continue
            sub_p = vis_pos[idxs].copy()
            sub_r = vis_radii[idxs]
            for _ in range(80):
                moved_s = False
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        delta = sub_p[b] - sub_p[a]
                        dist = float(np.hypot(delta[0], delta[1]))
                        req_n = resolved_node_spacing * (sub_r[a] + sub_r[b])
                        if dist < req_n:
                            direction = (
                                delta / dist
                                if dist > 1e-9
                                else np.array([np.cos(a + b + 0.5), np.sin(a + b + 0.5)])
                            )
                            shift = 0.51 * (req_n - dist) * direction
                            sub_p[a] -= shift
                            sub_p[b] += shift
                            moved_s = True
                if not moved_s:
                    break
            vis_pos[idxs] = sub_p

        # 2. Separate module centroids with generous breathing room (keeping vis_radii fixed
        #    so the added whitespace between module islands is preserved).
        if len(uniq_mods) > 1:
            m_centers = np.array([vis_pos[mod_local[m_id]].mean(axis=0) for m_id in uniq_mods])
            m_radii = np.array(
                [
                    max(
                        float(
                            np.linalg.norm(vis_pos[mod_local[m_id]] - m_centers[mi], axis=1).max()
                        ),
                        float(vis_radii[mod_local[m_id]].max()) * 1.5,
                    )
                    + float(vis_radii[mod_local[m_id]].max()) * 1.9
                    for mi, m_id in enumerate(uniq_mods)
                ]
            )
            orig_centers = m_centers.copy()
            for _ in range(140):
                moved_m = False
                for a in range(len(uniq_mods)):
                    for b in range(a + 1, len(uniq_mods)):
                        delta = m_centers[b] - m_centers[a]
                        dist = float(np.hypot(delta[0], delta[1]))
                        req = float(module_spacing) * (m_radii[a] + m_radii[b])
                        if dist < req:
                            direction = (
                                delta / dist
                                if dist > 1e-9
                                else np.array([np.cos(a + b + 0.5), np.sin(a + b + 0.5)])
                            )
                            shift = 0.5 * (req - dist + 1e-4) * direction
                            m_centers[a] -= shift
                            m_centers[b] += shift
                            moved_m = True
                if not moved_m:
                    break
            for mi, m_id in enumerate(uniq_mods):
                vis_pos[mod_local[m_id]] += m_centers[mi] - orig_centers[mi]
            span = max(float(np.ptp(vis_pos, axis=0).max()), 1.0)

        for _ in range(60):
            moved = False
            nearby = sorted(cKDTree(vis_pos).query_pairs(float(vis_radii.max()) * 2.7))
            for i, j in nearby:
                delta = vis_pos[i] - vis_pos[j]
                distance = np.linalg.norm(delta)
                required = 1.35 * (vis_radii[i] + vis_radii[j])
                if distance < required:
                    direction = delta / distance if distance > 1e-12 else np.array([1.0, 0.0])
                    shift = direction * (required - distance) * 0.51
                    vis_pos[i] += shift
                    vis_pos[j] -= shift
                    moved = True
            if not moved:
                break
        pos[vis_idx] = vis_pos
        radii = np.full(len(nodes), float(vis_radii.min()), dtype=float)
        radii[vis_idx] = vis_radii
        nodes.loc[:, ["x", "y"]] = pos
        nodes["radius"] = radii
    else:
        span = max(float(np.ptp(pos, axis=0).max()), 1.0) if len(pos) else 1.0
        radii = (
            span
            * 0.035
            * min(1.0, np.sqrt(40 / max(len(sizes), 1)))
            * np.sqrt(sizes / max(float(sizes.max()), 1))
            * np.sqrt(node_scale)
            if len(sizes)
            else np.array([])
        )
        geometry = comp.metadata.get("node_geometry")
        reuse_geometry = geometry is not None and geometry["node_scale"] == node_scale
        if reuse_geometry:
            radii = np.asarray(geometry["radii"])
            span = geometry["span"]
        # Query only nearby pairs; checking all pairs repeatedly is costly at 500 terms.
        from scipy.spatial import cKDTree

        resolved_term_spacing = 1.35 if node_spacing is None else float(node_spacing)
        for _ in range(0 if (reuse_geometry and node_spacing is None) or not len(pos) else 100):
            moved = False
            nearby = sorted(cKDTree(pos).query_pairs(float(radii.max()) * 2.7))
            for i, j in nearby:
                delta = pos[i] - pos[j]
                distance = np.linalg.norm(delta)
                required = resolved_term_spacing * (radii[i] + radii[j])
                if distance < required:
                    direction = delta / distance if distance > 1e-12 else np.array([1.0, 0.0])
                    shift = direction * (required - distance) * 0.51
                    pos[i] += shift
                    pos[j] -= shift
                    moved = True
            if not moved:
                break
        nodes.loc[:, ["x", "y"]] = pos
        # Returned coordinates are the actual rendering coordinates, ready for reuse.
        comp.node_positions = nodes[["x", "y"]].copy()
        comp.metadata["node_geometry"] = {
            "node_scale": node_scale,
            "radii": radii.tolist(),
            "span": span,
        }
        nodes["radius"] = radii
    sector_rows = []
    with _style_context_if(use_style, context):
        created = node_style == "facet" or ax is None
        if node_style == "facet":
            if ax is not None:
                raise ValueError("ax is only supported for node_style='split'")
            fig, axes = plt.subplots(1, len(order), figsize=figsize, dpi=dpi, squeeze=False)
            axes = list(axes[0])
            returned_ax = np.asarray(axes)
        else:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi) if ax is None else (ax.figure, ax)
            axes, returned_ax = [ax], ax
        if created:
            if node_style == "facet":
                fig.subplots_adjust(bottom=0.16, top=0.88, wspace=0.10)
            else:
                fig.subplots_adjust(bottom=0.16, top=0.92)
        if resolved_color_by != "condition":
            scalar = plt.cm.ScalarMappable(norm=norm, cmap=color_map)
            fig.colorbar(scalar, ax=axes, shrink=0.5, pad=0.03, label=cbar_label)
        dbs = sorted(set(nodes.index.get_level_values("database")))
        styles = {
            db: (
                "--"
                if _database_family(db) == "KEGG"
                else "-"
                if _database_family(db) == "GO"
                else ":"
            )
            for db in dbs
        }
        db_colors = {
            db: (
                _DB_BORDER_PALETTE[0]
                if _database_family(db) == "GO"
                else _DB_BORDER_PALETTE[1]
                if _database_family(db) == "KEGG"
                else _DB_BORDER_PALETTE[(i + 2) % len(_DB_BORDER_PALETTE)]
            )
            for i, db in enumerate(dbs)
        }
        module_colors = {
            m: plt.get_cmap("Pastel1")(i % 9) for i, m in enumerate(sorted(set(nodes.module_id)))
        }
        for panel, axis in enumerate(axes):
            module_annotations = []
            if show_modules and comp.metadata.get("network", {}).get("cluster_method") not in {
                None,
                "none",
            }:
                # Separate real modules (>=3 displayed terms) from 2-term pairs & singletons (<=2 terms)
                raw_groups = list(nodes.loc[visible].groupby("module_id", sort=True))
                multi_groups = [item for item in raw_groups if len(item[1]) >= 3]
                small_groups = [item for item in raw_groups if len(item[1]) <= 2]
                multi_groups.sort(
                    key=lambda item: (
                        -module_total_counts.get(str(item[0]), len(item[1])),
                        str(item[0]),
                    )
                )
                small_groups.sort(
                    key=lambda item: min(
                        _term_priority_key(k, nodes, comp, prefer_rep=False) for k in item[1].index
                    )
                )
                mod_groups_list = multi_groups + small_groups
                if label_top_n is None and not use_module_callouts:
                    labeled_mod_ids = {str(mid) for mid, _ in mod_groups_list}
                elif label_top_n is None:
                    # Label top modules (>=3 terms) AND top 2-term/singleton GO terms so
                    # smaller groups are never starved out of labels.
                    max_multi = 15 if label_mode == "module" else 10
                    labeled_mod_ids = {str(mid) for mid, _ in multi_groups[:max_multi]} | {
                        str(mid) for mid, _ in small_groups[:15]
                    }
                else:
                    cap_lbl = int(label_top_n)
                    if use_module_callouts and multi_groups and small_groups and cap_lbl >= 2:
                        n_multi_lbl = min(
                            len(multi_groups),
                            max(1, cap_lbl - min(len(small_groups), max(1, cap_lbl // 3))),
                        )
                        n_small_lbl = min(len(small_groups), cap_lbl - n_multi_lbl)
                        labeled_mod_ids = {str(mid) for mid, _ in multi_groups[:n_multi_lbl]} | {
                            str(mid) for mid, _ in small_groups[:n_small_lbl]
                        }
                    else:
                        labeled_mod_ids = {str(mid) for mid, _ in mod_groups_list[:cap_lbl]}
                max_mod_total = max(
                    (module_total_counts.get(str(mid), len(g)) for mid, g in mod_groups_list),
                    default=1,
                )
                all_mod_centers = np.array(
                    [g[["x", "y"]].to_numpy(dtype=float).mean(axis=0) for _, g in mod_groups_list]
                )
                global_center = (
                    all_mod_centers.mean(axis=0) if len(all_mod_centers) else np.zeros(2)
                )
                for m_rank, (module_id, group) in enumerate(mod_groups_list):
                    coords = group[["x", "y"]].to_numpy(dtype=float)
                    n_shown = len(group)
                    n_total = module_total_counts.get(str(module_id), n_shown)
                    is_trimmed = n_total > n_shown
                    size_ratio = np.sqrt(n_total / max(max_mod_total, 1))
                    pad = max(float(group.radius.max()) * 1.80, span * 0.020)
                    if len(coords) >= 2:
                        centered = coords - coords.mean(axis=0)
                        if np.linalg.norm(centered, axis=1).max() > 1e-12:
                            _, _, vh = np.linalg.svd(centered, full_matrices=False)
                            u1 = vh[0]
                        else:
                            u1 = np.array([1.0, 0.0])
                        u2 = np.array([-u1[1], u1[0]])
                        p1 = coords @ u1
                        p2 = coords @ u2
                        c1 = 0.5 * (float(p1.min()) + float(p1.max()))
                        c2 = 0.5 * (float(p2.min()) + float(p2.max()))
                        center = c1 * u1 + c2 * u2
                        a0 = 0.5 * (float(p1.max()) - float(p1.min())) + pad
                        b0 = 0.5 * (float(p2.max()) - float(p2.min())) + pad
                        rho = np.hypot((p1 - c1) / max(a0, 1e-9), (p2 - c2) / max(b0, 1e-9))
                        scale = max(1.0, float(rho.max()) * 1.05)
                        width = 2.0 * a0 * scale
                        height = 2.0 * b0 * scale
                        angle = float(np.degrees(np.arctan2(u1[1], u1[0])))
                        base_mc = np.array(to_rgb(module_colors[module_id]), dtype=float)
                        dark_edge = tuple(np.clip(base_mc * 0.68, 0.0, 1.0))
                        hull_alpha = (0.20 + 0.14 * size_ratio) if level == "module" else 0.28
                        hull_lw = (0.55 + 1.10 * size_ratio) if level == "module" else 0.6
                        patch = Ellipse(center, width=width, height=height, angle=angle)
                        patch.set(
                            facecolor=module_colors[module_id],
                            edgecolor=dark_edge if is_trimmed else module_colors[module_id],
                            linewidth=hull_lw,
                            alpha=hull_alpha,
                            zorder=0,
                        )
                        axis.add_patch(patch)
                        mod_rad = 0.5 * max(width, height)
                    else:
                        center = coords[0]
                        mod_rad = pad
                    if draw_module_labels and str(module_id) in labeled_mod_ids:
                        lca_raw = (
                            str(group["lca_name"].iloc[0]).strip()
                            if "lca_name" in group.columns and pd.notna(group["lca_name"].iloc[0])
                            else ""
                        )
                        kw_raw = (
                            str(group["keywords"].iloc[0]).strip()
                            if "keywords" in group.columns and pd.notna(group["keywords"].iloc[0])
                            else ""
                        )
                        # Singletons and 2-term pairs are labeled directly with their GO term name
                        use_go_term_label = len(coords) <= 2
                        rep_rows = (
                            group[group["representative"]]
                            if "representative" in group.columns
                            else group.iloc[:1]
                        )
                        rep_term_txt = str(
                            rep_rows["term_name"].iloc[0]
                            if not rep_rows.empty
                            else group["term_name"].iloc[0]
                        ).strip()
                        if use_go_term_label:
                            mod_name_txt = rep_term_txt
                        elif use_module_callouts and not module_names:
                            if module_label_by == "keywords" and kw_raw:
                                mod_name_txt = " · ".join(kw_raw.split(" · ")[:2])
                            elif lca_raw and module_label_by in {None, "lca", "go_lca", "ancestor"}:
                                mod_name_txt = lca_raw
                            elif kw_raw:
                                mod_name_txt = " · ".join(kw_raw.split(" · ")[:2])
                            else:
                                mod_name_txt = (
                                    str(group.module_name.iloc[0]).strip() or rep_term_txt
                                )
                        else:
                            mod_name_txt = str(group.module_name.iloc[0]).strip() or rep_term_txt
                        prefix = (
                            f"{module_id}: " if (show_module_id and not use_go_term_label) else ""
                        )
                        if use_module_callouts:
                            title_line = textwrap.fill(
                                f"{prefix}{mod_name_txt}",
                                width=22,
                                break_long_words=False,
                            )
                            if use_go_term_label:
                                label_str = title_line
                            else:
                                count_line = (
                                    f"{n_total} pathways (top {n_shown})"
                                    if n_shown < n_total
                                    else f"{n_total} pathways"
                                )
                                label_str = f"{title_line}\n{count_line}"
                        else:
                            count_sfx = (
                                (
                                    f" ({n_shown}/{n_total})"
                                    if n_shown < n_total
                                    else f" (n={n_total})"
                                )
                                if effective_max_per_module is not None
                                else ""
                            )
                            label_str = textwrap.fill(
                                f"{prefix}{mod_name_txt}{count_sfx}",
                                width=20,
                                break_long_words=False,
                            )
                        if use_module_callouts:
                            if use_go_term_label:
                                # Plain GO term label: no box, no leader line — visually distinct from modules
                                ann = axis.annotate(
                                    label_str,
                                    xy=(float(center[0]), float(center[1])),
                                    xytext=(
                                        float(center[0]),
                                        float(coords[:, 1].max())
                                        + float(group.radius.max()) * 1.35,
                                    ),
                                    fontsize=_sub_fs(fontsize, 1.7),
                                    ha="center",
                                    va="bottom",
                                    color="#374151",
                                    fontweight="normal",
                                    zorder=6,
                                )
                                module_annotations.append(ann)
                            else:
                                # Module summary callout: rounded box + crisp leader line
                                dists_m = np.linalg.norm(all_mod_centers - center, axis=1)
                                local_mask = dists_m <= max(span * 0.35, mod_rad * 4.5)
                                ref_center = (
                                    all_mod_centers[local_mask].mean(axis=0)
                                    if local_mask.sum() >= 3
                                    else global_center
                                )
                                out_vec = center - ref_center
                                out_norm = float(np.linalg.norm(out_vec))
                                if out_norm > 1e-6:
                                    out_dir = out_vec / out_norm
                                else:
                                    ang = m_rank * 2.399963229728653
                                    out_dir = np.array([np.cos(ang), np.sin(ang)])
                                init_xy = center + out_dir * (
                                    mod_rad + max(pad * 1.4, span * 0.045)
                                )
                                ann = axis.annotate(
                                    label_str,
                                    xy=(float(center[0]), float(center[1])),
                                    xytext=(float(init_xy[0]), float(init_xy[1])),
                                    fontsize=_sub_fs(fontsize, 1.4),
                                    ha="center",
                                    va="center",
                                    color="#111827",
                                    fontweight="medium",
                                    bbox={
                                        "boxstyle": "round,pad=0.22",
                                        "facecolor": "white",
                                        "edgecolor": "#D1D5DB",
                                        "linewidth": 0.55,
                                        "alpha": 0.92,
                                    },
                                    arrowprops={
                                        "arrowstyle": "-",
                                        "color": "#6B7280",
                                        "lw": 0.65,
                                        "alpha": 0.80,
                                        "shrinkA": 2,
                                        "shrinkB": 4,
                                    },
                                    zorder=7,
                                )
                                module_annotations.append(ann)
                        else:
                            axis.text(
                                float(center[0]),
                                float(coords[:, 1].max()) + pad * 0.85,
                                label_str,
                                fontsize=_sub_fs(fontsize, 1)
                                if node_style == "facet"
                                else fontsize,
                                ha="center",
                                va="bottom",
                                color="#444444",
                                fontweight="medium",
                                zorder=4,
                            )
            for edge in comp.edge_table.itertuples():
                if edge.source not in visible_set or edge.target not in visible_set:
                    continue
                a, b = nodes.loc[edge.source], nodes.loc[edge.target]
                axis.plot(
                    [a.x, b.x],
                    [a.y, b.y],
                    color="#999999",
                    alpha=0.4,
                    lw=0.3 + 2 * edge.similarity,
                    zorder=1,
                )
            for key in visible:
                node = nodes.loc[key]
                conditions = [order[panel]] if node_style == "facet" else order
                if len(conditions) == 1:
                    angles = [(0.0, 360.0)]
                elif sector_size_norm == "proportional":
                    raw_weights = []
                    for condition in conditions:
                        st = comp.status_matrix.loc[key, condition]
                        if st == "Missing" or (mask_nonsignificant and st == "Not significant"):
                            raw_weights.append(0.0)
                        elif sector_metric == "genes":
                            raw_weights.append(
                                float(le_counts.get((str(key[0]), str(key[1]), str(condition)), 0))
                            )
                        elif sector_metric == "nes":
                            v = comp.nes_matrix.loc[key, condition]
                            raw_weights.append(abs(float(v)) if pd.notna(v) else 0.0)
                        else:
                            fv = comp.fdr_matrix.loc[key, condition]
                            raw_weights.append(
                                -np.log10(max(float(fv), 1e-300)) if pd.notna(fv) else 0.0
                            )
                    total_w = sum(raw_weights)
                    fracs = (
                        [w / total_w for w in raw_weights]
                        if total_w > 0
                        else [1.0 / len(conditions)] * len(conditions)
                    )
                    if len(conditions) == 2:
                        half0 = 180.0 * fracs[0]
                        angles = [
                            (180.0 - half0, 180.0 + half0),
                            (180.0 + half0, 540.0 - half0),
                        ]
                    else:
                        angles = []
                        cursor_deg = 90.0
                        for frac in fracs:
                            nxt = cursor_deg - 360.0 * frac
                            angles.append((nxt, cursor_deg))
                            cursor_deg = nxt
                elif len(conditions) == 2:
                    angles = [(90.0, 270.0), (-90.0, 90.0)]
                else:
                    angles = [
                        (
                            90.0 - (s_i + 1) * 360.0 / len(conditions),
                            90.0 - s_i * 360.0 / len(conditions),
                        )
                        for s_i in range(len(conditions))
                    ]
                for sector, condition in enumerate(conditions):
                    theta1, theta2 = angles[sector]
                    status = comp.status_matrix.loc[key, condition]
                    nes = comp.nes_matrix.loc[key, condition]
                    fdr_val = comp.fdr_matrix.loc[key, condition]
                    metric_val = (
                        nes
                        if resolved_color_by == "NES"
                        else (
                            -np.log10(max(float(fdr_val), 1e-300)) if pd.notna(fdr_val) else np.nan
                        )
                    )
                    if status == "Missing":
                        color = "white"
                    elif mask_nonsignificant and status == "Not significant":
                        color = "#DDDDDD"
                    elif resolved_color_by == "condition" and resolved_cond_colors is not None:
                        color = to_rgb(resolved_cond_colors[condition])
                    else:
                        color = color_map(norm(metric_val))
                    hatch = "///" if status == "Missing" else None
                    if theta2 - theta1 > 1e-6:
                        patch = Wedge(
                            (node.x, node.y),
                            node.radius,
                            theta1,
                            theta2,
                            facecolor=color,
                            edgecolor="#888888" if status == "Missing" else "white",
                            linewidth=0.35
                            if status == "Missing"
                            else (0.70 if level == "module" else 0.45),
                            hatch=hatch,
                            zorder=3,
                        )
                        axis.add_patch(patch)
                        face_rgba = patch.get_facecolor()
                    else:
                        face_rgba = (1.0, 1.0, 1.0, 0.0)
                    sector_rows.append(
                        (
                            *key,
                            condition,
                            status,
                            nes,
                            fdr_val,
                            theta1,
                            theta2,
                            face_rgba,
                        )
                    )
                border_lw = (
                    float(node_border_width)
                    if node_border_width is not None
                    else (0.55 if (level == "module" or len(visible) > 45) else 0.95)
                )
                axis.add_patch(
                    Circle(
                        (node.x, node.y),
                        node.radius,
                        facecolor="none",
                        edgecolor=db_colors[key[0]] if distinguish_database else "#444444",
                        linestyle=styles[key[0]] if distinguish_database else "-",
                        lw=border_lw,
                        zorder=4,
                    )
                )
            label_nodes = nodes.loc[visible]
            if label_mode == "representative":
                if level == "module" and draw_module_labels:
                    # Module labels already annotate each functional module cleanly;
                    # avoid stacking duplicate representative term labels on top.
                    label_nodes = label_nodes.iloc[:0]
                else:
                    label_nodes = label_nodes[label_nodes.representative]
            elif label_mode == "hub":
                label_nodes = label_nodes.sort_values(
                    "strength", ascending=False, kind="stable"
                ).head(label_top_n if label_top_n is not None else 10)
            elif label_mode == "module":
                # If clustering is disabled or show_modules=False, fall back to labeling top GO terms
                if not show_modules or comp.metadata.get("network", {}).get("cluster_method") in {
                    None,
                    "none",
                }:
                    ranked_v = sorted(
                        visible, key=lambda k: _term_priority_key(k, nodes, comp, prefer_rep=False)
                    )
                    keep_v = ranked_v[: (20 if label_top_n is None else int(label_top_n))]
                    label_nodes = label_nodes.loc[keep_v]
                else:
                    label_nodes = label_nodes.iloc[:0]
            elif label_mode == "none":
                label_nodes = label_nodes.iloc[:0]
            if label_top_n is not None:
                label_nodes = label_nodes.head(label_top_n)
            wrap_width = 18 if node_style == "facet" else 24
            label_fs = _sub_fs(fontsize, 1.5) if node_style == "facet" else fontsize
            texts = [
                axis.text(
                    row.x,
                    row.y + row.radius * 1.35,
                    _wrap_term(
                        _strip_term_id(row.term_name) or str(row.term_name),
                        width=wrap_width,
                        max_lines=3,
                    ),
                    fontsize=label_fs,
                    ha="center",
                    va="bottom",
                    color="#1F2328",
                    zorder=5,
                )
                for row in label_nodes.itertuples()
            ]
            visible_pos = (
                nodes.loc[visible, ["x", "y"]].to_numpy(dtype=float)
                if visible
                else np.empty((0, 2), dtype=float)
            )
            if len(visible_pos):
                visible_span = max(
                    float(np.ptp(visible_pos, axis=0).max()),
                    float(nodes.loc[visible, "radius"].max()) * 4,
                    1.0,
                )
                axis.set_xlim(
                    visible_pos[:, 0].min() - visible_span * 0.15,
                    visible_pos[:, 0].max() + visible_span * 0.15,
                )
                axis.set_ylim(
                    visible_pos[:, 1].min() - visible_span * 0.15,
                    visible_pos[:, 1].max() + visible_span * 0.2,
                )
            else:
                empty_msg = (
                    "No connected pathways to display"
                    if len(pos) and not show_isolates
                    else "No selected pathways to display"
                )
                axis.text(
                    0.5,
                    0.5,
                    empty_msg,
                    transform=axis.transAxes,
                    ha="center",
                )
            axis.set_aspect("equal")
            # Avoid the full node disks, not only their centers: long labels
            # otherwise cover the colored sectors even after text repulsion.
            avoid = [visible_pos] if len(visible_pos) else []
            angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            for row in nodes.loc[visible].itertuples():
                for fraction in (0.5, 1.15):
                    avoid.append(
                        np.column_stack(
                            (
                                row.x + row.radius * fraction * np.cos(angles),
                                row.y + row.radius * fraction * np.sin(angles),
                            )
                        )
                    )
            avoid_points = np.concatenate(avoid) if avoid else np.empty((0, 2))
            _maybe_repel_labels(
                texts,
                avoid_points[:, 0],
                avoid_points[:, 1],
                axis,
                label_repel=label_repel,
                # Automatic label choice: drop what cannot fit; an explicit
                # label_top_n is honored in full.
                marker_areas=(_radius_to_area(fig, axis, label_nodes["radius"]) if texts else None),
                drop_overlaps=label_top_n is None,
            )
            if module_annotations and label_repel:
                _deconflict_module_labels(fig, axis, module_annotations)
            axis.axis("off")
            default_map_title = (
                (
                    f"Module-Balanced Enrichment Map ({order[0]} vs {order[1]})"
                    if len(order) == 2
                    else "Module-Balanced Enrichment Map"
                )
                if level == "module"
                else "Comparative enrichment map"
            )
            axis.set_title(
                str(order[panel]) if node_style == "facet" else (title or default_map_title),
                fontsize=fontsize + 1,
            )
        legend = (
            [plt.Rectangle((0, 0), 1, 1, fc="#DDDDDD", label="Not significant")]
            if mask_nonsignificant
            else []
        )
        legend += [
            plt.Rectangle((0, 0), 1, 1, fc="white", ec="#999999", hatch="///", label="Missing")
        ]
        if distinguish_database:
            legend += [
                Line2D([], [], color=db_colors[d], linestyle=styles[d], label=d) for d in dbs
            ]
        if len(sizes):
            for size in sorted({int(sizes.min()), int(sizes.max())}):
                legend.append(
                    Line2D(
                        [],
                        [],
                        marker="o",
                        linestyle="",
                        color="#777777",
                        markerfacecolor="none",
                        markersize=12 * np.sqrt(size / sizes.max()),
                        label=f"{size} genes",
                    )
                )
        if created and node_style == "facet":
            fig.legend(
                handles=legend,
                loc="lower center",
                bbox_to_anchor=(0.46, 0.03),
                fontsize=fontsize - 1,
                frameon=False,
                ncol=min(6, max(1, len(legend))),
            )
        elif created:
            fig.legend(
                handles=legend,
                loc="lower left",
                bbox_to_anchor=(0.06, 0.045),
                fontsize=fontsize - 1,
                frameon=False,
                handletextpad=0.9,
                ncol=min(3, max(1, len(legend))),
            )
            if len(order) >= 2:
                _draw_sector_key(
                    fig,
                    order,
                    fontsize,
                    [0.73, 0.025, 0.17, 0.095],
                    condition_colors=resolved_cond_colors,
                )
        else:
            axes[0].legend(
                handles=legend,
                loc="upper left",
                bbox_to_anchor=(0, 0),
                fontsize=fontsize - 1,
                frameon=False,
                ncol=min(4, max(1, len(legend))),
            )
        if node_style == "split":
            if len(order) == 1:
                caption = f"Condition: {order[0]}"
            else:
                text = "Left → right: " if len(order) == 2 else "Clockwise from top: "
                if sector_size_norm == "proportional":
                    if sector_metric == "genes":
                        metric_txt = "enriched gene count"
                    elif sector_metric == "fdr":
                        metric_txt = f"-log10({sig_label})"
                    else:
                        metric_txt = "|NES|"
                    prop_note = f" · Sector angle proportional to {metric_txt}"
                else:
                    prop_note = ""
                mod_cap_note = (
                    f" · ≤{effective_max_per_module} terms/module ({f'{sig_label} + |NES|' if analysis_type != 'ora' else sig_label})"
                    if effective_max_per_module is not None
                    else ""
                )
                caption = text + " | ".join(map(str, order)) + prop_note + mod_cap_note
            if created:
                fig.text(
                    0.06,
                    0.015,
                    caption,
                    ha="left",
                    fontsize=fontsize - 1,
                    color="#444444",
                )
            else:
                axes[0].text(
                    0.5,
                    -0.14,
                    caption,
                    transform=axes[0].transAxes,
                    ha="center",
                    fontsize=fontsize,
                )
        if comp.metadata.get("design", {}).get("replicate_type") == "pseudo":
            if created:
                fig.text(
                    0.5,
                    0.015 if node_style == "facet" else 0.145,
                    "Exploratory: random cell pseudo-replicates",
                    ha="center",
                    fontsize=fontsize - 1,
                    color="#555555",
                )
            else:
                axes[0].text(
                    0.5,
                    -0.19,
                    "Exploratory: random cell pseudo-replicates",
                    transform=axes[0].transAxes,
                    ha="center",
                    fontsize=fontsize - 1,
                )
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)
    module_summary_rows = []
    if len(visible):
        for mid, grp in nodes.loc[visible].groupby("module_id", sort=True):
            n_shown = len(grp)
            n_total = module_total_counts.get(str(mid), n_shown)
            kw_val = str(grp["keywords"].iloc[0]) if "keywords" in grp.columns else ""
            module_summary_rows.append(
                (str(mid), str(grp["module_name"].iloc[0]), int(n_total), int(n_shown), kw_val)
            )
    data = {
        "comparison": comp,
        "nodes": nodes,
        "edges": comp.edge_table.copy(),
        "modules": pd.DataFrame(
            module_summary_rows,
            columns=["module_id", "module_name", "n_terms_total", "n_terms_shown", "keywords"],
        ),
        "sectors": pd.DataFrame(
            sector_rows,
            columns=[
                "database",
                "term_id",
                "condition",
                "status",
                "NES",
                "FDR",
                "theta1",
                "theta2",
                "color",
            ],
        ),
        "color_limits": color_bounds,
        "displayed_terms": visible,
    }
    return (fig, returned_ax, data) if return_data else (fig, returned_ax)


def enrich_sankey_plot(
    results,
    *,
    condition_order=None,
    terms=None,
    mode="status",
    direction="all",
    max_pathways=15,
    show_database=False,
    max_label_len=42,
    fdr_cutoff=None,
    p_type=None,
    weight_by=None,
    color_by="transition",
    show_counts=True,
    show_percentages=False,
    show_ribbon_counts=False,
    include_nonsignificant=None,
    show_missing=True,
    module_table=None,
    figsize=(10, 6),
    dpi=150,
    fontsize=10,
    title=None,
    ax=None,
    save_path=None,
    show=True,
    use_style=False,
    context=None,
    return_data=False,
    **prepare_kwargs,
):
    """Plot pathway status trajectories as count-weighted or named-pathway alluvial ribbons.

    Parameters
    ----------
    mode : {"status", "pathway"}, default "status"
        - ``"status"``: stacks complete trajectories as count-weighted cohorts across
          every condition axis.
        - ``"pathway"``: renders each individual pathway / GO term as a distinct
          labeled ribbon (named on the left margin, separated by crisp white hairlines)
          so you can trace specific pathways across timepoints.
    direction : {"all", "up", "down", "changed"}, default "all"
        Filter pathways before plotting (aliases ``"positive"``, ``"negative"``,
        ``"dynamic"`` are also accepted):
        - ``"all"``: keep all retained pathways.
        - ``"up"``: pathways that are ``Positive`` in at least one condition.
        - ``"down"``: pathways that are ``Negative`` in at least one condition.
        - ``"changed"``: pathways whose enrichment status changes across conditions.
    max_pathways : int or None, default 15
        Maximum number of individual pathways to draw when ``mode="pathway"``
        (ranked by minimum FDR order). Pass ``None`` to show all.
    show_database : bool, default False
        When ``mode="pathway"``, prefix pathway labels with ``[database]``.
    max_label_len : int, default 42
        Maximum character length for pathway labels in ``mode="pathway"``.

    Returns (Figure, Axes), or (Figure, Axes, data) with ``return_data=True``.
    """
    figsize, dpi, fontsize, _ = _resolve_display_params(
        context,
        figsize=figsize,
        dpi=dpi,
        fontsize=fontsize,
        label_fontsize=None,
        default_figsize=(10, 6),
    )
    if mode not in {"status", "pathway"} or module_table is not None:
        raise NotImplementedError(
            "Only mode='status' and mode='pathway' are implemented; module/cell-type modes are reserved"
        )
    direction_norm = str(direction).lower()
    direction_aliases = {
        "all": "all",
        "up": "up",
        "positive": "up",
        "down": "down",
        "negative": "down",
        "changed": "changed",
        "dynamic": "changed",
    }
    if direction_norm not in direction_aliases:
        raise ValueError("direction must be 'all', 'up', 'down', or 'changed'")
    direction_norm = direction_aliases[direction_norm]
    if max_pathways is not None and (
        isinstance(max_pathways, bool) or not isinstance(max_pathways, int) or max_pathways < 1
    ):
        raise ValueError("max_pathways must be a positive integer or None")
    resolved_weight = (
        ("score" if mode == "pathway" else "count") if weight_by is None else str(weight_by).lower()
    )
    weight_aliases = {
        "count": "count",
        "score": "score",
        "nes": "nes",
        "abs_nes": "nes",
        "fdr": "fdr",
        "neg_log10_fdr": "fdr",
        "pval": "fdr",
        "p_val": "fdr",
        "pvalue": "fdr",
        "neg_log10_pval": "fdr",
        "gene_set_size": "gene_set_size",
        "size": "gene_set_size",
    }
    if resolved_weight not in weight_aliases or color_by != "transition":
        raise ValueError(
            "Use weight_by in {None, 'count', 'score', 'nes', 'fdr', 'pval', 'gene_set_size'} "
            "and color_by='transition'"
        )
    if resolved_weight in {"pval", "p_val", "pvalue", "neg_log10_pval"}:
        if p_type is None:
            p_type = "nominal"
        elif _normalize_p_type(p_type) != "nominal":
            raise ValueError(f"weight_by={weight_by!r} conflicts with p_type='adj'")
    resolved_weight = weight_aliases[resolved_weight]
    if isinstance(results, EnrichmentComparison):
        if (
            include_nonsignificant is not None
            and include_nonsignificant != results.metadata["include_nonsignificant"]
        ):
            raise ValueError("include_nonsignificant conflicts with prepared selection")
    elif isinstance(results, TemporalEnrichmentResult):
        if (
            include_nonsignificant is not None
            and include_nonsignificant != results.comparison.metadata["include_nonsignificant"]
        ):
            prepare_kwargs["include_nonsignificant"] = bool(include_nonsignificant)
        if terms is not None:
            prepare_kwargs["terms"] = terms
    else:
        prepare_kwargs["include_nonsignificant"] = bool(include_nonsignificant)
        if terms is not None:
            prepare_kwargs["terms"] = terms
    term_filter = _normalize_terms_filter(terms)
    comp = _comparison(results, condition_order, fdr_cutoff, prepare_kwargs, p_type=p_type)
    if len(comp.condition_order) < 2:
        raise ValueError("enrich_sankey_plot requires at least two conditions")
    sig_label = "P-value" if comp.metadata.get("p_type", "adj") == "nominal" else "FDR"
    trajectories = comp.transition_table.copy(deep=True)
    term_names = (
        comp.term_table.drop_duplicates(["database", "term_id"])
        .set_index(["database", "term_id"])["term_name"]
        .to_dict()
        if not comp.term_table.empty
        else {}
    )
    if term_filter is not None and len(trajectories):
        ranks = [
            _match_term_rank(
                row.database,
                row.term_id,
                term_names.get((row.database, row.term_id), row.term_id),
                term_filter,
            )
            for row in trajectories.itertuples()
        ]
        trajectories = trajectories.assign(_term_rank=ranks)
        trajectories = (
            trajectories.loc[trajectories._term_rank.notna()]
            .sort_values("_term_rank", kind="stable")
            .drop(columns="_term_rank")
            .copy()
        )
    excluded = 0
    if not show_missing:
        keep = trajectories.trajectory.map(lambda x: "Missing" not in x)
        excluded = int((~keep).sum())
        trajectories = trajectories[keep].copy()
    if direction_norm == "up":
        trajectories = trajectories[
            trajectories.trajectory.map(lambda tr: "Positive" in tr or "Enriched" in tr)
        ].copy()
    elif direction_norm == "down":
        trajectories = trajectories[trajectories.trajectory.map(lambda tr: "Negative" in tr)].copy()
    elif direction_norm == "changed":
        trajectories = trajectories[trajectories.trajectory.map(lambda tr: len(set(tr)) > 1)].copy()
    n_before_cap = len(trajectories)
    truncated = 0
    if (
        mode == "pathway"
        and term_filter is None
        and max_pathways is not None
        and len(trajectories) > max_pathways
    ):
        truncated = len(trajectories) - max_pathways
        trajectories = trajectories.iloc[:max_pathways].copy()
    members = defaultdict(list)
    for row in trajectories.itertuples():
        members[row.trajectory].append((row.database, row.term_id))
    analysis_type = comp.metadata.get("analysis_type", "gsea")
    effective_weight = (
        ("fdr" if analysis_type == "ora" else "nes")
        if resolved_weight == "score"
        else resolved_weight
    )
    if effective_weight == "nes" and analysis_type == "ora":
        raise ValueError(
            "weight_by='nes' is unavailable for ORA comparisons; use 'fdr', 'gene_set_size', or 'count'"
        )
    term_sizes = (
        comp.term_table.drop_duplicates(["database", "term_id"])
        .set_index(["database", "term_id"])["gene_set_size"]
        .to_dict()
        if not comp.term_table.empty and "gene_set_size" in comp.term_table
        else {}
    )
    pathway_weights = {}
    for row in trajectories.itertuples():
        key = (row.database, row.term_id)
        if effective_weight == "count":
            w = 1.0
        elif effective_weight == "nes":
            vals = comp.nes_matrix.loc[key].to_numpy(dtype=float)
            finite = np.abs(vals[np.isfinite(vals)])
            w = float(finite.max()) if len(finite) else 1.0
        elif effective_weight == "fdr":
            vals = comp.fdr_matrix.loc[key].to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            w = float((-np.log10(np.clip(finite, 1e-300, 1.0))).max()) if len(finite) else 1.0
        else:
            raw_sz = term_sizes.get(key, np.nan)
            w = float(raw_sz) if pd.notna(raw_sz) and float(raw_sz) > 0 else 1.0
        pathway_weights[key] = max(w, 0.25)
    # Sort pathways within each trajectory by weight descending so stronger pathways sit cleanly on top.
    if effective_weight != "count":
        for tr in members:
            members[tr].sort(key=lambda k: (-pathway_weights[k], k))
    state_rank = {s: i for i, s in enumerate(ALL_STATES)}
    cohorts = sorted(members, key=lambda tr: tuple(state_rank[s] for s in tr))
    n, order = len(trajectories), comp.condition_order
    total_flow = sum(pathway_weights[k] for tr in cohorts for k in members[tr])
    gap = max(total_flow * 0.06, 0.6 if mode == "pathway" else 0.5)
    counts, origins = {}, {}
    node_rows = []
    for column, condition in enumerate(order):
        y = 0.0
        for state in ALL_STATES:
            state_keys = [k for tr in cohorts if tr[column] == state for k in members[tr]]
            count = len(state_keys)
            height = sum(pathway_weights[k] for k in state_keys)
            counts[column, state] = count
            origins[column, state] = y
            if count:
                node_rows.append((condition, state, count, y, y + height))
                y += height + gap
    cursor = origins.copy()
    segments, cohort_rows = [], []
    max_y = max((row[-1] for row in node_rows), default=1.0)
    with _style_context_if(use_style, context):
        created = ax is None
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi) if created else (ax.figure, ax)
        placed_ribbon_labels = defaultdict(list)
        pathway_label_specs = []
        for number, trajectory in enumerate(cohorts):
            size = len(members[trajectory])
            cohort_weight = sum(pathway_weights[k] for k in members[trajectory])
            pattern = trajectories.loc[
                trajectories.trajectory.map(lambda x, tr=trajectory: x == tr), "pattern"
            ].iloc[0]
            color = PATTERN_COLORS.get(pattern, plt.get_cmap("tab20")(number % 20))
            bottoms = []
            for column, state in enumerate(trajectory):
                bottom = cursor[column, state]
                bottoms.append(bottom)
                cursor[column, state] += cohort_weight
            cohort_rows.append(
                (number, trajectory, pattern, size, tuple(members[trajectory]), color)
            )
            if mode == "pathway":
                y_offset = 0.0
                for db, tid in members[trajectory]:
                    w = pathway_weights[(db, tid)]
                    raw_name = str(term_names.get((db, tid), tid))
                    if max_label_len and len(raw_name) > max_label_len:
                        raw_name = raw_name[: max_label_len - 1].rstrip() + "…"
                    p_label = f"[{db}] {raw_name}" if show_database else raw_name
                    for column in range(len(order) - 1):
                        x0, x1 = column + 0.07, column + 1 - 0.07
                        y0 = bottoms[column] + y_offset
                        y1 = bottoms[column + 1] + y_offset
                        dx = (x1 - x0) * 0.45
                        verts = [
                            (x0, y0),
                            (x0 + dx, y0),
                            (x1 - dx, y1),
                            (x1, y1),
                            (x1, y1 + w),
                            (x1 - dx, y1 + w),
                            (x0 + dx, y0 + w),
                            (x0, y0 + w),
                            (x0, y0),
                        ]
                        codes = [
                            Path.MOVETO,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.LINETO,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CLOSEPOLY,
                        ]
                        ax.add_patch(
                            PathPatch(
                                Path(verts, codes),
                                facecolor=color,
                                edgecolor="white",
                                linewidth=0.75,
                                alpha=0.72,
                                zorder=1,
                            )
                        )
                    pathway_label_specs.append((bottoms[0] + y_offset + 0.5 * w, p_label))
                    y_offset += w
                for column in range(len(order) - 1):
                    segments.append(
                        (
                            number,
                            order[column],
                            order[column + 1],
                            trajectory[column],
                            trajectory[column + 1],
                            size,
                            size / n if n else 0,
                        )
                    )
            else:
                for column in range(len(order) - 1):
                    x0, x1 = column + 0.07, column + 1 - 0.07
                    y0, y1 = bottoms[column], bottoms[column + 1]
                    dx = (x1 - x0) * 0.45
                    verts = [
                        (x0, y0),
                        (x0 + dx, y0),
                        (x1 - dx, y1),
                        (x1, y1),
                        (x1, y1 + cohort_weight),
                        (x1 - dx, y1 + cohort_weight),
                        (x0 + dx, y0 + cohort_weight),
                        (x0, y0 + cohort_weight),
                        (x0, y0),
                    ]
                    codes = [
                        Path.MOVETO,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.LINETO,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.CLOSEPOLY,
                    ]
                    ax.add_patch(
                        PathPatch(
                            Path(verts, codes),
                            facecolor=color,
                            edgecolor="none",
                            alpha=0.65,
                            zorder=1,
                        )
                    )
                    if show_percentages or show_ribbon_counts:
                        ribbon_label = str(size) if show_ribbon_counts else ""
                        if show_percentages:
                            ribbon_label += (" · " if ribbon_label else "") + f"{size / n:.1%}"
                        ym0, ym1 = y0 + cohort_weight / 2.0, y1 + cohort_weight / 2.0
                        # Stagger crossing ribbons along the curve and avoid prior labels.
                        if ym1 < ym0 - 1e-6:
                            candidates = (0.30, 0.24, 0.38, 0.68, 0.50)
                        elif ym1 > ym0 + 1e-6:
                            candidates = (0.70, 0.76, 0.62, 0.32, 0.50)
                        else:
                            candidates = (0.50, 0.35, 0.65, 0.25, 0.75)
                        existing = placed_ribbon_labels[column]
                        best_pt, best_dist = None, -1.0
                        y_scale = max(max_y, 1.0)
                        for t_cand in candidates:
                            cx, cy = _bezier_point(x0, x1, ym0, ym1, t_cand)
                            if not existing:
                                best_pt = (cx, cy)
                                break
                            min_d = min(
                                np.hypot((cx - ex) / max(x1 - x0, 1e-6), (cy - ey) / y_scale)
                                for ex, ey in existing
                            )
                            if min_d > best_dist:
                                best_dist = min_d
                                best_pt = (cx, cy)
                            if min_d >= 0.09:
                                break
                        lx, ly = best_pt
                        existing.append((lx, ly))
                        ax.text(
                            lx,
                            ly,
                            ribbon_label,
                            fontsize=_sub_fs(fontsize, 2),
                            ha="center",
                            va="center",
                            color="#1F2328",
                            zorder=4,
                            bbox={
                                "facecolor": "white",
                                "edgecolor": "none",
                                "alpha": 0.80,
                                "boxstyle": "round,pad=0.14",
                            },
                        )
                    segments.append(
                        (
                            number,
                            order[column],
                            order[column + 1],
                            trajectory[column],
                            trajectory[column + 1],
                            size,
                            size / n if n else 0,
                        )
                    )
        if pathway_label_specs:
            # Ensure left-margin pathway labels never collide even when weights vary widely.
            pathway_label_specs.sort(key=lambda item: item[0])
            min_sep = max_y * 0.042 if len(pathway_label_specs) > 1 else 0.0
            placed_y = []
            for y_target, p_label in pathway_label_specs:
                y_pos = y_target if not placed_y else max(y_target, placed_y[-1] + min_sep)
                placed_y.append(y_pos)
                ax.text(
                    -0.14,
                    y_pos,
                    p_label,
                    ha="right",
                    va="center",
                    fontsize=_sub_fs(fontsize, 1.5),
                    color="#1F2328",
                    zorder=4,
                )
        for condition, state, count, low, high in node_rows:
            column = order.index(condition)
            ax.add_patch(
                plt.Rectangle(
                    (column - 0.07, low),
                    0.14,
                    high - low,
                    facecolor=STATE_COLORS[state],
                    edgecolor="#777777",
                    hatch="///" if state == "Missing" else None,
                    lw=0.6,
                    zorder=2,
                )
            )
            short_state = "Not sig." if state == "Not significant" else state
            if mode == "pathway":
                if column == len(order) - 1:
                    tx, ha, pill = column + 0.10, "left", None
                    label = f"{state}\n(n={count})" if show_counts else state
                else:
                    tx, ha = column, "center"
                    label = f"{short_state}\n(n={count})" if show_counts else short_state
                    pill = {
                        "facecolor": "white",
                        "edgecolor": "#E0E0E0",
                        "alpha": 0.90,
                        "boxstyle": "round,pad=0.14",
                    }
            elif column == 0:
                tx, ha, pill = column - 0.10, "right", None
                label = f"{state}\n(n={count})" if show_counts else state
            elif column == len(order) - 1:
                tx, ha, pill = column + 0.10, "left", None
                label = f"{state}\n(n={count})" if show_counts else state
            else:
                tx, ha = column, "center"
                label = f"{short_state}\n(n={count})" if show_counts else short_state
                pill = {
                    "facecolor": "white",
                    "edgecolor": "#E0E0E0",
                    "alpha": 0.90,
                    "boxstyle": "round,pad=0.16",
                }
            ax.text(
                tx,
                (low + high) / 2,
                label,
                ha=ha,
                va="center",
                fontsize=_sub_fs(fontsize, 2)
                if (mode == "pathway" and pill is not None)
                else fontsize - 1,
                color="#1F2328",
                zorder=3,
                bbox=pill,
            )
        ax.set_xlim(-0.20 if mode == "pathway" else -0.55, len(order) - 0.45)
        ax.set_ylim(max_y + gap, -gap)
        ax.set_xticks(range(len(order)), order)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, labelsize=fontsize + 1)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if not n:
            ax.text(
                0.5, 0.5, "No selected pathways to display", transform=ax.transAxes, ha="center"
            )
        default_title = {
            "up": "Upregulated pathway enrichment transitions",
            "down": "Downregulated pathway enrichment transitions",
            "changed": "Dynamic pathway enrichment transitions",
            "all": "Pathway enrichment status transitions",
        }[direction_norm]
        ax.set_title(title or default_title, pad=28, fontsize=fontsize + 1)
        unique_patterns = {row[2]: row[5] for row in cohort_rows}
        handles = [
            plt.Rectangle(
                (0, 0), 1, 1, fc=color, alpha=0.72 if mode == "pathway" else 0.65, label=pattern
            )
            for pattern, color in unique_patterns.items()
        ]
        if handles:
            ncol = min(3, len(handles))
            ax.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=ncol,
                fontsize=fontsize - 2,
                frameon=False,
            )
        weight_note = {
            "nes": " · ribbon width = peak |NES|",
            "fdr": f" · ribbon width = peak -log10({sig_label})",
            "gene_set_size": " · ribbon width = gene set size",
            "count": "",
        }[effective_weight]
        footer = (
            (f"Showing top {n} of {n_before_cap} pathways" if truncated else f"{n} pathways")
            + (f" · direction={direction_norm}" if direction_norm != "all" else "")
            + weight_note
            + " · descriptive enrichment states"
            + (f" · {excluded} incomplete trajectories excluded" if excluded else "")
            + (
                " · exploratory pseudo-replicates"
                if comp.metadata.get("design", {}).get("replicate_type") == "pseudo"
                else ""
            )
        )
        if created:
            n_legend_rows = int(np.ceil(len(handles) / 3)) if handles else 0
            bottom = min(0.32, max(0.10, 0.08 + 0.045 * n_legend_rows))
            fig.text(0.5, 0.015, footer, ha="center", fontsize=fontsize - 2, color="#444444")
            if mode == "pathway":
                fig.subplots_adjust(left=0.34, right=0.88, bottom=bottom, top=0.85)
            else:
                fig.subplots_adjust(bottom=bottom, top=0.85)
        else:
            ax.text(
                0.5,
                -0.18,
                footer,
                transform=ax.transAxes,
                ha="center",
                fontsize=fontsize - 2,
            )
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)
    data = {
        "comparison": comp,
        "trajectories": trajectories,
        "cohorts": pd.DataFrame(
            cohort_rows, columns=["cohort_id", "trajectory", "pattern", "count", "members", "color"]
        ),
        "nodes": pd.DataFrame(node_rows, columns=["condition", "status", "count", "ymin", "ymax"]),
        "links": pd.DataFrame(
            segments,
            columns=[
                "cohort_id",
                "source_condition",
                "target_condition",
                "source_status",
                "target_status",
                "count",
                "percentage",
            ],
        ),
        "excluded_missing": excluded,
        "truncated_pathways": truncated,
        "direction": direction_norm,
        "mode": mode,
        "n_pathways": n,
    }
    return (fig, ax, data) if return_data else (fig, ax)
