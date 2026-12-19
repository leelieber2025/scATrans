"""Static comparative enrichment maps and identity-preserving alluvial plots.

Design references: enrichplot emapplot, GSEApy enrichment_map, and ggalluvial's
alluvium/lode model. Rendering uses native Matplotlib vector artists.
"""

from __future__ import annotations

import textwrap
from collections import defaultdict
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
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
from ._palettes import get_cmap
from ._style import _maybe_repel_labels, _resolve_display_params, _style_context_if
from ._utils import _save_and_maybe_show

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


def _draw_sector_key(fig, order, fontsize, bbox):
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
        key_ax.add_patch(
            Wedge(
                (0, 0),
                0.42,
                t1,
                t2,
                facecolor="#F2F3F5" if sector % 2 == 0 else "#E3E6EA",
                edgecolor="#555555",
                linewidth=0.7,
            )
        )
        mid = np.radians(0.5 * (t1 + t2))
        x_t, y_t = 0.56 * np.cos(mid), 0.56 * np.sin(mid)
        ha = "left" if np.cos(mid) > 0.25 else "right" if np.cos(mid) < -0.25 else "center"
        va = "bottom" if np.sin(mid) > 0.25 else "top" if np.sin(mid) < -0.25 else "center"
        key_ax.text(
            x_t,
            y_t,
            str(cond),
            ha=ha,
            va=va,
            fontsize=max(fontsize - 1.5, 6.5),
            color="#333333",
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


def _render_collapsed_module_map(
    comp: EnrichmentComparison,
    *,
    resolved_color_by: str,
    resolved_cmap,
    user_cmap_provided: bool,
    vmin,
    vmax,
    min_cluster_size: int,
    module_edge_cutoff: float,
    mask_nonsignificant: bool,
    label_top_n,
    label_repel: bool,
    node_scale: float,
    seed: int,
    figsize,
    dpi: int,
    fontsize: float,
    title,
    ax,
    save_path,
    show: bool,
    use_style: bool,
    return_data: bool,
):
    """Render a collapsed module-level super-node split-sector enrichment map."""
    from ._enrichment import _spring_layout

    metric = "nes" if resolved_color_by == "NES" else "neg_log10_fdr"
    mod_df, details = comp.summarize_modules(
        metric=metric,
        min_module_size=min_cluster_size,
        auto_network=True,
        return_details=True,
    )
    order = list(details["conditions"])
    score_mat = details["score_matrix"]
    status_mat = details["status_matrix"]
    mod_edges = details["module_edges"]
    mod_ids = list(mod_df["module_id"])
    n_mod = len(mod_ids)
    idx_map = {m: i for i, m in enumerate(mod_ids)}

    filt_edges = mod_edges.loc[mod_edges["similarity"] >= module_edge_cutoff].reset_index(drop=True)
    pairs = [(idx_map[r["source"]], idx_map[r["target"]]) for _, r in filt_edges.iterrows()]
    weights = filt_edges["similarity"].astype(float).tolist()

    coords = _spring_layout(n_mod, pairs, weights, seed=seed)
    # Pack disconnected components cleanly
    adj: dict[int, set[int]] = {i: set() for i in range(n_mod)}
    for i, j in pairs:
        adj[i].add(j)
        adj[j].add(i)
    remaining, comps = set(range(n_mod)), []
    while remaining:
        q, c = [min(remaining)], []
        remaining.remove(q[0])
        while q:
            u = q.pop()
            c.append(u)
            nbrs = sorted(adj[u] & remaining)
            remaining.difference_update(nbrs)
            q.extend(nbrs)
        comps.append(sorted(c))
    if len(comps) > 1:
        comps.sort(key=lambda x: (-len(x), x[0]))
        cols_grid = int(np.ceil(np.sqrt(len(comps))))
        largest = max(len(comps[0]), 1)
        for ci, c_nodes in enumerate(comps):
            sub = coords[c_nodes]
            sub = sub - sub.mean(axis=0)
            ext = max(float(np.ptp(sub, axis=0).max()), 1e-6)
            sub = sub / ext * np.sqrt(len(c_nodes) / largest) * 1.15
            center = np.array([ci % cols_grid, -(ci // cols_grid)], dtype=float) * 2.2
            coords[c_nodes] = sub + center
    if n_mod > 0:
        coords = coords - coords.mean(axis=0)
        span = max(float(np.ptp(coords, axis=0).max()), 1.0)
        coords = coords / span * max(3.2, np.sqrt(n_mod) * 1.45)

    n_terms_arr = mod_df["n_terms"].to_numpy(dtype=float)
    sqrt_t = np.sqrt(np.maximum(n_terms_arr, 1.0))
    lo_t, hi_t = float(sqrt_t.min()), float(sqrt_t.max())
    if np.isclose(lo_t, hi_t):
        radii = np.full(n_mod, 0.22 * node_scale, dtype=float)
    else:
        radii = (0.14 + 0.17 * (sqrt_t - lo_t) / (hi_t - lo_t)) * node_scale

    # Push apart overlapping super-nodes with generous breathing room for labels
    for _ in range(120):
        moved = False
        for i in range(n_mod):
            for j in range(i + 1, n_mod):
                diff = coords[j] - coords[i]
                dist = float(np.hypot(diff[0], diff[1]))
                min_d = (radii[i] + radii[j]) * 2.45
                if dist < min_d:
                    direction = (
                        diff / dist
                        if dist > 1e-6
                        else np.array([np.cos(i + j + 0.5), np.sin(i + j + 0.5)])
                    )
                    shift = 0.5 * (min_d - dist + 1e-4) * direction
                    coords[i] -= shift
                    coords[j] += shift
                    moved = True
        if not moved:
            break

    vals = score_mat.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    effective_cmap = resolved_cmap
    if resolved_color_by == "NES":
        if vmin is not None and vmax is not None:
            lo_c, hi_c = float(vmin), float(vmax)
            if not np.isfinite(lo_c) or not np.isfinite(hi_c) or hi_c <= lo_c:
                raise ValueError("vmin and vmax must be finite with vmax > vmin")
            if not user_cmap_provided and lo_c >= 0.0:
                effective_cmap = "scat_YlOrRd"
            elif not user_cmap_provided and hi_c <= 0.0:
                effective_cmap = "scat_ScienceBlue"
            norm = Normalize(vmin=lo_c, vmax=hi_c)
            color_bounds = (lo_c, hi_c)
        elif finite.size and (float(finite.min()) > 0.0 or float(finite.max()) < 0.0):
            # All modules share the same sign: zoom color range to actual data span
            # with a high-contrast sequential palette so left vs right shifts stand out.
            d_lo, d_hi = float(finite.min()), float(finite.max())
            pad_c = max((d_hi - d_lo) * 0.08, 0.05)
            lo_c = (
                float(vmin)
                if vmin is not None
                else (max(0.0, d_lo - pad_c) if d_lo > 0 else d_lo - pad_c)
            )
            hi_c = (
                float(vmax)
                if vmax is not None
                else (min(0.0, d_hi + pad_c) if d_hi < 0 else d_hi + pad_c)
            )
            if not user_cmap_provided:
                effective_cmap = "scat_YlOrRd" if d_lo > 0 else "scat_ScienceBlue"
            norm = Normalize(vmin=lo_c, vmax=hi_c)
            color_bounds = (lo_c, hi_c)
        else:
            lim = max(float(np.abs(finite).max()), 1e-6) if finite.size else 1.0
            if vmin is not None or vmax is not None:
                lim = max(
                    abs(vmin if vmin is not None else vmax), abs(vmax if vmax is not None else vmin)
                )
            if not user_cmap_provided:
                effective_cmap = "scat_BuRd"
            norm = Normalize(vmin=-lim, vmax=lim)
            color_bounds = (-lim, lim)
        cbar_label = "Module Median NES"
    else:
        lo_c = 0.0 if vmin is None else float(vmin)
        hi_c = (
            max(float(finite.max()), 1.0) if (vmax is None and finite.size) else float(vmax or 1.0)
        )
        if not user_cmap_provided:
            effective_cmap = "scat_YlOrRd"
        norm = Normalize(vmin=lo_c, vmax=hi_c)
        color_bounds = (lo_c, hi_c)
        cbar_label = "Module Median -log10(FDR)"
    cmap_obj = get_cmap(effective_cmap) if isinstance(effective_cmap, str) else effective_cmap

    with _style_context_if(use_style):
        created = ax is None
        if created:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        else:
            fig = ax.figure

        # Draw inter-module overlap edges
        for (i, j), w in zip(pairs, weights):
            lw = 0.8 + 3.6 * min(w, 1.0)
            ax.plot(
                [coords[i, 0], coords[j, 0]],
                [coords[i, 1], coords[j, 1]],
                color="#B0B7C3",
                linewidth=lw,
                alpha=0.6,
                zorder=1,
            )

        # Draw split-sector super-nodes
        k_cond = len(order)
        for i, mid in enumerate(mod_ids):
            cx, cy = float(coords[i, 0]), float(coords[i, 1])
            r = float(radii[i])
            for ci, c in enumerate(order):
                if k_cond == 2:
                    t1, t2 = (90.0, 270.0) if ci == 0 else (-90.0, 90.0)
                else:
                    step = 360.0 / k_cond
                    t2 = 90.0 - ci * step
                    t1 = t2 - step
                st = str(status_mat.loc[mid, c])
                sc = float(score_mat.loc[mid, c])
                if st == "Missing" or not np.isfinite(sc):
                    wedge = Wedge(
                        (cx, cy),
                        r,
                        t1,
                        t2,
                        facecolor="#FFFFFF",
                        edgecolor="#2B2D42",
                        linewidth=1.1,
                        hatch="///",
                        zorder=3,
                    )
                elif mask_nonsignificant and st == "Not significant":
                    wedge = Wedge(
                        (cx, cy),
                        r,
                        t1,
                        t2,
                        facecolor="#D9D9D9",
                        edgecolor="#2B2D42",
                        linewidth=1.1,
                        zorder=3,
                    )
                else:
                    wedge = Wedge(
                        (cx, cy),
                        r,
                        t1,
                        t2,
                        facecolor=cmap_obj(norm(sc)),
                        edgecolor="#2B2D42",
                        linewidth=1.1,
                        zorder=3,
                    )
                ax.add_patch(wedge)
            # Crisp outer ring
            ax.add_patch(
                Circle((cx, cy), r, facecolor="none", edgecolor="#1F2933", linewidth=1.3, zorder=4)
            )

        # Module labels (respect label_top_n; auto-cap to 14 on dense maps)
        effective_label_n = min(n_mod, 14) if label_top_n is None else min(n_mod, int(label_top_n))
        texts = []
        for i in range(effective_label_n):
            mid = mod_ids[i]
            row = mod_df.iloc[i]
            kw = str(row.get("keywords", "") or "").strip()
            kw_short = " · ".join(kw.split(" · ")[:2]) if kw else str(row["module_name"])
            short = textwrap.fill(f"{mid}: {kw_short} (n={int(row['n_terms'])})", width=22)
            texts.append(
                ax.text(
                    coords[i, 0],
                    coords[i, 1] + radii[i] * 1.15,
                    short,
                    ha="center",
                    va="bottom",
                    fontsize=max(fontsize - 1.3, 7.2),
                    color="#111827",
                    bbox={
                        "boxstyle": "round,pad=0.16",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.72,
                    },
                    zorder=6,
                )
            )
        if label_repel and texts:
            _maybe_repel_labels(texts, coords[:, 0], coords[:, 1], ax)

        max_r = float(radii.max()) if len(radii) else 0.25
        pad = max_r * 3.0
        ax.set_xlim(float(coords[:, 0].min()) - pad, float(coords[:, 0].max()) + pad)
        ax.set_ylim(float(coords[:, 1].min()) - pad, float(coords[:, 1].max()) + pad)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.58, pad=0.02, fraction=0.035)
        cbar.set_label(cbar_label, fontsize=max(fontsize - 0.5, 8.0))
        if created:
            _draw_sector_key(fig, order, max(fontsize - 1.0, 7.5), (0.80, 0.04, 0.16, 0.18))

        default_title = (
            f"Collapsed Module Network ({order[0]} vs {order[1]})"
            if len(order) == 2
            else "Collapsed Temporal Module Network"
        )
        ax.set_title(default_title if title is None else title, fontsize=fontsize + 1.5, pad=10)
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=created)

    if return_data:
        mod_out = mod_df.copy()
        mod_out["x"] = coords[:, 0]
        mod_out["y"] = coords[:, 1]
        mod_out["radius"] = radii
        return (
            fig,
            ax,
            {
                "modules": mod_out,
                "edges": filt_edges,
                "comparison": comp,
                "color_limits": color_bounds,
                "summary": details,
            },
        )
    return fig, ax


def compare_enrichment_map(
    results,
    *,
    condition_order=None,
    terms=None,
    level="term",
    module_edge_cutoff=0.1,
    node_style="split",
    sector_size="equal",
    color_by=None,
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
    """Plot equal-angle condition sectors on one fixed pathway network.

    Two conditions occupy left and right semicircles in condition_order. Three
    or more start at 12 o'clock and proceed clockwise. All sectors share a
    symmetric, zero-centered NES scale. Missing is hatched white; nonsignificant
    is gray when mask_nonsignificant=True. Node area encodes annotated set size.

    Pass raw results plus prepare_comparative_enrichment options (gene_sets,
    top_n, organism), or a prepared EnrichmentComparison. A prepared network is
    reused unless network options are explicitly supplied. The default new
    network uses Louvain; cluster_method='none' disables clustering. Leiden and
    Louvain need optional dependencies: pip install 'scatrans[temporal]'.

    node_style='facet' shares topology, coordinates and color limits. For facets
    ax must be omitted. label_mode is all, representative, hub, or none.
    Returns (Figure, Axes), or (Figure, Axes, data) with return_data=True. data
    includes comparison, nodes, edges, sectors and color limits. Input is unchanged.
    """
    figsize, dpi, fontsize, _ = _resolve_display_params(
        context, figsize=figsize, dpi=dpi, fontsize=fontsize, label_fontsize=None
    )
    if level not in {"term", "module"}:
        raise ValueError("level must be 'term' or 'module'")
    if not 0.0 <= module_edge_cutoff <= 1.0:
        raise ValueError("module_edge_cutoff must be between 0 and 1")
    if node_style not in {"split", "facet"}:
        raise ValueError("node_style must be 'split' or 'facet'")
    sector_size_norm = str(sector_size).lower()
    if sector_size_norm in {"proportional", "nes", "score", "fdr", "pval", "p", "value"}:
        sector_size_norm = "proportional"
    elif sector_size_norm != "equal":
        raise ValueError("sector_size must be 'equal' or 'proportional'")
    if (
        color_by not in {None, "NES", "neg_log10_fdr", "neg_log10_pval", "neg_log10_p"}
        or size_by != "gene_set_size"
    ):
        raise ValueError(
            "Use color_by in {None, 'NES', 'neg_log10_fdr', 'neg_log10_pval'} and size_by='gene_set_size'"
        )
    if color_by in {"neg_log10_pval", "neg_log10_p"}:
        if p_type is None:
            p_type = "nominal"
        elif _normalize_p_type(p_type) != "nominal":
            raise ValueError("color_by='neg_log10_pval' conflicts with p_type='adj'")
        color_by = "neg_log10_fdr"
    term_filter = _normalize_terms_filter(terms)
    if label_mode not in {"all", "representative", "hub", "none"}:
        raise ValueError("label_mode must be all, representative, hub, or none")
    if node_scale <= 0:
        raise ValueError("node_scale must be positive")
    if (
        isinstance(min_cluster_size, bool)
        or not isinstance(min_cluster_size, int)
        or min_cluster_size < 1
    ):
        raise ValueError("min_cluster_size must be a positive integer")
    if label_top_n is not None and (
        isinstance(label_top_n, bool) or not isinstance(label_top_n, int) or label_top_n < 0
    ):
        raise ValueError("label_top_n must be a nonnegative integer")
    draw_module_labels = (
        (module_names is not None or label_mode != "representative")
        if show_module_labels is None
        else bool(show_module_labels)
    )
    if not isinstance(results, EnrichmentComparison) and term_filter is not None:
        prepare_kwargs["terms"] = term_filter
    comp = _comparison(results, condition_order, fdr_cutoff, prepare_kwargs, p_type=p_type)
    sig_label = "P-value" if comp.metadata.get("p_type", "adj") == "nominal" else "FDR"
    analysis_type = comp.metadata.get("analysis_type", "gsea")
    resolved_color_by = (
        ("neg_log10_fdr" if analysis_type == "ora" else "NES") if color_by is None else color_by
    )
    if resolved_color_by == "NES" and analysis_type == "ora":
        raise ValueError("color_by='NES' is unavailable for ORA comparisons; use 'neg_log10_fdr'")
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
    if level == "module":
        return _render_collapsed_module_map(
            comp,
            resolved_color_by=resolved_color_by,
            resolved_cmap=resolved_cmap,
            user_cmap_provided=(cmap is not None),
            vmin=vmin,
            vmax=vmax,
            min_cluster_size=min_cluster_size,
            module_edge_cutoff=module_edge_cutoff,
            mask_nonsignificant=mask_nonsignificant,
            label_top_n=label_top_n,
            label_repel=label_repel,
            node_scale=node_scale,
            seed=42 if seed is None else seed,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            title=title,
            ax=ax,
            save_path=save_path,
            show=show,
            use_style=use_style,
            return_data=return_data,
        )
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
    visible_set = set(visible)
    if resolved_color_by == "NES":
        values = comp.nes_matrix.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        limit = max(float(np.abs(finite).max()), 1e-6) if len(finite) else 1.0
        if vmin is not None or vmax is not None:
            limit = max(
                abs(vmin if vmin is not None else vmax), abs(vmax if vmax is not None else vmin)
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
        cbar_label = (
            r"$-\log_{10}$(P-value)" if sig_label == "P-value" else r"$-\log_{10}(\mathrm{FDR})$"
        )
    norm, color_map = Normalize(*color_bounds), plt.get_cmap(resolved_cmap)
    pos = nodes[["x", "y"]].to_numpy(dtype=float, copy=True)
    span = max(float(np.ptp(pos, axis=0).max()), 1.0) if len(pos) else 1.0
    sizes = pd.to_numeric(nodes.gene_set_size, errors="coerce").to_numpy(dtype=float)
    if len(sizes) and (not np.isfinite(sizes).all() or (sizes <= 0).any()):
        raise ValueError("Positive gene_set_size is required; provide full annotated gene_sets")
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

    for _ in range(0 if reuse_geometry or not len(pos) else 100):
        moved = False
        nearby = sorted(cKDTree(pos).query_pairs(float(radii.max()) * 2.7))
        for i, j in nearby:
            delta = pos[i] - pos[j]
            distance = np.linalg.norm(delta)
            required = 1.35 * (radii[i] + radii[j])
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
    with _style_context_if(use_style):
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
            if show_modules and comp.metadata.get("network", {}).get("cluster_method") not in {
                None,
                "none",
            }:
                for module_id, group in nodes.loc[visible].groupby("module_id", sort=True):
                    coords = group[["x", "y"]].to_numpy(dtype=float)
                    pad = max(float(group.radius.max()) * 1.85, span * 0.025)
                    if len(coords) == 1:
                        center = coords[0]
                        width = height = pad * 2.0
                        angle = 0.0
                    else:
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
                    patch = Ellipse(center, width=width, height=height, angle=angle)
                    patch.set(
                        facecolor=module_colors[module_id],
                        edgecolor=module_colors[module_id],
                        linewidth=0.6,
                        alpha=0.28,
                        zorder=0,
                    )
                    axis.add_patch(patch)
                    if draw_module_labels:
                        axis.text(
                            float(center[0]),
                            float(coords[:, 1].max()) + pad,
                            textwrap.fill(
                                str(group.module_name.iloc[0]), width=24, break_long_words=False
                            ),
                            fontsize=max(fontsize - 1, 7) if node_style == "facet" else fontsize,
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
                        if st == "Missing":
                            raw_weights.append(0.0)
                        elif resolved_color_by == "NES":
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
                    color = (
                        "white"
                        if status == "Missing"
                        else "#DDDDDD"
                        if mask_nonsignificant and status == "Not significant"
                        else color_map(norm(metric_val))
                    )
                    hatch = "///" if status == "Missing" else None
                    if theta2 - theta1 > 1e-6:
                        patch = Wedge(
                            (node.x, node.y),
                            node.radius,
                            theta1,
                            theta2,
                            facecolor=color,
                            edgecolor="#888888" if status == "Missing" else "white",
                            linewidth=0.35 if status == "Missing" else 0.45,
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
                axis.add_patch(
                    Circle(
                        (node.x, node.y),
                        node.radius,
                        facecolor="none",
                        edgecolor=db_colors[key[0]] if distinguish_database else "#444444",
                        linestyle=styles[key[0]] if distinguish_database else "-",
                        lw=1.15,
                        zorder=4,
                    )
                )
            label_nodes = nodes.loc[visible]
            if label_mode == "representative":
                label_nodes = label_nodes[label_nodes.representative]
            elif label_mode == "hub":
                label_nodes = label_nodes.sort_values(
                    "strength", ascending=False, kind="stable"
                ).head(label_top_n if label_top_n is not None else 10)
            elif label_mode == "none":
                label_nodes = label_nodes.iloc[:0]
            if label_top_n is not None:
                label_nodes = label_nodes.head(label_top_n)
            wrap_width = 18 if node_style == "facet" else 24
            label_fs = max(fontsize - 1.5, 6.5) if node_style == "facet" else fontsize
            texts = [
                axis.text(
                    row.x,
                    row.y + row.radius * 1.35,
                    textwrap.fill(str(row.term_name), width=wrap_width, break_long_words=False),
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
            )
            axis.axis("off")
            axis.set_title(
                str(order[panel])
                if node_style == "facet"
                else (title or "Comparative enrichment map"),
                fontsize=fontsize + 3,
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
                ncol=min(3, max(1, len(legend))),
            )
            if len(order) >= 2:
                _draw_sector_key(fig, order, fontsize, [0.68, 0.025, 0.22, 0.13])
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
                prop_note = (
                    f" · Sector angle proportional to {'|NES|' if resolved_color_by == 'NES' else f'-log10({sig_label})'}"
                    if sector_size_norm == "proportional"
                    else ""
                )
                caption = text + " | ".join(map(str, order)) + prop_note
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
    data = {
        "comparison": comp,
        "nodes": nodes,
        "edges": comp.edge_table.copy(),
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
        context, figsize=figsize, dpi=dpi, fontsize=fontsize, label_fontsize=None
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
    with _style_context_if(use_style):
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
                            fontsize=max(fontsize - 2, 7),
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
                    fontsize=max(fontsize - 1.5, 7),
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
                fontsize=max(fontsize - 2, 7)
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
        ax.set_title(title or default_title, pad=28, fontsize=fontsize + 3)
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
