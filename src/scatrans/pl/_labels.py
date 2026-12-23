"""Deterministic, layout-aware label placement for scatter-type plots."""

from __future__ import annotations

import logging

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection

logger = logging.getLogger("scatrans.pl")

_RADII_PT = (2.0, 4.0, 7.0, 10.0, 15.0, 21.0, 28.0, 36.0, 46.0, 58.0, 72.0, 90.0)
_N_ANGLES = 24


def _overlap_area(boxes: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Pairwise overlap area of ``boxes`` (n, 4) with ``other`` (m, 4), as (n, m)."""
    w = np.minimum(boxes[:, None, 2], other[None, :, 2]) - np.maximum(
        boxes[:, None, 0], other[None, :, 0]
    )
    h = np.minimum(boxes[:, None, 3], other[None, :, 3]) - np.maximum(
        boxes[:, None, 1], other[None, :, 1]
    )
    return np.clip(w, 0, None) * np.clip(h, 0, None)


def _crossings(starts: np.ndarray, end: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Count how many ``segs`` (m, 4) each segment ``starts[i] -> end`` crosses."""
    if not len(segs):
        return np.zeros(len(starts))

    def side(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    sx, sy = starts[:, None, 0], starts[:, None, 1]
    x0, y0, x1, y1 = (segs[None, :, i] for i in range(4))
    a = side(sx, sy, end[0], end[1], x0, y0) * side(sx, sy, end[0], end[1], x1, y1)
    b = side(x0, y0, x1, y1, sx, sy) * side(x0, y0, x1, y1, end[0], end[1])
    return ((a < 0) & (b < 0)).sum(axis=1)


def place_labels(
    texts: list,
    x: np.ndarray,
    y: np.ndarray,
    ax,
    *,
    marker_areas=None,
    drop_overlaps: bool = False,
    line_color: str = "#555555",
    line_width: float = 0.4,
) -> list:
    """Move ``texts`` off the data and off each other, with thin leader lines.

    Must be called **after** titles, limits, legends and colorbars exist: the
    figure layout is resolved first, so positions are computed for the axes size
    that is actually saved. The search is deterministic (no random restarts).

    Every label keeps its original anchor. Candidate positions on rings around the
    anchor are scored by overlap with other labels, other axes text and the legend,
    then by the number of points covered, then by leader length and crossings.

    ``marker_areas`` (points^2, one per label) keeps labels off large symbols.
    With ``drop_overlaps=True`` labels that cannot be placed without colliding are
    hidden (last ones first); they are returned so callers can report them.
    """
    if not texts:
        return []
    fig = ax.figure
    root = fig.figure if getattr(fig, "figure", None) is not None else fig
    if hasattr(root, "draw_without_rendering"):
        root.draw_without_rendering()
    else:  # matplotlib < 3.5.0
        root.canvas.draw()
    renderer = root._get_renderer() if hasattr(root, "_get_renderer") else None
    if renderer is None:
        renderer = root.canvas.get_renderer()
    px = root.dpi / 72.0
    to_px = ax.transData.transform

    anchors = to_px(np.array([t.get_position() for t in texts], dtype=float))
    # Include a label's white background box, which hides points as well.
    extents = [(t.get_bbox_patch() or t).get_window_extent(renderer) for t in texts]
    if marker_areas is None:
        radii = np.zeros(len(texts))
    else:
        radii = np.sqrt(np.broadcast_to(marker_areas, len(texts)).astype(float) / np.pi)
    half = np.array([[e.width / 2 + 1.0 * px, e.height / 2 + 0.6 * px] for e in extents])
    frame = ax.get_window_extent(renderer)

    pts = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    pts = to_px(pts[np.isfinite(pts).all(axis=1)]) if len(pts) else np.empty((0, 2))

    own = {id(t) for t in texts}
    fixed = [
        t.get_window_extent(renderer)
        for t in ax.texts
        if id(t) not in own and t.get_visible() and t.get_text().strip()
    ]
    if ax.get_legend() is not None:
        fixed.append(ax.get_legend().get_window_extent(renderer))
    obstacles = np.array([[b.x0, b.y0, b.x1, b.y1] for b in fixed]).reshape(-1, 4)

    theta = np.linspace(0, 2 * np.pi, _N_ANGLES, endpoint=False)
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    # Ellipse-free box offsets: the box edge, not its centre, sits on the ring.
    edge = np.clip(unit * 1.35, -1.0, 1.0)

    max_radius = 46.0 if drop_overlaps else max(_RADII_PT)
    rings = tuple(r for r in _RADII_PT if r <= max_radius)

    def gap(box: np.ndarray, point: np.ndarray, radius: float) -> np.ndarray:
        """Distance (pt) between label boxes and the edge of a marker."""
        dx = np.maximum(np.maximum(box[:, 0] - point[0], point[0] - box[:, 2]), 0)
        dy = np.maximum(np.maximum(box[:, 1] - point[1], point[1] - box[:, 3]), 0)
        return np.hypot(dx, dy) / px - radius

    cands, boxes, base, ambiguous, coverage = [], [], [], [], []
    for i in range(len(texts)):
        centre = np.concatenate(
            [anchors[i] + edge * half[i] + unit * (r + radii[i]) * px for r in rings]
        )
        box = np.hstack([centre - half[i], centre + half[i]])
        radius = np.repeat(rings, _N_ANGLES)
        reach = half[i] + (max_radius + radii[i] + 2) * px
        near = pts[(np.abs(pts - anchors[i]) <= reach + half[i]).all(axis=1)]
        if len(near):
            covered = (
                (near[None, :, 0] > box[:, None, 0])
                & (near[None, :, 0] < box[:, None, 2])
                & (near[None, :, 1] > box[:, None, 1])
                & (near[None, :, 1] < box[:, None, 3])
            ).sum(axis=1)
        else:
            covered = np.zeros(len(box))
        out = (
            np.clip(frame.x0 - box[:, 0], 0, None)
            + np.clip(box[:, 2] - frame.x1, 0, None)
            + np.clip(frame.y0 - box[:, 1], 0, None)
            + np.clip(box[:, 3] - frame.y1, 0, None)
        ) / px
        # Hiding a network node is worse than hiding one gene of thousands.
        cost = radius * 0.5 + (30.0 if drop_overlaps else 9.0) * np.sqrt(covered) + 60.0 * out
        coverage.append(covered)
        # A label nearer to another labelled point than to its own gets misread.
        own_gap = np.maximum(gap(box, anchors[i], radii[i]), 0)
        rival = np.zeros(len(box), dtype=bool)
        for j in range(len(texts)):
            if j == i:
                continue
            other_gap = gap(box, anchors[j], radii[j])
            cost += 80.0 * (other_gap < 0)
            rival |= other_gap < own_gap + 2.0
        cost += 45.0 * rival
        # A leader that runs through another labelled marker points at the wrong gene.
        ends = np.clip(anchors[i], box[:, :2], box[:, 2:])
        span = ends - anchors[i]
        length2 = np.maximum((span**2).sum(axis=1), 1e-9)
        for j in range(len(texts)):
            if j != i:
                along = np.clip(((anchors[j] - anchors[i]) * span).sum(axis=1) / length2, 0, 1)
                miss = np.hypot(*(anchors[i] + along[:, None] * span - anchors[j]).T) / px
                cost += 80.0 * ((miss < radii[j] + 1.0) & (along > 0))
        ambiguous.append(rival)
        if len(obstacles):
            cost += 400.0 * _overlap_area(box, obstacles).sum(axis=1) / (4 * half[i].prod())
        cands.append(centre)
        boxes.append(box)
        base.append(cost)

    def solve(order) -> tuple[float, list[int]]:
        """Greedy placement in *order*, then a few improvement sweeps."""
        chosen = [-1] * len(texts)
        total = 0.0
        for _sweep in range(5):
            moved, total = False, 0.0
            for i in order:
                cost = base[i].copy()
                placed = [j for j in range(len(texts)) if j != i and chosen[j] >= 0]
                if placed:
                    other = np.array([boxes[j][chosen[j]] for j in placed])
                    overlap = _overlap_area(boxes[i], other).sum(axis=1)
                    cost += 1500.0 * overlap / (4 * half[i].prod()) + 100.0 * (overlap > 0)
                    segs = np.array([[*cands[j][chosen[j]], *anchors[j]] for j in placed])
                    cost += 25.0 * _crossings(cands[i], anchors[i], segs)
                best = int(np.argmin(cost))
                moved |= best != chosen[i]
                chosen[i] = best
                total += float(cost[best])
            if not moved:
                break
        return total, chosen

    # Greedy results depend on the order; a few fixed orders avoid poor local optima.
    n = len(texts)
    cramped = np.argsort([-float(np.sort(b)[: _N_ANGLES // 2].mean()) for b in base])
    orders = [range(n), range(n - 1, -1, -1), cramped.tolist(), np.argsort(anchors[:, 0]).tolist()]
    _, chosen = min((solve(order) for order in orders), key=lambda result: result[0])

    dropped: list = []
    keep = np.ones(len(texts), dtype=bool)
    if drop_overlaps:
        final = np.array([boxes[i][chosen[i]] for i in range(len(texts))])
        for i in range(len(texts)):
            earlier = final[:i][keep[:i]]
            blocked = len(earlier) and _overlap_area(final[i : i + 1], earlier).sum() > 0
            blocked = blocked or (
                len(obstacles) and _overlap_area(final[i : i + 1], obstacles).sum() > 0
            )
            if blocked or coverage[i][chosen[i]] > 6:
                keep[i] = False
                texts[i].set_visible(False)
                dropped.append(texts[i])

    from_px = ax.transData.inverted().transform
    leaders = []
    for i, text in enumerate(texts):
        if not keep[i]:
            continue
        box = boxes[i][chosen[i]]
        text.set_horizontalalignment("center")
        text.set_verticalalignment("center")
        text.set_position(from_px(cands[i][chosen[i]]))
        nearest = np.clip(anchors[i], box[:2], box[2:])
        distance = np.hypot(*(nearest - anchors[i])) / px - radii[i]
        if distance > 3.5 or ambiguous[i][chosen[i]]:
            # Start at the marker's edge so the line never crosses its own symbol.
            step = (nearest - anchors[i]) / max(np.hypot(*(nearest - anchors[i])), 1e-9)
            leaders.append(from_px(np.vstack([anchors[i] + step * radii[i] * px, nearest])))
    if leaders:
        ax.add_collection(
            LineCollection(
                leaders,
                colors=line_color,
                linewidths=max(0.25, min(line_width, mpl.rcParams["axes.linewidth"])),
                zorder=4.5,
                label="_label_leaders",
            ),
            autolim=False,
        )
    return dropped
