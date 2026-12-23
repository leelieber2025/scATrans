"""Compact bundled Gene Ontology DAG and consensus LCA module naming.

Uses a lightweight compressed snapshot of ``go-basic.obo`` (``data/go_dag.tsv.gz``)
to summarize multi-term GO modules with their deepest high-coverage common
ancestor (Consensus / Majority LCA), avoiding overly generic root concepts.
"""

from __future__ import annotations

import gzip
import math
import re
import sys
from collections import Counter
from functools import lru_cache

if sys.version_info >= (3, 10):
    from importlib.resources import files as _pkg_files
else:
    from importlib_resources import files as _pkg_files

_GO_ID_RE = re.compile(r"GO:\d{7}")

# Overly generic top-level GO terms that should not be chosen as module summaries.
_GENERIC_GO_IDS = frozenset(
    {
        "GO:0008150",  # biological_process
        "GO:0009987",  # cellular process
        "GO:0065007",  # biological regulation
        "GO:0050789",  # regulation of biological process
        "GO:0050794",  # regulation of cellular process
        "GO:0048518",  # positive regulation of biological process
        "GO:0048519",  # negative regulation of biological process
        "GO:0048522",  # positive regulation of cellular process
        "GO:0048523",  # negative regulation of cellular process
        "GO:0008152",  # metabolic process
        "GO:0044237",  # cellular metabolic process
        "GO:0071704",  # organic substance metabolic process
        "GO:0044238",  # primary metabolic process
        "GO:0050896",  # response to stimulus
        "GO:0051716",  # cellular response to stimulus
        "GO:0032501",  # multicellular organismal process
        "GO:0051239",  # regulation of multicellular organismal process
        "GO:0051240",  # positive regulation of multicellular organismal process
        "GO:0051241",  # negative regulation of multicellular organismal process
        "GO:0032502",  # developmental process
        "GO:0050793",  # regulation of developmental process
        "GO:0048856",  # anatomical structure development
        "GO:0051179",  # localization
        "GO:0051234",  # establishment of localization
        "GO:0003674",  # molecular_function
        "GO:0005488",  # binding
        "GO:0005575",  # cellular_component
        "GO:0110165",  # cellular anatomical structure
    }
)


def extract_go_id(term_id: str, term_name: str = "") -> str | None:
    """Extract a canonical ``GO:0000000`` identifier from ``term_id`` or ``term_name``."""
    m = _GO_ID_RE.search(str(term_id))
    if m:
        return m.group(0)
    if term_name:
        m2 = _GO_ID_RE.search(str(term_name))
        if m2:
            return m2.group(0)
    return None


@lru_cache(maxsize=1)
def _load_go_dag() -> tuple[
    dict[str, tuple[str, int, int, tuple[str, ...], str]],
    dict[str, str],
    dict[str, int],
]:
    """Load the bundled GO DAG table lazily into memory."""
    terms: dict[str, tuple[str, int, int, tuple[str, ...], str]] = {}
    alt_map: dict[str, str] = {}
    ns_counts: dict[str, int] = {"BP": 0, "MF": 0, "CC": 0}
    data_ref = _pkg_files("scatrans").joinpath("data", "go_dag.tsv.gz")
    with data_ref.open("rb") as raw_fh, gzip.open(raw_fh, "rt", encoding="utf-8") as fh:
        next(fh, None)  # skip header
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            gid, ns, d_str, nd_str, p_str, name = parts[:6]
            if ns == "ALT":
                if p_str:
                    alt_map[gid] = p_str
                continue
            parents = tuple(p for p in p_str.split(",") if p) if p_str else ()
            terms[gid] = (ns, int(d_str), int(nd_str), parents, name)
            if ns in ns_counts:
                ns_counts[ns] += 1
    return terms, alt_map, ns_counts


def _ancestors_of(
    gid: str,
    terms: dict[str, tuple[str, int, int, tuple[str, ...], str]],
) -> set[str]:
    """Return all ancestors of ``gid`` (including ``gid`` itself) in the GO DAG."""
    seen: set[str] = {gid}
    stack = [gid]
    while stack:
        cur = stack.pop()
        info = terms.get(cur)
        if info is None:
            continue
        for p in info[3]:
            if p not in seen and p in terms:
                seen.add(p)
                stack.append(p)
    return seen


def _format_go_label(name: str) -> str:
    """Format a GO term name cleanly for display (preserve acronyms, capitalize first char)."""
    s = name.strip()
    if not s:
        return s
    return s[0].upper() + s[1:]


def consensus_go_lca(
    go_ids: list[str],
    *,
    min_coverage: float = 0.70,
    fallback_coverage: float = 0.50,
    min_depth: int = 2,
) -> tuple[str, str, float, int] | None:
    """Find the most specific high-coverage GO ancestor for a cluster of GO terms.

    Parameters
    ----------
    go_ids : list[str]
        GO identifiers belonging to a module.
    min_coverage : float, default 0.70
        Preferred minimum fraction of module GO terms descending from the ancestor.
    fallback_coverage : float, default 0.50
        Relaxed minimum coverage when no non-generic ancestor meets ``min_coverage``.
    min_depth : int, default 2
        Minimum shortest-path depth from the namespace root.

    Returns
    -------
    tuple[str, str, float, int] or None
        ``(go_id, formatted_name, coverage, depth)`` for the winning consensus
        ancestor, or ``None`` if fewer than 2 valid GO terms are present or no
        non-generic ancestor meets ``fallback_coverage``.
    """
    terms, alt_map, ns_counts = _load_go_dag()
    resolved = []
    for raw in go_ids:
        gid = alt_map.get(raw, raw)
        if gid in terms:
            resolved.append(gid)
    # Deduplicate while preserving order
    unique_ids = list(dict.fromkeys(resolved))
    if len(unique_ids) < 2:
        return None

    # Focus on the dominant GO namespace if a module mixes BP/MF/CC
    ns_counter = Counter(terms[g][0] for g in unique_ids)
    dom_ns, _ = ns_counter.most_common(1)[0]
    ns_ids = [g for g in unique_ids if terms[g][0] == dom_ns]
    if len(ns_ids) < 2:
        return None
    ns_total = max(ns_counts.get(dom_ns, 1), 1)

    anc_counts: Counter[str] = Counter()
    for gid in ns_ids:
        for anc in _ancestors_of(gid, terms):
            anc_counts[anc] += 1

    n_members = len(ns_ids)
    for cov_thresh in (min_coverage, fallback_coverage):
        best: tuple[float, int, str, str, float] | None = None
        for anc, cnt in anc_counts.items():
            cov = cnt / n_members
            if cov < cov_thresh:
                continue
            if anc in _GENERIC_GO_IDS:
                continue
            _, depth, n_desc, _, name = terms[anc]
            if depth < min_depth or not name:
                continue
            ic = -math.log((n_desc + 1.0) / (ns_total + 1.0))
            # Balance specificity (IC) and module coverage; prefer concise, informative parents
            score = ic * (0.55 + 0.45 * cov)
            cand = (score, depth, anc, name, cov)
            if best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[1] > best[1]):
                best = cand
        if best is not None:
            _, depth, anc, name, cov = best
            return anc, _format_go_label(name), cov, depth
    return None
