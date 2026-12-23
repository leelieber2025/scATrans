"""Shared, identity-preserving preparation for comparative GSEA plots.

No differential expression or enrichment tests are performed here. Database and
term ID, never display names, define pathway identity. See the temporal guide.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._data import _load_gene_sets, _resolve_gene_set_name
from ._go_dag import consensus_go_lca, extract_go_id

STATES = ("Positive", "Negative", "Not significant", "Missing")
ALL_STATES = ("Positive", "Negative", "Enriched", "Not significant", "Missing")
SIGNIFICANT_STATES = ("Positive", "Negative", "Enriched")

_TERM_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "with",
        "without",
        "gobp",
        "gomf",
        "gocc",
        "kegg",
        "reactome",
        "hallmark",
        "go",
        "bp",
        "mf",
        "cc",
        "biological",
        "process",
        "processes",
        "pathway",
        "pathways",
        "signaling",
        "signal",
        "regulation",
        "positive",
        "negative",
        "regulated",
        "mediated",
        "dependent",
        "independent",
        "involved",
        "activity",
        "system",
        "complex",
        "factor",
        "factors",
        "cellular",
        "cell",
        "cells",
        "response",
        "responses",
        "activation",
        "organization",
        "assembly",
        "development",
        "differentiation",
        "metabolic",
        "metabolism",
        "biosynthetic",
        "catabolic",
        "transport",
        "localization",
        "protein",
        "proteins",
        "gene",
        "genes",
        "expression",
        "level",
        "levels",
        "type",
        "class",
        "group",
        "family",
        "part",
        "component",
        "binding",
        "receptor",
        "receptors",
        "transduction",
        "cascade",
        "stimulus",
        "stimuli",
        "external",
        "internal",
        "other",
        "organism",
        "organisms",
        "multicellular",
        "single",
        "positive_regulation",
        "negative_regulation",
    }
)

_PRESERVE_UPPER = frozenset(
    {
        "DNA",
        "RNA",
        "MRNA",
        "TRNA",
        "RRNA",
        "ATP",
        "GTP",
        "NAD",
        "NADH",
        "TNF",
        "NFKB",
        "MAPK",
        "ERK",
        "JNK",
        "PI3K",
        "AKT",
        "MTOR",
        "STAT",
        "JAK",
        "IFN",
        "IL",
        "MHC",
        "TCR",
        "BCR",
        "TLR",
        "NLR",
        "RIG",
        "LPS",
        "ROS",
        "TCA",
        "OXPHOS",
        "ER",
        "ECM",
        "VEGF",
        "TGF",
        "EGF",
        "FGF",
        "WNT",
        "NOTCH",
        "HIF",
        "P53",
        "G1",
        "G2",
        "G0",
        "S",
        "M",
        "NK",
        "DC",
        "CD4",
        "CD8",
        "TH1",
        "TH2",
        "TH17",
        "TREG",
        "UPR",
        "DDR",
        "EMT",
        "GABA",
        "CAMP",
        "CGMP",
        "GPCR",
        "RTK",
    }
)


def _tokenize_term_name(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Tokenize a pathway or GO term name into clean lowercase tokens."""
    cleaned = re.sub(r"\(?\bGO:\d+\)?", " ", str(text), flags=re.IGNORECASE)
    cleaned = re.sub(r"^(GOBP|GOMF|GOCC|KEGG|REACTOME|HALLMARK)[_\s-]+", " ", cleaned)
    raw_tokens = re.findall(r"[A-Za-z0-9]+", cleaned.lower())
    out = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok.isdigit():
            continue
        if drop_stopwords and tok in _TERM_STOPWORDS:
            continue
        out.append(tok)
    return out


def _compute_tfidf_matrix(term_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Build an L2-normalized TF-IDF matrix over term names (pure NumPy)."""
    n = len(term_names)
    if n == 0:
        return np.zeros((0, 0), dtype=float), []
    docs = [_tokenize_term_name(name, drop_stopwords=True) for name in term_names]
    # Fallback to keeping stopwords only for documents that became completely empty
    for i, d in enumerate(docs):
        if not d:
            docs[i] = _tokenize_term_name(term_names[i], drop_stopwords=False)
    vocab_map: dict[str, int] = {}
    for d in docs:
        for tok in d:
            if tok not in vocab_map:
                vocab_map[tok] = len(vocab_map)
    v = len(vocab_map)
    if v == 0:
        return np.zeros((n, 0), dtype=float), []
    vocab: list[str] = [""] * v
    for tok, idx in vocab_map.items():
        vocab[idx] = tok
    tf = np.zeros((n, v), dtype=float)
    df = np.zeros(v, dtype=float)
    for i, d in enumerate(docs):
        if not d:
            continue
        seen = set()
        for tok in d:
            j = vocab_map[tok]
            tf[i, j] += 1.0
            seen.add(j)
        tf[i] /= len(d)
        for j in seen:
            df[j] += 1.0
    # Smooth IDF (sklearn-style): log((1 + n) / (1 + df)) + 1
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    mat = tf * idf[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    mat[nonzero] /= norms[nonzero]
    return mat, vocab


def _format_keyword(tok: str) -> str:
    up = tok.upper()
    if up in _PRESERVE_UPPER:
        return up
    return tok.capitalize()


def _extract_module_keywords(
    tfidf_mat: np.ndarray,
    vocab: list[str],
    member_indices: list[int],
    *,
    n_keywords: int = 3,
) -> str:
    """Return a concise TF-IDF keyword summary for a module's member terms."""
    if tfidf_mat.shape[1] == 0 or not member_indices:
        return ""
    sub = tfidf_mat[member_indices]
    # Weight by both mean TF-IDF and fraction of members containing the token
    mean_tfidf = sub.mean(axis=0)
    doc_freq = (sub > 0).mean(axis=0)
    scores = mean_tfidf * (0.5 + 0.5 * doc_freq)
    order = np.argsort(-scores)
    chosen = []
    chosen_stems: set[str] = set()
    for idx in order:
        if scores[idx] <= 0:
            break
        tok = vocab[int(idx)]
        if tok in _TERM_STOPWORDS:
            continue
        stem = tok[:5] if len(tok) >= 5 else tok
        if stem in chosen_stems:
            continue
        chosen_stems.add(stem)
        chosen.append(_format_keyword(tok))
        if len(chosen) >= n_keywords:
            break
    return " · ".join(chosen)


def _mcl_clusters(
    n: int,
    pairs: list[tuple[int, int]],
    weights: list[float],
    *,
    inflation: float = 2.0,
    max_iter: int = 60,
    prune_tol: float = 1e-6,
    conv_tol: float = 1e-5,
) -> list[int]:
    """Pure-NumPy Markov Clustering (MCL) for undirected weighted graphs."""
    if n == 0:
        return []
    adj = np.zeros((n, n), dtype=float)
    for (i, j), w in zip(pairs, weights):
        adj[i, j] = adj[j, i] = float(w)
    # Self-loops scaled to each node's strongest incident edge (or 1.0 for isolates)
    row_max = adj.max(axis=1)
    np.fill_diagonal(adj, np.where(row_max > 0, row_max, 1.0))
    col_sums = adj.sum(axis=0, keepdims=True)
    mat = adj / np.where(col_sums > 0, col_sums, 1.0)
    for _ in range(max_iter):
        prev = mat
        # Expand
        mat = mat @ mat
        # Inflate
        mat = np.power(mat, inflation)
        mat[mat < prune_tol] = 0.0
        cs = mat.sum(axis=0, keepdims=True)
        mat = np.divide(mat, cs, out=np.zeros_like(mat), where=cs > 0)
        if np.max(np.abs(mat - prev)) < conv_tol:
            break
    # Assign each column (node) to its strongest attractor row
    attractors = np.argmax(mat, axis=0)
    # Ensure nodes with zero column stay in their own singleton cluster
    col_nonzero = mat.sum(axis=0) > 0
    membership = [int(attractors[i]) if col_nonzero[i] else i for i in range(n)]
    return membership


def _genes(value):
    if value is None or (np.isscalar(value) and pd.isna(value)):
        return frozenset()
    if isinstance(value, str):
        import re

        value = re.split(r"[;,/|]", value)
    return frozenset(str(x).strip() for x in value if str(x).strip())


def _database_family(database):
    import re

    name = re.sub(r"^(HS|MM|HUMAN|MOUSE)[_-]", "", database.upper())
    return "GO" if name.startswith("GO") else "KEGG" if name.startswith("KEGG") else database


def _database(df, explicit=None):
    if explicit is not None:
        return str(explicit)
    info = df.attrs.get("gene_set_info", {})
    name = info.get("resolved") or info.get("requested")
    if name and name != "<dict>":
        return str(name)
    raise ValueError(
        "Database provenance is required: add a 'database' column or use "
        "results[condition][database] = dataframe."
    )


def _pattern(states):
    if "Missing" in states:
        return "Incomplete observation"
    if len(states) != 2:
        if all(s == "Positive" for s in states):
            return "Persistent positive"
        if all(s == "Negative" for s in states):
            return "Persistent negative"
        if all(s == "Enriched" for s in states):
            return "Persistent enriched"
        if all(s == "Not significant" for s in states):
            return "Non-significant"
        return " → ".join(states)
    return {
        ("Positive", "Positive"): "Persistent positive",
        ("Negative", "Negative"): "Persistent negative",
        ("Positive", "Not significant"): "Early positive",
        ("Negative", "Not significant"): "Early negative",
        ("Not significant", "Positive"): "Late positive",
        ("Not significant", "Negative"): "Late negative",
        ("Positive", "Negative"): "Positive-to-negative reversal",
        ("Negative", "Positive"): "Negative-to-positive reversal",
        ("Enriched", "Enriched"): "Persistent enriched",
        ("Enriched", "Not significant"): "Early enriched",
        ("Not significant", "Enriched"): "Late enriched",
        ("Not significant", "Not significant"): "Non-significant",
    }[tuple(states)]


def _normalize_terms_filter(terms):
    """Validate and normalize an explicit user ``terms`` selection."""
    if terms is None:
        return None
    if isinstance(terms, (str, bytes)):
        raise TypeError(
            "terms must be an iterable of term IDs, names, or (database, term_id) pairs"
        )
    ordered = []
    for item in terms:
        if isinstance(item, tuple) and len(item) == 2:
            ordered.append((str(item[0]), str(item[1])))
        else:
            ordered.append(str(item))
    return ordered


def _match_term_rank(database, term_id, term_name, term_filter):
    """Return 0-based position in ``term_filter`` if matched, else None."""
    key = (str(database), str(term_id))
    tid = str(term_id)
    tname = str(term_name)
    for idx, target in enumerate(term_filter):
        if isinstance(target, tuple):
            if key == target:
                return idx
        elif tid == target or tname == target:
            return idx
    return None


@dataclass
class EnrichmentComparison:
    """Comparative GSEA data, selected pathways, and optional fixed network.

    Matrices use a ``(database, term_id)`` MultiIndex. ``full_table`` retains
    all supplied records plus explicit missing condition/pathway combinations;
    ``term_table`` contains the selected subset. Plotters never mutate this object.
    ``with_network`` returns a new object with reusable modules and coordinates.
    """

    term_table: pd.DataFrame
    full_table: pd.DataFrame
    gene_sets: dict
    nes_matrix: pd.DataFrame
    fdr_matrix: pd.DataFrame
    status_matrix: pd.DataFrame
    transition_table: pd.DataFrame
    condition_order: tuple
    metadata: dict = field(default_factory=dict)
    similarity_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    module_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    node_positions: pd.DataFrame = field(default_factory=pd.DataFrame)
    edge_table: pd.DataFrame = field(default_factory=pd.DataFrame)

    def with_network(
        self,
        *,
        similarity="jaccard",
        gene_set_mode="annotated",
        min_similarity=0.25,
        outer_cutoff=None,
        top_k=None,
        cluster_method="louvain",
        module_label_by="strength",
        resolution=1.0,
        inflation=2.0,
        text_weight=0.3,
        seed=42,
        module_names=None,
    ):
        """Return a copy with a fixed weighted network, modules and layout.

        Annotated sets are mandatory by default. Leading-edge mode explicitly
        uses the union across conditions. Louvain requires optional networkx;
        Leiden requires igraph and leidenalg; MCL (``cluster_method='mcl'``) is
        implemented in pure NumPy with no extra dependencies. No algorithm
        fallback is used.

        ``similarity`` accepts:
        - ``'jaccard'``: ``|A ∩ B| / |A ∪ B|``
        - ``'overlap'``: ``|A ∩ B| / min(|A|, |B|)``
        - ``'combined'``: EnrichmentMap-style ``0.5 * jaccard + 0.5 * overlap``
        - ``'kappa'``: DAVID-style Cohen's Kappa clipped to ``[0, 1]``
        - ``'hybrid'``: ``(1 - text_weight) * combined + text_weight * tfidf_cosine``

        Top-k retains an undirected edge if either endpoint selects it.
        ``outer_cutoff`` (inspired by aPEAR) prunes inter-module edges below a
        higher similarity threshold after clustering so modules separate cleanly.
        ``module_label_by`` selects how each module's label is chosen:
        ``'strength'`` (default), ``'pagerank'`` (aPEAR-style PageRank
        centrality within each module), ``'fdr'``/``'pval'``, ``'nes'``, or
        ``'keywords'`` (TF-IDF biological keyword summary).
        """
        if similarity not in {"jaccard", "overlap", "combined", "kappa", "hybrid"}:
            raise ValueError(
                "similarity must be one of 'jaccard', 'overlap', 'combined', 'kappa', or 'hybrid'"
            )
        if gene_set_mode not in {"annotated", "leading_edge"}:
            raise ValueError("gene_set_mode must be 'annotated' or 'leading_edge'")
        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1")
        if outer_cutoff is not None and not 0 <= outer_cutoff <= 1:
            raise ValueError("outer_cutoff must be between 0 and 1, or None")
        if not 0 <= text_weight <= 1:
            raise ValueError("text_weight must be between 0 and 1")
        if inflation <= 1.0:
            raise ValueError("inflation must be > 1.0")
        label_by_norm = str(module_label_by).lower().strip()
        if label_by_norm in {"pval", "p_val", "pvalue"}:
            label_by_norm = "fdr"
        if label_by_norm in {"go_lca", "ancestor"}:
            label_by_norm = "lca"
        if label_by_norm not in {"strength", "pagerank", "fdr", "nes", "keywords", "lca"}:
            raise ValueError(
                "module_label_by must be 'strength', 'pagerank', 'fdr', 'nes', 'keywords', or 'lca'"
            )
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        if cluster_method not in {None, "none", "louvain", "leiden", "mcl"}:
            raise ValueError("cluster_method must be 'louvain', 'leiden', 'mcl', or None")
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        out = deepcopy(self)
        out.metadata.pop("node_geometry", None)
        keys = list(self.nes_matrix.index)
        n = len(keys)
        if gene_set_mode == "annotated":
            missing = [k for k in keys if not self.gene_sets.get(k)]
            if missing:
                raise ValueError(
                    f"Full annotated gene sets unavailable for {len(missing)} pathways "
                    f"(e.g. {missing[:3]}). Supply gene_sets or explicitly choose "
                    "gene_set_mode='leading_edge'."
                )
            sets = [self.gene_sets[k] for k in keys]
        else:
            grouped = self.term_table.groupby(["database", "term_id"], sort=False)
            sets = [frozenset().union(*grouped.get_group(k).leading_edge_genes) for k in keys]
            if any(not s for s in sets):
                raise ValueError(
                    "Leading-edge mode requires nonempty leading edges for every selected term"
                )
        names = self.term_table.drop_duplicates(["database", "term_id"]).set_index(
            ["database", "term_id"]
        )
        term_names_list = [str(names.loc[k, "term_name"]) for k in keys]
        tfidf_mat, tfidf_vocab = _compute_tfidf_matrix(term_names_list)
        text_sim = (
            np.clip(tfidf_mat @ tfidf_mat.T, 0.0, 1.0)
            if similarity == "hybrid" and tfidf_mat.shape[1] > 0
            else None
        )
        universe_size = len(frozenset().union(*sets)) if similarity == "kappa" and sets else 0
        sim = np.zeros((n, n), dtype=float)
        for i in range(n):
            sim[i, i] = 1.0
            si = sets[i]
            len_i = len(si)
            for j in range(i):
                sj = sets[j]
                len_j = len(sj)
                inter = len(si & sj)
                if similarity == "jaccard":
                    union = len_i + len_j - inter
                    val = inter / union if union else 0.0
                elif similarity == "overlap":
                    denom = min(len_i, len_j)
                    val = inter / denom if denom else 0.0
                elif similarity == "combined":
                    union = len_i + len_j - inter
                    jacc = inter / union if union else 0.0
                    ovl = inter / min(len_i, len_j) if min(len_i, len_j) else 0.0
                    val = 0.5 * jacc + 0.5 * ovl
                elif similarity == "kappa":
                    if universe_size == 0:
                        val = 0.0
                    else:
                        a = inter
                        b = len_i - inter
                        c = len_j - inter
                        d = universe_size - a - b - c
                        po = (a + d) / universe_size
                        pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (
                            universe_size * universe_size
                        )
                        val = (
                            max(0.0, (po - pe) / (1.0 - pe))
                            if pe < 1.0
                            else (1.0 if po == 1.0 else 0.0)
                        )
                else:  # hybrid
                    union = len_i + len_j - inter
                    jacc = inter / union if union else 0.0
                    ovl = inter / min(len_i, len_j) if min(len_i, len_j) else 0.0
                    gene_val = 0.5 * jacc + 0.5 * ovl
                    txt_val = float(text_sim[i, j]) if text_sim is not None else 0.0
                    val = (1.0 - text_weight) * gene_val + text_weight * txt_val
                sim[i, j] = sim[j, i] = val
        pairs = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if sim[i, j] > 0 and sim[i, j] >= min_similarity
        ]
        if top_k is not None:
            keep = set()
            for i in range(n):
                adjacent = sorted((p for p in pairs if i in p), key=lambda p: (-sim[p], p))
                keep.update(adjacent[:top_k])
            pairs = [p for p in pairs if p in keep]
        weights = [float(sim[i, j]) for i, j in pairs]
        membership = list(range(n))
        if pairs and cluster_method not in {None, "none"}:
            if cluster_method == "mcl":
                membership = _mcl_clusters(n, pairs, weights, inflation=inflation)
            elif cluster_method == "leiden":
                try:
                    import igraph as ig
                    import leidenalg
                except ImportError as exc:
                    raise ImportError("Leiden requires pip install 'scatrans[temporal]'") from exc
                graph = ig.Graph(n=n, edges=pairs, directed=False)
                partition = leidenalg.find_partition(
                    graph,
                    leidenalg.RBConfigurationVertexPartition,
                    weights=weights,
                    resolution_parameter=resolution,
                    seed=seed,
                )
                membership = partition.membership
            else:
                try:
                    import networkx as nx
                except ImportError as exc:
                    raise ImportError("Louvain requires pip install 'scatrans[temporal]'") from exc
                graph = nx.Graph()
                graph.add_nodes_from(range(n))
                graph.add_weighted_edges_from((i, j, w) for (i, j), w in zip(pairs, weights))
                groups = nx.community.louvain_communities(
                    graph, weight="weight", resolution=resolution, seed=seed
                )
                for number, members in enumerate(groups):
                    for i in members:
                        membership[i] = number
        # Stable module numbering independent of backend partition numbering.
        groups = sorted(
            {m: [i for i, x in enumerate(membership) if x == m] for m in membership}.values(),
            key=lambda members: keys[min(members)],
        )
        # Optional aPEAR-style inter-module edge pruning for cleaner module separation.
        if outer_cutoff is not None and cluster_method not in {None, "none"}:
            filtered = [
                (p, w)
                for p, w in zip(pairs, weights)
                if membership[p[0]] == membership[p[1]] or w >= outer_cutoff
            ]
            pairs = [p for p, _ in filtered]
            weights = [w for _, w in filtered]
        strength = np.zeros(n)
        for (i, j), w in zip(pairs, weights):
            strength[i] += w
            strength[j] += w
        pagerank = np.zeros(n)
        if label_by_norm == "pagerank":
            for members in groups:
                k_m = len(members)
                if k_m == 1:
                    pagerank[members[0]] = 1.0
                    continue
                local_idx = {node: idx for idx, node in enumerate(members)}
                adj = np.zeros((k_m, k_m), dtype=float)
                for (i, j), w in zip(pairs, weights):
                    if i in local_idx and j in local_idx:
                        li, lj = local_idx[i], local_idx[j]
                        adj[li, lj] = adj[lj, li] = w
                row_sums = adj.sum(axis=1)
                scores = np.full(k_m, 1.0 / k_m, dtype=float)
                damping = 0.85
                for _ in range(50):
                    dangling = scores[row_sums == 0].sum()
                    trans = np.where(
                        row_sums > 0, scores / np.where(row_sums > 0, row_sums, 1.0), 0.0
                    )
                    nxt = (1.0 - damping) / k_m + damping * (adj.T @ trans + dangling / k_m)
                    if np.abs(nxt - scores).sum() < 1e-9:
                        scores = nxt
                        break
                    scores = nxt
                for node, idx in local_idx.items():
                    pagerank[node] = float(scores[idx])

        def _rep_key(i):
            fdr_min = float(self.fdr_matrix.iloc[i].min())
            fdr_val = fdr_min if np.isfinite(fdr_min) else np.inf
            if label_by_norm == "pagerank":
                return (-pagerank[i], -strength[i], fdr_val, keys[i])
            if label_by_norm == "fdr":
                return (fdr_val, -strength[i], keys[i])
            if label_by_norm == "nes":
                nes_vals = self.nes_matrix.iloc[i].to_numpy(dtype=float)
                finite_nes = np.abs(nes_vals[np.isfinite(nes_vals)])
                nes_peak = float(finite_nes.max()) if len(finite_nes) else -np.inf
                return (-nes_peak, fdr_val, keys[i])
            return (-strength[i], fdr_val, keys[i])

        records = []
        for number, members in enumerate(groups, 1):
            representative = min(members, key=_rep_key)
            module_id = f"M{number}"
            kw_str = _extract_module_keywords(tfidf_mat, tfidf_vocab, members, n_keywords=3)
            rep_name = str(names.loc[keys[representative], "term_name"])
            mod_go_ids = [
                gid
                for i in members
                if (gid := extract_go_id(keys[i][1], term_names_list[i])) is not None
            ]
            lca_res = consensus_go_lca(mod_go_ids) if len(mod_go_ids) >= 2 else None
            lca_name = lca_res[1] if lca_res is not None else ""
            if label_by_norm == "lca":
                default_label = lca_name or kw_str or rep_name
            elif label_by_norm == "keywords" and kw_str:
                default_label = kw_str
            else:
                default_label = rep_name
            label = (module_names or {}).get(module_id, default_label)
            mod_size = len(members)
            for i in members:
                records.append(
                    (
                        *keys[i],
                        module_id,
                        label,
                        i == representative,
                        strength[i],
                        kw_str,
                        lca_name,
                        mod_size,
                    )
                )
        out.module_table = pd.DataFrame(
            records,
            columns=[
                "database",
                "term_id",
                "module_id",
                "module_name",
                "representative",
                "strength",
                "keywords",
                "lca_name",
                "module_size",
            ],
        )
        from ..pl._enrichment import _spring_layout

        # Community-aware spring weights: keep intra-module edges strong and soften
        # cross-module bridges so modules inside a large connected component separate cleanly.
        if cluster_method not in {None, "none"} and pairs:
            layout_weights = [
                w if membership[i] == membership[j] else 0.30 * w
                for (i, j), w in zip(pairs, weights)
            ]
        else:
            layout_weights = weights
        positions = _spring_layout(n, pairs, layout_weights, seed=seed)
        # Pack disconnected components by biological similarity rather than a rigid grid.
        adjacent = {i: set() for i in range(n)}
        for i, j in pairs:
            adjacent[i].add(j)
            adjacent[j].add(i)
        remaining, components = set(range(n)), []
        while remaining:
            queue, component = [min(remaining)], []
            remaining.remove(queue[0])
            while queue:
                i = queue.pop()
                component.append(i)
                neighbors = sorted(adjacent[i] & remaining)
                remaining.difference_update(neighbors)
                queue.extend(neighbors)
            components.append(sorted(component))
        if len(components) > 1:
            components.sort(key=lambda x: (-len(x), x[0]))
            m = len(components)
            largest = len(components[0])
            denom_scale = max(np.sqrt(largest), 2.5)
            comp_coords = []
            comp_radii = np.zeros(m, dtype=float)
            comp_unions = []
            for idx, component in enumerate(components):
                coords = positions[component]
                coords = coords - coords.mean(axis=0)
                extent = max(float(np.ptp(coords, axis=0).max()), 1e-9)
                scale_c = np.sqrt(len(component)) / denom_scale if len(component) > 1 else 0.14
                coords = coords / extent * scale_c if len(component) > 1 else np.zeros((1, 2))
                comp_coords.append(coords)
                r_c = float(np.linalg.norm(coords, axis=1).max()) if len(component) > 1 else 0.12
                comp_radii[idx] = max(r_c, 0.12)
                comp_unions.append(frozenset().union(*(sets[i] for i in component)))

            # Build continuous inter-component similarity matrix (gene-union + max pairwise sim)
            comp_sim = np.eye(m, dtype=float)
            for a in range(m):
                ga = comp_unions[a]
                for b in range(a + 1, m):
                    gb = comp_unions[b]
                    inter = len(ga & gb)
                    union = len(ga | gb)
                    jacc = inter / union if union else 0.0
                    ovl = inter / min(len(ga), len(gb)) if min(len(ga), len(gb)) else 0.0
                    s_gene = 0.5 * (jacc + ovl)
                    s_pair = float(sim[np.ix_(components[a], components[b])].max())
                    val = 0.5 * s_gene + 0.5 * s_pair
                    comp_sim[a, b] = comp_sim[b, a] = val

            # Classical MDS on dissimilarity D = 1 - comp_sim so similar modules sit closer
            dist_mat = np.clip(1.0 - comp_sim, 0.0, 1.0)
            np.fill_diagonal(dist_mat, 0.0)
            has_sim_variation = float(np.ptp(dist_mat[np.triu_indices(m, k=1)])) > 1e-6
            if m == 2:
                gap = max(comp_radii[0] + comp_radii[1] + 0.45, 0.8 + 1.4 * dist_mat[0, 1])
                centers = np.array([[-0.5 * gap, 0.0], [0.5 * gap, 0.0]], dtype=float)
            elif has_sim_variation:
                d2 = dist_mat**2
                h_mat = np.eye(m) - np.ones((m, m)) / m
                gram = -0.5 * (h_mat @ d2 @ h_mat)
                eigvals, eigvecs = np.linalg.eigh(gram)
                order_ev = np.argsort(eigvals)[::-1]
                eigvals = eigvals[order_ev]
                eigvecs = eigvecs[:, order_ev]
                centers = np.zeros((m, 2), dtype=float)
                for dim in range(2):
                    if dim < m and eigvals[dim] > 1e-9:
                        centers[:, dim] = eigvecs[:, dim] * np.sqrt(eigvals[dim])
                # If 1D or degenerate, add small golden-angle perturbation to break ties
                if np.ptp(centers[:, 1]) < 1e-6:
                    angles_g = np.arange(m, dtype=float) * 2.399963229728653
                    centers[:, 1] += 0.25 * np.sin(angles_g)
                # Scale MDS coordinates to match component radii
                avg_r = float(np.mean(comp_radii))
                span_c = max(float(np.ptp(centers, axis=0).max()), 1e-6)
                target_span = max(2.8 * avg_r * np.sqrt(m), 2.2)
                centers = centers / span_c * target_span
            else:
                # All components completely orthogonal: organic golden-angle spiral by size
                angles_g = np.arange(m, dtype=float) * 2.399963229728653
                avg_r = float(np.mean(comp_radii))
                radii_g = (1.35 * avg_r + 0.35) * np.sqrt(np.arange(m, dtype=float) + 0.35)
                centers = np.column_stack((radii_g * np.cos(angles_g), radii_g * np.sin(angles_g)))

            # Relax overlaps while gently preserving similarity-driven proximity
            for _ in range(150):
                moved = False
                for a in range(m):
                    for b in range(a + 1, m):
                        delta = centers[b] - centers[a]
                        dist = float(np.hypot(delta[0], delta[1]))
                        # Higher similarity allows slightly closer placement; unrelated stay farther
                        sim_ab = comp_sim[a, b]
                        min_gap = (comp_radii[a] + comp_radii[b]) * (1.42 - 0.22 * sim_ab) + 0.18
                        if dist < min_gap:
                            direction = (
                                delta / dist
                                if dist > 1e-9
                                else np.array([np.cos(a + b + 0.5), np.sin(a + b + 0.5)])
                            )
                            shift = 0.5 * (min_gap - dist + 1e-4) * direction
                            centers[a] -= shift
                            centers[b] += shift
                            moved = True
                if not moved:
                    break

            for idx, component in enumerate(components):
                positions[component] = comp_coords[idx] + centers[idx]
            positions -= positions.mean(axis=0)
        module_columns = ["module_id", "module_name"]
        for table_name in ("term_table", "transition_table"):
            table = getattr(out, table_name).drop(columns=module_columns, errors="ignore")
            setattr(
                out,
                table_name,
                table.merge(
                    out.module_table[["database", "term_id", *module_columns]],
                    on=["database", "term_id"],
                    how="left",
                    validate="many_to_one",
                ),
            )
        out.node_positions = pd.DataFrame(
            positions, index=self.nes_matrix.index, columns=["x", "y"]
        )
        out.similarity_matrix = pd.DataFrame(
            sim, index=self.nes_matrix.index, columns=self.nes_matrix.index
        )
        out.edge_table = pd.DataFrame(
            [(keys[i], keys[j], w) for (i, j), w in zip(pairs, weights)],
            columns=["source", "target", "similarity"],
        )
        out.metadata["network"] = {
            "similarity": similarity,
            "gene_set_mode": gene_set_mode,
            "min_similarity": min_similarity,
            "outer_cutoff": outer_cutoff,
            "top_k": top_k,
            "cluster_method": cluster_method,
            "module_label_by": label_by_norm,
            "resolution": resolution,
            "inflation": inflation,
            "text_weight": text_weight,
            "seed": seed,
        }
        return out

    def summarize_modules(
        self,
        *,
        conditions=None,
        metric="auto",
        agg="median",
        min_module_size=1,
        sig_frac_cutoff=0.25,
        auto_network=True,
        network_kwargs=None,
        return_details=False,
    ):
        """Aggregate term-level temporal enrichment into functional modules.

        Summarizes each module across ``conditions`` (default: all conditions in
        ``condition_order``) with module-level activity score, interquartile
        range (IQR) across member terms, fraction of significant terms,
        pattern composition, unique gene count, and inter-module overlap edges.

        Parameters
        ----------
        conditions : sequence of str, optional
            Subset/order of conditions to summarize (at least 2). Defaults to
            ``self.condition_order``.
        metric : {'auto', 'nes', 'neg_log10_fdr', 'signed_neg_log10_fdr'}
            Per-term statistic to aggregate. ``'auto'`` selects ``'nes'`` for
            GSEA and ``'neg_log10_fdr'`` for ORA.
        agg : {'median', 'mean', 'max_abs'}
            Aggregation across member terms within each module and condition.
        min_module_size : int, default 1
            Drop modules with fewer than ``min_module_size`` pathways.
        sig_frac_cutoff : float, default 0.25
            Fraction of significant member terms required to call a module
            active/significant at a given timepoint.
        auto_network : bool, default True
            If ``self.module_table`` is empty, automatically build a network
            using ``similarity='hybrid'``, ``cluster_method='leiden'`` (falling
            back to ``'mcl'`` if igraph/leidenalg are absent) and any
            ``network_kwargs``.
        network_kwargs : dict, optional
            Forwarded to :meth:`with_network` when ``auto_network=True`` and no
            network is attached yet.
        return_details : bool, default False
            When ``False`` (default), returns the wide per-module DataFrame.
            When ``True``, returns ``(modules_df, details)`` where ``details``
            contains ``score_matrix``, ``iqr_low_matrix``, ``iqr_high_matrix``,
            ``frac_sig_matrix``, ``status_matrix``, ``pattern_counts``,
            ``module_edges``, ``long_table``, and ``comparison``.
        """
        if agg not in {"median", "mean", "max_abs"}:
            raise ValueError("agg must be one of 'median', 'mean', or 'max_abs'")
        if (
            isinstance(min_module_size, bool)
            or not isinstance(min_module_size, int)
            or min_module_size < 1
        ):
            raise ValueError("min_module_size must be a positive integer")
        if not 0.0 <= sig_frac_cutoff <= 1.0:
            raise ValueError("sig_frac_cutoff must be between 0 and 1")

        comp = self
        if comp.module_table.empty:
            if not auto_network:
                raise ValueError(
                    "No modules found on this comparison. Call comp.with_network(...) first "
                    "or pass auto_network=True."
                )
            nkw = dict(comp.metadata.get("network_defaults", {}))
            if network_kwargs:
                nkw.update(network_kwargs)
            nkw.setdefault("similarity", "hybrid")
            nkw.setdefault("min_similarity", 0.25)
            nkw.setdefault("module_label_by", "keywords")
            if "cluster_method" not in nkw:
                try:
                    import igraph  # noqa: F401
                    import leidenalg  # noqa: F401

                    nkw["cluster_method"] = "leiden"
                except ImportError:
                    nkw["cluster_method"] = "mcl"
            comp = comp.with_network(**nkw)

        all_conds = list(comp.condition_order)
        if conditions is not None:
            conds = list(conditions)
            missing = [c for c in conds if c not in all_conds]
            if missing:
                raise ValueError(
                    f"Unknown condition(s) in conditions: {missing}. Available: {all_conds}"
                )
            if len(conds) < 2:
                raise ValueError("conditions must contain at least 2 conditions")
            if len(set(conds)) != len(conds):
                raise ValueError("conditions must not contain duplicates")
        else:
            conds = all_conds

        analysis_type = comp.metadata.get("analysis_type", "gsea")
        norm_metric = str(metric).lower().strip()
        aliases = {
            "auto": "auto",
            "nes": "nes",
            "fdr": "neg_log10_fdr",
            "pval": "neg_log10_fdr",
            "neg_log10_fdr": "neg_log10_fdr",
            "neg_log10_pval": "neg_log10_fdr",
            "signed_fdr": "signed_neg_log10_fdr",
            "signed_pval": "signed_neg_log10_fdr",
            "signed_neg_log10_fdr": "signed_neg_log10_fdr",
            "signed_neg_log10_pval": "signed_neg_log10_fdr",
        }
        if norm_metric not in aliases:
            raise ValueError(
                "metric must be one of 'auto', 'nes', 'neg_log10_fdr', or 'signed_neg_log10_fdr'"
            )
        resolved_metric = aliases[norm_metric]
        if resolved_metric == "auto":
            resolved_metric = "nes" if analysis_type == "gsea" else "neg_log10_fdr"
        if resolved_metric in {"nes", "signed_neg_log10_fdr"} and analysis_type != "gsea":
            raise ValueError(
                f"metric={metric!r} requires GSEA results with NES; use metric='neg_log10_fdr' for ORA"
            )

        nes_mat = comp.nes_matrix[conds].astype(float)
        fdr_mat = comp.fdr_matrix[conds].astype(float)
        status_mat = comp.status_matrix[conds]
        fdr_safe = fdr_mat.clip(lower=1e-300, upper=1.0)
        neg_log_fdr = -np.log10(fdr_safe)
        if resolved_metric == "nes":
            val_mat = nes_mat
        elif resolved_metric == "neg_log10_fdr":
            val_mat = neg_log_fdr
        else:
            val_mat = np.sign(nes_mat) * neg_log_fdr

        names_map = comp.term_table.drop_duplicates(["database", "term_id"]).set_index(
            ["database", "term_id"]
        )["term_name"]
        # Leading edge union fallback for gene counts / inter-module overlap
        le_map = {}
        if "leading_edge_genes" in comp.term_table.columns:
            for k, grp in comp.term_table.groupby(["database", "term_id"], sort=False):
                le_map[k] = frozenset().union(*grp["leading_edge_genes"])

        mod_groups = comp.module_table.groupby("module_id", sort=False)
        rows = []
        long_rows = []
        score_rows, lo_rows, hi_rows, frac_rows, status_rows = {}, {}, {}, {}, {}
        pattern_count_rows = {}
        module_gene_unions: dict[str, frozenset] = {}
        module_member_keys: dict[str, list[tuple[str, str]]] = {}

        def _agg_values(arr: np.ndarray) -> float:
            fin = arr[np.isfinite(arr)]
            if fin.size == 0:
                return np.nan
            if agg == "median":
                return float(np.median(fin))
            if agg == "mean":
                return float(np.mean(fin))
            idx = int(np.argmax(np.abs(fin)))
            return float(fin[idx])

        for mod_id, mdf in mod_groups:
            member_keys = list(zip(mdf["database"], mdf["term_id"]))
            member_keys = [k for k in member_keys if k in val_mat.index]
            n_terms = len(member_keys)
            if n_terms < min_module_size:
                continue
            module_member_keys[mod_id] = member_keys
            rep_rows = mdf.loc[mdf["representative"]]
            if not rep_rows.empty:
                rep_key = (rep_rows.iloc[0]["database"], rep_rows.iloc[0]["term_id"])
            else:
                rep_key = member_keys[0]
            rep_term = str(names_map.get(rep_key, rep_key[1]))
            mod_name = str(mdf["module_name"].iloc[0])
            keywords = str(mdf["keywords"].iloc[0]) if "keywords" in mdf.columns else ""
            dbs = sorted({str(k[0]) for k in member_keys})

            # Unique gene union for this module
            gene_union = frozenset().union(
                *(comp.gene_sets.get(k) or le_map.get(k, frozenset()) for k in member_keys)
            )
            module_gene_unions[mod_id] = gene_union

            # Per-member pattern counts across selected conditions
            member_patterns = [_pattern(tuple(status_mat.loc[k, conds])) for k in member_keys]
            pat_counts = pd.Series(member_patterns).value_counts().to_dict()
            pattern_count_rows[mod_id] = pat_counts

            sub_val = val_mat.loc[member_keys, conds]
            sub_fdr = fdr_mat.loc[member_keys, conds]
            sub_st = status_mat.loc[member_keys, conds]

            rec = {
                "module_id": mod_id,
                "module_name": mod_name,
                "representative_term": rep_term,
                "keywords": keywords,
                "n_terms": n_terms,
                "n_unique_genes": len(gene_union),
                "databases": ",".join(dbs),
            }
            sc_vec, lo_vec, hi_vec, fr_vec, st_vec = [], [], [], [], []
            for c in conds:
                col_vals = sub_val[c].to_numpy(dtype=float)
                fin = col_vals[np.isfinite(col_vals)]
                sc = _agg_values(col_vals)
                q25 = float(np.percentile(fin, 25)) if fin.size else np.nan
                q75 = float(np.percentile(fin, 75)) if fin.size else np.nan
                st_col = sub_st[c]
                n_up = int((st_col == "Positive").sum())
                n_down = int((st_col == "Negative").sum())
                n_enr = int((st_col == "Enriched").sum())
                n_sig = n_up + n_down + n_enr
                n_obs = int((st_col != "Missing").sum())
                denom = n_obs if n_obs > 0 else n_terms
                frac_sig = n_sig / denom if denom else 0.0
                frac_up = n_up / denom if denom else 0.0
                frac_down = n_down / denom if denom else 0.0

                if n_obs == 0:
                    mod_state = "Missing"
                elif frac_sig >= sig_frac_cutoff and n_sig > 0:
                    if analysis_type == "ora":
                        mod_state = "Enriched"
                    elif np.isfinite(sc) and sc > 0:
                        mod_state = "Positive"
                    elif np.isfinite(sc) and sc < 0:
                        mod_state = "Negative"
                    else:
                        mod_state = "Positive" if n_up >= n_down else "Negative"
                else:
                    mod_state = "Not significant"

                rec[f"score_{c}"] = sc
                rec[f"iqr_low_{c}"] = q25
                rec[f"iqr_high_{c}"] = q75
                rec[f"frac_sig_{c}"] = frac_sig
                rec[f"frac_up_{c}"] = frac_up
                rec[f"frac_down_{c}"] = frac_down
                rec[f"n_sig_{c}"] = n_sig
                rec[f"status_{c}"] = mod_state
                sc_vec.append(sc)
                lo_vec.append(q25)
                hi_vec.append(q75)
                fr_vec.append(frac_sig)
                st_vec.append(mod_state)
                long_rows.append(
                    {
                        "module_id": mod_id,
                        "module_name": mod_name,
                        "condition": c,
                        "score": sc,
                        "iqr_low": q25,
                        "iqr_high": q75,
                        "frac_sig": frac_sig,
                        "frac_up": frac_up,
                        "frac_down": frac_down,
                        "n_sig": n_sig,
                        "n_terms": n_terms,
                        "status": mod_state,
                    }
                )

            if len(conds) == 2:
                delta = (
                    sc_vec[1] - sc_vec[0]
                    if np.isfinite(sc_vec[0]) and np.isfinite(sc_vec[1])
                    else np.nan
                )
                rec["delta"] = delta
                rec["abs_delta"] = abs(delta) if np.isfinite(delta) else np.nan

            fin_sc = [abs(x) for x in sc_vec if np.isfinite(x)]
            rec["max_abs_score"] = max(fin_sc) if fin_sc else np.nan
            fdr_vals = sub_fdr.to_numpy(dtype=float)
            fin_fdr = fdr_vals[np.isfinite(fdr_vals)]
            rec["min_fdr"] = float(fin_fdr.min()) if fin_fdr.size else np.nan
            rec["dominant_pattern"] = _pattern(tuple(st_vec))
            rows.append(rec)
            score_rows[mod_id] = sc_vec
            lo_rows[mod_id] = lo_vec
            hi_rows[mod_id] = hi_vec
            frac_rows[mod_id] = fr_vec
            status_rows[mod_id] = st_vec

        if not rows:
            raise ValueError(
                f"No modules remain with min_module_size={min_module_size}. "
                "Lower min_module_size or adjust clustering parameters."
            )

        modules_df = (
            pd.DataFrame(rows)
            .sort_values(["n_terms", "max_abs_score"], ascending=[False, False], kind="stable")
            .reset_index(drop=True)
        )
        mod_order = list(modules_df["module_id"])

        score_matrix = pd.DataFrame.from_dict(score_rows, orient="index", columns=conds).reindex(
            mod_order
        )
        iqr_low_matrix = pd.DataFrame.from_dict(lo_rows, orient="index", columns=conds).reindex(
            mod_order
        )
        iqr_high_matrix = pd.DataFrame.from_dict(hi_rows, orient="index", columns=conds).reindex(
            mod_order
        )
        frac_sig_matrix = pd.DataFrame.from_dict(frac_rows, orient="index", columns=conds).reindex(
            mod_order
        )
        status_matrix = pd.DataFrame.from_dict(status_rows, orient="index", columns=conds).reindex(
            mod_order
        )
        pattern_counts = (
            pd.DataFrame.from_dict(pattern_count_rows, orient="index")
            .fillna(0)
            .astype(int)
            .reindex(mod_order)
        )

        # Inter-module edges based on unique gene union (combined Jaccard+Overlap)
        edge_records = []
        for i, m1 in enumerate(mod_order):
            g1 = module_gene_unions.get(m1, frozenset())
            for j in range(i + 1, len(mod_order)):
                m2 = mod_order[j]
                g2 = module_gene_unions.get(m2, frozenset())
                if g1 and g2:
                    inter = len(g1 & g2)
                    if inter == 0:
                        continue
                    union = len(g1) + len(g2) - inter
                    jacc = inter / union if union else 0.0
                    ovl = inter / min(len(g1), len(g2))
                    sim_val = 0.5 * jacc + 0.5 * ovl
                    edge_records.append((m1, m2, sim_val, inter))
                elif not comp.similarity_matrix.empty:
                    k1 = module_member_keys[m1]
                    k2 = module_member_keys[m2]
                    sub_s = comp.similarity_matrix.loc[k1, k2].to_numpy(dtype=float)
                    sim_val = float(sub_s.mean()) if sub_s.size else 0.0
                    if sim_val > 0:
                        edge_records.append((m1, m2, sim_val, 0))
        module_edges = pd.DataFrame(
            edge_records, columns=["source", "target", "similarity", "shared_genes"]
        )

        if not return_details:
            return modules_df
        return modules_df, {
            "modules": modules_df,
            "long_table": pd.DataFrame(long_rows),
            "score_matrix": score_matrix,
            "iqr_low_matrix": iqr_low_matrix,
            "iqr_high_matrix": iqr_high_matrix,
            "frac_sig_matrix": frac_sig_matrix,
            "status_matrix": status_matrix,
            "pattern_counts": pattern_counts,
            "module_edges": module_edges,
            "conditions": tuple(conds),
            "metric": resolved_metric,
            "agg": agg,
            "comparison": comp,
        }

    def merge_modules(
        self,
        groups: Mapping[str, str | Iterable[str]],
        *,
        keep_unlisted: bool = True,
        other_name: str | None = None,
    ) -> EnrichmentComparison:
        """Return a copy with selected modules merged into higher-level themes.

        Lets you collapse fine-grained Leiden/Louvain/MCL modules into custom
        macro-level biological themes (e.g. ``{"Immune Response": ["M1", "M4", "M6"]}``)
        while preserving full compatibility with :meth:`summarize_modules`,
        ``compare_module_plot``, ``compare_module_scatter``,
        ``compare_enrichment_map(..., level="module")``, and drill-down plots.

        Parameters
        ----------
        groups : mapping of str -> sequence of str
            Maps each new theme name to a sequence of existing ``module_id``
            values (e.g. ``"M1"``) or ``module_name`` strings.
        keep_unlisted : bool, default True
            If ``True`` and ``other_name`` is ``None``, modules not listed in
            ``groups`` are kept as individual modules after the merged themes.
            If ``False`` (and ``other_name`` is ``None``), unlisted modules are
            dropped from ``module_table``.
        other_name : str, optional
            If provided (e.g. ``"Other pathways"``), all unlisted modules are
            pooled into a single catch-all module with this name.
        """
        if self.module_table.empty:
            raise ValueError(
                "No modules exist on this comparison yet. Call comp.with_network(...) first."
            )
        if not isinstance(groups, Mapping) or not groups:
            raise ValueError("groups must be a non-empty mapping of {theme_name: [module_ids...]}")

        mt = self.module_table.copy()
        id_set = set(mt["module_id"].astype(str))
        name_to_ids: dict[str, list[str]] = {}
        for mid, mname in (
            mt[["module_id", "module_name"]].drop_duplicates().itertuples(index=False)
        ):
            name_to_ids.setdefault(str(mname), []).append(str(mid))

        resolved_groups: list[tuple[str, list[str]]] = []
        claimed: dict[str, str] = {}
        for theme_name, members in groups.items():
            tname = str(theme_name).strip()
            if not tname:
                raise ValueError("Theme names in groups must be non-empty strings")
            if isinstance(members, (str, bytes)):
                members_list = [str(members)]
            else:
                members_list = [str(m) for m in members]
            if not members_list:
                raise ValueError(f"Group {tname!r} must contain at least one module ID or name")
            resolved_ids: list[str] = []
            for m in members_list:
                if m in id_set:
                    matched = [m]
                elif m in name_to_ids:
                    matched = name_to_ids[m]
                else:
                    raise ValueError(
                        f"Unknown module {m!r} in group {tname!r}. "
                        f"Available module IDs: {sorted(id_set)[:12]}"
                    )
                for mid in matched:
                    if mid in claimed and claimed[mid] != tname:
                        raise ValueError(
                            f"Module {mid!r} cannot be assigned to both "
                            f"{claimed[mid]!r} and {tname!r}"
                        )
                    claimed[mid] = tname
                    if mid not in resolved_ids:
                        resolved_ids.append(mid)
            resolved_groups.append((tname, resolved_ids))

        # Preserve original module order for unlisted modules
        orig_order = list(dict.fromkeys(mt["module_id"].astype(str)))
        unlisted = [mid for mid in orig_order if mid not in claimed]

        final_specs: list[tuple[str, list[str], bool]] = [
            (tname, mids, True) for tname, mids in resolved_groups
        ]
        if unlisted:
            if other_name is not None:
                final_specs.append((str(other_name), unlisted, True))
            elif keep_unlisted:
                for mid in unlisted:
                    orig_name = str(mt.loc[mt["module_id"] == mid, "module_name"].iloc[0])
                    final_specs.append((orig_name, [mid], False))

        if not final_specs:
            raise ValueError("No modules remain after merging")

        fdr_min_map = self.fdr_matrix.min(axis=1)
        new_rows = []
        for idx, (label, source_mids, is_custom) in enumerate(final_specs, 1):
            new_mid = f"M{idx}"
            sub = mt.loc[mt["module_id"].astype(str).isin(source_mids)].copy()
            if sub.empty:
                continue
            # Pick representative: highest strength, then lowest min FDR
            best_i = None
            best_key = None
            for row_i, row in sub.iterrows():
                k = (row["database"], row["term_id"])
                fdr_v = float(fdr_min_map.get(k, np.inf))
                fdr_v = fdr_v if np.isfinite(fdr_v) else np.inf
                cand_key = (-float(row.get("strength", 0.0)), fdr_v, k)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_i = row_i
            mod_size = len(sub)
            kw_val = (
                label
                if is_custom
                else (str(sub["keywords"].iloc[0]) if "keywords" in sub.columns else label)
            )
            for row_i, row in sub.iterrows():
                new_rows.append(
                    (
                        row["database"],
                        row["term_id"],
                        new_mid,
                        label,
                        row_i == best_i,
                        float(row.get("strength", 0.0)),
                        kw_val,
                        mod_size,
                    )
                )

        out = deepcopy(self)
        out.module_table = pd.DataFrame(
            new_rows,
            columns=[
                "database",
                "term_id",
                "module_id",
                "module_name",
                "representative",
                "strength",
                "keywords",
                "module_size",
            ],
        )
        module_columns = ["module_id", "module_name"]
        for table_name in ("term_table", "transition_table"):
            table = getattr(out, table_name).drop(columns=module_columns, errors="ignore")
            setattr(
                out,
                table_name,
                table.merge(
                    out.module_table[["database", "term_id", *module_columns]],
                    on=["database", "term_id"],
                    how="left",
                    validate="many_to_one",
                ),
            )
        out.metadata["merged_modules"] = dict(resolved_groups)
        return out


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


def prepare_comparative_enrichment(
    results,
    *,
    condition_order=None,
    fdr_cutoff=0.05,
    p_type=None,
    pval_col=None,
    gene_sets=None,
    terms=None,
    top_n=None,
    rank_by="min_fdr",
    include_nonsignificant=False,
    analysis_type="auto",
    organism=None,
    build_network=False,
    **network_kwargs,
):
    """Align complete GSEA or ORA tables without rerunning enrichment.

    Parameters
    ----------
    results : mapping
        ``condition -> DataFrame`` with database provenance, or
        ``condition -> {database: DataFrame}``. GSEA requires Term (or term_id),
        NES and p.adjust (or FDR). ORA requires Term (or term_id) and p.adjust
        (or FDR); absent records remain Missing.
    fdr_cutoff : float, default 0.05
        Significance threshold applied to the column selected by ``p_type``.
    p_type : {"adj", "nominal"} or None, default None
        Which significance column to use. Default ``None`` uses adjusted p-values /
        FDR (``"adj"``), or ``"nominal"`` when ``pval_col`` is explicitly given.
        Aliases ``"padj"``/``"fdr"`` and ``"pval"``/``"p_val"``/``"raw"`` are
        accepted.
    pval_col : str, optional
        Explicit nominal p-value column name when ``p_type="nominal"`` (or auto-
        enables ``p_type="nominal"`` when ``p_type`` is None).
    gene_sets : mapping, optional
        ``{database: {term_id: iterable_of_gene_ids}}``, or a mapping keyed by
        ``(database, term_id)``. Each database value may also be a bundled library
        name or GMT path. Use one organism and one identifier namespace.
    terms : iterable, optional
        Explicit pathway selection (term IDs, term names, or ``(database, term_id)``
        tuples). When provided, matching pathways are retained in the requested
        order even if non-significant in all conditions.
    top_n : int, mapping, optional
        Global cap or per-database caps, e.g. ``{'GO': 500, 'KEGG': 100}``.
        GO and KEGG keys match database families; exact keys take precedence.
        Ranking uses minimum FDR across conditions, then stable database/ID.
    include_nonsignificant : bool
        False selects the union significant in at least one condition. True
        retains all supplied pathways, including fully nonsignificant ones.
    analysis_type : {"auto", "gsea", "ora"}, default "auto"
        ``"auto"`` detects signed GSEA when ``NES`` is present, or unsigned ORA
        when ``NES`` is absent across all supplied tables.
    build_network : bool
        Compute a fixed network using ``with_network`` keyword arguments.
        False permits Sankey preparation without annotated gene sets.

    Returns
    -------
    EnrichmentComparison
        Full observations, selected long table, matrices and intact trajectories.
        Input dataframes and their attributes are not modified.
    """
    if gene_sets is not None and not isinstance(gene_sets, Mapping):
        raise TypeError("gene_sets must be a mapping keyed by database or (database, term_id)")
    term_filter = _normalize_terms_filter(terms)
    if analysis_type not in {"auto", "gsea", "ora"}:
        raise ValueError("analysis_type must be 'auto', 'gsea', or 'ora'")
    if isinstance(results, pd.DataFrame):
        has_db = (
            "database" in results.columns
            or "Database" in results.columns
            or bool((results.attrs.get("gene_set_info") or {}).get("resolved"))
            or bool((results.attrs.get("gene_set_info") or {}).get("requested"))
        )
        results = {"Enrichment": results if has_db else {"Enrichment": results}}
    if not isinstance(results, Mapping) or len(results) < 1:
        raise ValueError("results must contain at least one condition (or a single DataFrame)")
    order = list(results) if condition_order is None else list(condition_order)
    if len(order) != len(set(order)) or set(order) != set(results):
        raise ValueError("condition_order must contain each result condition exactly once")
    if not 0 <= fdr_cutoff <= 1:
        raise ValueError("fdr_cutoff must be between 0 and 1")
    if p_type is None:
        resolved_p_type = "nominal" if pval_col is not None else "adj"
    else:
        resolved_p_type = _normalize_p_type(p_type)
    if rank_by not in {"min_fdr", "min_pval"}:
        raise ValueError("rank_by currently supports only 'min_fdr' (or 'min_pval')")
    caps = top_n.values() if isinstance(top_n, Mapping) else [top_n]
    if any(
        x is not None and (isinstance(x, bool) or not isinstance(x, int) or x < 0) for x in caps
    ):
        raise ValueError("top_n caps must be nonnegative integers or None")
    has_nes_flags = []
    for condition in order:
        value = results[condition]
        frames = value.items() if isinstance(value, Mapping) else [(None, value)]
        for _, frame in frames:
            if frame is None or frame.empty:
                continue
            if not isinstance(frame, pd.DataFrame):
                raise TypeError("Each enrichment result must be a pandas DataFrame")
            has_nes_flags.append("NES" in frame.columns)
    if analysis_type == "auto":
        if has_nes_flags and any(has_nes_flags) and not all(has_nes_flags):
            raise ValueError(
                "Cannot mix signed GSEA (with NES) and unsigned ORA (without NES) tables"
            )
        resolved_type = "ora" if (has_nes_flags and not any(has_nes_flags)) else "gsea"
    else:
        resolved_type = analysis_type
    records, provenance, species, cases = [], {}, set(), set()
    for condition in order:
        value = results[condition]
        frames = value.items() if isinstance(value, Mapping) else [(None, value)]
        for explicit_db, frame in frames:
            if frame is None or frame.empty:
                continue
            if not isinstance(frame, pd.DataFrame):
                raise TypeError("Each enrichment result must be a pandas DataFrame")
            if frame.attrs.get("organism"):
                species.add(frame.attrs["organism"])
            if frame.attrs.get("gene_case"):
                cases.add(frame.attrs["gene_case"])

            def col(choices, columns=frame.columns):
                return next((c for c in choices if c in columns), None)

            id_col = col(["term_id", "Term", "ID"])
            if resolved_p_type == "nominal":
                if pval_col is not None:
                    fdr_col = pval_col if pval_col in frame.columns else None
                else:
                    fdr_col = col(
                        [
                            "pvalue",
                            "P-value",
                            "NOM p-val",
                            "p_val",
                            "pval",
                            "P.Value",
                            "p_value",
                            "p",
                        ]
                    )
                if resolved_type == "gsea":
                    if not id_col or not fdr_col or "NES" not in frame:
                        raise ValueError(
                            "GSEA with p_type='nominal' requires stable Term/term_id, NES and a nominal p-value column (e.g. pvalue, NOM p-val, P-value)"
                        )
                elif not id_col or not fdr_col:
                    raise ValueError(
                        "ORA with p_type='nominal' requires stable Term/term_id and a nominal p-value column (e.g. pvalue, P-value)"
                    )
            else:
                fdr_col = col(["FDR", "p.adjust", "padj", "FDR q-val"])
                if resolved_type == "gsea":
                    if not id_col or not fdr_col or "NES" not in frame:
                        raise ValueError(
                            "GSEA requires stable Term/term_id, NES and FDR/p.adjust columns"
                        )
                elif not id_col or not fdr_col:
                    raise ValueError("ORA requires stable Term/term_id and FDR/p.adjust columns")
            db_col = col(["database", "Database"])
            fallback_db = _database(frame, explicit_db) if not db_col else None
            name_col = col(["term_name", "Description", "Term"])
            lead_col = col(["leading_edge_genes", "leading_edge", "Lead_genes", "Genes", "geneID"])
            size_col = col(
                ["gene_set_size", "TermSize", "Size", "Count"]
                if resolved_type == "ora"
                else ["gene_set_size", "TermSize", "Size"]
            )
            seen_databases = set()
            for _, row in frame.iterrows():
                db = row[db_col] if db_col else fallback_db
                term = row[id_col]
                if pd.isna(db) or pd.isna(term) or not str(db).strip() or not str(term).strip():
                    raise ValueError("Database and term IDs must be nonempty")
                db, term = str(db), str(term)
                if explicit_db is not None and db != str(explicit_db):
                    raise ValueError("Nested database key conflicts with database column")
                fdr = np.nan if pd.isna(row[fdr_col]) else float(row[fdr_col])
                if resolved_type == "gsea":
                    nes = np.nan if pd.isna(row.NES) else float(row.NES)
                    if np.isinf(nes) or np.isinf(fdr) or (np.isfinite(fdr) and not 0 <= fdr <= 1):
                        raise ValueError("NES must be finite or missing and FDR must be in [0, 1]")
                    if np.isnan(nes) or np.isnan(fdr):
                        status, reason = "Missing", "missing_statistic"
                    elif fdr > fdr_cutoff:
                        status, reason = "Not significant", ""
                    elif nes == 0:
                        raise ValueError(
                            "NES=0 with significant FDR cannot be assigned a signed enrichment state"
                        )
                    else:
                        status, reason = ("Positive" if nes > 0 else "Negative"), ""
                else:
                    nes = np.nan
                    if np.isinf(fdr) or (np.isfinite(fdr) and not 0 <= fdr <= 1):
                        raise ValueError("FDR must be in [0, 1] or missing")
                    if np.isnan(fdr):
                        status, reason = "Missing", "missing_statistic"
                    elif fdr > fdr_cutoff:
                        status, reason = "Not significant", ""
                    else:
                        status, reason = "Enriched", ""
                name = row[name_col] if name_col else term
                if pd.isna(name) or not str(name).strip():
                    name = term
                records.append(
                    (
                        db,
                        term,
                        str(name),
                        condition,
                        nes,
                        fdr,
                        row[size_col] if size_col else np.nan,
                        _genes(row[lead_col]) if lead_col else frozenset(),
                        status,
                        reason,
                    )
                )
                if db not in seen_databases:
                    provenance.setdefault(db, []).append(
                        deepcopy(frame.attrs.get("gene_set_info", {}))
                    )
                    seen_databases.add(db)
    if len(species) > 1 or (organism and species and organism not in species):
        raise ValueError("Mixed organisms are not supported in one comparison")
    if len(cases) > 1:
        raise ValueError("Inconsistent gene_case metadata; normalize gene identifiers explicitly")
    columns = [
        "database",
        "term_id",
        "term_name",
        "condition",
        "NES",
        "FDR",
        "gene_set_size",
        "leading_edge_genes",
        "status",
        "missing_reason",
    ]
    raw = pd.DataFrame(records, columns=columns)
    if raw.duplicated(["database", "term_id", "condition"]).any():
        raise ValueError("Duplicate (database, term_id, condition); resolve duplicates explicitly")
    keys = sorted(set(zip(raw.database, raw.term_id)))
    full_index = pd.MultiIndex.from_tuples(
        [(d, t, c) for d, t in keys for c in order], names=["database", "term_id", "condition"]
    )
    full = raw.set_index(["database", "term_id", "condition"]).reindex(full_index).reset_index()
    absent = full.status.isna()
    full.loc[absent, "status"] = "Missing"
    full.loc[absent, "missing_reason"] = "not_returned"
    if len(full):
        full["term_name"] = full.groupby(["database", "term_id"]).term_name.transform(
            lambda x: x.ffill().bfill()
        )
    if len(full):
        full["gene_set_size"] = full.groupby(["database", "term_id"]).gene_set_size.transform(
            lambda values: values.ffill().bfill()
        )
    full["leading_edge_genes"] = full.leading_edge_genes.map(_genes)
    annotated = {}
    for db in sorted({k[0] for k in keys}):
        supplied = (gene_sets or {}).get(db)
        if supplied is not None:
            if isinstance(supplied, str):
                if organism is None and not species:
                    raise ValueError("Provide organism when loading named/GMT gene sets")
                resolved_species = organism or next(iter(species))
                supplied, _, _ = _load_gene_sets(
                    _resolve_gene_set_name(supplied, "scatrans", resolved_species),
                    organism=resolved_species,
                    verbose=False,
                )
            if not isinstance(supplied, Mapping):
                raise TypeError("gene_sets[database] must be a term mapping or library/GMT name")
            annotated.update({(db, str(t)): _genes(gs) for t, gs in supplied.items()})
    for key, gs in (gene_sets or {}).items():
        if isinstance(key, tuple) and len(key) == 2:
            annotated[tuple(map(str, key))] = _genes(gs)
    full["gene_set"] = [
        annotated.get((d, t), frozenset()) for d, t in zip(full.database, full.term_id)
    ]
    full["gene_set_size"] = [
        len(annotated[(d, t)]) if (d, t) in annotated else size
        for d, t, size in zip(full.database, full.term_id, full.gene_set_size)
    ]
    ranked = (
        full.groupby(["database", "term_id"], sort=True)
        .agg(
            min_fdr=("FDR", "min"),
            significant=("status", lambda x: x.isin(SIGNIFICANT_STATES).any()),
            term_name=("term_name", "first"),
        )
        .reset_index()
    )
    if term_filter is not None:
        ranked["term_rank"] = [
            _match_term_rank(d, t, n_val, term_filter)
            for d, t, n_val in zip(ranked.database, ranked.term_id, ranked.term_name)
        ]
        ranked = ranked.loc[ranked.term_rank.notna()].sort_values(
            ["term_rank", "min_fdr", "database", "term_id"], kind="stable", na_position="last"
        )
    else:
        if not include_nonsignificant:
            ranked = ranked.loc[ranked.significant.astype(bool)]
        ranked = ranked.sort_values(
            ["min_fdr", "database", "term_id"], kind="stable", na_position="last"
        )
    if isinstance(top_n, Mapping):
        counts, selected = {}, []
        for row in ranked.itertuples():
            family = _database_family(row.database)
            bucket = row.database if row.database in top_n else family
            cap = top_n.get(bucket)
            if cap is None or counts.get(bucket, 0) < cap:
                selected.append((row.database, row.term_id))
                counts[bucket] = counts.get(bucket, 0) + 1
    else:
        selected = list(zip(ranked.database, ranked.term_id))[:top_n]
    idx = pd.MultiIndex.from_tuples(selected, names=["database", "term_id"])
    selected_set = set(selected)
    table = full.loc[
        np.array([(d, t) in selected_set for d, t in zip(full.database, full.term_id)], dtype=bool)
    ].copy()

    def matrix(column):
        return table.pivot(
            index=["database", "term_id"], columns="condition", values=column
        ).reindex(index=idx, columns=order)

    nes, fdr, status = matrix("NES"), matrix("FDR"), matrix("status")
    trajectories = pd.DataFrame(
        [(*key, tuple(status.loc[key]), _pattern(tuple(status.loc[key]))) for key in selected],
        columns=["database", "term_id", "trajectory", "pattern"],
    )
    metadata = {
        "analysis_type": resolved_type,
        "fdr_cutoff": fdr_cutoff,
        "p_type": resolved_p_type,
        "terms": list(term_filter) if term_filter is not None else None,
        "top_n": deepcopy(top_n),
        "rank_by": rank_by,
        "include_nonsignificant": include_nonsignificant,
        "organism": organism or next(iter(species), None),
        "gene_set_provenance": provenance,
        "n_available": len(keys),
        "n_selected": len(selected),
    }
    out = EnrichmentComparison(
        table, full, annotated, nes, fdr, status, trajectories, tuple(order), metadata
    )
    if resolved_type == "ora" and not annotated and "gene_set_mode" not in network_kwargs:
        network_kwargs = dict(network_kwargs, gene_set_mode="leading_edge")
    if network_kwargs and not build_network:
        warnings.warn(
            "Network options are stored for later map construction", UserWarning, stacklevel=2
        )
        out.metadata["network_defaults"] = network_kwargs
    return out.with_network(**network_kwargs) if build_network else out


@dataclass
class TemporalEnrichmentResult:
    """Existing DE outputs, complete GSEA tables, comparison, and design metadata."""

    de_results: object
    enrichment_results: dict
    comparison: EnrichmentComparison
    metadata: dict


def run_temporal_enrichment(
    adata,
    *,
    time_col,
    groupby,
    target_group,
    reference_group,
    gene_sets,
    organism,
    sample_col=None,
    condition_order=None,
    n_pseudo_replicates=3,
    seed=42,
    score_column="logFC",
    de_kwargs=None,
    gsea_kwargs=None,
    comparison_kwargs=None,
):
    """Compose existing sample-level DE and GSEA for whole-population timepoints.

    ``gene_sets`` maps database labels to library names/GMTs or gene-set dicts.
    Real biological sample IDs take precedence whenever sample_col is supplied.
    With sample_col=None, random pseudo-replicates are generated independently
    within time x treatment strata, for exploratory analysis only. The input
    AnnData is copied. Real but insufficient replicates never trigger fallback.
    This wrapper supports independent, unpaired groups; use the lower-level DE
    interface for paired/adjusted designs and pass its GSEA tables to preparation.
    Raw counts must be supplied to DE (e.g. de_kwargs={'counts': 'counts'}).
    """
    from ..tl.compare import compare_de_across_groups
    from ..tl.design import assign_pseudo_replicates
    from ._data import _resolve_gene_set_name
    from .gsea import run_gsea

    if not isinstance(gene_sets, Mapping) or not gene_sets:
        raise ValueError("gene_sets must map database labels to libraries or term mappings")
    if organism not in {"human", "mouse"}:
        raise ValueError("organism must be 'human' or 'mouse'")
    required = [time_col, groupby] + ([sample_col] if sample_col is not None else [])
    for col in required:
        if col not in adata.obs or adata.obs[col].isna().any():
            raise ValueError(f"Missing column or missing values in {col!r}")
    if target_group == reference_group:
        raise ValueError("target_group and reference_group must differ")
    work = adata[adata.obs[groupby].isin([target_group, reference_group])].copy()
    order = (
        list(pd.unique(work.obs[time_col])) if condition_order is None else list(condition_order)
    )
    if len(order) < 2 or len(set(map(str, order))) != len(order):
        raise ValueError("At least two distinct timepoints are required")
    work = work[work.obs[time_col].isin(order)].copy()
    for condition in order:
        sub = work.obs[work.obs[time_col] == condition]
        if set(sub[groupby]) != {target_group, reference_group}:
            raise ValueError(f"Both treatment groups are required at timepoint {condition!r}")
    options = dict(de_kwargs or {})
    reserved = {"sample_col", "groupby", "target_group", "reference_group", "use_pseudobulk"}
    if reserved & options.keys():
        raise ValueError(
            f"Set {sorted(reserved & options.keys())} through wrapper arguments, not de_kwargs"
        )
    if (
        options.get("paired_replicates")
        or options.get("use_mixed_model")
        or options.get("use_memento_de")
    ):
        raise ValueError(
            "This wrapper uses unpaired pseudobulk; prepare paired/custom DE separately"
        )
    replicate_type = "biological" if sample_col is not None else "pseudo"
    if sample_col is None:
        warnings.warn(
            "No sample_col: using random pseudo-replicates for exploratory rankings only; "
            "these do not estimate biological replicate variability",
            UserWarning,
            stacklevel=2,
        )
        # Integer strata avoid ambiguous concatenation of time/group labels.
        strata = pd.MultiIndex.from_frame(work.obs[[time_col, groupby]])
        group_key, pseudo_key = "_scatrans_temporal_stratum", "_scatrans_temporal_replicate"
        if group_key in work.obs or pseudo_key in work.obs:
            raise ValueError("Reserved temporal pseudoreplicate columns already exist")
        work.obs[group_key] = pd.factorize(strata)[0].astype(str)
        assign_pseudo_replicates(
            work,
            groupby=group_key,
            n_replicates=n_pseudo_replicates,
            key_added=pseudo_key,
            random_state=seed,
        )
        sample_col = pseudo_key
    else:
        # An individual cannot belong to both treatment arms in the unpaired model.
        if work.obs.groupby(sample_col, observed=True)[groupby].nunique().gt(1).any():
            raise ValueError(
                "Sample IDs span treatment arms; paired/crossover designs require explicit modeling"
            )
        for condition in order:
            sub = work.obs[work.obs[time_col] == condition]
            if sub.groupby(groupby, observed=True)[sample_col].nunique().min() < 2:
                raise ValueError(
                    f"Insufficient independent samples at {condition!r}; no pseudo-replicate fallback"
                )
    options.update(use_pseudobulk=True, sample_col=sample_col)
    options.setdefault("pseudobulk_de_backend", "pydeseq2")
    de = compare_de_across_groups(
        work,
        split_by=time_col,
        groupby=groupby,
        target_group=target_group,
        reference_group=reference_group,
        groups=order,
        de_kwargs=options,
        raise_on_error=True,
    )
    gsea_options = dict(gsea_kwargs or {})
    if {"organism", "gene_sets", "score_column", "seed"} & gsea_options.keys():
        raise ValueError("organism, gene_sets, score_column and seed are wrapper arguments")
    loaded, source_info, descriptions = {}, {}, {}
    for database, source in gene_sets.items():
        resolved = (
            _resolve_gene_set_name(source, "scatrans", organism)
            if isinstance(source, str)
            else source
        )
        mapping, desc, info = _load_gene_sets(
            resolved, organism=organism, verbose=False, gene_case=gsea_options.get("gene_case")
        )
        loaded[database], source_info[database], descriptions[database] = mapping, info, desc
    results = {}
    for condition in order:
        name = str(condition)
        results[name] = {}
        for database, mapping in loaded.items():
            # Full DE results, never the filtered up/down subsets.
            frame = run_gsea(
                de.results[name],
                gene_sets=mapping,
                organism=organism,
                score_column=score_column,
                seed=seed,
                **gsea_options,
            )
            if "Term" in frame and descriptions[database]:
                frame["Description"] = frame.Term.map(descriptions[database]).fillna(frame.Term)
            frame.attrs["temporal_gene_set_source"] = source_info[database]
            frame.attrs["replicate_type"] = replicate_type
            results[name][database] = frame
    comp_options = dict(comparison_kwargs or {})
    if {"gene_sets", "condition_order", "organism"} & comp_options.keys():
        raise ValueError("gene_sets, condition_order and organism are wrapper arguments")
    comparison = prepare_comparative_enrichment(
        results,
        condition_order=list(map(str, order)),
        gene_sets=loaded,
        organism=organism,
        **comp_options,
    )
    meta = {
        "replicate_type": replicate_type,
        "sample_col": sample_col,
        "seed": seed,
        "n_pseudo_replicates": n_pseudo_replicates if replicate_type == "pseudo" else None,
        "time_col": time_col,
        "groupby": groupby,
        "target_group": target_group,
        "reference_group": reference_group,
        "organism": organism,
        "sample_counts": work.obs.groupby([time_col, groupby], observed=True)[sample_col]
        .nunique()
        .to_dict(),
    }
    comparison.metadata["design"] = meta
    return TemporalEnrichmentResult(de, results, comparison, meta)
