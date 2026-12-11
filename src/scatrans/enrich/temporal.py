"""Shared, identity-preserving preparation for comparative GSEA plots.

No differential expression or enrichment tests are performed here. Database and
term ID, never display names, define pathway identity. See the temporal guide.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._data import _load_gene_sets, _resolve_gene_set_name

STATES = ("Positive", "Negative", "Not significant", "Missing")
ALL_STATES = ("Positive", "Negative", "Enriched", "Not significant", "Missing")
SIGNIFICANT_STATES = ("Positive", "Negative", "Enriched")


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
        seed=42,
        module_names=None,
    ):
        """Return a copy with a fixed weighted network, modules and layout.

        Annotated sets are mandatory by default. Leading-edge mode explicitly
        uses the union across conditions. Louvain requires optional networkx;
        Leiden requires igraph and leidenalg. No algorithm fallback is used.
        Top-k retains an undirected edge if either endpoint selects it.
        ``outer_cutoff`` (inspired by aPEAR) prunes inter-module edges below a
        higher similarity threshold after clustering so modules separate cleanly.
        ``module_label_by`` selects how each module's representative pathway is
        chosen: ``'strength'`` (default), ``'pagerank'`` (aPEAR-style PageRank
        centrality within each module), ``'fdr'``/``'pval'``, or ``'nes'``.
        """
        if similarity not in {"jaccard", "overlap"}:
            raise ValueError("similarity must be 'jaccard' or 'overlap'")
        if gene_set_mode not in {"annotated", "leading_edge"}:
            raise ValueError("gene_set_mode must be 'annotated' or 'leading_edge'")
        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1")
        if outer_cutoff is not None and not 0 <= outer_cutoff <= 1:
            raise ValueError("outer_cutoff must be between 0 and 1, or None")
        label_by_norm = str(module_label_by).lower().strip()
        if label_by_norm in {"pval", "p_val", "pvalue"}:
            label_by_norm = "fdr"
        if label_by_norm not in {"strength", "pagerank", "fdr", "nes"}:
            raise ValueError("module_label_by must be 'strength', 'pagerank', 'fdr', or 'nes'")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        if cluster_method not in {None, "none", "louvain", "leiden"}:
            raise ValueError("cluster_method must be 'louvain', 'leiden', or None")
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
        sim = np.zeros((n, n))
        for i in range(n):
            sim[i, i] = 1
            for j in range(i):
                denominator = (
                    len(sets[i] | sets[j])
                    if similarity == "jaccard"
                    else min(len(sets[i]), len(sets[j]))
                )
                sim[i, j] = sim[j, i] = len(sets[i] & sets[j]) / denominator if denominator else 0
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
            if cluster_method == "leiden":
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
        names = self.term_table.drop_duplicates(["database", "term_id"]).set_index(
            ["database", "term_id"]
        )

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
            label = (module_names or {}).get(
                module_id, names.loc[keys[representative], "term_name"]
            )
            for i in members:
                records.append((*keys[i], module_id, label, i == representative, strength[i]))
        out.module_table = pd.DataFrame(
            records,
            columns=[
                "database",
                "term_id",
                "module_id",
                "module_name",
                "representative",
                "strength",
            ],
        )
        from ..pl._enrichment import _spring_layout

        positions = _spring_layout(n, pairs, weights, seed=seed)
        # Pack disconnected components rather than leaving isolated terms far
        # outside the connected network. Preserve each component's fixed layout.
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
            columns = int(np.ceil(np.sqrt(len(components))))
            largest = len(components[0])
            for number, component in enumerate(components):
                coords = positions[component]
                coords = coords - coords.mean(axis=0)
                extent = max(float(np.ptp(coords, axis=0).max()), 1e-9)
                coords = coords / extent * np.sqrt(len(component) / largest)
                center = np.array([number % columns, -(number // columns)]) * 1.8
                positions[component] = coords + center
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
            "seed": seed,
        }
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
