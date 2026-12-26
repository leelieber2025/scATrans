"""scatrans.tl.pipeline — internal package module."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping
from typing import Any, ClassVar

import anndata as ad
import numpy as np
import pandas as pd

from .._utils import (
    _normalize_group_label,
)
from ..qc import regime_diagnosis
from ._common import (
    _PERM_FDR_MIN_SUCCESS,
    VERSION,
)
from .active import active_score
from .adaptive import add_adaptive_score
from .bias import add_abundance_normalized_residual
from .de import differential_expression
from .filter import filter_active_genes
from .mechanism import annotate_mechanism_class

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _usable_gene_length_mask(series: Any) -> pd.Series:
    """True where gene_length is finite and > 0 (Huber valid_feat requirement)."""
    gl = pd.to_numeric(series, errors="coerce")
    return gl.notna() & (gl > 0)


def _fill_missing_gene_features_from_bundle(adata: Any, organism: str) -> None:
    """Fill only missing / non-positive gene_length (and missing intron) from bundled tables.

    Never overwrites existing usable (length > 0) values — safe for partial GTF
    feature tables that would otherwise block full auto-attach.
    """
    from ..pp_bias import add_gene_features

    # Snapshot usable lengths before full attach (add_gene_features rewrites columns).
    old_gl = (
        pd.to_numeric(adata.var["gene_length"], errors="coerce")
        if "gene_length" in adata.var.columns
        else pd.Series(np.nan, index=adata.var_names)
    )
    old_intr = (
        pd.to_numeric(adata.var["intron_number"], errors="coerce")
        if "intron_number" in adata.var.columns
        else pd.Series(np.nan, index=adata.var_names)
    )
    usable = _usable_gene_length_mask(old_gl)

    add_gene_features(adata, organism=organism)

    new_gl = pd.to_numeric(adata.var["gene_length"], errors="coerce")
    new_intr = pd.to_numeric(adata.var["intron_number"], errors="coerce")
    # Restore user/GTF positive lengths; fill elsewhere from bundle.
    merged_gl = new_gl.copy()
    merged_gl.loc[usable] = old_gl.loc[usable]
    adata.var["gene_length"] = merged_gl

    # Keep prior intron where present; fill NaN from bundle.
    merged_intr = new_intr.copy()
    prior_intr = old_intr.notna()
    merged_intr.loc[prior_intr] = old_intr.loc[prior_intr]
    adata.var["intron_number"] = merged_intr


def _maybe_add_gene_features(adata: Any, organism: str) -> Any:
    """Attach / complete bundled gene features for bias correction.

    Semantics:
    - If either column is absent, or no gene has *usable* length (finite, > 0)
      and a finite intron → full ``add_gene_features`` attach.
    - If usable length coverage is low (< 50% of genes) → fill missing/zero
      lengths from the bundled table **without overwriting** existing length > 0
      (partial GTF tables often leave most genes without usable length).
    - If coverage is adequate but some genes lack length → log only; active_score
      excludes them via ``valid_feat`` (``gene_length > 0``).
    """
    has_length = "gene_length" in adata.var.columns
    has_intron = "intron_number" in adata.var.columns
    if not has_length or not has_intron:
        from ..pp_bias import add_gene_features

        add_gene_features(adata, organism=organism)
        logger.info("Attached bundled gene features (organism=%s) for bias correction.", organism)
        return adata

    gl = pd.to_numeric(adata.var["gene_length"], errors="coerce")
    intr = pd.to_numeric(adata.var["intron_number"], errors="coerce")
    usable = _usable_gene_length_mask(gl)
    n_genes = max(int(adata.n_vars), 1)
    n_usable = int(usable.sum())
    frac = n_usable / n_genes

    if n_usable == 0 or not intr.notna().any():
        from ..pp_bias import add_gene_features

        add_gene_features(adata, organism=organism)
        logger.info(
            "Attached bundled gene features (organism=%s): no usable gene_length > 0 "
            "was present on the object.",
            organism,
        )
        return adata

    if frac < 0.5:
        logger.warning(
            "gene features: only %.1f%% of genes have usable gene_length > 0 "
            "(%d/%d). Filling missing/non-positive lengths from bundled features "
            "(organism=%s) without overwriting existing positive lengths. "
            "Partial GTF tables alone leave most genes out of Huber fit.",
            100.0 * frac,
            n_usable,
            n_genes,
            organism,
        )
        _fill_missing_gene_features_from_bundle(adata, organism)
        return adata

    n_bad = n_genes - n_usable
    if n_bad > 0:
        logger.info(
            "gene features: %d/%d genes lack usable gene_length > 0; "
            "they are excluded from Huber bias correction (valid_feat).",
            n_bad,
            n_genes,
        )
    return adata


def _resolve_simple_backend_kwargs(
    adata: Any,
    groupby: str,
    target_group: str,
    reference_group: str,
    sample_col: str | None,
) -> dict[str, Any]:
    """Pick pseudobulk vs single-cell defaults from replicate structure."""
    kwargs: dict[str, Any] = {
        "de_method": "wilcoxon",
        "use_pseudobulk": False,
        "sample_col": None,
        "pseudobulk_de_backend": "pydeseq2",
    }
    if sample_col and sample_col in adata.obs.columns:
        norm_groups = adata.obs[groupby].map(_normalize_group_label)
        t_mask = norm_groups == _normalize_group_label(target_group)
        r_mask = norm_groups == _normalize_group_label(reference_group)
        n_s_t = int(adata.obs.loc[t_mask, sample_col].nunique())
        n_s_r = int(adata.obs.loc[r_mask, sample_col].nunique())
        if min(n_s_t, n_s_r) >= 3:
            kwargs.update(
                {
                    "use_pseudobulk": True,
                    "sample_col": sample_col,
                    "de_method": "t-test_overestim_var",
                }
            )
            logger.info(
                "Simple path: detected >=3 samples per group — using pseudobulk + PyDESeq2."
            )
        else:
            logger.info(
                "Simple path: few samples per group (target=%d, reference=%d) — "
                "using single-cell Wilcoxon DE.",
                n_s_t,
                n_s_r,
            )
    return kwargs


def active_score_simple(
    adata_input: Any,
    groupby: str = "condition",
    target_group: str = "Disease",
    reference_group: str = "Control",  # convenience defaults (distinct from core active_score)
    sample_col: str | None = None,
    organism: str = "mouse",
    *,
    gamma_method: str | None = None,
    residual_scale: str = "log",
    layer_size_factors: bool = True,
    contrast_midpoint: float = 0.5,
    min_unspliced_counts: int | None = None,
    min_spliced_counts: int | None = None,
    stratify_by: str | None = None,
    paired_replicates: bool = False,
    pb_use_total_for_x: bool = False,
    kb_include_ambiguous: bool = True,
    show_plot: bool = False,
    copy_input: bool = True,
    pydeseq2_min_counts: int = 10,
    _skip_de: bool = False,
) -> tuple[ad.AnnData, pd.DataFrame, pd.DataFrame]:
    """
    Thin wrapper around :func:`active_score` with a short parameter list.

    Prefer :func:`partition_de_by_mechanism` for the DE-to-mechanism path.

    Wraps :func:`active_score` with defaults:

    - ``target_group="Disease"``, ``reference_group="Control"``
    - heuristic mode, no permutation
    - bundled gene features attached when missing
    - pseudobulk + PyDESeq2 when ``sample_col`` has at least 3 replicates per
      group; otherwise single-cell Wilcoxon DE

    When the auto-selected backend uses pseudobulk, aggregation is internal:
    the returned AnnData stays cell-level. Sample-level summary is in
    ``adata.uns["scatrans"]["pseudobulk_obs"]``.

    For full control (permutation, advanced mode, mixed models, etc.) use
    :func:`active_score` directly.

    copy_input : bool, default True
        If True, isolate a working copy before attaching gene features or DE.
        If False, still isolates before mutation so the caller's AnnData is not
        modified (same contract as :func:`active_score`).
    """
    # Always isolate before _maybe_add_gene_features (writes .var) so copy_input=False
    # does not pollute the caller's feature columns.
    adata = adata_input.copy()
    if not copy_input:
        logger.info(
            "active_score_simple(copy_input=False): still isolating a working copy "
            "before attaching gene features / DE so the caller's AnnData is unchanged."
        )
    _maybe_add_gene_features(adata, organism)
    backend = _resolve_simple_backend_kwargs(
        adata, groupby, target_group, reference_group, sample_col
    )
    return active_score(
        adata,
        groupby=groupby,
        target_group=target_group,
        reference_group=reference_group,
        mode="heuristic",
        gamma_method=gamma_method,
        residual_scale=residual_scale,
        layer_size_factors=layer_size_factors,
        contrast_midpoint=contrast_midpoint,
        min_unspliced_counts=min_unspliced_counts,
        min_spliced_counts=min_spliced_counts,
        stratify_by=stratify_by,
        paired_replicates=paired_replicates,
        pb_use_total_for_x=pb_use_total_for_x,
        kb_include_ambiguous=kb_include_ambiguous,
        use_permutation=False,
        show_plot=show_plot,
        copy_input=False,
        pydeseq2_min_counts=pydeseq2_min_counts,
        _skip_de=_skip_de,
        **backend,
    )


def differential_expression_simple(
    adata_input: Any,
    groupby: str = "condition",
    target_group: str = "Disease",
    reference_group: str = "Control",
    sample_col: str | None = None,
    *,
    copy_input: bool = True,
    pydeseq2_min_counts: int = 10,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """
    Minimal-parameter differential expression (no velocity layers required).

    Same backend auto-selection as :func:`active_score_simple`.
    For Memento, mixed models, or custom preprocess use :func:`differential_expression`.

    When the auto-selected backend uses pseudobulk, aggregation is internal:
    the returned AnnData stays cell-level. Sample-level summary is in
    ``adata.uns["scatrans"]["pseudobulk_obs"]``.
    """
    # Isolate so DE never mutates the caller's object (labels / preprocess).
    adata = adata_input.copy()
    if not copy_input:
        logger.info(
            "differential_expression_simple(copy_input=False): still isolating a "
            "working copy so the caller's AnnData is unchanged."
        )
    backend = _resolve_simple_backend_kwargs(
        adata, groupby, target_group, reference_group, sample_col
    )
    return differential_expression(
        adata,
        groupby=groupby,
        target_group=target_group,
        reference_group=reference_group,
        copy_input=False,
        pydeseq2_min_counts=pydeseq2_min_counts,
        **backend,
    )


_PIPELINE_READONLY_MSG = "PipelineResult is read-only; use result.to_dict() for a mutable copy"


class PipelineResult(dict):
    """Structured result of :func:`run_default_pipeline`.

    A **read-only** :class:`dict` subclass so legacy code keeps working:

    - ``isinstance(result, dict)`` is ``True``
    - ``result["candidates"]``, ``for k in result``, ``dict(result)``, ``{**result}``
    - attribute access: ``result.candidates`` (same keys)

    Mutation is blocked, including C-level dict paths that bypass a plain
    Python ``__setitem__`` override:

    - item / attribute assignment, ``update`` / ``pop`` / ``clear`` / ``setdefault``
    - in-place merge ``result |= other`` (``__ior__``)
    - ``result.copy()`` returns a **mutable** plain ``dict`` (same as
      :meth:`to_dict`); ``copy.copy(result)`` returns another read-only
      :class:`PipelineResult`
    - ``result | other`` returns a **new mutable** ``dict`` (does not mutate
      ``result`` and does not silently drop attribute access — callers that need
      ``.candidates`` should keep the original or rebuild a ``PipelineResult``)

    Nested values such as ``backend`` / ``meta`` dicts are still plain dicts.
    ``copy.deepcopy`` / pickle reconstruct via :meth:`__init__`.
    """

    _KEYS: ClassVar[tuple[str, ...]] = (
        "adata",
        "significant",
        "all_results",
        "candidates",
        "enrichment",
        "filter_preset",
        "backend",
        "meta",
    )

    __slots__ = ("_readonly",)

    def __init__(
        self,
        adata: Any,
        significant: pd.DataFrame,
        all_results: pd.DataFrame,
        candidates: pd.DataFrame,
        enrichment: pd.DataFrame | None,
        filter_preset: str,
        backend: dict[str, Any],
        meta: dict[str, Any] | None = None,
    ) -> None:
        object.__setattr__(self, "_readonly", False)
        super().__init__(
            adata=adata,
            significant=significant,
            all_results=all_results,
            candidates=candidates,
            enrichment=enrichment,
            filter_preset=filter_preset,
            backend=backend,
            meta={} if meta is None else meta,
        )
        object.__setattr__(self, "_readonly", True)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}") from exc

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_readonly":
            object.__setattr__(self, name, value)
            return
        if getattr(self, "_readonly", False):
            raise TypeError(_PIPELINE_READONLY_MSG)
        object.__setattr__(self, name, value)

    def __setitem__(self, key: str, value: Any) -> None:  # type: ignore[override]
        if getattr(self, "_readonly", False):
            raise TypeError(_PIPELINE_READONLY_MSG)
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:  # type: ignore[override]
        raise TypeError(_PIPELINE_READONLY_MSG)

    def clear(self) -> None:  # type: ignore[override]
        raise TypeError(_PIPELINE_READONLY_MSG)

    def pop(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        raise TypeError(_PIPELINE_READONLY_MSG)

    def popitem(self) -> Any:  # type: ignore[override]
        raise TypeError(_PIPELINE_READONLY_MSG)

    def setdefault(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        raise TypeError(_PIPELINE_READONLY_MSG)

    def update(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        raise TypeError(_PIPELINE_READONLY_MSG)

    def __ior__(self, other: Any) -> PipelineResult:  # type: ignore[override,misc]
        # dict.__ior__ is C-level and would otherwise mutate in place silently.
        raise TypeError(_PIPELINE_READONLY_MSG)

    def __or__(self, other: Any) -> dict[str, Any]:  # type: ignore[override]
        """Return a **new mutable** ``dict`` (``self`` is unchanged)."""
        if not isinstance(other, Mapping):
            return NotImplemented
        return {**self, **dict(other)}

    def __ror__(self, other: Any) -> dict[str, Any]:  # type: ignore[override]
        if not isinstance(other, Mapping):
            return NotImplemented
        return {**dict(other), **self}

    def copy(self) -> dict[str, Any]:  # type: ignore[override]
        """Mutable shallow :class:`dict` copy (alias of :meth:`to_dict`).

        Note: this differs from ``copy.copy(self)``, which returns another
        read-only :class:`PipelineResult` via :meth:`__copy__`.
        """
        return self.to_dict()

    def __copy__(self) -> PipelineResult:
        """Shallow copy that stays a read-only :class:`PipelineResult`."""
        return PipelineResult(**{k: self[k] for k in self._KEYS})

    def __deepcopy__(self, memo: dict[int, Any]) -> PipelineResult:
        """Deep copy via ``__init__`` (avoids frozen ``__setitem__`` during rebuild)."""
        import copy as _copy

        if id(self) in memo:
            return memo[id(self)]
        kwargs = {k: _copy.deepcopy(self[k], memo) for k in self._KEYS}
        new = PipelineResult(**kwargs)
        memo[id(self)] = new
        return new

    def __reduce__(self) -> tuple[type, tuple[Any, ...]]:
        """Pickle via constructor args (all protocols / joblib).

        ``__reduce__`` is the sole serialization path: once defined, pickle
        never calls ``__getstate__`` / ``__setstate__``, so those hooks are
        intentionally absent (``copy.deepcopy`` uses ``__deepcopy__``).
        """
        return (type(self), tuple(self[k] for k in self._KEYS))

    def to_dict(self) -> dict[str, Any]:
        """Shallow mutable :class:`dict` copy of the result fields."""
        return dict(self)

    def summary(self) -> dict[str, Any]:
        """Compact counts for logging and quick inspection."""
        enrichment = self["enrichment"]
        n_enrich = None if enrichment is None else int(len(enrichment))
        return {
            "n_significant": int(len(self["significant"])),
            "n_candidates": int(len(self["candidates"])),
            "n_all_results": int(len(self["all_results"])),
            "n_enrichment_terms": n_enrich,
            "filter_preset": self["filter_preset"],
            "backend": dict(self["backend"]),
        }


def run_default_pipeline(
    adata_input: Any,
    groupby: str = "condition",
    target_group: str = "Disease",
    reference_group: str = "Control",  # convenience defaults; always prefer explicit values
    sample_col: str | None = None,
    organism: str = "mouse",
    *,
    run_go_enrichment: bool = True,
    gene_sets: str = "GO_Biological_Process",
    filter_preset: str | None = None,
    show_plot: bool = False,
    bias_method: str | None = None,
    adaptive_weighting: bool = False,
    adaptive_anchor: Any = "de",
    select_by: str = "de",
    annotate_mechanism: bool = False,
) -> PipelineResult:
    """
    Convenience pipeline: score → filter → optional enrichment.

    .. note::
       Prefer :func:`~scatrans.tl.partition_de_by_mechanism` for the
       DE → mechanism path. The composite ``select_by="composite"`` ranking
       here is **deprecated** (it mixes the DE and proxy legs and does not
       out-discover DE); use ``partition_de_by_mechanism`` or
       ``select_by="de", annotate_mechanism=True``.

    Steps: active scoring → ``filter_active_genes`` → optional GO enrichment.
    Uses "Disease"/"Control" convenience defaults for target/reference.

    The default for ``filter_preset`` is now **auto-detected** from the experimental
    design (via ``_resolve_simple_backend_kwargs``): "pseudobulk" when sample_col
    is provided with >=3 samples per group (which triggers pseudobulk inside
    active_score_simple), otherwise "heuristic". This keeps the thresholds
    consistent with the actual scale of active_score / unspliced_excess_residual
    (see WORKFLOW_PRESETS["pseudobulk_report"]).

    Optional additive post-processing (core ``active_score`` is untouched; both
    default off so existing behavior is unchanged):

    - ``bias_method``: ``"abundance"`` or ``"abundance_length"`` runs
      :func:`~scatrans.tl.bias.add_abundance_normalized_residual`, adding an
      ``unspliced_excess_residual_abnorm`` column to ``all_results`` that demotes
      abundance/length artifacts (e.g. *MALAT1*, long genes) from the top of the
      residual ranking. Diagnostics land in ``meta["bias"]``.
    - ``adaptive_weighting``: ``True`` runs
      :func:`~scatrans.tl.adaptive.add_adaptive_score`, adding
      ``adaptive_score`` / ``adaptive_score_pct`` columns whose nascent leg is
      weighted by the proxy's estimated reliability (shrunk to 0 when
      uninformative / anti-correlated). ``adaptive_anchor`` selects the
      reliability anchor (``"de"`` default, or a :func:`labeling_anchor` /
      callable / array for metabolic-labeling data). Diagnostics land in
      ``meta["adaptive"]``.

    Both fail soft: if an add-on cannot be computed (e.g. missing feature
    columns) the core result is still returned and the reason is logged and
    recorded under the corresponding ``meta`` key.

    - ``select_by``: which axis defines ``candidates`` membership.
      ``"de"`` (default) is **DE SELECTS, proxy ANNOTATES**: ``candidates`` are
      chosen by the DE gates only (padj<0.05 & ``|log2FC|``>1 by default) via
      ``filter_active_genes(select_by="de")``, and the nascent-proxy columns remain
      on ``all_results`` as annotations rather than gating membership.
      ``"composite"`` is an explicit opt-in for the previous (deprecated) behavior
      where the proxy participates in selection via ``filter_preset``.
      ``significant`` (the built-in composite list) is unchanged; use
      ``candidates`` for the DE-selected list. Recorded in ``meta["select_by"]``.
    - ``annotate_mechanism``: ``True`` runs
      :func:`~scatrans.tl.mechanism.annotate_mechanism_class`, adding
      ``transcription_support`` / ``mechanism_class`` / ``mechanism_confidence``
      columns to ``all_results``. Per-gene labels are exploratory; use
      :func:`~scatrans.tl.mechanism.program_mechanism` for program-level
      inference. Diagnostics are stored in ``meta["mechanism"]``. Confidence is
      scaled by ``reliability`` from the regime diagnostic (see below).

    ``meta`` always includes a ``regime`` block from
    :func:`~scatrans.qc.regime_diagnosis` (global unspliced fraction:
    ``reliability`` in [0, 1], ``regime`` = ok / low_unspliced / high_unspliced,
    plus a message). If the diagnostic raises, the result is still returned
    with ``reliability=0.5``. The scalar scales mechanism-annotation confidence.

    Returns a :class:`PipelineResult` (mapping-compatible) with fields:
      - ``adata``, ``significant``, ``all_results``, ``candidates``
      - ``enrichment`` (DataFrame or None)
      - ``filter_preset``, ``backend`` (kwargs used for DE)
      - ``meta``: always includes ``scatrans_version`` and ``organism``; when
        ``active_score`` wrote ``adata.uns["scatrans"]``, also surfaces its
        nested ``diagnostics`` block plus a few high-value run flags
        (``use_permutation``, ``gamma_method``, ``mode``,
        ``unspliced_global_fraction``, …). Full run metadata remains on
        ``result.adata.uns["scatrans"]``.
    """
    _BIAS_METHODS = ("abundance", "abundance_length")
    if bias_method is not None and bias_method not in _BIAS_METHODS:
        raise ValueError(f"bias_method must be None or one of {_BIAS_METHODS}, got {bias_method!r}")

    _select_by = str(select_by).lower()
    if _select_by not in ("composite", "de"):
        raise ValueError(f"select_by must be 'composite' or 'de', got {select_by!r}")

    # The composite active_score conflates the DE leg and the (weaker) proxy leg;
    # its wins are carried by DE. The tool's primary identity is now DE-selects /
    # scATrans-partitions-by-mechanism. Steer callers to the new entry, but keep
    # the composite path working (backward-compat) — validation labelling data
    # showed the proxy never beats DE, so composite ranking is legacy.
    if _select_by == "composite":
        warnings.warn(
            "run_default_pipeline(select_by='composite') is deprecated: the composite "
            "active_score mixes the DE and proxy legs and does not out-discover DE. "
            "Use scatrans.partition_de_by_mechanism(...) (DE selects, scATrans partitions "
            "by transcription- vs stabilization-driven mechanism), or "
            "run_default_pipeline(..., select_by='de', annotate_mechanism=True).",
            DeprecationWarning,
            stacklevel=2,
        )

    # Resolve once so we can pick a matching filter_preset (addresses mismatch
    # between auto-pseudobulk in active_score_simple and hardcoded "heuristic").
    backend = _resolve_simple_backend_kwargs(
        adata_input, groupby, target_group, reference_group, sample_col
    )
    if filter_preset is None:
        filter_preset = "pseudobulk" if backend.get("use_pseudobulk") else "heuristic"

    adata_res, significant, all_results = active_score_simple(
        adata_input,
        groupby=groupby,
        target_group=target_group,
        reference_group=reference_group,
        sample_col=sample_col,
        organism=organism,
        show_plot=show_plot,
    )
    if _select_by == "de":
        # DE SELECTS, proxy ANNOTATES: membership from p_adj/logFC only (DE defaults
        # padj<0.05 & |log2FC|>1); the composite filter_preset is not applied so the
        # proxy columns ride along on all_results as annotations, not gates.
        candidates = filter_active_genes(all_results, select_by="de")
    else:
        candidates = filter_active_genes(all_results, preset=filter_preset, select_by="composite")

    # active_score writes rich run metadata under .uns["scatrans"] (diagnostics,
    # gamma_method, use_permutation, …). Keep this separate from the result
    # ``meta`` dict so the two are not confused.
    scatrans_uns = adata_res.uns.get("scatrans", {})
    if not isinstance(scatrans_uns, dict):
        scatrans_uns = {}

    if len(significant) == 0 and not scatrans_uns.get("use_permutation"):
        logger.info(
            "Built-in significant is empty (use_permutation=False). "
            "Candidate genes come from filter_active_genes(preset=%r). "
            "For permutation-based lists, re-run with use_permutation=True only when "
            "the design supports >=%d successful shuffles.",
            filter_preset,
            _PERM_FDR_MIN_SUCCESS,
        )
    elif (
        len(significant) > 0
        and filter_preset == "significant"
        and not candidates.index.equals(significant.index)
    ):
        logger.warning(
            "filter_active_genes(preset='significant') did not exactly match the built-in "
            "significant list; prefer the significant return value directly."
        )

    enrichment = None
    if run_go_enrichment and len(candidates) > 0:
        # Lazy import: enrichment pulls gene-set I/O / optional gseapy paths;
        # not required when run_go_enrichment=False (no circular import risk).
        from ..enrich import run_enrichment

        enrichment = run_enrichment(
            candidates.index.tolist(),
            gene_sets=gene_sets,
            organism=organism,
            adata=adata_res,
            pval_cutoff=0.05,
        )

    # Package-level result meta: version + organism always; fold in diagnostics
    # and selected run flags from active_score when present.
    result_meta: dict[str, Any] = {
        "scatrans_version": VERSION,
        "organism": organism,
        "select_by": _select_by,
    }
    diag = scatrans_uns.get("diagnostics")
    if diag is not None:
        result_meta["diagnostics"] = diag
    for key in (
        "use_permutation",
        "gamma_method",
        "mode",
        "velocity_source",
        "unspliced_global_fraction",
        "de_method",
        "use_pseudobulk",
        "sample_col",
        "ranking_mode",
    ):
        if key in scatrans_uns:
            result_meta[key] = scatrans_uns[key]

    # Optional columns on all_results. Errors here must not drop the core result.
    if bias_method is not None:
        try:
            _, bias_diag = add_abundance_normalized_residual(
                all_results, method=bias_method, inplace=True
            )
            result_meta["bias"] = bias_diag
        except Exception as exc:  # noqa: BLE001 — add-on is optional, keep core result
            logger.warning("bias_method=%r skipped: %s", bias_method, exc)
            result_meta["bias"] = {"error": str(exc), "method": bias_method}
    if adaptive_weighting:
        try:
            _, adaptive_diag = add_adaptive_score(all_results, anchor=adaptive_anchor, inplace=True)
            result_meta["adaptive"] = adaptive_diag
        except Exception as exc:  # noqa: BLE001 — add-on is optional, keep core result
            logger.warning("adaptive_weighting skipped: %s", exc)
            result_meta["adaptive"] = {"error": str(exc)}
    # Regime diagnostic from the global unspliced fraction. If it raises, keep
    # the core result and set reliability=0.5.
    try:
        result_meta["regime"] = regime_diagnosis(adata_res)
    except Exception as exc:  # noqa: BLE001 — diagnostic is optional
        logger.info("regime_diagnosis skipped: %s", exc)
        # A failed diagnostic must not imply reliability=1.
        result_meta["regime"] = {"reliability": 0.5, "regime": "unknown", "error": str(exc)}
    if annotate_mechanism:
        try:
            reliability = float(result_meta.get("regime", {}).get("reliability", 0.5))
            _, mech_diag = annotate_mechanism_class(
                all_results, reliability=reliability, inplace=True
            )
            result_meta["mechanism"] = mech_diag
        except Exception as exc:  # noqa: BLE001 — add-on is optional, keep core result
            logger.warning("annotate_mechanism skipped: %s", exc)
            result_meta["mechanism"] = {"error": str(exc)}

    # Refresh candidates so bias / adaptive / mechanism columns are included.
    if len(candidates):
        candidates = all_results.loc[candidates.index].copy()

    return PipelineResult(
        adata=adata_res,
        significant=significant,
        all_results=all_results,
        candidates=candidates,
        enrichment=enrichment,
        filter_preset=filter_preset,
        backend=backend,
        meta=result_meta,
    )
