"""Internal helpers (matrix access, DE preprocess, bias correction)."""

from __future__ import annotations

import logging
import os
import re
import uuid
import warnings
from collections.abc import Iterable
from math import comb  # re-exported for permutation use
from typing import Any, cast

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.linear_model import HuberRegressor

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# ---------------------------------------------------------------------------
# Matrix helpers
# ---------------------------------------------------------------------------
# AnnData types ``.X`` / ``.layers[...]`` as a very wide union (ndarray | sparse |
# dask | None | …). Calling ``.sum()`` / ``.toarray()`` / ``.copy()`` / ``.shape``
# directly triggers dozens of mypy [union-attr] / incomplete-type errors.
# Route all of that through these helpers so call sites stay readable.


def _require_matrix(X: Any, *, name: str = "matrix") -> Any:
    """Return *X* if non-None; raise :class:`ValueError` otherwise."""
    if X is None:
        raise ValueError(f"{name} is None")
    return X


def _dense_expression_matrix(X: Any) -> np.ndarray:
    """Dense ``float`` ndarray from AnnData ``.X``, a layer, sparse, or dense array."""
    X = _require_matrix(X, name="expression matrix")
    if sparse.issparse(X):
        return np.asarray(X.toarray(), dtype=float)
    # Some backends expose densify via toarray/todense without being scipy sparse.
    toarray = getattr(X, "toarray", None)
    if callable(toarray):
        try:
            return np.asarray(toarray(), dtype=float)
        except Exception:
            pass
    todense = getattr(X, "todense", None)
    if callable(todense):
        try:
            return np.asarray(todense(), dtype=float)
        except Exception:
            pass
    return np.asarray(X, dtype=float)


def _matrix_copy(X: Any) -> Any:
    """Copy a layer/X matrix without union-type attribute access at the call site."""
    X = _require_matrix(X)
    copy_fn = getattr(X, "copy", None)
    if callable(copy_fn):
        return copy_fn()
    return np.array(X, copy=True)


def _matrix_shape(X: Any) -> tuple[int, ...]:
    """Return ``X.shape`` as a plain int tuple (narrows incomplete layer types)."""
    X = _require_matrix(X)
    shape = getattr(X, "shape", None)
    if shape is None:
        raise TypeError(f"object of type {type(X)!r} has no shape")
    return tuple(int(s) for s in shape)


def _matrix_sum_axis0(X: Any) -> np.ndarray:
    """Column sums as a 1-d float array (works for sparse and dense)."""
    X = _require_matrix(X)
    if sparse.issparse(X):
        return np.asarray(X.sum(axis=0)).ravel().astype(float, copy=False)
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr
    return arr.sum(axis=0).ravel()


def _matrix_sum_axis1(X: Any) -> np.ndarray:
    """Row sums as a 1-d float array (works for sparse and dense)."""
    X = _require_matrix(X)
    if sparse.issparse(X):
        return np.asarray(X.sum(axis=1)).ravel().astype(float, copy=False)
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr
    return arr.sum(axis=1).ravel()


def _matrix_row_subset_sum_axis0(X: Any, row_mask: Any) -> np.ndarray:
    """Column sums over a boolean row mask (pseudobulk aggregation helper)."""
    X = _require_matrix(X)
    sub = X[row_mask]
    return _matrix_sum_axis0(sub)


def _as_var_dataframe(adata: ad.AnnData) -> pd.DataFrame:
    """Narrow ``adata.var`` to :class:`~pandas.DataFrame` for ``.loc`` / sorting.

    Some anndata type stubs type ``.var`` as a broad union (e.g. including
    Dataset2D) that does not expose ``.loc``; runtime is always a DataFrame.
    """
    return cast(pd.DataFrame, adata.var)


_DECIMAL_INT_RE = re.compile(r"^[+-]?(?:0|[1-9]\d*)\.0+$")


def _normalize_group_label(val: Any) -> str | None:
    """Normalize a single group label for stable string matching.

    Handles NaN, bool, int/float (``1.0`` → ``"1"``), and stringified decimal
    integers from CSV/Excel (``"1.0"`` → ``"1"``, ``"2.00"`` → ``"2"``) while
    preserving zero-padded string IDs (``"01"`` stays ``"01"``) and literal
    group names such as ``"None"``.
    """
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, (bool, np.bool_)):
        return str(val)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if np.isnan(fv):
            return None
        if fv.is_integer():
            return str(int(fv))
        return str(fv)
    s = str(val).strip()
    if s.lower() in ("nan", "<na>", ""):
        return None
    # Stringified decimal integers from CSV/Excel (e.g. "1.0", "2.00"),
    # without collapsing zero-padded identifiers like "01" to "1".
    if _DECIMAL_INT_RE.match(s):
        return str(int(float(s)))
    return s


def _normalize_label_array(labels: Any) -> np.ndarray:
    """Map labels through :func:`_normalize_group_label` (vectorized via pandas)."""
    ser = pd.Series(np.asarray(labels, dtype=object).ravel())
    return ser.map(_normalize_group_label).to_numpy()


def _as_contrast_categorical(
    labels: Any,
    reference_group: str,
    target_group: str,
) -> pd.Categorical:
    """Build a two-level Categorical with normalized labels (safe for float ``1.0`` vs ``"1"``)."""
    vals = _normalize_label_array(labels)
    # categories are expected already normalized by callers (public API validates)
    return pd.Categorical(vals, categories=[reference_group, target_group])


def _subset_obs_mask(
    obs_col: pd.Series,
    subset_values: Any,
) -> pd.Series:
    """Boolean mask for ``subset_col`` matching with group-label normalization.

    ``subset_values`` may be a single label or a sequence. Numeric / ``"1.0"``
    forms match the same way as ``groupby`` contrasts.
    """
    if isinstance(subset_values, (str, int, float, bool, np.integer, np.floating, np.bool_)):
        raw_list = [subset_values]
    else:
        try:
            raw_list = list(subset_values)
        except TypeError as exc:
            raise TypeError(
                f"subset_values must be a label or sequence of labels, got {type(subset_values)!r}"
            ) from exc
    wanted = {_normalize_group_label(v) for v in raw_list}
    wanted.discard(None)
    if not wanted:
        return pd.Series(False, index=obs_col.index)
    normed = obs_col.map(_normalize_group_label)
    return normed.isin(wanted)


_HISTORY_SUMMARY_KEYS = (
    "analysis",
    "mode",
    "target_group",
    "reference_group",
    "timestamp",
)
_HISTORY_MAX_ENTRIES = 5


def _history_sort_key(key: Any) -> tuple[int, int | str]:
    text = str(key)
    try:
        return (0, int(text))
    except (TypeError, ValueError):
        return (1, text)


def _uns_safe_scalar(value: Any) -> Any:
    """Coerce a history field to an h5ad-writable scalar, or None to drop."""
    if value is None:
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _history_entries(history: Any) -> list[dict[str, Any]]:
    """Normalize ``uns['scatrans']['history']`` to a list of dicts.

    Accepts the current nested-mapping form and the legacy list-of-dicts form
    (the latter cannot be written by AnnData/h5py).
    """
    if history is None:
        return []
    if isinstance(history, dict):
        items = sorted(history.items(), key=lambda kv: _history_sort_key(kv[0]))
        return [dict(v) for _, v in items if isinstance(v, dict)]
    if isinstance(history, np.ndarray):
        history = history.tolist()
    if isinstance(history, (list, tuple)):
        return [dict(v) for v in history if isinstance(v, dict)]
    return []


def _history_to_uns(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Store run history as a nested mapping so ``AnnData.write()`` can serialize it.

    AnnData writes Python lists as arrays. A list of dicts becomes an object
    array and h5py then fails with ``TypeError: Can't implicitly convert
    non-string objects to strings`` at ``/uns/scatrans/history``.
    """
    out: dict[str, dict[str, Any]] = {}
    kept = entries[-_HISTORY_MAX_ENTRIES:]
    for i, entry in enumerate(kept):
        cleaned: dict[str, Any] = {}
        for key, value in entry.items():
            scalar = _uns_safe_scalar(value)
            if scalar is None:
                continue
            cleaned[str(key)] = scalar
        out[str(i)] = cleaned
    return out


def _record_scatrans_history(existing: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Append a lightweight previous-run summary; return an h5ad-safe mapping."""
    entries = _history_entries(existing.get("history"))
    if "analysis" in existing:
        prev = {}
        for key in _HISTORY_SUMMARY_KEYS:
            if key not in existing:
                continue
            scalar = _uns_safe_scalar(existing.get(key))
            if scalar is None:
                continue
            prev[key] = scalar
        if prev:
            entries.append(prev)
    return _history_to_uns(entries)


def _merge_scatrans_uns(
    existing: dict[str, Any],
    meta: dict[str, Any],
    *,
    sticky_keys: tuple[str, ...] = (
        "raw_gene_list",
        "raw_gene_list_full",
        "raw_snapshot",
        "store_raw_counts_n_genes",
        "history",
    ),
) -> dict[str, Any]:
    """Merge run metadata into ``adata.uns['scatrans']`` without sticky stale fields.

    - Keys in ``sticky_keys`` are preserved from ``existing`` unless ``meta``
      provides a non-None replacement (e.g. updated ``history``).
    - All other keys from a previous run are **dropped**, then ``meta`` is applied.
    - ``meta`` values that are ``None`` **remove** the key (explicit "feature off")
      so a second analysis cannot inherit e.g. ``sample_col`` from a prior mixed-model run.
    - ``history`` is always coerced to a nested mapping (h5ad-writable). A legacy
      list of dicts is converted rather than passed through.
    """
    out: dict[str, Any] = {}
    for k in sticky_keys:
        if k in existing and k not in meta or k in existing and meta.get(k) is None:
            out[k] = existing[k]
    for k, v in meta.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    # history: prefer meta if present (caller usually already merged)
    if "history" in meta and meta["history"] is not None:
        out["history"] = meta["history"]
    elif "history" in existing:
        out["history"] = existing["history"]
    if "history" in out:
        out["history"] = _history_to_uns(_history_entries(out["history"]))
    return out


def _validate_group_contrast(
    obs_col: pd.Series,
    *,
    groupby: str,
    target_group: str,
    reference_group: str,
) -> tuple[str, str, pd.Series]:
    """Validate target/reference exist; return normalized labels and per-cell series."""
    target_norm = _normalize_group_label(target_group)
    reference_norm = _normalize_group_label(reference_group)
    if target_norm is None or reference_norm is None:
        raise ValueError(
            f"target_group and reference_group must be valid labels for adata.obs['{groupby}']."
        )
    if target_norm.lower() == "nan" or reference_norm.lower() == "nan":
        raise ValueError(
            "target_group and reference_group cannot be the string 'nan' "
            f"(check missing values in adata.obs['{groupby}'])."
        )
    if target_norm == reference_norm:
        raise ValueError("target_group and reference_group must be different.")

    norm_groups = obs_col.map(_normalize_group_label)
    n_missing = int(norm_groups.isna().sum())
    if n_missing:
        logger.warning(
            "%d cells have missing %s labels and will be excluded from the contrast.",
            n_missing,
            groupby,
        )

    unique_valid = set(norm_groups.dropna().unique())
    if target_norm not in unique_valid:
        raise ValueError(
            f"target_group '{target_group}' not found in adata.obs['{groupby}']. "
            f"Available (non-missing): {sorted(unique_valid)[:20]}"
        )
    if reference_norm not in unique_valid:
        raise ValueError(
            f"reference_group '{reference_group}' not found in adata.obs['{groupby}']. "
            f"Available (non-missing): {sorted(unique_valid)[:20]}"
        )
    return target_norm, reference_norm, norm_groups


# Re-export for modules that need it without importing math directly
# Primary result column names (public API); legacy velocity_* aliases are kept in sync.
UNSPLICED_EXCESS_DELTA_COL = "unspliced_excess_delta"
UNSPLICED_EXCESS_RESIDUAL_COL = "unspliced_excess_residual"
UNSPLICED_EXCESS_PVAL_COL = "unspliced_excess_pval"
UNSPLICED_EXCESS_FDR_COL = "unspliced_excess_fdr"
LEGACY_VELOCITY_DELTA_COL = "velocity_delta_raw"
LEGACY_VELOCITY_RESIDUAL_COL = "velocity_residual"


def _resolve_results_column(
    df: pd.DataFrame, primary: str, legacy: str, *, required: bool = True
) -> str:
    """Return *primary* if present, else *legacy*; raise if neither and required."""
    if primary in df.columns:
        return primary
    if legacy in df.columns:
        return legacy
    if required:
        raise KeyError(f"Expected column '{primary}' (or legacy '{legacy}') in results DataFrame.")
    return primary


def _write_unspliced_excess_columns(
    var_df: pd.DataFrame,
    *,
    delta: np.ndarray,
    residual: np.ndarray,
) -> None:
    """Write primary unspliced-excess columns and deprecated velocity aliases."""
    var_df[UNSPLICED_EXCESS_DELTA_COL] = delta
    var_df[UNSPLICED_EXCESS_RESIDUAL_COL] = residual
    var_df[LEGACY_VELOCITY_DELTA_COL] = delta
    var_df[LEGACY_VELOCITY_RESIDUAL_COL] = residual


__all__ = [
    "comb",
    "UNSPLICED_EXCESS_DELTA_COL",
    "UNSPLICED_EXCESS_RESIDUAL_COL",
    "UNSPLICED_EXCESS_PVAL_COL",
    "UNSPLICED_EXCESS_FDR_COL",
    "LEGACY_VELOCITY_DELTA_COL",
    "LEGACY_VELOCITY_RESIDUAL_COL",
    "_resolve_results_column",
    "_write_unspliced_excess_columns",
    "_is_integer_counts_like",
    "_warn_if_negative_layer_values",
    "_warn_if_low_counts_matrix",
    "_safe_add_matrices",
    "_normalize_velocity_layers_by_size_factor",
    "_get_group_mean",
    "_get_exponential_scale_lambda",
    "_soft_scale",
    "_score_direction_effect",
    "_lambda_pval_for_active_score",
    "_composite_active_score_terms",
    "_pseudobulk_with_layers",
    "_attach_gene_results",
    "_obs_columns_constant_within_groups",
    "_fit_huber_bias_correction",
    "_resolve_aligned_raw_counts",
    "_get_raw_snapshot",
    "_align_snapshot_counts",
    "_align_snapshot_bundle",
    "_load_snapshot_matrix",
    "_load_snapshot_full",
    "_x_looks_log_normalized",
    "_clear_log_preprocess_metadata",
    "_reconcile_log1p_marker",
    "_apply_de_preprocess",
    "_prepare_log_normalized_expression",
]


def _warn_if_negative_layer_values(layer: Any, layer_name: str, *, max_check: int = 100000) -> None:
    """Warn when a count layer contains negative values (physically invalid for RNA counts)."""
    if sparse.issparse(layer):
        vals = np.asarray(layer.data, dtype=float)
    else:
        vals = np.asarray(layer, dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return
    if vals.size > max_check:
        rng = np.random.default_rng(0)
        vals = rng.choice(vals, size=max_check, replace=False)
    if np.any(vals < 0):
        n_neg = int(np.sum(vals < 0))
        logger.warning(
            "Layer '%s' contains %d negative value(s) (min=%.4g). "
            "RNA count layers should be non-negative; results may be unreliable. "
            "Check for data corruption or incorrect layer assignment.",
            layer_name,
            n_neg,
            float(np.min(vals)),
        )


def _is_integer_counts_like(X: Any, max_check: int = 100000, atol: float = 1e-6) -> bool:
    """Return True if the matrix contains non-negative values that are integer-valued
    (within tolerance). This is tolerant of float64 summed counts that are exactly
    (or very nearly) integers, which commonly occurs after pseudobulk aggregation.

    For large matrices (> max_check elements), a fixed-seed (0) random subsample is
    used for performance. This is a QC heuristic; it does not affect scientific results
    of the main analysis. Subsampling is deterministic for reproducibility.
    """
    if sparse.issparse(X):
        data = X.data
        if data.size == 0:
            return True
        if not np.all(np.isfinite(data)):
            return False
        vals = data
    else:
        arr = np.asarray(X)
        if not np.all(np.isfinite(arr)):
            return False
        vals = arr.ravel()

    if vals.size == 0:
        return True

    if vals.size > max_check:
        rng = np.random.default_rng(0)
        # Stride + random subsample: stride covers the full matrix deterministically;
        # random supplement catches sparse non-integer contamination missed by stride alone.
        stride = max(1, vals.size // (max_check // 2))
        stride_vals = vals[::stride]
        n_random = max_check - stride_vals.size
        if n_random > 0:
            random_vals = rng.choice(vals, size=min(n_random, vals.size), replace=False)
            vals = np.concatenate([stride_vals, random_vals])
        else:
            vals = stride_vals[:max_check]

    # Tolerant check: allows tiny floating point noise from summation / cast
    rounded = np.round(vals)
    return bool(np.all(vals >= 0) and np.allclose(vals, rounded, atol=atol, rtol=1e-5))


def _x_looks_zscore_scaled(finite: np.ndarray) -> bool:
    """Return True when values look z-score scaled (e.g. after ``sc.pp.scale``)."""
    if finite.size == 0 or not np.any(finite < 0):
        return False
    mx = float(np.nanmax(finite))
    mn = float(np.nanmin(finite))
    mean = float(np.nanmean(finite))
    std = float(np.nanstd(finite))
    if mx > 25.0:
        return False
    return abs(mean) < 1.0 and 0.25 < std < 5.0 and mn < -0.1


def _x_carries_library_size_signal(X: Any, *, min_cv: float = 0.12, max_cells: int = 5000) -> bool:
    """Return True when per-cell library sizes show meaningful sequencing-depth variation.

    Raw counts (including kallisto/salmon decimal UMIs) retain depth signal in row sums;
    normalize_total+log1p data does not. Used to avoid false 'already log-normalized'
    detection on small-magnitude decimal count matrices.
    """
    lib = _matrix_sum_axis1(X)
    lib = lib[np.isfinite(lib)]
    if lib.size < 2:
        return False
    if lib.size > max_cells:
        rng = np.random.default_rng(0)
        lib = rng.choice(lib, size=max_cells, replace=False)
    mean = float(np.mean(lib))
    if mean <= 0:
        return False
    cv = float(np.std(lib) / mean)
    return cv >= min_cv


def _x_gene_dispersion_looks_raw(
    X: Any, *, slope_threshold: float = 1.0, min_genes: int = 20, max_cells: int = 5000
) -> bool:
    """Return True when the cross-gene mean-variance relationship looks like raw counts.

    Raw RNA-seq counts (Poisson/NB) have variance that grows roughly linearly-to-quadratically
    with the mean across genes (log-log slope >= ~1). normalize_total+log1p compresses this
    relationship to a much flatter slope. Unlike per-cell library-size CV
    (``_x_carries_library_size_signal``), this is a cross-gene statistic and is not confounded
    by real biological heterogeneity between cells/cell types, which can inflate per-cell
    library-size CV even in properly log-normalized data (e.g. after ``anndata.concat`` drops
    the ``uns['log1p']`` marker). Returns False (conservatively "not raw-looking") when there
    are too few informative genes to estimate the relationship reliably.
    """
    if sparse.issparse(X):
        n_cells = X.shape[0]
        if n_cells > max_cells:
            rng = np.random.default_rng(0)
            idx = rng.choice(n_cells, size=max_cells, replace=False)
            X = X[idx]
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    else:
        arr = np.asarray(X, dtype=float)
        if arr.shape[0] > max_cells:
            rng = np.random.default_rng(0)
            idx = rng.choice(arr.shape[0], size=max_cells, replace=False)
            arr = arr[idx]
        mean = arr.mean(axis=0)
        mean_sq = (arr**2).mean(axis=0)
    var = np.clip(mean_sq - mean**2, 0, None)

    mask = np.isfinite(mean) & np.isfinite(var) & (mean > 0.05) & (var > 0)
    if int(mask.sum()) < min_genes:
        return False
    log_mean = np.log(mean[mask])
    log_var = np.log(var[mask])
    slope = float(np.polyfit(log_mean, log_var, 1)[0])
    return slope >= slope_threshold


def _matrix_finite_summary(X: Any) -> tuple[int, float, float, float, float, bool]:
    """Return ``(n_finite, mn, mx, mean, std, has_neg)`` without densifying sparse matrices."""
    X = _require_matrix(X, name="expression matrix")
    if sparse.issparse(X):
        data = np.asarray(X.data, dtype=float)
        total_size = int(X.shape[0]) * int(X.shape[1])
        n_implicit = max(0, total_size - int(data.size))
        finite_data = data[np.isfinite(data)]
        n_finite = int(finite_data.size) + n_implicit
        if n_finite == 0:
            return 0, np.nan, np.nan, np.nan, np.nan, False
        if finite_data.size == 0:
            return n_finite, 0.0, 0.0, 0.0, 0.0, False
        has_neg = bool(np.any(finite_data < 0))
        mn = float(np.min(finite_data))
        mx = float(np.max(finite_data))
        if n_implicit > 0:
            mn = min(mn, 0.0)
            mx = max(mx, 0.0)
        s1 = float(np.sum(finite_data))
        s2 = float(np.sum(finite_data * finite_data))
        mean = s1 / n_finite
        var = max(0.0, s2 / n_finite - mean * mean)
        return n_finite, mn, mx, mean, float(np.sqrt(var)), has_neg

    arr = _dense_expression_matrix(X)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0, np.nan, np.nan, np.nan, np.nan, False
    has_neg = bool(np.any(finite < 0))
    mn = float(np.min(finite))
    mx = float(np.max(finite))
    mean = float(np.mean(finite))
    std = float(np.std(finite))
    return int(finite.size), mn, mx, mean, std, has_neg


def _summary_looks_zscore_scaled(
    n_finite: int, mn: float, mx: float, mean: float, std: float, has_neg: bool
) -> bool:
    if n_finite == 0 or not has_neg:
        return False
    if mx > 25.0:
        return False
    return abs(mean) < 1.0 and 0.25 < std < 5.0 and mn < -0.1


def _x_looks_zscore_scaled_matrix(X: Any) -> bool:
    """Sparse-safe check whether matrix *X* looks z-score scaled (e.g. after ``sc.pp.scale``)."""
    if sparse.issparse(X):
        # Fast path: sparse count / log1p matrices have no negative entries.
        data = X.data
        if data.size == 0 or not np.any(data < 0):
            return False
    return _summary_looks_zscore_scaled(*_matrix_finite_summary(X))


def _x_looks_log_normalized(
    X: Any, *, max_check: int = 100000, has_log1p_marker: bool = False
) -> bool:
    """Return True when *X* is unlikely to be raw integer counts needing normalize+log1p."""
    if _is_integer_counts_like(X, max_check=max_check):
        return False
    n_finite, mn, mx, mean, std, has_neg = _matrix_finite_summary(X)
    if n_finite == 0:
        return False
    if _summary_looks_zscore_scaled(n_finite, mn, mx, mean, std, has_neg):
        return False
    if has_neg:
        return True
    # Trust an explicit uns['log1p'] marker for non-integer data even when max>20
    # (high-depth / bulk-like log matrices). Only reject when the matrix still
    # looks like raw library-size-dominated counts (stale marker after restore).
    if has_log1p_marker:
        # Trust marker unless matrix still looks raw + library-size dominated (stale marker).
        return not (
            mx > 20.0 and _x_carries_library_size_signal(X) and _x_gene_dispersion_looks_raw(X)
        )
    if mx > 20.0:
        return False
    # Per-cell library-size CV alone is unreliable: real biological heterogeneity (different
    # cell types/states with different expression breadth) can produce high CV even in data
    # that is already correctly log-normalized, most commonly after anndata.concat() drops the
    # uns['log1p'] marker. Require corroboration from the cross-gene mean-variance dispersion
    # check (robust to cell-level heterogeneity) before concluding "still needs normalization".
    return not (_x_carries_library_size_signal(X) and _x_gene_dispersion_looks_raw(X))


def _clear_log_preprocess_metadata(adata: ad.AnnData) -> None:
    """Drop scanpy log-transform markers after restoring raw counts into .X."""
    adata.uns.pop("log1p", None)


def _restore_log_from_scaled_x(adata: ad.AnnData) -> bool:
    """Reverse ``sc.pp.scale`` on ``.X`` when mean/std are stored in ``adata.var``."""
    if not _x_looks_zscore_scaled_matrix(adata.X):
        return False

    if "mean" not in adata.var.columns or "std" not in adata.var.columns:
        return False

    mean = pd.to_numeric(adata.var["mean"], errors="coerce").to_numpy(dtype=float)
    std = pd.to_numeric(adata.var["std"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        return False

    X = _dense_expression_matrix(adata.X)

    adata.X = X * std + mean
    logger.warning(
        ".X appeared z-score scaled (typical after sc.pp.scale). Restored log-normalized "
        "expression from adata.var['mean']/'std' for DE. Keep scaled data in a separate "
        "AnnData copy for PCA/clustering."
    )
    adata.uns.setdefault("log1p", {"base": None})
    return True


def _reconcile_log1p_marker(adata: ad.AnnData) -> bool:
    """Align ``uns['log1p']`` with the current ``.X`` scale.

    Mutates ``adata.uns`` when the marker is stale (common after ``restore_raw_counts``
    or manual reassignment of ``.X`` without clearing metadata).

    Returns True when callers should treat ``.X`` as already log-normalized and skip
    normalize_total + log1p.
    """
    has_marker = "log1p" in adata.uns
    x_is_scaled = _x_looks_zscore_scaled_matrix(adata.X)
    x_is_log = _x_looks_log_normalized(adata.X, has_log1p_marker=has_marker)

    if has_marker and x_is_scaled:
        _clear_log_preprocess_metadata(adata)
        logger.warning(
            "Removed stale uns['log1p'] metadata: .X appears z-score scaled (e.g. after "
            "sc.pp.scale) while the log1p marker was still set. Downstream DE preprocessing "
            "will re-apply normalize_total + log1p when de_preprocess='auto'."
        )
        return False

    if has_marker and not x_is_log:
        _clear_log_preprocess_metadata(adata)
        logger.warning(
            "Removed stale uns['log1p'] metadata: .X appears to be raw or non-log "
            "counts while the log1p marker was still set. Downstream DE preprocessing "
            "will re-apply normalize_total + log1p when de_preprocess='auto'."
        )
        return False

    if x_is_log:
        if not has_marker:
            logger.warning(
                "DE preprocess: .X appears log-normalized without uns['log1p'] metadata; "
                "skipping re-normalization. If this is raw decimal counts (e.g. kallisto/salmon "
                "UMIs), pass de_preprocess='normalize_log1p' explicitly."
            )
        return True

    return False


def _apply_de_preprocess(
    adata: ad.AnnData,
    de_preprocess: str,
    *,
    skip_auto: bool = False,
) -> None:
    """Apply normalize_total + log1p according to ``de_preprocess`` mode.

    When ``skip_auto=True`` (count-based PyDESeq2 pseudobulk path), both
    ``auto`` *and* explicit ``normalize_log1p`` are skipped so counts are not
    log-transformed before DESeq2. ``normalize_log1p`` logs a warning in that case.
    """
    if (
        de_preprocess in ("auto", "normalize_log1p")
        and not skip_auto
        and _x_looks_zscore_scaled_matrix(adata.X)
        and not _restore_log_from_scaled_x(adata)
    ):
        raise ValueError(
            ".X appears z-score scaled (e.g. after sc.pp.scale) but cannot be restored "
            "for DE (missing adata.var['mean']/'std']). Use an AnnData copy from before "
            "scaling, pass de_preprocess='none' with a suitable matrix, or store "
            "log-normalized expression in adata.raw or a layer."
        )

    if de_preprocess == "normalize_log1p":
        if skip_auto:
            logger.warning(
                "de_preprocess='normalize_log1p' is ignored on the count-based PyDESeq2 "
                "path (would log-transform integer counts). Leaving .X untransformed; "
                "pass de_preprocess='none' or 'auto' to silence this message."
            )
            return
        logger.info("DE preprocessing: applying normalize_total + log1p (explicit).")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata.uns["log1p"] = {"base": None}
    elif de_preprocess == "auto" and not skip_auto:
        if _reconcile_log1p_marker(adata):
            logger.debug("DE preprocessing: 'auto' — .X already log-normalized, skipping.")
        else:
            logger.info(
                "DE preprocessing: 'auto' detected non-log .X; applying normalize_total + log1p."
            )
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
            adata.uns["log1p"] = {"base": None}
    elif de_preprocess == "none":
        logger.debug("DE preprocessing: 'none' requested — no normalization applied.")
    elif de_preprocess == "auto" and skip_auto:
        logger.debug("DE preprocessing: 'auto' skipped for count-based pseudobulk backend.")


def _get_raw_snapshot(adata: ad.AnnData) -> dict[str, Any] | None:
    """Return the label-indexed raw count snapshot from ``uns['scatrans']``, or None.

    The snapshot is written by ``store_raw_counts(..., sidecar=True)`` and lives in
    ``adata.uns`` so it survives gene subsetting, cell subsetting, ``copy()`` and
    ``write_h5ad()`` (unlike axis-aligned ``layers``/``.raw``).
    """
    scat = adata.uns.get("scatrans")
    if not isinstance(scat, dict):
        return None
    snap = scat.get("raw_snapshot")
    if not isinstance(snap, dict):
        return None
    has_inline = "X" in snap
    is_ondisk = snap.get("backend") == "ondisk" and snap.get("path")
    if not (has_inline or is_ondisk):
        return None
    return snap


def _load_snapshot_matrix(snap: dict[str, Any]) -> Any:
    """Return the full count matrix for a snapshot, loading from disk if needed.

    The stored matrix format (dense vs sparse) is preserved. Sparse matrices are
    returned as CSR so that row/column fancy indexing is efficient.
    """
    X, _ = _load_snapshot_full(snap)
    return X


def _load_snapshot_full(snap: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Return ``(X, layers)`` for a snapshot, loading from disk if needed.

    ``layers`` maps velocity layer names (spliced/unspliced/mature/nascent) to their
    full obs x var matrices. Matrix format (dense vs sparse) is preserved; sparse
    matrices are returned as CSR for efficient row/column indexing.
    """
    if snap.get("backend") == "ondisk":
        path = snap.get("path")
        if not path or not os.path.exists(path):
            raise ValueError(
                f"On-disk raw_snapshot file not found at {path!r}. It may have been moved "
                "or deleted; re-run store_raw_counts(sidecar='ondisk', snapshot_path=...)."
            )
        snap_ad = ad.read_h5ad(path)
        X = snap_ad.X
        layers = {str(name): snap_ad.layers[name] for name in snap_ad.layers}
    else:
        X = snap["X"]
        layers = dict(snap.get("layers") or {})

    def _as_indexable(m: Any) -> Any:
        return m.tocsr() if sparse.issparse(m) else m

    return _as_indexable(X), {k: _as_indexable(v) for k, v in layers.items()}


def _slice_snapshot_matrix(mat: Any, row_idx: np.ndarray, col_idx: np.ndarray) -> Any:
    """Slice a snapshot matrix by row/column index arrays, preserving format."""
    if sparse.issparse(mat):
        return mat[row_idx][:, col_idx]
    return np.asarray(mat)[np.ix_(row_idx, col_idx)]


def _snapshot_alignment_indices(
    adata: ad.AnnData, snap: dict[str, Any], *, full_genes: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(row_idx, col_idx, var_names_out)`` aligning a snapshot to ``adata``.

    Rows align to ``adata.obs_names``; columns align to ``adata.var_names`` (or the
    full stored gene set when ``full_genes``). Raises ``ValueError`` on non-unique
    names or when the snapshot is missing some of the current cells/genes.
    """
    snap_obs = pd.Index(np.asarray(snap["obs_names"]).astype(str))
    snap_var = pd.Index(np.asarray(snap["var_names"]).astype(str))

    # Label alignment requires unique names on both sides (duplicate barcodes across
    # batches are common before obs_names_make_unique()); fail with a clear message
    # rather than pandas' cryptic InvalidIndexError.
    if not snap_obs.is_unique or not adata.obs_names.is_unique:
        raise ValueError(
            "raw_snapshot restore requires unique cell names on both the snapshot and "
            "the current object. Call adata.obs_names_make_unique() before "
            "store_raw_counts() (and keep names stable) to enable label-aligned restore."
        )
    if not full_genes and (not snap_var.is_unique or not adata.var_names.is_unique):
        raise ValueError(
            "raw_snapshot restore requires unique gene names. Call "
            "adata.var_names_make_unique() before store_raw_counts()."
        )

    row_idx = snap_obs.get_indexer(adata.obs_names.astype(str))
    if (row_idx < 0).any():
        n_missing = int((row_idx < 0).sum())
        raise ValueError(
            f"raw_snapshot is missing {n_missing} of {adata.n_obs} current cells "
            "(obs_names not found). The snapshot may originate from a different object."
        )

    if full_genes:
        col_idx = np.arange(snap_var.size)
        var_names_out = snap_var.to_numpy()
    else:
        col_idx = snap_var.get_indexer(adata.var_names.astype(str))
        if (col_idx < 0).any():
            n_missing = int((col_idx < 0).sum())
            raise ValueError(
                f"raw_snapshot is missing {n_missing} of {adata.n_vars} current genes "
                "(var_names not found). Re-run store_raw_counts() on the current object."
            )
        var_names_out = adata.var_names.to_numpy()

    return row_idx, col_idx, var_names_out


def _align_snapshot_counts(
    adata: ad.AnnData,
    *,
    full_genes: bool = False,
    require_integer: bool = False,
) -> tuple[Any, np.ndarray] | None:
    """Align the ``uns`` raw count snapshot to ``adata`` by label.

    Rows are aligned to ``adata.obs_names`` (absorbs cell subsetting/reordering).
    Columns are aligned to ``adata.var_names`` when ``full_genes`` is False, or the
    complete stored gene set is returned when ``full_genes`` is True (recovers the
    pre-HVG universe for DE/enrichment).

    Returns ``(X, var_names)`` and a string array of gene names, or None when no usable
    snapshot exists. Raises ``ValueError`` when a snapshot exists but cannot be aligned
    safely (non-unique names, missing cells/genes).
    """
    snap = _get_raw_snapshot(adata)
    if snap is None:
        return None
    if require_integer and not bool(snap.get("is_integer", False)):
        return None
    row_idx, col_idx, var_names_out = _snapshot_alignment_indices(
        adata, snap, full_genes=full_genes
    )
    X = _load_snapshot_matrix(snap)
    return _slice_snapshot_matrix(X, row_idx, col_idx), var_names_out


def _align_snapshot_bundle(
    adata: ad.AnnData, *, full_genes: bool = False
) -> tuple[Any, np.ndarray, dict[str, Any]] | None:
    """Align the snapshot counts **and** velocity layers to ``adata`` by label.

    Returns ``(X, var_names, layers)`` where ``layers`` maps each stored velocity layer
    (spliced/unspliced/mature/nascent) to its aligned matrix, or None when no snapshot
    exists. Raises ``ValueError`` on unsafe alignment (see
    :func:`_snapshot_alignment_indices`).
    """
    snap = _get_raw_snapshot(adata)
    if snap is None:
        return None
    row_idx, col_idx, var_names_out = _snapshot_alignment_indices(
        adata, snap, full_genes=full_genes
    )
    X, layers = _load_snapshot_full(snap)
    X_aligned = _slice_snapshot_matrix(X, row_idx, col_idx)
    layers_aligned = {
        name: _slice_snapshot_matrix(mat, row_idx, col_idx) for name, mat in layers.items()
    }
    return X_aligned, var_names_out, layers_aligned


def _resolve_aligned_raw_counts(
    adata: ad.AnnData,
    *,
    layer: str = "counts",
    require_integer: bool = True,
) -> Any | None:
    """Return a count matrix aligned to ``adata.n_vars``, or None if unsafe to use.

    Refuses matrices whose second dimension does not match the current gene count.
    When ``raw_gene_list`` in ``.uns`` differs in length (typical after HVG subsetting),
    a counts layer that matches current ``var_names`` is still accepted for DE backends.

    A label-indexed ``uns`` raw snapshot (from ``store_raw_counts(sidecar=True)``) is
    preferred when present, since it stays aligned through gene/cell subsetting.
    """
    try:
        snap_result = _align_snapshot_counts(
            adata, full_genes=False, require_integer=require_integer
        )
    except ValueError as exc:
        logger.warning(
            "raw_snapshot present but could not be aligned (%s); falling back to "
            "layers/.raw for count-based DE.",
            exc,
        )
        snap_result = None
    if snap_result is not None:
        snap_mat, _ = snap_result
        logger.debug("Using label-aligned raw_snapshot from uns for count-based DE.")
        return snap_mat

    candidates: list[tuple[str, Any]] = []
    if layer in adata.layers:
        candidates.append((f"layers['{layer}']", adata.layers[layer]))
    raw = getattr(adata, "raw", None)
    if (
        raw is not None
        and raw.shape[1] == adata.n_vars
        and hasattr(raw, "var_names")
        and np.array_equal(raw.var_names, adata.var_names)
    ):
        candidates.append(("adata.raw", raw.X))

    for source_name, mat in candidates:
        n_cols = mat.shape[1] if hasattr(mat, "shape") else 0
        if n_cols != adata.n_vars:
            logger.warning(
                "Counts from %s have %d columns but adata has %d genes; skipping for count-based DE.",
                source_name,
                n_cols,
                adata.n_vars,
            )
            continue
        # After pseudobulk aggregation, layers['counts'] is always rounded and
        # looks integer. Prefer the pre-aggregation verdict when available.
        if (
            require_integer
            and layer == "counts"
            and source_name == f"layers['{layer}']"
            and "pb_counts_is_count_like" in adata.uns
        ):
            if not bool(adata.uns["pb_counts_is_count_like"]):
                logger.warning(
                    "Counts from %s were aggregated from a non-count-like source "
                    "(pb_counts_is_count_like=False); skipping for count-based DE.",
                    source_name,
                )
                continue
        elif require_integer and not _is_integer_counts_like(mat):
            logger.warning(
                "Counts from %s do not look like raw integer counts; skipping for count-based DE.",
                source_name,
            )
            continue

        raw_gene_list = adata.uns.get("scatrans", {}).get("raw_gene_list")
        if raw_gene_list is not None:
            stored = np.asarray(raw_gene_list)
            current = adata.var_names.to_numpy()
            if len(stored) == adata.n_vars and not np.array_equal(stored, current):
                logger.warning(
                    "Counts from %s match n_vars but stored raw_gene_list order differs from "
                    "adata.var_names. Refusing misaligned counts for count-based DE. "
                    "Re-run store_raw_counts() on the current object.",
                    source_name,
                )
                continue
            if len(stored) != adata.n_vars:
                logger.info(
                    "raw_gene_list (%d genes) differs from current n_vars (%d). "
                    "Using %s aligned to current genes for DE; enrichment universe still uses "
                    "the preserved full raw_gene_list.",
                    len(stored),
                    adata.n_vars,
                    source_name,
                )
        return mat

    return None


def _prepare_log_normalized_expression(ad_expr: ad.AnnData) -> np.ndarray:
    """Dense log1p library-size normalized matrix for mixed models (no double log1p).

    This is an internal helper for the LMM (mixedlm) DE path only.

    Logic (best-effort):
    1. Reconcile ``uns['log1p']`` with ``.X`` scale; if already log-normalized, return as-is.
    2. Else if matrix looks like integer counts, run normalize_total + log1p.
    3. Else if ``_x_looks_log_normalized`` is True, return as-is.
    4. Else apply log1p with a warning (large non-integer values).

    For rank_genes_groups / pydeseq2 etc. use the documented ``de_preprocess`` parameter,
    which shares the same reconciliation helpers via :func:`_apply_de_preprocess`.
    """
    ad_work = ad_expr.copy()
    if _reconcile_log1p_marker(ad_work):
        return _dense_expression_matrix(ad_work.X)

    if _is_integer_counts_like(ad_work.X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc.pp.normalize_total(ad_work, target_sum=1e4)
            sc.pp.log1p(ad_work)
        return _dense_expression_matrix(ad_work.X)

    X = _dense_expression_matrix(ad_work.X)
    if _x_looks_log_normalized(X):
        return X

    finite = X[np.isfinite(X)]
    if finite.size:
        mx = float(np.nanmax(finite))
        logger.warning(
            "Mixed model input is neither log-normalized nor integer counts; applying log1p "
            "for stability (max value=%.1f). If this is already log-scale, set de_preprocess='none' "
            "or pre-log the input.",
            mx,
        )
        return np.log1p(np.clip(X, 0, None))
    return X


def _warn_if_low_counts_matrix(X: Any, max_check: int = 100000) -> None:
    """Warn if max rounded count looks suspiciously low for raw counts input to DE.

    For very large matrices, inspects only a deterministic fixed-seed subsample
    (see _is_integer_counts_like for rationale).
    """
    vals = X.data if sparse.issparse(X) else np.asarray(X).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return

    # Use rounded view for the max check (handles float64 summed pseudobulk)
    rounded_max = np.max(np.round(vals))

    if vals.size > max_check:
        rng = np.random.default_rng(0)
        vals = rng.choice(vals, size=max_check, replace=False)

    if rounded_max < 30:
        logger.warning(
            "Maximum count passed to PyDESeq2 is <30. This may be valid for small datasets, "
            "but please verify that the matrix contains raw counts, not normalized/log-transformed values."
        )


def _safe_add_matrices(a: Any, b: Any) -> Any:
    if sparse.issparse(a) or sparse.issparse(b):
        return sparse.csr_matrix(a) + sparse.csr_matrix(b)
    return np.asarray(a) + np.asarray(b)


def _normalize_velocity_layers_by_size_factor(
    uns_layer: Any, spl_layer: Any, target_sum: float | None = None
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    total_layer = _safe_add_matrices(uns_layer, spl_layer)
    row_totals = np.asarray(total_layer.sum(axis=1)).ravel().astype(float)
    positive = row_totals > 0

    if positive.sum() == 0:
        return uns_layer, spl_layer, row_totals, np.ones_like(row_totals, dtype=float)

    if target_sum is None:
        target_sum = float(np.median(row_totals[positive]))

    # Zero-total rows keep factor=1 (stay zero). Do not use target/1e-8, which
    # produces ~1e9 factors that amplify float noise if any near-zero totals appear.
    factors = np.ones_like(row_totals, dtype=float)
    factors[positive] = target_sum / row_totals[positive]

    if sparse.issparse(uns_layer) or sparse.issparse(spl_layer):
        uns_layer = sparse.csr_matrix(uns_layer)
        spl_layer = sparse.csr_matrix(spl_layer)
        D = sparse.diags(factors)
        return D @ uns_layer, D @ spl_layer, row_totals, factors

    return (
        np.asarray(uns_layer) * factors[:, None],
        np.asarray(spl_layer) * factors[:, None],
        row_totals,
        factors,
    )


def _get_group_mean(matrix: Any, mask: np.ndarray) -> np.ndarray:
    if np.sum(mask) == 0:
        raise ValueError("Cannot compute group mean for an empty group.")
    sub = matrix[mask]
    return np.asarray(sub.mean(axis=0)).ravel()


def _get_exponential_scale_lambda(x: np.ndarray) -> float:
    """Data-adaptive soft-scale length: median of positive values / ln(2).

    **Not transportable across runs.** Changing which genes (or how many) enter
    the vector changes λ and therefore all soft-scaled scores even if a gene's
    own raw statistic is fixed. ``active_score`` 0–100 ranks are therefore
    *within-analysis relative* only.
    """
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x_pos = np.clip(x, 0.0, None)
    nonzero_x = x_pos[x_pos > 0]
    if len(nonzero_x) < 2:
        return 1e-8
    med = np.median(nonzero_x)
    return med / np.log(2.0) if med > 0 else 1e-8


def _soft_scale(x: np.ndarray, lam: float) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x_pos = np.clip(x, 0.0, None)
    if lam <= 1e-8:
        return np.zeros_like(x)
    return 1.0 - np.exp(-x_pos / lam)


def _score_direction_effect(
    logFC: np.ndarray,
    *,
    mixedlm_coef: np.ndarray | None = None,
) -> np.ndarray:
    """Effect used to gate the significance leg of ``active_score``.

    Prefer MixedLM fixed-effect coefficient when present (``p_adj`` tests that
    coefficient, not the sample-aware log2FC). Non-finite coefs fall back to logFC.
    """
    logFC_arr = np.asarray(logFC, dtype=float)
    if mixedlm_coef is None:
        return logFC_arr
    coef = np.asarray(mixedlm_coef, dtype=float)
    if coef.shape != logFC_arr.shape:
        raise ValueError(
            f"mixedlm_coef shape {coef.shape} does not match logFC shape {logFC_arr.shape}"
        )
    return np.where(np.isfinite(coef), coef, logFC_arr)


def _lambda_pval_for_active_score(
    p_adj: np.ndarray,
    direction_effect: np.ndarray,
    *,
    floor: float = 1.0,
) -> float:
    """Exponential scale for the p-value leg, estimated on direction-positive genes only.

    Estimating λ on all genes lets strongly downregulated (tiny p_adj) inflate the
    scale and shrink s3 for true upregulated genes. Fall back to the full vector
    when fewer than two positive-direction genes have finite -log10(p).
    """
    p = np.asarray(p_adj, dtype=float)
    effect = np.asarray(direction_effect, dtype=float)
    neglog = -np.log10(p + 1e-300)
    up = np.isfinite(effect) & (effect > 0.0) & np.isfinite(neglog)
    if int(up.sum()) >= 2:
        return max(_get_exponential_scale_lambda(neglog[up]), floor)
    return max(_get_exponential_scale_lambda(neglog), floor)


def _composite_active_score_terms(
    logFC: np.ndarray,
    residual: np.ndarray,
    p_adj: np.ndarray,
    lambda_fc: float,
    lambda_res: float,
    lambda_pval: float,
    *,
    direction_effect: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Soft-scale the three active_score legs with consistent direction gating.

    - s1 (logFC): ``_soft_scale`` clips negatives → only upregulation contributes.
    - s2 (unspliced residual): one-sided positive excess (same clip); independent of DE
      direction (nascent excess can exist without mature-RNA upregulation).
    - s3 (significance): ``-log10(p_adj)`` is directionless; multiply by
      ``(direction_effect > 0)`` so strongly downregulated genes cannot earn mid-range
      composite scores from p-values alone. ``direction_effect`` defaults to logFC;
      MixedLM paths should pass the fixed-effect coefficient (what ``p_adj`` tests).
      Observed and permutation paths must use this helper so the null matches.
    """
    logFC_arr = np.asarray(logFC, dtype=float)
    effect = logFC_arr if direction_effect is None else np.asarray(direction_effect, dtype=float)
    s1 = _soft_scale(logFC_arr, lambda_fc)
    s2 = _soft_scale(residual, lambda_res)
    s3 = _soft_scale(-np.log10(np.asarray(p_adj, dtype=float) + 1e-300), lambda_pval)
    s3 = np.where(effect > 0.0, s3, 0.0)
    return s1, s2, s3


_PB_COMPUTED_OBS = ("n_cells", "total_counts", "pb_x_source")


def _obs_columns_constant_within_groups(
    obs: pd.DataFrame,
    group_key: pd.Series,
    extra_cols: Iterable[str],
) -> list[str]:
    """Return extra obs columns that take a single non-NA value within each group.

    Cell-level columns (n_genes, leiden, …) vary within a sample and are omitted.
    Sample-level covariates (batch, sex, …) are constant per key and are kept.
    """
    keep: list[str] = []
    key = pd.Series(group_key, index=obs.index)
    for col in extra_cols:
        if col not in obs.columns:
            continue
        try:
            nunq = obs[col].groupby(key, sort=False, observed=True).nunique(dropna=True)
        except (TypeError, ValueError):
            continue
        if len(nunq) > 0 and bool((nunq <= 1).all()):
            keep.append(col)
    return keep


def _pseudobulk_with_layers(
    adata: ad.AnnData,
    sample_col: str,
    groupby: str,
    layers: Iterable[str] = (),
    x_layer: str | None = None,
    use_total_for_x: bool = False,
    min_cells: int = 10,
    min_counts: int = 1000,
) -> ad.AnnData:
    """Aggregate to pseudobulk while preserving the requested layers.

    layers: which .layers to aggregate and carry through (e.g. velocity layers).
            Default empty so pure-DE callers do not accidentally require spliced/unspliced.
    use_total_for_x=True requires spliced+unspliced to exist (independent of layers list).

    Extra ``obs`` columns that are constant within each (sample, group) key
    (batch, sex, …) are copied onto the sample-level object. Cell-level
    columns that vary within a key are omitted rather than silently reduced.
    """
    if sample_col not in adata.obs.columns:
        raise ValueError(f"sample_col='{sample_col}' not found.")
    if groupby not in adata.obs.columns:
        raise ValueError(f"groupby='{groupby}' not found.")
    for layer in layers:
        if layer not in adata.layers:
            raise ValueError(f"Layer '{layer}' not found in adata.layers")

    if use_total_for_x:
        if "spliced" not in adata.layers or "unspliced" not in adata.layers:
            raise ValueError(
                "use_total_for_x=True requires both 'spliced' and 'unspliced' layers to be present."
            )
        X_source = _safe_add_matrices(adata.layers["spliced"], adata.layers["unspliced"])
        x_source_name = "spliced + unspliced"
    else:
        if x_layer is not None and x_layer not in adata.layers:
            raise ValueError(f"x_layer '{x_layer}' not found in adata.layers")
        X_source = adata.X if x_layer is None else adata.layers[x_layer]
        x_source_name = "adata.X" if x_layer is None else f"layer '{x_layer}'"

    # Check count-likeness on the pre-aggregation, pre-rounding source matrix.
    # Summing+rounding below always produces integer-valued output, so checking
    # after aggregation would always pass and defeat strict_pydeseq2_counts.
    # Apply the same pre-agg check to every requested layer (esp. "counts"), not
    # only to .X — PyDESeq2 often consumes layers['counts'] after aggregation.
    x_source_is_count_like = _is_integer_counts_like(X_source)
    layer_is_count_like: dict[str, bool] = {
        layer: bool(_is_integer_counts_like(adata.layers[layer])) for layer in layers
    }

    valid_mask = adata.obs[sample_col].notna() & adata.obs[groupby].notna()
    if not valid_mask.any():
        raise ValueError(
            f"No observations with both '{sample_col}' and '{groupby}' labels for pseudobulk."
        )
    n_invalid = int((~valid_mask).sum())
    if n_invalid:
        logger.warning(
            "Excluding %d cells with missing %s or %s labels from pseudobulk aggregation.",
            n_invalid,
            sample_col,
            groupby,
        )
        adata = adata[valid_mask].copy()
        X_source = X_source[valid_mask.to_numpy()]

    group_df = adata.obs[[sample_col, groupby]].copy()
    sample_labels = group_df[sample_col].map(_normalize_group_label).astype(str)
    group_labels = group_df[groupby].map(_normalize_group_label).astype(str)
    if (
        sample_labels.isin(["nan", "None", ""]).any()
        or group_labels.isin(["nan", "None", ""]).any()
    ):
        raise ValueError("Invalid sample/group labels remain after normalization for pseudobulk.")

    # Use a per-run UUID separator (printable, no embedded NUL) that is vanishingly unlikely
    # to appear in real sample/group names. Avoids pandas str-concat truncation with \0 and
    # eliminates "||" injection / mis-split risk from earlier fragile separator.
    _pb_sep = f"__scAT_PB_{uuid.uuid4().hex}__"
    # Force plain str (AnnData obs often stores Categorical; Categorical + str raises TypeError).
    pb_key = sample_labels + _pb_sep + group_labels
    unique_keys = pd.Index(pb_key.unique())

    reserved_obs = {sample_col, groupby, *_PB_COMPUTED_OBS}
    extra_cols = [c for c in adata.obs.columns if c not in reserved_obs]
    sample_level_cols = _obs_columns_constant_within_groups(adata.obs, pb_key, extra_cols)

    X_rows, obs_rows = [], []
    layer_rows: dict[str, list] = {layer: [] for layer in layers}

    for key in unique_keys:
        mask = pb_key.values == key
        n_cells = int(mask.sum())
        if n_cells < min_cells:
            continue
        x_sum = np.nan_to_num(_matrix_row_subset_sum_axis0(X_source, mask))
        # Clean to integer-valued floats for count-like data (pseudobulk sums).
        # Using round keeps the numeric value exact while float dtype is fine for AnnData/sparse.
        x_sum = np.round(x_sum).astype(np.float64, copy=False)

        if float(x_sum.sum()) < min_counts:
            continue

        sample_id, group_value = str(key).split(_pb_sep, 1)
        X_rows.append(sparse.csr_matrix(x_sum.reshape(1, -1)))
        obs_row: dict[str, Any] = {
            sample_col: sample_id,
            groupby: group_value,
            "n_cells": n_cells,
            "total_counts": float(x_sum.sum()),
            "pb_x_source": x_source_name,
        }
        if sample_level_cols:
            sub = adata.obs.iloc[np.flatnonzero(mask)]
            for col in sample_level_cols:
                s = sub[col].dropna()
                obs_row[col] = s.iloc[0] if len(s) else np.nan
        obs_rows.append(obs_row)
        for layer in layers:
            l_sum = np.nan_to_num(_matrix_row_subset_sum_axis0(adata.layers[layer], mask))
            # Velocity layers (spliced/unspliced) can stay as summed float; only round for cleanliness
            l_sum = np.round(l_sum).astype(np.float64, copy=False)
            layer_rows[layer].append(sparse.csr_matrix(l_sum.reshape(1, -1)))

    if not X_rows:
        raise ValueError("No samples remained after pseudobulk filtering.")

    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore", category=UserWarning
        )  # pandas "Transforming to str index" during AnnData/obs construction is benign
        adata_pb = ad.AnnData(
            X=sparse.vstack(X_rows).tocsr(),
            obs=pd.DataFrame(obs_rows),
            var=adata.var.copy(),
        )
        # Use AnnData's obs_names setter (preferred)
        adata_pb.obs[sample_col] = adata_pb.obs[sample_col].astype(str)
        adata_pb.obs[groupby] = adata_pb.obs[groupby].astype(str)
        adata_pb.obs_names = adata_pb.obs[sample_col] + "_" + adata_pb.obs[groupby]
        for layer in layers:
            adata_pb.layers[layer] = sparse.vstack(layer_rows[layer]).tocsr()
        adata_pb.obs_names_make_unique()
        # Carry the pre-aggregation count-likeness verdict so downstream consumers
        # (e.g. PyDESeq2 strict_pydeseq2_counts check) don't re-check the already-rounded X.
        adata_pb.uns["pb_x_is_count_like"] = bool(x_source_is_count_like)
        adata_pb.uns["pb_x_source_desc"] = x_source_name
        # Same trap for layers: post-aggregation np.round makes every layer look
        # integer-valued. Record pre-agg verdicts for each aggregated layer.
        adata_pb.uns["pb_layer_is_count_like"] = dict(layer_is_count_like)
        if "counts" in layer_is_count_like:
            # Convenience alias used by PyDESeq2 counts= / layers['counts'] paths.
            adata_pb.uns["pb_counts_is_count_like"] = bool(layer_is_count_like["counts"])
    return adata_pb


_PB_UNS_KEYS = (
    "pb_x_is_count_like",
    "pb_x_source_desc",
    "pb_layer_is_count_like",
    "pb_counts_is_count_like",
)


def _attach_gene_results(adata: ad.AnnData, results: pd.DataFrame) -> None:
    """Write only the analysis table onto ``adata.var`` (aligned by gene name).

    Does not copy a sample-level AnnData's X / layers / obs. Extra columns that
    exist only on an intermediate object are left behind.
    """
    aligned = results.reindex(adata.var_names)
    for col in aligned.columns:
        adata.var[col] = aligned[col].to_numpy()


def _is_bias_correction_enabled(val: Any) -> bool:
    """Return True unless the user explicitly disabled bias correction."""
    if val is None or val is False:
        return False
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("none", "off", "no", "false", "disable", ""):
            return False
    return True


def _fit_huber_bias_correction(
    delta_velocity: np.ndarray,
    gene_length: np.ndarray,
    intron_number: np.ndarray,
    total_us_for_weights: np.ndarray,
    valid_feat: np.ndarray,
    valid_expr: np.ndarray,
    X_features: np.ndarray | None,
    min_fit_obs: int = 30,
    huber_epsilon: float = 1.35,
    huber_max_iter: int = 500,
    bias_correction: str = "huber_length_intron",
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Shared Huber regression bias correction (or median fallback).

    Used by both the main analysis path and the permutation tasks so the
    correction logic stays in one place (DRY).

    bias_correction controls behavior:
      - "huber_length_intron" (default), "huber", "yes", "on": perform the
        length+intron Huber correction (with median fallback if regression
        cannot be fit).
      - "none", "off", False, None: disable correction entirely; residual is
        the raw delta_velocity (no subtraction of fit or median). This keeps
        the basic analysis clean for users who do not want the correction.

    Returns (residual, bias_info_dict) where bias_info contains:
      - "bias_corrected": bool — True only when Huber length+intron regression succeeded
      - "method": the effective method used ("huber_length_intron" or "none")
      - "n_genes_used_for_fit": int
      - "fallback_to_median": bool — median centering used instead of Huber regression
      - "coef_gene_length", "coef_intron_number" (if regression succeeded)
      - "intercept" (if available)
    """
    residual = np.zeros_like(delta_velocity, dtype=float)
    method = str(bias_correction) if bias_correction is not None else "huber_length_intron"
    bias_info: dict[str, Any] = {
        "bias_corrected": False,
        "method": method,
        "n_genes_used_for_fit": 0,
        "fallback_to_median": False,
        "coef_gene_length": np.nan,
        "coef_intron_number": np.nan,
        "intercept": np.nan,
    }

    if not _is_bias_correction_enabled(bias_correction):
        # No correction at all: residual == raw delta (clipped for invalid expr)
        residual = np.array(delta_velocity, dtype=float, copy=True)
        residual[~valid_expr] = 0.0
        bias_info["bias_corrected"] = False
        bias_info["fallback_to_median"] = False
        bias_info["n_genes_used_for_fit"] = 0
        return residual, bias_info

    fit_mask = valid_feat & valid_expr
    n_fit = int(fit_mask.sum())
    bias_info["n_genes_used_for_fit"] = n_fit

    regression_succeeded = False
    if X_features is not None and n_fit >= min_fit_obs:
        try:
            X_fit = np.column_stack(
                [
                    np.log1p(gene_length[fit_mask]),
                    np.log1p(intron_number[fit_mask]),
                ]
            )
            weights = np.clip(
                total_us_for_weights[fit_mask],
                a_min=None,
                a_max=np.percentile(total_us_for_weights[fit_mask], 95),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = HuberRegressor(epsilon=huber_epsilon, max_iter=huber_max_iter).fit(
                    X_fit, delta_velocity[fit_mask], sample_weight=weights
                )
            pred = model.predict(X_features)
            residual[valid_feat] = delta_velocity[valid_feat] - pred
            regression_succeeded = True
            bias_info["bias_corrected"] = True
            if hasattr(model, "coef_") and len(model.coef_) >= 2:
                bias_info["coef_gene_length"] = float(model.coef_[0])
                bias_info["coef_intron_number"] = float(model.coef_[1])
            if hasattr(model, "intercept_"):
                bias_info["intercept"] = float(model.intercept_)
            # Genes with expression but missing length/intron features cannot use
            # the multi-covariate prediction. Use the same median-centering as the
            # global fallback so they are not silently left at residual=0 (which
            # looks like "no excess" rather than "not annotated").
            missing_feat = valid_expr & ~valid_feat
            n_missing_feat = int(missing_feat.sum())
            bias_info["n_genes_residual_missing_features"] = n_missing_feat
            if n_missing_feat > 0:
                med = float(np.nanmedian(delta_velocity[valid_expr]))
                residual[missing_feat] = delta_velocity[missing_feat] - med
                bias_info["missing_features_residual"] = "median_centered_delta"
        except (ValueError, TypeError, np.linalg.LinAlgError, ArithmeticError) as e:
            logger.warning("Bias correction failed. Falling back to median. Reason: %s", e)
            bias_info["fallback_reason"] = (
                f"huber_regression_failed: {type(e).__name__}: {str(e)[:200]}"
            )

    if not regression_succeeded and valid_expr.sum() > 0:
        residual[valid_expr] = delta_velocity[valid_expr] - np.nanmedian(delta_velocity[valid_expr])
        bias_info["fallback_to_median"] = True
        # Median centering is a safe fallback but is not length/intron Huber correction.
        bias_info["bias_corrected"] = False
        bias_info["n_genes_residual_missing_features"] = int((valid_expr & ~valid_feat).sum())

    residual[~valid_expr] = 0.0
    return residual, bias_info


def _is_categorical_series(series: pd.Series) -> bool:
    """True iff *series* is a pandas Categorical.

    ``hasattr(series, "cat")`` is always True (a CachedAccessor), so it cannot
    be used to detect categoricals — accessing ``.cat.categories`` on an
    object-dtype Series raises AttributeError.
    """
    return isinstance(series.dtype, pd.CategoricalDtype)


def _categorical_or_unique(series: pd.Series, *, drop_unused: bool = True) -> list:
    """Ordered grouping levels from a Series.

    Categorical columns keep category order (optionally dropping unused
    categories). Non-categorical columns use first-seen unique values.
    """
    if _is_categorical_series(series):
        cats = list(series.cat.categories)
        if drop_unused:
            present = set(series.dropna())
            return [g for g in cats if g in present]
        return cats
    return list(pd.unique(series))


# warnings imported at top of file (used inside _fit_huber_bias_correction and pseudobulk creation)
