"""Permutation-calibrated program placement on the mechanism axis.

``program_mechanism`` and :func:`~scatrans.program_mechanism_induction_matched` are
*relative*: they rank a gene set against a background or against matched non-members.
Neither supplies a trustworthy zero, because ``transcription_support`` is standardized
genome-wide while any particular gene set has its own gene-structure composition
(length, intron count, expression), so its expectation under "no condition effect" is
not exactly zero.

This module supplies that zero empirically. The calibrated program score is

    calibrated = observed program mean − mean program score under shuffled condition labels

where each shuffled replicate is pushed through the **identical** transformation chain as
the observation (same residual estimator, same gene-structure bias correction, same
robust-z, same gene universe). Whatever structural offset the gene set carries is present
in both terms and cancels, so the calibrated value can be read as an absolute displacement
on the mechanism axis rather than merely a rank against another program.

Gene-set *membership* must not vary across replicates, otherwise the null would absorb
DE-selection noise instead of the structural offset. Membership is therefore frozen by
requiring a precomputed DE table (``de=``), which is reused unchanged for every replicate;
only the condition labels move.

Permutation p-values use the (b+1)/(n+1) estimator of Phipson & Smyth (2010), so they are
never zero.

.. note::
   This is a **program-level** procedure. It does not make per-gene labels identifiable;
   see the identifiability limits documented on :func:`annotate_mechanism_class`.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._utils import _normalize_group_label

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

__all__ = ["program_mechanism_permutation_calibrated"]


def _shuffle_within_blocks(
    labels: np.ndarray,
    blocks: np.ndarray | None,
    rng: np.random.Generator,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Permute ``labels`` among rows in ``mask`` (default: every row).

    When ``blocks`` is given, permute within each block, still restricted to
    ``mask``. Rows outside ``mask`` keep their original labels. Blocking
    preserves condition-by-batch or donor imbalance in the null.
    """
    out = np.array(labels, copy=True)
    if mask is None:
        eligible = np.ones(len(out), dtype=bool)
    else:
        eligible = np.asarray(mask, dtype=bool)
        if eligible.shape != out.shape:
            raise ValueError("mask must have the same length as labels")
    if blocks is None:
        idx = np.flatnonzero(eligible)
        if idx.size > 1:
            out[idx] = rng.permutation(out[idx])
        return out
    # pd.unique keeps NA; ``blocks == na`` is never True, so skip NA keys and
    # leave NA-blocked rows fixed (cannot form an exchangeability class).
    for b in pd.unique(blocks):
        try:
            if b is None or bool(pd.isna(b)):
                continue
        except (TypeError, ValueError):
            pass
        idx = np.flatnonzero((blocks == b) & eligible)
        if idx.size > 1:
            out[idx] = rng.permutation(out[idx])
    return out


def _validate_blocks_have_variation(
    norm_labels: np.ndarray,
    blocks: np.ndarray,
    eligible: np.ndarray,
    *,
    block_col: str,
    groupby: str,
    target_group: Any,
    reference_group: Any,
) -> None:
    """Raise ValueError if no block contains more than one contrast condition."""
    n_active_blocks = 0
    for b in pd.unique(blocks[eligible]):
        try:
            if b is None or bool(pd.isna(b)):
                continue
        except (TypeError, ValueError):
            pass
        idx = np.flatnonzero((blocks == b) & eligible)
        if idx.size > 1 and len(pd.unique(norm_labels[idx])) > 1:
            n_active_blocks += 1
    if n_active_blocks == 0:
        raise ValueError(
            f"block_col={block_col!r} is nested within groupby={groupby!r}: no block "
            f"contains both {target_group!r} and {reference_group!r}, so within-block "
            "shuffling would leave all condition labels unchanged (null_sd=0, p=1). "
            f"For biological replicates nested within condition, pass sample_col={block_col!r} "
            "for sample-level permutation instead."
        )


def _shuffle_samples_within_blocks(
    labels: np.ndarray,
    unit_ids: np.ndarray,
    sample_order: np.ndarray,
    sample_labels: np.ndarray,
    sample_blocks: np.ndarray | None,
    contrast_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute condition labels at the sample level and broadcast back to cells."""
    perm_sample_labels = _shuffle_within_blocks(sample_labels, sample_blocks, rng)
    mapping = dict(zip(sample_order, perm_sample_labels))
    out = np.array(labels, copy=True)
    contrast_idx = np.flatnonzero(contrast_mask)
    for i in contrast_idx:
        u = unit_ids[i]
        if u in mapping:
            out[i] = mapping[u]
    return out


def _flip_paired_donors(
    labels: np.ndarray,
    norm_labels: np.ndarray,
    samples: np.ndarray,
    paired_donors: list[Any],
    contrast_mask: np.ndarray,
    target_norm: str,
    reference_norm: str,
    target_raw: Any,
    reference_raw: Any,
    rng: np.random.Generator,
) -> np.ndarray:
    """For each paired donor, swap target <-> reference labels as a whole with p=0.5."""
    out = np.array(labels, copy=True)
    for donor in paired_donors:
        if rng.random() < 0.5:
            dmask = (samples == donor) & contrast_mask
            t_idx = np.flatnonzero(dmask & (norm_labels == target_norm))
            r_idx = np.flatnonzero(dmask & (norm_labels == reference_norm))
            out[t_idx] = reference_raw
            out[r_idx] = target_raw
    return out


def program_mechanism_permutation_calibrated(
    adata: Any,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    de: pd.DataFrame,
    groupby: str = "condition",
    target_group: str = "Disease",
    reference_group: str = "Control",
    n_perm: int = 200,
    random_state: int = 0,
    sample_col: str | None = None,
    paired_replicates: bool = False,
    permute_unit: str = "auto",
    block_col: str | None = None,
    support_col: str = "transcription_support",
    min_genes: int = 5,
    restrict_to_selected: bool = False,
    **partition_kwargs: Any,
) -> pd.DataFrame:
    """Place gene programs on the mechanism axis against a label-permutation null.

    Parameters
    ----------
    adata
        Object carrying ``spliced``/``unspliced`` layers and ``obs[groupby]``.
    gene_sets
        ``{program_name: [gene, ...]}``. Genes are matched against the gene table index.
    de
        Precomputed DE table. **Required**: it freezes gene-set membership and the gene
        universe across replicates so the null isolates the structural offset rather than
        DE-selection noise. Pass the same table used for the observed partition.
    groupby, target_group, reference_group
        Condition column and the two groups contrasted.
    n_perm
        Number of label shuffles. 200 gives a smallest attainable p of 1/201 ≈ 0.005
        when the permutation space is large.
    random_state
        Seed for the permutation stream.
    sample_col
        Optional ``obs`` column identifying biological replicates / samples. Strongly
        recommended whenever replicates exist: omitting ``sample_col`` falls back to
        cell-level shuffling, which ignores inter-sample variation and can yield
        anti-conservative p-values. When ``paired_replicates=False`` (default),
        condition labels are permuted at the **sample level** (if sample IDs are
        reused across conditions such as ``rep1/rep2/rep3``, each ``(condition, sample)``
        pair is treated as an independent sample rather than guessing pairing). Note
        that with small sample counts the permutation space is limited (e.g., 3 samples
        per group has only ``C(6, 3) = 20`` distinct assignments, so the attainable
        p-value floor is comparatively high).
    paired_replicates
        Set ``True`` when the same ``sample_col`` ID denotes the same biological donor
        measured under **both** conditions (paired design, matching MixedLM). Under
        ``paired_replicates=True``, each permutation flips the ``target_group`` and
        ``reference_group`` labels of each paired donor as a whole with probability 0.5
        (2^K possible sign-flips for K paired donors), preserving within-donor
        sample-level variance.
    permute_unit
        ``"auto"`` (default), ``"sample"``, or ``"cell"``. Under ``"auto"``, uses
        sample-level (or paired-donor) permutation whenever ``sample_col`` is provided;
        otherwise uses cell-level permutation (with a warning).
    block_col
        Optional ``obs`` column for a **crossed** blocking factor (e.g. batch spanning
        both conditions) within which labels are shuffled. Raises :class:`ValueError`
        if ``block_col`` is nested within ``groupby`` (no block contains both
        conditions), because within-block shuffling would be a no-op.
    support_col
        Column holding per-gene transcription support in the partition gene table.
    min_genes
        Skip programs with fewer than this many genes present in the gene table.
    restrict_to_selected
        When True, each program is intersected with the DE-selected genes of the observed
        run, so the calibrated value refers to the same membership the program figures
        show. Default False uses every gene set member with finite support. The
        intersection is taken **once, from the observed run**, and held fixed across
        replicates — recomputing it per replicate would let DE-selection noise leak into
        the null.
    **partition_kwargs
        Forwarded to :func:`~scatrans.partition_de_by_mechanism` (e.g. ``organism``,
        ``logfc_cutoff``, ``gamma_method``). Must be identical between observed and null
        by construction — the same values are used for every replicate.

    Returns
    -------
    pandas.DataFrame
        One row per program with ``n_genes``, ``observed_mean``, ``null_mean``,
        ``null_sd``, ``calibrated`` (observed − null mean), ``z``, ``p_perm`` and
        ``n_perm_effective``. Negative ``calibrated`` = stabilization-weighted,
        positive = transcription-weighted.

    Notes
    -----
    Cost is one residual recomputation per replicate; internal DE is skipped because
    ``de`` is precomputed and reused. Runtime therefore scales with ``n_perm`` and the
    number of cells/samples, not with the DE backend.
    """
    from .partition import partition_de_by_mechanism

    if de is None or not isinstance(de, pd.DataFrame):
        raise TypeError(
            "de must be a precomputed DE DataFrame so that gene-set membership is "
            "frozen across permutations; pass the table used for the observed partition."
        )
    if permute_unit not in ("auto", "sample", "cell"):
        raise ValueError("permute_unit must be one of {'auto', 'sample', 'cell'}")
    if not isinstance(paired_replicates, bool):
        raise ValueError("paired_replicates must be boolean")
    if groupby not in adata.obs:
        raise KeyError(f"groupby={groupby!r} not in adata.obs")
    # Match active_score / partition label handling (strip, "1.0"↔"1", etc.).
    # Validate on normalized labels so callers can pass target_group=1 against
    # obs values stored as "1.0", but shuffle the *original* labels so the
    # multiset written back into obs is unchanged aside from order.
    target_norm = _normalize_group_label(target_group)
    reference_norm = _normalize_group_label(reference_group)
    if target_norm is None or reference_norm is None:
        raise ValueError("target_group and reference_group must be valid labels")
    if target_norm == reference_norm:
        raise ValueError("target_group and reference_group must be different")
    labels = np.asarray(adata.obs[groupby].values)
    norm_labels = pd.Series(labels).map(_normalize_group_label).to_numpy()
    for g_raw, g_norm in ((target_group, target_norm), (reference_group, reference_norm)):
        if not np.any(norm_labels == g_norm):
            raise ValueError(f"group {g_raw!r} absent from adata.obs[{groupby!r}]")
    # Only the two contrast levels are exchangeable. Other values in groupby
    # (extra conditions, unused cell types) stay fixed.
    contrast_mask = (norm_labels == target_norm) | (norm_labels == reference_norm)
    if sample_col is not None and sample_col not in adata.obs:
        raise KeyError(f"sample_col={sample_col!r} not in adata.obs")
    if paired_replicates and sample_col is None:
        raise ValueError("paired_replicates=True requires sample_col")
    if paired_replicates and permute_unit == "cell":
        raise ValueError(
            "paired_replicates=True performs paired whole-donor condition swaps; "
            "use permute_unit='auto' or permute_unit='sample'."
        )
    if permute_unit == "sample" and sample_col is None:
        raise ValueError("permute_unit='sample' requires sample_col")
    if block_col is not None and block_col not in adata.obs:
        raise KeyError(f"block_col={block_col!r} not in adata.obs")
    blocks = np.asarray(adata.obs[block_col].values) if block_col else None
    if n_perm < 1:
        raise ValueError("n_perm must be >= 1")

    # Resolve permutation unit (sample vs paired_sample vs cell) and validate block_col.
    permute_unit_eff = "cell"
    effective_block_col = block_col
    samples: np.ndarray | None = None
    unit_ids: np.ndarray | None = None
    sample_order: np.ndarray | None = None
    sample_labels: np.ndarray | None = None
    sample_blocks: np.ndarray | None = None
    paired_donors: list[Any] = []
    target_raw_rep = labels[np.flatnonzero(norm_labels == target_norm)[0]]
    reference_raw_rep = labels[np.flatnonzero(norm_labels == reference_norm)[0]]
    n_possible_perms: int | None = None

    if sample_col is not None and permute_unit in ("auto", "sample"):
        samples = np.asarray(adata.obs[sample_col].values)
        contrast_samples = pd.unique(samples[contrast_mask])

        if paired_replicates:
            for s in contrast_samples:
                try:
                    if s is None or bool(pd.isna(s)):
                        continue
                except (TypeError, ValueError):
                    pass
                smask = (samples == s) & contrast_mask
                conds = set(pd.unique(norm_labels[smask]))
                if target_norm in conds and reference_norm in conds:
                    paired_donors.append(s)
            if not paired_donors:
                raise ValueError(
                    f"paired_replicates=True but no sample in sample_col={sample_col!r} "
                    f"contains both {target_group!r} and {reference_group!r}."
                )
            permute_unit_eff = "paired_sample"
            n_possible_perms = 2 ** len(paired_donors)
            if n_possible_perms < 50:
                logger.warning(
                    "Paired donor permutation with %d paired donor(s) has only %d distinct "
                    "sign-flip assignments; the attainable p-value floor is high (min p ≈ %.3f).",
                    len(paired_donors),
                    n_possible_perms,
                    1.0 / n_possible_perms,
                )
        else:
            # Unpaired sample-level permutation: do NOT auto-guess pairing when sample names
            # repeat across conditions (e.g. rep1/rep2/rep3 in both groups); treat each
            # (condition, sample) pair as an independent replicate unit.
            n_reused = 0
            for s in contrast_samples:
                try:
                    if s is None or bool(pd.isna(s)):
                        continue
                except (TypeError, ValueError):
                    pass
                smask = (samples == s) & contrast_mask
                if len(pd.unique(norm_labels[smask])) > 1:
                    n_reused += 1

            if n_reused > 0:
                logger.warning(
                    "sample_col=%r has %d sample ID(s) appearing in both %r and %r. "
                    "Treating (condition, sample) pairs as independent unpaired replicates "
                    "(paired_replicates=False). Pass paired_replicates=True if these IDs "
                    "represent the same biological donors across conditions.",
                    sample_col,
                    n_reused,
                    target_group,
                    reference_group,
                )
                unit_ids = np.array(
                    [
                        f"{nl}::{s}" if contrast_mask[i] else None
                        for i, (nl, s) in enumerate(zip(norm_labels, samples))
                    ],
                    dtype=object,
                )
            else:
                unit_ids = samples

            valid_units: list[Any] = []
            s_raw_labels: list[Any] = []
            s_norm_labels: list[Any] = []
            s_blocks_list: list[Any] = []
            for u in pd.unique(unit_ids[contrast_mask]):
                try:
                    if u is None or bool(pd.isna(u)):
                        continue
                except (TypeError, ValueError):
                    pass
                umask = (unit_ids == u) & contrast_mask
                valid_units.append(u)
                s_raw_labels.append(labels[umask][0])
                s_norm_labels.append(norm_labels[umask][0])
                if blocks is not None:
                    s_blocks_list.append(blocks[umask][0])

            permute_unit_eff = "sample"
            sample_order = np.asarray(valid_units, dtype=object)
            sample_labels = np.asarray(s_raw_labels, dtype=object)
            sample_norm_arr = np.asarray(s_norm_labels, dtype=object)
            sample_blocks = np.asarray(s_blocks_list, dtype=object) if blocks is not None else None
            n_s_t = int(np.sum(sample_norm_arr == target_norm))
            n_s_r = int(np.sum(sample_norm_arr == reference_norm))
            if n_s_t == 0 or n_s_r == 0:
                raise ValueError(
                    f"sample_col={sample_col!r} has no valid samples in one of the groups "
                    f"(target={n_s_t}, reference={n_s_r})."
                )
            if sample_blocks is not None:
                _validate_blocks_have_variation(
                    sample_norm_arr,
                    sample_blocks,
                    np.ones(len(sample_norm_arr), dtype=bool),
                    block_col=str(block_col),
                    groupby=groupby,
                    target_group=target_group,
                    reference_group=reference_group,
                )
                n_possible_perms = 1
                for b in pd.unique(sample_blocks):
                    try:
                        if b is None or bool(pd.isna(b)):
                            continue
                    except (TypeError, ValueError):
                        pass
                    bmask = sample_blocks == b
                    nt_b = int(np.sum(sample_norm_arr[bmask] == target_norm))
                    nr_b = int(np.sum(sample_norm_arr[bmask] == reference_norm))
                    n_possible_perms *= math.comb(nt_b + nr_b, nt_b)
            else:
                n_possible_perms = math.comb(n_s_t + n_s_r, n_s_t)

            if n_possible_perms < 2:
                raise ValueError(
                    f"Too few samples to permute across conditions (target={n_s_t}, reference={n_s_r})."
                )
            if n_possible_perms < 50:
                logger.warning(
                    "Sample-level permutation with %d vs %d samples has only %d distinct "
                    "condition assignments; the attainable p-value floor is high (min p ≈ %.3f).",
                    n_s_t,
                    n_s_r,
                    n_possible_perms,
                    1.0 / n_possible_perms,
                )

    if permute_unit_eff == "cell":
        cell_warn_msg = (
            "program_mechanism_permutation_calibrated is permuting at the cell level "
            "(sample_col not provided or permute_unit='cell'). Cell-level permutation "
            "ignores inter-sample variation and can yield anti-conservative p-values when "
            "biological replicates exist; pass sample_col=... (and paired_replicates=True "
            "for paired donors) when replicates are available."
        )
        logger.warning("%s", cell_warn_msg)
        warnings.warn(cell_warn_msg, UserWarning, stacklevel=2)
        if blocks is not None:
            _validate_blocks_have_variation(
                norm_labels,
                blocks,
                contrast_mask,
                block_col=str(effective_block_col),
                groupby=groupby,
                target_group=target_group,
                reference_group=reference_group,
            )

    # Explicit contrast args win over any accidental collisions in partition_kwargs.
    kw = {
        **partition_kwargs,
        "groupby": groupby,
        "target_group": target_group,
        "reference_group": reference_group,
        "de": de,
    }
    if sample_col is not None:
        kw["sample_col"] = sample_col

    def _run(a: Any):
        res = partition_de_by_mechanism(a, **kw)
        gt = res.gene_table
        if support_col not in gt:
            raise KeyError(f"{support_col!r} missing from the partition gene table")
        return res, pd.to_numeric(gt[support_col], errors="coerce")

    observed_res, observed = _run(adata)

    # DE-selected membership is taken once, from the observed run, then frozen: letting it
    # vary per replicate would put DE-selection noise into the null instead of the
    # structural offset the calibration is meant to isolate.
    selected_index = None
    if restrict_to_selected:
        sel = getattr(observed_res, "selected", None)
        if sel is None or not len(sel):
            raise ValueError(
                "restrict_to_selected=True but the observed run selected no genes; "
                "relax the DE gates or set restrict_to_selected=False."
            )
        selected_index = set(sel.index)

    programs: dict[str, list[str]] = {}
    for name, genes in gene_sets.items():
        present = [g for g in dict.fromkeys(genes) if g in observed.index]
        present = [g for g in present if np.isfinite(observed.get(g, np.nan))]
        if selected_index is not None:
            present = [g for g in present if g in selected_index]
        if len(present) >= min_genes:
            programs[name] = present
        else:
            logger.warning(
                "program %s skipped: %d genes with finite support (< min_genes=%d)",
                name,
                len(present),
                min_genes,
            )
    if not programs:
        return pd.DataFrame(
            columns=[
                "n_genes",
                "observed_mean",
                "null_mean",
                "null_sd",
                "calibrated",
                "z",
                "p_perm",
                "n_perm_effective",
            ]
        )

    obs_mean = {k: float(observed.loc[v].mean()) for k, v in programs.items()}

    rng = np.random.default_rng(random_state)
    null: dict[str, list[float]] = {k: [] for k in programs}
    n_failed = 0
    perm_ad = adata.copy()
    for i in range(n_perm):
        # Preserve original label dtype/representation; only order changes.
        if permute_unit_eff == "paired_sample":
            assert samples is not None
            perm_ad.obs[groupby] = _flip_paired_donors(
                labels,
                norm_labels,
                samples,
                paired_donors,
                contrast_mask,
                target_norm,
                reference_norm,
                target_raw_rep,
                reference_raw_rep,
                rng,
            )
        elif permute_unit_eff == "sample":
            assert unit_ids is not None and sample_order is not None and sample_labels is not None
            perm_ad.obs[groupby] = _shuffle_samples_within_blocks(
                labels,
                unit_ids,
                sample_order,
                sample_labels,
                sample_blocks,
                contrast_mask,
                rng,
            )
        else:
            perm_ad.obs[groupby] = _shuffle_within_blocks(labels, blocks, rng, mask=contrast_mask)
        try:
            _, sup = _run(perm_ad)
        except Exception as exc:  # a degenerate shuffle must not kill the run
            n_failed += 1
            logger.warning("permutation %d failed (%s); skipped", i, type(exc).__name__)
            continue
        for k, v in programs.items():
            vals = sup.reindex(v).to_numpy(dtype=float)
            # Same gene list as the observation; all-NaN → drop this replicate.
            null[k].append(float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else np.nan)

    if n_failed == n_perm:
        logger.warning("all %d permutations failed; calibrated scores will be NaN", n_perm)

    rows = []
    for k, v in programs.items():
        arr = np.asarray([x for x in null[k] if np.isfinite(x)], dtype=float)
        n_eff = int(arr.size)
        o = obs_mean[k]
        if n_eff == 0:
            rows.append(
                {
                    "program": k,
                    "n_genes": len(v),
                    "observed_mean": o,
                    "null_mean": np.nan,
                    "null_sd": np.nan,
                    "calibrated": np.nan,
                    "z": np.nan,
                    "p_perm": np.nan,
                    "n_perm_effective": 0,
                }
            )
            continue
        m = float(arr.mean())
        s = float(arr.std(ddof=1)) if n_eff > 1 else np.nan
        calibrated = o - m
        # two-sided empirical p, centered on the null mean; Phipson and Smyth (2010)
        b = int(np.sum(np.abs(arr - m) >= abs(calibrated)))
        z = calibrated / s if (np.isfinite(s) and s > 0) else np.nan
        rows.append(
            {
                "program": k,
                "n_genes": len(v),
                "observed_mean": o,
                "null_mean": m,
                "null_sd": s,
                "calibrated": calibrated,
                "z": z,
                "p_perm": (b + 1) / (n_eff + 1),
                "n_perm_effective": n_eff,
            }
        )
    out = pd.DataFrame(rows).set_index("program")
    out.attrs["n_perm_requested"] = n_perm
    out.attrs["n_perm_failed"] = n_failed
    out.attrs["block_col"] = effective_block_col
    out.attrs["sample_col"] = sample_col
    out.attrs["paired_replicates"] = paired_replicates
    out.attrs["permute_unit"] = permute_unit_eff
    if n_possible_perms is not None:
        out.attrs["n_possible_permutations"] = int(n_possible_perms)
    return out
