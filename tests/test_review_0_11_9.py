"""Regressions from the statistical review of 0.11.8."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

import scatrans as scat
from scatrans._permutation import run_permutation_test

HARD = ["transcription-driven", "stabilization-driven"]


def _residual_table(n: int = 2000, **extra) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    cols = {
        "unspliced_excess_residual": rng.normal(0, 1, n),
        "logFC": rng.normal(1, 1, n),
        "valid_expr": True,
    }
    return pd.DataFrame({**cols, **extra}, index=[f"g{i}" for i in range(n)])


def test_support_does_not_depend_on_number_of_unexpressed_genes():
    expressed = _residual_table()
    silent = pd.DataFrame(
        {"unspliced_excess_residual": 0.0, "logFC": 0.1, "valid_expr": False},
        index=[f"low{i}" for i in range(1800)],
    )
    alone, _ = scat.tl.annotate_mechanism_class(expressed)
    mixed, _ = scat.tl.annotate_mechanism_class(pd.concat([expressed, silent]))
    np.testing.assert_allclose(
        alone["transcription_support"], mixed.loc[expressed.index, "transcription_support"]
    )
    assert (alone["mechanism_class"] == mixed.loc[expressed.index, "mechanism_class"]).all()
    assert set(mixed.loc[silent.index, "mechanism_class"]) == {"unknown"}


def test_significant_residual_of_the_wrong_sign_does_not_confirm_a_label():
    table = _residual_table(301, unspliced_excess_se=0.5)
    table["logFC"] = 1.0
    table["unspliced_excess_residual"] -= 5.0
    table.iloc[-1, 0] = -2.5  # far above the median, yet 5 SE below zero
    out, _ = scat.tl.annotate_mechanism_class(table)
    assert out["transcription_support"].iloc[-1] > 0.5
    assert out["mechanism_class"].iloc[-1] == "ambiguous"


def test_ora_breaks_padj_ties_by_pvalue():
    rng = np.random.default_rng(0)
    universe = [f"G{i}" for i in range(2000)]
    sets = {f"S{i}": list(rng.choice(universe, 40, replace=False)) for i in range(60)}
    res = scat.run_enrichment(
        universe[:150], sets, universe=universe, return_all=True, verbose=False
    )
    assert res["p.adjust"].nunique() < len(res)
    assert res["pvalue"].is_monotonic_increasing


def test_gsea_zero_fdr_is_reported_at_permutation_resolution():
    pytest.importorskip("gseapy")
    genes = [f"G{i}" for i in range(1000)]
    ranking = pd.Series(np.linspace(3, -3, 1000), index=genes)
    absent = [f"X{i}" for i in range(100)]
    res = scat.run_gsea(
        ranking, {"TOP": genes[:40] + absent, "END": genes[-40:]}, nperm=100, verbose=False
    )
    assert (res["p.adjust"] == 0).any()
    assert res["neg_log10_padj"].max() == pytest.approx(2.0)
    assert res.set_index("Term").loc["TOP", "TermSize"] == 40  # tested, not annotated

    import matplotlib.pyplot as plt

    fig, ax = scat.pl.enrich_barplot(res, show=False)
    assert max(p.get_width() for p in ax.patches) == pytest.approx(2.0)
    plt.close(fig)


def _pseudobulk_adata(group_col: str):
    import anndata as ad

    rng = np.random.default_rng(0)
    base = rng.gamma(1, 4, 80) + 1
    rows, obs = [], []
    for cond in ("ctl", "trt"):
        for rep in range(3):
            mean = (
                base
                * np.exp(rng.normal(0, 0.1, 80))
                * (np.where(np.arange(80) < 15, 3, 1) if cond == "trt" else 1)
            )
            rows.append(rng.poisson(mean, (30, 80)))
            obs += [(cond, f"{cond}{rep}", f"d{rep}")] * 30
    counts = np.vstack(rows).astype(float)
    adata = ad.AnnData(
        counts,
        obs=pd.DataFrame(
            obs, columns=[group_col, "sample", "donor"], index=[f"c{i}" for i in range(len(obs))]
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(80)]),
    )
    adata.layers["counts"] = counts.copy()
    return adata


def test_pydeseq2_accepts_group_column_names_that_are_not_identifiers():
    pytest.importorskip("pydeseq2")
    _, de = scat.differential_expression(
        _pseudobulk_adata("disease state (v2)"),
        groupby="disease state (v2)",
        target_group="trt",
        reference_group="ctl",
        use_pseudobulk=True,
        sample_col="sample",
    )
    assert de.loc[[f"g{i}" for i in range(15)], "logFC"].median() > 1.0


def test_paired_replicates_with_pseudobulk_warns(caplog):
    with caplog.at_level(logging.WARNING):
        scat.differential_expression(
            _pseudobulk_adata("condition"),
            groupby="condition",
            target_group="trt",
            reference_group="ctl",
            use_pseudobulk=True,
            pseudobulk_de_backend="scanpy",
            sample_col="donor",
            paired_replicates=True,
        )
    assert any("treated as unpaired" in r.getMessage() for r in caplog.records)


def test_repeated_shuffles_cannot_beat_the_exact_permutation_floor(monkeypatch):
    """3 vs 3 samples: 19 non-identity assignments, so P >= 1/20 however large n_perm is."""
    import inspect
    from types import SimpleNamespace

    import scatrans._permutation as perm

    n = 5
    monkeypatch.setattr(
        perm, "_single_permutation_task", lambda *a, **k: (np.zeros(n), np.zeros(n))
    )
    monkeypatch.setattr(
        perm, "Parallel", lambda **_: lambda tasks: [f(*a, **k) for f, a, k in tasks]
    )
    params = inspect.signature(run_permutation_test).parameters
    kwargs = {k: None for k, p in params.items() if p.default is inspect.Parameter.empty}
    kwargs.update(
        n_perm=400,
        effective_n_jobs=1,
        random_seed=0,
        adata=SimpleNamespace(n_vars=n),
        real_score=np.ones(n),
        real_residual=np.ones(n),
        valid_expr=np.ones(n, dtype=bool),
    )
    out = run_permutation_test(**kwargs, n_distinct=19)
    np.testing.assert_allclose(out[0], 1 / 20)
    np.testing.assert_allclose(out[2], 1 / 20)
    assert out[4] is False  # FDR not used for such a small space
    np.testing.assert_allclose(run_permutation_test(**kwargs)[0], 1 / 401)
