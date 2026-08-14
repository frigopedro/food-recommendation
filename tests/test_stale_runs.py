"""Deteccao de run mais antigo que os dados que ele descreve.

Um run treinado antes de os dados serem regerados produz um `results.csv` valido, com
metricas plausiveis, que descreve um dataset que nao existe mais. Numa tabela de ablacao
isso vira efeito do gerador quando na verdade e troca de substrato. O unico sinal
disponivel e o mtime.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from foodrec.report import build


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """Um `data/processed` e um `runs/` isolados, com mtimes sob controle."""
    processed = tmp_path / "processed"
    runs = tmp_path / "runs"
    (processed / "synth_x").mkdir(parents=True)
    runs.mkdir()
    monkeypatch.setattr(build, "PROCESSED", processed)
    monkeypatch.setattr(build, "RUNS", runs)
    return processed, runs


def _escreve(processed, runs, *, dados_em: float, run_em: float):
    dados = processed / "synth_x" / "interactions.parquet"
    pd.DataFrame({"user_id": ["u1"], "item_id": ["i1"]}).to_parquet(dados)
    os.utime(dados, (dados_em, dados_em))

    run_dir = runs / "synth_x_abc123"
    run_dir.mkdir()
    results = run_dir / "results.csv"
    pd.DataFrame({"model": ["two_tower"], "recall@1": [0.1]}).to_csv(results, index=False)
    os.utime(results, (run_em, run_em))
    return run_dir


def test_detects_run_older_than_its_data(fake_repo):
    """O caso real: dados regerados depois do ultimo treino."""
    processed, runs = fake_repo
    run_dir = _escreve(processed, runs, dados_em=2_000_000, run_em=1_000_000)
    assert build.warn_if_stale("synth_x", run_dir) is True


def test_run_newer_than_data_does_not_warn(fake_repo):
    processed, runs = fake_repo
    run_dir = _escreve(processed, runs, dados_em=1_000_000, run_em=2_000_000)
    assert build.warn_if_stale("synth_x", run_dir) is False


def test_missing_data_does_not_warn(fake_repo):
    """Dataset ausente e outro problema, com outra mensagem -- nao e obsolescencia."""
    _, runs = fake_repo
    run_dir = runs / "synth_x_abc123"
    run_dir.mkdir()
    pd.DataFrame({"model": ["x"]}).to_csv(run_dir / "results.csv", index=False)
    assert build.warn_if_stale("synth_x", run_dir) is False


def test_warning_reaches_the_log(fake_repo, caplog):
    """Um aviso que nao aparece no log de `make report` nao serve para nada."""
    processed, runs = fake_repo
    run_dir = _escreve(processed, runs, dados_em=2_000_000, run_em=1_000_000)
    with caplog.at_level("WARNING"):
        build.warn_if_stale("synth_x", run_dir)
    assert "RUN DESATUALIZADO" in caplog.text


def _results(models: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"protocol": "intra_restaurante", "model": m, "recall@1": 0.1} for m in models]
    )


def test_same_model_sets_are_comparable():
    same = {
        "synth_v1": _results(["random", "most_popular", "two_tower"]),
        "synth_v2": _results(["random", "most_popular", "two_tower"]),
    }
    assert build.mismatched_models(same) == ""


def test_detects_runs_from_different_code_versions():
    """O caso real: um dataset foi retreinado depois de um baseline novo entrar, outro nao.

    A coluna "melhor baseline" e um maximo sobre os modelos presentes, entao comparar os
    dois tira o maximo de conjuntos diferentes. `warn_if_stale` nao pega: os dois runs sao
    mais novos que os dados, so nao sao contemporaneos entre si.
    """
    mixed = {
        "synth_v1": _results(["random", "most_popular", "personal_history", "two_tower"]),
        "synth_v2": _results(["random", "most_popular", "two_tower"]),
    }
    msg = build.mismatched_models(mixed)
    assert msg
    assert "personal_history" in msg
    assert "synth_v1" in msg and "synth_v2" in msg


def test_comparison_of_a_single_run_is_always_valid():
    assert build.mismatched_models({"synth_v3": _results(["random"])}) == ""
