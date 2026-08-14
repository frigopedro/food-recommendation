"""Testes das tabelas LaTeX geradas para o `paper/`.

Uma tabela .tex malformada e escrita em disco sem reclamacao e so falha depois, no
pdflatex. Uma com as colunas fora de ordem nao falha nunca: compila, entra no artigo e
conta uma historia errada sobre a curva de cold-start.
"""

from __future__ import annotations

import pandas as pd

from foodrec.report import tables


def _coldstart_frame() -> pd.DataFrame:
    """Curva de cold-start no formato que `eval.coldstart.user_coldstart_curve` produz.

    As faixas estao deliberadamente FORA de ordem nas linhas: e assim que elas chegam
    depois de um `pivot_table`, e e o que o teste precisa exercitar.
    """
    rows = []
    for model in ("most_popular", "two_tower"):
        for label, lo, value in [("5-9", 5, 0.10), ("20+", 20, 0.30), ("10-19", 10, 0.20)]:
            rows.append(
                {
                    "model": model,
                    "history_size": label,
                    "history_min": lo,
                    "n_queries": 100,
                    "recall@10": value,
                }
            )
    return pd.DataFrame(rows)


def test_coldstart_caption_has_balanced_braces():
    """Chaves desbalanceadas quebram o pdflatex -- e so o pdflatex acusa."""
    tex = tables.coldstart_table(_coldstart_frame())
    assert tex.count("{") == tex.count("}")


def test_all_tables_have_balanced_braces():
    """A mesma armadilha vale para as outras tabelas geradas."""
    results = pd.DataFrame(
        [
            {"protocol": "global", "model": m, "recall@1": v, "recall@5": v, "recall@10": v,
             "ndcg@10": v, "coverage@10": v}
            for m, v in [("random", 0.01), ("most_popular", 0.05), ("two_tower", 0.07),
                         ("oracle", 0.12)]
        ]
    )
    tex = tables.results_table(results, protocol="global", caption="Teste", label="tab:t")
    assert tex.count("{") == tex.count("}")

    ablation = tables.ablation_table({"synth_v1": results, "synth_v3": results})
    assert ablation.count("{") == ablation.count("}")


def test_coldstart_columns_in_numeric_order():
    """`10-19` precede `20+` na curva, mas nao em ordem alfabetica de string."""
    tex = tables.coldstart_table(_coldstart_frame())
    header = next(line for line in tex.splitlines() if line.startswith("Modelo &"))
    assert header.index("5-9") < header.index("10-19") < header.index("20+")


def test_coldstart_without_order_column_does_not_crash():
    """CSVs de runs antigos nao tem `history_min`; a tabela ainda precisa sair."""
    df = _coldstart_frame().drop(columns=["history_min"])
    tex = tables.coldstart_table(df)
    assert tex.count("{") == tex.count("}")
    assert r"\begin{tabular}" in tex


def _results_frame(with_ci: bool = False) -> pd.DataFrame:
    rows = []
    for model, r1 in [("most_popular", 0.10), ("two_tower", 0.09), ("oracle", 0.18)]:
        row = {
            "protocol": "intra_restaurante", "model": model,
            "recall@1": r1, "recall@10": r1 * 5, "ndcg@10": r1 * 3, "coverage@10": 0.5,
        }
        if with_ci:
            row["recall@1_lo"], row["recall@1_hi"] = r1 - 0.01, r1 + 0.01
        rows.append(row)
    return pd.DataFrame(rows)


def test_readme_table_omits_ci_column_when_absent():
    """Runs antigos nao tem as colunas de intervalo; a tabela ainda precisa sair."""
    md = tables.readme_results_table(_results_frame(with_ci=False))
    assert "IC 95%" not in md
    assert md.splitlines()[0].count("|") == 6


def test_readme_table_includes_ci_when_present():
    md = tables.readme_results_table(_results_frame(with_ci=True))
    assert "IC 95%" in md
    assert "[0.0900, 0.1100]" in md


def test_readme_table_has_no_latex_markup():
    """Os nomes de exibicao carregam \\textbf e \\quad, que no Markdown apareceriam crus."""
    md = tables.readme_results_table(_results_frame())
    assert "\\textbf" not in md and "\\quad" not in md and "\\textit" not in md


def test_write_readme_table_preserves_the_marker(tmp_path):
    """O marcador precisa sobreviver, senao a segunda execucao de `make report` falha."""
    readme = tmp_path / "README.md"
    readme.write_text(
        "antes\n\n<!-- TABELA-RESULTADOS -->\n\n| velho |\n|---|\n\n"
        "<!-- /TABELA-RESULTADOS -->\n\ndepois\n"
    )
    tables.write_readme_table("| novo |\n|---|", readme)

    text = readme.read_text()
    assert "<!-- TABELA-RESULTADOS -->" in text
    assert "| novo |" in text and "| velho |" not in text
    assert text.startswith("antes") and text.rstrip().endswith("depois")

    # Reexecutar nao pode acumular tabelas: foi exatamente esse o bug do delimitador aberto.
    tables.write_readme_table("| terceiro |", readme)
    final = readme.read_text()
    assert "| terceiro |" in final
    assert "| novo |" not in final
    assert final.count("<!-- TABELA-RESULTADOS -->") == 1
