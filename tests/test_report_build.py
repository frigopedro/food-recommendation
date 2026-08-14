"""O relatorio precisa sempre compilar.

`paper/main.tex` da `\\input` em uma tabela por experimento, e enquanto o resultado nao
existe o pdflatex falha no documento inteiro. Por isso `make report` sempre escreve todos
os arquivos, com um marcador [PENDENTE] no lugar do que ainda nao foi produzido.
"""

from __future__ import annotations

import re

from foodrec.paths import PAPER, PAPER_TABLES
from foodrec.report import tables

INPUT_RE = re.compile(r"\\input\{([^}]+)\}")


def test_every_paper_input_has_a_file():
    """Um `\\input` sem arquivo derruba a compilacao inteira, nao so aquela secao."""
    main = (PAPER / "main.tex").read_text(encoding="utf-8")
    referenced = INPUT_RE.findall(main)
    assert referenced, "main.tex deveria dar \\input em pelo menos uma tabela"

    faltando = [ref for ref in referenced if not (PAPER / ref).exists()]
    assert not faltando, (
        f"main.tex referencia arquivos inexistentes: {faltando}. "
        "Rode `make report` -- ele escreve um marcador [PENDENTE] para o que ainda nao "
        "foi produzido."
    )


def test_generated_tables_have_balanced_braces():
    """Vale para os marcadores tambem: eles entram no mesmo pdflatex."""
    for path in PAPER_TABLES.glob("*.tex"):
        content = path.read_text(encoding="utf-8")
        assert content.count("{") == content.count("}"), f"{path.name}: chaves desbalanceadas"


def test_placeholder_marker_is_valid_latex():
    tex = tables.placeholder("Alguma tabela.", "make alguma-coisa")
    assert tex.count("{") == tex.count("}")
    assert "PENDENTE" in tex


def test_placeholder_marker_carries_the_label():
    """Sem o label, o `\\ref` da prosa vira `??` -- e `??` nao quebra a compilacao."""
    tex = tables.placeholder("Alguma tabela.", "make alguma-coisa", label="tab:alguma")
    assert r"\label{tab:alguma}" in tex
    assert tex.count("{") == tex.count("}")


def test_every_paper_ref_has_a_label():
    """Uma `\\ref` sem `\\label` renderiza `??` no PDF, silenciosamente.

    O caso concreto: a prosa do cold-start de restaurante referencia a tabela intra-
    restaurante, que so existe depois de um retreino. Enquanto o retreino nao roda, o
    lugar dela e ocupado por um marcador [PENDENTE] -- que precisa carregar o mesmo label,
    senao a referencia some sem avisar ninguem.
    """
    fontes = [(PAPER / "main.tex").read_text(encoding="utf-8")]
    fontes += [p.read_text(encoding="utf-8") for p in PAPER_TABLES.glob("*.tex")]
    juntas = "\n".join(fontes)

    labels = set(re.findall(r"\\label\{([^}]+)\}", juntas))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", juntas))

    faltando = sorted(refs - labels)
    assert not faltando, (
        f"referencias sem \\label correspondente: {faltando}. "
        "Elas viram `??` no PDF sem quebrar a compilacao."
    )


def test_underscore_never_escapes_into_latex():
    """`synth_v3` numa legenda vira subscrito matematico e derruba a compilacao.

    O erro (`Missing $ inserted`) aparece longe do ponto onde o texto foi montado e so
    quando alguem finalmente compila o artigo -- foi assim que ele chegou ao repositorio.
    """
    assert tables.tex_escape("synth_v3") == r"synth\_v3"
    assert tables.tex_escape("100%") == r"100\%"
    assert tables.tex_escape("a & b") == r"a \& b"


def test_no_generated_table_has_raw_underscore():
    """Varre o que `make report` produziu: `_` fora de \\texttt e de comentario e erro."""
    for path in PAPER_TABLES.glob("*.tex"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue          # comentario LaTeX: nao e compilado
            sem_escapados = line.replace(r"\_", "")
            assert "_" not in sem_escapados, f"{path.name}:{n} tem `_` nao escapado"
