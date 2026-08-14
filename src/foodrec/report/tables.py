"""Geracao de tabelas LaTeX a partir dos artefatos de avaliacao.

Nenhum numero e copiado a mao para o `paper/`: toda celula vem de um `results.csv`, cujo
caminho entra como comentario no .tex gerado.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from foodrec.models import baselines_only
from foodrec.paths import PAPER_TABLES

# Nomes de exibicao: o `_` do identificador quebra o LaTeX.
DISPLAY_NAMES = {
    "random": "Aleatório",
    "most_popular": "Popularidade global",
    "context_popularity": "Popularidade por contexto",
    "restaurant_popularity": "Popularidade no restaurante",
    "item_knn": "Item-kNN (co-ocorrência)",
    "personal_history": "Histórico pessoal (repetição)",
    "content_knn_taxonomia_max": "Content-kNN taxonomia (máx)",
    "content_knn_taxonomia_mean": "Content-kNN taxonomia (média)",
    "content_knn_texto_max": "Content-kNN texto (máx)",
    "content_knn_texto_mean": "Content-kNN texto (média)",
    "fusion_pop_content": "Fusão: pop. + conteúdo",
    "fusion_pop_history": "Fusão: pop. + histórico",
    "fusion_pop_content_history": "Fusão: pop. + conteúdo + histórico",
    "two_tower": r"\textbf{Two-Tower (proposto)}",
    "two_tower_no_context": r"\quad ablação: sem contexto",
    "two_tower_no_content": r"\quad ablação: sem conteúdo",
    "oracle": r"\textit{Oracle (teto de Bayes)}",
}

MODEL_ORDER = list(DISPLAY_NAMES)

# Rotulos curtos: cabecalhos como `coverage@10` sao mais largos que as celulas e estouram
# a largura de texto com seis colunas numericas.
SHORT_METRIC = {
    "recall@1": "R@1", "recall@5": "R@5", "recall@10": "R@10", "recall@20": "R@20",
    "ndcg@10": "NDCG@10", "map@10": "MAP@10", "coverage@10": "Cov@10",
    "novelty@10": "Nov@10",
}


def _head(metric: str) -> str:
    return SHORT_METRIC.get(metric, metric.replace("_", r"\_"))


def _ci(row, metric: str) -> str:
    """Intervalo de confianca de 95% por bootstrap, quando o run o gravou.

    O protocolo promete IC e metade das conclusoes do relatorio sao diferencas pequenas;
    sem a coluna, quem le nao tem como julgar se `0.0959` e `0.0948` diferem.
    """
    lo, hi = row.get(f"{metric}_lo"), row.get(f"{metric}_hi")
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return "--"
    return f"[{lo:.4f}, {hi:.4f}]"


def tex_escape(s: object) -> str:
    """Escapa os caracteres que o LaTeX interpreta em modo texto.

    Nomes de dataset como `synth_v3` entram em legendas e celulas vindos direto do
    diretorio do run. O `_` e subscrito matematico em LaTeX, entao um nome nao escapado
    produz `Missing $ inserted` e derruba a compilacao do documento inteiro -- longe do
    ponto onde o texto foi montado, e so quando alguem finalmente compila o artigo.
    """
    out = str(s)
    for char, repl in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
        ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
        ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
    ):
        out = out.replace(char, repl)
    return out


def _history_lower_bound(label: object) -> float:
    """Limite inferior de uma faixa de historico (`"0"`, `"5-9"`, `"20+"`).

    A ordenacao sai do PROPRIO rotulo, e nao de uma coluna auxiliar, para que CSVs de runs
    antigos -- que nao tem `history_min` -- tambem saiam na ordem certa. Rotulo em formato
    inesperado vai para o fim em vez de derrubar a geracao do relatorio.
    """
    head = str(label).split("-")[0].rstrip("+")
    try:
        return float(head)
    except ValueError:
        return float("inf")


def _fmt(x: float, bold: bool = False) -> str:
    if pd.isna(x):
        return "--"
    s = f"{x:.4f}"
    return rf"\textbf{{{s}}}" if bold else s


def results_table(
    results: pd.DataFrame,
    protocol: str,
    metrics: tuple[str, ...] = ("recall@1", "recall@10", "ndcg@10", "coverage@10"),
    caption: str = "",
    label: str = "tab:results",
    source: str = "",
    ci_metric: str | None = "recall@1",
) -> str:
    """Tabela de resultados de UM protocolo, com intervalo de confianca da metrica principal.

    O melhor valor de cada coluna vai em negrito, EXCLUINDO o oracle: ele nao compete com
    os modelos, ele delimita o que e alcancavel. Marca-lo como vencedor confundiria teto
    com resultado.
    """
    df = results[results["protocol"] == protocol].set_index("model")
    df = df.reindex([m for m in MODEL_ORDER if m in df.index])

    competitors = df.drop(index=["oracle"], errors="ignore")
    best = {m: competitors[m].max() for m in metrics if m in competitors.columns}
    com_ci = ci_metric is not None and f"{ci_metric}_lo" in df.columns

    cabecalhos = []
    for m in metrics:
        cabecalhos.append(_head(m))
        if com_ci and m == ci_metric:
            cabecalhos.append(r"IC 95\%")

    lines = [
        f"% gerado automaticamente a partir de {source or 'runs/*/results.csv'}",
        "% NAO EDITAR A MAO -- regenerar com `make report`",
        r"\begin{table}[!htb]",
        r"\centering",
        r"\footnotesize",
        # tabcolsep menor: com a coluna de IC os 6pt padrao nao cabem na largura da SBC.
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "r" * len(cabecalhos) + "}",
        r"\toprule",
        "Modelo & " + " & ".join(cabecalhos) + r" \\",
        r"\midrule",
    ]

    for model, row in df.iterrows():
        cells = []
        for m in metrics:
            v = row.get(m, float("nan"))
            cells.append(_fmt(v, bold=(model != "oracle" and v == best.get(m))))
            if com_ci and m == ci_metric:
                cells.append(_ci(row, m))
        if model == "oracle":
            lines.append(r"\midrule")
        lines.append(f"{DISPLAY_NAMES.get(model, model)} & " + " & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


PROTOCOL_NAMES = {"intra_restaurante": "Intra-restaurante", "global": "Global"}


def results_table_dual(
    results: pd.DataFrame,
    blocks: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("intra_restaurante", ("recall@1", "recall@10", "coverage@10")),
        ("global", ("recall@1", "recall@10")),
    ),
    ci_metric: str = "recall@1",
    caption: str = "",
    label: str = "tab:results",
    source: str = "",
) -> str:
    """Os dois protocolos na mesma tabela, um bloco de colunas para cada.

    Duas tabelas de 17 linhas custam quase uma pagina do limite de 15. O bloco global
    carrega menos colunas porque responde a uma pergunta so -- quanto o modelo perde
    quando os candidatos deixam de ser o cardapio -- e nao cabe na largura de texto. O IC
    de 95% entra so no primeiro bloco, que e onde o relatorio faz as comparacoes.
    """
    blocos = {p: results[results["protocol"] == p].set_index("model") for p, _ in blocks}
    ordem = [m for m in MODEL_ORDER if any(m in b.index for b in blocos.values())]
    primeiro = blocks[0][0]
    com_ci = f"{ci_metric}_lo" in blocos[primeiro].columns

    melhores = {}
    for p, metrics in blocks:
        competidores = blocos[p].drop(index=["oracle"], errors="ignore")
        for m in metrics:
            if m in competidores.columns:
                melhores[(p, m)] = competidores[m].max()

    larguras = [len(ms) + (1 if com_ci and p == primeiro and ci_metric in ms else 0)
                for p, ms in blocks]
    cabecalho_grupos = " & ".join(
        rf"\multicolumn{{{w}}}{{c}}{{{PROTOCOL_NAMES.get(p, p)}}}"
        for (p, _), w in zip(blocks, larguras, strict=True)
    )
    inicio = 2
    cmids = []
    for w in larguras:
        cmids.append(rf"\cmidrule(lr){{{inicio}-{inicio + w - 1}}}")
        inicio += w
    subcabecalho = []
    for p, metrics in blocks:
        for m in metrics:
            subcabecalho.append(_head(m))
            if com_ci and p == primeiro and m == ci_metric:
                subcabecalho.append(r"IC 95\%")

    lines = [
        f"% gerado automaticamente a partir de {source or 'runs/*/results.csv'}",
        "% NAO EDITAR A MAO -- regenerar com `make report`",
        r"\begin{table}[!htb]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "r" * sum(larguras) + "}",
        r"\toprule",
        f"& {cabecalho_grupos}" + r" \\",
        " ".join(cmids),
        "Modelo & " + " & ".join(subcabecalho) + r" \\",
        r"\midrule",
    ]

    for model in ordem:
        cells = []
        for p, metrics in blocks:
            row = blocos[p].loc[model] if model in blocos[p].index else None
            for m in metrics:
                v = float("nan") if row is None else row.get(m, float("nan"))
                cells.append(_fmt(v, bold=(model != "oracle" and v == melhores.get((p, m)))))
                if com_ci and p == primeiro and m == ci_metric:
                    cells.append("--" if row is None else _ci(row, m))
        if model == "oracle":
            lines.append(r"\midrule")
        lines.append(f"{DISPLAY_NAMES.get(model, model)} & " + " & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def ablation_table(
    results_by_version: dict[str, pd.DataFrame],
    protocol: str = "intra_restaurante",
    metric: str = "recall@1",
    label: str = "tab:ablation-generator",
) -> str:
    """Ablacao do GERADOR (V1/V2/V3) -- a tabela que responde a critica do professor.

    Mostra o ganho do Two-Tower sobre a melhor baseline crescendo conforme o gerador deixa
    de ser trivial, e o gap para o oracle se abrindo. Se o ganho NAO crescer de V1 para V3,
    a ablacao esta dizendo que os mecanismos adicionados nao produziram estrutura
    aprendivel -- o que tambem e um resultado, e precisa ser reportado como tal.
    """
    rows = []
    for version, df in results_by_version.items():
        sub = df[df["protocol"] == protocol].set_index("model")[metric]
        baselines = sub[baselines_only(sub.index)]
        best_base = baselines.max()
        tt = sub.get("two_tower", float("nan"))
        oracle = sub.get("oracle", float("nan"))
        rows.append(
            {
                "versao": version,
                "melhor baseline": best_base,
                "Two-Tower": tt,
                "ganho": tt - best_base,
                "oracle": oracle,
                "gap p/ oracle": oracle - tt,
            }
        )

    df = pd.DataFrame(rows)
    lines = [
        "% gerado automaticamente -- NAO EDITAR A MAO",
        r"\begin{table}[!htb]", r"\centering", r"\small",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Gerador & Melhor baseline & Two-Tower & Ganho & Oracle & Gap p/ oracle \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{tex_escape(r['versao'])} & {_fmt(r['melhor baseline'])} & {_fmt(r['Two-Tower'])} & "
            f"{r['ganho']:+.4f} & {_fmt(r['oracle'])} & {r['gap p/ oracle']:+.4f} " + r"\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{Ablação do gerador, {metric} no protocolo {protocol.replace('_', ' ')}. As "
        r"três versões diferem apenas nos mecanismos ligados. Ganho é a diferença para a "
        r"melhor baseline; gap é a distância até o oracle.}",
        rf"\label{{{label}}}", r"\end{table}",
    ]
    return "\n".join(lines)


def density_table(
    results_by_dataset: dict[str, pd.DataFrame],
    orders_per_user: dict[str, int],
    protocol: str = "intra_restaurante",
    metric: str = "recall@1",
    label: str = "tab:density",
) -> str:
    """Varredura de densidade: ganho sobre a popularidade por pedidos/usuario.

    Testa a hipotese registrada em docs/calibracao.md: o Two-Tower empata com a
    popularidade porque estima o embedding do usuario a partir de poucas observacoes. Se
    o ganho cresce com a densidade, a esparsidade era o gargalo; se nao cresce, ela esta
    descartada e a investigacao volta para a especificacao do gerador.
    """
    rows = []
    for dataset, df in results_by_dataset.items():
        sub = df[df["protocol"] == protocol].set_index("model")[metric]
        baselines = sub[baselines_only(sub.index)]
        best_base = baselines.max()
        tt = sub.get("two_tower", float("nan"))
        oracle = sub.get("oracle", float("nan"))
        rows.append(
            {
                "pedidos": orders_per_user.get(dataset, float("nan")),
                "melhor baseline": best_base,
                "Two-Tower": tt,
                "ganho": tt - best_base,
                # Distancia absoluta ate o teto, e nao a fracao da margem: com margens
                # pequenas a fracao imprime percentuais enormes e sem significado.
                "gap p/ oracle": oracle - tt,
                "oracle": oracle,
            }
        )

    out = pd.DataFrame(rows).sort_values("pedidos")
    lines = [
        "% gerado automaticamente -- NAO EDITAR A MAO",
        r"\begin{table}[!htb]", r"\centering", r"\small",
        r"\begin{tabular}{rrrrrr}", r"\toprule",
        r"Pedidos/usuário & Melhor baseline & Two-Tower & Ganho & Oracle & Gap p/ oracle \\",
        r"\midrule",
    ]
    for _, r in out.iterrows():
        lines.append(
            f"{int(r['pedidos'])} & {_fmt(r['melhor baseline'])} & {_fmt(r['Two-Tower'])} & "
            f"{r['ganho']:+.4f} & {_fmt(r['oracle'])} & {r['gap p/ oracle']:+.4f} " + r"\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{Varredura de densidade, {metric} no protocolo {protocol.replace('_', ' ')}. "
        r"Os datasets são idênticos exceto pelo número médio de pedidos por usuário. Ganho é a "
        r"diferença para a melhor baseline; gap é a distância até o oracle.}",
        rf"\label{{{label}}}", r"\end{table}",
    ]
    return "\n".join(lines)


def context_slice_table(
    df: pd.DataFrame,
    metric: str = "recall@1",
    label: str = "tab:context-slices",
    caption: str | None = None,
) -> str:
    """Ganho das features de contexto onde o contexto IMPORTA.

    As regras do gerador sao conjuntivas e disparam em poucas interacoes, entao o efeito
    se dilui na media global. A comparacao decisiva nao e o Recall medio, e o CONTRASTE
    entre as duas fatias: se o ganho do modelo com contexto sobre a ablacao sem contexto
    for igual nas duas, isso caracteriza ruido de treino, e nao aprendizado de contexto.
    """
    from foodrec.eval.slices import context_gain_report

    gain = context_gain_report(df, metric=metric)
    if "ganho" not in gain.columns:
        raise ValueError(
            "o CSV de fatias nao tem as duas variantes (two_tower e two_tower_no_context); "
            "a ablacao `no_context` precisa estar ligada no config"
        )

    nomes = {
        "regra_dispara": "Regra de contexto dispara",
        "regra_nao_dispara": "Nenhuma regra dispara",
        "todas": r"\textit{Todas as consultas}",
    }
    ordem = [s for s in ("regra_dispara", "regra_nao_dispara", "todas") if s in gain.index]

    lines = [
        "% gerado automaticamente -- NAO EDITAR A MAO",
        r"\begin{table}[!htb]", r"\centering", r"\small",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Fatia & $n$ & Sem contexto & Com contexto & Ganho \\",
        r"\midrule",
    ]
    for s in ordem:
        r = gain.loc[s]
        if s == "todas":
            lines.append(r"\midrule")
        lines.append(
            f"{nomes[s]} & {int(r['n_queries'])} & {_fmt(r['two_tower_no_context'])} & "
            f"{_fmt(r['two_tower'])} & {r['ganho']:+.4f} " + r"\\"
        )
    if caption is None:
        caption = (
            f"Efeito das features de contexto por fatia, {metric}. O que interessa é o "
            "contraste entre as duas primeiras linhas: ganho semelhante onde nenhuma regra "
            "dispara indica ruído de treino."
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}", r"\end{table}",
    ]
    return "\n".join(lines)


def coldstart_items_table(
    df: pd.DataFrame,
    kind: str = "item",
    label: str | None = None,
) -> str:
    """Cold-start de item ou de restaurante: entidades ausentes do treino.

    A leitura que interessa nao e o valor absoluto, e a QUEDA da ablacao `no_content`: se
    ela nao colapsar, o ramo de conteudo nao e o mecanismo de recuperacao de item novo, e
    a afirmacao de que o embedding textual resolve cold-start fica sem suporte.
    """
    # Sem `_` no label: hyperref trata o argumento de \label como chave.
    label = label or f"tab:coldstart-{kind.replace('_', '-')}"
    df = df.set_index("model").reindex([m for m in MODEL_ORDER if m in set(df["model"])])
    metrics = [c for c in ("recall@1", "recall@10", "ndcg@10") if c in df.columns]

    competitors = df.drop(index=["oracle"], errors="ignore")
    best = {m: competitors[m].max() for m in metrics}

    entidade = "restaurante" if kind.startswith("restaurant") else "item"
    protocolo = (
        " Ranqueamento restrito ao cardápio do restaurante da consulta: a pergunta é se o "
        "cardápio recém-cadastrado pode ser ordenado, não se ele é descoberto sozinho."
        if kind.endswith("_within")
        else ""
    )
    lines = [
        "% gerado automaticamente -- NAO EDITAR A MAO",
        r"\begin{table}[!htb]", r"\centering", r"\small",
        r"\begin{tabular}{lr" + "r" * len(metrics) + "}", r"\toprule",
        r"Modelo & $n$ & " + " & ".join(m.replace("_", r"\_") for m in metrics) + r" \\",
        r"\midrule",
    ]
    for model, row in df.iterrows():
        cells = [_fmt(row[m], bold=(model != "oracle" and row[m] == best.get(m))) for m in metrics]
        lines.append(
            f"{DISPLAY_NAMES.get(model, model)} & {int(row['n_queries'])} & "
            + " & ".join(cells) + r" \\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{Cold-start de {entidade}: consultas cujo alvo nunca apareceu no treino. A "
        r"comparação relevante é com a ablação sem conteúdo, a única via de recuperação de "
        rf"uma entidade sem embedding de ID treinado.{protocolo}}}",
        rf"\label{{{label}}}", r"\end{table}",
    ]
    return "\n".join(lines)


# Subconjunto de modelos da curva de cold-start: as 17 linhas ocupam meia pagina e a
# leitura da curva compara o modelo com a popularidade, a repeticao de pedido e o teto.
COLDSTART_MODELS = (
    "random", "most_popular", "item_knn", "personal_history",
    "two_tower", "two_tower_no_context", "two_tower_no_content", "oracle",
)


def coldstart_table(df: pd.DataFrame, metric: str = "recall@10", label: str = "tab:coldstart") -> str:
    """Curva de cold-start de usuario: modelos nas linhas, tamanho de historico nas colunas."""
    pivot = df.pivot_table(index="model", columns="history_size", values=metric, observed=False)
    pivot = pivot.reindex([m for m in MODEL_ORDER if m in pivot.index and m in COLDSTART_MODELS])

    # Ordena pelo limite inferior da faixa: alfabeticamente "10-19" < "20+" < "5-9".
    pivot = pivot.reindex(columns=sorted(pivot.columns, key=_history_lower_bound))

    lines = [
        "% gerado automaticamente -- NAO EDITAR A MAO",
        r"\begin{table}[!htb]", r"\centering", r"\small",
        r"\begin{tabular}{l" + "r" * len(pivot.columns) + "}", r"\toprule",
        "Modelo & " + " & ".join(str(c) for c in pivot.columns) + r" \\",
        r"\midrule",
    ]
    for model, row in pivot.iterrows():
        lines.append(
            f"{DISPLAY_NAMES.get(model, model)} & " + " & ".join(_fmt(v) for v in row) + r" \\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{Cold-start de usuário: {metric} por número de interações no treino. Faixas "
        r"com menos de 30 consultas são omitidas.}",
        rf"\label{{{label}}}", r"\end{table}",
    ]
    return "\n".join(lines)


def placeholder(what: str, how: str, label: str | None = None) -> str:
    """Marcador para um artefato ainda nao produzido.

    O `main.tex` da `\\input` em todas as tabelas, inclusive nas que dependem de runs
    caros. Sem arquivo o relatorio nao compila; com arquivo vazio a secao some sem deixar
    rastro. O marcador diz no PDF qual comando falta, e carrega o `label` para o `\\ref`
    da prosa em volta nao virar um `??` silencioso.
    """
    lines = [
        "% gerado automaticamente -- artefato ainda nao produzido",
        r"\begin{center}\fbox{\parbox{0.9\linewidth}{\small",
        rf"\textbf{{[PENDENTE]}} {what}\\",
        rf"Gerar com: \texttt{{{how}}}",
        r"}}\end{center}",
    ]
    if label:
        lines.append(rf"\label{{{label}}}")
    return "\n".join(lines)


def write(content: str, filename: str, out_dir: Path = PAPER_TABLES) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(content, encoding="utf-8")
    return path


def readme_results_table(results: pd.DataFrame, protocol: str = "intra_restaurante") -> str:
    """Tabela de resultados do README, em Markdown.

    Escrita por `make report` pelo mesmo motivo que as tabelas do artigo: o README e a
    primeira coisa que um avaliador le, e um numero copiado a mao ali envelhece no primeiro
    re-treino sem que nada denuncie.
    """
    df = results[results["protocol"] == protocol].set_index("model")
    df = df.reindex([m for m in MODEL_ORDER if m in df.index])

    has_ci = "recall@1_lo" in df.columns
    header = "| Modelo | Recall@1 | IC 95% | Recall@10 | NDCG@10 | Coverage@10 |"
    sep = "|---|---|---|---|---|---|"
    if not has_ci:
        header = "| Modelo | Recall@1 | Recall@10 | NDCG@10 | Coverage@10 |"
        sep = "|---|---|---|---|---|"

    # Sem LaTeX no Markdown: os nomes de exibicao carregam \textbf e \quad.
    plain = {
        "two_tower": "**Two-Tower (proposto)**",
        "two_tower_no_context": "&nbsp;&nbsp;ablação: sem contexto",
        "two_tower_no_content": "&nbsp;&nbsp;ablação: sem conteúdo",
        "oracle": "_Oracle (teto de Bayes)_",
    }

    lines = [header, sep]
    for model, row in df.iterrows():
        name = plain.get(model, DISPLAY_NAMES.get(model, model))
        cells = [name, f"{row['recall@1']:.4f}"]
        if has_ci:
            cells.append(f"[{row['recall@1_lo']:.4f}, {row['recall@1_hi']:.4f}]")
        cells += [f"{row['recall@10']:.4f}", f"{row['ndcg@10']:.4f}", f"{row['coverage@10']:.4f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_readme_table(
    table_md: str,
    readme: Path,
    open_marker: str = "<!-- TABELA-RESULTADOS -->",
    close_marker: str = "<!-- /TABELA-RESULTADOS -->",
) -> Path:
    """Substitui o bloco da tabela no README, entre os dois marcadores.

    Delimitador FECHADO, e nao "do marcador ate a proxima linha em branco": com o
    delimitador aberto, a primeira execucao inseria a tabela e a segunda inseria outra
    antes dela, porque a linha em branco logo apos o marcador ja encerrava o bloco. Uma
    tabela duplicada no README nao quebra nada -- e por isso que passaria despercebida.
    """
    text = readme.read_text(encoding="utf-8")
    start = text.index(open_marker) + len(open_marker)
    end = text.index(close_marker, start)
    return _write(readme, text[:start] + "\n\n" + table_md + "\n\n" + text[end:])


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path
