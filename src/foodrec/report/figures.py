"""Figuras do relatorio.

Mesma regra das tabelas: geradas a partir dos artefatos de avaliacao, nunca montadas a
mao. Saida em PDF (vetorial) porque o relatorio e LaTeX -- PNG em figura de artigo fica
serrilhado na impressao.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")   # sem display: o pipeline roda headless
import matplotlib.pyplot as plt  # noqa: E402

from foodrec.models import baselines_only
from foodrec.paths import PAPER_FIGURES  # noqa: E402

plt.rcParams.update(
    {
        "figure.figsize": (6.5, 4.0),
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    }
)

# Paleta consistente entre todas as figuras: cada modelo tem sempre a mesma cor, e o
# oracle e sempre tracejado e cinza -- ele delimita, nao compete.
COLORS = {
    "random": "#9e9e9e",
    "most_popular": "#4c72b0",
    "context_popularity": "#55a868",
    "restaurant_popularity": "#c44e52",
    "item_knn": "#8172b2",
    "two_tower": "#111111",
    "two_tower_no_context": "#937860",
    "two_tower_no_content": "#da8bc3",
    "oracle": "#666666",
}

DISPLAY = {
    "random": "Aleatório",
    "most_popular": "Popularidade global",
    "context_popularity": "Popularidade por contexto",
    "restaurant_popularity": "Popularidade no restaurante",
    "item_knn": "Item-kNN",
    "two_tower": "Two-Tower (proposto)",
    "two_tower_no_context": "sem contexto",
    "two_tower_no_content": "sem conteúdo",
    "oracle": "Oracle (teto)",
}


def _style(model: str) -> dict:
    return {
        "color": COLORS.get(model, "#333333"),
        "linestyle": "--" if model == "oracle" else "-",
        "linewidth": 2.2 if model == "two_tower" else 1.4,
        "marker": "o",
        "markersize": 3.5,
        "label": DISPLAY.get(model, model),
    }


def generator_ablation(
    results_by_version: dict[str, pd.DataFrame],
    protocol: str = "intra_restaurante",
    metric: str = "recall@1",
    out: Path | None = None,
) -> Path:
    """Ablacao do gerador: desempenho ao longo de V1 -> V2 -> V3.

    Deve mostrar o ganho do Two-Tower sobre as baselines crescendo conforme o gerador
    deixa de ser trivial, e o gap para o oracle se abrindo. Curvas paralelas significam
    que os mecanismos adicionados nao criaram estrutura aprendivel.
    """
    versions = list(results_by_version)
    fig, ax = plt.subplots()

    models = set()
    for df in results_by_version.values():
        models |= set(df[df.protocol == protocol]["model"])

    for model in [m for m in DISPLAY if m in models]:
        ys = []
        for v in versions:
            sub = results_by_version[v]
            row = sub[(sub.protocol == protocol) & (sub.model == model)]
            ys.append(row[metric].iloc[0] if len(row) else float("nan"))
        ax.plot(versions, ys, **_style(model))

    ax.set_xlabel("Complexidade do gerador sintético")
    ax.set_ylabel(metric)
    ax.set_title(f"Ablação do gerador — protocolo {protocol.replace('_', ' ')}")
    ax.legend(fontsize=7, ncol=2, loc="best")

    out = out or PAPER_FIGURES / "generator_ablation.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def density_sweep(
    results_by_dataset: dict[str, pd.DataFrame],
    orders_per_user: dict[str, int],
    protocol: str = "intra_restaurante",
    metric: str = "recall@1",
    out: Path | None = None,
) -> Path:
    """Varredura de densidade: dois paineis com leituras complementares.

    A esquerda, os niveis absolutos: baseline, modelo e teto. A direita, a distancia
    absoluta do modelo ate a melhor baseline, que responde a pergunta do experimento --
    mais dados por usuario aproximam o modelo da baseline ou afastam? A fracao da margem
    degenera quando a baseline alcanca o oracle; a diferenca absoluta nao.
    """
    rows = []
    for dataset, df in results_by_dataset.items():
        sub = df[df["protocol"] == protocol].set_index("model")[metric]
        baselines = sub[baselines_only(sub.index)]
        best_base, tt = baselines.max(), sub.get("two_tower", float("nan"))
        oracle = sub.get("oracle", float("nan"))
        rows.append(
            {
                "pedidos": orders_per_user.get(dataset, float("nan")),
                "baseline": best_base,
                "two_tower": tt,
                "oracle": oracle,
                "distancia": tt - best_base,
            }
        )
    d = pd.DataFrame(rows).sort_values("pedidos")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6))

    for col, model in [("baseline", "most_popular"), ("two_tower", "two_tower"),
                       ("oracle", "oracle")]:
        style = _style(model)
        style["label"] = {"baseline": "Melhor baseline", "two_tower": "Two-Tower",
                          "oracle": "Oracle (teto)"}[col]
        ax1.plot(d["pedidos"], d[col], **style)
    ax1.set_xlabel("Pedidos por usuário (média)")
    ax1.set_ylabel(metric)
    ax1.set_title("Níveis absolutos")
    ax1.legend(fontsize=7)

    ax2.axhline(0, color="#999999", linewidth=0.8)
    ax2.plot(d["pedidos"], d["distancia"], color=COLORS["two_tower"], marker="o",
             markersize=4, linewidth=2.2)
    ax2.set_xlabel("Pedidos por usuário (média)")
    ax2.set_ylabel(f"{metric}: Two-Tower $-$ melhor baseline")
    ax2.set_title("Distância para a melhor baseline")

    out = out or PAPER_FIGURES / "density_sweep.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def coldstart_curve(
    df: pd.DataFrame,
    metric: str = "recall@10",
    out: Path | None = None,
) -> Path:
    """Recall por tamanho de historico. A fatia mais a esquerda e o dia 1 do cliente."""
    fig, ax = plt.subplots()
    # Ordena pelo limite inferior numerico da faixa: os rotulos sao strings e "10-19"
    # precede "5-9" em ordem alfabetica.
    if "history_min" in df.columns:
        order = df.drop_duplicates("history_size").sort_values("history_min")["history_size"].tolist()
    else:
        order = df["history_size"].drop_duplicates().tolist()

    for model in [m for m in DISPLAY if m in set(df["model"])]:
        sub = df[df.model == model].set_index("history_size").reindex(order)
        ax.plot(range(len(order)), sub[metric].to_numpy(), **_style(model))

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlabel("Interações do usuário no treino")
    ax.set_ylabel(metric)
    ax.set_title("Cold-start de usuário")
    ax.legend(fontsize=7, ncol=2)

    out = out or PAPER_FIGURES / "coldstart_users.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def popularity_distribution(interactions: pd.DataFrame, out: Path | None = None) -> Path:
    """Distribuicao de popularidade em log-log + curva de Lorenz.

    Justifica no artigo a calibracao de `appeal_scale`: mostra que a concentracao gerada
    esta na faixa de datasets reais, e nao uniforme (baseline de popularidade fraca demais)
    nem degenerada (tarefa trivialmente resoluvel por popularidade).
    """
    import numpy as np

    counts = interactions["item_id"].value_counts().to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))

    ax1.loglog(np.arange(1, len(counts) + 1), counts, marker=".", linestyle="none", markersize=3)
    ax1.set_xlabel("Posto do item")
    ax1.set_ylabel("Interações")
    ax1.set_title("Distribuição de popularidade")

    x = np.sort(counts)
    lorenz = np.concatenate([[0], np.cumsum(x) / x.sum()])
    frac = np.linspace(0, 1, len(lorenz))
    ax2.plot(frac, lorenz, linewidth=1.8)
    ax2.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1)
    gini = float((2 * np.arange(1, len(x) + 1) - len(x) - 1).dot(x) / (len(x) * x.sum()))
    ax2.set_xlabel("Fração acumulada de itens")
    ax2.set_ylabel("Fração acumulada de interações")
    ax2.set_title(f"Curva de Lorenz (Gini = {gini:.3f})")

    out = out or PAPER_FIGURES / "popularity.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def context_effect(interactions: pd.DataFrame, items: pd.DataFrame, out: Path | None = None) -> Path:
    """Evidencia visual de que os efeitos de contexto estao nos dados.

    Sem esta figura, a afirmacao "o dataset tem efeitos contextuais" fica sem lastro. Com
    ela, o leitor ve a regra-assinatura (alcoolicos em noite quente de fim de semana)
    materializada nas frequencias observadas.
    """
    alcoholic = set(items.loc[items.get("attr_alcoolico", False), "item_id"])
    df = interactions.assign(is_alc=interactions["item_id"].isin(alcoholic))

    pivot = df.pivot_table(
        index="hour_bucket", columns="temp_bucket", values="is_alc", aggfunc="mean", observed=False
    )
    order = [h for h in ("cafe", "almoco", "tarde", "jantar", "madrugada") if h in pivot.index]
    cols = [c for c in ("frio", "ameno", "quente") if c in pivot.columns]
    pivot = pivot.loc[order, cols]

    fig, ax = plt.subplots(figsize=(5, 3.4))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Faixa de temperatura")
    ax.set_ylabel("Faixa horária")
    ax.set_title("Fração de itens alcoólicos por contexto")
    ax.grid(False)
    fig.colorbar(im, ax=ax)

    out = out or PAPER_FIGURES / "context_effect.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
