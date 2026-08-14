"""Metricas de ranqueamento, testadas contra exemplos calculados a mao (test_metrics.py).

`ranked` e (n_queries, K) com indices de item por score decrescente e `relevant` e uma
lista de conjuntos, um por query. Toda metrica devolve o vetor por query, para o chamador
poder fazer bootstrap sobre usuarios.
"""

from __future__ import annotations

import numpy as np


def _hits(ranked: np.ndarray, relevant: list[set]) -> np.ndarray:
    """(n_queries, K) booleano: a posicao k contem um item relevante?"""
    return np.array(
        [[item in rel for item in row] for row, rel in zip(ranked, relevant, strict=True)],
        dtype=bool,
    )


def recall_at_k(ranked: np.ndarray, relevant: list[set], k: int) -> np.ndarray:
    """Fracao dos itens relevantes recuperada no top-k.

    Com um unico item relevante (o caso usual em leave-one-out) coincide com HitRate@k.
    """
    hits = _hits(ranked[:, :k], relevant)
    n_rel = np.array([len(r) for r in relevant], dtype=float)
    out = np.zeros(len(relevant))
    nz = n_rel > 0
    out[nz] = hits.sum(axis=1)[nz] / n_rel[nz]
    return out


def hit_rate_at_k(ranked: np.ndarray, relevant: list[set], k: int) -> np.ndarray:
    return _hits(ranked[:, :k], relevant).any(axis=1).astype(float)


def ndcg_at_k(ranked: np.ndarray, relevant: list[set], k: int) -> np.ndarray:
    """NDCG binario com desconto logaritmico.

    IDCG usa min(|relevantes|, k) -- sem esse teto, uma query com mais itens relevantes
    que k seria punida por algo que nenhum ranqueador poderia evitar.
    """
    hits = _hits(ranked[:, :k], relevant)
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discount).sum(axis=1)

    n_rel = np.array([min(len(r), k) for r in relevant])
    idcg = np.array([discount[:n].sum() if n > 0 else 0.0 for n in n_rel])

    out = np.zeros(len(relevant))
    nz = idcg > 0
    out[nz] = dcg[nz] / idcg[nz]
    return out


def average_precision_at_k(ranked: np.ndarray, relevant: list[set], k: int) -> np.ndarray:
    """AP@k. A media sobre queries e o MAP@k."""
    hits = _hits(ranked[:, :k], relevant)
    positions = np.arange(1, k + 1)
    cum_hits = np.cumsum(hits, axis=1)
    precision_at_i = cum_hits / positions

    out = np.zeros(len(relevant))
    for q, rel in enumerate(relevant):
        denom = min(len(rel), k)
        if denom > 0:
            out[q] = (precision_at_i[q] * hits[q]).sum() / denom
    return out


def mrr_at_k(ranked: np.ndarray, relevant: list[set], k: int) -> np.ndarray:
    """Reciproco da posicao do primeiro acerto; 0 se nao houver acerto no top-k."""
    hits = _hits(ranked[:, :k], relevant)
    out = np.zeros(len(relevant))
    any_hit = hits.any(axis=1)
    out[any_hit] = 1.0 / (hits[any_hit].argmax(axis=1) + 1)
    return out


def coverage_at_k(ranked: np.ndarray, n_items: int, k: int) -> float:
    """Fracao do catalogo que aparece em alguma recomendacao.

    Metrica agregada, nao por query. Existe porque Recall sozinho nao distingue um modelo
    que personaliza de um que recomenda os mesmos 10 itens populares para todo mundo --
    os dois podem ter Recall parecido, e so um deles e util num produto.
    """
    return len(np.unique(ranked[:, :k])) / n_items


def novelty_at_k(ranked: np.ndarray, popularity: np.ndarray, k: int) -> np.ndarray:
    """Auto-informacao media dos itens recomendados: -log2(p(item)).

    Alto = recomenda cauda longa; baixo = colapso em popularidade. Complementa Coverage.
    """
    p = np.clip(popularity, 1e-12, None)
    return (-np.log2(p)[ranked[:, :k]]).mean(axis=1)


# Metricas por query, no formato consumido por `evaluate`.
PER_QUERY_METRICS = {
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
    "map": average_precision_at_k,
    "mrr": mrr_at_k,
    "hit_rate": hit_rate_at_k,
}


def evaluate(
    ranked: np.ndarray,
    relevant: list[set],
    ks: tuple[int, ...] = (1, 5, 10, 20),
    n_items: int | None = None,
    popularity: np.ndarray | None = None,
) -> dict[str, float]:
    """Todas as metricas para todos os K. Devolve o dicionario plano do relatorio."""
    out: dict[str, float] = {}
    max_k = ranked.shape[1]

    for k in ks:
        if k > max_k:
            continue
        for name, fn in PER_QUERY_METRICS.items():
            out[f"{name}@{k}"] = float(fn(ranked, relevant, k).mean())
        if n_items:
            out[f"coverage@{k}"] = coverage_at_k(ranked, n_items, k)
        if popularity is not None:
            out[f"novelty@{k}"] = float(novelty_at_k(ranked, popularity, k).mean())
    return out


def bootstrap_ci(
    ranked: np.ndarray,
    relevant: list[set],
    metric: str,
    k: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(media, limite inferior, limite superior) por bootstrap SOBRE QUERIES.

    Sem intervalo de confianca, "0.52 vs 0.50" nao significa nada -- e exatamente esse
    tipo de comparacao que decide qual modelo o relatorio recomenda.
    """
    per_query = PER_QUERY_METRICS[metric](ranked, relevant, k)
    rng = np.random.default_rng(seed)
    n = len(per_query)

    idx = rng.integers(0, n, size=(n_boot, n))
    means = per_query[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(per_query.mean()), float(lo), float(hi)
