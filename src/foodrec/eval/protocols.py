"""Protocolos de ranqueamento.

No protocolo global os candidatos sao o catalogo inteiro, que e o que a literatura
reporta. No intra-restaurante sao o cardapio do restaurante da query, que e o cenario
real do Comies e onde a popularidade e uma baseline forte, com dezenas de candidatos em
vez de milhares.

O ranqueamento e sempre sobre o catalogo completo, nunca sobre negativos amostrados:
metricas amostradas sao enviesadas e podem inverter a ordem entre modelos
(Krichene & Rendle, KDD 2020).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from foodrec.eval.metrics import bootstrap_ci, evaluate


class Scorer(Protocol):
    """Contrato minimo de qualquer modelo avaliavel -- baselines, oracle ou Two-Tower.

    Devolve (n_queries, n_items) de scores. Itens invalidos para uma query recebem -inf,
    responsabilidade do protocolo, nao do modelo.
    """

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray: ...


def _mask_to_restaurant(
    scores: np.ndarray,
    queries: pd.DataFrame,
    item_restaurant: np.ndarray,
    restaurant_codes: dict[str, int],
) -> np.ndarray:
    """Zera (para -inf) todo item que nao pertence ao restaurante da query."""
    q_rest = queries["restaurant_id"].map(restaurant_codes).to_numpy()
    allowed = item_restaurant[None, :] == q_rest[:, None]
    return np.where(allowed, scores, -np.inf)


def rank_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Top-k indices por linha, ordenados por score decrescente.

    argpartition antes do argsort: com dezenas de milhares de itens, ordenar tudo para
    ficar com 20 desperdicia a maior parte do trabalho.
    """
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]


def run_protocol(
    scorer: Scorer,
    queries: pd.DataFrame,
    item_index: dict[str, int],
    n_items: int,
    *,
    within_restaurant: bool = False,
    item_restaurant: np.ndarray | None = None,
    restaurant_codes: dict[str, int] | None = None,
    ks: tuple[int, ...] = (1, 5, 10, 20),
    popularity: np.ndarray | None = None,
    exclude_seen: bool = False,
    seen_by_user: dict[str, set[int]] | None = None,
    n_bootstrap: int = 0,
) -> dict[str, float]:
    """Avalia um scorer sob um protocolo. Devolve o dicionario plano de metricas.

    `exclude_seen` remove itens ja consumidos e fica desligado por padrao: em comida,
    repetir o prato favorito e normal, e excluir vistos destruiria o sinal mais forte do
    dominio. `n_bootstrap > 0` acrescenta o IC de 95% de recall@1 por reamostragem das
    queries, calculado aqui porque o ranking ja esta em maos.
    """
    scores = scorer.score_all(queries, n_items)

    if within_restaurant:
        if item_restaurant is None or restaurant_codes is None:
            raise ValueError("protocolo intra-restaurante exige item_restaurant e restaurant_codes")
        scores = _mask_to_restaurant(scores, queries, item_restaurant, restaurant_codes)

    if exclude_seen and seen_by_user:
        for q, uid in enumerate(queries["user_id"].to_numpy()):
            seen = seen_by_user.get(uid)
            if seen:
                scores[q, list(seen)] = -np.inf

    max_k = max(ks)
    ranked = rank_top_k(scores, max_k)
    relevant = [{item_index[i] for i in targets if i in item_index} for targets in queries["target_items"]]

    out = evaluate(ranked, relevant, ks=ks, n_items=n_items, popularity=popularity)

    if n_bootstrap > 0:
        _, lo, hi = bootstrap_ci(ranked, relevant, "recall", 1, n_boot=n_bootstrap)
        out["recall@1_lo"], out["recall@1_hi"] = lo, hi

    return out
