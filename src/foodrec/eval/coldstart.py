"""Experimentos de cold-start, um para cada tipo de entidade nova na plataforma.

Usuario frio fatia as queries de teste pelo tamanho do historico. Item frio remove itens
do treino e testa se a torre de conteudo consegue recupera-los -- a ablacao `no_content`
deve colapsar ai. Restaurante frio remove todos os itens de alguns restaurantes, que e o
onboarding literal de um cliente novo.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from foodrec.eval.metrics import evaluate
from foodrec.eval.protocols import rank_top_k

log = logging.getLogger(__name__)


def user_coldstart_curve(
    scorers: dict[str, object],
    test_queries: pd.DataFrame,
    train: pd.DataFrame,
    item_index: dict[str, int],
    n_items: int,
    bins: tuple[int, ...] = (0, 1, 3, 5, 10, 20),
    ks: tuple[int, ...] = (1, 5, 10),
    **protocol_kwargs,
) -> pd.DataFrame:
    """Metricas por fatia de tamanho de historico do usuario."""
    counts = train.groupby("user_id").size()
    n_hist = test_queries["user_id"].map(counts).fillna(0).astype(int)

    edges = list(bins) + [np.inf]
    labels = [
        f"{lo}+" if np.isinf(hi) else (f"{lo}" if hi == lo + 1 else f"{lo}-{int(hi) - 1}")
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    slices = pd.cut(n_hist, bins=edges, right=False, labels=labels)

    rows = []
    for name, scorer in scorers.items():
        scores = _apply_mask(scorer.score_all(test_queries, n_items), test_queries, protocol_kwargs)
        ranked = rank_top_k(scores, max(ks))
        relevant = [
            {item_index[i] for i in t if i in item_index} for t in test_queries["target_items"]
        ]

        for lo, label in zip(edges[:-1], labels, strict=True):
            mask = (slices == label).to_numpy()
            if mask.sum() < 30:      # fatia pequena demais para uma media confiavel
                continue
            metrics = evaluate(
                ranked[mask], [r for r, m in zip(relevant, mask, strict=True) if m], ks=ks
            )
            rows.append(
                {
                    "model": name,
                    "history_size": label,
                    # Limite inferior em numero: o CSV perde a ordem do Categorical e a
                    # tabela sairia ordenada como 10-19, 20+, 5-9.
                    "history_min": int(lo),
                    "n_queries": int(mask.sum()),
                    **metrics,
                }
            )

    return pd.DataFrame(rows)


def make_item_coldstart_split(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    cold_fraction: float = 0.15,
    seed: int = 0,
    by_restaurant: bool = False,
) -> tuple[pd.DataFrame, set[str], pd.DataFrame]:
    """Remove itens (ou restaurantes inteiros) do treino.

    Devolve `(treino_sem_frios, ids_frios, queries_de_teste_frias)`.

    Manter os itens frios no CATALOGO e essencial: eles precisam existir como candidatos
    de recuperacao, so nao podem ter aparecido no treino. E exatamente a situacao de um
    prato recem-cadastrado no Comies -- existe no cardapio, nunca foi pedido.
    """
    rng = np.random.default_rng(seed)

    if by_restaurant:
        restaurants = items["restaurant_id"].unique()
        n_cold = max(1, int(round(cold_fraction * len(restaurants))))
        cold_rest = set(rng.choice(restaurants, size=n_cold, replace=False))
        cold_items = set(items.loc[items["restaurant_id"].isin(cold_rest), "item_id"])
    else:
        all_items = items["item_id"].to_numpy()
        n_cold = max(1, int(round(cold_fraction * len(all_items))))
        cold_items = set(rng.choice(all_items, size=n_cold, replace=False))

    is_cold = interactions["item_id"].isin(cold_items)
    return interactions[~is_cold].copy(), cold_items, interactions[is_cold].copy()


def evaluate_cold_items(
    scorers: dict[str, object],
    cold_queries: pd.DataFrame,
    item_index: dict[str, int],
    n_items: int,
    ks: tuple[int, ...] = (1, 5, 10, 20),
    **protocol_kwargs,
) -> pd.DataFrame:
    """Metricas restritas a queries cujo alvo e um item nunca visto no treino."""
    rows = []
    relevant = [{item_index[i] for i in t if i in item_index} for t in cold_queries["target_items"]]

    for name, scorer in scorers.items():
        scores = _apply_mask(scorer.score_all(cold_queries, n_items), cold_queries, protocol_kwargs)
        ranked = rank_top_k(scores, max(ks))
        rows.append({"model": name, "n_queries": len(cold_queries), **evaluate(ranked, relevant, ks=ks)})

    return pd.DataFrame(rows)


def _apply_mask(scores: np.ndarray, queries: pd.DataFrame, kwargs: dict) -> np.ndarray:
    if not kwargs.get("within_restaurant"):
        return scores
    item_rest = kwargs["item_restaurant"]
    codes = kwargs["restaurant_codes"]
    q_rest = queries["restaurant_id"].map(codes).fillna(-1).to_numpy()
    return np.where(item_rest[None, :] == q_rest[:, None], scores, -np.inf)
