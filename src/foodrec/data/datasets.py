"""Codificacao de features e montagem de lotes.

Concentra a conversao de DataFrame para tensor num lugar so, para treino e avaliacao nao
construirem indices diferentes. O indice 0 e reservado para padding em todas as tabelas
de embedding, o que faz o historico com padding funcionar sem mascara extra e permite
representar um usuario desconhecido.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from foodrec.synth.context import HOUR_BUCKETS, TEMP_BUCKETS
from foodrec.synth.taste import CATEGORIES

DOW_NAMES = ("seg", "ter", "qua", "qui", "sex", "sab", "dom")

# Contexto codificado: horario (5) + temperatura (3) + dia da semana (7) + 2 binarios.
N_CONTEXT_FEATURES = len(HOUR_BUCKETS) + len(TEMP_BUCKETS) + len(DOW_NAMES) + 2
N_NUMERIC_FEATURES = 4      # log ticket medio, log n_pedidos, log dias desde o ultimo, tem_historico


@dataclass
class FeatureStore:
    """Todos os indices e tensores de item, construidos uma unica vez."""

    item_index: dict[str, int]          # item_id -> codigo em 1..n_items
    user_index: dict[str, int]
    restaurant_index: dict[str, int]

    item_ids: torch.Tensor              # (n_items+1,)
    item_restaurant: torch.Tensor
    item_category: torch.Tensor
    item_dense: torch.Tensor
    item_text: torch.Tensor | None

    item_restaurant_np: np.ndarray      # para o mascaramento intra-restaurante
    user_stats: pd.DataFrame
    item_counts: np.ndarray

    @property
    def n_items(self) -> int:
        return len(self.item_index)

    @property
    def n_users(self) -> int:
        return len(self.user_index)

    @property
    def n_restaurants(self) -> int:
        return len(self.restaurant_index)

    @property
    def text_dim(self) -> int:
        return 0 if self.item_text is None else self.item_text.shape[1]

    def all_items_batch(self, device: torch.device) -> dict:
        """Lote com o catalogo inteiro, para pre-computar os embeddings de item."""
        return {
            "item_id": self.item_ids.to(device),
            "restaurant_id": self.item_restaurant.to(device),
            "category": self.item_category.to(device),
            "dense": self.item_dense.to(device),
            "text": None if self.item_text is None else self.item_text.to(device),
        }


def build_feature_store(
    items: pd.DataFrame,
    train: pd.DataFrame,
    text_embeddings: np.ndarray | None = None,
) -> FeatureStore:
    """Constroi indices e tensores.

    `user_stats` sai APENAS do conjunto de treino: ticket medio e contagem de pedidos
    calculados sobre o dataset inteiro vazariam o futuro para dentro das features da query.
    """
    items = items.reset_index(drop=True)

    item_index = {iid: i + 1 for i, iid in enumerate(items["item_id"])}
    restaurant_index = {rid: i + 1 for i, rid in enumerate(sorted(items["restaurant_id"].unique()))}
    user_index = {uid: i + 1 for i, uid in enumerate(sorted(train["user_id"].unique()))}
    category_index = {c: i + 1 for i, c in enumerate(CATEGORIES)}

    n = len(items)
    # Linha 0 = padding em todos os tensores de item.
    item_ids = torch.arange(n + 1, dtype=torch.long)

    rest_codes = np.zeros(n + 1, dtype=np.int64)
    rest_codes[1:] = items["restaurant_id"].map(restaurant_index).to_numpy()

    cat_codes = np.zeros(n + 1, dtype=np.int64)
    cat_codes[1:] = items["category"].map(category_index).fillna(0).to_numpy()

    attr_cols = sorted(c for c in items.columns if c.startswith("attr_"))
    dense_cols = ["price_z", "price_rank", "log_price"]
    dense = np.zeros((n + 1, len(dense_cols) + len(attr_cols)), dtype=np.float32)
    dense[1:, : len(dense_cols)] = items[dense_cols].to_numpy(dtype=np.float32)
    dense[1:, len(dense_cols) :] = items[attr_cols].to_numpy(dtype=np.float32)
    dense[1:, 0] = np.clip(dense[1:, 0], -3, 3)

    text = None
    if text_embeddings is not None:
        text = np.zeros((n + 1, text_embeddings.shape[1]), dtype=np.float32)
        text[1:] = text_embeddings

    # Estatisticas do usuario, so do treino.
    stats = train.groupby("user_id").agg(
        ticket=("price", "mean"), n_orders=("order_id", "nunique"), last_ts=("ts", "max")
    )

    counts = np.zeros(n + 1, dtype=np.float64)
    for iid, c in train["item_id"].value_counts().items():
        if iid in item_index:
            counts[item_index[iid]] = c

    return FeatureStore(
        item_index=item_index,
        user_index=user_index,
        restaurant_index=restaurant_index,
        item_ids=item_ids,
        item_restaurant=torch.from_numpy(rest_codes),
        item_category=torch.from_numpy(cat_codes),
        item_dense=torch.from_numpy(dense),
        item_text=None if text is None else torch.from_numpy(text),
        item_restaurant_np=rest_codes,
        user_stats=stats,
        item_counts=counts,
    )


def encode_context(df: pd.DataFrame) -> np.ndarray:
    """(n_rows, N_CONTEXT_FEATURES) one-hot + binarios."""
    n = len(df)
    out = np.zeros((n, N_CONTEXT_FEATURES), dtype=np.float32)
    off = 0

    for j, h in enumerate(HOUR_BUCKETS):
        out[:, off + j] = (df["hour_bucket"].to_numpy() == h)
    off += len(HOUR_BUCKETS)

    for j, t in enumerate(TEMP_BUCKETS):
        out[:, off + j] = (df["temp_bucket"].to_numpy() == t)
    off += len(TEMP_BUCKETS)

    for j, d in enumerate(DOW_NAMES):
        out[:, off + j] = (df["dow"].to_numpy() == d)
    off += len(DOW_NAMES)

    out[:, off] = df["is_weekend"].to_numpy().astype(np.float32)
    out[:, off + 1] = df["is_raining"].to_numpy().astype(np.float32)
    return out


def encode_numeric(df: pd.DataFrame, store: FeatureStore) -> np.ndarray:
    """Features numericas do usuario, em log para domar a cauda longa."""
    stats = store.user_stats
    uids = df["user_id"].to_numpy()

    ticket = pd.Series(uids).map(stats["ticket"]).fillna(0.0).to_numpy(dtype=np.float32)
    n_orders = pd.Series(uids).map(stats["n_orders"]).fillna(0.0).to_numpy(dtype=np.float32)
    last = pd.Series(uids).map(stats["last_ts"])
    days = (df["ts"].reset_index(drop=True) - last.reset_index(drop=True)).dt.total_seconds() / 86400.0
    days = days.fillna(-1.0).clip(lower=-1.0).to_numpy(dtype=np.float32)

    return np.stack(
        [
            np.log1p(ticket),
            np.log1p(n_orders),
            np.log1p(np.clip(days, 0, None)),
            (n_orders > 0).astype(np.float32),   # flag explicito de usuario conhecido
        ],
        axis=1,
    )


def encode_history(df: pd.DataFrame, store: FeatureStore, max_len: int) -> np.ndarray:
    """(n_rows, max_len) de codigos de item, alinhado a DIREITA com padding 0.

    Alinhado a direita porque as interacoes mais recentes sao as mais informativas e
    ficam sempre nas mesmas posicoes finais, o que ajuda o pooling.
    """
    out = np.zeros((len(df), max_len), dtype=np.int64)
    for i, hist in enumerate(df["history"]):
        codes = [store.item_index[h] for h in hist[-max_len:] if h in store.item_index]
        if codes:
            out[i, -len(codes) :] = codes
    return out


def encode_queries(df: pd.DataFrame, store: FeatureStore, max_len: int = 20) -> dict[str, np.ndarray]:
    """Todas as features de query de uma vez."""
    return {
        "user_id": df["user_id"].map(store.user_index).fillna(0).to_numpy(dtype=np.int64),
        # O restaurante e conhecido no momento do pedido: o cliente escaneou o QR da mesa.
        "query_restaurant": df["restaurant_id"].map(store.restaurant_index).fillna(0).to_numpy(dtype=np.int64),
        "history": encode_history(df, store, max_len),
        "context": encode_context(df),
        "numeric": encode_numeric(df, store),
    }


def to_torch(arrays: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    # `DataFrame.to_numpy()` pode devolver uma view somente leitura, sobre a qual o torch
    # avisa e o tensor fica com escrita indefinida.
    return {
        k: torch.from_numpy(np.require(v, requirements=["W", "C"])).to(device)
        for k, v in arrays.items()
    }
