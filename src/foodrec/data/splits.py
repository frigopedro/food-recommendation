"""Splits temporais e construcao de historico causal.

O corte e por data, nunca aleatorio: um split embaralhado treinaria com pedidos de
dezembro e testaria em agosto, deixando o modelo ver o futuro. E o historico de uma query
so contem interacoes anteriores ao timestamp dela -- agregar o historico do usuario
inteiro uma vez e reusar vaza sem quebrar nada.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

CONTEXT_COLUMNS = ["hour_bucket", "temp_bucket", "is_weekend", "is_raining", "dow"]


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_cutoff: pd.Timestamp
    test_cutoff: pd.Timestamp

    def describe(self) -> str:
        return (
            f"treino {len(self.train):>7,} ate {self.val_cutoff:%Y-%m-%d} | "
            f"val {len(self.val):>6,} | teste {len(self.test):>6,} "
            f"a partir de {self.test_cutoff:%Y-%m-%d}"
        )


def temporal_split(
    interactions: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    time_col: str = "ts",
) -> TemporalSplit:
    """Corte por quantil de tempo. As fracoes sao de INTERACOES, nao de dias.

    Cortar por quantil de interacoes (e nao dividir o calendario em partes iguais) mantem
    os tres conjuntos com massa comparavel mesmo quando o volume cresce ao longo do
    periodo, que e o normal em uma plataforma em adocao.
    """
    ordered = interactions.sort_values(time_col).reset_index(drop=True)
    val_cutoff = ordered[time_col].quantile(1 - val_frac - test_frac)
    test_cutoff = ordered[time_col].quantile(1 - test_frac)

    return TemporalSplit(
        train=ordered[ordered[time_col] < val_cutoff].copy(),
        val=ordered[(ordered[time_col] >= val_cutoff) & (ordered[time_col] < test_cutoff)].copy(),
        test=ordered[ordered[time_col] >= test_cutoff].copy(),
        val_cutoff=val_cutoff,
        test_cutoff=test_cutoff,
    )


def build_history(
    interactions: pd.DataFrame,
    max_len: int = 20,
    item_col: str = "item_id",
) -> pd.Series:
    """Historico causal por linha: os `max_len` itens consumidos ANTES daquela linha.

    Devolve uma Series de listas alinhada ao indice de `interactions`.
    """
    out = pd.Series([[] for _ in range(len(interactions))], index=interactions.index, dtype=object)
    ordered = interactions.sort_values(["user_id", "ts"])

    for _, group in ordered.groupby("user_id", sort=False):
        items = group[item_col].tolist()
        idx = group.index
        for i, row_idx in enumerate(idx):
            # `i` exclusivo: a propria interacao nunca entra no seu historico.
            out.at[row_idx] = items[max(0, i - max_len) : i]
    return out


def attach_history(
    split: TemporalSplit,
    max_len: int = 20,
) -> TemporalSplit:
    """Anexa historico a cada conjunto.

    O historico de val/teste e construido sobre o dataset completo, nao sobre o proprio
    conjunto. Nao e vazamento: em producao, ao recomendar em janeiro o sistema conhece os
    pedidos de dezembro. O que `build_history` proibe e usar interacoes posteriores ao
    timestamp da query.
    """
    full = pd.concat([split.train, split.val, split.test]).sort_values("ts")
    history = build_history(full, max_len=max_len)

    out = {}
    for name in ("train", "val", "test"):
        part = getattr(split, name).copy()
        part["history"] = history.reindex(part.index)
        out[name] = part

    return TemporalSplit(
        train=out["train"],
        val=out["val"],
        test=out["test"],
        val_cutoff=split.val_cutoff,
        test_cutoff=split.test_cutoff,
    )


def to_order_queries(interactions: pd.DataFrame) -> pd.DataFrame:
    """Agrega interacoes em queries no nivel do pedido.

    Uma query e "usuario U, no restaurante R, no contexto C" e os relevantes sao todos os
    itens do pedido, porque a recomendacao acontece quando o cliente abre o cardapio.
    Avaliar por interacao pediria o 2o item da cesta sem dar o 1o.
    """
    agg = {
        "user_id": "first",
        "restaurant_id": "first",
        "ts": "first",
        "item_id": list,
        **{c: "first" for c in CONTEXT_COLUMNS},
    }
    if "history" in interactions.columns:
        agg["history"] = "first"

    queries = interactions.groupby("order_id", sort=False).agg(agg).reset_index()
    return queries.rename(columns={"item_id": "target_items"}).sort_values("ts").reset_index(drop=True)
