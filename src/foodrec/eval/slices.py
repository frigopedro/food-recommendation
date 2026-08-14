"""Avaliacao por fatia de contexto.

As regras do gerador sao conjuntivas, entao disparam em poucas interacoes e o efeito
agregado sobre a media global fica pequeno mesmo quando o efeito condicional e grande.
Fatiar por disparo de regra separa "o contexto melhora o Recall medio?" de "o modelo
aproveita o contexto quando ele importa?", que e a pergunta de pesquisa.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foodrec.eval.metrics import evaluate
from foodrec.eval.protocols import rank_top_k
from foodrec.synth.context import CONTEXT_RULES, Context


def rule_fires_mask(queries: pd.DataFrame, rules=CONTEXT_RULES) -> pd.Series:
    """Quais queries acontecem num contexto em que alguma regra dispara.

    O disparo depende so do contexto, nao do item, entao e computavel a partir da query.
    """
    contexts = [
        Context(h, t, bool(w), bool(r))
        for h, t, w, r in zip(
            queries["hour_bucket"], queries["temp_bucket"],
            queries["is_weekend"], queries["is_raining"], strict=True,
        )
    ]
    return pd.Series([any(rule.fires(c) for rule in rules) for c in contexts], index=queries.index)


def evaluate_by_slice(
    scorers: dict[str, object],
    queries: pd.DataFrame,
    slices: dict[str, pd.Series],
    item_index: dict[str, int],
    n_items: int,
    ks: tuple[int, ...] = (1, 5, 10),
    min_queries: int = 100,
    **protocol_kwargs,
) -> pd.DataFrame:
    """Metricas por fatia. `slices` mapeia nome -> mascara booleana sobre `queries`."""
    rows = []
    relevant_all = [{item_index[i] for i in t if i in item_index} for t in queries["target_items"]]

    for name, scorer in scorers.items():
        scores = scorer.score_all(queries, n_items)

        if protocol_kwargs.get("within_restaurant"):
            item_rest = protocol_kwargs["item_restaurant"]
            codes = protocol_kwargs["restaurant_codes"]
            q_rest = queries["restaurant_id"].map(codes).fillna(-1).to_numpy()
            scores = np.where(item_rest[None, :] == q_rest[:, None], scores, -np.inf)

        ranked = rank_top_k(scores, max(ks))

        for slice_name, mask in slices.items():
            m = mask.to_numpy()
            if m.sum() < min_queries:
                continue
            rel = [r for r, keep in zip(relevant_all, m, strict=True) if keep]
            rows.append(
                {
                    "model": name,
                    "slice": slice_name,
                    "n_queries": int(m.sum()),
                    **evaluate(ranked[m], rel, ks=ks),
                }
            )

    return pd.DataFrame(rows)


def context_gain_report(df: pd.DataFrame, metric: str = "recall@1") -> pd.DataFrame:
    """Ganho do modelo com contexto sobre a ablacao sem contexto, por fatia.

    E a tabela que responde diretamente "as features de contexto servem para alguma
    coisa?" -- e onde.
    """
    pivot = df.pivot_table(index="slice", columns="model", values=metric)
    if "two_tower" not in pivot.columns or "two_tower_no_context" not in pivot.columns:
        return pivot

    out = pivot[["two_tower_no_context", "two_tower"]].copy()
    out["ganho"] = out["two_tower"] - out["two_tower_no_context"]
    out["ganho_relativo"] = out["ganho"] / out["two_tower_no_context"].replace(0, np.nan)
    counts = df.groupby("slice")["n_queries"].max()
    out.insert(0, "n_queries", counts)
    return out
