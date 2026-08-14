"""Contexto: codificacao das features e regras de efeito contextual.

Duas camadas. As regras populacionais (`CONTEXT_RULES`) sao conjuntivas -- "cerveja so
tem utilidade alta quando quente E noite E fim de semana" --, o que impede o modelo de
resolver a tarefa somando efeitos marginais. A modulacao por usuario fica em
`simulator.py`, no termo b_u * c_i * phi(ctx).

Todo efeito e definido sobre pares (item, contexto): um termo que depende so do contexto
deslocaria todos os itens igualmente e sumiria no softmax.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HOUR_BUCKETS: tuple[str, ...] = ("cafe", "almoco", "tarde", "jantar", "madrugada")
TEMP_BUCKETS: tuple[str, ...] = ("frio", "ameno", "quente")
DOW_NAMES: tuple[str, ...] = ("seg", "ter", "qua", "qui", "sex", "sab", "dom")


def hour_bucket(hour: int) -> str:
    if 6 <= hour < 11:
        return "cafe"
    if 11 <= hour < 15:
        return "almoco"
    if 15 <= hour < 18:
        return "tarde"
    if 18 <= hour < 23:
        return "jantar"
    return "madrugada"


def context_feature_names() -> list[str]:
    return (
        [f"hour_{h}" for h in HOUR_BUCKETS]
        + [f"temp_{t}" for t in TEMP_BUCKETS]
        + ["is_weekend", "is_raining"]
    )


N_CTX_FEATURES = len(context_feature_names())


@dataclass(frozen=True)
class Context:
    """Um contexto concreto de pedido."""

    hour_bucket: str
    temp_bucket: str
    is_weekend: bool
    is_raining: bool

    def to_vector(self) -> np.ndarray:
        v = np.zeros(N_CTX_FEATURES, dtype=np.float32)
        v[HOUR_BUCKETS.index(self.hour_bucket)] = 1.0
        v[len(HOUR_BUCKETS) + TEMP_BUCKETS.index(self.temp_bucket)] = 1.0
        v[-2] = float(self.is_weekend)
        v[-1] = float(self.is_raining)
        return v


def encode_contexts(df: pd.DataFrame) -> np.ndarray:
    """Codifica um DataFrame de contextos de uma vez -- (n_rows, N_CTX_FEATURES)."""
    n = len(df)
    out = np.zeros((n, N_CTX_FEATURES), dtype=np.float32)

    for j, h in enumerate(HOUR_BUCKETS):
        out[:, j] = (df["hour_bucket"].to_numpy() == h).astype(np.float32)
    for j, t in enumerate(TEMP_BUCKETS):
        out[:, len(HOUR_BUCKETS) + j] = (df["temp_bucket"].to_numpy() == t).astype(np.float32)

    out[:, -2] = df["is_weekend"].to_numpy().astype(np.float32)
    out[:, -1] = df["is_raining"].to_numpy().astype(np.float32)
    return out


@dataclass(frozen=True)
class ContextRule:
    """Um efeito contextual conjuntivo sobre uma classe de itens.

    `item_predicate` seleciona itens pela categoria/atributo; `context_predicate` exige
    a conjuncao de condicoes de contexto. `weight` e o bonus (ou penalidade) de utilidade.
    """

    name: str
    weight: float
    categories: tuple[str, ...] = ()
    attributes: tuple[str, ...] = ()
    hour_buckets: tuple[str, ...] = ()
    temp_buckets: tuple[str, ...] = ()
    weekend: bool | None = None
    raining: bool | None = None

    def item_mask(self, items: pd.DataFrame) -> np.ndarray:
        """Itens afetados. Categorias e atributos combinam por AND quando ambos existem."""
        mask = np.ones(len(items), dtype=bool)
        if self.categories:
            mask &= items["category"].isin(self.categories).to_numpy()
        for attr in self.attributes:
            col = f"attr_{attr}"
            if col in items.columns:
                mask &= items[col].to_numpy().astype(bool)
        return mask

    def fires(self, ctx: Context) -> bool:
        if self.hour_buckets and ctx.hour_bucket not in self.hour_buckets:
            return False
        if self.temp_buckets and ctx.temp_bucket not in self.temp_buckets:
            return False
        if self.weekend is not None and ctx.is_weekend != self.weekend:
            return False
        if self.raining is not None and ctx.is_raining != self.raining:
            return False
        return True


# Cada regra exige 2-3 condicoes simultaneas, entao um modelo que so aprende efeitos
# marginais de hora ou de clima captura pouco delas.
CONTEXT_RULES: tuple[ContextRule, ...] = (
    # Cerveja: quente E noite E fim de semana.
    ContextRule(
        name="cerveja_noite_quente_fds",
        weight=2.6,
        attributes=("alcoolico",),
        hour_buckets=("jantar", "madrugada"),
        temp_buckets=("quente",),
        weekend=True,
    ),
    # Sopa/caldo: frio E chuva.
    ContextRule(
        name="quente_frio_chuva",
        weight=2.4,
        attributes=("quente",),
        temp_buckets=("frio",),
        raining=True,
    ),
    # Almoco de dia util: forte vies para executivo/combo e contra o caro.
    ContextRule(
        name="almoco_util_combo",
        weight=1.7,
        categories=("combo", "prato_principal"),
        hour_buckets=("almoco",),
        weekend=False,
    ),
    ContextRule(
        name="almoco_util_sem_alcool",
        weight=-2.2,
        attributes=("alcoolico",),
        hour_buckets=("almoco",),
        weekend=False,
    ),
    # Sorvete/gelado em tarde quente.
    ContextRule(
        name="frio_tarde_quente",
        weight=1.9,
        attributes=("frio",),
        hour_buckets=("tarde",),
        temp_buckets=("quente",),
    ),
    # Cafe da manha: padaria/doce sobem, prato principal cai.
    ContextRule(
        name="cafe_doce",
        weight=1.5,
        attributes=("doce",),
        hour_buckets=("cafe",),
    ),
    ContextRule(
        name="cafe_sem_prato",
        weight=-1.8,
        categories=("prato_principal",),
        hour_buckets=("cafe",),
    ),
    # Madrugada: frito e lanche. Ninguem pede salada as 2h.
    ContextRule(
        name="madrugada_frito",
        weight=2.0,
        attributes=("frito",),
        hour_buckets=("madrugada",),
    ),
    ContextRule(
        name="madrugada_sem_leve",
        weight=-1.6,
        attributes=("leve",),
        hour_buckets=("madrugada",),
    ),
    # Fim de semana a noite: itens para compartilhar.
    ContextRule(
        name="fds_compartilhavel",
        weight=1.4,
        attributes=("compartilhavel",),
        hour_buckets=("jantar",),
        weekend=True,
    ),
    # Chuva empurra para conforto (frito/quente), independente de temperatura.
    ContextRule(
        name="chuva_conforto",
        weight=1.1,
        attributes=("frito",),
        raining=True,
    ),
)


def build_rule_matrix(items: pd.DataFrame, rules=CONTEXT_RULES) -> np.ndarray:
    """(n_rules, n_items) -- quais itens cada regra afeta. Pre-computado uma unica vez."""
    return np.stack([r.item_mask(items) for r in rules]).astype(np.float32)


def rule_bonus(ctx: Context, rule_matrix: np.ndarray, rules=CONTEXT_RULES) -> np.ndarray:
    """Bonus de utilidade por item para um contexto -- (n_items,)."""
    bonus = np.zeros(rule_matrix.shape[1], dtype=np.float32)
    for r, rule in enumerate(rules):
        if rule.fires(ctx):
            bonus += rule.weight * rule_matrix[r]
    return bonus
