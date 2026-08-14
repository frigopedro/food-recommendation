"""Oracle: o teto de Bayes da tarefa sintetica.

Como os parametros do gerador sao conhecidos, da para construir o recomendador otimo e
medir o Recall@K dele no mesmo protocolo dos demais modelos. Two-Tower perto do oracle
significa tarefa saturada; bem abaixo, estrutura real que o modelo ainda nao captura.

O ranqueamento e por probabilidade da escolha observada, nao por utilidade pura:

    log p(escolha = i) ~ log(propensao_i) + utilidade_i / tau

O usuario escolhe de um conjunto de exposicao amostrado, entao um ranqueador que so olha
a utilidade prediz a preferencia e nao a escolha. O oracle nao chega a Recall@K = 1.0
porque a escolha tem temperatura, exploracao aleatoria e exposicao amostrada, e tambem
nao ve a cesta parcial nem a saciedade -- ele ranqueia o primeiro item do pedido.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foodrec.synth.context import (
    HOUR_BUCKETS,
    TEMP_BUCKETS,
    Context,
    build_rule_matrix,
    rule_bonus,
)
from foodrec.synth.taste import LatentWorld


class Oracle:
    """Ranqueia itens pela utilidade verdadeira do gerador."""

    def __init__(
        self,
        world: LatentWorld,
        items: pd.DataFrame,
        mechanisms: dict,
        choice_temperature: float = 1.0,
    ) -> None:
        self.world = world
        self.mechanisms = mechanisms
        self.tau = choice_temperature
        self.rule_matrix = build_rule_matrix(items)
        self.price_z = np.clip(items["price_z"].to_numpy(dtype=np.float32), -3, 3)

        # log da propensao de exibicao -- so entra quando o gerador de fato aplicou vies
        # de exposicao. Em V1/V2 a exposicao e uniforme e o termo seria uma constante.
        self.log_exposure = (
            np.log(np.clip(world.display_propensity, 1e-12, None)).astype(np.float32)
            if mechanisms.get("exposure_bias")
            else None
        )

        self.user_index = {uid: i for i, uid in enumerate(world.user_ids)}
        self.item_index = {iid: i for i, iid in enumerate(world.item_ids)}

        # Cache de bonus por contexto: ha no maximo 5 x 3 x 2 x 2 = 60 contextos distintos,
        # entao pre-computar elimina o recalculo em centenas de milhares de avaliacoes.
        self._rule_cache: dict[tuple, np.ndarray] = {}

    def _rule_bonus(self, ctx: Context) -> np.ndarray:
        key = (ctx.hour_bucket, ctx.temp_bucket, ctx.is_weekend, ctx.is_raining)
        if key not in self._rule_cache:
            self._rule_cache[key] = rule_bonus(ctx, self.rule_matrix)
        return self._rule_cache[key]

    def score(self, user_id: str, ctx: Context, candidate_pos: np.ndarray) -> np.ndarray:
        """Utilidade verdadeira do usuario para um conjunto de itens (posicoes na tabela)."""
        u = self.user_index[user_id]
        w = self.world

        util = w.z_item[candidate_pos] @ w.z_user[u]
        util = util - w.price_sensitivity[u] * self.price_z[candidate_pos]
        util = util + w.item_appeal[candidate_pos]

        if self.mechanisms["context_rules"]:
            util = util + self._rule_bonus(ctx)[candidate_pos]

        if self.mechanisms["user_context_modulation"]:
            ctx_vec = ctx.to_vector()
            util = util + (
                w.ctx_affinity_item[candidate_pos] * w.ctx_affinity_user[u] * ctx_vec
            ).sum(axis=1)

        if self.log_exposure is not None:
            util = util / self.tau + self.log_exposure[candidate_pos]

        return util

    def rank(self, user_id: str, ctx: Context, candidate_pos: np.ndarray, k: int) -> np.ndarray:
        """Top-k posicoes, da maior para a menor utilidade."""
        scores = self.score(user_id, ctx, candidate_pos)
        k = min(k, len(candidate_pos))
        top = np.argpartition(-scores, k - 1)[:k]
        return candidate_pos[top[np.argsort(-scores[top])]]

    def score_batch(
        self,
        user_ids: np.ndarray,
        contexts: pd.DataFrame,
        candidate_pos: np.ndarray,
    ) -> np.ndarray:
        """(n_queries, n_candidates) -- utilidade verdadeira, vetorizada.

        Usado pelo protocolo de avaliacao, que pontua todas as queries de teste contra o
        mesmo conjunto de candidatos.
        """
        w = self.world
        u_idx = np.array([self.user_index[uid] for uid in user_ids])

        util = w.z_user[u_idx] @ w.z_item[candidate_pos].T
        util = util - np.outer(w.price_sensitivity[u_idx], self.price_z[candidate_pos])
        util = util + w.item_appeal[candidate_pos][None, :]

        if self.mechanisms["context_rules"]:
            bonus = np.stack(
                [
                    self._rule_bonus(
                        Context(h, t, bool(we), bool(r))
                    )[candidate_pos]
                    for h, t, we, r in zip(
                        contexts["hour_bucket"],
                        contexts["temp_bucket"],
                        contexts["is_weekend"],
                        contexts["is_raining"],
                        strict=True,
                    )
                ]
            )
            util = util + bonus

        if self.mechanisms["user_context_modulation"]:
            ctx_mat = _encode(contexts)                                  # (n_q, n_ctx)
            # (n_q, n_ctx) * (n_q, n_ctx) -> pondera a afinidade do usuario pelo contexto,
            # depois projeta na afinidade contextual de cada item.
            weighted = w.ctx_affinity_user[u_idx] * ctx_mat              # (n_q, n_ctx)
            util = util + weighted @ w.ctx_affinity_item[candidate_pos].T

        if self.log_exposure is not None:
            util = util / self.tau + self.log_exposure[candidate_pos][None, :]

        return util


def _encode(contexts: pd.DataFrame) -> np.ndarray:
    from foodrec.synth.context import encode_contexts

    return encode_contexts(contexts)


def context_from_row(row) -> Context:
    return Context(
        hour_bucket=row["hour_bucket"],
        temp_bucket=row["temp_bucket"],
        is_weekend=bool(row["is_weekend"]),
        is_raining=bool(row["is_raining"]),
    )


__all__ = ["Oracle", "context_from_row", "HOUR_BUCKETS", "TEMP_BUCKETS"]
