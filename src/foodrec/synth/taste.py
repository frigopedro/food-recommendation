"""Modelo latente de preferencia: arquetipos de gosto, vetores de usuario e de item.

O modelo treinado nao observa nada deste modulo -- ve so IDs, historico, features do
item e contexto. Duas escolhas evitam que a tarefa seja trivial: `z_i` tem ruido
idiossincratico alem das features, e a projecao `A` acopla features que o modelo ve
como independentes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Ordem canonica: fixa para os indices serem estaveis entre execucoes e datasets.
CATEGORIES: tuple[str, ...] = (
    "entrada",
    "prato_principal",
    "lanche",
    "acompanhamento",
    "sobremesa",
    "bebida_nao_alcoolica",
    "bebida_alcoolica",
    "combo",
)

ATTRIBUTES: tuple[str, ...] = (
    "picante",
    "vegetariano",
    "alcoolico",
    "doce",
    "frito",
    "leve",
    "compartilhavel",
    "quente",
    "frio",
)

# Definidos em espaco de feature, nao no latente, para o gerador ser checavel em teste.
# Os valores sao pesos de preferencia: positivo atrai, negativo repele.
ARCHETYPES: dict[str, dict[str, float]] = {
    "carnivoro": {"vegetariano": -1.4, "frito": 0.6, "prato_principal": 0.8, "lanche": 0.5, "leve": -0.7},
    "vegetariano": {"vegetariano": 2.0, "leve": 0.9, "frito": -0.6, "prato_principal": 0.4},
    "doceiro": {"doce": 1.8, "sobremesa": 1.5, "bebida_nao_alcoolica": 0.5, "leve": -0.5},
    "economico": {"combo": 1.0, "acompanhamento": 0.6, "bebida_alcoolica": -0.5, "lanche": 0.7},
    "explorador": {"picante": 1.2, "entrada": 0.8, "compartilhavel": 0.7, "prato_principal": 0.3},
    "bebedor_social": {"alcoolico": 1.9, "bebida_alcoolica": 1.4, "entrada": 0.9, "compartilhavel": 0.8},
    "saudavel": {"leve": 1.9, "vegetariano": 0.8, "frito": -1.5, "doce": -0.9, "sobremesa": -0.7},
    "conveniencia": {"lanche": 1.5, "combo": 0.8, "frito": 0.5, "entrada": -0.4},
}

ARCHETYPE_NAMES: tuple[str, ...] = tuple(ARCHETYPES)


def feature_names() -> list[str]:
    """Nomes das colunas do vetor de features do item, na ordem canonica."""
    return [f"cat_{c}" for c in CATEGORIES] + [f"attr_{a}" for a in ATTRIBUTES] + ["price_z", "price_rank"]


def item_feature_matrix(items: pd.DataFrame) -> np.ndarray:
    """Matriz (n_items, n_features) de features observaveis do catalogo.

    Entram tanto no gerador quanto na torre de item; a projecao `A` e o ruido `eps_i`
    ficam de fora.
    """
    n = len(items)
    blocks = []

    cat = np.zeros((n, len(CATEGORIES)), dtype=np.float32)
    for j, c in enumerate(CATEGORIES):
        cat[:, j] = (items["category"].to_numpy() == c).astype(np.float32)
    blocks.append(cat)

    attr = np.zeros((n, len(ATTRIBUTES)), dtype=np.float32)
    for j, a in enumerate(ATTRIBUTES):
        col = f"attr_{a}"
        if col in items.columns:
            attr[:, j] = items[col].to_numpy().astype(np.float32)
    blocks.append(attr)

    price = np.stack(
        [
            np.clip(items["price_z"].to_numpy(dtype=np.float32), -3, 3),
            items["price_rank"].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    blocks.append(price)

    return np.concatenate(blocks, axis=1).astype(np.float32)


def archetype_matrix() -> np.ndarray:
    """(n_archetypes, n_features) -- os arquetipos expressos no espaco de feature."""
    names = feature_names()
    index = {name: j for j, name in enumerate(names)}
    mat = np.zeros((len(ARCHETYPES), len(names)), dtype=np.float32)

    for i, prefs in enumerate(ARCHETYPES.values()):
        for key, weight in prefs.items():
            col = f"attr_{key}" if key in ATTRIBUTES else f"cat_{key}"
            mat[i, index[col]] = weight
    return mat


@dataclass
class LatentWorld:
    """Parametros verdadeiros do gerador, persistidos para o `oracle` reconstruir a
    utilidade exata. O modelo nunca le este artefato.
    """

    z_user: np.ndarray          # (n_users, d_z)
    z_item: np.ndarray          # (n_items, d_z)
    projection: np.ndarray      # (d_z, n_features)  -- a matriz A
    archetype_weights: np.ndarray   # (n_users, n_archetypes)  mistura Dirichlet
    price_sensitivity: np.ndarray   # (n_users,)  lambda_u
    ctx_affinity_user: np.ndarray   # (n_users, n_ctx_features)   b_u
    ctx_affinity_item: np.ndarray   # (n_items, n_ctx_features)   c_i
    display_propensity: np.ndarray  # (n_items,)  vies de exposicao (lei de potencia)
    item_appeal: np.ndarray         # (n_items,)  qualidade intrinseca, igual para todos
    item_ids: np.ndarray
    user_ids: np.ndarray

    @property
    def n_users(self) -> int:
        return self.z_user.shape[0]

    @property
    def n_items(self) -> int:
        return self.z_item.shape[0]

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            z_user=self.z_user,
            z_item=self.z_item,
            projection=self.projection,
            archetype_weights=self.archetype_weights,
            price_sensitivity=self.price_sensitivity,
            ctx_affinity_user=self.ctx_affinity_user,
            ctx_affinity_item=self.ctx_affinity_item,
            display_propensity=self.display_propensity,
            item_appeal=self.item_appeal,
            item_ids=self.item_ids,
            user_ids=self.user_ids,
        )

    @classmethod
    def load(cls, path) -> LatentWorld:
        d = np.load(path, allow_pickle=True)
        return cls(**{k: d[k] for k in d.files})


def build_latent_world(
    items: pd.DataFrame,
    n_users: int,
    d_z: int,
    n_ctx_features: int,
    rng: np.random.Generator,
    *,
    item_noise: float = 0.45,
    user_noise: float = 0.30,
    dirichlet_alpha: float = 0.55,
    price_sensitivity_mu: float = -0.7,
    price_sensitivity_sigma: float = 0.6,
    display_zipf_exponent: float = 1.1,
    appeal_scale: float = 1.0,
    taste_scale: float = 2.0,
) -> LatentWorld:
    """Instancia o mundo latente sobre um catalogo concreto.

    `item_noise` controla a dificuldade: em 0.0 as features descrevem o item por
    completo e a tarefa e trivial; alto demais o sinal some. Ver test_synth.py.
    """
    feats = item_feature_matrix(items)
    n_items, n_features = feats.shape

    # A: projecao feature -> latente, densa e aleatoria, que acopla features que o
    # modelo ve como independentes.
    projection = rng.normal(0.0, 1.0 / np.sqrt(n_features), size=(d_z, n_features)).astype(np.float32)

    # Item: parte estrutural (projecao das features) + parte idiossincratica (ruido).
    z_item = feats @ projection.T
    z_item += rng.normal(0.0, item_noise, size=z_item.shape).astype(np.float32)

    # Usuario: mistura Dirichlet de arquetipos, projetada pelo mesmo A, para gosto e
    # conteudo viverem no mesmo espaco.
    archetypes = archetype_matrix()
    weights = rng.dirichlet(np.full(len(archetypes), dirichlet_alpha), size=n_users).astype(np.float32)
    user_features = weights @ archetypes
    z_user = user_features @ projection.T
    z_user += rng.normal(0.0, user_noise, size=z_user.shape).astype(np.float32)

    # Calibra a escala do termo de gosto empiricamente contra `taste_scale`. A utilidade
    # soma termos de origens diferentes e a escala relativa entre eles define o que o
    # dataset mede; normalizar por sqrt(d_z) subestima o produto interno.
    sample_u = rng.choice(n_users, size=min(1000, n_users), replace=False)
    sample_i = rng.choice(n_items, size=min(1000, n_items), replace=False)
    observed = float((z_user[sample_u] @ z_item[sample_i].T).std())
    if observed > 0:
        factor = np.sqrt(taste_scale / observed)
        z_user *= factor
        z_item *= factor

    # Lognormal: sempre negativa em utilidade, com cauda longa de usuarios sensiveis.
    price_sensitivity = rng.lognormal(price_sensitivity_mu, price_sensitivity_sigma, size=n_users)

    # b_u * c_i * phi(ctx) e um termo triplo: nem usuario nem item sozinho determinam
    # o efeito do contexto.
    ctx_affinity_user = rng.normal(0.0, 1.0, size=(n_users, n_ctx_features)).astype(np.float32)
    ctx_affinity_item = rng.normal(0.0, 1.0, size=(n_items, n_ctx_features)).astype(np.float32)

    # Propensao de exibicao em lei de potencia: e daqui que sai o padrao
    # missing-not-at-random, que a perda corrige com logQ (ver models/losses.py).
    ranks = rng.permutation(n_items) + 1
    display_propensity = (1.0 / ranks**display_zipf_exponent).astype(np.float32)
    display_propensity /= display_propensity.sum()

    # Qualidade intrinseca, igual para todos os usuarios: sem ela a popularidade sai
    # uniforme demais e a baseline de popularidade fica fraca sem motivo. t de Student
    # em vez de normal porque alguns pratos sao desproporcionalmente populares.
    item_appeal = (appeal_scale * rng.standard_t(df=3, size=n_items)).astype(np.float32)

    return LatentWorld(
        z_user=z_user.astype(np.float32),
        z_item=z_item.astype(np.float32),
        projection=projection,
        archetype_weights=weights,
        price_sensitivity=price_sensitivity.astype(np.float32),
        ctx_affinity_user=ctx_affinity_user,
        ctx_affinity_item=ctx_affinity_item,
        display_propensity=display_propensity,
        item_appeal=item_appeal,
        item_ids=items["item_id"].to_numpy(),
        user_ids=np.array([f"u{i:06d}" for i in range(n_users)]),
    )
