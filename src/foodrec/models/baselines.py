"""Baselines contra as quais o Two-Tower e comparado.

Cada item pertence a um so restaurante, entao no protocolo intra-restaurante
`MostPopular` e `RestaurantPopularity` dao a mesma ordenacao; as duas ficam na tabela
porque a distincao aparece no protocolo global.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class RandomScorer:
    """Piso absoluto. Qualquer modelo que nao bata isto tem bug."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        return self.rng.random((len(queries), n_items)).astype(np.float32)


class MostPopular:
    """Contagem global de interacoes no treino. A referencia trivial."""

    name = "most_popular"

    def __init__(self, train: pd.DataFrame, item_index: dict[str, int], n_items: int) -> None:
        counts = np.zeros(n_items, dtype=np.float32)
        for item_id, c in train["item_id"].value_counts().items():
            if item_id in item_index:
                counts[item_index[item_id]] = c
        self.scores = counts

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        return np.tile(self.scores, (len(queries), 1))


class ContextPopularity:
    """Itens mais frequentes por contexto (faixa horaria, dia da semana).

    Baldes raros como madrugada de terca recaem para a popularidade global; sem isso
    dariam ranking quase aleatorio e a baseline pareceria pior do que e.
    """

    name = "context_popularity"

    def __init__(
        self,
        train: pd.DataFrame,
        item_index: dict[str, int],
        n_items: int,
        min_count: int = 50,
        keys: tuple[str, ...] = ("hour_bucket", "dow"),
    ) -> None:
        self.keys = keys
        self.n_items = n_items

        global_counts = np.zeros(n_items, dtype=np.float32)
        for item_id, c in train["item_id"].value_counts().items():
            if item_id in item_index:
                global_counts[item_index[item_id]] = c
        self.global_scores = global_counts

        self.by_context: dict[tuple, np.ndarray] = {}
        for key, group in train.groupby(list(keys), sort=False):
            if len(group) < min_count:
                continue
            counts = np.zeros(n_items, dtype=np.float32)
            for item_id, c in group["item_id"].value_counts().items():
                if item_id in item_index:
                    counts[item_index[item_id]] = c
            self.by_context[key if isinstance(key, tuple) else (key,)] = counts

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        out = np.empty((len(queries), n_items), dtype=np.float32)
        keys = list(zip(*[queries[k] for k in self.keys], strict=True))
        for q, key in enumerate(keys):
            out[q] = self.by_context.get(key, self.global_scores)
        return out


class RestaurantPopularity:
    """Popularidade restrita ao cardapio do restaurante da query.

    No protocolo global e uma baseline surpreendentemente forte, porque usa a informacao
    mais valiosa disponivel no Comies: o cliente esta sentado em um restaurante especifico
    e so pode pedir dali.
    """

    name = "restaurant_popularity"

    def __init__(
        self,
        train: pd.DataFrame,
        item_index: dict[str, int],
        n_items: int,
        item_restaurant: np.ndarray,
        restaurant_codes: dict[str, int],
    ) -> None:
        self.item_restaurant = item_restaurant
        self.restaurant_codes = restaurant_codes

        counts = np.zeros(n_items, dtype=np.float32)
        for item_id, c in train["item_id"].value_counts().items():
            if item_id in item_index:
                counts[item_index[item_id]] = c
        self.counts = counts

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        q_rest = queries["restaurant_id"].map(self.restaurant_codes).fillna(-1).to_numpy()
        belongs = self.item_restaurant[None, :] == q_rest[:, None]
        # -1e9 em vez de -inf mantem a matriz finita para o argpartition.
        return np.where(belongs, self.counts[None, :], -1e9).astype(np.float32)


class PersonalHistory:
    """O que o proprio usuario ja pediu, com peso por frequencia e recencia.

    A repeticao de pedido e o sinal mais forte deste dominio e nenhuma outra baseline o
    usa diretamente. `decay` pondera recencia: em 1.0 vira contagem pura. O historico ja
    vem em ordem cronologica, entao a posicao serve de relogio.
    """

    name = "personal_history"

    def __init__(
        self,
        train: pd.DataFrame,
        item_index: dict[str, int],
        n_items: int,
        decay: float = 0.9,
    ) -> None:
        self.item_index = item_index
        self.decay = decay

        counts = np.zeros(n_items, dtype=np.float32)
        for item_id, c in train["item_id"].value_counts().items():
            if item_id in item_index:
                counts[item_index[item_id]] = c
        # Escala pequena: a popularidade so desempata entre itens nunca pedidos.
        self.popularity = counts / max(counts.max(), 1.0)

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        out = np.tile(self.popularity, (len(queries), 1)).astype(np.float32)
        histories = queries["history"] if "history" in queries.columns else [[]] * len(queries)

        for q, hist in enumerate(histories):
            n = len(hist)
            for pos, item_id in enumerate(hist):
                code = self.item_index.get(item_id)
                if code is not None:
                    out[q, code] += self.decay ** (n - 1 - pos)
        return out


class RankFusion:
    """Fusao de rankings (RRF) entre scorers que erram em lugares diferentes.

    Reciprocal Rank Fusion em vez de soma ponderada porque as escalas sao incomparaveis:
    contagem de pedidos, cosseno em [-1,1] e o -1e9 da mascara de restaurante. A posicao
    no ranking ja e a grandeza comum.
    """

    def __init__(
        self,
        scorers: list,
        name: str = "fusion",
        k: int = 60,
        chunk: int = 512,
    ) -> None:
        self.scorers = scorers
        self.name = name
        self.k = k
        # Em blocos: ranquear todas as consultas de uma vez custaria centenas de MB.
        self.chunk = chunk

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        out = np.zeros((len(queries), n_items), dtype=np.float32)

        for start in range(0, len(queries), self.chunk):
            part = queries.iloc[start : start + self.chunk]
            acc = np.zeros((len(part), n_items), dtype=np.float32)
            for scorer in self.scorers:
                scores = scorer.score_all(part, n_items)
                order = np.argsort(-scores, axis=1)
                ranks = np.empty_like(order)
                rows = np.arange(len(part))[:, None]
                ranks[rows, order] = np.arange(n_items)[None, :]
                acc += 1.0 / (self.k + ranks + 1)
            out[start : start + len(part)] = acc
        return out


class ContentKNN:
    """Similaridade item-item por conteudo, nao por co-ocorrencia.

    Responde a pergunta do produto: o cliente entrou num restaurante novo, quais itens
    deste cardapio se parecem com o que ele ja pediu em outros lugares? A similaridade de
    conteudo atravessa a fronteira do restaurante, que a co-ocorrencia nao atravessa. Nao
    ha embedding de usuario -- o perfil e o proprio historico --, entao o metodo deveria
    degradar menos no regime esparso.

    `max` responde "parece com algo que eu pedi" e `mean`, "parece com o meu gosto medio";
    as duas sao reportadas. O `feature_matrix` e injetado porque comparar a representacao
    de taxonomia com a de texto e o experimento.
    """

    def __init__(
        self,
        feature_matrix: np.ndarray,
        item_index: dict[str, int],
        n_items: int,
        train: pd.DataFrame,
        name: str = "content_knn",
        aggregate: str = "max",
        standardize: bool = True,
        exclude_history: bool = False,
    ) -> None:
        if aggregate not in ("max", "mean"):
            raise ValueError(f"aggregate deve ser 'max' ou 'mean', nao {aggregate!r}")
        self.name = name
        self.aggregate = aggregate
        self.item_index = item_index
        # Repetir o mesmo prato e comportamento tipico neste dominio, entao o default
        # acompanha `evaluation.exclude_seen: false` do protocolo.
        self.exclude_history = exclude_history

        feats = np.asarray(feature_matrix, dtype=np.float32)
        if len(feats) != n_items:
            raise ValueError(
                f"feature_matrix tem {len(feats)} linhas mas o catalogo tem {n_items} itens; "
                "o codigo 0 e reservado para padding e precisa existir na matriz"
            )

        # Padroniza por coluna antes do cosseno, senao `price_z` e `price_rank` dominam as
        # indicadoras de categoria. Media e desvio saem do catalogo inteiro: sao atributos
        # fixos do item, conhecidos no cadastro, nao estimados de interacoes.
        if standardize:
            mu = feats.mean(axis=0, keepdims=True)
            sigma = feats.std(axis=0, keepdims=True)
            feats = (feats - mu) / np.clip(sigma, 1e-6, None)

        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        self.unit = (feats / np.clip(norms, 1e-8, None)).astype(np.float32)

        counts = np.zeros(n_items, dtype=np.float32)
        for item_id, c in train["item_id"].value_counts().items():
            if item_id in item_index:
                counts[item_index[item_id]] = c
        self.popularity = counts

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        out = np.zeros((len(queries), n_items), dtype=np.float32)
        histories = queries["history"] if "history" in queries.columns else [[]] * len(queries)

        for q, hist in enumerate(histories):
            codes = [self.item_index[i] for i in hist if i in self.item_index]
            if not codes:
                # Sem historico nao ha perfil de conteudo; zeros dariam ranking arbitrario.
                out[q] = self.popularity
                continue
            sims = self.unit[codes] @ self.unit.T          # (n_hist, n_items)
            if self.exclude_history:
                sims[np.arange(len(codes)), codes] = -1.0
            out[q] = sims.max(axis=0) if self.aggregate == "max" else sims.mean(axis=0)
        return out


class ItemKNN:
    """Colaborativo item-item por co-ocorrencia, com normalizacao de popularidade.

    score(u, i) = soma_{j no historico de u} cooc(i, j) / (pop_i^alpha * pop_j^alpha)

    Sem a normalizacao por popularidade, itens muito pedidos co-ocorrem com tudo e a
    matriz vira mais uma copia da baseline de popularidade.
    """

    name = "item_knn"

    def __init__(
        self,
        train: pd.DataFrame,
        item_index: dict[str, int],
        n_items: int,
        alpha: float = 0.5,
        top_k: int = 200,
    ) -> None:
        self.n_items = n_items
        codes = train["item_id"].map(item_index).dropna().astype(int)
        users = train.loc[codes.index, "user_id"]

        from scipy import sparse

        u_codes, _ = pd.factorize(users)
        mat = sparse.csr_matrix(
            (np.ones(len(codes), dtype=np.float32), (u_codes, codes.to_numpy())),
            shape=(u_codes.max() + 1, n_items),
        )
        mat.data[:] = 1.0  # implicito binario

        cooc = (mat.T @ mat).toarray().astype(np.float32)
        pop = np.asarray(mat.sum(axis=0)).ravel().astype(np.float32)
        denom = np.power(np.clip(pop, 1, None), alpha)
        cooc /= denom[:, None] * denom[None, :]
        np.fill_diagonal(cooc, 0.0)

        # Poda para os top_k vizinhos: so o sinal confiavel, e o score fica mais rapido.
        if top_k < n_items:
            keep = np.argpartition(-cooc, top_k - 1, axis=1)[:, :top_k]
            pruned = np.zeros_like(cooc)
            rows = np.arange(n_items)[:, None]
            pruned[rows, keep] = cooc[rows, keep]
            cooc = pruned

        self.similarity = cooc
        self.item_index = item_index
        self.popularity = pop

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        out = np.zeros((len(queries), n_items), dtype=np.float32)
        histories = queries["history"] if "history" in queries.columns else [[]] * len(queries)

        for q, hist in enumerate(histories):
            codes = [self.item_index[i] for i in hist if i in self.item_index]
            if codes:
                out[q] = self.similarity[codes].sum(axis=0)
            else:
                # Usuario sem historico: cai para popularidade em vez de zeros.
                out[q] = self.popularity
        return out
