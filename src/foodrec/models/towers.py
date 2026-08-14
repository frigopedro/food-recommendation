"""Arquitetura Two-Tower (Dual Encoder).

O contexto entra na torre de query, nao na de item, para os embeddings de item
continuarem pre-computaveis. A tabela de embeddings de item e compartilhada com o pooling
do historico, no estilo YouTube DNN. O dropout de ID no treino forca a rede a operar so
com conteudo ou so com contexto, o que faz cold-start funcionar sem caminho de codigo
proprio. Os dois lados sao normalizados em L2 antes do produto interno, senao a norma do
embedding vira um termo de popularidade disfarcado.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def mlp(in_dim: int, hidden: list[int], out_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class QueryTower(nn.Module):
    """Usuario + contexto + historico -> embedding de query."""

    def __init__(
        self,
        n_users: int,
        item_embeddings: nn.Embedding,
        restaurant_embeddings: nn.Embedding,
        n_context_features: int,
        n_numeric_features: int,
        id_dim: int = 64,
        out_dim: int = 64,
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        id_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users + 1, id_dim, padding_idx=0)
        self.item_emb = item_embeddings          # compartilhada com a torre de item
        # O restaurante da query e conhecido no momento da recomendacao (o cliente
        # escaneou o QR daquela mesa) e restringe os candidatos a algumas dezenas de
        # itens, entao entra tambem na torre de query.
        self.rest_emb = restaurant_embeddings
        self.id_dropout = id_dropout

        item_dim = item_embeddings.embedding_dim
        in_dim = (
            id_dim + item_dim + restaurant_embeddings.embedding_dim
            + n_context_features + n_numeric_features
        )
        self.net = mlp(in_dim, list(hidden), out_dim, dropout)

        nn.init.normal_(self.user_emb.weight, std=0.05)
        with torch.no_grad():
            self.user_emb.weight[0].zero_()

    def forward(
        self,
        user_ids: torch.Tensor,        # (B,)
        restaurant_ids: torch.Tensor,  # (B,)  restaurante em que a query acontece
        history: torch.Tensor,         # (B, L) com 0 = padding
        context: torch.Tensor,         # (B, n_context_features)
        numeric: torch.Tensor,         # (B, n_numeric_features)
    ) -> torch.Tensor:
        u = self.user_emb(user_ids)

        if self.training and self.id_dropout > 0:
            # Mascara por exemplo, nao por dimensao: simula um usuario desconhecido
            # inteiro em vez de corromper parte do vetor.
            keep = (torch.rand(u.shape[0], 1, device=u.device) >= self.id_dropout).float()
            u = u * keep

        # Media so sobre as posicoes reais do historico.
        mask = (history > 0).float().unsqueeze(-1)
        hist = (self.item_emb(history) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        z = self.net(torch.cat([u, hist, self.rest_emb(restaurant_ids), context, numeric], dim=-1))
        return F.normalize(z, dim=-1)


class ItemTower(nn.Module):
    """Item -> embedding, a partir de ID + conteudo.

    O ramo de conteudo (categoria, preco, embedding textual) e o que permite representar
    um item nunca visto no treino.
    """

    def __init__(
        self,
        item_embeddings: nn.Embedding,
        restaurant_embeddings: nn.Embedding,
        n_categories: int,
        n_dense_features: int,
        text_dim: int,
        cat_dim: int = 16,
        text_proj_dim: int = 64,
        out_dim: int = 64,
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        id_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.item_emb = item_embeddings
        self.rest_emb = restaurant_embeddings
        self.cat_emb = nn.Embedding(n_categories + 1, cat_dim, padding_idx=0)
        self.id_dropout = id_dropout

        self.use_text = text_dim > 0
        self.text_proj = nn.Linear(text_dim, text_proj_dim) if self.use_text else None

        in_dim = (
            item_embeddings.embedding_dim
            + restaurant_embeddings.embedding_dim
            + cat_dim
            + n_dense_features
            + (text_proj_dim if self.use_text else 0)
        )
        self.net = mlp(in_dim, list(hidden), out_dim, dropout)

    def forward(
        self,
        item_ids: torch.Tensor,        # (N,)
        restaurant_ids: torch.Tensor,  # (N,)
        categories: torch.Tensor,      # (N,)
        dense: torch.Tensor,           # (N, n_dense_features)
        text: torch.Tensor | None,     # (N, text_dim)
    ) -> torch.Tensor:
        e = self.item_emb(item_ids)

        if self.training and self.id_dropout > 0:
            keep = (torch.rand(e.shape[0], 1, device=e.device) >= self.id_dropout).float()
            e = e * keep

        parts = [e, self.rest_emb(restaurant_ids), self.cat_emb(categories), dense]
        if self.use_text and text is not None:
            parts.append(self.text_proj(text))

        z = self.net(torch.cat(parts, dim=-1))
        return F.normalize(z, dim=-1)


class TwoTower(nn.Module):
    """As duas torres + temperatura.

    `use_context` e `use_content` existem para as ablacoes: com `use_content=False` a
    torre de item passa a depender so do ID e o cold-start de item deve colapsar.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_restaurants: int,
        n_categories: int,
        n_context_features: int,
        n_numeric_features: int,
        n_dense_features: int,
        text_dim: int = 0,
        embed_dim: int = 64,
        restaurant_dim: int = 32,
        cat_dim: int = 16,
        text_proj_dim: int = 64,
        out_dim: int = 64,
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        id_dropout: float = 0.2,
        temperature: float = 0.05,
        use_context: bool = True,
        use_content: bool = True,
    ) -> None:
        super().__init__()
        self.use_context = use_context
        self.use_content = use_content
        self.n_context_features = n_context_features

        self.item_embeddings = nn.Embedding(n_items + 1, embed_dim, padding_idx=0)
        nn.init.normal_(self.item_embeddings.weight, std=0.05)
        with torch.no_grad():
            self.item_embeddings.weight[0].zero_()

        # Tabela de restaurante compartilhada: o mesmo estabelecimento precisa ter a
        # mesma representacao nas duas torres.
        self.restaurant_embeddings = nn.Embedding(n_restaurants + 1, restaurant_dim, padding_idx=0)
        nn.init.normal_(self.restaurant_embeddings.weight, std=0.05)
        with torch.no_grad():
            self.restaurant_embeddings.weight[0].zero_()

        self.query_tower = QueryTower(
            n_users=n_users,
            item_embeddings=self.item_embeddings,
            restaurant_embeddings=self.restaurant_embeddings,
            n_context_features=n_context_features if use_context else 0,
            n_numeric_features=n_numeric_features,
            id_dim=embed_dim,
            out_dim=out_dim,
            hidden=hidden,
            dropout=dropout,
            id_dropout=id_dropout,
        )
        self.item_tower = ItemTower(
            item_embeddings=self.item_embeddings,
            restaurant_embeddings=self.restaurant_embeddings,
            n_categories=n_categories,
            n_dense_features=n_dense_features if use_content else 0,
            text_dim=text_dim if use_content else 0,
            cat_dim=cat_dim,
            text_proj_dim=text_proj_dim,
            out_dim=out_dim,
            hidden=hidden,
            dropout=dropout,
            id_dropout=id_dropout if use_content else 0.0,
        )
        # Temperatura aprendivel, parametrizada em log para permanecer positiva.
        self.log_temperature = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(temperature)))))

    def encode_query(self, batch: dict) -> torch.Tensor:
        ctx = batch["context"]
        if not self.use_context:
            ctx = ctx[:, :0]
        return self.query_tower(
            batch["user_id"], batch["query_restaurant"], batch["history"], ctx, batch["numeric"]
        )

    def encode_items(self, batch: dict) -> torch.Tensor:
        dense = batch["dense"]
        text = batch.get("text")
        if not self.use_content:
            dense = dense[:, :0]
            text = None
        return self.item_tower(batch["item_id"], batch["restaurant_id"], batch["category"], dense, text)

    @property
    def temperature(self) -> torch.Tensor:
        # Piso em 0.01: temperatura em zero satura o softmax e mata o gradiente.
        return self.log_temperature.exp().clamp(min=0.01)
