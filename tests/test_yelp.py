"""Contrato do pipeline do Yelp, sem depender do dump de ~5 GB.

A validacao externa depende de um download grande e de aceite de licenca, entao quase
nunca roda e quebra em silencio. Estes testes exercitam a ligacao entre `data/yelp.py` e
o resto do sistema com um dump falso de tres negocios: nao validam os dados do Yelp,
validam que o formato produzido e o que o modelo consome.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foodrec.data.datasets import build_feature_store, encode_queries
from foodrec.data.splits import attach_history, temporal_split, to_order_queries
from foodrec.data.yelp import build_interactions, build_item_table
from foodrec.scraping.normalize import build_item_features

CITIES = ["Philadelphia", "New Orleans"]


@pytest.fixture
def businesses() -> pd.DataFrame:
    """Negocios no formato que `load_businesses` devolve (apos o parse do .json)."""
    return pd.DataFrame(
        [
            {"business_id": "b1", "name": "Joe Pizza", "city": CITIES[0], "state": "PA",
             "latitude": 39.95, "longitude": -75.17, "stars": 4.5, "review_count": 300,
             "categories": "Pizza, Restaurants", "price_tier": 2},
            {"business_id": "b2", "name": "Cajun Grill", "city": CITIES[1], "state": "LA",
             "latitude": 29.94, "longitude": -90.07, "stars": 4.0, "review_count": 150,
             "categories": "Cajun/Creole, Restaurants", "price_tier": 3},
            {"business_id": "b3", "name": "Sweet Tooth Bakery", "city": CITIES[0], "state": "PA",
             "latitude": 39.96, "longitude": -75.16, "stars": 4.2, "review_count": 90,
             "categories": "Bakeries, Desserts, Food", "price_tier": 1},
        ]
    )


@pytest.fixture
def reviews() -> pd.DataFrame:
    """Reviews suficientes para sobreviver ao K-core (>=5 por usuario e por item)."""
    rows = []
    ts = pd.Timestamp("2019-03-01 12:00")
    for u in range(6):
        for j, biz in enumerate(["b1", "b2", "b3"] * 2):
            rows.append(
                {
                    "review_id": f"r{u}_{j}",
                    "user_id": f"u{u}",
                    "business_id": biz,
                    "stars": 5.0,
                    "ts": ts + pd.Timedelta(days=7 * (u * 6 + j)),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def yelp_weather(reviews) -> pd.DataFrame:
    """Clima cobrindo TODO o periodo das reviews -- e o caso feliz."""
    ts = pd.date_range(reviews["ts"].min().floor("h"), reviews["ts"].max().ceil("h"), freq="h")
    rng = np.random.default_rng(0)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "city": city,
                    "ts": ts,
                    "temp_bucket": rng.choice(["frio", "ameno", "quente"], size=len(ts)),
                    "is_raining": rng.random(len(ts)) < 0.25,
                }
            )
            for city in CITIES
        ],
        ignore_index=True,
    )


def test_interactions_match_synthetic_schema(businesses, reviews, yelp_weather):
    """As colunas precisam ser as mesmas: o resto do pipeline nao ramifica por dataset."""
    inter = build_interactions(businesses, reviews, weather=yelp_weather)

    for col in ("user_id", "item_id", "restaurant_id", "order_id", "ts", "price",
                "hour_bucket", "temp_bucket", "dow", "is_weekend", "is_raining"):
        assert col in inter.columns, col
    assert inter["temp_bucket"].isin(["frio", "ameno", "quente"]).all()
    assert inter["ts"].is_monotonic_increasing


def test_restaurant_does_not_identify_the_item(businesses, reviews, yelp_weather):
    """O restaurante da consulta nao pode identificar o alvo.

    No Yelp o item E o restaurante, entao `restaurant_id = business_id` entrega o alvo para
    a torre de consulta: as duas torres compartilham a tabela de embedding e o modelo so
    precisa casar um vetor com ele mesmo. Isso rodou de verdade e produziu recall@1 de
    0.5525 sobre 5393 candidatos, com a popularidade no restaurante em 1.0000 exatos.

    A guarda e sobre a CARDINALIDADE, e nao sobre o valor do sentinela: qualquer
    agrupamento que sobreviva precisa juntar varios itens, senao o vazamento volta com
    outro nome.
    """
    inter = build_interactions(businesses, reviews, weather=yelp_weather)
    itens = build_item_table(businesses)

    assert (inter["restaurant_id"] != inter["item_id"]).all()
    assert itens.groupby("restaurant_id")["item_id"].nunique().min() > 1


def test_aborts_when_weather_does_not_cover_period(businesses, reviews, yelp_weather):
    """O caso perigoso: janela de clima fora do periodo das reviews.

    Sem esta guarda o join falha, tudo cai no balde neutro `ameno`, o treino roda e a
    conclusao sai "o contexto nao ajuda" -- quando na verdade nao havia contexto nenhum.
    """
    deslocado = yelp_weather.assign(ts=yelp_weather["ts"] + pd.Timedelta(days=4000))

    with pytest.raises(SystemExit, match="clima"):
        build_interactions(businesses, reviews, weather=deslocado)


def test_yelp_catalog_feeds_the_feature_store(businesses, reviews, yelp_weather, taxonomy):
    """O teste central: do dump cru ate os tensores que a torre de item consome."""
    inter = build_interactions(businesses, reviews, weather=yelp_weather)
    items = build_item_table(businesses)
    items, _ = build_item_features(
        items, taxonomy, text_model="", with_embeddings=False, price_group="city"
    )

    split = attach_history(temporal_split(inter, 0.2, 0.2), max_len=5)
    store = build_feature_store(items, split.train)

    assert store.n_items == len(items)
    assert store.item_dense.shape[0] == len(items) + 1        # linha 0 = padding
    assert store.item_category.max() >= 1                     # a taxonomia casou algo

    queries = to_order_queries(split.test)
    encoded = encode_queries(queries, store, max_len=5)
    assert encoded["context"].shape[0] == len(queries)
    assert encoded["user_id"].shape == (len(queries),)


def test_price_z_per_city_is_not_degenerate(businesses, taxonomy):
    """No Yelp o preco e normalizado por cidade, e nao por restaurante.

    O catalogo do Yelp tem um unico restaurante sentinela (ver
    `test_restaurant_does_not_identify_the_item`), entao agrupar por `restaurant_id` daria
    um grupo so e o `price_z` mediria a posicao do negocio no catalogo inteiro, misturando
    dois mercados com niveis de preco diferentes. A cidade e o agrupamento que preserva o
    significado da feature no sintetico: quao caro este item e perto dos seus vizinhos.
    """
    items = build_item_table(businesses)

    assert items["restaurant_id"].nunique() == 1

    por_cidade, _ = build_item_features(
        items, taxonomy, text_model="", with_embeddings=False, price_group="city"
    )
    assert por_cidade["price_z"].abs().sum() > 0
