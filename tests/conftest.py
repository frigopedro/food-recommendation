"""Fixtures compartilhadas.

O catalogo demo e pequeno de proposito (12 restaurantes, ~190 itens): os testes precisam
rodar em segundos, e as propriedades verificadas -- efeitos de contexto, saciedade,
concentracao -- aparecem em qualquer escala.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foodrec.config import load_config
from foodrec.paths import CONFIGS
from foodrec.scraping import demo_catalog
from foodrec.scraping.normalize import build_item_features
from foodrec.scraping.schema import validate_items, validate_restaurants


@pytest.fixture(scope="session")
def taxonomy() -> dict:
    return load_config(CONFIGS / "taxonomy.yaml")


@pytest.fixture(scope="session")
def catalog(taxonomy) -> tuple[pd.DataFrame, pd.DataFrame]:
    restaurants, items = demo_catalog.load(n_restaurants=12, seed=7)
    restaurants = validate_restaurants(restaurants)
    items = validate_items(items, restaurants)
    # `with_embeddings=False`: o modelo de texto e irrelevante para o que se testa aqui e
    # custaria alguns segundos e um download por sessao de teste.
    items, _ = build_item_features(items, taxonomy, text_model="", with_embeddings=False)
    return restaurants, items


@pytest.fixture(scope="session")
def weather(catalog) -> pd.DataFrame:
    """Clima sintetico determinista -- os testes nao devem depender de rede.

    Cobre as 3 faixas de temperatura e ambos os estados de chuva, senao as regras de
    contexto nunca disparam e os testes que as verificam ficariam vacuos.
    """
    restaurants, _ = catalog
    rng = np.random.default_rng(0)
    ts = pd.date_range("2025-08-01", "2026-07-31 23:00", freq="h")
    frames = []
    for city in restaurants["city"].unique():
        frames.append(
            pd.DataFrame(
                {
                    "city": city,
                    "ts": ts,
                    "temp_bucket": rng.choice(["frio", "ameno", "quente"], size=len(ts)),
                    "is_raining": rng.random(len(ts)) < 0.25,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def synth_cfg() -> dict:
    """Config V3 reduzido, para os testes rodarem rapido."""
    cfg = load_config(CONFIGS / "synth_v3.yaml")
    cfg["simulation"]["n_users"] = 400
    cfg["simulation"]["mean_orders_per_user"] = 14
    return cfg
