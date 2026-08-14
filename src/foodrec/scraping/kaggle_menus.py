"""Adaptador do dump publico de cardapios do Uber Eats (Kaggle).

Dataset: ahmedshahriarsakib/uber-eats-usa-restaurants-menus
  restaurants.csv       id, position, name, score, ratings, category, price_range,
                        full_address, zip_code, lat, lng
  restaurant-menus.csv  restaurant_id, category, name, description, price

O dump tem ~63k restaurantes e milhoes de itens; a amostragem abaixo reduz a algumas
dezenas com cardapio grande e diverso.

Credenciais: conta gratuita no Kaggle -> Settings -> API -> Create New Token ->
salvar em ~/.kaggle/kaggle.json (chmod 600).
"""

from __future__ import annotations

import html
import logging
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from foodrec.paths import RAW

log = logging.getLogger(__name__)

DATASET = "ahmedshahriarsakib/uber-eats-usa-restaurants-menus"
RAW_KAGGLE = RAW / "kaggle_ubereats"

# O dump traz varias categorias por virgula ("Pizza, Italian, Wings"); a primeira que
# casar define a cozinha.
CUISINE_MAP: dict[str, tuple[str, ...]] = {
    "pizza": ("pizza",),
    "hamburguer": ("burger", "fast food"),
    "japonesa": ("japanese", "sushi", "ramen", "asian"),
    "italiana": ("italian", "pasta"),
    "mexicana": ("mexican", "taco", "burrito", "latin"),
    "chinesa": ("chinese", "wok", "noodle"),
    "arabe": ("mediterranean", "middle eastern", "halal", "greek"),
    "indiana": ("indian", "curry"),
    "saudavel": ("healthy", "salad", "vegan", "vegetarian", "juice", "smoothie", "poke"),
    "padaria": ("bakery", "breakfast", "cafe", "coffee", "sandwich", "deli"),
    "doces_bolos": ("dessert", "ice cream", "sweet", "bubble tea", "donut"),
    "bar": ("bar", "wings", "pub", "american", "bbq", "steak", "seafood", "comfort food"),
}

# Grupo de captura obrigatorio: `str.extract` exige um. O dump traz "15.99 USD".
_PRICE_RE = re.compile(r"([-+]?\d*\.?\d+)")


def _download(force: bool = False) -> Path:
    """Baixa e extrai o dump. Idempotente: nao rebaixa se ja estiver em disco."""
    RAW_KAGGLE.mkdir(parents=True, exist_ok=True)
    menus_csv = RAW_KAGGLE / "restaurant-menus.csv"
    if menus_csv.exists() and not force:
        log.info("Dump ja em disco: %s", RAW_KAGGLE)
        return RAW_KAGGLE

    try:
        import kaggle  # noqa: F401  (o import ja dispara a autenticacao)
        from kaggle.api.kaggle_api_extended import KaggleApi
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Credenciais do Kaggle ausentes. Crie uma conta gratuita, va em "
            "Settings -> API -> Create New Token e salve o arquivo em ~/.kaggle/kaggle.json "
            "(chmod 600). Depois rode `make catalog` de novo."
        ) from exc

    api = KaggleApi()
    api.authenticate()
    log.info("Baixando %s (~1 GB, so na primeira vez)...", DATASET)
    api.dataset_download_files(DATASET, path=str(RAW_KAGGLE), quiet=False)

    for zf in RAW_KAGGLE.glob("*.zip"):
        with zipfile.ZipFile(zf) as z:
            z.extractall(RAW_KAGGLE)
        zf.unlink()

    if not menus_csv.exists():
        raise RuntimeError(f"restaurant-menus.csv nao encontrado apos extrair em {RAW_KAGGLE}")
    return RAW_KAGGLE


def _parse_price(series: pd.Series) -> pd.Series:
    """'$12.99 USD' -> 12.99. O dump mistura formatos e traz vazios."""
    extracted = series.astype(str).str.extract(_PRICE_RE.pattern, expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def _map_cuisine(raw: pd.Series) -> pd.Series:
    low = raw.fillna("").str.lower()
    out = pd.Series("outros", index=raw.index, dtype=object)
    # Do mais especifico para o mais generico: "American" casaria com quase tudo.
    for cuisine, needles in CUISINE_MAP.items():
        unset = out == "outros"
        if not unset.any():
            break
        hit = unset & low.apply(lambda s, n=needles: any(x in s for x in n))
        out[hit] = cuisine
    return out


def _price_tier(median_price: pd.Series) -> pd.Series:
    """Faixa 1..4 por quartil do preco mediano do cardapio.

    O dump tem `price_range` proprio, mas e majoritariamente nulo; derivar do cardapio
    e mais confiavel e nao introduz uma segunda fonte de verdade.
    """
    ranks = median_price.rank(pct=True)
    return pd.cut(ranks, [0, 0.25, 0.5, 0.75, 1.0], labels=[1, 2, 3, 4], include_lowest=True).astype(
        "int64"
    )


def load(
    n_restaurants: int = 100,
    min_items: int = 15,
    max_items: int = 200,
    price_outlier_quantile: float = 0.99,
    seed: int = 42,
    force_download: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve `(restaurants, items)` no contrato de `schema.py`."""
    root = _download(force=force_download)
    rng = np.random.default_rng(seed)

    rest = pd.read_csv(root / "restaurants.csv")
    menus = pd.read_csv(root / "restaurant-menus.csv")
    log.info("Dump bruto: %d restaurantes, %d itens", len(rest), len(menus))

    menus = menus.rename(columns={"category": "raw_category"})
    menus["price"] = _parse_price(menus["price"])

    # O dump preserva entidades HTML da origem ("BBQ Chicken &amp; Bacon"), que sem
    # desescapar entrariam no embedding textual como se fossem conteudo.
    for col in ("name", "description", "raw_category"):
        menus[col] = (
            menus[col].fillna("").astype(str).map(html.unescape).str.strip()
        )

    # Preco e feature do modelo e entra na utilidade do gerador: descartar e melhor que
    # imputar.
    menus = menus[menus["price"].notna() & (menus["price"] > 0)]
    cap = menus["price"].quantile(price_outlier_quantile)
    menus = menus[menus["price"] <= cap]
    menus = menus[menus["name"].str.len() > 1]
    menus = menus.drop_duplicates(subset=["restaurant_id", "name", "raw_category"])

    # Restaurantes com cardapio grande o suficiente para haver o que recomendar.
    sizes = menus.groupby("restaurant_id").size()
    eligible = sizes[(sizes >= min_items) & (sizes <= max_items)].index

    rest = rest[rest["id"].isin(eligible)].copy()
    rest["name"] = rest["name"].fillna("").astype(str).map(html.unescape)
    rest["cuisine"] = _map_cuisine(rest["category"])
    rest = rest[rest["cuisine"] != "outros"]

    # Estratificada por cozinha, senao a amostra vira so hamburgueria e pizzaria. Por
    # indices em vez de `groupby().apply()`, que no pandas 2.x exclui a coluna de
    # agrupamento do grupo recebido.
    per_cuisine = max(1, n_restaurants // rest["cuisine"].nunique())
    chosen: list = []
    for _, group in rest.groupby("cuisine", sort=True):
        take = min(len(group), per_cuisine)
        chosen.extend(rng.choice(group.index.to_numpy(), size=take, replace=False).tolist())
    picked = rest.loc[chosen].head(n_restaurants)

    menus = menus[menus["restaurant_id"].isin(picked["id"])]

    median_price = menus.groupby("restaurant_id")["price"].median()
    picked = picked.assign(_median_price=picked["id"].map(median_price))
    picked["price_tier"] = _price_tier(picked["_median_price"])

    restaurants = pd.DataFrame(
        {
            "restaurant_id": picked["id"].astype(str),
            "name": picked["name"].astype(str),
            "city": picked["full_address"].astype(str).str.split(",").str[-3].str.strip(),
            "cuisine": picked["cuisine"].astype(str),
            "price_tier": picked["price_tier"],
            "lat": picked["lat"].astype(float),
            "lon": picked["lng"].astype(float),
        }
    ).reset_index(drop=True)

    items = pd.DataFrame(
        {
            "item_id": (
                menus["restaurant_id"].astype(str) + "_" + menus.groupby("restaurant_id").cumcount().astype(str)
            ),
            "restaurant_id": menus["restaurant_id"].astype(str),
            "name": menus["name"],
            "description": menus["description"],
            "price": menus["price"].astype(float),
            "raw_category": menus["raw_category"],
        }
    ).reset_index(drop=True)

    log.info(
        "Catalogo: %d restaurantes, %d itens, %d cozinhas",
        len(restaurants),
        len(items),
        restaurants.cuisine.nunique(),
    )
    return restaurants, items
