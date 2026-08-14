"""Pipeline do Yelp Open Dataset, usado como validacao externa.

Dados reais, entao um ganho aqui nao pode ser atribuido a circularidade do gerador.
A limitacao a declarar no relatorio e que no Yelp o item e o restaurante, e nao o prato:
valida a arquitetura e as features contextuais, nao a granularidade do Comies.

Obtencao: https://www.yelp.com/dataset (gratuito para uso academico, exige aceite de
licenca). Descompactar os .json em data/raw/yelp/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from foodrec.config import load_config
from foodrec.paths import CONFIGS, PROCESSED, RAW_YELP

log = logging.getLogger(__name__)

RESTAURANT_CATEGORIES = ("Restaurants", "Food")

# O modelo de texto sai do config do catalogo, nao de uma constante local: os dois
# datasets precisam compartilhar o mesmo espaco vetorial.
CATALOG_CONFIG = CONFIGS / "catalog.yaml"


def _read_jsonl(path: Path, columns: list[str], chunk: int = 200_000) -> pd.DataFrame:
    """Le os .json do Yelp (um objeto por linha) mantendo so as colunas necessarias.

    O arquivo de reviews tem ~7M linhas; carregar tudo com json.load estoura a memoria.
    """
    rows, frames = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            rows.append({c: obj.get(c) for c in columns})
            if len(rows) >= chunk:
                frames.append(pd.DataFrame(rows))
                rows = []
    if rows:
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def load_businesses(root: Path = RAW_YELP, cities: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Negocios de comida, opcionalmente restritos a algumas cidades."""
    df = _read_jsonl(
        root / "yelp_academic_dataset_business.json",
        ["business_id", "name", "city", "state", "latitude", "longitude",
         "stars", "review_count", "categories", "attributes"],
    )

    cats = df["categories"].fillna("")
    df = df[cats.str.contains("|".join(RESTAURANT_CATEGORIES), case=False, na=False)]

    if cities:
        df = df[df["city"].isin(cities)]

    # Faixa de preco vem aninhada em `attributes`.
    def price_range(attrs) -> int:
        if isinstance(attrs, dict):
            v = attrs.get("RestaurantsPriceRange2")
            if v not in (None, "None"):
                try:
                    return int(str(v).strip("u'\""))
                except ValueError:
                    return 0
        return 0

    df["price_tier"] = df["attributes"].apply(price_range)
    return df.drop(columns=["attributes"]).reset_index(drop=True)


def load_reviews(root: Path = RAW_YELP, business_ids: set[str] | None = None) -> pd.DataFrame:
    df = _read_jsonl(
        root / "yelp_academic_dataset_review.json",
        ["review_id", "user_id", "business_id", "stars", "date"],
    )
    if business_ids is not None:
        df = df[df["business_id"].isin(business_ids)]
    df["ts"] = pd.to_datetime(df["date"])
    return df.drop(columns=["date"]).reset_index(drop=True)


def build_interactions(
    businesses: pd.DataFrame,
    reviews: pd.DataFrame,
    min_stars: float = 4.0,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
    weather: pd.DataFrame | None = None,
    min_weather_coverage: float = 0.90,
) -> pd.DataFrame:
    """Interacoes implicitas com contexto real, no mesmo esquema do dataset sintetico.

    Uma review >= `min_stars` conta como interacao positiva. O corte K-core e necessario
    porque usuarios com uma unica review nao tem historico para o split temporal separar.
    """
    df = reviews[reviews["stars"] >= min_stars].copy()

    # K-core iterativo: remover usuarios altera a contagem de itens e vice-versa, entao um
    # unico passe deixa entidades abaixo do limiar.
    for _ in range(10):
        before = len(df)
        u_counts = df["user_id"].value_counts()
        df = df[df["user_id"].isin(u_counts[u_counts >= min_user_interactions].index)]
        i_counts = df["business_id"].value_counts()
        df = df[df["business_id"].isin(i_counts[i_counts >= min_item_interactions].index)]
        if len(df) == before:
            break

    biz = businesses.set_index("business_id")
    df["city"] = df["business_id"].map(biz["city"])

    # Os mesmos campos de contexto do gerador sintetico, para o FeatureStore e o modelo
    # servirem aos dois datasets sem ramo condicional.
    from foodrec.synth.context import DOW_NAMES, hour_bucket

    df["hour"] = df["ts"].dt.hour
    df["hour_bucket"] = df["hour"].apply(hour_bucket)
    df["dow"] = df["ts"].dt.dayofweek.map(dict(enumerate(DOW_NAMES)))
    df["is_weekend"] = df["ts"].dt.dayofweek >= 5

    if weather is not None:
        wx = weather.set_index(["city", "ts"])
        key = pd.MultiIndex.from_arrays([df["city"], df["ts"].dt.floor("h")])
        df["temp_bucket"] = wx["temp_bucket"].reindex(key).to_numpy()
        df["is_raining"] = wx["is_raining"].reindex(key).to_numpy()
    else:
        df["temp_bucket"] = np.nan
        df["is_raining"] = np.nan

    # Sem esta checagem, uma janela historica que nao cobre o periodo das reviews faria
    # todo o dataset cair no balde neutro e a conclusao seria "clima nao ajuda".
    coverage = float(df["temp_bucket"].notna().mean()) if len(df) else 0.0
    log.info("cobertura de clima real: %.1f%% das interacoes", 100 * coverage)
    if coverage < min_weather_coverage:
        raise SystemExit(
            f"Apenas {100 * coverage:.1f}% das interacoes casaram com o clima "
            f"(minimo {100 * min_weather_coverage:.0f}%). Causa usual: a janela de "
            f"`weather_yelp.yaml` nao cobre o periodo das reviews "
            f"({df['ts'].min().date()} a {df['ts'].max().date()}), ou as cidades coletadas "
            "nao sao as mesmas do filtro `--cities`. Sem clima real a validacao externa "
            "nao testa a hipotese de contexto -- corrija antes de treinar."
        )

    # Balde neutro em vez de NaN, que propagaria para os tensores de feature.
    df["temp_bucket"] = df["temp_bucket"].fillna("ameno")
    df["is_raining"] = df["is_raining"].fillna(False).astype(bool)

    # Uma review = um pedido de um item, no esquema de order_id do sintetico.
    df["order_id"] = df["review_id"]
    df["item_id"] = df["business_id"]
    # Restaurante sentinela para evitar vazamento: aqui o item e o restaurante, entao
    # `restaurant_id = business_id` poria o alvo dentro da propria consulta. Sem estrutura
    # intra-restaurante, so o protocolo global e avaliado.
    df["restaurant_id"] = "yelp"
    df["price"] = df["business_id"].map(biz["price_tier"]).fillna(2).astype(float)
    df["position_in_order"] = 0

    return df[
        ["user_id", "item_id", "restaurant_id", "order_id", "ts", "position_in_order",
         "price", "city", "dow", "hour", "hour_bucket", "temp_bucket", "is_weekend", "is_raining"]
    ].sort_values("ts").reset_index(drop=True)


def build_item_table(businesses: pd.DataFrame) -> pd.DataFrame:
    """Tabela de itens no contrato do catalogo. Aqui o item e o restaurante.

    `category` recebe a primeira categoria do Yelp como proxy: nao ha pratos.
    """
    df = businesses.copy()
    df["item_id"] = df["business_id"]
    # Mesmo sentinela das interacoes; ver `build_interactions`.
    df["restaurant_id"] = "yelp"
    df["name"] = df["name"].fillna("")
    df["description"] = df["categories"].fillna("")
    df["price"] = df["price_tier"].replace(0, 2).astype(float)
    df["raw_category"] = df["categories"].fillna("").str.split(",").str[0].str.strip()
    return df[["item_id", "restaurant_id", "name", "description", "price", "raw_category",
               "city", "latitude", "longitude", "stars", "review_count"]]


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Prepara o Yelp Open Dataset")
    parser.add_argument("--config", default=str(CONFIGS / "yelp.yaml"))
    parser.add_argument("--no-embeddings", action="store_true", help="pula o modelo de texto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cities = list(cfg["target"]["cities"])
    f = cfg["filters"]

    if not (RAW_YELP / "yelp_academic_dataset_business.json").exists():
        raise SystemExit(
            f"Dump do Yelp nao encontrado em {RAW_YELP}. Baixe em https://www.yelp.com/dataset "
            "(gratuito para uso academico), descompacte os .json nesse diretorio e rode de novo."
        )

    businesses = load_businesses(cities=tuple(cities))
    log.info("negocios de comida em %s: %d", cities, len(businesses))

    reviews = load_reviews(business_ids=set(businesses["business_id"]))
    log.info("reviews: %d", len(reviews))

    # Antes do K-core: filtrar depois deixaria entidades abaixo do limiar.
    span = (reviews["ts"] >= pd.Timestamp(f["start_date"])) & (
        reviews["ts"] <= pd.Timestamp(f["end_date"])
    )
    log.info("reviews em %s..%s: %d de %d", f["start_date"], f["end_date"], int(span.sum()), len(reviews))
    reviews = reviews[span]

    weather_path = PROCESSED / "weather_yelp.parquet"
    weather = pd.read_parquet(weather_path) if weather_path.exists() else None
    if weather is None:
        log.warning("clima ausente; rode `make weather-yelp` antes desta etapa")

    interactions = build_interactions(
        businesses,
        reviews,
        min_stars=f["min_stars"],
        min_user_interactions=f["min_user_interactions"],
        min_item_interactions=f["min_item_interactions"],
        weather=weather,
        min_weather_coverage=f["min_weather_coverage"],
    )
    items = build_item_table(businesses[businesses["business_id"].isin(interactions["item_id"])])

    # Reusa o enriquecimento do catalogo sintetico para a torre de item ver a mesma
    # parametrizacao nos dois datasets. `price_group="city"` porque normalizar por
    # `restaurant_id` daria um grupo por linha e um `price_z` sempre zero.
    from foodrec.scraping.normalize import build_item_features

    catalog_cfg = load_config(CATALOG_CONFIG)
    items, emb = build_item_features(
        items,
        load_config(CONFIGS / "taxonomy.yaml"),
        text_model=catalog_cfg["features"]["text_model"],
        text_batch_size=catalog_cfg["features"]["text_batch_size"],
        with_embeddings=not args.no_embeddings,
        price_group="city",
    )

    out = PROCESSED / "yelp"
    out.mkdir(parents=True, exist_ok=True)
    interactions.to_parquet(out / "interactions.parquet", index=False)
    items.to_parquet(out / "items.parquet", index=False)
    if emb is not None:
        np.save(out / "item_text_emb.npy", emb)

    log.info("interacoes %d | usuarios %d | itens %d | %s -> %s",
             len(interactions), interactions.user_id.nunique(), interactions.item_id.nunique(),
             interactions.ts.min().date(), interactions.ts.max().date())
    log.info("categorias:\n%s", items.category.value_counts())


if __name__ == "__main__":
    main()
