"""Normalizacao do catalogo: taxonomia, atributos latentes, preco relativo e embeddings.

Roda depois de qualquer adaptador de `sources.py` e produz o catalogo final consumido
pelo gerador sintetico e pela torre de item.

O embedding textual e o mecanismo de cold-start de item: um prato recem-cadastrado nao
tem `item_id` treinado, mas tem nome e descricao.
"""

from __future__ import annotations

import argparse
import logging
import unicodedata

import numpy as np
import pandas as pd

from foodrec.config import load_config
from foodrec.paths import CONFIGS, PROCESSED, ensure_dirs
from foodrec.scraping.schema import validate_items, validate_restaurants
from foodrec.scraping.sources import get_source

log = logging.getLogger(__name__)


def normalize_text(s: str) -> str:
    """Minuscula, sem acento, pontuacao virando espaco.

    Sem acento porque o catalogo mistura fontes com e sem acentuacao correta, e
    'acai'/'açaí' precisam casar com a mesma regra da taxonomia.
    """
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    return "".join(c if c.isalnum() else " " for c in s)


def _first_match(haystack: str, categories: dict[str, list[str]]) -> str | None:
    if not haystack.strip():
        return None
    for canonical, needles in categories.items():
        if any(n in haystack for n in needles):
            return canonical
    return None


def assign_category(raw_category: str, name: str, taxonomy: dict) -> str:
    """Categoria canonica combinando a secao da fonte com o nome do item.

    A secao e o sinal primario, mas e grosseira ("Drinks", "Most Popular") e as vezes
    inutil. O nome do item e especifico. A regra de conciliacao:

      - secao nao casa nada  -> usa o nome;
      - discordam            -> a secao vence, exceto quando as duas categorias estao na
                                mesma `refinement_family`, caso em que o nome refina.

    A excecao faz 'Draft Beer' na secao 'Drinks' virar bebida alcoolica sem fazer
    'Coffee Cake' na secao 'Desserts' virar bebida.
    """
    categories = taxonomy["canonical_categories"]
    from_raw = _first_match(normalize_text(raw_category), categories)
    from_name = _first_match(normalize_text(name), categories)

    if from_raw is None:
        return from_name or taxonomy["default_category"]
    if from_name is None or from_name == from_raw:
        return from_raw

    for family in taxonomy.get("refinement_families", []):
        if from_raw in family and from_name in family:
            return from_name
    return from_raw


def extract_attributes(text: str, attributes: dict) -> dict[str, bool]:
    """Atributos binarios por regra include/exclude sobre o texto normalizado."""
    hay = normalize_text(text)
    out: dict[str, bool] = {}
    for attr, rules in attributes.items():
        hit = any(n in hay for n in rules.get("include", []))
        if hit and any(n in hay for n in rules.get("exclude", [])):
            hit = False
        out[f"attr_{attr}"] = hit
    return out


def embed_texts(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    """Embeddings de sentenca para nome+descricao dos itens.

    Modelo multilingue de proposito: o catalogo atual e em ingles, o Yelp tambem, mas um
    export futuro do Comies sera em portugues -- o mesmo espaco vetorial precisa servir aos
    tres sem retreinar nada.
    """
    from sentence_transformers import SentenceTransformer

    log.info("Carregando modelo de texto %s", model_name)
    model = SentenceTransformer(model_name)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return emb.astype(np.float32)


def build_item_features(
    items: pd.DataFrame,
    taxonomy: dict,
    text_model: str,
    text_batch_size: int = 64,
    with_embeddings: bool = True,
    price_group: str = "restaurant_id",
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Catalogo enriquecido + matriz de embeddings alinhada por linha.

    `price_group` e a chave sobre a qual o preco e normalizado. O padrao e o restaurante,
    que e o certo para um cardapio. No Yelp, porem, o "item" E o restaurante -- cada grupo
    teria um unico elemento, o desvio-padrao seria zero e `price_z` sairia constante,
    entregando uma feature morta ao modelo. La a chave e a cidade.
    """
    out = items.copy()

    out["category"] = [
        assign_category(rc, nm, taxonomy)
        for rc, nm in zip(out["raw_category"], out["name"], strict=True)
    ]

    blob = (out["name"].fillna("") + " " + out["description"].fillna("")).tolist()
    attr_rows = [extract_attributes(t, taxonomy["attributes"]) for t in blob]
    out = pd.concat([out, pd.DataFrame(attr_rows, index=out.index)], axis=1)

    # Preco relativo ao proprio restaurante: um prato de R$60 e caro numa pizzaria e
    # barato num restaurante fino -- o valor absoluto sozinho engana o modelo.
    grp = out.groupby(price_group)["price"]
    mean, std = grp.transform("mean"), grp.transform("std").fillna(0.0)
    out["price_z"] = np.where(std > 0, (out["price"] - mean) / std, 0.0)
    out["price_rank"] = grp.rank(pct=True)
    out["log_price"] = np.log1p(out["price"])

    embeddings = embed_texts(blob, text_model, text_batch_size) if with_embeddings else None
    return out, embeddings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Constroi o catalogo normalizado de itens")
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", default="kaggle_ubereats")
    parser.add_argument("--no-embeddings", action="store_true", help="pula o modelo de texto")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    taxonomy = load_config(CONFIGS / "taxonomy.yaml")

    restaurants, items = get_source(args.source)(
        n_restaurants=cfg["target"]["max_restaurants"],
        min_items=cfg["target"]["min_items_per_restaurant"],
        price_outlier_quantile=cfg["features"]["price_outlier_quantile"],
        seed=cfg["seed"],
    )
    restaurants = validate_restaurants(restaurants)
    items = validate_items(items, restaurants)

    items, emb = build_item_features(
        items,
        taxonomy,
        text_model=cfg["features"]["text_model"],
        text_batch_size=cfg["features"]["text_batch_size"],
        with_embeddings=not args.no_embeddings,
    )

    restaurants.to_parquet(PROCESSED / "restaurants.parquet", index=False)
    items.to_parquet(PROCESSED / "items.parquet", index=False)
    if emb is not None:
        np.save(PROCESSED / "item_text_emb.npy", emb)

    log.info("Catalogo salvo em %s", PROCESSED)
    log.info("Categorias:\n%s", items.category.value_counts())
    attr_cols = [c for c in items.columns if c.startswith("attr_")]
    log.info("Prevalencia de atributos:\n%s", items[attr_cols].mean().sort_values(ascending=False))


if __name__ == "__main__":
    main()
