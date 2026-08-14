"""Contrato do catalogo.

Toda fonte de cardapio (iFood, dump publico, curadoria manual) produz exatamente estas
duas tabelas. O resto do pipeline -- gerador sintetico, features, modelo -- so conhece
este contrato, nunca a fonte. Trocar de fonte custa um adaptador, nao uma reescrita.
"""

from __future__ import annotations

import pandas as pd

# `restaurants`: uma linha por estabelecimento.
RESTAURANT_COLUMNS: dict[str, str] = {
    "restaurant_id": "string",
    "name": "string",
    "city": "string",
    "cuisine": "string",     # cozinha canonica (pizza, japonesa, bar, ...)
    "price_tier": "int64",   # 1..4, faixa de preco do estabelecimento
    "lat": "float64",
    "lon": "float64",
}

# `items`: uma linha por item de cardapio. `raw_category` e a rotulagem da fonte,
# preservada para auditoria; a categoria canonica e derivada dela em normalize.py.
ITEM_COLUMNS: dict[str, str] = {
    "item_id": "string",
    "restaurant_id": "string",
    "name": "string",
    "description": "string",
    "price": "float64",
    "raw_category": "string",
}


class SchemaError(ValueError):
    pass


def _validate(df: pd.DataFrame, columns: dict[str, str], label: str) -> pd.DataFrame:
    missing = set(columns) - set(df.columns)
    if missing:
        raise SchemaError(f"{label}: colunas ausentes {sorted(missing)}")

    out = df[list(columns)].copy()
    for col, dtype in columns.items():
        try:
            out[col] = out[col].astype(dtype)
        except (TypeError, ValueError) as exc:
            raise SchemaError(f"{label}: coluna '{col}' nao converte para {dtype}: {exc}") from exc
    return out


def validate_restaurants(df: pd.DataFrame) -> pd.DataFrame:
    out = _validate(df, RESTAURANT_COLUMNS, "restaurants")
    if out.restaurant_id.duplicated().any():
        raise SchemaError("restaurants: restaurant_id duplicado")
    if not out.price_tier.between(1, 4).all():
        raise SchemaError("restaurants: price_tier fora de 1..4")
    return out


def validate_items(df: pd.DataFrame, restaurants: pd.DataFrame | None = None) -> pd.DataFrame:
    out = _validate(df, ITEM_COLUMNS, "items")
    if out.item_id.duplicated().any():
        raise SchemaError("items: item_id duplicado")
    if (out.price <= 0).any():
        raise SchemaError("items: preco nao-positivo")
    if restaurants is not None:
        orphans = set(out.restaurant_id) - set(restaurants.restaurant_id)
        if orphans:
            raise SchemaError(f"items: {len(orphans)} restaurant_id sem restaurante correspondente")
    return out
