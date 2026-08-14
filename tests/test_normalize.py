"""Testes da normalizacao do catalogo.

A taxonomia e a base do gerador sintetico: se 'Draft Beer' nao vira `bebida_alcoolica`,
o efeito de contexto 'cerveja em noite quente de sexta' nunca se materializa nos dados e
todo o experimento perde o sinal que ele deveria medir.
"""

from __future__ import annotations

import pandas as pd
import pytest

from foodrec.config import load_config
from foodrec.paths import CONFIGS
from foodrec.scraping.normalize import (
    assign_category,
    build_item_features,
    extract_attributes,
    normalize_text,
)


@pytest.fixture(scope="module")
def taxonomy() -> dict:
    return load_config(CONFIGS / "taxonomy.yaml")


def test_normalize_text_strips_accents_and_punctuation():
    assert normalize_text("Açaí c/ Granola!") == "acai c  granola "
    assert normalize_text("PIZZA - Calabresa") == "pizza   calabresa"


@pytest.mark.parametrize(
    ("raw_category", "name", "expected"),
    [
        ("Drinks", "Draft Beer", "bebida_alcoolica"),
        ("Bebidas", "Cerveja Heineken", "bebida_alcoolica"),
        ("Beverages", "Fresh Orange Juice", "bebida_nao_alcoolica"),
        ("Desserts", "New York Cheesecake", "sobremesa"),
        ("Appetizers", "Mozzarella Sticks", "entrada"),
        ("Sides", "French Fries", "acompanhamento"),
        ("Burgers", "Double Bacon Burger", "lanche"),
        ("Entrees", "Grilled Salmon", "prato_principal"),
        ("Family Meal Deal", "Bucket for 4", "combo"),
        # Rotulo inutil da fonte: a decisao tem de vir do nome do item.
        ("Most Popular", "Chocolate Brownie", "sobremesa"),
        ("Popular Items", "Margherita Pizza", "lanche"),
        # Nada casa em lugar nenhum -> default.
        ("", "Item 42", "prato_principal"),
    ],
)
def test_assign_category(raw_category, name, expected, taxonomy):
    assert assign_category(raw_category, name, taxonomy) == expected


@pytest.mark.parametrize(
    ("raw_category", "name", "expected"),
    [
        # Refinamento DENTRO da familia de bebidas: o nome e mais especifico que a secao.
        ("Drinks", "Draft Beer", "bebida_alcoolica"),
        ("Bebidas", "Cerveja Artesanal IPA", "bebida_alcoolica"),
        ("Beverages", "House Red Wine", "bebida_alcoolica"),
        # FORA da familia a secao vence, mesmo com o nome casando outra categoria.
        # Estes sao os casos que uma busca ingenua no texto concatenado erraria.
        ("Desserts", "Coffee Cake", "sobremesa"),
        ("Desserts", "Beer Battered Donut", "sobremesa"),
        ("Appetizers", "Beer Cheese Dip", "entrada"),
        ("Sides", "Wine Braised Mushrooms", "acompanhamento"),
    ],
)
def test_section_vs_name_precedence(raw_category, name, expected, taxonomy):
    assert assign_category(raw_category, name, taxonomy) == expected


def test_attributes_positive_detection(taxonomy):
    attrs = extract_attributes("Spicy Buffalo Wings with jalapeno, deep fried", taxonomy["attributes"])
    assert attrs["attr_picante"]
    assert attrs["attr_frito"]
    assert not attrs["attr_doce"]


def test_attribute_exclude_rules_prevent_false_positives(taxonomy):
    """As regras `exclude` sao o que separa atributo real de casamento ingenuo."""
    # "salad" dispara vegetariano, mas grilled chicken o desqualifica.
    assert not extract_attributes("Garden Salad with grilled chicken", taxonomy["attributes"])[
        "attr_vegetariano"
    ]
    assert extract_attributes("Garden Salad with tofu", taxonomy["attributes"])["attr_vegetariano"]

    # "non alcoholic beer" e "root beer" nao sao bebidas alcoolicas.
    assert not extract_attributes("Non alcoholic beer", taxonomy["attributes"])["attr_alcoolico"]
    assert not extract_attributes("Root beer float", taxonomy["attributes"])["attr_alcoolico"]
    assert extract_attributes("Draft IPA beer", taxonomy["attributes"])["attr_alcoolico"]


def test_price_z_is_relative_to_restaurant(taxonomy):
    """O mesmo preco absoluto deve ser 'caro' num cardapio barato e 'barato' num caro."""
    items = pd.DataFrame(
        {
            "item_id": [f"i{i}" for i in range(6)],
            "restaurant_id": ["barato"] * 3 + ["caro"] * 3,
            "name": ["Burger", "Fries", "Steak", "Burger", "Fries", "Steak"],
            "description": [""] * 6,
            "price": [10.0, 20.0, 30.0, 30.0, 60.0, 90.0],
            "raw_category": ["Main"] * 6,
        }
    )
    out, emb = build_item_features(items, taxonomy, text_model="", with_embeddings=False)

    assert emb is None
    # R$30 e o item mais caro do restaurante barato e o mais barato do caro.
    z_barato = out.loc[(out.restaurant_id == "barato") & (out.price == 30.0), "price_z"].item()
    z_caro = out.loc[(out.restaurant_id == "caro") & (out.price == 30.0), "price_z"].item()
    assert z_barato > 0 > z_caro

    # price_rank e percentil dentro do restaurante, entao ambos os cardapios cobrem (0, 1].
    for rid in ("barato", "caro"):
        ranks = out.loc[out.restaurant_id == rid, "price_rank"]
        assert ranks.min() == pytest.approx(1 / 3)
        assert ranks.max() == pytest.approx(1.0)


def test_single_item_restaurant_has_zero_price_z(taxonomy):
    """std=0 nao pode virar NaN e contaminar as features do modelo."""
    items = pd.DataFrame(
        {
            "item_id": ["only"],
            "restaurant_id": ["r1"],
            "name": ["Solo Dish"],
            "description": [""],
            "price": [25.0],
            "raw_category": ["Main"],
        }
    )
    out, _ = build_item_features(items, taxonomy, text_model="", with_embeddings=False)
    assert out["price_z"].item() == 0.0
    assert out["price_z"].notna().all()
