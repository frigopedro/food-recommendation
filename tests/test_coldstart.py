"""Split de cold-start de item e de restaurante.

`make_item_coldstart_split` devolve sempre um conjunto de `item_id`, inclusive no modo por
restaurante, em que contem todos os itens dos restaurantes sorteados. Os testes fixam as
duas propriedades que importam: o que sai do treino e o que o conjunto devolvido contem.
"""

from __future__ import annotations

import pandas as pd

from foodrec.eval.coldstart import make_item_coldstart_split


def _interactions(items: pd.DataFrame) -> pd.DataFrame:
    """Uma interacao por item, para tornar a contagem verificavel de cabeca."""
    return pd.DataFrame(
        {
            "user_id": [f"u{i % 7}" for i in range(len(items))],
            "item_id": items["item_id"].to_numpy(),
            "restaurant_id": items["restaurant_id"].to_numpy(),
        }
    )


def test_cold_by_restaurant_removes_whole_menus(catalog):
    """Meio cardapio frio nao testa cold-start de restaurante: testa cold-start de item."""
    _, items = catalog
    inter = _interactions(items)

    warm, cold_ids, cold_inter = make_item_coldstart_split(
        inter, items, cold_fraction=0.25, seed=7, by_restaurant=True
    )

    frios = items[items["item_id"].isin(cold_ids)]["restaurant_id"].unique()
    for r in frios:
        do_restaurante = set(items.loc[items["restaurant_id"] == r, "item_id"])
        assert do_restaurante <= set(cold_ids), (
            f"restaurante {r} entrou como frio mas parte do cardapio ficou no treino"
        )
    assert not set(warm["restaurant_id"]) & set(frios)
    assert set(cold_inter["restaurant_id"]) == set(frios)


def test_cold_ids_are_items_not_restaurants(catalog):
    """O bug do log: len(cold_ids) nao e o numero de restaurantes frios."""
    _, items = catalog
    inter = _interactions(items)

    _, cold_ids, _ = make_item_coldstart_split(
        inter, items, cold_fraction=0.25, seed=7, by_restaurant=True
    )

    n_restaurantes = items["restaurant_id"].nunique()
    n_frios = items[items["item_id"].isin(cold_ids)]["restaurant_id"].nunique()

    assert n_frios == round(0.25 * n_restaurantes)
    # A distincao que o log confundia: ha muito mais itens frios que restaurantes frios.
    assert len(cold_ids) > n_frios
    assert set(cold_ids) <= set(items["item_id"])


def test_cold_by_item_never_empties_a_restaurant(catalog):
    """No modo por item, os frios se espalham -- nenhum cardapio some inteiro do treino."""
    _, items = catalog
    inter = _interactions(items)

    warm, cold_ids, _ = make_item_coldstart_split(
        inter, items, cold_fraction=0.15, seed=7, by_restaurant=False
    )

    assert len(cold_ids) == round(0.15 * len(items))
    assert warm["restaurant_id"].nunique() == items["restaurant_id"].nunique()


def test_cold_items_leave_training_but_stay_in_catalog(catalog):
    """Um prato recem-cadastrado existe no cardapio; so nunca foi pedido."""
    _, items = catalog
    inter = _interactions(items)

    warm, cold_ids, _ = make_item_coldstart_split(
        inter, items, cold_fraction=0.15, seed=7, by_restaurant=False
    )

    assert not set(warm["item_id"]) & set(cold_ids)
    assert set(cold_ids) <= set(items["item_id"])
