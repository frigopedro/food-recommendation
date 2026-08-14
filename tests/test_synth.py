"""Checagens de sanidade do gerador sintetico.

Verificam que as regras do gerador estao de fato nos dados; o oracle verifica que elas
nao sao trivialmente recuperaveis. Se algum falhar, nenhum numero derivado dos dados
significa nada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foodrec.synth.simulator import gini, simulate
from foodrec.synth.taste import ARCHETYPE_NAMES


@pytest.fixture(scope="module")
def generated(catalog, weather, synth_cfg):
    restaurants, items = catalog
    rng = np.random.default_rng(synth_cfg["seed"])
    interactions, world = simulate(items, restaurants, weather, synth_cfg, rng)
    return interactions, world, items


def test_generates_plausible_volume(generated, synth_cfg):
    interactions, world, _ = generated
    assert len(interactions) > 1000
    # Nem todo usuario precisa aparecer, mas a maioria esmagadora sim.
    assert interactions.user_id.nunique() >= 0.95 * synth_cfg["simulation"]["n_users"]
    assert interactions.ts.is_monotonic_increasing


def test_basket_produces_multi_item_orders(generated):
    """Complementaridade de cesta so existe se os pedidos tiverem mais de um item."""
    interactions, _, _ = generated
    per_order = interactions.groupby("order_id").size()
    assert per_order.mean() > 1.5
    assert (per_order > 1).mean() > 0.5


def test_popularity_is_concentrated_but_not_degenerate(generated):
    """Gini na faixa em que a baseline de popularidade e competidor real.

    Baixo demais -> popularidade artificialmente fraca, ganho do modelo inflado.
    Alto demais  -> todo mundo pede o mesmo item e a tarefa vira trivial POR popularidade.
    """
    interactions, _, _ = generated
    g = gini(interactions.item_id.value_counts().to_numpy())
    assert 0.30 < g < 0.75, f"Gini={g:.3f} fora da faixa util"


def test_context_rule_beer_on_hot_weekend_nights(generated):
    """A regra-assinatura do dataset tem de ser visivel nos dados gerados.

    Se este teste falhar, as features de contexto nao tem sinal para o modelo capturar e
    toda a tese sobre recomendacao sensivel a contexto fica sem base empirica.
    """
    interactions, _, items = generated
    alcoholic = set(items.loc[items["attr_alcoolico"], "item_id"])
    if not alcoholic:
        pytest.skip("catalogo de teste sem itens alcoolicos")

    is_alc = interactions.item_id.isin(alcoholic)
    fires = (
        interactions.hour_bucket.isin(["jantar", "madrugada"])
        & (interactions.temp_bucket == "quente")
        & interactions.is_weekend
    )
    share_when_fires = is_alc[fires].mean()
    share_otherwise = is_alc[~fires].mean()
    assert share_when_fires > 1.5 * share_otherwise, (
        f"alcoolicos: {share_when_fires:.3f} quando a regra dispara vs "
        f"{share_otherwise:.3f} caso contrario -- efeito ausente"
    )


def test_context_rule_no_alcohol_at_weekday_lunch(generated):
    """Regra de peso NEGATIVO: almoco de dia util deprime alcoolicos."""
    interactions, _, items = generated
    alcoholic = set(items.loc[items["attr_alcoolico"], "item_id"])
    if not alcoholic:
        pytest.skip("catalogo de teste sem itens alcoolicos")

    is_alc = interactions.item_id.isin(alcoholic)
    lunch = (interactions.hour_bucket == "almoco") & ~interactions.is_weekend
    assert is_alc[lunch].mean() < is_alc[~lunch].mean()


def test_hot_food_when_cold_and_raining(generated):
    interactions, _, items = generated
    hot = set(items.loc[items["attr_quente"], "item_id"])
    if not hot:
        pytest.skip("catalogo de teste sem itens quentes")

    is_hot = interactions.item_id.isin(hot)
    fires = (interactions.temp_bucket == "frio") & interactions.is_raining
    assert is_hot[fires].mean() > is_hot[~fires].mean()


def test_archetypes_drive_consumption(generated):
    """Usuarios dominados pelo arquetipo vegetariano consomem mais itens vegetarianos.

    Valida que o espaco latente carrega a semantica dos arquetipos ate o comportamento
    observado -- ou seja, que a preferencia gerada nao e ruido puro.
    """
    interactions, world, items = generated
    veg_items = set(items.loc[items["attr_vegetariano"], "item_id"])
    if not veg_items:
        pytest.skip("catalogo de teste sem itens vegetarianos")

    k = ARCHETYPE_NAMES.index("vegetariano")
    veg_weight = pd.Series(world.archetype_weights[:, k], index=world.user_ids)

    per_user = interactions.assign(is_veg=interactions.item_id.isin(veg_items)).groupby("user_id")[
        "is_veg"
    ].mean()
    aligned = veg_weight.reindex(per_user.index)

    top = per_user[aligned >= aligned.quantile(0.8)].mean()
    bottom = per_user[aligned <= aligned.quantile(0.2)].mean()
    assert top > bottom, f"veg share: topo {top:.3f} vs base {bottom:.3f}"


def test_satiation_suppresses_immediate_repeats(generated):
    """Saciedade: repetir o mesmo item no dia seguinte deve ser mais raro que semanas depois."""
    interactions, _, _ = generated
    df = interactions.sort_values(["user_id", "item_id", "ts"])
    gaps = df.groupby(["user_id", "item_id"])["ts"].diff().dt.total_seconds() / 86400.0
    gaps = gaps.dropna()
    if len(gaps) < 50:
        pytest.skip("repeticoes insuficientes na amostra de teste")

    # A meia-vida da saciedade e 21 dias, entao intervalos curtos devem ser sub-representados
    # em relacao a longos.
    assert (gaps < 3).mean() < (gaps > 21).mean()


def test_mechanism_flags_actually_disable(catalog, weather, synth_cfg):
    """V1 (tudo desligado) nao pode ter cesta nem efeito de contexto.

    Se as flags nao desligarem de fato, a ablacao V1/V2/V3 do relatorio nao mede nada.
    """
    restaurants, items = catalog
    cfg = {**synth_cfg, "mechanisms": dict.fromkeys(synth_cfg["mechanisms"], False)}
    rng = np.random.default_rng(1)
    interactions, _ = simulate(items, restaurants, weather, cfg, rng)

    # Sem complementaridade -> todo pedido tem exatamente 1 item.
    assert interactions.groupby("order_id").size().max() == 1

    # Sem regras de contexto -> a proporcao de alcoolicos nao muda com o contexto.
    alcoholic = set(items.loc[items["attr_alcoolico"], "item_id"])
    if alcoholic:
        is_alc = interactions.item_id.isin(alcoholic)
        fires = (
            interactions.hour_bucket.isin(["jantar", "madrugada"])
            & (interactions.temp_bucket == "quente")
            & interactions.is_weekend
        )
        if fires.sum() > 100 and (~fires).sum() > 100:
            assert abs(is_alc[fires].mean() - is_alc[~fires].mean()) < 0.05


def test_gini_helper():
    assert gini(np.ones(10)) == pytest.approx(0.0, abs=1e-9)          # perfeita igualdade
    assert gini(np.array([0, 0, 0, 100.0])) > 0.7                     # concentracao extrema
    assert gini(np.array([])) == 0.0
