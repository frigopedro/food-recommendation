"""kNN de conteudo: recomendar o parecido com o que a pessoa ja pediu.

Uma matriz de features desalinhada por uma posicao nao levanta excecao: produz
recomendacoes plausiveis e metricas piores. Os testes fixam as duas propriedades que
sustentam o metodo -- a similaridade atravessa a fronteira do restaurante, e o item volta
indexado pelo codigo certo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foodrec.models.baselines import ContentKNN

# 4 itens, 2 restaurantes. Os codigos comecam em 1 -- o 0 e padding.
#   1: hamburguer no restaurante A      3: hamburguer no restaurante B (nome diferente)
#   2: salada no restaurante A          4: sobremesa no restaurante B
ITEM_INDEX = {"burger_a": 1, "salada_a": 2, "smash_b": 3, "doce_b": 4}
N = 5

# [é_lanche, é_frito, é_leve, é_doce]
FEATS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],   # codigo 0: padding
        [1.0, 1.0, 0.0, 0.0],   # burger_a
        [0.0, 0.0, 1.0, 0.0],   # salada_a
        [1.0, 1.0, 0.0, 0.0],   # smash_b  -- mesmo conteudo do burger_a
        [0.0, 0.0, 0.0, 1.0],   # doce_b
    ],
    dtype=np.float32,
)

TRAIN = pd.DataFrame({"item_id": ["burger_a"] * 3 + ["doce_b"] * 9})


def _scorer(aggregate: str = "max") -> ContentKNN:
    # `standardize=False`: com 4 itens de brinquedo a padronizacao por coluna distorce as
    # indicadoras. O que se testa aqui e a similaridade, nao o pre-processamento.
    return ContentKNN(
        FEATS, ITEM_INDEX, N, TRAIN, name="content_knn", aggregate=aggregate, standardize=False
    )


def test_recommends_same_dish_in_another_restaurant():
    """O caso que motiva o metodo: mesmo hamburguer, nome de marketing diferente."""
    q = pd.DataFrame({"history": [["burger_a"]]})
    scores = _scorer().score_all(q, N)[0]

    assert scores[ITEM_INDEX["smash_b"]] > scores[ITEM_INDEX["salada_a"]]
    assert scores[ITEM_INDEX["smash_b"]] > scores[ITEM_INDEX["doce_b"]]


def test_repetition_is_allowed_by_default():
    """Repetir o pedido e o comportamento tipico em comida, nao um erro a evitar.

    55,5% das consultas de teste tem como alvo um item ja presente no historico. Suprimir
    o casamento do item consigo mesmo -- reflexo vindo de recomendacao de filme -- afunda
    o alvo mais provavel em metade das consultas.
    """
    q = pd.DataFrame({"history": [["burger_a"]]})
    scores = _scorer().score_all(q, N)[0]
    assert scores[ITEM_INDEX["burger_a"]] == pytest.approx(1.0, abs=1e-5)


def test_exclude_history_sinks_past_orders():
    """O modo de descoberta continua disponivel, so nao e o default."""
    q = pd.DataFrame({"history": [["burger_a"]]})
    s = ContentKNN(
        FEATS, ITEM_INDEX, N, TRAIN, standardize=False, exclude_history=True
    ).score_all(q, N)[0]
    assert s[ITEM_INDEX["burger_a"]] == pytest.approx(-1.0)
    assert s[ITEM_INDEX["smash_b"]] > s[ITEM_INDEX["burger_a"]]


def test_empty_history_falls_back_to_popularity():
    """Zeros deixariam o ranking arbitrario justamente na fatia de cold-start."""
    q = pd.DataFrame({"history": [[]]})
    scores = _scorer().score_all(q, N)[0]
    assert scores[ITEM_INDEX["doce_b"]] > scores[ITEM_INDEX["burger_a"]]


def test_max_and_mean_disagree_on_varied_history():
    """`max` acha o melhor casamento; `mean` puxa para o centroide do gosto.

    Com historico {hamburguer, doce}, o outro hamburguer casa perfeitamente com uma metade
    e nada com a outra. Sob `max` ele ganha da salada; a distincao entre as agregacoes so
    e interessante porque elas de fato ordenam diferente.
    """
    q = pd.DataFrame({"history": [["burger_a", "doce_b"]]})
    por_max = _scorer("max").score_all(q, N)[0]
    por_mean = _scorer("mean").score_all(q, N)[0]

    assert por_max[ITEM_INDEX["smash_b"]] > por_max[ITEM_INDEX["salada_a"]]
    assert not np.allclose(por_max, por_mean)


def test_misaligned_matrix_raises_explicitly():
    """Uma linha a menos desloca todos os codigos e degrada a metrica em silencio."""
    with pytest.raises(ValueError, match="catalogo"):
        ContentKNN(FEATS[:-1], ITEM_INDEX, N, TRAIN)


def test_invalid_aggregation_is_rejected():
    with pytest.raises(ValueError, match="aggregate"):
        ContentKNN(FEATS, ITEM_INDEX, N, TRAIN, aggregate="soma")


def test_standardization_prevents_price_from_drowning_content():
    """Uma coluna de escala grande nao inverte o ranking, ela o achata.

    Com preco em dezenas contra indicadoras 0/1, os vetores ficam quase paralelos ao eixo
    do preco e os cossenos colapsam para perto de 1. A ordem se mantem, mas a margem
    entre um casamento bom e um ruim cai a ponto de o ruido numerico separar mais que o
    conteudo -- por isso o teste procura perda de discriminacao, e nao inversao.
    """
    feats = np.concatenate([FEATS, np.array([[0], [50], [51], [900], [52]], np.float32)], axis=1)
    q = pd.DataFrame({"history": [["burger_a"]]})

    cru = ContentKNN(feats, ITEM_INDEX, N, TRAIN, standardize=False).score_all(q, N)[0]
    padronizado = ContentKNN(feats, ITEM_INDEX, N, TRAIN, standardize=True).score_all(q, N)[0]

    gap_cru = cru[ITEM_INDEX["smash_b"]] - cru[ITEM_INDEX["salada_a"]]
    gap_pad = padronizado[ITEM_INDEX["smash_b"]] - padronizado[ITEM_INDEX["salada_a"]]

    assert gap_cru < 0.01, "sem padronizar, o preco deveria afogar o sinal de conteudo"
    assert gap_pad > 1.0
    assert gap_pad > 100 * gap_cru
