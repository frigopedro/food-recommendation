"""Metricas contra valores calculados a mao.

Estes sao os testes mais importantes do repositorio. Uma metrica errada nao trava nem
avisa -- ela apenas produz numeros plausiveis e errados, e todo o relatorio herda o erro.
Por isso cada valor esperado abaixo esta derivado explicitamente no comentario.
"""

from __future__ import annotations

import numpy as np
import pytest

from foodrec.eval.metrics import (
    average_precision_at_k,
    bootstrap_ci,
    coverage_at_k,
    evaluate,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    novelty_at_k,
    recall_at_k,
)

# Query 0: relevante {2}; ranking [5, 2, 9, 1] -> acerto na posicao 2
# Query 1: relevantes {1, 3}; ranking [1, 7, 3, 4] -> acertos nas posicoes 1 e 3
# Query 2: relevante {8}; ranking [0, 1, 2, 3] -> nenhum acerto
RANKED = np.array([[5, 2, 9, 1], [1, 7, 3, 4], [0, 1, 2, 3]])
RELEVANT = [{2}, {1, 3}, {8}]


def test_recall():
    # k=1: q0 0/1, q1 1/2, q2 0/1
    assert recall_at_k(RANKED, RELEVANT, 1).tolist() == [0.0, 0.5, 0.0]
    # k=3: q0 1/1, q1 2/2, q2 0/1
    assert recall_at_k(RANKED, RELEVANT, 3).tolist() == [1.0, 1.0, 0.0]


def test_hit_rate():
    assert hit_rate_at_k(RANKED, RELEVANT, 1).tolist() == [0.0, 1.0, 0.0]
    assert hit_rate_at_k(RANKED, RELEVANT, 2).tolist() == [1.0, 1.0, 0.0]


def test_mrr():
    # q0: primeiro acerto na posicao 2 -> 1/2; q1: posicao 1 -> 1; q2: nenhum -> 0
    assert mrr_at_k(RANKED, RELEVANT, 4).tolist() == [0.5, 1.0, 0.0]


def test_ndcg_hand_computed():
    """desconto(i) = 1/log2(i+1) para posicao i a partir de 1."""
    d1, d2, d3 = 1.0, 1 / np.log2(3), 0.5

    got = ndcg_at_k(RANKED, RELEVANT, 3)

    # q0: acerto na posicao 2 -> DCG = d2; ideal = 1 relevante -> IDCG = d1
    assert got[0] == pytest.approx(d2 / d1)
    # q1: acertos nas posicoes 1 e 3 -> DCG = d1 + d3; ideal = 2 relevantes -> d1 + d2
    assert got[1] == pytest.approx((d1 + d3) / (d1 + d2))
    # q2: sem acerto
    assert got[2] == pytest.approx(0.0)


def test_average_precision_hand_computed():
    got = average_precision_at_k(RANKED, RELEVANT, 4)

    # q0: acerto na posicao 2, precisao@2 = 1/2; 1 relevante -> AP = 0.5
    assert got[0] == pytest.approx(0.5)
    # q1: posicao 1 (prec 1/1) e posicao 3 (prec 2/3); 2 relevantes -> (1 + 2/3)/2
    assert got[1] == pytest.approx((1.0 + 2.0 / 3.0) / 2)
    assert got[2] == pytest.approx(0.0)


def test_ndcg_caps_idcg_at_k():
    """Com mais relevantes que k, o IDCG usa k -- senao a metrica pune o impossivel."""
    ranked = np.array([[1, 2]])
    relevant = [{1, 2, 3, 4, 5}]
    # Top-2 perfeito dentro do que k permite -> NDCG@2 = 1.0
    assert ndcg_at_k(ranked, relevant, 2)[0] == pytest.approx(1.0)


def test_perfect_and_empty_rankings():
    ranked = np.array([[1, 2, 3]])
    assert recall_at_k(ranked, [{1}], 1)[0] == 1.0
    assert ndcg_at_k(ranked, [{1}], 3)[0] == pytest.approx(1.0)
    # Query sem itens relevantes nao pode virar NaN nem inflar a media.
    assert recall_at_k(ranked, [set()], 3)[0] == 0.0
    assert ndcg_at_k(ranked, [set()], 3)[0] == 0.0


def test_coverage():
    # top-2 -> {5,2}, {1,7}, {0,1} = 5 itens distintos de um catalogo de 10
    assert coverage_at_k(RANKED, n_items=10, k=2) == pytest.approx(0.5)


def test_novelty_rewards_long_tail():
    """Recomendar o item raro tem de dar novelty maior que recomendar o popular."""
    popularity = np.array([0.9, 0.1])          # item 0 popular, item 1 raro
    popular_rec = np.array([[0]])
    rare_rec = np.array([[1]])
    assert novelty_at_k(rare_rec, popularity, 1)[0] > novelty_at_k(popular_rec, popularity, 1)[0]
    assert novelty_at_k(rare_rec, popularity, 1)[0] == pytest.approx(-np.log2(0.1))


def test_evaluate_produces_all_keys():
    out = evaluate(RANKED, RELEVANT, ks=(1, 3), n_items=10, popularity=np.full(10, 0.1))
    for k in (1, 3):
        for name in ("recall", "ndcg", "map", "mrr", "hit_rate", "coverage", "novelty"):
            assert f"{name}@{k}" in out
    # k maior que a largura do ranking e ignorado em silencio, nao quebra.
    assert "recall@20" not in evaluate(RANKED, RELEVANT, ks=(20,))


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    ranked = rng.integers(0, 100, size=(500, 10))
    relevant = [{int(r[0])} if i % 2 else {999} for i, r in enumerate(ranked)]

    mean, lo, hi = bootstrap_ci(ranked, relevant, "recall", 10, n_boot=400, seed=1)
    assert lo <= mean <= hi
    assert hi - lo > 0          # um IC degenerado indicaria bootstrap quebrado


def test_bootstrap_ci_is_deterministic_given_seed():
    rng = np.random.default_rng(2)
    ranked = rng.integers(0, 50, size=(200, 5))
    relevant = [{int(r[0])} for r in ranked]
    assert bootstrap_ci(ranked, relevant, "ndcg", 5, seed=7) == bootstrap_ci(
        ranked, relevant, "ndcg", 5, seed=7
    )
