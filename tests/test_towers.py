"""Testes da arquitetura e da perda.

O teste central e `test_id_dropout_path`: se o modelo quebrar quando o embedding de ID e
zerado, o mecanismo de cold-start descrito no relatorio nao existe de fato.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from foodrec.models.losses import build_log_prob, log_q_correction, sampled_softmax_loss
from foodrec.models.towers import TwoTower

B, N_ITEMS, N_USERS, N_REST, D = 8, 40, 20, 5, 16
N_CTX, N_NUM, N_DENSE, TEXT_DIM = 17, 4, 6, 12


def make_model(**kwargs) -> TwoTower:
    defaults = dict(
        n_users=N_USERS, n_items=N_ITEMS, n_restaurants=N_REST, n_categories=8,
        n_context_features=N_CTX, n_numeric_features=N_NUM, n_dense_features=N_DENSE,
        text_dim=TEXT_DIM, embed_dim=D, out_dim=D, hidden=(32, 16),
    )
    return TwoTower(**{**defaults, **kwargs})


def make_batches(b: int = B):
    g = torch.Generator().manual_seed(0)
    query = {
        "user_id": torch.randint(1, N_USERS + 1, (b,), generator=g),
        "query_restaurant": torch.randint(1, N_REST + 1, (b,), generator=g),
        "history": torch.randint(0, N_ITEMS + 1, (b, 10), generator=g),
        "context": torch.rand(b, N_CTX, generator=g),
        "numeric": torch.rand(b, N_NUM, generator=g),
    }
    item = {
        "item_id": torch.randint(1, N_ITEMS + 1, (b,), generator=g),
        "restaurant_id": torch.randint(1, N_REST + 1, (b,), generator=g),
        "category": torch.randint(1, 9, (b,), generator=g),
        "dense": torch.rand(b, N_DENSE, generator=g),
        "text": torch.rand(b, TEXT_DIM, generator=g),
    }
    return query, item


def test_output_shapes_and_normalization():
    model = make_model().eval()
    query, item = make_batches()

    q = model.encode_query(query)
    i = model.encode_items(item)

    assert q.shape == (B, D) and i.shape == (B, D)
    # L2-normalizados: sem isso a norma vira um termo de popularidade disfarcado.
    assert torch.allclose(q.norm(dim=-1), torch.ones(B), atol=1e-5)
    assert torch.allclose(i.norm(dim=-1), torch.ones(B), atol=1e-5)


def test_restaurant_embedding_is_shared_between_towers():
    """As duas torres precisam da MESMA representacao de restaurante."""
    model = make_model()
    assert model.query_tower.rest_emb is model.item_tower.rest_emb
    assert model.query_tower.item_emb is model.item_tower.item_emb


def test_id_dropout_path_produces_valid_embeddings():
    """Com id_dropout=1.0 o ID e sempre zerado -- o caso limite do cold-start.

    O modelo tem de continuar produzindo embeddings validos e normalizados, operando so
    com conteudo (item) e contexto+historico (query).
    """
    model = make_model(id_dropout=1.0).train()
    query, item = make_batches()

    q = model.encode_query(query)
    i = model.encode_items(item)

    assert torch.isfinite(q).all() and torch.isfinite(i).all()
    assert torch.allclose(q.norm(dim=-1), torch.ones(B), atol=1e-5)
    assert torch.allclose(i.norm(dim=-1), torch.ones(B), atol=1e-5)


def test_cold_item_differs_from_padding():
    """Dois itens frios distintos (mesmo ID zerado) devem ter embeddings distintos.

    Se o conteudo nao os separasse, o cold-start seria impossivel por construcao.
    """
    model = make_model(id_dropout=1.0).train()
    _, item = make_batches(b=2)
    item["dense"] = torch.tensor([[1.0] * N_DENSE, [-1.0] * N_DENSE])
    item["text"] = torch.tensor([[1.0] * TEXT_DIM, [-1.0] * TEXT_DIM])

    emb = model.encode_items(item)
    assert not torch.allclose(emb[0], emb[1], atol=1e-3)


def test_no_content_ablation_ignores_content():
    """Com use_content=False, mudar as features de conteudo nao pode alterar nada."""
    model = make_model(use_content=False, id_dropout=0.0).eval()
    _, item = make_batches(b=2)

    a = model.encode_items(item)
    item["dense"] = item["dense"] * 100
    item["text"] = item["text"] * 100
    b = model.encode_items(item)

    assert torch.allclose(a, b, atol=1e-6)


def test_no_context_ablation_ignores_context():
    model = make_model(use_context=False, id_dropout=0.0).eval()
    query, _ = make_batches(b=2)

    a = model.encode_query(query)
    query["context"] = query["context"] * 100
    b = model.encode_query(query)

    assert torch.allclose(a, b, atol=1e-6)


def test_gradients_flow_to_both_towers():
    model = make_model()
    query, item = make_batches()
    loss = sampled_softmax_loss(
        model.encode_query(query), model.encode_items(item), model.temperature
    )
    loss.backward()

    assert model.query_tower.user_emb.weight.grad is not None
    assert model.item_embeddings.weight.grad is not None
    assert model.restaurant_embeddings.weight.grad is not None


def test_temperature_has_floor():
    model = make_model(temperature=0.05)
    with torch.no_grad():
        model.log_temperature.fill_(-100.0)      # tentaria colapsar a zero
    assert float(model.temperature.detach()) == pytest.approx(0.01, rel=1e-5)


# ---------------------------------------------------------------- perda


def test_log_q_correction_penalizes_popular_items():
    """Subtrair log p(item) penaliza o popular RELATIVAMENTE ao raro.

    Aritmetica: log p e negativo, entao `logit - log p` SOMA |log p|. O item raro
    (p pequeno, |log p| grande) recebe o impulso maior; o popular quase nao muda. O efeito
    liquido e rebaixar o popular em relacao ao raro, que e exatamente o vies que os
    in-batch negatives introduzem e que a correcao existe para desfazer.
    """
    logits = torch.zeros(2, 2)
    log_prob = torch.log(torch.tensor([0.9, 0.001]))   # item 0 popular, item 1 raro
    out = log_q_correction(logits, log_prob)

    assert out[0, 1] > out[0, 0]
    assert out[0, 0] == pytest.approx(-np.log(0.9), abs=1e-5)
    assert out[0, 1] == pytest.approx(-np.log(0.001), abs=1e-5)


def test_sampled_softmax_rewards_alignment():
    """Query alinhada ao seu positivo tem de dar perda menor que query desalinhada."""
    q = torch.eye(4)
    aligned = sampled_softmax_loss(q, q.clone(), torch.tensor(0.1))
    misaligned = sampled_softmax_loss(q, torch.roll(q, 1, dims=0), torch.tensor(0.1))
    assert aligned < misaligned


def test_positive_mask_removes_false_negatives():
    """Itens positivos repetidos no lote nao podem ser usados como negativos.

    Com catalogos pequenos a colisao e frequente; sem a mascara o modelo aprende a
    separar um item de si mesmo.
    """
    q = torch.randn(4, 8)
    q = torch.nn.functional.normalize(q, dim=-1)
    p = q.clone()
    item_codes = torch.tensor([1, 1, 2, 3])          # linhas 0 e 1 tem o mesmo positivo
    mask = item_codes.unsqueeze(0) == item_codes.unsqueeze(1)

    with_mask = sampled_softmax_loss(q, p, torch.tensor(0.1), positive_mask=mask)
    without = sampled_softmax_loss(q, p, torch.tensor(0.1))

    assert torch.isfinite(with_mask)
    # Remover um falso negativo so pode diminuir a perda do exemplo afetado.
    assert with_mask <= without + 1e-6


def test_extra_negatives_are_concatenated():
    q = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    p = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    extra = torch.nn.functional.normalize(torch.randn(16, 8), dim=-1)

    loss = sampled_softmax_loss(q, p, torch.tensor(0.1), extra_emb=extra)
    assert torch.isfinite(loss)
    # Mais negativos = tarefa mais dificil = perda maior.
    assert loss > sampled_softmax_loss(q, p, torch.tensor(0.1))


def test_build_log_prob_matches_empirical_frequency():
    counts = np.array([0.0, 30.0, 10.0])
    lp = build_log_prob(counts)
    assert float(lp[1]) == pytest.approx(np.log(0.75), abs=1e-5)
    assert float(lp[2]) == pytest.approx(np.log(0.25), abs=1e-5)
    assert torch.isfinite(lp).all()      # contagem zero nao pode virar -inf
