"""Sampled softmax com in-batch negatives e correcao logQ.

Com in-batch negatives um item aparece como negativo em proporcao a sua popularidade, e
o modelo aprende a empurrar para baixo exatamente os itens que deveria recomendar.
Subtrair log p(item) do logit corrige o vies -- Yi et al. (2019), "Sampling-Bias-Corrected
Neural Modeling for Large Corpus Item Recommendations". Uma fracao de negativos uniformes
do catalogo cobre a cauda, que os in-batch cobrem mal.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def log_q_correction(logits: torch.Tensor, log_prob: torch.Tensor) -> torch.Tensor:
    """Subtrai log p(item) dos logits das colunas de candidatos."""
    return logits - log_prob.unsqueeze(0)


def sampled_softmax_loss(
    query_emb: torch.Tensor,          # (B, D) normalizado
    positive_emb: torch.Tensor,       # (B, D) normalizado
    temperature: torch.Tensor,
    log_prob: torch.Tensor | None = None,   # (B,) log p do positivo de cada linha
    extra_emb: torch.Tensor | None = None,  # (M, D) negativos uniformes extras
    extra_log_prob: torch.Tensor | None = None,
    positive_mask: torch.Tensor | None = None,  # (B, B) True onde a coluna e falso negativo
    hard_neg_emb: torch.Tensor | None = None,   # (B, K, D) negativos por linha
    hard_neg_log_prob: torch.Tensor | None = None,  # (B, K)
) -> torch.Tensor:
    """Perda contrastiva com in-batch negatives (+ negativos extras opcionais).

    O rotulo de cada linha e a sua propria coluna diagonal.
    """
    logits = query_emb @ positive_emb.T / temperature       # (B, B)

    if log_prob is not None:
        logits = log_q_correction(logits, log_prob)

    if extra_emb is not None and len(extra_emb) > 0:
        extra_logits = query_emb @ extra_emb.T / temperature  # (B, M)
        if extra_log_prob is not None:
            extra_logits = log_q_correction(extra_logits, extra_log_prob)
        logits = torch.cat([logits, extra_logits], dim=1)

    # Se dois exemplos do lote tem o mesmo item positivo, a coluna do outro e um falso
    # negativo. Com cardapios de poucas dezenas de itens a colisao e frequente.
    if positive_mask is not None:
        neg_inf = torch.finfo(logits.dtype).min
        pad = logits.shape[1] - positive_mask.shape[1]
        if pad > 0:
            positive_mask = F.pad(positive_mask, (0, pad), value=False)
        diag = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
        if pad > 0:
            diag = F.pad(diag, (0, pad), value=False)
        logits = logits.masked_fill(positive_mask & ~diag, neg_inf)

    # Negativos dificeis do mesmo restaurante, concatenados depois do mascaramento porque
    # sao proprios de cada linha. Sem eles quase todo negativo vem de outro restaurante e
    # e trivialmente separavel, e o modelo nao aprende a discriminar dentro do cardapio.
    if hard_neg_emb is not None and hard_neg_emb.shape[1] > 0:
        hard_logits = torch.einsum("bd,bkd->bk", query_emb, hard_neg_emb) / temperature
        if hard_neg_log_prob is not None:
            hard_logits = hard_logits - hard_neg_log_prob
        logits = torch.cat([logits, hard_logits], dim=1)

    labels = torch.arange(len(logits), device=logits.device)
    return F.cross_entropy(logits, labels)


def build_log_prob(item_counts: np.ndarray, floor: float = 1e-9) -> torch.Tensor:
    """log p(item) empirico a partir das contagens de treino.

    E o Q da correcao logQ: sob in-batch negatives, a probabilidade de um item ser
    amostrado como negativo e a frequencia dele no log de interacoes.
    """
    total = max(item_counts.sum(), 1.0)
    prob = np.clip(item_counts / total, floor, None)
    return torch.log(torch.from_numpy(prob.astype(np.float32)))
