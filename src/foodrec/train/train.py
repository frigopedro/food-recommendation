"""Loop de treino do Two-Tower e o scorer usado na avaliacao.

Retrieval por matmul exato + topk, sem FAISS: com catalogos de milhares de itens a busca
exata custa milissegundos e nao aproxima nada. ANN fica para producao.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch

from foodrec.data.datasets import FeatureStore, encode_queries, to_torch
from foodrec.eval.metrics import recall_at_k
from foodrec.eval.protocols import rank_top_k
from foodrec.models.losses import build_log_prob, sampled_softmax_loss
from foodrec.models.towers import TwoTower

log = logging.getLogger(__name__)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TwoTowerScorer:
    """Adapta um TwoTower treinado ao protocolo `Scorer` da avaliacao."""

    def __init__(
        self,
        model: TwoTower,
        store: FeatureStore,
        device: torch.device,
        max_history: int = 20,
        name: str = "two_tower",
    ) -> None:
        self.model = model.eval()
        self.store = store
        self.device = device
        self.max_history = max_history
        self.name = name
        self._item_emb: torch.Tensor | None = None

    @torch.no_grad()
    def item_embeddings(self) -> torch.Tensor:
        """Embeddings de todo o catalogo, pre-computados uma vez.

        E o que torna a torre de item barata em producao: o catalogo muda devagar, a query
        muda a cada pedido. Cacheado aqui pelo mesmo motivo.
        """
        if self._item_emb is None:
            batch = self.store.all_items_batch(self.device)
            self._item_emb = self.model.encode_items(batch)
        return self._item_emb

    @torch.no_grad()
    def score_all(self, queries: pd.DataFrame, n_items: int, batch_size: int = 4096) -> np.ndarray:
        item_emb = self.item_embeddings()
        encoded = encode_queries(queries, self.store, self.max_history)

        chunks = []
        for start in range(0, len(queries), batch_size):
            sl = slice(start, start + batch_size)
            batch = to_torch({k: v[sl] for k, v in encoded.items()}, self.device)
            q = self.model.encode_query(batch)
            chunks.append((q @ item_emb.T).float().cpu().numpy())

        scores = np.concatenate(chunks, axis=0)
        # A coluna 0 e o padding, nunca um item real: excluir do ranking.
        scores[:, 0] = -np.inf
        return scores


def _positive_mask(item_codes: torch.Tensor) -> torch.Tensor:
    """(B, B) True onde a coluna j tem o mesmo item positivo da linha i."""
    return item_codes.unsqueeze(0) == item_codes.unsqueeze(1)


def _menus_by_restaurant(store: FeatureStore) -> dict[int, np.ndarray]:
    """codigo do restaurante -> codigos dos itens do seu cardapio."""
    rest = store.item_restaurant_np
    out = {}
    for code in np.unique(rest[1:]):
        out[int(code)] = np.flatnonzero(rest == code)
    return out


def _sample_hard_negatives(
    pos_codes: np.ndarray,
    store: FeatureStore,
    menus: dict[int, np.ndarray],
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """(B, k) negativos amostrados do mesmo restaurante do positivo.

    Sao os negativos que importam: no produto o restaurante e conhecido, entao a decisao
    real do modelo e sempre entre itens do mesmo cardapio.
    """
    out = np.zeros((len(pos_codes), k), dtype=np.int64)
    rest_of = store.item_restaurant_np

    for i, pos in enumerate(pos_codes):
        menu = menus.get(int(rest_of[pos]))
        if menu is None or len(menu) < 2:
            out[i] = pos          # degenera para o proprio positivo; mascarado pelo rotulo
            continue
        picks = rng.choice(menu, size=k, replace=len(menu) < k)
        # Substituir colisoes com o positivo por um vizinho qualquer do cardapio.
        collide = picks == pos
        if collide.any():
            picks[collide] = rng.choice(menu[menu != pos], size=int(collide.sum()), replace=True)
        out[i] = picks
    return out


def train_model(
    model: TwoTower,
    store: FeatureStore,
    train_interactions: pd.DataFrame,
    val_queries: pd.DataFrame,
    cfg: dict,
    device: torch.device,
) -> TwoTower:
    """Treina com early stopping em Recall@`training.val_k` de validacao.

    O k vem do config: 1 no sintetico, 10 no Yelp.
    """
    t = cfg["training"]
    max_history = cfg["model"]["max_history"]

    encoded = encode_queries(train_interactions, store, max_history)
    pos_codes = train_interactions["item_id"].map(store.item_index).fillna(0).to_numpy(dtype=np.int64)

    keep = pos_codes > 0
    encoded = {k: v[keep] for k, v in encoded.items()}
    pos_codes = pos_codes[keep]
    n = len(pos_codes)
    log.info("Treino: %d exemplos, %d itens, device=%s", n, store.n_items, device)

    log_prob = build_log_prob(store.item_counts).to(device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])

    rng = np.random.default_rng(cfg["seed"])
    best_recall, best_state, patience = -1.0, None, 0
    n_hard = t.get("n_hard_negatives", 0)
    menus = _menus_by_restaurant(store) if n_hard else {}

    for epoch in range(t["epochs"]):
        model.train()
        perm = rng.permutation(n)
        total_loss, n_batches = 0.0, 0
        start_time = time.time()

        for start in range(0, n, t["batch_size"]):
            idx = perm[start : start + t["batch_size"]]
            if len(idx) < 8:      # lote minusculo torna in-batch negatives inutil
                continue

            batch = to_torch({k: v[idx] for k, v in encoded.items()}, device)
            item_codes = torch.from_numpy(pos_codes[idx]).to(device)

            item_batch = {
                "item_id": item_codes,
                "restaurant_id": store.item_restaurant[item_codes.cpu()].to(device),
                "category": store.item_category[item_codes.cpu()].to(device),
                "dense": store.item_dense[item_codes.cpu()].to(device),
                "text": None if store.item_text is None else store.item_text[item_codes.cpu()].to(device),
            }

            q = model.encode_query(batch)
            p = model.encode_items(item_batch)

            # Negativos uniformes extras cobrem a cauda, que in-batch quase nunca alcanca.
            extra_emb, extra_lp = None, None
            if t["n_extra_negatives"] > 0:
                extra = torch.from_numpy(
                    rng.integers(1, store.n_items + 1, size=t["n_extra_negatives"])
                ).to(device)
                extra_batch = {
                    "item_id": extra,
                    "restaurant_id": store.item_restaurant[extra.cpu()].to(device),
                    "category": store.item_category[extra.cpu()].to(device),
                    "dense": store.item_dense[extra.cpu()].to(device),
                    "text": None if store.item_text is None else store.item_text[extra.cpu()].to(device),
                }
                extra_emb = model.encode_items(extra_batch)
                extra_lp = log_prob[extra] if t["log_q_correction"] else None

            # Negativos dificeis: itens do mesmo cardapio do positivo.
            hard_emb, hard_lp = None, None
            if n_hard > 0:
                hard = _sample_hard_negatives(pos_codes[idx], store, menus, n_hard, rng)
                flat = torch.from_numpy(hard.reshape(-1))
                hard_batch = {
                    "item_id": flat.to(device),
                    "restaurant_id": store.item_restaurant[flat].to(device),
                    "category": store.item_category[flat].to(device),
                    "dense": store.item_dense[flat].to(device),
                    "text": None if store.item_text is None else store.item_text[flat].to(device),
                }
                hard_emb = model.encode_items(hard_batch).view(len(idx), n_hard, -1)
                if t["log_q_correction"]:
                    hard_lp = log_prob[flat.to(device)].view(len(idx), n_hard)

            loss = sampled_softmax_loss(
                query_emb=q,
                positive_emb=p,
                temperature=model.temperature,
                log_prob=log_prob[item_codes] if t["log_q_correction"] else None,
                extra_emb=extra_emb,
                extra_log_prob=extra_lp,
                positive_mask=_positive_mask(item_codes),
                hard_neg_emb=hard_emb,
                hard_neg_log_prob=hard_lp,
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()

            total_loss += float(loss.detach())
            n_batches += 1

        sched.step()
        recall = _validate(model, store, val_queries, device, max_history, k=t["val_k"])
        log.info(
            f"epoch %2d | loss %.4f | val recall@{t['val_k']} %.4f | tau %.3f | %.1fs",
            epoch, total_loss / max(n_batches, 1), recall, float(model.temperature), time.time() - start_time,
        )

        if recall > best_recall:
            best_recall, patience = recall, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= t["patience"]:
                log.info("early stopping (paciencia %d esgotada)", t["patience"])
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    log.info("melhor val recall@%d: %.4f", t["val_k"], best_recall)
    return model


@torch.no_grad()
def _validate(
    model: TwoTower,
    store: FeatureStore,
    queries: pd.DataFrame,
    device: torch.device,
    max_history: int,
    k: int = 20,
    sample: int = 4000,
) -> float:
    """Recall@k de validacao, sobre uma amostra para nao dominar o tempo de treino.

    O ranqueamento aqui e global, sem a mascara de restaurante, enquanto o artigo reporta
    o protocolo intra-restaurante: mascarar exigiria os mapas de restaurante dentro do
    laco a cada epoca, e o objetivo e so detectar quando a melhora estagna. Fica como
    limitacao -- um criterio alinhado ao protocolo final poderia parar em outro ponto.
    """
    if len(queries) > sample:
        queries = queries.sample(sample, random_state=0)

    scorer = TwoTowerScorer(model, store, device, max_history)
    scores = scorer.score_all(queries, store.n_items)
    ranked = rank_top_k(scores, k)
    relevant = [
        {store.item_index[i] for i in targets if i in store.item_index}
        for targets in queries["target_items"]
    ]
    model.train()
    return float(recall_at_k(ranked, relevant, k).mean())
