"""Teste de capacidade: o modelo consegue superajustar um subconjunto minusculo?

Separa duas causas com o mesmo sintoma de Recall empatado com a popularidade. Se o modelo
nao decorar 50 usuarios e 2 restaurantes, ha bug de otimizacao ou arquitetura; se decorar,
o problema e de generalizacao. Mede Recall@1 no proprio treino, com dropout desligado e
sem early stopping -- aqui superajustar e o resultado desejado. Ver `docs/calibracao.md`.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from foodrec.config import load_config
from foodrec.data.datasets import build_feature_store
from foodrec.data.splits import build_history, to_order_queries
from foodrec.eval.metrics import evaluate
from foodrec.eval.protocols import rank_top_k
from foodrec.paths import PROCESSED, RUNS, ensure_dirs
from foodrec.seed import seed_everything
from foodrec.train.run import build_two_tower
from foodrec.train.train import TwoTowerScorer, pick_device, train_model

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="O modelo consegue decorar um subconjunto?")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", default="synth_v3")
    parser.add_argument("--n-users", type=int, default=50)
    parser.add_argument("--n-restaurants", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = pick_device()

    items = pd.read_parquet(PROCESSED / "items.parquet")
    interactions = pd.read_parquet(PROCESSED / args.dataset / "interactions.parquet")

    # Subconjunto: poucos restaurantes, e so os usuarios que pediram neles.
    rng = np.random.default_rng(cfg["seed"])
    rest = rng.choice(interactions["restaurant_id"].unique(), size=args.n_restaurants, replace=False)
    sub = interactions[interactions["restaurant_id"].isin(rest)]
    users = rng.choice(
        sub["user_id"].unique(), size=min(args.n_users, sub["user_id"].nunique()), replace=False
    )
    sub = sub[sub["user_id"].isin(users)].copy()
    log.info(
        "subconjunto: %d interacoes | %d usuarios | %d restaurantes | %d itens",
        len(sub), sub["user_id"].nunique(), sub["restaurant_id"].nunique(),
        sub["item_id"].nunique(),
    )

    sub = sub.sort_values("ts")
    sub["history"] = build_history(sub, max_len=cfg["model"]["max_history"])

    # Sem regularizacao e sem early stopping, porque aqui o superajuste e o objetivo.
    cfg["model"]["dropout"] = 0.0
    cfg["model"]["id_dropout"] = 0.0
    cfg["training"]["epochs"] = args.epochs
    cfg["training"]["patience"] = args.epochs + 1

    store = build_feature_store(items, sub, None)
    queries = to_order_queries(sub)
    log.info("consultas de treino: %d", len(queries))

    model = build_two_tower(store, cfg, use_context=True, use_content=True)
    # As mesmas consultas de treino entram como validacao: o que interessa e a curva de
    # memorizacao, nao a generalizacao.
    model = train_model(model, store, sub, queries, cfg, device)

    scorer = TwoTowerScorer(model, store, device, cfg["model"]["max_history"], "two_tower")
    scores = scorer.score_all(queries, store.n_items + 1)

    # Protocolo intra-restaurante, o mesmo do experimento principal.
    q_rest = queries["restaurant_id"].map(store.restaurant_index).fillna(-1).to_numpy()
    allowed = store.item_restaurant_np[None, :] == q_rest[:, None]
    scores = np.where(allowed, scores, -np.inf)

    relevant = [
        {store.item_index[i] for i in t if i in store.item_index}
        for t in queries["target_items"]
    ]
    metrics = evaluate(rank_top_k(scores, 20), relevant, ks=(1, 5, 10))

    r1 = float(metrics["recall@1"])

    # Recall@1 numa consulta de pedido e |top1 ∩ alvos| / |alvos|, entao uma cesta de 3
    # itens nao passa de 1/3 nem com um modelo perfeito. O teto e calculado, e nao fixo
    # em 1,0, senao um modelo que memorizou tudo seria declarado com bug.
    ceiling = float(np.mean([1.0 / len(r) for r in relevant if r]))

    log.info("=== resultado ===")
    log.info("Recall@1 no treino: %.4f  (recall@5 %.4f | recall@10 %.4f)",
             r1, metrics["recall@5"], metrics["recall@10"])
    log.info("teto alcancavel dado o tamanho das cestas: %.4f -> %.1f%% do teto",
             ceiling, 100 * r1 / max(ceiling, 1e-9))

    out = RUNS / "capacity_test.csv"
    pd.DataFrame([{"n_users": sub["user_id"].nunique(),
                   "n_restaurants": sub["restaurant_id"].nunique(),
                   "n_queries": len(queries), "epochs": args.epochs,
                   "recall@1_ceiling": ceiling, **metrics}]).to_csv(out, index=False)
    log.info("resultados -> %s", out)

    fracao = r1 / max(ceiling, 1e-9)
    if fracao >= 0.9:
        log.info("o modelo tem capacidade (%.1f%% do teto). O problema e de "
                 "generalizacao, nao de otimizacao -- suspeitar do sinal do gerador e do "
                 "desalinhamento entre o objetivo de treino e a metrica de avaliacao.",
                 100 * fracao)
    else:
        log.error("o modelo nao decorou o subconjunto (%.1f%% do teto de %.4f). "
                  "Ha bug de otimizacao ou de arquitetura, e as conclusoes sobre os dados "
                  "ficam suspensas ate isso ser resolvido.", 100 * fracao, ceiling)


if __name__ == "__main__":
    main()
