"""Cold-start de item e de restaurante. Exige retreino, por isso mora fora de run.py.

Remove itens (ou restaurantes inteiros) do treino mantendo-os no catalogo, que e a
situacao de um prato recem-cadastrado: existe no cardapio, nunca foi pedido. A comparacao
que importa e `two_tower` contra `two_tower_no_content` -- sem conteudo o modelo so tem o
embedding de ID, que para um item frio nunca recebeu gradiente, e deve colapsar.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from foodrec.config import load_config
from foodrec.data.datasets import build_feature_store
from foodrec.data.splits import attach_history, temporal_split, to_order_queries
from foodrec.eval.coldstart import evaluate_cold_items, make_item_coldstart_split
from foodrec.models.baselines import MostPopular, RandomScorer
from foodrec.paths import PROCESSED, RUNS, ensure_dirs
from foodrec.seed import seed_everything
from foodrec.train.run import build_two_tower
from foodrec.train.train import TwoTowerScorer, pick_device, train_model

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Cold-start de item e de restaurante")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cold-fraction", type=float, default=0.15)
    parser.add_argument("--by-restaurant", action="store_true",
                        help="remove restaurantes inteiros (onboarding de cliente novo)")
    # Sob o protocolo global, o alvo e um item de restaurante sem sinal de treino contra o
    # catalogo inteiro e todos os metodos zeram. `--within-restaurant` mede a pergunta do
    # onboarding: o cliente abriu a pagina do restaurante novo, sabemos ranquear o
    # cardapio dele?
    parser.add_argument("--within-restaurant", dest="within", action="store_true",
                        default=None,
                        help="ranqueia dentro do cardapio da consulta (default para itens)")
    parser.add_argument("--global-ranking", dest="within", action="store_false",
                        help="ranqueia contra o catalogo inteiro (default para restaurantes)")
    args = parser.parse_args()
    if args.within is None:
        args.within = not args.by_restaurant

    ensure_dirs()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = pick_device()

    items = pd.read_parquet(PROCESSED / "items.parquet")
    interactions = pd.read_parquet(PROCESSED / args.dataset / "interactions.parquet")
    text_path = PROCESSED / "item_text_emb.npy"
    text_emb = np.load(text_path) if text_path.exists() else None

    warm, cold_ids, _ = make_item_coldstart_split(
        interactions, items, cold_fraction=args.cold_fraction,
        seed=cfg["seed"], by_restaurant=args.by_restaurant,
    )
    # `cold_ids` e sempre um conjunto de item_id, inclusive no modo por restaurante, em
    # que contem todos os itens dos restaurantes sorteados.
    kind = "restaurantes" if args.by_restaurant else "itens"
    n_cold_entities = (
        items.loc[items["item_id"].isin(cold_ids), "restaurant_id"].nunique()
        if args.by_restaurant
        else len(cold_ids)
    )
    log.info("%d %s frios (%d itens) | treino: %d -> %d interacoes",
             n_cold_entities, kind, len(cold_ids), len(interactions), len(warm))

    # O split roda sobre o dataset completo, porque as queries de teste precisam ter os
    # itens frios como alvo; so o treino e purgado deles.
    split = attach_history(
        temporal_split(interactions, cfg["split"]["val_frac"], cfg["split"]["test_frac"]),
        max_len=cfg["model"]["max_history"],
    )
    train_warm = split.train[~split.train["item_id"].isin(cold_ids)].copy()

    test_queries = to_order_queries(split.test)
    cold_mask = test_queries["target_items"].apply(lambda ts: any(t in cold_ids for t in ts))
    cold_queries = test_queries[cold_mask].copy()
    log.info("queries de teste com alvo frio: %d de %d", len(cold_queries), len(test_queries))
    if len(cold_queries) < 50:
        raise SystemExit("queries frias insuficientes; aumente --cold-fraction")

    # O catalogo mantem os itens frios: eles precisam existir como candidatos.
    store = build_feature_store(items, train_warm, text_emb)
    val_queries = to_order_queries(split.val)

    scorers: dict[str, object] = {
        "random": RandomScorer(seed=cfg["seed"]),
        "most_popular": MostPopular(train_warm, store.item_index, store.n_items + 1),
    }
    for name, use_ctx, use_content in [("two_tower", True, True), ("two_tower_no_content", True, False)]:
        log.info("=== treinando %s (sem os %s frios) ===", name, kind)
        model = train_model(
            build_two_tower(store, cfg, use_ctx, use_content),
            store, train_warm, val_queries, cfg, device,
        )
        scorers[name] = TwoTowerScorer(model, store, device, cfg["model"]["max_history"], name)

    results = evaluate_cold_items(
        scorers, cold_queries, store.item_index, store.n_items + 1,
        within_restaurant=args.within,
        item_restaurant=store.item_restaurant_np,
        restaurant_codes=store.restaurant_index,
    )

    suffix = "restaurant" if args.by_restaurant else "item"
    if args.by_restaurant and args.within:
        suffix = "restaurant_within"
    out = RUNS / f"coldstart_{suffix}.csv"
    results.to_csv(out, index=False)

    protocolo = "intra-restaurante" if args.within else "global"
    log.info("--- cold-start de %s (protocolo %s) ---", kind, protocolo)
    for _, r in results.sort_values("recall@10", ascending=False).iterrows():
        log.info("  %-24s r@1=%.4f r@10=%.4f", r["model"], r["recall@1"], r["recall@10"])

    # Se ate o ranqueador aleatorio empata com todo mundo, a tabela nao mede nada.
    if float(results["recall@1"].max()) == 0.0:
        log.warning(
            "MEDIDA DEGENERADA: recall@1 e 0,0000 para TODOS os modelos, inclusive o "
            "aleatorio. Neste protocolo a tarefa e impossivel e a tabela nao discrimina "
            "nada. Para restaurantes, considere --within-restaurant."
        )

    tt = results.set_index("model")["recall@10"]
    if "two_tower" in tt and "two_tower_no_content" in tt:
        log.info(
            "conteudo vs so-ID: %.4f vs %.4f (%+.4f). Diferenca pequena significaria que o "
            "ramo de conteudo NAO e o mecanismo de cold-start.",
            tt["two_tower"], tt["two_tower_no_content"], tt["two_tower"] - tt["two_tower_no_content"],
        )
    log.info("resultados -> %s", out)


if __name__ == "__main__":
    main()
