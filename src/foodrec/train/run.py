"""Runner do experimento: treina tudo, avalia tudo, salva a tabela de resultados.

Escreve dois CSVs. `results_val.csv` sai da validacao e e onde as escolhas entre
variantes sao feitas; `results.csv` sai do teste e e reportado uma vez so.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from foodrec.config import config_hash, load_config
from foodrec.data.datasets import (
    N_CONTEXT_FEATURES,
    N_NUMERIC_FEATURES,
    FeatureStore,
    build_feature_store,
)
from foodrec.data.splits import attach_history, temporal_split, to_order_queries
from foodrec.eval.protocols import run_protocol
from foodrec.models import baselines_only
from foodrec.models.baselines import (
    ContentKNN,
    ContextPopularity,
    ItemKNN,
    MostPopular,
    PersonalHistory,
    RandomScorer,
    RankFusion,
    RestaurantPopularity,
)
from foodrec.models.towers import TwoTower
from foodrec.paths import PROCESSED, RUNS, ensure_dirs
from foodrec.seed import seed_everything
from foodrec.synth.taste import CATEGORIES, item_feature_matrix
from foodrec.train.train import TwoTowerScorer, pick_device, train_model

log = logging.getLogger(__name__)


class OracleScorer:
    """Envolve o `Oracle` do gerador no contrato `Scorer`.

    Restringe os candidatos ao cardapio do restaurante da query nos dois protocolos,
    por fidelidade ao gerador: itens de outro estabelecimento nunca sao oferecidos.
    """

    name = "oracle"

    def __init__(
        self,
        oracle,
        item_index: dict[str, int],
        world,
        item_restaurant: np.ndarray,
        restaurant_codes: dict[str, int],
    ) -> None:
        self.oracle = oracle
        self.item_index = item_index
        self.item_restaurant = item_restaurant
        self.restaurant_codes = restaurant_codes
        # Posicoes na tabela de itens do gerador, alinhadas ao codigo 1..n do store.
        self.pos = np.zeros(len(item_index) + 1, dtype=int)
        world_pos = {iid: i for i, iid in enumerate(world.item_ids)}
        for iid, code in item_index.items():
            self.pos[code] = world_pos[iid]

    def score_all(self, queries: pd.DataFrame, n_items: int) -> np.ndarray:
        candidates = self.pos[1:]
        util = self.oracle.score_batch(queries["user_id"].to_numpy(), queries, candidates)

        # `n_items` ja inclui a linha 0 de padding.
        out = np.full((len(queries), n_items), -np.inf, dtype=np.float32)
        out[:, 1:] = util

        q_rest = queries["restaurant_id"].map(self.restaurant_codes).fillna(-1).to_numpy()
        allowed = self.item_restaurant[None, :] == q_rest[:, None]
        return np.where(allowed, out, -np.inf)


def build_two_tower(store, cfg, use_context: bool, use_content: bool) -> TwoTower:
    m = cfg["model"]
    return TwoTower(
        n_users=store.n_users,
        n_items=store.n_items,
        n_restaurants=store.n_restaurants,
        # Da lista canonica, nao do YAML, para os dois nao divergirem.
        n_categories=len(CATEGORIES),
        n_context_features=N_CONTEXT_FEATURES,
        n_numeric_features=N_NUMERIC_FEATURES,
        n_dense_features=store.item_dense.shape[1],
        text_dim=store.text_dim,
        embed_dim=m["embed_dim"],
        restaurant_dim=m["restaurant_dim"],
        cat_dim=m["cat_dim"],
        text_proj_dim=m["text_proj_dim"],
        out_dim=m["out_dim"],
        hidden=tuple(m["hidden"]),
        dropout=m["dropout"],
        id_dropout=m["id_dropout"],
        temperature=m["temperature"],
        use_context=use_context,
        use_content=use_content,
    )


def content_matrices(
    items: pd.DataFrame,
    store: FeatureStore,
    text_emb: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Representacoes de conteudo indexadas pelo codigo do item, nao pela linha do catalogo.

    O codigo 0 e padding, entao uma matriz na ordem do DataFrame ficaria deslocada.
    """
    n = store.n_items + 1
    out: dict[str, np.ndarray] = {}

    row_of = {item_id: r for r, item_id in enumerate(items["item_id"])}
    codes, rows = [], []
    for item_id, code in store.item_index.items():
        if item_id in row_of:
            codes.append(code)
            rows.append(row_of[item_id])
    codes_np, rows_np = np.asarray(codes), np.asarray(rows)

    taxonomy = item_feature_matrix(items)
    tax = np.zeros((n, taxonomy.shape[1]), dtype=np.float32)
    tax[codes_np] = taxonomy[rows_np]
    out["taxonomia"] = tax

    if text_emb is not None:
        txt = np.zeros((n, text_emb.shape[1]), dtype=np.float32)
        txt[codes_np] = text_emb[rows_np]
        out["texto"] = txt

    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Treina e avalia todos os modelos")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True, help="ex.: synth_v3")
    parser.add_argument("--quick", action="store_true", help="poucas epocas, para smoke test")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = pick_device()

    if args.quick:
        cfg["training"]["epochs"] = 3
        cfg["evaluation"]["n_bootstrap"] = 100
        # `make report` pega o run mais recente; sem o marcador um smoke test viraria
        # a tabela do artigo.
        cfg["quick"] = True

    # Catalogo proprio do dataset quando existir. As versoes sinteticas compartilham um
    # so em PROCESSED/, mas o Yelp traz o seu -- la o item e o restaurante.
    data_dir = PROCESSED / args.dataset
    items_path = data_dir / "items.parquet"
    if not items_path.exists():
        items_path = PROCESSED / "items.parquet"
    log.info("catalogo: %s", items_path)
    items = pd.read_parquet(items_path)
    interactions = pd.read_parquet(data_dir / "interactions.parquet")

    text_emb = None
    text_path = data_dir / "item_text_emb.npy"
    if not text_path.exists():
        text_path = PROCESSED / "item_text_emb.npy"
    if text_path.exists():
        text_emb = np.load(text_path)
        if len(text_emb) != len(items):
            raise SystemExit(
                f"Embeddings textuais ({len(text_emb)}) nao alinham com o catalogo "
                f"({len(items)} itens): {text_path} pertence a outro dataset. "
                "Regere o catalogo deste dataset antes de treinar."
            )

    split = attach_history(
        temporal_split(interactions, cfg["split"]["val_frac"], cfg["split"]["test_frac"]),
        max_len=cfg["model"]["max_history"],
    )
    log.info(split.describe())

    val_queries = to_order_queries(split.val)
    test_queries = to_order_queries(split.test)
    log.info("queries: val %d | teste %d", len(val_queries), len(test_queries))

    store = build_feature_store(items, split.train, text_emb)
    popularity = store.item_counts / max(store.item_counts.sum(), 1)

    # Um diretorio por dataset+config, criado antes da avaliacao: as fatias de contexto e
    # a curva de cold-start sao artefatos desta combinacao.
    out_dir = RUNS / f"{args.dataset}_{config_hash(cfg)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    protocol_kwargs = {
        "item_restaurant": store.item_restaurant_np,
        "restaurant_codes": store.restaurant_index,
    }

    # Vem antes dos modelos porque a selecao de variantes avalia em validacao antes de
    # montar as fusoes. No Yelp so roda o protocolo global: la o item e o restaurante, e
    # mascarar pelo restaurante da query deixaria um unico candidato.
    ks = tuple(cfg["evaluation"]["ks"])
    all_protocols = {"global": False, "intra_restaurante": True}
    wanted = cfg["evaluation"].get("protocols", list(all_protocols))
    unknown = set(wanted) - set(all_protocols)
    if unknown:
        raise SystemExit(f"protocolo desconhecido em evaluation.protocols: {sorted(unknown)}")

    # Desligado nos configs porque repetir o prato favorito e normal em comida, mas a
    # chave precisa chegar ao protocolo para nao virar parametro morto no YAML.
    exclude_seen = bool(cfg["evaluation"].get("exclude_seen", False))
    seen_by_user = None
    if exclude_seen:
        seen_by_user = (
            split.train.assign(_code=split.train["item_id"].map(store.item_index))
            .dropna(subset=["_code"])
            .groupby("user_id")["_code"]
            .apply(lambda s: set(s.astype(int)))
            .to_dict()
        )

    n_bootstrap = int(cfg["evaluation"].get("n_bootstrap", 0))

    def evaluate_scorers(to_eval: dict[str, object], queries: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for protocol, within in [(p, all_protocols[p]) for p in wanted]:
            for name, scorer in to_eval.items():
                metrics = run_protocol(
                    scorer, queries, store.item_index, store.n_items + 1,
                    within_restaurant=within, ks=ks, popularity=popularity,
                    exclude_seen=exclude_seen, seen_by_user=seen_by_user,
                    n_bootstrap=n_bootstrap,
                    **(protocol_kwargs if within else {}),
                )
                rows.append({"protocol": protocol, "model": name, **metrics})
                log.info(
                    "[%s] %-28s r@1=%.4f [%.4f, %.4f] r@10=%.4f ndcg@10=%.4f cov@10=%.3f",
                    protocol, name,
                    metrics.get("recall@1", float("nan")),
                    metrics.get("recall@1_lo", float("nan")),
                    metrics.get("recall@1_hi", float("nan")),
                    metrics.get("recall@10", float("nan")), metrics.get("ndcg@10", float("nan")),
                    metrics.get("coverage@10", float("nan")),
                )
        return pd.DataFrame(rows)

    # Protocolo de referencia para as escolhas em validacao: o intra-restaurante quando
    # existe, que e o cenario real do Comies.
    main_protocol = "intra_restaurante" if "intra_restaurante" in wanted else wanted[0]

    scorers: dict[str, object] = {
        "random": RandomScorer(seed=cfg["seed"]),
        "most_popular": MostPopular(split.train, store.item_index, store.n_items + 1),
        "context_popularity": ContextPopularity(split.train, store.item_index, store.n_items + 1),
        "restaurant_popularity": RestaurantPopularity(
            split.train, store.item_index, store.n_items + 1,
            store.item_restaurant_np, store.restaurant_index,
        ),
        "item_knn": ItemKNN(split.train, store.item_index, store.n_items + 1),
    }

    # Duas representacoes: a taxonomia e o que gera a preferencia no simulador, e o
    # embedding de sentenca e um proxy ruidoso dela. Compara-las separa "conteudo nao
    # ajuda" de "esta representacao de conteudo nao ajuda".
    for repr_name, matrix in content_matrices(items, store, text_emb).items():
        for agg in ("max", "mean"):
            name = f"content_knn_{repr_name}_{agg}"
            scorers[name] = ContentKNN(
                matrix, store.item_index, store.n_items + 1, split.train,
                name=name, aggregate=agg,
            )

    # Boa parte das consultas tem como alvo um item que o usuario ja pediu; sem esta
    # baseline, qualquer metodo que capture repeticao parece esperto sem motivo.
    scorers["personal_history"] = PersonalHistory(
        split.train, store.item_index, store.n_items + 1
    )

    # Toda escolha entre alternativas se decide aqui, no `split.val`, nunca no teste.
    log.info("=== avaliacao em validacao (selecao de variantes) ===")
    val_results = evaluate_scorers(scorers, val_queries)

    content_names = [n for n in scorers if n.startswith("content_knn_")]
    best_content = None
    if content_names:
        val_main = val_results[val_results["protocol"] == main_protocol].set_index("model")
        ranked = val_main.loc[[n for n in content_names if n in val_main.index], "recall@1"]
        best_content = str(ranked.idxmax())
        log.info(
            "melhor kNN de conteudo em validacao (%s, recall@1): %s (%.4f)",
            main_protocol, best_content, ranked.max(),
        )

    # A popularidade concentra as recomendacoes e o kNN de conteudo as espalha, entao
    # acertam consultas distintas. O historico pessoal e ortogonal aos dois.
    fusions = {
        "fusion_pop_history": ["most_popular", "personal_history"],
    }
    if best_content is not None:
        fusions["fusion_pop_content"] = ["most_popular", best_content]
        fusions["fusion_pop_content_history"] = ["most_popular", best_content, "personal_history"]

    for name, parts in fusions.items():
        scorers[name] = RankFusion([scorers[p] for p in parts], name=name)

    log.info("=== avaliacao das fusoes em validacao ===")
    val_results = pd.concat(
        [val_results, evaluate_scorers({n: scorers[n] for n in fusions}, val_queries)],
        ignore_index=True,
    )

    variants = [("two_tower", True, True)]
    if cfg["ablations"]["no_context"]:
        variants.append(("two_tower_no_context", False, True))
    if cfg["ablations"]["no_content"]:
        variants.append(("two_tower_no_content", True, False))

    for name, use_ctx, use_content in variants:
        log.info("=== treinando %s ===", name)
        model = build_two_tower(store, cfg, use_ctx, use_content)
        model = train_model(model, store, split.train, val_queries, cfg, device)
        scorers[name] = TwoTowerScorer(model, store, device, cfg["model"]["max_history"], name)

    # Oracle so existe no sintetico, onde os parametros do gerador sao conhecidos.
    world_path = data_dir / "latent_world.npz"
    if world_path.exists():
        from foodrec.synth.oracle import Oracle
        from foodrec.synth.taste import LatentWorld

        synth_cfg = load_config(f"configs/{args.dataset}.yaml")
        world = LatentWorld.load(world_path)
        oracle = Oracle(
            world, items, synth_cfg["mechanisms"],
            choice_temperature=synth_cfg["simulation"]["choice_temperature"],
        )
        scorers["oracle"] = OracleScorer(
            oracle, store.item_index, world, store.item_restaurant_np, store.restaurant_index
        )
        log.info("oracle carregado (teto de Bayes disponivel)")

    # Uma passada so, com o conjunto de modelos ja fechado.
    log.info("=== avaliacao em teste (reportada no artigo) ===")
    df = evaluate_scorers(scorers, test_queries)

    # As regras do gerador sao conjuntivas e disparam em poucas interacoes, entao o efeito
    # do contexto se dilui na media global. Fatiar so faz sentido no sintetico, onde a
    # regra e conhecida; no Yelp o contexto e medido pela ablacao `no_context`.
    if world_path.exists():
        from foodrec.eval.slices import context_gain_report, evaluate_by_slice, rule_fires_mask

        fires = rule_fires_mask(test_queries)
        slice_df = evaluate_by_slice(
            scorers, test_queries,
            {"regra_dispara": fires, "regra_nao_dispara": ~fires,
             "todas": pd.Series(True, index=test_queries.index)},
            store.item_index, store.n_items + 1,
            within_restaurant=True, **protocol_kwargs,
        )
        slice_df.to_csv(out_dir / "context_slices.csv", index=False)
        log.info("--- ganho do contexto por fatia (recall@1) ---\n%s",
                 context_gain_report(slice_df).to_string())

    # Reusa os scorers treinados, so refatia as queries de teste. Item e restaurante
    # frios exigem retreino e ficam em coldstart_items.py.
    from foodrec.eval.coldstart import user_coldstart_curve

    cold_within = "intra_restaurante" in wanted
    cold = user_coldstart_curve(
        scorers, test_queries, split.train, store.item_index, store.n_items + 1,
        within_restaurant=cold_within, **(protocol_kwargs if cold_within else {}),
    )
    cold.to_csv(out_dir / "coldstart.csv", index=False)
    zero_hist = cold[cold.history_size == "0"]
    if len(zero_hist):
        log.info("--- cold-start, usuarios com 0 interacoes (n=%d) ---",
                 int(zero_hist.n_queries.iloc[0]))
        for _, r in zero_hist.sort_values("recall@1", ascending=False).iterrows():
            log.info("  %-24s r@1=%.4f r@10=%.4f", r["model"], r["recall@1"], r["recall@10"])

    val_results.to_csv(out_dir / "results_val.csv", index=False)
    df.to_csv(out_dir / "results.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    log.info("resultados -> %s (validacao em results_val.csv)", out_dir / "results.csv")

    _sanity_checks(df)


def _sanity_checks(df: pd.DataFrame, metric: str = "recall@1") -> None:
    """Ordem esperada dos resultados.

    Reprova quando a popularidade nao bate o random ou quando o modelo supera o oracle;
    baseline vencer o Two-Tower e resultado legitimo e sai so como aviso. Usa recall@1
    porque no protocolo intra-restaurante o @10 e quase degenerado.
    """
    log.info("=== checagens de sanidade (%s) ===", metric)
    ok = True

    for protocol in df.protocol.unique():
        sub = df[df.protocol == protocol].set_index("model")[metric]

        if "random" in sub and "most_popular" in sub and sub["most_popular"] <= sub["random"]:
            log.error("[%s] popularidade nao bate random -- pipeline quebrado", protocol)
            ok = False

        if "oracle" in sub:
            gap = sub["oracle"] - sub.get("two_tower", 0)
            log.info("[%s] oracle %.4f | two_tower %.4f | gap %.4f", protocol,
                     sub["oracle"], sub.get("two_tower", float("nan")), gap)
            if sub["oracle"] < sub.get("two_tower", 0):
                log.error("[%s] modelo supera o oracle -- vazamento ou oracle mal especificado", protocol)
                ok = False
            elif gap < 0.02:
                log.warning(
                    "[%s] two_tower ~ oracle (gap %.4f): a tarefa esta saturada. "
                    "Aumentar item_noise e regerar antes de reportar qualquer numero.",
                    protocol, gap,
                )

        if "two_tower" in sub:
            baselines = sub[baselines_only(sub.index)]
            best, gain = baselines.max(), sub["two_tower"] - baselines.max()
            if gain < 0:
                log.warning(
                    "[%s] two_tower %.4f perde para %s (%.4f), diferenca %+.4f. Nao e falha "
                    "de execucao: e o resultado a ser reportado no artigo.",
                    protocol, sub["two_tower"], baselines.idxmax(), best, gain,
                )
            else:
                log.info("[%s] two_tower %.4f vs melhor baseline %.4f (%+.4f)",
                         protocol, sub["two_tower"], best, gain)

    log.info("checagens de sanidade: %s", "OK" if ok else "FALHARAM")


if __name__ == "__main__":
    main()
