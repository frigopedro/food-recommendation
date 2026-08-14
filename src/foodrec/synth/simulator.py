"""Simulador de interacoes usuario-item.

Quatro mecanismos que uma Two-Tower nao expressa diretamente, e que por isso garantem um
gap entre o modelo e o oracle: complementaridade de cesta (a escolha do 2o item depende
do 1o), saciedade (a utilidade decai com o consumo recente e se recupera com o tempo),
vies de exposicao (o usuario escolhe de um conjunto amostrado, nao do cardapio inteiro) e
deriva temporal de z_u. A ablacao V1/V2/V3 liga esses mecanismos em etapas.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from foodrec.config import load_config
from foodrec.paths import PROCESSED, ensure_dirs
from foodrec.synth.context import (
    DOW_NAMES,
    N_CTX_FEATURES,
    Context,
    build_rule_matrix,
    hour_bucket,
    rule_bonus,
)
from foodrec.synth.taste import CATEGORIES, LatentWorld, build_latent_world

log = logging.getLogger(__name__)

# Bonus de utilidade de adicionar um item da categoria-coluna quando a cesta ja tem um da
# categoria-linha. Assimetrica: pedir prato e depois bebida e comum; o inverso, menos.
COMPLEMENT: dict[tuple[str, str], float] = {
    ("prato_principal", "bebida_nao_alcoolica"): 2.2,
    ("prato_principal", "bebida_alcoolica"): 1.4,
    ("prato_principal", "sobremesa"): 1.6,
    ("prato_principal", "acompanhamento"): 1.3,
    ("lanche", "acompanhamento"): 2.4,
    ("lanche", "bebida_nao_alcoolica"): 2.3,
    ("lanche", "sobremesa"): 0.9,
    ("entrada", "prato_principal"): 1.8,
    ("entrada", "bebida_alcoolica"): 1.5,
    ("combo", "sobremesa"): 0.8,
    ("bebida_alcoolica", "entrada"): 1.7,
    ("bebida_alcoolica", "bebida_alcoolica"): 0.7,  # a segunda cerveja
    # Repetir a mesma categoria no mesmo pedido e improvavel.
    ("prato_principal", "prato_principal"): -1.5,
    ("lanche", "lanche"): -1.2,
    ("sobremesa", "sobremesa"): -1.4,
}

# Multiplicadores por faixa horaria: sem essa concentracao a feature de horario vira ruido.
HOUR_WEIGHTS = np.array(
    # 0h                                   12h                                  23h
    [0.4, 0.2, 0.1, 0.1, 0.1, 0.2, 0.6, 1.2, 1.6, 1.2, 1.4, 3.0,
     4.5, 3.2, 1.6, 1.0, 1.1, 1.8, 3.6, 4.8, 3.6, 2.0, 1.2, 0.7],
    dtype=np.float64,
)
DOW_WEIGHTS = np.array([0.9, 0.85, 0.9, 1.0, 1.35, 1.5, 1.15], dtype=np.float64)  # seg..dom


def gini(counts: np.ndarray) -> float:
    """Coeficiente de Gini da distribuicao de popularidade.

    Datasets reais de recomendacao ficam tipicamente em 0.6-0.8; abaixo disso o catalogo
    esta uniforme demais e a baseline de popularidade fica fraca sem motivo.
    """
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def _complement_matrix(items: pd.DataFrame) -> np.ndarray:
    """(n_categories, n_items) -- bonus por item dado que a cesta contem cada categoria."""
    cat_index = {c: i for i, c in enumerate(CATEGORIES)}
    item_cat = items["category"].map(cat_index).to_numpy()
    mat = np.zeros((len(CATEGORIES), len(items)), dtype=np.float32)
    for (src, dst), weight in COMPLEMENT.items():
        mat[cat_index[src], item_cat == cat_index[dst]] = weight
    return mat


def _sample_timestamps(
    n: int, start: pd.Timestamp, end: pd.Timestamp, rng: np.random.Generator
) -> pd.DatetimeIndex:
    """Timestamps com sazonalidade realista de hora do dia e dia da semana."""
    span_days = (end - start).days
    days = rng.integers(0, span_days, size=n)
    dates = start + pd.to_timedelta(days, unit="D")

    dow = dates.dayofweek.to_numpy()
    keep = rng.random(n) < (DOW_WEIGHTS[dow] / DOW_WEIGHTS.max())
    # Reamostra os rejeitados uma vez so; sobra um vies leve.
    if (~keep).any():
        redo = rng.integers(0, span_days, size=(~keep).sum())
        dates = dates.to_numpy().copy()
        dates[~keep] = (start + pd.to_timedelta(redo, unit="D")).to_numpy()
        dates = pd.DatetimeIndex(dates)

    hours = rng.choice(24, size=n, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())
    minutes = rng.integers(0, 60, size=n)
    return pd.DatetimeIndex(dates) + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")


def _weather_lookup(weather: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], tuple[str, bool]]:
    keys = list(zip(weather["city"], weather["ts"], strict=True))
    vals = list(zip(weather["temp_bucket"], weather["is_raining"], strict=True))
    return dict(zip(keys, vals, strict=True))


def simulate(
    items: pd.DataFrame,
    restaurants: pd.DataFrame,
    weather: pd.DataFrame,
    cfg: dict,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, LatentWorld]:
    """Gera as interacoes. Devolve `(interactions, latent_world)`."""
    flags = cfg["mechanisms"]
    sim = cfg["simulation"]

    n_users = sim["n_users"]
    world = build_latent_world(
        items,
        n_users=n_users,
        d_z=sim["d_z"],
        n_ctx_features=N_CTX_FEATURES,
        rng=rng,
        item_noise=sim["item_noise"],
        user_noise=sim["user_noise"],
        display_zipf_exponent=sim["display_zipf_exponent"],
        appeal_scale=sim["appeal_scale"],
        taste_scale=sim["taste_scale"],
    )

    rule_matrix = build_rule_matrix(items)
    comp_matrix = _complement_matrix(items)
    price_z = np.clip(items["price_z"].to_numpy(dtype=np.float32), -3, 3)
    item_cat_idx = items["category"].map({c: i for i, c in enumerate(CATEGORIES)}).to_numpy()

    # Posicoes das linhas de `items` de cada restaurante.
    item_pos = {rid: np.flatnonzero(items["restaurant_id"].to_numpy() == rid)
                for rid in restaurants["restaurant_id"]}
    rest_ids = restaurants["restaurant_id"].to_numpy()
    rest_city = dict(zip(restaurants["restaurant_id"], restaurants["city"], strict=True))

    wx = _weather_lookup(weather)
    wx_cities = {c for c, _ in wx}
    start = pd.Timestamp(sim["start_date"])
    end = pd.Timestamp(sim["end_date"])

    # Repertorio de restaurantes que o usuario conhece, por afinidade media do cardapio:
    # usuarios vegetarianos frequentam lugares com mais opcao vegetariana.
    menu_affinity = np.stack(
        [world.z_item[item_pos[rid]].mean(axis=0) if len(item_pos[rid]) else np.zeros(sim["d_z"])
         for rid in rest_ids]
    ).astype(np.float32)
    affinity = world.z_user @ menu_affinity.T                     # (n_users, n_rest)
    affinity += rng.normal(0, 0.5, size=affinity.shape)           # ninguem so vai ao lugar otimo

    repertoire_size = sim["repertoire_size"]
    repertoire = np.argsort(-affinity, axis=1)[:, :repertoire_size]

    activity = rng.lognormal(np.log(sim["mean_orders_per_user"]), 0.55, size=n_users)
    tau = sim["choice_temperature"]
    eps = sim["epsilon_random"]

    records: list[dict] = []
    order_counter = 0

    for u in range(n_users):
        n_orders = max(1, int(round(activity[u])))
        timestamps = _sample_timestamps(n_orders, start, end, rng)
        # Escolha de restaurante enviesada para o topo do repertorio.
        rep = repertoire[u]
        rep_p = np.linspace(1.0, 0.3, len(rep))
        rep_p /= rep_p.sum()
        chosen_rest = rng.choice(rep, size=n_orders, p=rep_p)

        z_u = world.z_user[u].copy()
        b_u = world.ctx_affinity_user[u]
        lam = world.price_sensitivity[u]

        last_seen: dict[int, pd.Timestamp] = {}   # posicao do item -> ultimo consumo
        order_index = np.argsort(timestamps)      # cronologico: saciedade exige ordem

        for oi in order_index:
            ts = timestamps[oi]
            rid = rest_ids[chosen_rest[oi]]
            menu = item_pos[rid]
            if len(menu) < 3:
                continue

            city = rest_city[rid]
            if city in wx_cities:
                temp_bucket, raining = wx.get((city, ts.floor("h")), ("ameno", False))
            else:
                temp_bucket, raining = "ameno", False

            ctx = Context(
                hour_bucket=hour_bucket(ts.hour),
                temp_bucket=temp_bucket,
                is_weekend=bool(ts.dayofweek >= 5),
                is_raining=bool(raining),
            )
            ctx_vec = ctx.to_vector()

            # O gosto do usuario nao e estatico ao longo de 12 meses.
            if flags["temporal_drift"]:
                months = (ts.year - start.year) * 12 + (ts.month - start.month)
                drift = rng.normal(0, sim["drift_per_month"] * np.sqrt(max(months, 0)), size=z_u.shape)
                z_now = z_u + drift.astype(np.float32)
            else:
                z_now = z_u

            # `item_appeal` e o termo compartilhado entre usuarios e produz a concentracao
            # de popularidade.
            base = world.z_item[menu] @ z_now - lam * price_z[menu] + world.item_appeal[menu]

            if flags["context_rules"]:
                base = base + rule_bonus(ctx, rule_matrix)[menu]

            if flags["user_context_modulation"]:
                # Produto triplo usuario x item x contexto, nao aditivo.
                base = base + (world.ctx_affinity_item[menu] * b_u * ctx_vec).sum(axis=1)

            if flags["satiation"] and last_seen:
                seen_pos = np.array([p for p in last_seen if p in set(menu.tolist())], dtype=int)
                if len(seen_pos):
                    delta_days = np.array(
                        [(ts - last_seen[p]).total_seconds() / 86400.0 for p in seen_pos]
                    )
                    penalty = sim["satiation_weight"] * np.exp(-delta_days / sim["satiation_halflife_days"])
                    local = np.searchsorted(menu, seen_pos)
                    base[local] -= penalty.astype(np.float32)

            # Fracao do cardapio, nao numero absoluto: com cardapios de 15 a 200 itens um
            # teto fixo exporia o menu inteiro dos pequenos.
            n_expose = int(round(sim["exposure_fraction"] * len(menu)))
            n_expose = int(np.clip(n_expose, sim["min_exposure"], sim["max_exposure"]))
            n_expose = min(n_expose, len(menu))
            if flags["exposure_bias"]:
                p = world.display_propensity[menu].astype(np.float64)
                p = p / p.sum()
            else:
                p = None
            exposed_local = rng.choice(len(menu), size=n_expose, replace=False, p=p)

            n_items_order = 1 + rng.binomial(sim["max_extra_items"], sim["extra_item_prob"]) \
                if flags["basket_complementarity"] else 1
            basket_local: list[int] = []
            order_id = f"o{order_counter:07d}"
            order_counter += 1

            for pos in range(n_items_order):
                avail = np.array([e for e in exposed_local if e not in basket_local])
                if len(avail) == 0:
                    break

                util = base[avail].copy()
                if flags["basket_complementarity"] and basket_local:
                    for prev in basket_local:
                        util += comp_matrix[item_cat_idx[menu[prev]]][menu[avail]]

                if rng.random() < eps:
                    pick = int(rng.choice(len(avail)))          # exploracao pura
                else:
                    logits = util / tau
                    logits -= logits.max()
                    prob = np.exp(logits)
                    prob /= prob.sum()
                    pick = int(rng.choice(len(avail), p=prob))

                local = int(avail[pick])
                basket_local.append(local)
                global_pos = int(menu[local])
                last_seen[global_pos] = ts

                records.append(
                    {
                        "user_id": world.user_ids[u],
                        "item_id": world.item_ids[global_pos],
                        "restaurant_id": rid,
                        "order_id": order_id,
                        "ts": ts,
                        "position_in_order": pos,
                        "price": float(items["price"].to_numpy()[global_pos]),
                        "city": city,
                        "dow": DOW_NAMES[ts.dayofweek],
                        "hour": int(ts.hour),
                        "hour_bucket": ctx.hour_bucket,
                        "temp_bucket": ctx.temp_bucket,
                        "is_weekend": ctx.is_weekend,
                        "is_raining": ctx.is_raining,
                    }
                )

        if (u + 1) % 1000 == 0:
            log.info("  %d/%d usuarios simulados (%d interacoes)", u + 1, n_users, len(records))

    interactions = pd.DataFrame.from_records(records).sort_values("ts").reset_index(drop=True)
    return interactions, world


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Gera um dataset sintetico de interacoes")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["seed"])

    items = pd.read_parquet(PROCESSED / "items.parquet")
    restaurants = pd.read_parquet(PROCESSED / "restaurants.parquet")
    weather = pd.read_parquet(PROCESSED / "weather.parquet")

    log.info("Gerando %s: %d itens, %d restaurantes", cfg["version"], len(items), len(restaurants))
    interactions, world = simulate(items, restaurants, weather, cfg, rng)

    out_dir = PROCESSED / cfg["version"]
    out_dir.mkdir(parents=True, exist_ok=True)
    interactions.to_parquet(out_dir / "interactions.parquet", index=False)
    world.save(out_dir / "latent_world.npz")

    log.info("--- %s ---", cfg["version"])
    log.info("interacoes: %d | usuarios: %d | itens distintos: %d | pedidos: %d",
             len(interactions), interactions.user_id.nunique(),
             interactions.item_id.nunique(), interactions.order_id.nunique())
    log.info("itens por pedido: %.2f", len(interactions) / interactions.order_id.nunique())
    log.info("periodo: %s -> %s", interactions.ts.min(), interactions.ts.max())
    counts = interactions.item_id.value_counts()
    log.info("concentracao: top-10%% dos itens = %.1f%% das interacoes",
             100 * counts.head(max(1, len(counts) // 10)).sum() / len(interactions))
    log.info("Gini da popularidade (global): %.3f", gini(counts.to_numpy()))
    # Gini intra-restaurante: no cenario Comies os candidatos sao o cardapio da mesa em
    # que o usuario esta, nao o catalogo inteiro.
    within = interactions.groupby(["restaurant_id", "item_id"]).size().reset_index(name="n")
    per_rest = within.groupby("restaurant_id")["n"].apply(lambda s: gini(s.to_numpy()))
    log.info("Gini intra-restaurante: mediana %.3f (p10 %.3f, p90 %.3f)",
             per_rest.median(), per_rest.quantile(0.1), per_rest.quantile(0.9))
    log.info("salvo em %s", out_dir)


if __name__ == "__main__":
    main()
