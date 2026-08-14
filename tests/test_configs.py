"""Contrato dos arquivos de configuracao.

Abrir cada config e conferir as chaves que o treino le custa milissegundos e pega alvos
do Makefile apontando para arquivos inexistentes, que so falhariam ao rodar. Fixam
tambem a disciplina da varredura de densidade: os tres datasets so podem diferir em
`mean_orders_per_user`.
"""

from __future__ import annotations

import pytest

from foodrec.config import load_config
from foodrec.paths import CONFIGS

MODEL_CONFIGS = ["model_synth.yaml", "model_yelp.yaml"]

# Chaves lidas por foodrec/train/run.py e foodrec/train/train.py.
REQUIRED = {
    "split": ["val_frac", "test_frac"],
    "model": ["embed_dim", "out_dim", "hidden", "dropout", "max_history", "id_dropout",
              "temperature"],
    "training": ["epochs", "batch_size", "lr", "weight_decay", "grad_clip", "patience",
                 "val_k", "log_q_correction", "n_extra_negatives"],
    "evaluation": ["ks", "n_bootstrap", "exclude_seen"],
    "ablations": ["no_context", "no_content"],
}

VALID_PROTOCOLS = {"global", "intra_restaurante"}


@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_model_config_has_all_training_keys(name):
    cfg = load_config(CONFIGS / name)
    assert "seed" in cfg

    for section, keys in REQUIRED.items():
        assert section in cfg, f"{name}: falta a secao `{section}`"
        for key in keys:
            assert key in cfg[section], f"{name}: falta `{section}.{key}`"


@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_declared_protocols_are_known(name):
    """`run.py` aborta em protocolo desconhecido; melhor descobrir aqui."""
    protocols = load_config(CONFIGS / name)["evaluation"].get("protocols")
    if protocols is not None:
        assert set(protocols) <= VALID_PROTOCOLS, f"{name}: protocolo invalido"
        assert protocols, f"{name}: lista de protocolos vazia"


def test_yelp_does_not_use_within_restaurant_protocol():
    """No Yelp o item E o restaurante: mascarar deixaria um unico candidato.

    Todo modelo marcaria Recall@1 = 1.0 -- um nao-resultado com aparencia de resultado.
    """
    protocols = load_config(CONFIGS / "model_yelp.yaml")["evaluation"]["protocols"]
    assert "intra_restaurante" not in protocols


def test_yelp_does_not_request_hard_negatives():
    """Negativos "do mesmo restaurante" formam um conjunto vazio quando ha 1 item por
    restaurante."""
    cfg = load_config(CONFIGS / "model_yelp.yaml")
    assert cfg["training"].get("n_hard_negatives", 0) == 0


@pytest.mark.parametrize("name", ["synth_medium.yaml", "synth_dense.yaml"])
def test_density_sweep_varies_only_density(name):
    """Os pontos da curva precisam ser identicos ao V3 em tudo, menos na densidade."""
    base = load_config(CONFIGS / "synth_v3.yaml")
    other = load_config(CONFIGS / name)

    assert base["mechanisms"] == other["mechanisms"]

    divergentes = {
        k for k in set(base["simulation"]) | set(other["simulation"])
        if base["simulation"].get(k) != other["simulation"].get(k)
    }
    assert divergentes == {"mean_orders_per_user"}, (
        f"{name} diverge do V3 em {sorted(divergentes)}; um segundo eixo de variacao "
        "invalida a comparacao da varredura"
    )


def test_yelp_weather_window_matches_data_window():
    """Janelas divergentes fazem o join de clima falhar em silencio."""
    cfg = load_config(CONFIGS / "yelp.yaml")
    assert cfg["filters"]["start_date"] == cfg["weather"]["start_date"]
    assert cfg["filters"]["end_date"] == cfg["weather"]["end_date"]
