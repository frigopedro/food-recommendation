"""Controle central de aleatoriedade.

Nenhum modulo chama `np.random.*` no nivel global; todos recebem um `Generator` daqui.
Fixar a seed reproduz a ordem dos lotes, a amostragem de negativos e a inicializacao dos
pesos, mas nao garante bit-exatidao entre maquinas: os runs rodam em `mps`, que nao tem o
equivalente ao `cudnn.deterministic`.
"""

from __future__ import annotations

import random

import numpy as np

DEFAULT_SEED = 42


def rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Gerador numpy isolado. Preferir sempre a `np.random.*` global."""
    return np.random.default_rng(seed)


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Fixa todas as fontes de aleatoriedade do processo."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # o pipeline de dados roda sem torch instalado
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Desliga a autotune do cuDNN: custa velocidade, mas na escala deste projeto
    # reprodutibilidade vale mais.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
