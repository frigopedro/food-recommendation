"""Carregamento de configuracao.

Um experimento e definido por (arquivo YAML, seed). O hash do config entra no nome do
diretorio de saida para dois experimentos com hiperparametros diferentes nao se
sobrescreverem.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def config_hash(cfg: dict[str, Any]) -> str:
    """Hash estavel do conteudo, para nomear diretorios de saida."""
    payload = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:10]
