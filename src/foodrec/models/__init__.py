"""Familias de modelo.

As checagens de sanidade, a tabela de ablacao e a figura correspondente precisam separar
proposta, teto e baseline; a definicao fica aqui para as tres nao divergirem.
"""

from __future__ import annotations

PROPOSED = ("two_tower", "two_tower_no_context", "two_tower_no_content")
CEILING = ("oracle",)


def baselines_only(models) -> list[str]:
    """Os modelos que competem como baseline: nem proposta, nem teto."""
    excluded = set(PROPOSED) | set(CEILING)
    return [m for m in models if m not in excluded]
