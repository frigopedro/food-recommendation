"""Caminhos canonicos do projeto.

Centralizado para que nenhum modulo construa caminhos relativos ao cwd -- scripts,
notebooks e testes rodam de diretorios diferentes.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

RAW_YELP = RAW / "yelp"
RAW_WEATHER = RAW / "weather"

RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
PAPER_FIGURES = PAPER / "figures"
PAPER_TABLES = PAPER / "tables"

_ALL_DIRS = [
    RAW_YELP,
    RAW_WEATHER,
    INTERIM,
    PROCESSED,
    RUNS,
    RESULTS,
    PAPER_FIGURES,
    PAPER_TABLES,
]


def ensure_dirs() -> None:
    for d in _ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    """Caminho relativo a raiz do repositorio, para citar procedencia.

    As tabelas do artigo carregam no cabecalho o arquivo de onde cada numero veio. Com
    caminho absoluto esse comentario aponta para o home de uma maquina so e nao resolve em
    nenhum clone -- que e exatamente o oposto de rastreabilidade.
    """
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:  # fora do repositorio: melhor absoluto do que errado
        return str(path)
