"""Fontes de catalogo.

Cada adaptador devolve `(restaurants, items)` no contrato de `schema.py`. O resto do
pipeline nao sabe qual foi usado.

Fontes avaliadas antes da escolha:

  iFood            403 Cloudflare, inclusive com navegador headless.
  Anota AI         403 Cloudflare.
  DeliveryDireto   robots.txt proibe `/store-api`, o endpoint do cardapio.
  aiqfome          robots.txt permissivo, mas o catalogo exige sessao com endereco.
  Uber Eats (dump) escolhida: dump publico no Kaggle, coletado por terceiro, com nome,
                   descricao, preco e categoria por item.
"""

from __future__ import annotations

from foodrec.scraping import demo_catalog, kaggle_menus

# Sao duas fontes, entao um dict resolve sem precisar de registro por decorator.
SOURCES = {
    "kaggle_ubereats": kaggle_menus.load,
    "demo": demo_catalog.load,
}


def get_source(name: str):
    if name not in SOURCES:
        raise KeyError(f"fonte de catalogo desconhecida: {name!r}; disponiveis: {sorted(SOURCES)}")
    return SOURCES[name]
