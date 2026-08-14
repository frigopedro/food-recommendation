"""Monta todas as tabelas e figuras do relatorio a partir dos artefatos em runs/.

`make report` executa este modulo. Ele NAO treina nada -- consome apenas o que os runs
deixaram em disco, o que mantem a geracao do artigo barata e reproduzivel a partir de
resultados ja obtidos.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import pandas as pd

from foodrec.config import load_config
from foodrec.paths import (
    CONFIGS,
    PAPER_FIGURES,
    PAPER_TABLES,
    PROCESSED,
    RESULTS,
    ROOT,
    RUNS,
    rel,
)
from foodrec.report import figures, tables

log = logging.getLogger(__name__)

VERSIONS = ("synth_v1", "synth_v2", "synth_v3")

# synth_v3 e o ponto mais esparso (22 pedidos/usuario) e o dataset principal; medium e
# dense so mudam `mean_orders_per_user`.
DENSITY_SWEEP = ("synth_v3", "synth_medium", "synth_dense")


def _orders_per_user(datasets: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Pedidos por usuario de cada dataset, lidos do config que o gerou.

    Vem do YAML e nao de uma constante no codigo do relatorio: o eixo x da figura precisa
    ser o valor que de fato produziu os dados, senao a curva mente sem avisar.
    """
    out = {}
    for name in datasets:
        cfg_path = CONFIGS / f"{name}.yaml"
        if cfg_path.exists():
            out[name] = load_config(cfg_path)["simulation"]["mean_orders_per_user"]
        else:
            log.warning("config de %s nao encontrado; a densidade ficara ausente", name)
    return out


def _is_quick(run_dir: Path) -> bool:
    """Run gerado com `--quick`, isto e, com epocas de smoke test.

    Um run rapido e mais NOVO que o run bom, entao a selecao por mtime o escolheria e o
    artigo passaria a reportar um teste de fumaca de 3 epocas sem nenhum aviso. O marcador
    fica no config.json porque o results.csv nao tem onde guardar essa informacao.
    """
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return False
    return bool(json.loads(cfg_path.read_text(encoding="utf-8")).get("quick", False))


def latest_run_dir(dataset: str) -> Path | None:
    """Diretorio do run mais recente daquele dataset.

    Os diretorios sao nomeados `<dataset>_<hash_do_config>`, entao varias configuracoes
    coexistem; a mais recente e a que o relatorio usa por padrao. Um run so conta se
    chegou a escrever `results.csv` -- diretorio de run interrompido nao entra no artigo.
    """
    candidates = sorted(RUNS.glob(f"{dataset}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for d in candidates:
        if not (d / "results.csv").exists():
            continue
        if _is_quick(d):
            log.info("ignorando %s: run de smoke test (--quick)", d.name)
            continue
        return d
    return None


def warn_if_stale(dataset: str, run_dir: Path) -> bool:
    """Avisa quando o run e MAIS ANTIGO que os dados que ele diz descrever.

    Um run anterior a regeracao dos dados produz um `results.csv` valido que descreve um
    dataset que nao existe mais, e nada no artefato denuncia. Comparar mtimes e grosseiro
    mas pega o caso que importa: dados regerados depois do ultimo treino.
    """
    data = PROCESSED / dataset / "interactions.parquet"
    results = run_dir / "results.csv"
    if not data.exists() or not results.exists():
        return False
    if results.stat().st_mtime >= data.stat().st_mtime:
        return False
    log.warning(
        "RUN DESATUALIZADO: %s foi escrito ANTES de %s ser regerado. O resultado descreve "
        "dados que nao existem mais -- retreine com `make train-synth` antes de reportar.",
        results, data,
    )
    return True


def mismatched_models(by_dataset: dict[str, pd.DataFrame]) -> str:
    """Descreve a divergencia quando os runs comparados nao tem os mesmos modelos.

    As tabelas de ablacao e de densidade comparam datasets entre si, e a coluna "melhor
    baseline" e um maximo sobre os modelos de cada run. Se um dataset foi retreinado
    depois de um baseline novo entrar no codigo e outro nao, o maximo sai de conjuntos
    diferentes. O `warn_if_stale` nao pega isso: os runs sao novos, so nao sao
    contemporaneos entre si. Devolve string vazia quando a comparacao e valida.
    """
    models = {name: frozenset(df["model"]) for name, df in by_dataset.items()}
    if len(set(models.values())) <= 1:
        return ""

    common = frozenset.intersection(*models.values())
    partes = [
        f"{name} (a mais: {sorted(m - common) or 'nenhum'})"
        for name, m in models.items()
    ]
    return "conjuntos de modelos diferentes entre os runs -- " + "; ".join(partes)


def can_compare(
    by_dataset: dict[str, pd.DataFrame],
    caption: str,
    command: str,
    label: str,
    filename: str,
) -> bool:
    """Decide se uma tabela comparativa pode ser gerada; se nao, escreve o [PENDENTE].

    Duas razoes para nao gerar, e cada uma pede uma mensagem propria: faltam datasets
    treinados, ou os que existem nao sao comparaveis entre si. Dizer "precisa de 2
    datasets" quando ha tres, so de versoes diferentes do codigo, manda quem le procurar
    o problema no lugar errado.
    """
    if len(by_dataset) >= 2:
        divergencia = mismatched_models(by_dataset)
        if not divergencia:
            return True
        log.error("%s NAO gerada: %s. Retreine todos os datasets com o mesmo codigo.",
                  filename, divergencia)
    else:
        log.warning("%s precisa de pelo menos 2 datasets treinados; rode `%s`",
                    filename, command)

    tables.write(tables.placeholder(caption, command, label=label), filename)
    return False


def latest_results(dataset: str) -> pd.DataFrame | None:
    """results.csv do run mais recente daquele dataset, copiado para `results/`.

    `runs/` fica fora do git, mas as tabelas do artigo citam no cabecalho o arquivo de
    origem dos numeros, e uma citacao para arquivo ignorado nao resolve em nenhum clone.
    Copiar o que foi consumido versiona so esses poucos KB.
    """
    d = latest_run_dir(dataset)
    if d is None:
        log.warning("nenhum resultado encontrado para %s", dataset)
        return None
    path = d / "results.csv"
    warn_if_stale(dataset, d)

    RESULTS.mkdir(parents=True, exist_ok=True)
    published = RESULTS / f"{dataset}.csv"
    shutil.copyfile(path, published)
    log.info("%s -> %s (publicado em %s)", dataset, path, rel(published))

    return pd.read_csv(path).assign(_source=rel(published))


def run_artifact(dataset: str, filename: str) -> pd.DataFrame | None:
    """Artefato auxiliar (`coldstart.csv`, `context_slices.csv`) do run mais recente.

    Estes arquivos vivem DENTRO do diretorio do run: sao especificos do dataset e da
    configuracao, e le-los de um caminho global misturaria resultados de datasets
    diferentes na mesma tabela sem nenhum sinal de que isso aconteceu.
    """
    d = latest_run_dir(dataset)
    if d is None:
        return None
    path = d / filename
    if not path.exists():
        log.warning("%s nao encontrado em %s", filename, d)
        return None

    RESULTS.mkdir(parents=True, exist_ok=True)
    published = RESULTS / f"{dataset}_{filename}"
    shutil.copyfile(path, published)
    log.info("%s -> %s (publicado em %s)", filename, path, rel(published))

    return pd.read_csv(path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Gera tabelas e figuras do relatorio")
    parser.add_argument("--main-dataset", default="synth_v3")
    args = parser.parse_args()

    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)

    main_results = latest_results(args.main_dataset)
    if main_results is not None:
        source = main_results["_source"].iloc[0]
        # So o dado interpolado escapa: `synth_v3` tem um `_` que o LaTeX leria como
        # subscrito, mas a legenda em si e texto autorado e pode conter LaTeX.
        dataset_tex = tables.tex_escape(args.main_dataset)
        # Os dois protocolos na mesma tabela: com 17 modelos, duas tabelas separadas
        # custam quase uma pagina do limite de 15. Sem `_` no label, que o hyperref
        # trata como chave.
        log.info("tabela -> %s", tables.write(
            tables.results_table_dual(
                main_results,
                caption=(
                    f"Resultados em {dataset_tex} nos dois protocolos, com IC de 95\\% por "
                    "bootstrap sobre as consultas na métrica de comparação principal. Melhor "
                    "valor por coluna em negrito; o oracle fica fora da comparação porque "
                    "delimita o teto alcançável."
                ),
                label="tab:results",
                source=source,
            ),
            "results_main.tex",
        ))

        # A tabela do README sai daqui pelo mesmo motivo que as do artigo.
        log.info("tabela -> %s", tables.write_readme_table(
            tables.readme_results_table(main_results), ROOT / "README.md",
        ))

    by_version = {}
    for v in VERSIONS:
        df = latest_results(v)
        if df is not None:
            by_version[v] = df

    if can_compare(
        by_version,
        "Ablação do gerador (V1/V2/V3): ganho do Two-Tower sobre a melhor baseline "
        "conforme o gerador deixa de ser trivial.",
        "make train-synth",
        label="tab:ablation-generator",
        filename="ablation_generator.tex",
    ):
        log.info("tabela -> %s", tables.write(tables.ablation_table(by_version), "ablation_generator.tex"))
        log.info("figura -> %s", figures.generator_ablation(by_version))

    # Hipotese de esparsidade: synth_v3 (22 pedidos/usuario), synth_medium (60) e
    # synth_dense (150) sao identicos em todo o resto.
    by_density = {d: latest_results(d) for d in DENSITY_SWEEP}
    by_density = {d: r for d, r in by_density.items() if r is not None}
    if can_compare(
        by_density,
        "Varredura de densidade por pedidos/usuário.",
        "make synth-density \\&\\& make train-density",
        label="tab:density",
        filename="density.tex",
    ):
        orders = _orders_per_user(by_density)
        log.info("tabela -> %s",
                 tables.write(tables.density_table(by_density, orders), "density.tex"))
        log.info("figura -> %s", figures.density_sweep(by_density, orders))

    # Fatias de contexto, que sao a pergunta de pesquisa.
    slices = run_artifact(args.main_dataset, "context_slices.csv")
    slice_tex = None
    if slices is not None:
        try:
            slice_tex = tables.context_slice_table(slices)
        except ValueError as exc:
            log.warning("fatias de contexto: %s", exc)
    if slice_tex is None:
        slice_tex = tables.placeholder(
            "Efeito das features de contexto por fatia de disparo de regra.",
            f"make train-synth (dataset {args.main_dataset})",
            label="tab:context-slices",
        )
    log.info("tabela -> %s", tables.write(slice_tex, "context_slices.tex"))

    # As mesmas fatias no ponto mais denso, em tabela separada: la o modelo ja supera a
    # popularidade, entao "ele usa o contexto?" nao se confunde com "ele aprende algo?".
    dense = DENSITY_SWEEP[-1]
    dense_slices = run_artifact(dense, "context_slices.csv")
    dense_tex = None
    if dense_slices is not None:
        try:
            dense_tex = tables.context_slice_table(
                dense_slices,
                caption=(
                    "Efeito das features de contexto no ponto mais denso da varredura "
                    f"({tables.tex_escape(dense)}), recall@1. Comparar com a "
                    "Tabela~\\ref{tab:context-slices}: aqui o ganho se concentra na fatia "
                    "em que alguma regra dispara, mas a magnitude continua da ordem do "
                    "ruído entre execuções."
                ),
                label="tab:context-slices-dense",
            )
        except ValueError as exc:
            log.warning("fatias de contexto (%s): %s", dense, exc)
    if dense_tex is None:
        dense_tex = tables.placeholder(
            "Efeito das features de contexto no ponto mais denso da varredura.",
            "make synth-density \\&\\& make train-density",
            label="tab:context-slices-dense",
        )
    log.info("tabela -> %s", tables.write(dense_tex, "context_slices_dense.tex"))

    cold = run_artifact(args.main_dataset, "coldstart.csv")
    if cold is not None:
        log.info("tabela -> %s", tables.write(tables.coldstart_table(cold), "coldstart.tex"))
        log.info("figura -> %s", figures.coldstart_curve(cold))

    # Cold-start de item e restaurante exige retreino, entao vem de
    # `make coldstart-items` / `make coldstart-restaurants`, nao do run principal.
    for kind in ("item", "restaurant", "restaurant_within"):
        path = RUNS / f"coldstart_{kind}.csv"
        target = "coldstart-items" if kind == "item" else "coldstart-restaurants"
        if path.exists():
            log.info("tabela -> %s", tables.write(
                tables.coldstart_items_table(pd.read_csv(path), kind=kind),
                f"coldstart_{kind}.tex",
            ))
        else:
            log.warning("%s ausente; rode `make %s`", path.name, target)
            tables.write(
                tables.placeholder(
                    f"Cold-start de {'item' if kind == 'item' else 'restaurante'}: "
                    "entidades ausentes do treino.",
                    f"make {target}",
                    label=f"tab:coldstart-{kind.replace('_', '-')}",
                ),
                f"coldstart_{kind}.tex",
            )

    yelp = latest_results("yelp")
    if yelp is not None:
        log.info("tabela -> %s", tables.write(
            tables.results_table(
                yelp,
                protocol="global",
                caption=(
                    "Validação externa no Yelp Open Dataset, protocolo global, com IC de "
                    "95\\% por bootstrap sobre as consultas. O item aqui é o restaurante e "
                    "não o prato, de modo que a tabela valida a arquitetura e as features "
                    "contextuais, mas não a granularidade do Comies. Não há oracle, porque "
                    "os dados não foram gerados e não há parâmetro conhecido."
                ),
                label="tab:results-yelp",
                source=yelp["_source"].iloc[0],
            ),
            "results_yelp.tex",
        ))
    else:
        log.warning("sem resultados do Yelp; rode `make yelp-data && make train-yelp`")
        tables.write(
            tables.placeholder(
                "Validação externa no Yelp Open Dataset. Exige o dump em "
                "\\texttt{data/raw/yelp/} (https://www.yelp.com/dataset).",
                "make yelp-data \\&\\& make train-yelp",
                label="tab:results-yelp",
            ),
            "results_yelp.tex",
        )

    inter_path = PROCESSED / args.main_dataset / "interactions.parquet"
    items_path = PROCESSED / "items.parquet"
    if inter_path.exists() and items_path.exists():
        interactions = pd.read_parquet(inter_path)
        items = pd.read_parquet(items_path)
        log.info("figura -> %s", figures.popularity_distribution(interactions))
        log.info("figura -> %s", figures.context_effect(interactions, items))

    log.info("pronto. Compile com: cd paper && pdflatex main.tex")


if __name__ == "__main__":
    main()
