UV := uv run
CFG := configs/catalog.yaml

# Fonte do catalogo. `kaggle` = dump publico real (exige ~/.kaggle/kaggle.json).
# `demo` = catalogo procedural, APENAS para verificar o pipeline -- nunca para resultados.
SOURCE ?= kaggle_ubereats

.PHONY: help setup catalog catalog-demo weather weather-yelp synth synth-density \
        train-synth train-density train-yelp capacity coldstart-items coldstart-restaurants \
        yelp-data report paper test lint format clean all

help:
	@echo "setup                instala dependencias"
	@echo "catalog              baixa e normaliza o dump de cardapios (SOURCE=$(SOURCE))"
	@echo "catalog-demo         catalogo procedural, so para smoke test do pipeline"
	@echo "weather              historico climatico (Open-Meteo) das cidades do catalogo"
	@echo "synth                gera V1/V2/V3 + parametros do oracle"
	@echo "synth-density        gera a varredura de densidade (22/60/150 pedidos por usuario)"
	@echo "train-synth          baselines + Two-Tower nas 3 versoes do gerador"
	@echo "train-density        varredura de densidade -- testa a hipotese de esparsidade"
	@echo "capacity             o modelo consegue decorar um subconjunto minusculo?"
	@echo "coldstart-items      cold-start de item (exige retreino)"
	@echo "coldstart-restaurants cold-start de restaurante (onboarding de cliente novo)"
	@echo "weather-yelp         clima real das cidades do Yelp (roda antes de yelp-data)"
	@echo "yelp-data            prepara o Yelp Open Dataset"
	@echo "train-yelp           validacao externa"
	@echo "report               tabelas .tex + figuras -> paper/"
	@echo "paper                report + compila paper/main.pdf (tectonic)"
	@echo "test                 pytest"
	@echo "lint                 ruff check"
	@echo "format               ruff format (reescreve 26 arquivos -- ver nota no alvo)"
	@echo "all                  catalog -> weather -> synth -> train-synth -> report"

setup:
	uv sync --extra dev

catalog:
	$(UV) python -m foodrec.scraping.normalize --config $(CFG) --source $(SOURCE)

catalog-demo:
	$(UV) python -m foodrec.scraping.normalize --config $(CFG) --source demo

weather:
	$(UV) python -m foodrec.scraping.weather --config $(CFG)

synth:
	$(UV) python -m foodrec.synth.simulator --config configs/synth_v1.yaml
	$(UV) python -m foodrec.synth.simulator --config configs/synth_v2.yaml
	$(UV) python -m foodrec.synth.simulator --config configs/synth_v3.yaml

train-synth:
	$(UV) python -m foodrec.train.run --config configs/model_synth.yaml --dataset synth_v1
	$(UV) python -m foodrec.train.run --config configs/model_synth.yaml --dataset synth_v2
	$(UV) python -m foodrec.train.run --config configs/model_synth.yaml --dataset synth_v3

# Varredura de densidade. synth_v3 (22 pedidos/usuario) ja e o primeiro ponto da curva;
# medium (60) e dense (150) completam. Ver o cabecalho de configs/synth_medium.yaml.
synth-density:
	$(UV) python -m foodrec.synth.simulator --config configs/synth_medium.yaml
	$(UV) python -m foodrec.synth.simulator --config configs/synth_dense.yaml

train-density:
	$(UV) python -m foodrec.train.run --config configs/model_synth.yaml --dataset synth_medium
	$(UV) python -m foodrec.train.run --config configs/model_synth.yaml --dataset synth_dense

# Teste de capacidade: separa "bug de otimizacao" de "problema de generalizacao".
# Treina sem regularizacao num subconjunto minusculo e mede Recall@1 NO TREINO, contra o
# teto imposto pelo tamanho das cestas -- num pedido de 3 itens, Recall@1 nao passa de 1/3,
# entao comparar contra 1,0 reprovaria um modelo que decorou tudo.
capacity:
	$(UV) python -m foodrec.train.capacity --config configs/model_synth.yaml --dataset synth_v3

coldstart-items:
	$(UV) python -m foodrec.train.coldstart_items --config configs/model_synth.yaml --dataset synth_v3

# Duas medidas, porque a pergunta do onboarding tem duas leituras.
#
# A global ("o item do restaurante novo aparece no topo do catalogo inteiro?") sai
# DEGENERADA: recall@1 = 0,0000 para todos, inclusive o aleatorio. Fica no repositorio
# porque o resultado negativo e informativo -- um restaurante recem-cadastrado nao e
# descoberto espontaneamente --, nao porque discrimine modelos.
#
# A intra-restaurante e a pergunta acionavel: o cliente ABRIU a pagina do restaurante
# novo; sabemos ranquear o cardapio dele?
coldstart-restaurants:
	$(UV) python -m foodrec.train.coldstart_items --config configs/model_synth.yaml \
		--dataset synth_v3 --by-restaurant --cold-fraction 0.10
	$(UV) python -m foodrec.train.coldstart_items --config configs/model_synth.yaml \
		--dataset synth_v3 --by-restaurant --cold-fraction 0.10 --within-restaurant

# O clima do Yelp VEM PRIMEIRO: as interacoes so podem ser construidas quando ha clima
# para juntar a elas, e `yelp-data` aborta se a cobertura ficar abaixo do minimo.
weather-yelp:
	$(UV) python -m foodrec.scraping.weather --config configs/yelp.yaml \
		--points-from yelp --out data/processed/weather_yelp.parquet

yelp-data: weather-yelp
	$(UV) python -m foodrec.data.yelp --config configs/yelp.yaml

train-yelp:
	$(UV) python -m foodrec.train.run --config configs/model_yelp.yaml --dataset yelp

report:
	$(UV) python -m foodrec.report.build

# Regenera as tabelas ANTES de compilar, de proposito: compilar sem isso produz um PDF
# com numeros de um estado anterior do projeto, que e o modo mais facil de publicar um
# resultado desatualizado sem perceber.
#
# tectonic e nao pdflatex: ele baixa sozinho os pacotes que faltam, entao nao exige uma
# instalacao completa de TeX Live para quem for reproduzir o relatorio.
paper: report
	cd paper && tectonic -X compile main.tex

all: catalog weather synth train-synth report

test:
	$(UV) pytest -q

# `ruff check` apenas -- ele pega o que importa (imports mortos, bugs, ordenacao).
#
# O `ruff format --check` FOI REMOVIDO daqui de proposito: ele reescreveria 26 dos 51
# arquivos, desfazendo o alinhamento manual dos comentarios de decisao e das tabelas de
# dados, que neste repositorio carregam boa parte da documentacao. Um alvo de lint que
# falha sempre deixa de ser rodado, e ai o `check` -- que e util -- some junto.
# Para adotar o formatador de vez, rode `make format` uma unica vez e commite o resultado.
lint:
	$(UV) ruff check src tests

format:
	$(UV) ruff format src tests

# Nao apaga results/: aqueles CSVs sao versionados e sustentam as tabelas do artigo.
clean:
	rm -rf runs/ .pytest_cache .ruff_cache
