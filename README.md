# Recomendação de itens de cardápio com Two-Tower

Meu trabalho final da disciplina de Aprendizado Profundo (graduação, individual),
desenvolvido sobre o meu projeto de mestrado. Relatório em `paper/`.

Sistema de recomendação para cardápios digitais acessados por QR Code: ao substituir o
atendimento presencial, a plataforma remove também a recomendação que o garçom fazia.
Reconstruo essa capacidade com um modelo Two-Tower (dual encoder) sensível a contexto —
horário, dia da semana, clima — e o comparo contra um conjunto de baselines (popularidade,
Item-kNN, kNN de conteúdo, fusões) e contra um teto de Bayes calculável.

**As interações são sintéticas.** A plataforma ainda não tem usuários reais, então um
gerador que escrevi simula os pedidos sobre um catálogo real. Isso levanta uma objeção
legítima — um recomendador treinado e avaliado em dados que eu mesmo gerei tende a apenas
reaprender as regras da geração — que ataco em três frentes: validação externa no Yelp Open
Dataset, um gerador com fatores latentes que o modelo não observa, e um `oracle` que, por
conhecer os parâmetros do gerador, dá o recomendador ótimo. O gap entre o Two-Tower e o
oracle quantifica quanto da tarefa é genuinamente difícil.

## Instalação

Requer [uv](https://docs.astral.sh/uv/), que gerencia um Python 3.12 isolado (o Python do
sistema, 3.14 via Homebrew, é PEP 668 e não recebe os wheels de `torch`).

```bash
uv sync --extra dev
```

Sem `uv`, com um Python 3.12 e um virtualenv já ativo:

```bash
pip install -r requirements.txt
```

## Dados

Três fontes, nenhuma versionada neste repositório.

| Fonte | Como obter |
|---|---|
| Catálogo de cardápios (Uber Eats, EUA) | `make catalog` — baixa do Kaggle automaticamente; exige `~/.kaggle/kaggle.json` |
| Clima histórico (ERA5) | `make weather` — Open-Meteo Archive, sem chave de API |
| Interações | `make synth` — geradas pelo meu simulador |
| Yelp Open Dataset (validação externa) | Download manual em https://www.yelp.com/dataset (gratuito para uso acadêmico); descompactar os `.json` em `data/raw/yelp/` |

## Treinar e avaliar

```bash
make catalog        # catálogo de itens -> data/processed/
make weather        # clima real das cidades do catálogo
make synth          # gera V1, V2, V3 + parâmetros do oracle
make train-synth    # treina e avalia tudo nas 3 versões do gerador
make report         # tabelas .tex e figuras -> paper/
make paper          # o acima + compila paper/main.pdf
```

`make paper` usa [tectonic](https://tectonic-typesetting.github.io/) (`brew install tectonic`),
que baixa os pacotes LaTeX sob demanda e dispensa uma instalação completa do TeX Live.

Não escrevi um comando de avaliação separado: `make train-synth` treina, avalia e grava
`runs/<dataset>_<hash>/results.csv`. `make report` só lê disco, nunca treina.

Outros alvos (`make help` lista todos):

```bash
make synth-density && make train-density   # varredura de densidade por pedidos/usuário
make coldstart-items                       # item frio (exige retreino)
make coldstart-restaurants                 # restaurante recém-cadastrado
make capacity                              # o modelo consegue decorar um subconjunto mínimo?
make yelp-data && make train-yelp          # validação externa
make test                                  # pytest
```

Deixei todos os hiperparâmetros em `configs/model_synth.yaml` e `configs/model_yelp.yaml`.
Seed 42, fixada em `random`, `numpy` e `torch`. Rodei tudo em Apple MPS, cujo backend não
oferece a garantia de determinismo que `cudnn.deterministic` dá em CUDA: reexecutar na mesma
máquina reproduz os números, em outra pode mudar os últimos dígitos.

## Estrutura

```
src/foodrec/
  scraping/   normalização do catálogo e coleta de clima
  synth/      gerador sintético de interações + oracle (teto de Bayes)
  data/       splits temporais, features, pipeline do Yelp
  models/     Two-Tower, baselines e a definição de famílias de modelo
  train/      loops de treino, avaliação, cold-start e teste de capacidade
  eval/       métricas, protocolos de ranqueamento, fatias de contexto
  report/     geração das tabelas .tex e figuras a partir de results/
configs/      um YAML por experimento — fonte única dos hiperparâmetros
results/      CSVs que sustentam as tabelas do relatório (versionados)
runs/         saída bruta de cada execução (não versionada)
docs/         caderno de calibração e material do relatório
paper/        relatório LaTeX
tests/        pytest
```

## Resultados

Dataset `synth_v3`, protocolo intra-restaurante (candidatos restritos ao cardápio do
restaurante da consulta, que é o cenário real do produto). Métrica: Recall@1, com intervalo
de confiança de 95% por bootstrap sobre as consultas. Fonte: `results/synth_v3.csv`.

<!-- TABELA-RESULTADOS -->

| Modelo | Recall@1 | IC 95% | Recall@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|---|---|
| Aleatório | 0.0270 | [0.0251, 0.0290] | 0.2733 | 0.1581 | 0.9605 |
| Popularidade global | 0.0962 | [0.0928, 0.0996] | 0.5331 | 0.3568 | 0.1553 |
| Popularidade por contexto | 0.0884 | [0.0851, 0.0919] | 0.5021 | 0.3335 | 0.6651 |
| Popularidade no restaurante | 0.0962 | [0.0928, 0.0996] | 0.5331 | 0.3568 | 0.1553 |
| Item-kNN (co-ocorrência) | 0.0719 | [0.0688, 0.0751] | 0.4729 | 0.3014 | 0.8402 |
| Histórico pessoal (repetição) | 0.1714 | [0.1677, 0.1755] | 0.6066 | 0.4655 | 0.6884 |
| Content-kNN taxonomia (máx) | 0.0744 | [0.0716, 0.0773] | 0.4547 | 0.3003 | 0.8958 |
| Content-kNN taxonomia (média) | 0.0509 | [0.0480, 0.0535] | 0.3872 | 0.2384 | 0.8963 |
| Content-kNN texto (máx) | 0.0871 | [0.0840, 0.0899] | 0.4700 | 0.3281 | 0.9010 |
| Content-kNN texto (média) | 0.0558 | [0.0530, 0.0585] | 0.3677 | 0.2364 | 0.8808 |
| Fusão: pop. + conteúdo | 0.1163 | [0.1131, 0.1204] | 0.5431 | 0.3880 | 0.8908 |
| Fusão: pop. + histórico | 0.1471 | [0.1433, 0.1510] | 0.6045 | 0.4462 | 0.6819 |
| Fusão: pop. + conteúdo + histórico | 0.1455 | [0.1420, 0.1494] | 0.5657 | 0.4265 | 0.8827 |
| **Two-Tower (proposto)** | 0.0948 | [0.0913, 0.0982] | 0.5309 | 0.3557 | 0.1644 |
| &nbsp;&nbsp;ablação: sem contexto | 0.1014 | [0.0979, 0.1049] | 0.5509 | 0.3720 | 0.1980 |
| &nbsp;&nbsp;ablação: sem conteúdo | 0.0959 | [0.0924, 0.0995] | 0.5310 | 0.3561 | 0.1624 |
| _Oracle (teto de Bayes)_ | 0.1816 | [0.1769, 0.1862] | 0.7461 | 0.5461 | 0.8067 |

<!-- /TABELA-RESULTADOS -->

O `oracle` não compete: ele delimita o que é alcançável dado o processo gerador.

Tiro três leituras que os intervalos sustentam:

1. **O Two-Tower empata com a popularidade.** 0,0948 contra 0,0962, com intervalos que se
   sobrepõem quase inteiramente — a diferença não sustenta afirmação em nenhuma direção.
2. **O sinal dominante é repetição de pedido.** `personal_history`, que apenas conta o que
   o usuário já pediu ponderando por recência, marca 0,1714 e fica separado de todos os
   demais. O oracle está em 0,1816, e o intervalo dos dois quase se toca: quase toda a
   margem aprendível deste dataset é repetição. Ressalva: esta baseline enxerga o histórico
   do próprio período de teste, o que a popularidade não faz — as duas não veem a mesma
   informação.
3. **Remover o contexto não piora o modelo.** A ablação sem contexto marca 0,1014 contra
   0,0948 do modelo completo, com intervalos que mal se sobrepõem. As features de contexto
   não estão contribuindo no regime esparso.

O teste de capacidade (`make capacity`) mostra que o modelo memoriza perfeitamente um
subconjunto mínimo, então descarto bug de otimização — o problema é de generalização a
partir de cerca de 22 pedidos por usuário. Desenvolvo o diagnóstico em `docs/calibracao.md`.
