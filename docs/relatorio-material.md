# Material para o relatório

Tudo aqui é extraído do código e dos artefatos em `results/`. Cada afirmação aponta para
`arquivo:linha` ou para a coluna de um CSV. Nenhum número foi escrito à mão: os valores
citados no texto abaixo são referências a onde encontrá-los, não cópias.

Companheiro deste arquivo: `docs/calibracao.md`, o caderno de laboratório com o histórico
das hipóteses testadas e refutadas.

---

## 1. Protocolo experimental

### Tarefa

Recomendação top-N com feedback implícito. Não há predição de nota — não existe RMSE nem
MAE em lugar nenhum do repositório. A unidade de avaliação é o **pedido**, não a interação
isolada: `to_order_queries` (`src/foodrec/data/splits.py:119`) agrega as interações por
`order_id`, de modo que uma consulta tem um conjunto de itens-alvo, não um só.

Dois protocolos de ranqueamento (`src/foodrec/eval/protocols.py`):

- **global** — candidatos = catálogo inteiro. É o que a literatura reporta; serve para
  comparabilidade externa.
- **intra-restaurante** — candidatos restritos ao cardápio do restaurante da consulta. É o
  cenário real do produto: o cliente está sentado em um restaurante e só pode pedir dali.
  Neste regime a popularidade é uma baseline **forte**, com dezenas de candidatos e não
  milhares.

O ranqueamento é sempre sobre o conjunto completo de candidatos, nunca sobre negativos
amostrados (`protocols.py:14-16`), seguindo Krichene & Rendle (KDD 2020): métricas com
negativos amostrados são enviesadas e podem inverter a ordem entre modelos.

### Dados

Três fontes, com origens diferentes e papéis diferentes:

| Fonte | O que é | Como obter |
|---|---|---|
| Catálogo de itens | Dump público de cardápios do Uber Eats (EUA), no Kaggle | Automático via API do Kaggle (`src/foodrec/scraping/kaggle_menus.py:32`), exige `~/.kaggle/kaggle.json` |
| Interações | **Sintéticas**, geradas pelo simulador do projeto | `make synth` (`src/foodrec/synth/simulator.py`) |
| Clima | Real, ERA5 via Open-Meteo Archive | Automático, sem chave (`src/foodrec/scraping/weather.py:31`) |
| Validação externa | Yelp Open Dataset | Download manual em https://www.yelp.com/dataset, descompactar em `data/raw/yelp/` |

O ponto metodológico central: **não há usuários reais**. O catálogo é real e serve de
substrato; as interações são simuladas sobre ele. O projeto ataca a objeção de
circularidade em três frentes — validação externa no Yelp, gerador não-trivial com fatores
latentes que o modelo não observa, e um oracle que dá o teto de Bayes.

### Divisão treino/validação/teste

**Corte temporal global por quantil** — não é aleatório, não é leave-one-out
(`src/foodrec/data/splits.py:42-64`): as interações são ordenadas por `ts` e cortadas nos
quantis 0,80 e 0,90. As frações são de **interações**, não de dias. `val_frac: 0.10` e
`test_frac: 0.10` (`configs/model_synth.yaml`).

O histórico de cada consulta é estritamente causal (`splits.py:67-85`): a fatia
`items[max(0, i - max_len) : i]` é exclusiva em `i`, então a própria interação nunca entra
no seu histórico. `max_history: 20`.

**Sutileza a declarar no relatório:** o histórico de validação e teste é construído sobre o
dataset completo, não sobre a partição isolada (`splits.py:88-116`). Isso não é vazamento —
em produção, ao recomendar em janeiro, o sistema conhece os pedidos de dezembro — mas tem
uma consequência que precisa aparecer: a baseline `personal_history` enxerga o histórico
dentro do próprio período de teste, o que a `most_popular` não faz. As duas não veem a
mesma informação, e isso deve estar na legenda da tabela.

Estatísticas ajustadas **apenas no treino** (`src/foodrec/data/datasets.py:83-85`,
`116-123`): ticket médio, número de pedidos, último timestamp, contagens de item. O
vocabulário de usuários também sai só do treino (`datasets.py:90`), então usuário não visto
mapeia para o código 0 = padding. O vocabulário de itens sai do **catálogo**, o que é
correto: um item frio precisa existir como candidato.

### Modelo

Two-Tower (dual encoder), `src/foodrec/models/towers.py`.

- **Torre de query**: embedding de usuário (64) + média mascarada do histórico (64) +
  embedding do restaurante (32) + one-hots de contexto + features numéricas → MLP
  `[256, 128] → 64`, saída L2-normalizada.
- **Torre de item**: embedding do item (64) + restaurante (32) + categoria (16) + features
  densas de conteúdo + projeção linear do embedding textual (384 → 64) → mesma MLP, saída
  L2-normalizada.
- Cada MLP é `Linear → ReLU → Dropout` duas vezes, mais um `Linear` final (`towers.py:34`).

Três decisões que valem parágrafo no relatório:

1. **O contexto entra só na torre de query.** O mesmo usuário na sexta à noite é uma
   *query* diferente do mesmo usuário na terça ao meio-dia; o item não muda.
2. **Tabela de embeddings de item compartilhada** entre o pooling de histórico e a torre de
   item (estilo YouTube-DNN), e tabela de restaurante compartilhada entre as duas torres.
   Sem isso as torres aprendem noções desalinhadas do mesmo objeto.
3. **ID dropout (p = 0,2)** é o mecanismo de cold-start: zerando o vetor de ID inteiro em
   20% dos exemplos de treino, a rede aprende a operar sem ele. Um item ou usuário novo em
   inferência é apenas o caso limite disso — não existe caminho de código especial
   (`towers.py:94-98`, `157-159`).

A temperatura é aprendível, parametrizada em log para permanecer positiva, com piso em 0,01.

O encoder de sentença (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensões) é usado
**congelado e offline**, como feature — não é treinado aqui.

### Treino

Tudo em `configs/model_synth.yaml` e `configs/model_yelp.yaml`.

| Item | Valor | Onde |
|---|---|---|
| Otimizador | AdamW | `train/train.py:149` |
| Learning rate | 0,003 | `configs/model_synth.yaml` |
| Weight decay | 1e-5 | idem |
| Schedule | `CosineAnnealingLR(T_max=epochs)`, passo por época | `train.py:150`, `234` |
| Batch size | 1024 | config — lotes maiores = mais negativos in-batch |
| Épocas | 25 (`--quick` força 3) | config |
| Early stopping | Recall@`val_k` de validação, paciência 4, restaura os melhores pesos | `train.py:235-252` |
| `val_k` | 1 no sintético, 10 no Yelp | config |
| Grad clipping | norma 1,0 | `train.py:228` |
| Dropout | 0,2 nas MLPs; 0,2 de ID dropout | config |
| Perda | Softmax amostrada, negativos in-batch, correção logQ | `models/losses.py` |
| Negativos extras | 0 uniformes + 48 difíceis do mesmo cardápio (sintético); 512 + 0 (Yelp) | config |
| Hardware | Apple MPS (preferido a CUDA) | `train.py:27-32` |

A perda é `cross_entropy` sobre a diagonal de `query @ item.T / temperatura`, com três
refinamentos: **correção logQ** (Yi et al., 2019) subtraindo `log p(item)` dos logits,
**máscara de falsos negativos** quando duas linhas do lote têm o mesmo positivo, e
negativos difíceis amostrados do próprio cardápio do item positivo.

### Métricas

Todas binárias sobre relevância, calculadas por consulta e depois promediadas
(`src/foodrec/eval/metrics.py`): Recall@K, HitRate@K, NDCG@K (desconto log2, IDCG limitado
a `min(|rel|, k)`), MAP@K, MRR@K, Coverage@K e Novelty@K. K ∈ {1, 5, 10, 20}.

A métrica de referência é **Recall@1**. O motivo está em `train/run.py:_sanity_checks`: no
protocolo intra-restaurante o cardápio tem algumas dezenas de itens, então Recall@10 é
quase degenerado — até o ranqueador aleatório marca alto acertando 10 de 16 candidatos. Uma
métrica que não separa aleatório de oracle também não separa modelo bom de modelo ruim.

Desde esta versão, todo Recall@1 vem acompanhado de **intervalo de confiança de 95% por
bootstrap sobre as consultas** (colunas `recall@1_lo` e `recall@1_hi` em `results.csv`,
`n_bootstrap: 1000`). Sem ele, uma diferença de 0,0001 entre dois modelos não sustenta
afirmação nenhuma — e o artigo reportava exatamente esse tipo de diferença.

### Reprodutibilidade

Seed 42, fixada em `random`, `numpy`, `torch`, `torch.cuda`, com
`cudnn.deterministic = True` e `benchmark = False` (`src/foodrec/seed.py`). Cada módulo
recebe um `np.random.Generator` isolado em vez de usar o estado global.

**Limitação honesta:** os runs deste projeto rodam em `mps` (Apple Metal), e o backend
Metal não oferece a garantia de determinismo que `cudnn.deterministic` dá em CUDA. Rodar de
novo na mesma máquina reproduz os números; rodar em outra pode mudar os últimos dígitos.

---

## 2. Baselines

Oito baselines, mais duas ablações do modelo proposto e um teto. É o material do critério
de análise crítica.

| Modelo | O que mede | Onde |
|---|---|---|
| `random` | Piso absoluto | `models/baselines.py` |
| `most_popular` | Contagens globais de treino | idem |
| `context_popularity` | Contagens por `(faixa de hora, dia da semana)`, com queda para a popularidade global quando o balde tem menos de 50 observações | idem |
| `restaurant_popularity` | Popularidade mascarada ao restaurante da consulta | idem |
| `item_knn` | Filtragem colaborativa item-item por co-ocorrência, normalizada por popularidade | idem |
| `personal_history` | Repetição de pedido, ponderada por frequência e recência (`decay = 0.9`) | idem |
| `content_knn_{taxonomia,texto}_{max,mean}` | Similaridade de conteúdo item-item por cosseno, agregada sobre o histórico | idem |
| `fusion_*` | Reciprocal Rank Fusion (k = 60) entre os sinais acima | idem |
| `two_tower_no_context` / `no_content` | Ablações da proposta | `train/run.py` |
| `oracle` | Teto de Bayes: ranqueia pela utilidade verdadeira do gerador | `synth/oracle.py` |

**Não existe** baseline de fatoração de matrizes (BPR, ALS, MF). `item_knn` é o único
comparador colaborativo. Se um avaliador cobrar, essa é a lacuna a admitir.

Duas observações para a leitura das tabelas:

- Sob o protocolo intra-restaurante, `restaurant_popularity` produz números **idênticos** a
  `most_popular`, porque o protocolo já aplica a máscara. As duas linhas só divergem no
  protocolo global. Vale nota de rodapé ou remoção de uma delas na tabela intra.
- `personal_history` enxerga histórico do próprio período de teste (ver seção 1). O número
  é real, mas a comparação com `most_popular` não é entre iguais.

---

## 3. Experimentos que não funcionaram

Todos documentados em `docs/calibracao.md` e nas mensagens de commit. Nenhum ficou como
código morto no repositório — é a seção mais forte do trabalho e ela já estava escrita.

1. **Normalização analítica `sqrt(d_z)` do termo de gosto.** Produzia um termo de
   personalização 47× menor que a qualidade do item; na prática os dados não tinham
   personalização nenhuma. Substituída por calibração empírica. Foi um teste que pegou, não
   inspeção de código. (`calibracao.md:15-30`)
2. **Calibrar o gerador para um Gini entre 0,5 e 0,6.** Gerava um experimento sem poder
   estatístico — o oracle ficava apenas 1,11× acima da popularidade. Substituída pelo alvo
   de razão `oracle_r@1 / pop_r@1`. A varredura completa está preservada.
   (`calibracao.md:47-78`)
3. **Hipótese "a esparsidade não é o gargalo" — retratada.** Apoiava-se num Recall@1 de
   validação colhido de um treino que **nunca completou**. Está em tachado no arquivo, com o
   erro de método nomeado. (`calibracao.md:155-161`)
4. **8 negativos difíceis (0,5% das colunas do softmax) — sem efeito.** O raciocínio
   sobrevive nos comentários de `configs/model_synth.yaml`. (`calibracao.md:163-165`)
5. **48 negativos difíceis + 0 uniformes — funcionou na validação, não transferiu para o
   teste.** O diagnóstico correto foi "o ganho era ruído da amostra de validação de 4.000
   consultas", e o projeto **não** foi então procurar no teste. (`calibracao.md:167-171`)
6. **`exposure_size` fixo em 14 → `exposure_fraction`.** (`calibracao.md:112-116`)
7. **Cold-start de restaurante sob o protocolo global — degenerado.** Recall@1 = 0,0000
   para todos, inclusive o aleatório. Mantido no repositório porque o resultado negativo é
   informativo: um restaurante recém-cadastrado não é descoberto espontaneamente. O Makefile
   explica por que ficou.
8. **A ablação V1/V2/V3 construída sobre runs obsoletos.** Os runs de V1 e V2 eram de 50
   minutos *antes* do catálogo real ser construído. A tabela comparava V1/V2 no catálogo
   demo contra V3 no catálogo real: a queda era troca de substrato, não efeito do gerador.
   Hoje há `warn_if_stale` e um teste. (commit `c28f3b1`)
9. **A verificação de calibração nº 4 estava errada e foi retratada no lugar.** Previa que
   o ganho cresceria de V1 para V3; não cresce. (`calibracao.md:424-431`)
10. **Fontes de dados brasileiras.** iFood e Anota AI respondem 403 via Cloudflare;
    DeliveryDireto proíbe o endpoint do cardápio no `robots.txt`; aiqfome exige sessão com
    endereço. O caminho fechado é resultado de metodologia, não detalhe de implementação —
    está no docstring de `src/foodrec/scraping/sources.py`.
11. **O teste de capacidade com limiar fixo em 0,5.** Declarou bug de otimização onde não
    havia: com cestas de 2,42 itens em média, Recall@1 no treino não pode passar de 0,4825,
    e o modelo tinha atingido exatamente isso com `hit_rate@1 = 1.0` — memorização perfeita.
    A versão atual compara contra o teto calculado, não contra uma constante
    (`train/capacity.py:112-116`).

---

## 4. Vazamento de dados e erros metodológicos

### Corrigido nesta versão

**Três decisões de modelagem eram tomadas olhando o conjunto de teste**, e os comentários do
código citavam números de teste como evidência: o default `exclude_history=False` do
`ContentKNN`, a receita de fusão, e qual das quatro variantes de kNN de conteúdo entraria
nas fusões.

O repositório já tinha a máquina para fazer isso certo — `split.val` existia e só
alimentava o early stopping. Agora `train/run.py` avalia todos os scorers em validação,
grava `results_val.csv`, e deriva dali a escolha de variante e a receita de fusão. O
conjunto de teste é avaliado uma vez só, com o conjunto de modelos já fechado.

Vale registrar em Lições Aprendidas que a escolha resultante foi **a mesma** — a variante
de texto com agregação `max` vence também em validação. A decisão estava certa; o
procedimento que a produziu é que não era defensável. Essa distinção é o ponto.

### Declarado, não corrigido

1. **K-core do Yelp aplicado antes do corte temporal** (`src/foodrec/data/yelp.py:123-131`).
   Se um usuário sobrevive ao filtro depende da contagem de reviews dele *depois* do corte.
   É prática padrão na literatura de RecSys, mas é um vazamento brando e precisa estar
   declarado. Hoje é irrelevante na prática porque não há run do Yelp.
2. **Padronização do `ContentKNN` sobre o catálogo inteiro**
   (`src/foodrec/models/baselines.py`). Média e desvio saem de todos os itens, não só dos
   vistos no treino. Não é vazamento de comportamento futuro — são atributos fixos do item,
   conhecidos no cadastro — mas é um ajuste fora do treino e está anotado no código.
3. **Dependência não testada de ordenação estável** (`src/foodrec/data/splits.py:101-102`).
   O código depende de `sort_values("ts")` ser estável para que itens do mesmo pedido, com
   `ts` idêntico, não entrem no histórico um do outro. Funciona com o padrão do pandas, mas
   nada testa isso; uma troca para ordenação instável vazaria companheiros de cesta em
   silêncio.
4. **A métrica de parada não é a métrica reportada** (`src/foodrec/train/train.py:_validate`).
   O early stopping usa Recall@1 **global**, sem máscara de restaurante, enquanto o
   resultado principal é intra-restaurante. Anotado no código.
5. **`CosineAnnealingLR(T_max=25)` combinado com paciência 4** significa que o schedule de
   learning rate normalmente não completa.

### Verificado e limpo

- Early stopping e seleção de modelo **não** tocam o teste (`train.py:235-252` monitora
  `split.val`).
- Estatísticas de usuário e contagens de item saem só do treino, com o motivo documentado.
- Negativos de treino vêm só dos cardápios de treino e nunca são usados na avaliação.
- A avaliação ranqueia o catálogo completo, sem negativos amostrados.

---

## 5. Reprodutibilidade das figuras e tabelas

Isto já era um ponto forte e ficou mais forte.

- `src/foodrec/report/build.py` é o único ponto de entrada (`make report`). Ele **não treina
  nada** — consome apenas artefatos de disco. Gera as 11 tabelas `.tex` e as 5 figuras
  `.pdf` que `paper/main.tex` inclui via `\input`.
- `notebooks/` está vazio. Nenhuma figura foi feita ad-hoc.
- Nenhum número é copiado à mão para dentro das tabelas; cada `.tex` gerado carrega no
  cabeçalho o CSV de origem.
- Tabela sem run correspondente recebe um marcador `[PENDENTE]` visível, de modo que
  `paper/main.tex` compila em qualquer estado do projeto e o que falta aparece no PDF em vez
  de sumir.

Três correções feitas nesta versão:

1. **Procedência resolvível.** Os comentários apontavam para caminhos absolutos dentro de
   `runs/`, que está no `.gitignore` — não resolviam em nenhum clone. Agora `make report`
   copia todo CSV que consumiu para `results/`, que é versionado, e o comentário cita o
   caminho relativo ao repositório.
2. **Smoke test não vira mais resultado do artigo.** A seleção de run era por data de
   modificação apenas, e um run `--quick` de 3 épocas é sempre o mais recente. Agora
   `--quick` grava um marcador no `config.json` e o relatório pula esses runs.
3. **Uma definição só de "baseline".** A tabela principal filtrava por lista de permissão e
   a de ablação por lista de exclusão; um baseline novo sumia de uma e virava "melhor
   baseline" na outra, movendo a coluna de ganho do artigo. As três consumidoras
   (`report/tables.py`, `report/figures.py`, `train/run.py`) agora importam
   `src/foodrec/models/__init__.py`.

### Pendência para conferência manual

`paper/main.tex` tem mais de 25 números **escritos à mão** no texto corrido — nas
proximidades das linhas 357-359, 370-371, 399, 459-471, 481-485, 523-524 e 582-584. Eles não
são regenerados por `make report` e dessincronizam da tabela ao lado a cada re-treino.
Depois de qualquer re-treino, conferir esses trechos contra os `.tex` regenerados.
