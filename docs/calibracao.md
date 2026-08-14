# Calibração do gerador sintético

Este documento registra as decisões de calibração e **por que** cada uma foi tomada.
Ele existe porque a crítica central ao projeto é que um recomendador treinado em dados
gerados pelo próprio autor pode apenas reaprender as regras da geração — e a defesa contra
essa crítica depende de as escolhas de calibração serem explícitas, medidas e auditáveis,
em vez de ajustadas até o resultado ficar bonito.

Todos os números abaixo foram medidos, não estimados.

---

## 1. Escala do termo de gosto pessoal

**Problema encontrado.** A normalização "natural" — dividir `z_u` e `z_i` por `sqrt(d_z)` —
está errada. Ela divide o produto interno por `d_z` inteiro, enquanto o produto interno de
dois vetores aleatórios de dimensão `d_z` só cresce com `sqrt(d_z)`.

**Efeito medido.** O termo de personalização ficou com desvio-padrão 0,064 contra 3,03 da
qualidade intrínseca do item — **47× menor**. Na prática os dados não tinham
personalização: nenhum recomendador personalizado poderia vencer uma contagem de
frequências, e o fracasso pareceria um resultado legítimo sobre a arquitetura.

**Correção.** Calibrar empiricamente contra um alvo explícito (`taste_scale`), amostrando
pares usuário-item e reescalando para que `std(<z_u, z_i>)` atinja o alvo. Não confiar em
normalização analítica.

**Como isso foi detectado.** Pelo teste `test_archetypes_drive_consumption`, que verifica
que usuários do arquétipo vegetariano consomem mais itens vegetarianos. Sem esse teste, o
erro só apareceria como um resultado negativo inexplicável no fim do projeto.

---

## 2. Qualidade intrínseca do item

Sem um termo de utilidade compartilhado entre usuários, a popularidade sai uniforme
(Gini 0,34) e a baseline de popularidade fica artificialmente fraca — o que infla o ganho
aparente do modelo. Todo cardápio tem o carro-chefe que todo mundo pede.

Adicionado `item_appeal ~ appeal_scale · t(3)` (cauda pesada, porque alguns pratos são
desproporcionalmente populares).

---

## 3. O alvo de calibração correto

**Primeira tentativa (errada).** Calibrar `appeal_scale` para que o Gini caísse na faixa de
datasets reais (0,5–0,6). Resultado: Gini 0,542 e um experimento **sem poder estatístico**.

Com essa configuração, o treino completo produziu:

| modelo | Recall@1 (intra-restaurante) |
|---|---|
| popularidade | 0,2200 |
| Two-Tower | 0,2189 |
| oracle | 0,2367 |

O oracle marcava apenas **1,11×** a popularidade. Quase nada do que era predizível dependia
de personalização, então o Two-Tower não tinha margem para ganhar — não por limitação da
arquitetura, mas por construção do dataset.

**Por que o Gini engana.** Ele é dirigido principalmente pelo **viés de exposição**
(`display_zipf_exponent`), não pela qualidade do item. Varrer `taste_scale` e
`appeal_scale` move a margem sem quase mexer no Gini:

| taste | appeal | Gini | pop r@1 | oracle r@1 | margem | razão |
|---|---|---|---|---|---|---|
| 2,0 | 1,8 | 0,542 | 0,2176 | 0,2408 | 0,0232 | 1,11× ← sem poder |
| 2,0 | 0,8 | 0,494 | 0,1879 | 0,2353 | 0,0474 | 1,25× |
| 3,0 | 0,8 | 0,555 | 0,1868 | 0,2455 | 0,0588 | 1,31× |
| 4,0 | 0,6 | 0,587 | 0,1934 | 0,2477 | 0,0543 | 1,28× |
| 3,0 | 0,4 | 0,545 | 0,1783 | 0,2415 | 0,0632 | **1,35× ← escolhido** |

**Alvo adotado: `oracle_r@1 / popularidade_r@1`** — a *razão de sinal*, ou seja, quanto do
predizível exige personalização. Abaixo de ~1,2× o experimento não distingue um
recomendador bom de uma contagem de frequências.

Configuração final: `taste_scale: 3.0`, `appeal_scale: 0.4`.

---

## 4. Força dos efeitos de contexto

As regras de contexto são **conjuntivas** de propósito ("cerveja: quente E noite E fim de
semana"). A consequência é que disparam em poucas interações e afetam poucos itens.

Ablação do oracle (teto de cada componente, `synth_v3`, calibração antiga):

| oracle | Recall@1 |
|---|---|
| completo | 0,2363 |
| sem regras conjuntivas | 0,2316 (−0,005) |
| sem modulação por usuário | 0,2149 (−0,021) |
| sem contexto nenhum | 0,2121 (−0,024) |

**Quase todo o sinal contextual vem da modulação por usuário**, não das regras
interpretáveis. As regras miram atributos raros (alcoólico 6,4% dos itens, quente 4,1%),
então o efeito agregado sobre a média global é pequeno mesmo quando o efeito condicional é
grande.

**Consequência metodológica.** Medir só a média global responde "o contexto melhora o
Recall médio?", que não é a pergunta de pesquisa. A pergunta é "o modelo aproveita o
contexto **quando o contexto importa**?". Por isso `eval/slices.py` avalia separadamente as
queries em que alguma regra dispara.

A alternativa — aumentar os pesos das regras até o efeito aparecer na média — seria ajustar
o gerador para produzir o resultado desejado, exatamente a crítica que o projeto se propõe
a responder.

---

## 5. Exposição

`exposure_size` fixo em 14 sobre cardápios de ~16 itens expunha o menu quase inteiro e
tornava o viés de exposição inócuo. Trocado por `exposure_fraction` (45% do cardápio, com
piso e teto), que funciona igual em cardápios de 15 e de 200 itens.

---

## 6-bis. Estado atual — CATÁLOGO REAL (Uber Eats, Kaggle)

Substrato: **96 restaurantes, 6.180 itens, mediana de 54 itens por cardápio**, 61 cidades
americanas com clima real. Gini 0,733 — dentro da faixa de datasets reais (0,6–0,8), muito
melhor que o catálogo demo (0,53).

Poder do experimento: **oracle ÷ popularidade = 1,90×** (margem 0,0886). O experimento
consegue, em princípio, distinguir personalização de contagem de frequências.

Resultado no teste, protocolo intra-restaurante, Recall@1:

| modelo | Recall@1 | Coverage@10 |
|---|---|---|
| aleatório | 0,0267 | 0,957 |
| Item-kNN | 0,0719 | 0,840 |
| popularidade por contexto | 0,0884 | 0,665 |
| **popularidade** | **0,0962** | 0,155 |
| Two-Tower | 0,0960 | 0,163 |
| *oracle* | *0,1816* | *0,807* |

**O Two-Tower empata com a popularidade e não captura nada da margem de 0,0855.**

### O que o Coverage revela

`Coverage@10` do Two-Tower (0,163) é praticamente igual ao da popularidade (0,155), contra
0,807 do oracle. O modelo **colapsou em popularidade**: recomenda essencialmente o mesmo
conjunto para todos os usuários. Não é que ele erre a personalização — ele não personaliza.

> **Atualização (seção 6-ter).** O colapso não é uma propriedade da arquitetura: ele é
> função da densidade. Com 150 pedidos por usuário o Coverage@10 sobe para 0,201 enquanto
> a baseline permanece em 0,155. O modelo começa a personalizar quando tem observações
> suficientes por usuário para estimar o embedding.

### Hipóteses testadas e REFUTADAS

1. ~~**Esparsidade de dados por usuário.**~~ **ESTA REFUTAÇÃO ESTAVA ERRADA.** Ela se
   apoiava num Recall@1 de *validação* (0,0900) colhido de um treino do `synth_dense` que
   **nunca completou** — nenhuma métrica de teste chegou a ser calculada. A varredura
   completa, com os três pontos avaliados no teste, mostra o contrário: o ganho cresce
   monotonicamente com a densidade. Ver a seção 6-ter. Fica o registro do erro de método:
   uma hipótese foi dada como refutada a partir de um número de validação de um run
   interrompido, e isso quase encerrou a linha de investigação correta.

2. **Negativos fáceis demais (primeira tentativa).** 8 negativos difíceis contra 1024
   in-batch + 512 uniformes = 0,5% das colunas do softmax. Sem efeito, como esperado em
   retrospecto.

3. **Negativos difíceis dominantes (segunda tentativa).** `n_extra_negatives: 0`,
   `n_hard_negatives: 48`, de modo que a maioria das colunas passa a ser do mesmo cardápio.
   Validação subiu para 0,1005 (acima da popularidade) e a ablação de contexto passou a
   separar (0,1005 com contexto vs 0,0985 sem). **Mas não transferiu para o teste**
   (0,0960): o ganho era ruído da amostra de validação de 4.000 queries.

4. **Catálogo pequeno/artificial do demo.** Refutada ao repetir tudo no catálogo real:
   cardápios 3,4× maiores, Gini 0,73, margem 1,90× — e o resultado é o mesmo.

### Evidência que aponta para os dados, não para a arquitetura

O **Item-kNN também perde para a popularidade** (0,0719 vs 0,0962). Nenhum método
colaborativo — neural ou clássico — extrai sinal de usuário aqui. Se fosse um bug
específico do Two-Tower, o Item-kNN não deveria falhar do mesmo jeito.

### Teste de capacidade (não foi mais necessário)

O passo recomendado aqui era o teste clássico de depuração — verificar se o modelo consegue
superajustar 50 usuários e 2 restaurantes — para discriminar entre bug de arquitetura e
problema de generalização.

Ele **deixou de ser o próximo passo** quando a varredura de densidade (6-ter) mostrou que a
mesma arquitetura, sem nenhuma alteração de código, sai de −2,5% para +15,4% da margem
apenas com mais observações por usuário. Uma arquitetura com gradiente quebrado não melhora
com mais dados. Fica registrado como diagnóstico disponível caso apareça um resultado
que volte a sugerir falha de otimização.

---

## 6-ter. Varredura de densidade — a hipótese de esparsidade CONFIRMADA

Três datasets idênticos em tudo exceto `mean_orders_per_user`. Mesmo catálogo, mesma
calibração, mesmo config de modelo (`model_synth.yaml`), mesmo protocolo. Só a densidade
por usuário muda.

Protocolo global, Recall@1 no **teste**:

| pedidos/usuário | dataset | melhor baseline | Two-Tower | ganho | oracle | % da margem |
|---|---|---|---|---|---|---|
| 22 | `synth_v3` | 0,0962 | 0,0940 | −0,0021 | 0,1816 | −2,5% |
| 60 | `synth_medium` | 0,0930 | 0,0989 | +0,0059 | 0,1737 | +7,3% |
| 150 | `synth_dense` | 0,0877 | **0,0994** | **+0,0117** | 0,1638 | **+15,4%** |

Protocolo intra-restaurante, mesma direção: −0,2% → +8,1% → +10,9% da margem.

**O ganho cresce monotonicamente com a densidade.** A hipótese registrada na seção 6 estava
certa: o modelo estima o embedding de usuário a partir de ~22 observações ruidosas, e o erro
de estimação consumia a margem inteira.

### A leitura honesta: dois efeitos, não um

O ganho abre por duas razões simultâneas, e reportar só a diferença esconde isso:

| | 22 → 150 |
|---|---|
| Two-Tower | 0,0940 → 0,0994 (**+0,0054**) |
| popularidade | 0,0962 → 0,0877 (**−0,0085**) |

Cerca de 40% da abertura vem do modelo melhorando e 60% da popularidade piorando — com mais
pedidos o usuário diversifica, e o item modal do cardápio deixa de ser um bom palpite. A
coluna **% da margem** normaliza pelo espaço disponível `(oracle − baseline)` e é por isso a
forma correta de reportar: ela não é inflada pela degradação da baseline.

Isso não enfraquece a conclusão de produto — *"a personalização passa a compensar a partir
de ~60 pedidos por cliente"* vale tanto se o modelo melhora quanto se a popularidade para de
funcionar. Mas a redação precisa dizer qual dos dois está acontecendo.

### Evidência independente: o colapso em popularidade se desfaz

`Coverage@10` do Two-Tower ao longo da curva, com a baseline constante em 0,155:

| pedidos/usuário | Two-Tower | popularidade | oracle |
|---|---|---|---|
| 22 | 0,133 | 0,155 | 0,807 |
| 60 | 0,161 | 0,155 | 0,889 |
| 150 | **0,201** | 0,155 | 0,933 |

Com 22 pedidos o modelo cobre **menos** catálogo que a popularidade — ele não só falha em
personalizar, ele é mais concentrado que a contagem de frequências. Conforme a densidade
sobe, ele se descola. Esta métrica não entra no cálculo do ganho, então é uma confirmação
independente do mesmo fenômeno.

### O que a densidade NÃO resolve: o contexto

Fatias por disparo de regra no `synth_dense` (150 pedidos/usuário), Recall@1:

| fatia | n | sem contexto | com contexto | ganho |
|---|---|---|---|---|
| regra dispara | 59.336 | 0,0987 | 0,0998 | +0,0011 |
| regra não dispara | 27.144 | 0,0989 | 0,0988 | −0,0000 |

Houve uma melhora qualitativa em relação ao catálogo demo (seção 6), onde o ganho era
**igual nas duas fatias** — assinatura de ruído. Agora ele ao menos se concentra na fatia em
que a regra dispara. Mas +0,0011 é pequeno demais para sustentar afirmação: o intervalo não
foi estimado, e a ablação global (`two_tower` 0,0994 vs `two_tower_no_context` 0,0983)
separa por 0,0011 no mesmo patamar.

**Conclusão: são dois problemas distintos.** A densidade explica a personalização e não
explica o contexto. O motivo provável já está na seção 4 — as regras são conjuntivas e
miram atributos raros, então o efeito agregado é pequeno *por construção do gerador*.

### Ressalva sobre `two_tower_no_content`

No `synth_dense`, a variante sem features de conteúdo marca 0,1008 no protocolo global,
**acima** do modelo completo (0,0994). A diferença é da mesma ordem do ruído acima, mas
merece registro: os embeddings de texto do cardápio não estão contribuindo, e podem estar
custando capacidade. Não investigado.

Este sinal se confirmou depois no cold-start de item, onde a torre de conteúdo deveria ser
o único mecanismo disponível: Recall@10 de 0,3306 com conteúdo contra 0,3204 sem, e a
variante sem conteúdo ficando **abaixo** da popularidade (0,3225). São três observações
independentes apontando para a mesma causa.

---

## 6-quater. Ablação do gerador — a checagem nº 4 previa o oposto

### O erro anterior: runs mais antigos que os dados

Os runs de V1 e V2 que alimentavam esta tabela eram de **50 minutos antes** de o catálogo
real ser construído e de os datasets serem regerados:

```
17:01  run synth_v1        ← treinado aqui
17:04  run synth_v2        ← e aqui
17:47  items.parquet       ← catálogo real construído DEPOIS
17:51  dados synth_v1/v2   ← regerados DEPOIS
18:44  run synth_v3        ← único posterior aos dados
```

V1 e V2 estavam no catálogo demo e V3 no catálogo real. A queda que a tabela mostrava era
troca de substrato. Havia um segundo confundidor por cima: V1/V2 usavam
`n_extra_negatives: 512, n_hard_negatives: 8`; V3 usava `0, 48`.

Nada no artefato denunciava isso — os `results.csv` eram válidos e plausíveis. `make report`
passou a comparar mtimes e a avisar (`RUN DESATUALIZADO`), com testes em
`tests/test_stale_runs.py`.

### O resultado com runs comparáveis

Desenho aninhado: `simulation` idêntico nas três versões (inclusive `mean_orders_per_user:
22`), variando só os mecanismos. Protocolo intra-restaurante, Recall@1:

| gerador | melhor baseline | Two-Tower | ganho | oracle | % da margem | Coverage@10 |
|---|---|---|---|---|---|---|
| V1 | 0,1033 | 0,1136 | **+0,0103** | 0,2311 | 8,0% | 0,252 |
| V2 | 0,0888 | 0,1000 | **+0,0112** | 0,2473 | 7,1% | 0,284 |
| V3 | 0,0962 | 0,0960 | **−0,0001** | 0,1816 | −0,2% | 0,163 |

**O ganho é estável de V1 para V2 e desaparece em V3.** O Coverage acompanha no mesmo passo.

### O que isso localiza

A queda ocorre inteiramente na transição V2→V3, o que restringe a causa ao bloco de quatro
mecanismos que entram ali: `exposure_bias`, `satiation`, `basket_complementarity`,
`temporal_drift`. **O experimento não isola qual deles.** Ligá-los um a um é o próximo
experimento barato e discriminativo.

Suspeita principal em bases teóricas: `exposure_bias`. Ele torna a escolha observada função
da disponibilidade e não da preferência, e o modelo não tem correção para dados MNAR
(Schnabel et al., 2016). Isso é hipótese, não medida.

### Por que isso não é uma leitura pessimista

Em V3 com 150 pedidos por usuário o ganho **reaparece** (+0,0078, 10,9% da margem — seção
6-ter). Os mecanismos de V3 não tornam a tarefa inaprendível; eles a tornam **cara em
dados**. Essa é a formulação precisa do achado central: a evidência por usuário necessária
para extrair personalização cresce quando o processo gerador deixa de ser limpo.

### Verificação lateral que passou

A ablação de contexto inverte de sinal junto com o mecanismo que a justifica:

| gerador | contexto no gerador | efeito das features de contexto |
|---|---|---|
| V1 | ausente | **−0,0035** (prejudica) |
| V2 | presente | **+0,0023** (ajuda) |
| V3 | presente | +0,0004 |

Magnitudes pequenas, mas a direção acompanha o gerador — comportamento esperado de uma
ablação bem posta.

---

## 6. Estado anterior (catálogo demo, mantido para comparação)

Com a calibração corrigida e negativos difíceis intra-restaurante, protocolo
intra-restaurante, Recall@1:

| modelo | Recall@1 |
|---|---|
| aleatório | 0,0650 |
| Item-kNN | 0,1183 |
| popularidade por contexto | 0,1647 |
| **popularidade (global = no restaurante)** | **0,1732** |
| Two-Tower | 0,1729 |
| *oracle (teto de Bayes)* | *0,2298* |

**O Two-Tower empata com a popularidade e captura ~0% da margem de 0,057 até o oracle.**
Este é um resultado honesto e bem posto, não um bug: as checagens de sanidade passam, o
oracle está corretamente acima de tudo, e a margem existe e é mensurável.

O que já foi descartado como causa:

- *Falta de informação do restaurante na query* — corrigido; foi o que levou o modelo de
  0,17 para o patamar da popularidade.
- *Negativos fáceis demais* — negativos difíceis do mesmo cardápio melhoraram de
  −0,0022 para −0,0003 em relação à popularidade. Ajudou pouco.
- *Métrica não discriminativa* — Recall@1 substituiu Recall@10.
- *Gerador sem margem* — recalibrado, razão oracle/popularidade de 1,11× para 1,33×.

Diagnóstico das features de contexto (fatias por disparo de regra):

| fatia | n | sem contexto | com contexto | ganho |
|---|---|---|---|---|
| regra dispara | 9.456 | 0,1694 | 0,1723 | +0,0029 |
| regra não dispara | 3.251 | 0,1711 | 0,1745 | +0,0034 |

O ganho é **igual nas duas fatias**, inclusive onde nenhuma regra de contexto dispara.
Isso caracteriza ruído de treino, não aprendizado de contexto — se o modelo estivesse
usando o contexto, o ganho se concentraria na fatia em que ele importa.

### Hipótese principal para o próximo passo

**Esparsidade de dados por usuário.** O gerador dá `mean_orders_per_user: 22`, e o modelo
precisa estimar um embedding de usuário a partir disso. O oracle conhece `z_u` exatamente;
o modelo estima a partir de ~22 observações ruidosas, e o erro de estimação pode consumir
a margem inteira.

A curva de cold-start é sugestiva mas não conclusiva (95% das queries de teste vêm de
usuários com 20+ interações, e a fatia 5–9 tem apenas 63 queries):

| interações no treino | popularidade | Two-Tower | oracle |
|---|---|---|---|
| 5–9 (n=63) | 0,1402 | **0,1481** | 0,2619 |
| 10–19 (n=590) | 0,1843 | 0,1791 | 0,2417 |
| 20+ (n=12.050) | 0,1728 | 0,1727 | 0,2291 |

**Experimento a rodar:** varrer `mean_orders_per_user` em {22, 60, 150} e medir o ganho do
Two-Tower sobre a popularidade em cada ponto. Se o ganho crescer com o volume por usuário,
o resultado é diretamente acionável para o produto — *"a personalização começa a compensar
a partir de N pedidos por cliente"* —, e é uma conclusão mais interessante para a
dissertação do que um ganho médio isolado.

**Segunda hipótese a testar:** o catálogo demo tem cardápios de ~16 itens quase idênticos
entre restaurantes da mesma cozinha, o que fragmenta a popularidade e limita o contraste
que a torre de conteúdo pode explorar. Repetir com o catálogo real do Kaggle antes de
concluir qualquer coisa sobre a arquitetura.

---

## Checagens que precisam passar antes de reportar qualquer número

1. `oracle > Two-Tower > baselines > aleatório`. Inversão é bug.
2. `oracle / popularidade ≥ 1,2×` no Recall@1. Abaixo disso o experimento não tem poder.
3. `oracle − Two-Tower > 0,02`. Se o modelo alcança o oracle, a tarefa está saturada:
   aumentar `item_noise` e regerar.
4. ~~O ganho do Two-Tower deve **crescer** de V1 para V3.~~ **ESTA CHECAGEM ESTAVA MAL
   FORMULADA.** Ela supunha que mais realismo produz mais estrutura aprendível. O que a
   ablação limpa mostra (seção 6-quater) é o contrário: o ganho é estável de V1 para V2 e
   desaparece em V3. Os mecanismos de V3 não adicionam sinal aprendível — eles adicionam
   confundimento, e o sinal que existia passa a exigir muito mais dados por usuário para
   ser extraído. Reformulada: **o ganho não pode ser negativo em nenhuma versão a uma
   densidade em que a versão anterior já o produzia.** Uma inversão de sinal continua sendo
   motivo para investigar antes de reportar.
5. Métricas discriminativas: no protocolo intra-restaurante usar **Recall@1**. Recall@10
   sobre cardápio de ~16 itens é degenerado — o ranqueador aleatório marca 0,65.
