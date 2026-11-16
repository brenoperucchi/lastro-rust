# G7: critério (v2, rodada 247) do microbench do `gemv_q8` atual, escrito e com hash registrado ANTES de qualquer dado

Isto é uma MEDIDA, não uma aprovação de produto. Mede, na GPU da janela, a banda efetiva do kernel `q8_gpu::gemv_q8` ATUAL (sem nenhuma alteração do kernel nem do motor) nas formas reais do Groot-19B-A3B Q8_0, com e sem a sincronização por operação do caminho atual. Origem: o relatório da G6 (`qual-runs/G6-PERFIL-LASTRO-20261115/RELATORIO.md`, "Leitura para a próxima unidade") e as duas respostas da consulta lastro-rust-8 (ordem C, A, B, teto nominal de 12 GiB mantido; tirar o teto NÃO está liberado), que pedem como primeira unidade este microbench com critério congelado antes. A regra de decisão é a proposta pelo rev-2 daquela consulta, com os números de corte fixados aqui.
Nada neste critério nem nos arquivos da pasta contém nome de máquina, IP ou UUID: a placa é identificada por variável lida de arquivo local fora do git (`g7.env.exemplo`, `g7-local.env.exemplo`) e o pico dela vem de consulta ao driver, sem nome de placa no código.

## 1. A pergunta e as hipóteses

A G6 mostrou que o decode do Lastro é de kernel (execução estimada mais lançamento e espera), e que a execução do `gemv_q8` fica longe da banda (a estimativa estática do rev-2 é de 5% a 18% do pico nas formas de expert). Pergunta: qual fração da banda de memória da placa o `gemv_q8` atual alcança em cada forma real, e o gargalo por operação é o kernel (latência) ou o par lançamento e espera?
- H-L (kernel limitado por latência, a hipótese de trabalho): com N lançamentos encadeados sem sync, o kernel fica abaixo de 30% do pico em todas as formas. Se confirmada, a unidade seguinte é um `gemv_q8` v2 (mais ocupação e bytes em voo, mesma assinatura e mesma numérica).
- H-S (gargalo no lançamento e na sincronização): o kernel chega perto do pico e o caminho com `sync_on` por operação é muito mais lento que o encadeado. Se confirmada, a unidade seguinte reduz operações e syncs, e não reescreve o kernel.
- Zona intermediária: declarada, "não decide".

## 2. O que roda

Uma janela curta (um envelope do Strata, parado uma vez, religado no fim; teto único de 240 s, envelope com 420 s), UM teste de GPU (`gpu_g7_microbench` em `rust/moe-rt/tests/microbench_g7.rs`), um processo. O modelo NÃO é carregado na GPU: só os pesos de cada forma, lidos do GGUF do Groot (sha256 conferido no preflight), são copiados para a VRAM, e o cache de experts, o motor e o teto de 12 GiB não entram (o uso de VRAM do teste é de poucos GiB, no máximo o anel de 768 MiB mais a matriz e o resto do lm_head, cerca de 1,5 GiB no pior caso).
Formas (linhas x colunas; pesos Q8_0 reais; `x` F32 sintético determinístico, amplitude 3, semente por forma; o `gemv_q8` é independente dos valores de `x`):
`expert_gate_up` 512x2048 (expert 0, camada 0), `expert_down` 2048x512, `gdn_qkv` 8192x2048 (camada 0), `gdn_gate` 4096x2048, `gdn_out` 2048x4096, `atn_q` 8192x2048 (camada 3), `atn_k` 512x2048 (`atn_v` tem a mesma forma), `atn_out` 2048x4096, `shexp_gate_up` 512x2048, `shexp_down` 2048x512 e `lm_head` 248.320x2048. Os dims e o tipo de cada tensor são conferidos contra o arquivo; divergência é SEM PROVA.
Para cada forma, três leituras (cada uma com 1 repetição DESCARTADA seguida de 9 medidas, ordem fixa a_quente, a_frio, b_frio):
- `a_quente`: N lançamentos assíncronos encadeados do MESMO kernel e dos mesmos parâmetros do `gemv_q8` (`async_on` na mesma stream, sem sync entre eles) sobre a MESMA matriz, com um par de eventos CUDA em volta do laço; a matriz cabe no L2 depois do primeiro lançamento, então esta leitura é um limite superior de banda de matriz já em cache.
- `a_frio`: igual, mas cada lançamento usa a cópia seguinte de um anel de K cópias idênticas da matriz (K tal que o anel passa de 4 vezes o L2 lido por consulta, no máximo 768 MiB; uma cópia só quando a matriz já passa disso). Os pesos vêm da DRAM, como no decode real em que cada slot de expert é outro endereço. É a leitura que decide (seção 4).
- `b_frio`: o caminho atual (`q8_gpu::gemv_q8`, que lança e espera a stream a cada operação) sobre o MESMO anel de K cópias, com o relógio do host (`Instant`) em volta do laço. O laço completa voltas INTEIRAS do anel (número de operações múltiplo de K, no mínimo 20): cada repetição recomeça na cópia 0, a uma volta inteira (mais de 4 L2 de pesos) da última cópia da repetição anterior, então b mantém o regime frio de a. Não há mais o corte de 100 operações da v1 (que girava só uma parte do anel).
N de a: o ALVO é percorrer 256 MiB de pesos, limitado a 20 a 400 lançamentos; esse 400 é um alvo ANTERIOR à cobertura do anel. O N real é o alvo arredondado para cima a múltiplo de K e nunca menor que 2K (duas voltas): a cobertura do anel prevalece sobre o 400, sem clamp final. Logo N passa de 400 nas matrizes pequenas: com L2 de 96 MiB, a matriz de expert 512x2048 tem K = 362 e N de a = 724 (o máximo de todas as formas), e o laço b faz 362 operações (uma volta). O teto efetivo, testado em teste puro, é o maior entre 400 e 2K, arredondado a múltiplo de K. Se o anel de uma forma ficar abaixo de 4 L2 (L2 acima de 192 MiB faria o teto de 768 MiB cortar o anel), a janela é SEM PROVA. O JIT e a primeira carga são feitos antes (duas execuções síncronas de referência).
Equivalência por forma (V1 a V3; falha = REPROVA, sem medida aproveitada): (V1) duas execuções do `gemv_q8` atual dão o MESMO resultado bit a bit; (V2) o resultado final de cada uma das três leituras é IGUAL BIT A BIT ao do `gemv_q8` atual (confere que o lançamento encadeado e o anel não mudam nada); (V3) o resultado fica dentro dos limites D de `tests/q8_gpu_kernel.rs` (a mesma conta, copiada: contra o f64 exato e contra a CPU `quant::gemv_q8_0`, em todas as linhas de todas as formas).
Pico da placa: `2 x relógio de memória x largura do barramento / 8`, lido por `cuDeviceGetAttribute` (nenhum nome de placa no código). Referência de sanidade do pico: banda de cópia D2D medida (256 MiB, lida mais escrita, mediana de 5), impressa; o pico por consulta só vale se a cópia medida ficar entre 0,6 e 1,1 do pico por consulta (senão "não decide": o fator de dupla taxa da memória da placa pode não valer).

## 3. O que se mede e como se calcula

- `us_op` = tempo da repetição / N (a: tempo entre os dois eventos; b: parede do host). `gbs` = bytes dos PESOS da matriz / `us_op` (a ativação `x` e a saída `y` não entram). `pct_pico` = `gbs` / pico por consulta.
- `enq_us_op` (só nas leituras a): tempo do host para enfileirar os N lançamentos, por operação. Se o host enfileira mais devagar que a GPU executa, a leitura a mede o host, não o kernel.
- Por leitura: mediana, mínimo e máximo das 9 medidas; a regra usa a mediana. Todas as repetições (inclusive a descartada, marcada) ficam em `microbench-g7.tsv`; o resumo em `microbench-g7.resumo.tsv`.
- Informativo, fora da regra: tempo de `gemv` por token de decode estimado pelas chamadas por token (`analisa-g7.py`: 640 gate/up de expert, 320 down, 30 por projeção GDN, 10 por projeção de atenção com k e v contados juntos, 80 e 40 do shared expert, 1 lm_head).

## 4. Regra de decisão (congelada; aplicada por `analisa-g7.py`, que não lê constante nenhuma do dado)

Classe de cada forma, sobre a leitura `a_frio` (a quente é só impressa):
- N (sem dado ou instável): dado ausente, repetições medidas diferentes de 9, ou (máximo menos mínimo) / mediana do a_frio maior que 0,25.
- H (limitada pelo host): `enq_us_op` >= 0,8 do `us_op` do a_frio. A leitura não mede o kernel (o piso é o enfileiramento); a forma nunca confirma latência de kernel.
- L (latência): `pct_pico` do a_frio < 30%.
- P (perto do pico): `pct_pico` >= 60%.
- M (intermediária): de 30% (inclusive) a 60% (exclusive).
Razão `b/a` = mediana do `us_op` do b_frio / mediana do a_frio.
Validade da janela (v2): a regra numérica só é aplicada se a MESMA execução tiver deixado a evidência final de validade. O roteiro grava `validade-g7.txt` no fim do EXIT (depois dos controles, do encerramento confirmado e do saneamento do log), com `estado=VALIDA` somente se o veredito do teste foi VALIDO (I6 presente, tabelas completas, sem VRAM-violação), o código de saída final é 0 e nenhum processo sobrou, e com o sha256 do resumo e das tabelas. O analisador confere que o `resumo_sha256` é o do resumo que está lendo. Evidência ausente ou malformada, `estado=INVALIDA` (SEM PROVA, REPROVA, falha de encerramento, teto, I6 ausente) ou hash diferente: SEM PROVA, nenhuma decisão técnica, mesmo que o resumo numérico, sozinho, CONFIRMASSE ou INVERTESSE.
Decisão global, nesta ordem:
0. SEM PROVA do resumo (equivalência ou formas incompletas) e, antes, a validade da janela acima.
1. Pico suspeito (cópia medida fora de 0,6 a 1,1 do pico por consulta): NÃO DECIDE.
1b. Qualquer forma H ou N (v2): NÃO DECIDE, listando as formas; nenhuma decisão positiva (CONFIRMA ou INVERTE) sai de um conjunto em que alguma forma não tem leitura válida de kernel. M não bloqueia o INVERTE.
2. CONFIRMA latência: as 11 formas são L. Segue para um `gemv_q8` v2 (mesma assinatura e numérica, limites D mantidos; sem ampliar tolerância).
3. INVERTE para lançamento e sync: nenhuma forma L, pelo menos uma P, e TODAS as P com `b/a` >= 2,0. Segue para a unidade de redução de operações e syncs.
4. Qualquer outro caso: NÃO DECIDE. Mistos, intermediárias, H ou N são listados forma a forma; um resultado em que muitas formas são H é registrado como achado (o enfileiramento do host é o piso por operação), sem virar decisão.
SEM PROVA: equivalência não concluída nas 11 formas, tabelas ausentes, teto estourado, I6 ausente (o processo do teste não apareceu na lista de processos de computação da placa), sonda do envelope falha. REPROVA: V1, V2 ou V3 falhou. Nenhuma decisão sai de um SEM PROVA ou de um REPROVA, e uma janela só vale como UMA execução: não há segunda rodada para "desempatar" um NÃO DECIDE sem critério novo.
Os números de corte (30%, 60%, 2,0, 0,8, 0,25, 0,6 a 1,1, 9 repetições, 1 descartada, 4 vezes o L2) foram escolhidos antes de qualquer dado; só o 30% e a lógica de dois lados vêm da proposta do rev-2, os demais são desta unidade e podem ser contestados na revisão antes da janela, nunca depois dos dados.

## 5. Overhead declarado

Os eventos CUDA em volta do laço custam alguns microssegundos por laço, divididos por N (>= 20), então menos de 1% por operação nas formas medidas; o enfileiramento do host é medido e entra na classe H. A cópia do anel (device a device) e a alocação ficam FORA dos relógios. O `b_frio` inclui, por operação, tudo o que o caminho atual faz (alocações da chamada, lançamento, espera da stream), que é justamente o que se quer comparar. O relógio do host é `Instant` (ns). A equivalência de V3 percorre todas as linhas e roda na CPU fora dos relógios. Nada do motor foi alterado: o teste não usa o cache, o perfil G6 fica desligado (modo padrão) e o kernel é o do commit atual.

## 6. O que NÃO se conclui

- Nenhum ganho previsto de decode ou de prefill: só a ordem de grandeza da banda do kernel isolado. O decode real também tem normas, GDN, atenção, roteamento, soma no host e cópias de expert que este teste não mede.
- Nada sobre outra geração de GPU (a 3080 Ti NÃO é medida aqui) nem sobre a independência de geração: uma banda baixa isolada é compatível com latência, ocupação e dependências, mas não separa qual delas manda dentro do kernel.
- O anel frio imita endereços distintos, não o padrão de acesso nem a residência do L2 de um decode real (o `x` fica quente; a ordem dos experts muda). A leitura quente é um teto, a fria é um piso razoável; o real fica entre os dois.
- `x` é sintético: o resultado numérico não valida o modelo, só o kernel (a numérica do modelo é da G4e).
- Uma classe H não diz que o kernel é rápido: diz que esta leitura não o mede.
- Aprovação de desempenho, de qualidade do modelo ou de teto de VRAM.

## 7. Janela, ordem e invariantes

Teto único 240 s contado do início dentro do envelope (máximo aceito pelo roteiro: 300 s); envelope com `--teto 420`. Estimativa declarada antes dos dados (não é limite): leitura do GGUF e das 11 matrizes alguns segundos, equivalência na CPU (lm_head domina) algumas dezenas de segundos, medidas menos de um minuto (a leitura b agora percorre uma volta inteira do anel: no máximo 362 operações síncronas por repetição, de cerca de 0,1 ms cada nas matrizes pequenas, ou seja menos de 1 s por forma nas 10 repetições). A janela é de poucos minutos. O roteiro (`janela-g7.sh`) é o da G6 reduzido a uma etapa: confere o hash do que foi congelado, a placa (compute 12.0, memória total de 30000 MiB ou mais), a GPU vazia (lista de processos de computação) e a base de memória, roda o teste com `timeout --foreground`, sonda a lista de processos a 1 Hz (I6), encerra tudo o que subiu com TERM, espera, KILL e CONFIRMA, sanea o log (UUID, IP, home, host) e nunca religa o Strata (quem religa é o envelope). Preflight sem GPU antes: sha256 do GGUF, binário único, memória disponível de pelo menos 6 GiB.
Fora do escopo desta etapa de preparação: nenhuma execução em GPU (nem a 5090, nem a 3080 Ti); tudo foi compilado e testado com `CUDA_VISIBLE_DEVICES` vazio.
