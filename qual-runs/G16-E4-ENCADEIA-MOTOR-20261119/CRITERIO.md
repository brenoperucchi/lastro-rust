# G16 etapa 4: critério da janela do motor (H1, `LASTRO_ENCADEIA`), escrito e com hash registrado ANTES de qualquer dado

Isto é uma MEDIDA com regra fixa, não a troca do padrão da chave. O padrão de `LASTRO_ENCADEIA` continua `ref`; só o Breno decide trocá-lo depois da janela. A hipótese H1 da G16 (encadear lançamentos na stream com uma espera por segmento) deu, no microbench do token sintético, ganho de 5,017 ms (B 10,617 ms, A 5,600 ms), bit a bit igual. Aqui ela é medida no motor real (Groot-19B-A3B Q8_0, mesmo carregamento, mesmo orçamento de 12 GiB e mesmo cache de experts da G4e a G14, os mesmos dumps do G-1), em dois braços na MESMA execução e sobre o MESMO modelo carregado. A placa é identificada por variável lida de arquivo local fora do git (`g16e4.env.exemplo`, `g16e4-local.env.exemplo`); nada aqui contém nome de máquina, IP ou UUID.

## 1. Braços, o que muda no código e o que NÃO muda

| braço | `LASTRO_ENCADEIA` | demais chaves |
|---|---|---|
| `ref` | ref | rascunho fixo, cópia paralela (3 fios), denso v2a, experts v2a, agrupamento grade (os padrões vigentes) |
| `encadeia` | on | as mesmas |

- O código novo é `rust/moe-rt/src/encadeia.rs` (chave, pré-requisitos, `lanca`, `Pendencia`) e os lançamentos `Async` nos segmentos S1 do GDN, S2, S3, cauda do modelo e kernels internos da atenção (PLANO.md, seções 2 e 3). Com `ref` a sequência de lançamentos, esperas e cópias é a de antes (mesmo comportamento). As variantes assíncronas dos passos do GDN e da atenção são `pub(crate) unsafe fn` com contrato escrito (vida útil, exclusão de acessos, espera na mesma stream, erro); só `Sync` é público. O harness (`rust/moe-rt/tests/g16e4_integra.rs`) só fixa a chave por pedido com `encadeia::define_chave`, fixa as chaves das outras unidades, e proíbe `LASTRO_ENCADEIA` (e as demais) no ambiente.
- Pré-requisitos de `on`, com erro explícito se faltarem: `LASTRO_RASCUNHO=fixo`, caminho dos experts em grade (v2a, 8 experts) e perfil G6 desligado.
- Nenhuma ordem de redução ou de soma muda (mesmos kernels, mesmos argumentos, mesma ordem na mesma stream). Por isso a saída tem de ser bit a bit igual ao `ref`, e isso é EXIGIDO (seção 2).

## 2. Corretude, declarada ANTES dos dados

Quatro prompts do G-1: p2 (53 tokens), p4 (37), p1 (5), p3 (2.217). Passos 1 a 4 forçados com o argmax do dump; os prompts pequenos têm 16 passos de decode, o p3 tem 4.

- C1, contra o dump, em TODO pedido de TODO braço: os limites D da G4d2 sem ampliação. Falha em qualquer pedido (campo `falhas` diferente de zero) = REPROVA.
- C2, bit a bit (mais estrito que o cruzado da G9 a B, `CRUZ_L2` = 2,0e-6 e `CRUZ_ABS` = 2,8371810914e-05, que o teste ainda registra e o analisador confere como constantes): em TODO pedido do braço `encadeia`, os ids gerados e o hash de TODOS os logits do pedido são IGUAIS aos do primeiro pedido (`ref` descartado) do MESMO prompt, recalculado das tabelas (o campo `igual_ref_bit_a_bit` do teste tem de concordar). Qualquer diferença = REPROVA, mesmo que o ganho seja grande.
- C4: VRAM de pico do processo <= 12 GiB nominais (12.884.901.888 B, 12,885 GB), o teto do PLANO.md da G16 (seção 5) e a mesma conta do G4e (`vram_pico_processo`). Acima = REPROVA.
- Contagens de cache que a unidade promete IGUAIS nos dois braços: nos pedidos MEDIDOS de cada prompt, `dispositivo_bytes_copiados`, `dispositivo_copias`, `cache_hits`, `cache_misses`, `cache_bypass` e `cache_despejos`. PRIMEIRO todos os contadores dos pedidos `ref` medidos do prompt têm de concordar entre si; se algum não concorda, é NAO DECIDE para aquele prompt (cache não estacionário); só se os `ref` concordam e o `encadeia` difere é REPROVA.
- Reprodutibilidade da referência: os pedidos `ref` de um mesmo prompt dão os mesmos ids e os mesmos hashes entre si (recalculado das tabelas, mais as bandeiras `ref_ids_iguais` e `ref_hashes_iguais`); senão NAO DECIDE.
- Prova de caminho (SEM PROVA se divergir), em TODO pedido: cópia paralela com todos os pedaços divididos entre os 3 fios; rascunho fixo (`(n + d) x 40` chamadas em `fixo`, zero em `ref`); agrupamento dos experts em grade (`(n + d) x 40`); e os passos de encadeia: `encadeia_passos_ref` e `encadeia_passos_on` são `(passos do modelo) x 40` mais uma cauda por pedido de logits (o prefill tem uma ou duas, conforme os tokens, e cada passo de decode tem uma) no braço da chave e zero no outro. O controle `ref` de operações de GPU por token (p2, 16 passos de decode) mostra aloca = 0 (rascunho fixo ligado).
- Contagem de esperas por token (D1 do exec): o modelo de `encadeia::esperas_decode` para o Groot (40 camadas, 10 de atenção) dá 1447 esperas por token em `ref` (as de `contagem_decode`, kernel + sobe + baixa + sync) e 363 em `encadeia` (-74%). O teste grava os dois valores (`encadeia_esperas_ref_modelo`, `encadeia_esperas_on_modelo`) e o analisador os confere como constantes. A contagem REAL de esperas em `encadeia` não é medida na janela (o perfil G6 tem de ficar desligado, porque ele esperaria a stream); só o controle `ref` é contado. A G15 mediu 40 sincronizações por token no perfil por sonda, o que não bate com a contagem do modelo e fica só como relato.

## 3. Desempenho: medida e regra de decisão (congelada; aplicada por `analisa-g16e4.py`)

Janela única (envelope do Strata; teto de 840 s para as duas etapas juntas, máximo aceito 1.000 s; envelope com `--teto 900`), duas etapas na ordem: (1) SEGURANÇA, antes de qualquer medida: os 4 testes de GPU de `rust/moe-rt/tests/encadeia_gpu.rs` (ref x on bit a bit; erro entre camadas; erro injetado DENTRO do segmento S3 com kernels pendentes e lote aberto, exigindo a espera antes do `liberar`, lote/pino/pouso zerados e o reset recuperando a saída de `ref`; `on` sem pré-requisito é erro), teto de 300 s. O binário `encadeia_gpu` tem 6 testes ignorados (2 do `fechamento_g4e.rs`, incluído por `#[path]`, que NÃO fazem parte desta etapa); por isso a etapa lista e roda só com o filtro positivo de substring `gpu_encadeia_` (sem `--exact`): o roteiro exige exatamente 4 listados, "running 4 tests", 4 executados e passados, "12 filtered out" e nenhum ignorado (zero testes, teste ignorado, texto `IGNORADO` ou outro número = falha); falha da etapa = SEM PROVA da janela inteira e a etapa 2 não roda; (2) `gpu_g16e4_integra` (`rust/moe-rt/tests/g16e4_integra.rs`). Roteiro de 21 pedidos, ordem fixa, sem sonda (`Modo::Desligado`, relógio de parede ao redor de cada `prefill` e `decode`), seguido de um pedido de CONTAGEM (p2, braço `ref`, 16 passos de decode):
- p2, p4 e p1 (6 pedidos cada): `ref` e `encadeia` DESCARTADOS (JIT, página fria, cache de experts frio, pool; o primeiro, `ref`, é a referência bit a bit), depois, MEDIDOS: `ref`, `encadeia`, `encadeia`, `ref` (duas medidas por braço, ordem palindrômica).
- p3 (3 pedidos, 4 passos): `ref` (descartado, referência), `encadeia` e `ref` (medidos, uma medida por braço).

Definições: `M(prompt, braço)` = média das duas `decode_mediana_ms` dos pedidos medidos. Ganho de decode do prompt = `M(ref)/M(encadeia)` (maior que 1 = `encadeia` mais rápido). `pre(braço)` = soma de `prefill_resto_s` dos pedidos medidos de p2 e p4 (o p1 só tem 4 tokens depois do primeiro e não entra); no p3, o `prefill_resto_s` do único pedido medido do braço.

Limites (decididos antes dos dados; a meta de 1,15 e o piso de 1,05 vêm do PLANO.md da G16 etapa 4, seção 6; o prefill, do piso de regressão das unidades A e B):

| limite | valor |
|---|---|
| decode `ref/encadeia`, meta, em CADA UM de p2 e p4 | >= 1,15 |
| decode `ref/encadeia`, piso, em CADA UM de p2, p4 e p1 | >= 1,05 |
| prefill p2+p4 `ref/encadeia` | >= 0,95 |
| prefill p3 `ref/encadeia` | >= 0,95 |
| dispersão das duas medidas de um braço (decode em p2, p4, p1; `prefill_resto` em p2, p4) | <= 5,0% da média (5,0% passa) |

Desvio declarado do critério original da G16 (decisão D3 do exec): as razões R1 (parede/desligado do passo <= 1,05) e R2 (não atribuído <= 15%) pedem um controle com sonda por camada e não valem para um braço que precisa do perfil desligado; saem do critério desta janela. O controle `ref` da mesma janela (o próprio braço `ref`, mais a contagem de operações) fica como a referência de comparação.

Classes, nesta ordem (só com validade da mesma execução: `validade-g16e4.txt` com a primeira linha `G16E4-VALIDADE v1`, `estado=VALIDA`, `rc=0`, `veredito=VALIDO`, `seguranca=OK`, os hashes das duas tabelas iguais e a última linha `FIM-VALIDADE`; senão SEM PROVA, e `veredito=REPROVA` do teste vira REPROVA):
1. SEM PROVA (estrutura): tabelas ausentes, ilegíveis, com célula não numérica, NaN, não inteira onde deve ser inteira ou negativa, sem os 21 pedidos e as cinco contagens do controle `ref`, roteiro, limites ou modelo de esperas diferentes dos congelados, chaves efetivas diferentes de v2a, v2a e grade, fios diferentes de 3 fios, `ops_tokens` diferente de 16 passos, pedidos declarados diferentes de 21 pedidos.
2. REPROVA: C1 ou C2 falhou em qualquer pedido; ou C4 (VRAM acima do teto); ou as contagens de cache que deviam ser iguais diferem (só quando os `ref` concordam). Estas vêm antes de qualquer SEM PROVA de caminho.
3. SEM PROVA (caminho): contadores de caminho ou de passos de encadeia diferentes do esperado; controle `ref` com alocação.
4. NAO DECIDE: referência não reprodutível; ou os `ref` medidos de um prompt discordam entre si nas contagens de cache; ou as bandeiras de reprodutibilidade do teste falsas.
5. SEM PROVA (janela inválida): as duas medidas de um braço em um prompt diferem mais de 5,0% da média.
6. REPROVA (ganho): decode `ref/encadeia` abaixo de 1,05 em qualquer um de p2, p4, p1, ou prefill abaixo de 0,95.
7. NAO CONFIRMA: corretude ok e piso respeitado, mas o decode em p2 ou p4 abaixo de 1,15.
8. SUCESSO: corretude ok (saída bit a bit igual ao `ref` em todos os pedidos), decode >= 1,15 em p2 e p4, piso 1,05 em cada prompt pequeno, prefill >= 0,95, VRAM dentro do teto. SUCESSO NÃO troca o padrão.

## 4. O que NÃO se conclui

- Nada sobre outros prompts além de p1, p2, p3 e p4 do G-1, nem sobre contextos acima de 2.217 tokens, nem sobre outra placa.
- A contagem real de esperas em `encadeia` (só o modelo) e o ganho por camada não são medidos aqui.
- Não decide o padrão da chave, grafo CUDA (H2), fusão de kernels (H3), soma residual na GPU nem o corte da ida e volta da atenção (4b).

## 5. Janela e invariantes

`janela-g16e4.sh` é o `janela-ab.sh` com a etapa de segurança antes e um teste de medida com dois braços: confere o hash do que foi congelado, a placa (compute 12.0, memória total >= 30000 MiB), a GPU vazia, a base de memória, os dumps do G-1 (contra `DUMP-AB.sha256` da AB-JUNTAS-20261118, os mesmos); confere com `--list` nos binários REAIS que o filtro da medida lista exatamente um teste e que `encadeia_gpu` lista exatamente 4 testes de GPU com o filtro `gpu_encadeia_`; roda o teste com `timeout --foreground`; sonda a lista de processos a 1 Hz; encerra o que subiu; sanea o log; escreve `validade-g16e4.txt` no EXIT, no formato `G16E4-VALIDADE v1` que o analisador lê. Uma execução por carimbo, nenhuma repetição sem aval. A janela única roda pelo envelope `janela-gpu-strata.sh` via `lanca-g16e4.sh`, com INÍCIO e FIM avisados ao coordenador.
