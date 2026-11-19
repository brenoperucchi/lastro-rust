# G16 etapa 4: H1 (encadear lançamentos) no motor, atrás da chave `LASTRO_ENCADEIA`

Só plano (19/11/2026). Nada em `rust/moe-rt/src` foi editado. Base: `qual-runs/G16-KERNELS-DECODE-20261119/` (H1: token sintético B 10,617 ms, A 5,600 ms, ganho 5,017 ms, bit a bit igual).

## 1. Chave
- `LASTRO_ENCADEIA` = `ref` (PADRÃO, comportamento atual intocado) ou `on`; inválida é ERRO (nunca vira outra em silêncio). Módulo novo `encadeia.rs`, cópia estrutural de `rascunho_fixo.rs` (AtomicU8 + `resolve` por `compare_exchange`, `define_chave` só para harness).
- Lida UMA vez por passo: em `CamadaGpu::passo_interno` (e no `ModeloGpu::decode` para a cauda: norma final e cabeça) vira um valor `Lanc` (`Sync` | `Async`, o enum que já existe em `experts_grade.rs`) passado por parâmetro aos segmentos. Nenhum kernel lê a variável.
- Pré-requisitos checados na leitura (erro explícito, sem queda silenciosa, como `LASTRO_EXPERTS_GRADE=grade`): `LASTRO_RASCUNHO=fixo`, caminho dos experts `grade` (v2a, 8 experts), perfil do G6 desligado (o `sync_op` do perfil mede esperando a stream; ligado anularia o encadeamento).
- Helper único `lanca(op, s, Lanc, OpPerfil)`: `Sync` = `sync_op` de hoje; `Async` = `unsafe { op.async_on(s) }`, igual ao `exec` do `microbench_g16.rs` (modo A). Em `Sync` (e com `ref`) a sequência de lançamentos, esperas e cópias é a de antes (mesmo comportamento).

## 2. Segmentos que passam a `Async` (uma espera no fim de cada um)
O motor hoje tem dependência de host no meio de cada camada. Cada camada vira poucos segmentos encadeados:
- S1 GDN: `norma(attn_norm)`, gemv qkv/z, `cam_matvec` alpha/beta, `gdn_gates`, `gdn_conv`, 4 dtod, `gdn_estado`, dtod do `ssm`, `gdn_saida`, `gdn_norma_porta`, gemv `ssm_out`; termina na descida de `sa` (a única espera). Hoje cada um dos ~13 lançamentos espera.
- S2: `sobe_em(x1)` + `norma(post_norm)` + descida de `xn2`; segue o `roteia` (subida de `xn` já em `scr.x`, `moe_router`, descida dos logits).
- S3 (cauda MoE, é onde há mais kernels): `enfileira_em` da tabela, as 4 fases do `experts_grade`, os 6 do `shared` (gemv gate/up, silu_mul, gemv down, router da porta, `moe_porta`), `moe_soma`, `baixa_varias`; uma espera no `baixa_varias`.
- Cauda do modelo: `cam_rms` final + gemv da cabeça + descida dos logits.
- Atenção (10 camadas): etapa 4a NÃO muda o desenho do mixer de atenção além de `Async` nos kernels de `atn_gpu::lanca` (norma, rope, dtod, split, combine, porta) entre a subida de q/k/v e `le_saidas`. A troca da ida e volta pelo host da atenção por dtod fica para 4b, só se o exec decidir (dúvida D2).

## 3. Pontos de sincronização que CONTINUAM (justificativa)
1. Descida de `sa` (mixer GDN) e de `att_porta`/q,k,v (atenção): o host faz a soma residual `x1 = x + saída` e o RoPE/posição (soma residual na GPU é unidade própria, fora).
2. Descida de `xn2`: entra em `SaidasCamada.attn_post_norm` (os harnesses comparam) e no roteador. Se não for lida no decode, 4b pode cortá-la; em 4a fica.
3. Descida dos logits do roteador: o top-k é no host e define quais experts o cache traz.
4. `com_lote` do cache: cópias H2D dos experts que faltam (threads de cópia da B, `sincronizar`) TÊM de terminar antes do primeiro kernel que lê o slot; e o `liberar` só depois da espera do S3 (slot em uso por kernel pendente = corrida). Esta ordem é a invariante nº 1.
5. `baixa_varias` do fim da camada: o host soma `l_out = x1 + ffn_out` e sobe na próxima camada.
6. Todo caminho de erro: `s.synchronize()` antes de soltar tensor/slot (já existe em `bloco`, `atn.passo`, `CamadaGpu::passo`; manter e estender aos novos segmentos).
7. Qualquer `api::zeros` (Aloca) e `scr.acc_a = zeros(...)` do caminho não agrupado: proibidos em `on` (o pré-requisito `grade` os elimina); alocar/soltar tensor com lançamento pendente é corrida.

## 4. Riscos de corrida e como a chave os isola
- Tensor solto com lançamento pendente (Drop libera memória): em `on` só há rascunho fixo (campos vivem até a espera) e o `swap acc_a/acc_b` do caminho `ref` não existe no `grade`.
- Espelho no host reescrito (`tab_h`) antes de a cópia enfileirada terminar: hoje coberto pela espera do 1º kernel; em `on` a espera do S3 ou uma espera explícita antes da camada seguinte cobre (teste dedicado).
- Subida/descida pageable: `cuMemcpyHtoDAsync` de memória paginável copia antes de retornar (seguro); a descida direta só lê o `Vec` depois da espera do segmento.
- Erro adiado: uma falha de kernel aparece só na espera seguinte. A camada já marca `inutil` e exige `reset` no erro; manter e testar com falha injetada (`reset_com_falha_injetada`).
- Leitura do estado (`le_estado_gdn`, `le_kv`) só com a stream esperada.
- Ordem de redução e de soma: NENHUMA mudança (mesmos kernels, mesmos argumentos, mesma ordem na mesma stream). Por isso a saída tem de ser bit a bit igual.
- Com `LASTRO_ENCADEIA=ref` (ou ausente) nenhum caminho novo executa: `ref` é o código atual (teste de contagem de esperas e de saída igual).

## 5. Testes
- CPU-simulável (sem GPU): `le_chave`/`chave_do_texto`/`resolve` (padrão `ref`, valor inválido erro, publica uma vez), modelo de contagem de esperas por token (`contagem_decode`-like) para `ref` x `on`, regra dos pré-requisitos, `Lanc` default; teste de ordem do `liberar` com `Falso` (dispositivo falso do cache) provando que a espera precede o `liberar`.
- GPU `#[ignore]` com `LASTRO_GPU_TESTES=1` (Debian não tem GPU; rodam só na janela/5090 com aval): `camada_gpu`/`modelo_gpu`/`motor_passo_gpu` GDN e atenção com `ref` x `on` e igualdade bit a bit de `l_out`, `attn_residual`, `ffn_out`, logits e do estado (`le_estado_gdn`, `le_kv`) em vários tokens e camadas; camada com erro injetado em `on`; cache com falta (cópias H2D) em `on`.
- Mutantes (no Debian, jobs ≤4, ~/g5/g16-raiz): trocar `Async` por `Sync` onde deve esperar (descida, `liberar`), remover a espera antes do `liberar`, ler a chave por lançamento, `on` sem pré-requisito.

## 6. Critério da janela do motor (congelado ANTES de dados)
- Reuso: `qual-runs/AB-JUNTAS-20261118/` (`ab_integra.rs`, 40 pedidos, `janela-ab.sh`, `analisa-ab.py`, dumps do G-1, GPU vazia, placa compute 12.0, envelope `--teto 900`). Novo diretório com cópia adaptada: braços `ref` x `encadeia` (`LASTRO_ENCADEIA`), as outras chaves fixas nos padrões vigentes. A G15 (`perfil_g15`) é perfil por sonda, não A/B: só entra em R1/R2 (D3).
- Congelar `CRITERIO.md` + analisador por sha256 em `CRITERIO-ANTES-DE-DADOS.sha256` e `CONGELADO.sha256` antes da janela; analisador recalcula tudo das constantes; uma execução por pasta; sem repetir após REPROVA/SEM PROVA sem aval do Breno.
- SUCESSO: decode `ref/encadeia` >= 1,15 em p2 e em p4 (agregado), piso 1,05 por prompt (p2, p4, p1); prefill `prefill_resto` >= 0,95; saída bit a bit igual ao `ref` em todos os pedidos (tokens e hashes dos logits); VRAM de pico <= 12,885 GB; dispersão das duas medidas por braço <= 5%.
- R1 (razão parede/desligado do passo <= 1,05) e R2 (não atribuído <= 15%): só valem para um controle com sonda; ver D3.
- REPROVA: qualquer saída diferente, ou ganho < 1,05 em algum prompt, ou prefill < 0,95. SEM PROVA: janela inválida (placa, GPU ocupada, dump, dispersão).

## 7. Ganho esperado
- Teto do microbench: 5,0 ms de 14,7 ms/token (decode vigente após A+B), ou seja 1,52x se tudo encadeasse. A meta 1,15x exige economizar >= 1,92 ms (14,7 -> <= 12,78), 38% do teto.
- Realista: o microbench não tinha as viagens ao host; as esperas que continuam (S1/S2/S3 por camada, top-k, cache) e a ida e volta da atenção cortam parte. Hipótese de trabalho: 2,5 a 4 ms (1,2x a 1,37x). Se a contagem de esperas por token (a medir antes, D1) mostrar muito mais que ~40, o ganho cai.

## 8. O que NÃO entra
Grafo CUDA (H2, não paga), fusão de kernels e qualquer mudança de ordem de redução/soma (H3), soma residual na GPU, cortar a ida e volta da atenção (4b), top-k na GPU, mudar o cache ou a política de experts, trocar o padrão da chave (só com decisão do Breno depois da janela).

## 9. Passos de implementação (após aval)
(1) `encadeia.rs` + testes CPU; (2) `lanca()` e `Lanc` nos kernels de S1 GDN, cauda, atenção; (3) S2/S3 e ordem do `liberar`; (4) testes GPU `#[ignore]`; (5) mutantes no Debian; (6) critério + analisador + roteiro congelados; (7) revisão; (8) janela única, autorizada pelo coordenador (não depende de aval do Breno), pelo envelope `janela-gpu-strata.sh` via `lanca-g16e4.sh` (preflight sem GPU, depois o envelope com `--teto 900`); o exec envia INÍCIO e FIM ao coordenador e confere que o Strata voltou.

## 10. Contagem de esperas por token (D1) e desvios registrados na implementação
- Modelo de `encadeia::esperas_decode` (Groot, 40 camadas, 10 de atenção): `ref` = 1447 esperas por token (GDN 32, atenção 48, fixas 7, por camada x 40/10, igual ao total kernel + sobe + baixa + sync de `contagem_decode(.., true)`); `on` = 363 (GDN 4, atenção 24, fixas 3), ou seja -74%. A contagem real em `on` só se mede na janela se o perfil G6 estiver ligado, o que é proibido em `on`; fica como modelo, registrado nos testes CPU e conferido pelo analisador.
- A G15 mediu 40 sincronizações por token no perfil por sonda; isso não bate com 1447 e fica como relato (a sonda mede outra coisa). Não bloqueia (D1).
- D2: só a etapa 4a (atenção: apenas os 7 kernels internos de `atn_gpu::lanca` e 2 dtod em `Async`; norma e projeções q/k/v/o e as subidas do `atn.passo` continuam esperando).
- D3: R1 e R2 saem do critério da janela (desvio do critério G16 original); o controle `ref` fica na mesma janela (CRITERIO.md, seção 3).
- D4: o teto de VRAM de 12,885 GB vem do PLANO.md da G16 (seção 5).
- D5: testes e mutantes cobrem o Drop de `Pendencia` com lançamento pendente e o `liberar` só depois da espera.
