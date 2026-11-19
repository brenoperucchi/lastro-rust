# G16 etapa 4: relatório da implementação (passos 1 a 6) do H1 no motor, chave `LASTRO_ENCADEIA`

Estado em 19/11/2026. Nada foi commitado, nenhuma GPU nem janela foi usada. Tudo que é pesado (testes do moe-rt, mutantes) rodou no Debian. Plano: `PLANO.md`; critério: `CRITERIO.md`.

## 1. O que mudou em `rust/moe-rt/src`

| arquivo | mudança |
|---|---|
| `encadeia.rs` (novo) | chave `LASTRO_ENCADEIA` (`ref` padrão, `on`; inválida é erro; `AtomicU8` com `resolve` por `compare_exchange`, cópia estrutural de `rascunho_fixo.rs`), pré-requisitos de `on` (`rascunho_fixo`, caminho `grade`, perfil G6 desligado; erro explícito), `lanc_do_passo` (leitura única por passo), `lanca`/`Lanca` (`Sync` = `sync_op` de hoje, `Async` = `async_on`), `sincroniza_se_sync`, `Pendencia` (espera a stream no Drop se houver lançamento pendente), modelo de esperas por token, contadores de passos por chave. 20 testes da biblioteca. |
| `lib.rs` | `pub mod encadeia;` |
| `q8_gpu.rs`, `gemv_despacho.rs` | `gemv_q8` e `gemv_q8_sel` viram wrappers `Sync` de `gemv_q8_l` e `gemv_q8_sel_l` (que recebem o `Lanc`). |
| `gdn_gpu.rs` | `passo` = `passo_l(.., Sync)`; `passo_l` lança os 5 kernels pelo `Lanc` e só sincroniza em `Sync`. |
| `atn_gpu.rs` | `passo` = `passo_l(.., Sync)`; os 7 kernels internos e as 2 cópias dtod pelo `Lanc` (etapa 4a, decisão D2); as subidas continuam esperando. |
| `moe_gpu.rs` | `logits_l`/`roteia_l` (subida de `x` enfileirada, roteador `Async`, a descida espera), `bloco_com(.., lanc)` desvia em `Async` para `bloco_encadeado`: tabela enfileirada, 4 fases dos experts, 6 do shared, `moe_soma` e `baixa_varias` (a ÚNICA espera) TODOS dentro do `com_lote`, com a `Pendencia` declarada antes do primeiro lançamento; `liberar` só depois da espera. `experts` (ref + `Async` é erro) e `experts_grade` (`Async` sem rascunho fixo é erro) recebem o `Lanc`; `shared` usa `gemv_q8_sel_l`. O caminho `ref` continua com `Lanc::Sync` em tudo. |
| `camada_gpu.rs` | `passo_interno` lê a chave UMA vez (`lanc_do_passo`) e repassa o `Lanc`; na atenção a norma e as projeções q/k/v/o ficam `Sync` (`lanc_mixer`); `prereq_encadeia`; `sobe_em_l`. |
| `modelo_gpu.rs` | a cauda lê a chave uma vez; em `Async` vai para `cauda_encadeada` (subida enfileirada, norma final e cabeça `Async`, UMA `baixa_varias` de `result_norm` e logits). |

Testes e harnesses novos: `rust/moe-rt/tests/encadeia_gpu.rs` (testes de GPU `#[ignore]`: ref x on bit a bit, erro injetado em `on` deixa o cache sem lote e o reset recupera, `on` sem pré-requisito é erro) e `rust/moe-rt/tests/g16e4_integra.rs` (harness da janela: braços `ref` e `encadeia`, 21 pedidos, bit a bit).

## 2. Contagem de esperas por token (D1)

Modelo de `encadeia::esperas_decode` (Groot: 40 camadas, 10 de atenção): `ref` 1447 (GDN 32, atenção 48, fixas 7; bate com `contagem_decode(.., true)` = kernel + sobe + baixa + sync), `on` 363 (GDN 4, atenção 24, fixas 3), ou seja -74%. É um modelo: a contagem real em `on` não se mede na janela (o perfil G6 tem de ficar desligado). A G15 mediu 40 sincronizações por token no perfil por sonda; isso é outra medida e fica só como relato. O analisador confere 1447 e 363 como constantes e o teste da janela os grava.

## 2b. Revisão 290 (nível 2, REQUEST_CHANGES): achados e o que mudou

O CRITERIO.md e o `analisa-g16e4.py` MUDARAM depois da revisão 290 e antes de qualquer dado de GPU (nenhuma janela rodou). Os hashes de antes (CONGELADO b6918592..., CRITERIO 539dc8ae..., analisa cf06fa9a...) ficaram obsoletos; os novos estão na seção 5.

| Achado | Quem | Correção |
|---|---|---|
| P1: `passo_l` assíncrono de `gdn_gpu.rs` e `atn_gpu.rs` era `pub fn` segura | rev-1 | Agora `pub(crate) unsafe fn passo_l` com `# Safety` (vida útil, exclusão de acessos, espera na mesma stream, erro). `passo` continua público e seguro (Sync, dentro de `unsafe` com SAFETY). Os chamadores em `camada_gpu.rs` têm o SAFETY que demonstra as obrigações. Varredura: as demais variantes com `Lanc` são `unsafe fn` (`gemv_q8_l`, `gemv_q8_sel_l`, `lanca`, kernels do `experts_grade`) ou terminam esperando (`logits_l`, `roteia_l`, `passo_l` do MoE). Guarda de compilação: o teste `variantes_assincronas_do_gdn_e_da_atencao_sao_unsafe...` varre as fontes e reprova qualquer `pub fn` nova com `lanc: Lanc` fora das três permitidas do MoE; a visibilidade `pub(crate)` impede o uso por fora da crate. |
| P2: o teste de erro não exercitava erro dentro do S3 com kernels pendentes | rev-1 e rev-2 | (a) Gancho só de teste `moe_gpu::injeta_falha_no_segmento` lido em `segmento_experts` logo depois de `experts(.., Async)`; o fim do segmento passa por `encadeia::fecha_segmento`, que no erro ESPERA a stream antes de devolver (antes do `liberar` do `com_lote`). Teste de GPU novo `gpu_encadeia_erro_dentro_do_segmento_s3_espera_antes_de_liberar_e_o_reset_recupera` (compila, não rodou): confere injeção com pendência marcada e lote aberto, espera de erro contada, lote/pino/pouso zerados, modelo inutilizado e o reset voltando à saída de `ref`. O teste de erro entre camadas ficou como cobertura separada. (b) Etapa de segurança na MESMA janela, antes das medidas: os 4 testes de GPU de `encadeia_gpu` com exatamente 4 executados e passados (zero testes, ignorado ou `IGNORADO` = falha), teto de 300 s (era 240 s) dentro dos 840 s, falha = SEM PROVA e as medidas não rodam; a validade ganhou `seguranca=OK` e o analisador só decide com ela. Detecção sem GPU: `fecha_segmento` real roda em `encadeia::tests` com um diário de esperas falso, e mutantes que removem a espera do erro, desarmam a pendência sem esperar, esperam também no sucesso ou removem o gancho são detectados pela execução ou pelas guardas. |
| P3 rev-1: controles `preparo` e `morte` com alvo inexistente (`G_MIN = 1.91 `) | rev-1 | Troquei por `GANHO_MIN = 1.15 ` para `1.10 `. Os três controles rodaram separados no Debian: `texto` recusa antes de criar workers ("nada foi executado"); `preparo` alcança o worker e registra "preparo da copia falhou"; `morte` termina com "sem resultado: o worker terminou sem publicar o status" pela contabilidade. O controle válido sem gancho é detectado (`ok mutante controle-valido`). |
| P3-1 rev-2: "byte a byte o atual" | rev-2 | Trocado em CRITERIO, PLANO e `encadeia.rs` por "com `ref` a sequência de lançamentos, esperas e cópias é a de antes (mesmo comportamento)". |
| P3-2 rev-2: 5 das 24 esperas por camada de atenção são descidas inúteis | rev-2 | NÃO entra na 4a. Oportunidade para a 4b: um `le_att_porta` (uma `baixa_direta`) usado só pela camada no lugar de `le_saidas` leva a atenção de 24 para 19 esperas por camada e o modelo de 363 para 313 esperas por token (cerca de 14% das que sobram), sem mudar kernel nem ordem; exigiria recongelar o modelo de esperas. |

## 2c. Revisão 291 (nível 2, REQUEST_CHANGES): seleção dos 4 testes e teto da segurança

O CRITERIO.md MUDOU de novo depois da revisão 291 e antes de qualquer dado de GPU (nenhuma janela rodou). Os hashes de antes (CONGELADO 76d58a81..., CRITERIO 9030ec60...) ficaram obsoletos; os novos estão na seção 5.

| Achado | Quem | Correção |
|---|---|---|
| P1: o binário `encadeia_gpu` lista 6 testes ignorados (2 do `fechamento_g4e.rs`, incluído por `#[path]`) e a etapa exigia 4 listando e rodando sem filtro | rev-1 e rev-2 | A etapa lista e roda só com o filtro positivo de substring `gpu_encadeia_` (sem `--exact`), terceiro modo de `lanca_lastro_teste` (`~texto`). Exige exatamente 4 listados (`lista_seguranca`), "running 4 tests", 4 passados e "12 filtered out" (10 puros + 2 do g4e); `veredito_seguranca` ganhou o 4º argumento. `N_SEG=4` mantido. O modo sem filtro foi removido do helper. CRITERIO §3 e §5 e os comentários foram atualizados. |
| Conferência com o binário REAL | rev-1 | `test-janela-g16e4.sh`, na compilação real do pacote: com o filtro `gpu_encadeia_` o binário real lista 4 (a mesma função `lista_seguranca` que o preflight usa, comparada ao `N_SEG` lido do roteiro, sem GPU); sem filtro lista 6, com `g4e::` entre eles, e nenhum nome fora do filtro é selecionado. O binário falso passou a listar 6 sem filtro e 4 com ele, e a execução só vale com os 4 argumentos `gpu_encadeia_ --ignored --nocapture --test-threads=1`. |
| Mutantes novos | rev-1 | remoção do filtro na listagem (chamada e função), na execução e troca por `--exact`, e a checagem de "filtered out"; todos detectados pelo `test-janela` (janela falsa com o binário falso). |
| P3-1 rev-2: o teto da segurança não tinha estimativa | rev-2 | Estimativa abaixo; `TETO_SEG` subiu de 240 para 300 s. |

Fechamento da 291: mutantes 195 de 195 numa rodada única (rc 0, 195 linhas `ok`, 40 min 46 s, jobs 4, vigia e timeout de 4 h); `test-janela-g16e4.sh` com a compilação real do pacote no Debian rc 0; autoteste ok; Debian limpo.

Estimativa de tempo da etapa de segurança (não medida, com fonte): cada um dos 4 testes chama `monta()` (abre o GGUF, orçamento, `PesosGroot`, `ModeloGpu`) e cada `cache_frio` aloca cerca de 6,9 GiB. Carga do Groot: 1 s com o GGUF no cache de páginas e até cerca de 90 s a frio, mais segundos de `cudaMalloc` (G4E-FECHAMENTO-GPU-20261115/PLANO.md, linha 32, e CRITERIO.md, linha 67, que citam a G4d2). Cálculo: a primeira carga pode ser a frio (cerca de 90 s) e as 3 seguintes quentes (cerca de 1 s mais cerca de 5 s de alocação cada), então 90 + 3 x 6 = 108 s; os 10 `roda` (prefill curto de p1, cerca de 5 tokens x 40 camadas x 3,97 ms, mais 8 decodes de 14 a 48 ms, com cache frio) somam cerca de 20 a 40 s, e os 3 prefills curtos dos testes de erro são desprezíveis. Total esperado de 130 a 150 s no pior caso realista, contra os 240 s anteriores (folga de 90 s) e os 300 s agora (folga de cerca de 150 s). O pior caso patológico (4 cargas a frio, 4 x 90 s) estouraria qualquer teto razoável e é descartado porque o cache de páginas fica quente depois da primeira carga. Sobram 840 - 300 = 540 s no mínimo para a medida: na janela AB-JUNTAS-20261118 (log `resultado-20261118-140949/janela-ab.log`, linhas 10 e 73) 40 pedidos levaram 534 s, o que dá cerca de 280 s para os 21 pedidos desta janela, com folga de cerca de 260 s. O teto único da janela continua 840 s (máximo 1.000 s, envelope com `--teto 900`).

## 3. Testes (todos no Debian, sem GPU)

- Biblioteca (`cargo test --release --offline --no-fail-fast`, cópia `~/g5/g16e4-raiz`): 448 passam e 1 falha em `tokenizador::testes::prova_5a_ids_template_roundtrip_decode` (arquivo `texto-a` ausente na cópia, ambiente); `tipos` falha em `motor_words_forjado` (trybuild: texto do compilador sem a linha `a struct named Words exists in another namespace`, versão do rustc). Nenhuma das duas toca o encadeamento. Os demais alvos passam, inclusive `encadeia_gpu` (10 passam, 5 de GPU ignorados) e `g16e4_integra` (17 passam, 3 de GPU ignorados). Com `LASTRO_ENCADEIA=ref` o comportamento é o atual (os testes antigos do moe-rt passam sem alteração).
- Suíte moe-rt após a revisão 290: lib 459 passam e 1 falha (tokenizador, ambiente), `trybuild protocolo_do_cache_recusado_pelo_compilador` falha (as mesmas 2 de antes). `encadeia::tests`: 22 passam (eram 20; mais o teste de `fecha_segmento` e a guarda de unsafe). `encadeia_gpu`: 16 anunciados, 10 passam, 6 de GPU ignorados. Antes: 20 passam (11 originais, 2 deles de fontes: chave, resolve, pré-requisitos, `lanc`, contadores, modelo de esperas, Drop da `Pendencia`, espera antes do `liberar`; mais 9 guardas de estrutura nas fontes: o segmento S3 roda dentro do `com_lote` com a pendência antes do primeiro lançamento, só `Async` no segmento dos experts com uma descida, desvio só em `Async`, `ref` com `Async` é erro, cauda, wrappers `Sync`, kernels do GDN e da atenção pelo `Lanc`, camada, `lanca`).
- Autoteste do analisador: `autoteste ok` (`analisa-g16e4.py autoteste`).
- `test-janela-g16e4.sh` (binário, nvidia-smi, cargo e ssh falsos; janela falsa de ponta a ponta com a validade lida pelo analisador REAL): OK.
- O que NÃO rodou: nada de GPU (`encadeia_gpu` e `gpu_g16e4_integra` só compilam) e o preflight de cubin do `compila-g16e4.sh` (precisa do tileiras, que o Debian não tem).

## 4. Mutantes (rodada após a revisão 290)

Rodada completa no Debian: 189 de 191 detectados (`~/g5/g16e4-mut-final3.log`, 39 min 40 s). Os 2 não detectados (`seguranca-veredito-aceita-zero`, `seguranca-rc-nao-lido`) eram oráculos errados no script, não falta de teste; corrigidos e rodados em seguida com `G16E4_MUT_SO="seguranca-*"`: 16 de 16 detectados (`~/g5/g16e4-mut-f4.log`). Total 191 de 191 (71 de roteiros, 51 do analisador, 69 de Rust). A lista abaixo é da rodada anterior e segue valendo em espírito.


`mutantes-g16e4.sh` no Debian (`~/g5/g16e4-mutraiz`, wrapper `~/g5/g16e4-mut-run.sh` com TasksMax=300, vigia e timeout de 4 h, 4 em paralelo; log `~/g5/g16e4-mut-final.log`, rc `~/g5/g16e4-mut-final.rc` = 0): **157 de 157 detectados** em 23 min 6 s ("mutantes-g16e4: OK (todos detectados)", 157 linhas `ok   mutante`, nenhuma `FALHA`). Cada mutante espera o texto da verificação que prova a causa (nome do teste `... FAILED`, mensagem `FALHA ...` do `test-janela` ou a linha do `assert` do autoteste).

- 58 de Rust (os 20 testes de `encadeia::tests`): Async onde deve esperar (descida, `moe_soma`, shared, experts, cauda), `esperou` antes da descida, sem espera explícita no erro, pendência não marcada, Drop sem espera, `esperou` que não limpa, `resolve` sem `compare_exchange`, chave padrão `on`, valor inválido aceito, pré-requisito removido (os três), `ref` consultando pré-requisito, `on` sem pré-requisito, contadores, ler a chave por kernel e duas vezes, `on` sem desvio, `ref` aceitando `Async`, atenção `Async` nas projeções, constantes de esperas (6) e o cálculo, `lanca` e `sincroniza_se_sync` trocados, wrappers `Sync` que viram `Async` (gdn, atn, q8, despacho).
- 48 do analisador (`analisa-g16e4.py`): constantes, razões invertidas, ordem das classes, disp, VRAM, corretude (hash, ids, falhas, campo bit a bit), contagens de cache, caminho e passos de encadeia, estrutura, validade (cabeçalho, rodapé, hash, contraditória), envoltórios de segurança.
- 51 dos roteiros: `janela-g16e4.sh` (placa, GPU vazia, I6, veredito, saneamento, validade, tabelas, dump, ambiente sem `LASTRO_ENCADEIA`, marcador, congelado), `lanca-g16e4.sh` (pacote derivado do CONGELADO, extração, teto, caminho) e `compila-g16e4.sh` (contagens exatas).
- A primeira rodada achou 5 não detectados (veredito `IGNORADO` com `PASSA`, `.d` executável no `acha_binario`, mensagem do log pré-existente, `exige` com `running` e `passed` trocados): corrigidos com testes novos no `test-janela-g16e4.sh` e a rodada completa repetida.

## 5. Arquivos da janela e hashes

Todos em `qual-runs/G16-E4-ENCADEIA-MOTOR-20261119/`: `PLANO.md`, `CRITERIO.md`, `analisa-g16e4.py`, `janela-g16e4.sh`, `lanca-g16e4.sh`, `compila-g16e4.sh`, `test-janela-g16e4.sh`, `mutantes-g16e4.sh`, `g16e4.env.exemplo`, `g16e4-local.env.exemplo`, `CONGELADO.sha256` (119 entradas) e `CRITERIO-ANTES-DE-DADOS.sha256`. Os dumps vêm de `qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256` (os mesmos do G-1).

```
44be1e87cd7f87254307641a328643429f2ca8bbfe416f62ec6a56b0293f5a3a  CONGELADO.sha256
bfd44dd9330c59a2c8d1fd04398542c0f4f0e1127812368c5df5fa1535c67f9a  CRITERIO-ANTES-DE-DADOS.sha256
da3b2428a401d50efe2c3dab579f3a22d31016934ab4fd961ed687d1189b7d56  CRITERIO.md
d39df38304256b0952985597c306b901fa5d9033999b061d237e17afa03b2309  analisa-g16e4.py
fdcc80c882ffaaaca249d5ce4c26998aa995921ad26bcd5abee210bf0663def2  janela-g16e4.sh
de8efa54a6d1b36f60f84a0d83f220706d316c238261133e306460aeaadbe8b7  lanca-g16e4.sh
8898ba8b4e2385aa276f95f2cc9dc02ff7af09be9c51d1d6d9411dc0c89b1ea6  compila-g16e4.sh
638d140572abbe07f4e9cfb498bc1e18b3c322f0546487527696ea2ef69413f2  test-janela-g16e4.sh
e2204cd6b7f825ae71deb78e72d020c31c18297d5195b0c3d83fe2485fe7b9cd  mutantes-g16e4.sh
2a85d855e1930dc54dbcfeba8ba26223655e9fe2579a80d9ff3ccec04a4e84ae  rust/moe-rt/src/encadeia.rs
5ed84497b0357c1f2e766e43765c0d6d6b3da8b16701361c8777371505feddf1  rust/moe-rt/tests/g16e4_integra.rs
952a6650311a8a145803b986a3aa0748dc741ecf9b933cc15a1f7f357086ec62  rust/moe-rt/tests/encadeia_gpu.rs
```
(`PLANO.md` está no CONGELADO.) Se qualquer arquivo listado no `CONGELADO.sha256` mudar, regerar o manifesto e repetir `test-janela-g16e4.sh` e os mutantes.

## 6. Riscos

- Corrida entre um lançamento pendente e uma liberação (tensor ou slot do cache). Mitigação: a `Pendencia` espera a stream no Drop, o S3 roda dentro do `com_lote`, e há guardas de fonte e mutantes para a ordem. Só a janela prova que não há corrida de verdade (a saída tem de ser bit a bit igual ao `ref`).
- Erro adiado: uma falha de kernel aparece na espera seguinte. O teste de GPU com erro injetado cobre; não rodou.
- A atenção só ganha 7 kernels encadeados (4a); o ganho da janela depende em grande parte do GDN e do MoE.
- Subida pageable via `cuMemcpyHtoDAsync` é staged antes de retornar (segura); `enfileira_em` mantém o `Vec` vivo até a descida seguinte.
- Os guardas de fonte são textuais: uma refatoração que preserve o comportamento mas mude o texto vai quebrá-los (falha fechada, não silenciosa).

## 7. O que só a janela prova

Saída bit a bit igual ao `ref` em todos os 21 pedidos, o ganho de decode (meta 1,15 em p2 e p4, piso 1,05), prefill sem regressão, pico de VRAM dentro de 12,885 GB, ausência de corrida em GPU real, e o efeito do desvio D3 (R1 e R2 fora do critério, controle `ref` na mesma janela).

## Fechamento antes da nova revisão (exec, 19/11 14:20)
- Mutantes: rodada única final de **191 de 191 detectados** (script e oráculos finais, rc 0, 191 linhas ok contadas, 39 min 51 s, 4 jobs, vigia e timeout de 4 h). As rodadas 189/191 e 16/16 acima são histórico.
- test-janela-g16e4.sh com a compilação real do pacote no Debian: rc 0 (a primeira tentativa falhou por layout da cópia de trabalho no Debian, symlink de qual-runs, e foi repetida com pasta real; nenhum arquivo do repositório mudou).
- Hashes finais conferidos: CONGELADO.sha256 76d58a81…6384, CRITERIO.md 9030ec60…7a77, analisa-g16e4.py d39df383…2309.

## Resultado da janela do motor (19/11 16:11 a 16:16, pasta resultado-20261119-161054)
Janela VALIDA, etapa de segurança OK (4 testes gpu_encadeia_, incluindo erro dentro do S3), critério e roteiro sem alteração após os dados. Análise em analise-decide-20261119.txt.
- **DECISAO: SUCESSO.** Saída bit a bit igual ao ref em todos os pedidos.
- Decode ref/encadeia: p2 1,457x, p4 1,449x, p1 1,447x (meta 1,15 em p2 e p4; piso 1,05). ms/passo: ref 14,72 (p2) e 14,69 (p4); encadeia 10,10 e 10,13. Ganho de ~4,6 ms/token, dentro do esperado (2,5 a 4 ms era a hipótese; o teto do microbench era 5,0).
- Prefill (prefill_resto) ref/encadeia: p2+p4 1,196x e p3 1,134x (mínimo 0,95): também ganhou.
- VRAM de pico dentro do orçamento. Controle ref: 1447 esperas/token (modelo), contra 363 no encadeia.
- O padrão da chave continua `ref`. Trocar o padrão para `on` é decisão do Breno (como nas unidades anteriores).
- Próximo: 4b (cortar descidas inúteis da atenção, `le_att_porta` 24→19 esperas por camada de atenção) e as frentes seguintes de L/O.
