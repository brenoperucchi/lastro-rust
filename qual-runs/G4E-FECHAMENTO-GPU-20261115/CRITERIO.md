# G4e: critério do fechamento da fase A na GPU (escrito e com hash registrado ANTES de qualquer dado; congelado por `CONGELADO.sha256` antes de qualquer execução em GPU)

Etapa: fechar a fase A do Groot-19B-A3B Q8_0 (`qwen35moe`) com o modelo completo da G4d2 (`rust/moe-rt/src/modelo_gpu.rs`, aprovado e commitado, NÃO alterado) montado dentro do orçamento de VRAM do DESENHO da G4 (`qual-runs/G4-INTEGRACAO-20261114/DESENHO.md`): KV de 32.768 posições em F32, estado da GDN, cache de experts do G3b com TODA a sobra. Plano: `PLANO.md` (esta pasta).
Decisões técnicas por delegação do Breno de 14/11/2026 22:57. KV de 32 ou 16 bits, 5090, Strata e push continuam com o Breno. Nenhum critério ou manifesto de G2, G2d, G4a, G4b, G4c, G4d1 e G4d2 é alterado.

Ordem dos arquivos: este arquivo foi escrito com o código (`tests/fechamento_g4e.rs`) já compilando e com nenhum dado de GPU, de VRAM ou de velocidade existente. O sha256 dele foi gravado em `CRITERIO-ANTES-DE-DADOS.sha256` antes de qualquer execução e ele não é editado depois.

Teste: `rust/moe-rt/tests/fechamento_g4e.rs`, roteiro `janela-g4e.sh` (esta pasta), RTX 3080 Ti, **uma execução por perfil**, sem repetição depois de REPROVA ou SEM PROVA (nem com outro limite, outro binário ou outro log; corrigir o código abre etapa nova com critério novo). Perfil `base`: teto TOTAL de **300 s**. Perfil `p3`: ver seção 6.

## 1. O que roda no perfil base

Duas partes, nesta ordem, no mesmo teto de 300 s (a do Granite tem sublimite de 60 s):

1. Regressão do Granite na GPU: o binário `motor_gpu` (seção 3).
2. `gpu_g4e_fechamento`: o Groot na GPU com contexto **32.768** posições, KV **F32**, cache de experts com a sobra do orçamento (`sobra_cache`), caso **p2** (prefill de 53 tokens, depois **16** passos de decode: os passos 1 a 4 forçados com o argmax do llama.cpp, os 12 seguintes greedy livres).

Parâmetros fixos (o roteiro zera `LASTRO_G4E_CTX` e `LASTRO_G4E_KV`, então o teste usa estes): contexto 32.768 (decisão por delegação de 14/11); F32; capacidade nominal 12 GiB (`min(12 GiB, total da CUDA)` menos a base de outros processos); folga 1 GiB, pouso 256 MiB, passo de prefill 512 (declarados no DESENHO, não medidos: esta janela é onde se testam). O cache recebe `orcamento_bytes = sobra_cache` e `pouso_bytes = 256 MiB`.

## 2. (a) VRAM medida do modelo completo contra o orçamento declarado

Medida: `cuMemGetInfo` (`total - livre`, que inclui outros processos) em quatro pontos: **P0** depois de criar dispositivo e stream (contexto CUDA existe); **P1** depois de `ModeloGpu::novo` (pesos, KV, estado da GDN, rascunho); **P2** depois de criar o cache de experts; **pico** = maior valor amostrado depois do primeiro token do prefill, depois do prefill inteiro e depois de cada passo de decode. A base de outros processos (`B`) vem de `nvidia-smi` no roteiro, com a lista de processos de computação vazia (o desktop), em MiB inteiro como o `nvidia-smi` imprime, e entra descontada do total e do pico.

Orçamento declarado (função `orcamento` de `orcamento_g4.rs`, com `vram_total = min(12 GiB, total CUDA) - B`): com `B = 0` são os números do DESENHO: residente sem KV 4.148.425.216 B, KV F32 de 32.768 posições 1.342.177.280 B (1,25 GiB), sobra para o cache 7.394.299.392 B (6,886 GiB). Com `B > 0` a sobra diminui `B`; o teste imprime o orçamento usado (`ORCAMENTO:`).

Limites (função `avalia_vram`; qualquer um violado é REPROVA; todos exercitados por teste de CPU, inclusive no byte do limite):

| | limite | o que prova |
|---|---|---|
| V1 | `P1 - P0 >= pesos + KV + estado GDN` (pesos = `ModeloGpu::vram_pesos`, KV e estado = orçamento) | a conta declara o que de fato está na VRAM |
| V2 (RELATO, não reprova) | `aux_do_modelo = (P1 - P0) - (pesos + KV + estado)`, comparado com o workspace declarado (104.146.944 B) só como informação | V2 virou relato porque o alocador (cerca de 700 alocações assíncronas) e a carga do JIT do cutile entre P0 e P1 caem na folga do DESENHO, que o V4 já confere, e porque o workspace foi declarado para 512 posições e o motor roda token a token: o número não testa a declaração |
| V3 | `P2 - P1 >= bytes alocados pelo cache` (`CacheExperts::bytes_vram`) | o cache ocupa o que diz ocupar |
| V4 | `(pico - B) - (pesos + KV + estado + bytes alocados pelo cache) <= folga + workspace` (1 GiB + 104.146.944 B) | o sobrecusto REAL (contexto CUDA, módulos, cuBLAS, rascunho, fragmentação) cabe no que o DESENHO declarou |
| V5 | `pico - B <= vram_total` do orçamento | o processo não passa do orçamento |
| V6 | `bytes alocados pelo cache <= sobra_cache + pouso` | o cache não passou do orçamento que recebeu |

Também: `ModeloGpu::vram_pesos` tem de ser igual a `denso + output + output_norm + embedding` do orçamento (2.636.237.312 B no Groot); qualquer diferença é REPROVA. Ordem dos pontos `P0 <= P1 <= P2 <= pico`, senão a medida não é confiável (REPROVA, pela mesma regra).
Se o orçamento já estoura no contexto pedido (`estoura`), o teste diz SEM PROVA: não há o que medir.

Relato (sem limite próprio; linha `VRAM-RELATO` com `aux_do_modelo`): contexto CUDA = `P0 - B`; sobrecusto real; `aux_do_modelo`; slots do cache; métricas e diagnóstico do cache.

Limites declarados da medida: (i) o pico é AMOSTRADO nos pontos acima, não contínuo; um pico entre duas amostras não é visto (o cache é todo alocado na construção, então o que cresce depois é só módulo CUDA e rascunho, e o primeiro token é amostrado de propósito); (ii) `cuMemGetInfo` enxerga a placa toda, por isso a base `B`; (iii) o workspace declarado vale o passo de 512 posições e o motor atual roda token a token, então V2 e V4 têm folga a favor; (iv) o contexto de 32.768 aloca o KV inteiro, mas o teste preenche só 53 + 16 posições, então o que se mede é o ALOCADO, que é o que o orçamento conta.

## 3. (b) Regressão do Granite

O Granite não passa por `modelo_gpu.rs`: usa `model.rs`, `block.rs`, `cpu.rs`, `cuda_backend.rs`, `cuda_dense.rs` e o `motor/`, e nenhum desses arquivos é tocado pela G4e. Três conferências:

- **b1 (CPU, sem GPU)**: `CUDA_VISIBLE_DEVICES= cargo test --release` inteiro passa (inclui `motor_model`, `block`, `model`, `motor_*` e os testes unitários do `motor/`, com as fixtures sintéticas do Granite MoE de `tests/common`). O número de testes passados e ignorados vai no relatório; contra o estado de partida só os testes novos de `fechamento_g4e` (9) podem ser a diferença.
- **b2 (integridade)**: `GRANITE-INTOCADO.sha256` fixa o sha256 de TODOS os 195 arquivos versionados de `rust/moe-rt` no commit de partida (`ffc98a7`), inclusive `lib.rs`, `gpu.rs`, `cache_experts.rs`, `quant.rs`, `Cargo.toml` e `Cargo.lock`. A G4e só acrescenta `tests/fechamento_g4e.rs` (arquivo novo, fora do manifesto). O roteiro recusa a janela (SEM PROVA) se qualquer um difere. Isso prova que o caminho do Granite é o mesmo byte a byte, então o resultado dele na janela abaixo vale para o código que existe.
- **b3 (GPU, mesma janela)**: o binário `motor_gpu` (`cargo test --release --test motor_gpu --no-run`; os dois testes `token_barrier_no_cuda_bate_com_o_simulador` e `controle_roteamento_deslocado_e_acusado`, 31 fixtures do simulador no `CudaBackend`, contadores exatos) com `MOE_RT_REQUIRE_GPU=1`, que falha se não houver GPU em vez de passar em silêncio. O critério é o próprio dos testes (contadores iguais aos do simulador); o log tem de mostrar `test result: ok. 2 passed`. Qualquer falha, ou código de saída diferente de 0, é REPROVA.

O que NÃO entra: o portão de correção do passo de várias posições do Granite (`tests/motor_passo_gpu.rs`, critério `qual-runs/A2-LOTE-20261103/criterio-e4b.txt`) exige os modelos Granite 1B e 3B, a 4090 sozinha e o `E4B_GPU_AUTORIZADO=1` explícito do Breno, e é uma janela de outra fase. Como b2 prova que o motor do Granite não mudou, o resultado dele continua o do último registro. Se o Breno quiser reexecutá-lo, é janela própria dele.

## 4. (c) Velocidade fim a fim: MEDIDA, sem limite

O teste registra, no `LASTRO_G4E_SAIDA` e no log: **prefill** do p2 (53 tokens, tempo total da chamada de prefill, que inclui a descida dos logits do último token) em tokens/s, mais o tempo do PRIMEIRO token do prefill à parte (`prefill_primeiro_s`, arranque frio: JIT e carga de módulos) e a taxa dos tokens 2 a n (`prefill_tok_s_2_a_n`), só relato; **decode** (16 passos) em tokens/s, mediana em ms por passo e o tempo do primeiro passo à parte (frio). Linha `VELOCIDADE p2: ...` e `VELOCIDADE-LIMITE: nenhum`.

**Não há limite de velocidade, e isso é decidido aqui, antes do dado, por três razões**: (1) não existe no repositório referência do llama.cpp do Groot em GPU: a única do Groot é o decode em CPU de 9,7 tokens/s do G-1 (`G1-REFERENCIA-20261114/RESUMO.md`, outro hardware, outro modo), que se registra como CONTEXTO e não como razão; as razões Lastro/llama.cpp que existem (`LLAMACPP-COMPARA-20261030`, `A2-LOTE-20261103/RELATORIO-LASTRO-X-LLAMACPP-20261109.md`) são do Granite na 4090 e não valem para o Groot; (2) o motor roda token a token, com cada lançamento esperando a stream, as ativações viajando pelo host em toda fronteira de camada e a cópia do cache síncrona, e a G4d1 mediu cerca de 4 ms por token-camada: o número resultante é uma linha de base honesta de um motor sem prefill em lote, e uma meta inventada seria um número sem fonte; (3) o prefill token a token não é comparável com o prefill em lote do llama.cpp.
Só uma falha da medida vira SEM PROVA: tempo ou taxa não finita ou não positiva (`taxa` e `mediana` recusam, testadas).
A referência de llama.cpp em GPU na mesma placa, mesmos ids de p2 e p3, **fica de fora desta etapa**: é medição própria (`llama-bench` ou equivalente, com o llama.cpp recompilado para a placa), com roteiro e critério dela, e a razão só sai quando as duas medidas existirem. Decisão do exec/Breno (PLANO.md, pendência 3).

## 5. Correção contra o dump (integração, não substitui o G4d2)

No mesmo teste, os passos 0 a 4 do p2 (o prefill e os 4 decodes forçados) são conferidos contra o `result_output` do dump do llama.cpp com os limites D da G4d2, lidos de `qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv` (congelado): L2 relativo dos logits `<= max(1e-6, 2 x 7,6415e-2) = 0,15283`; erro absoluto máximo de logit `<= max(1e-5, 2 x 1,16641) = 2,33282`; argmax **igual ao do dump, sem isenção, no p2** (a G4d2 teve os 5 argmax do p2 iguais ao dump, margens de 2,2 a 10,7); no p3, a regra da G4d2 (igual, a menos que a margem do dump caiba em `2 x 2,33282`), porque o p3 não tem referência CPU F32 de 2.217 tokens. Serve para provar que o modelo montado com o KV de 32.768 e o cache grande continua dentro do que a G4d2 aprovou. Acima do limite, NaN/Inf ou argmax fora da regra é REPROVA.

## 6. (d) p3 em prefill em lote OU janela própria com teto maior: proposta, decisão marcada para o exec

Contas (todas reproduzidas em `conta_de_tempo_do_p3_passa_do_teto_de_300_s_e_cabe_em_600`): o p3 tem 2.217 tokens; a G4d1 mediu 17 s para 4.280 token-camadas (3,97 ms por token-camada); token a token são 2.217 x 40 x 3,97 ms = **352 s** só no prefill, acima do teto de 300 s. Mais a carga dos pesos (1 s com o GGUF no cache de páginas, até cerca de 90 s a frio) e 4 passos de decode (cerca de 0,6 s): 355 a 450 s. Teto proposto para a janela própria: **600 s** (margem de 1,3x sobre o pior caso).

- **Opção A, janela própria `p3` (sem código novo)**: o roteiro já tem o perfil `p3` (teste `gpu_g4e_p3`, teto padrão 600 s, uma execução). Mede VRAM e correção em contexto de 2.217 posições (KV realmente preenchido, 2.221 posições) contra o `result_output` do dump nos 5 passos, com os mesmos limites D e a mesma regra de argmax da seção 5 e os limites V1, V3, V4, V5 e V6. Velocidade só medida. Limite declarado: com as margens do `ids.txt` do p3 (3,41618; 3,07406; 4,14414; 2,1364; 4,51694, todas abaixo de 2 x 2,33282 = 4,66564) a regra do argmax não restringe nada no p3: a prova de correção do p3 é SÓ o L2 e o `logit_abs` contra o dump, e o relatório imprime o argmax como relato. Limite declarado: o dump do p3 só tem `result_output` (e `l_out`, `ffn_moe_topk`, `ffn_moe_weights_norm`, sem `result_norm`), sem referência CPU F32 (o CPU em 2.217 tokens não foi rodado) e sem limite C, então só o limite D vale e ele é grosso (pega erro grosso, não fino). Custo: cerca de 7 a 8 minutos de 3080 Ti, uma vez.
- **Opção B, prefill em lote (unidade própria `G4f`, kernel novo)**: não cabe nesta etapa. Exige: GEMM Q8_0 com M posições para as projeções (hoje só existe o `gemv_q8` por token), varredura da GDN sobre T tokens em um lançamento (a regra delta é recorrente; hoje um lançamento por token), atenção causal com T consultas contra o KV, MoE agrupado por expert com o lote do cache pedindo a união dos experts de T posições, e o workspace de 512 posições já declarado no orçamento (104 MB). Cada uma dessas pontas precisa de oráculo f64, calibração e limites próprios, no molde da G4a a G4d2; juntá-las à G4e misturaria a prova de VRAM e de regressão com a prova de um kernel novo. Por isso fica separada. Com ela, o p3 cabe no teto de 300 s e a velocidade de prefill passa a ser comparável com a do llama.cpp.
- **DECISÃO DO EXEC**: [x] A (rodar o perfil `p3` depois do perfil `base`, com este critério) [ ] B (adiar o p3 para depois da G4f). Decidido por delegação de 14/11, itens 1 e 2, antes dos dados. Recomendação: A, porque entrega a prova de correção e de VRAM em contexto real agora e não bloqueia a G4f; a B só vale se a 3080 Ti for escassa. A decisão é registrada no relatório; a ausência dela torna o perfil `p3` NÃO EXECUTADO, e a G4e é APROVADA ou não só pelo perfil `base`.
- Critério do perfil `p3` (só se a decisão for A): APROVA com `VEREDITO: PASSA` do `gpu_g4e_p3`, nenhuma violação de V1, V3, V4, V5 ou V6 e os 5 passos dentro do limite D. REPROVA, SEM PROVA e os tetos como na seção 7, com teto de 600 s.

## 7. REPROVA, SEM PROVA, APROVA

**REPROVA** (qualquer um): (1) violação V1, V3, V4, V5 ou V6 (V2 é relato e nunca reprova), ou `vram_pesos` diferente da conta do orçamento, ou pontos de VRAM fora de ordem; (2) logits ou argmax fora da seção 5; NaN ou Inf; (3) erro de CUDA, de lançamento, do cache, de camada ou do modelo (`VEREDITO: REPROVA (erro de GPU: ...)`); lote, pino ou pouso preso no cache ao fim; (4) o teste do Groot não chegar ao fim no teto restante, ou o Granite estourar os 60 s; (5) o `motor_gpu` falhar ou não mostrar `2 passed`.

**SEM PROVA**: linha `IGNORADO` na saída; `GRANITE-INTOCADO.sha256`, `CONGELADO.sha256` ou `DUMP.sha256` que não conferem (o roteiro recusa antes de abrir a GPU); GPU ocupada ou placa diferente da esperada; `GROOT_GGUF`, calibração, dump, tabela de saída ou base de memória ausentes ou inválidos; KV diferente de F32 (F16 não existe na GPU: `atn_gpu` recusa); orçamento que estoura; tempo de prefill ou decode inválido; sobra menos de 20 s do teto para o teste do Groot depois do Granite; a tabela `LASTRO_G4E_SAIDA` já existe.

**APROVA** (perfil base), só se TODAS valerem no log da execução única: (1) `VEREDITO: PASSA` do `gpu_g4e_fechamento` e nenhuma linha `VEREDITO: REPROVA` ou `SEM PROVA`; (2) `test result: ok. 2 passed` do `motor_gpu` e `granite (motor_gpu) rc=0`; (3) nenhuma linha `VRAM-VIOLACAO`; (4) nenhuma linha `IGNORADO`; (5) `voxtype religado: active` se estava ativo; (6) b1 e b2 conferidos fora da janela e registrados no relatório. Relato obrigatório no relatório (sem limite): as linhas `ORCAMENTO`, `VRAM`, `VRAM-CONTEXTO-CUDA`, `VELOCIDADE`, `CACHE`, `CACHE-METRICAS` e a tabela `LASTRO_G4E_SAIDA`, comparando o sobrecusto real com a folga declarada de 1 GiB.

## 8. O que a G4e NÃO cobre

- KV em F16 na GPU (o `atn_gpu` recusa F16: é kernel e decisão do Breno), contexto acima de 32.768 (as contas do DESENHO continuam valendo, mas nada foi alocado), KV preenchido além de 2.221 posições, geração livre longa, temperatura, prompts novos, qualidade do texto.
- Prefill em lote (G4f), referência de llama.cpp em GPU do Groot (medição própria), portão do passo de várias posições do Granite (seção 3), 5090, serviço do Strata, push.
- Pico contínuo de VRAM (amostrado), fragmentação em sessão longa, vários modelos juntos.
- Correção fina: a G4d2 é quem mede erro fino contra o CPU e o f64; aqui só o limite D grosso, como integração.

## 9. Congelamento

`CONGELADO.sha256` (esta pasta) fixa o sha256 de: este arquivo, `CRITERIO-ANTES-DE-DADOS.sha256`, `PLANO.md`, `janela-g4e.sh`, `DUMP.sha256` (os 22 arquivos de dump lidos, conferidos em `~/.cache/lastro-testes`), `GRANITE-INTOCADO.sha256`, `rust/moe-rt/tests/fechamento_g4e.rs`, a calibração `calib-g4d2-p1p2.tsv`, e os fontes de que o teste depende (`modelo_gpu.rs`, `camada_gpu.rs`, `gdn_gpu.rs`, `atn_gpu.rs`, `moe_gpu.rs`, `cache_experts.rs`, `orcamento_g4.rs`, `gguf.rs`, `q8_gpu.rs`, `quant.rs`, `lib.rs`, `Cargo.toml`, `Cargo.lock`). Mudou um byte de qualquer um depois do congelamento, o roteiro recusa a janela. Os binários são `cargo test --release --test fechamento_g4e --no-run` e `cargo test --release --test motor_gpu --no-run` a partir dessas fontes; o roteiro registra o sha256 dos dois.
