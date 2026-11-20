# G16 re-perfil do decode com `LASTRO_ENCADEIA=on`: plano (19/11/2026)

Escopo: MEDIR, não otimizar. A G16 etapa 4 levou o decode de 14,7 para 10,1 ms/token (bit a bit igual ao `ref`). O coordenador pediu o ranking dos gargalos com o encadeamento ligado para escolher o próximo alvo pelo dado (4b = `le_att_porta`, 24 para 19 esperas por camada de atenção, espera este re-perfil). Nenhuma GPU foi usada na escrita desta unidade; a janela única fica para quando o Breno autorizar.

## 1. Problema e método

O perfil por sonda da G15 (`perfil_g6`, `sync_op` que espera a stream) é incompatível com `on` (pré-requisito: perfil desligado). Método adotado, validado contra o código: cronometrar com `Instant` no host nas FRONTEIRAS dos segmentos que já terminam numa espera da stream, acumulando em contadores atômicos atrás de uma chave NOVA, `LASTRO_PERFIL_SEG` = `off` (padrão) ou `on` (valor inválido é erro). Como cada fronteira já espera a stream, o tempo entre duas marcas é a parede real do trecho (GPU + espera + host), sem nenhuma espera extra, e a soma dos trechos de um passo é menor ou igual à parede do passo por construção. Ordem de redução, lançamentos, esperas e cópias não mudam.

Segmentos (12, em `rust/moe-rt/src/perfil_seg.rs`): `embedding`; por camada GDN `mixer_fim` (subida de x, norma, S1 com 5 kernels, projeção de saída, descida), `pos_mixer` (soma residual do host, subida, norma pós, descida de xn2), `roteador`, `topk` (host), `cache_h2d` (pedido do lote e cópias H2D), `s3` (tabela, experts, shared, soma, descida única), `host_moe` (liberar, conferências, soma residual do host), `host_camada`; por camada de atenção os mesmos mais `atn_qkv` (norma, projeções q/k/v, 3 descidas) e `atn_nucleo` (kernels do núcleo e descida de `att_porta`), com `mixer_fim` = saída da atenção (subida de `att_porta`, projeção o, descida); `cauda`. A parcela NÃO atribuída é a parede do passo (relógio do harness em volta de `decode`) menos a soma dos trechos.

Decisão sobre eventos CUDA por segmento: NÃO nesta unidade. Separariam GPU de host dentro de um trecho, mas inserem registros na stream e exigem consulta por segmento; só valem numa unidade própria se o trecho dominante for misto e a escolha do alvo depender da separação.

## 2. Instrumentação (mínima)

- `src/perfil_seg.rs` (novo): chave, contadores atômicos, `inicia`/`tipo`/`marca`/`termina` (estado por thread; sem passo ativo, uma leitura de variável da thread e nada mais). A chave é lida UMA vez por passo, em `ModeloGpu::token`, e só liga em decode com logits e `LASTRO_ENCADEIA=on`.
- 15 linhas de chamada em `modelo_gpu.rs`, `camada_gpu.rs` e `moe_gpu.rs`, cada uma numa linha própria que começa em `crate::perfil_seg::`. Teste de fontes: tirando essas linhas, o código de produção desses três arquivos tem o mesmo hash do HEAD 485e2f0 (FNV-1a), logo `ref` e `on` sem a chave são o código de antes.
- Testes de CPU: chave ausente = desligada, valor inválido = erro, soma dos trechos <= parede, passo com erro descarta a parede, relógio que anda para trás não estoura, guardas de fonte (marcas, leitura única, nada no caminho `ref`).

## 3. Janela

Harness `rust/moe-rt/tests/g16p_integra.rs` (`gpu_g16p_integra`, `#[ignore]`), derivado de `g16e4_integra.rs`. Três vias no mesmo modelo carregado: `ref` (só a referência bit a bit), `sem` (on, cronômetro off) e `com` (on, cronômetro on). Roteiro de 24 pedidos: p2, p4 e p1 com 7 pedidos (ref, sem, com descartados; depois sem, com, com, sem); p3 com 3 (ref, sem, com). Saída em três tabelas: resumo, passos e segmentos. Janela única pelo envelope `janela-gpu-strata.sh` via `lanca-g16p.sh` (`--so-preflight` e `--dry-run`), com a mesma etapa de segurança da etapa 4 (4 testes `gpu_encadeia_`, 300 s) porque a instrumentação toca o caminho `on`. Teto da janela 840 s (máximo 1.000 s).

## 4. Critério e analisador

`CRITERIO.md` (congelado por sha256 ANTES de qualquer dado) fixa a VALIDADE (janela válida, bit a bit, overhead <= 3%, não atribuída <= 15%, dispersão <= 5%), a regra do ranking e a regra de escolha do alvo. `analisa-g16p.py` é fail-closed (qualquer coisa fora do formato é SEM PROVA) e tem autoteste. Não decide troca de padrão nem implementa o 4b.

## 5. Provas sem GPU

`compila-g16p.sh` e `test-janela-g16p.sh` (binário, nvidia-smi, cargo e ssh falsos; filtros de teste POSITIVOS com contagem conferida contra o binário REAL, sem colisão por substring), `mutantes-g16p.sh` no Debian (>= 40, oráculos estreitos, N de N em rodada única), suíte do moe-rt sem GPU (2 falhas conhecidas: tokenizador `prova_5a...` e trybuild `protocolo_do_cache`), `CONGELADO.sha256` e `CRITERIO-ANTES-DE-DADOS.sha256` (caminhos relativos à raiz do repositório).

## 6. O que NÃO se conclui

Nada sobre outros prompts além de p1 a p4 do G-1, outra placa ou o padrão da chave. O ranking é de parede por trecho, não de tempo de GPU por kernel.
