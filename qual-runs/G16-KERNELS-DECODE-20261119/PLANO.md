# G16: reduzir o decode atacando os kernels pesados e o custo de lançamento (plano; etapas 0 e 1 executadas, ver seção 13)

Estado: só plano, escrito em 19/11/2026 a partir da G15 (RELATORIO.md, analise-decide-20261119.txt, CRITERIO.md), da G13, da G8 e do código de `rust/moe-rt/src`. Nenhum dado novo, nenhuma GPU usada. O critério da seção 5 só vale depois de congelado (sha256) ANTES de qualquer dado, como na G13/G15. Nada aqui autoriza código: volta ao coordenador (decisões da seção 10).

## 1. Ponto de partida (G15, decode p2/p4, 5090, fixo+paralelo, passo sem sonda 14,69 ms)

- Decisão G15: C (execução de kernels 45,6% a 60,7% do passo), L 13,1% a 28,3%, O 18,9%, R 3,2%, B 0,2%.
- Por token: 972 kernels, 182 subidas, 253 baixadas, 40 syncs (1.447 operações), 0 alocações.
- Alvos (ms/token, medidos com espera por lançamento): experts.kernel 2,65 (160 lançamentos = 4 x 40 camadas), gdn_proj 2,38 (150 = 5 x 30 camadas GDN), shared 1,88 (240 = 6 x 40), gdn_nucleo 1,00 (150), atn_proj 0,61, atn_nucleo 0,61 (70 = 7 x 10 camadas de atenção), roteador 0,50 (40), norma 0,50 (80). Soma da lista: 10,83 ms.
- Pisos da G15 mantidos: TETO_MIN 1,15 (F_MIN 13,04% do passo = 1,91 ms), R1 <= 1,05, R2 <= 15%, dispersão <= 10% (motor) e 5% (microbench, como G13), REALIZAVEL 0,5 (só relato).

## 2. Achado central do código: "kernel" na G15 mistura execução e espera por lançamento

Todo lançamento do motor é `.sync_op(s, OpPerfil::Kernel)` (confirmado em `camada_gpu.rs`, `moe_gpu.rs`, `gdn_gpu.rs`, `atn_gpu.rs`, `gemv_despacho.rs`, `q8_gpu_expert_v2.rs`; os comentários dizem "cada lançamento espera a stream"). O `ker_ms` bruto inclui o host, e a G15 já declara G2 como intervalo (45,6% a 60,7%). Cada espera custa cerca de 5 a 6 us (G13, microbench b menos a: laço de 40 lançamentos 206 us contra grade de 4 lançamentos 26 us por camada, ou seja 5,2 e 6,5 us por lançamento).

Conta de plausibilidade com o tempo PURO de execução da G8 (v2a, anel frio, 5090) contra o medido na G15 (ms/token):

| alvo | execução pura (G8/G13) | medido G15 | resto (lançar+esperar, indício) |
|---|---|---|---|
| experts (grade, 4 lanç.) | 44 us x 40 = 1,78 | 2,65 | cerca de 0,9 |
| gdn_proj | (20,4+11,9+10,6 = 43 us + alpha/beta F32, não medido) x 30 >= 1,29 | 2,38 | cerca de 1,1 (150 x 5,5 us = 0,8, mais alpha/beta) |
| shared | (3,6+3,6+3,2 + silu, router, porta pequenos) x 40 cerca de 0,5 a 0,7 | 1,88 | cerca de 1,2 a 1,4 (240 x 5,5 us = 1,3) |

Leitura: em shared e gdn_proj a maior parte do "kernel" é lançamento e espera, não execução. Isto é uma HIPÓTESE de plano (G8 mede anel frio e um kernel por vez; o motor mede dentro do passo), e é exatamente o que a primeira janela mede. Consequência: atacar L (encadear sem espera, depois grafo) pode valer mais que otimizar a execução dos três kernels.

Teto de otimizar só a execução dos três (hipótese, usa os % de pico da G8): gdn_qkv/gate/out estão em 42% a 49% do pico, subir para 80% poupa cerca de 0,5 ms/token (1,035x); experts gate/up e shared gate/up e down estão em 17% a 19% do pico, mas são matrizes de 512x2048 de 3,2 a 3,6 us, perto do piso de latência de um kernel (não há folga proporcional ao pico); experts agrupados rendem 44 us/camada, 34% do pico, folga teórica até cerca de 0,9 ms/token. Soma otimista dos três, cerca de 1,5 ms/token (1,11x), abaixo de TETO_MIN 1,15. Só se confirma ou refuta por medida (H4).

## 3. Onde cada kernel é lançado, formas e o que já existe de microbench

Modelo Groot (qwen35moe): 40 camadas, n_embd 2048, 30 GDN (canais 8192, d_inner 4096, n_v/n_k/head em `DimsGdn`) e 10 atenção, 128 experts, 8 usados, n_ff_exp 512, n_ff_shexp 512. Fluxo por camada (`camada_gpu.rs::passo_interno`): sobe x, norma, mixer, baixa, SOMA RESIDUAL NO HOST, sobe, norma, baixa xn2, roteador (kernel + baixa dos logits), top-k no host (`decide`), cache de experts (cache_pedir, copia e sync), tabela de endereços, experts, shared, `moe_soma`, baixa x3, SOMA RESIDUAL NO HOST.

| componente | onde | lançamentos/camada | formas | microbench existente |
|---|---|---|---|---|
| experts | `moe_gpu.rs::experts_grade` -> `experts_grade::lanca_experts` (gate+up numa grade, silu, down numa grade, acc ponderada); caminho `ref` em `experts_ref` (40 lanç.) | 4 | 8 slots de 3 x 512 x 64 x 34 B; tabela de 24 endereços i64 no buffer fixo `scr.tab_d` (unidade A); pesos de acumulação passados como 8 ESCALARES de kernel | `tests/microbench_g13.rs` (ref_a/ref_b/grade_a/grade_b), G8 por forma |
| shared | `moe_gpu.rs::shared` | 6 (gemv gate, gemv up, silu_mul, gemv down, router 1 linha, porta) | 512x2048 (x2), 2048x512, F32 1x2048 | só os gemv na G8 (shexp gate/up/down) |
| gdn_proj | `camada_gpu.rs::mixer_passo` (`Mixer::Gdn`): `gemv_q8_sel` qkv 8192x2048, gate 4096x2048, `cam_matvec` F32 alpha e beta (n_v x 2048), depois `gemv_q8_sel` ssm_out 2048x4096 | 5 | ver acima | G8 (qkv, gate, out); alpha/beta F32 NÃO têm microbench |
| gdn_nucleo | `gdn_gpu.rs::passo`: gates, conv, estado, saída, norma_porta (5 kernels) mais 4 `memcpy_dtod_async` (estado e portas) | 5 + 4 cópias | por `DimsGdn` | nenhum |
| atn | `atn_gpu.rs::passo`: norma x2, rope x2, 2 `memcpy_dtod_async` no cache KV (offset depende de `pos`), split, combine, porta; mais q/k/v e o gemv de saída em `mixer_passo` | 7 + 4 gemv | `ATTN_NS`, `ATTN_BN` | nenhum (G7/G11 tratam gemv) |
| norma, roteador | `camada_gpu.rs::norma` (2 por camada), `moe_gpu.rs::logits` | 2 e 1 | N=2048; router 128x2048 F32 | nenhum |

Existe: G7/G8/G11/G13 (kernels de gemv e agrupamento; harness com anel de slots, eventos, repetições, mediana, TSV, `LASTRO_GPU_TESTES=1`, `GROOT_GGUF`, saída por prefixo de arquivo NOVO). Não existe: microbench de camada completa, de grafo CUDA, de lançamento encadeado de gdn/shared/atn.

## 4. Custo de lançar contra custo de executar (números a usar)

- Espera por lançamento: cerca de 5,2 a 6,5 us (G13). 972 x 5,5 us = 5,3 ms/token, dentro do intervalo de L da G15 (1,92 a 4,14 ms) mais a parte que a G15 coloca em "kernel bruto". Faixa honesta para L+espera embutida: 1,9 a 5,3 ms/token; a medida decide.
- Encadeado sem espera, a G13 mostra a execução pura do grupo de experts caindo a 44 us/camada contra 70,9 us com um sync por operação (grade_b), ou seja um lançamento sem espera custa de 1 a 2 us de enfileiramento no host quando a stream está ocupada.
- Grafo CUDA: custo por nó na reprodução costuma ser menor que o de enfileirar um kernel avulso (valor típico 1 a 2 us, NÃO medido nesta máquina; é o número que a janela produz). Ganho do grafo SOBRE o encadeado é o que falta saber; por isso as etapas medem os dois separados.
- O (18,9% = 2,77 ms: 182 sobe, 253 baixa, 40 sync) depende de viagens ao host, que o grafo não remove sozinho (seção 6).

## 5. Hipóteses, tetos e critério (congelar ANTES dos dados)

Passo de referência: `decode_s` sem sonda, p2 14,69 ms e p4 cerca de 14,8 ms (G15), recalculado no controle da MESMA janela (chave nova desligada = comportamento atual, padrão da G15).

- H1 (encadear sem espera dentro de segmentos, sem grafo): trocar `sync_op` por `async_on` nos lançamentos entre pontos onde o host precisa do dado, mantendo kernels e ordem iguais. Teto teórico = L inteiro: 1,15x a 1,39x (G15); prático 50%: 1,07x a 1,16x. Saída esperada bit a bit igual ao `ref`.
- H2 (grafo CUDA por segmento, replay): teto = L + parte do enfileiramento restante; sobre H1 só vale se o ganho marginal de H2 sobre H1 passar de 3% do passo (0,44 ms). Saída esperada bit a bit igual.
- H3 (fusão que não muda o resultado numérico): candidatos com ordem de redução e de soma idênticas, a conferir por hash: (a) gate+up do shared numa grade com tabela (como `gemv_q8_v2_grade`; reduz 240 para 200 por token); (b) alpha+beta num lançamento (hoje 2 por GDN, 60 por token; exige as duas matrizes F32 contíguas ou tabela); (c) silu_mul absorvido no prólogo do gemv down do expert/shared (cada elemento é a mesma conta IEEE; 40 + 40 lançamentos); (d) porta + router do shared num lançamento (40); (e) soma residual na GPU (add F32 isolado, sem FMA; troca duas viagens ao host por kernel). Teto somado de lançamentos evitados: cerca de 40 + 60/2 + 80 + 40 + até 80 = 250 de 972 (26%) cada um custando 5 a 6 us sem grafo: 1,2 a 1,5 ms (1,09x a 1,11x) antes de qualquer grafo. Em grafo, fusão rende menos (o custo por nó é menor).
- H4 (execução pura dos 3 kernels): teto de 1,5 ms/token (1,11x), seção 2. Só entra se a janela 1 mostrar o resto de lançamento menor que o previsto.
- Regra de decisão entre as frentes (generaliza a seção 4 da G15, mesmas constantes): cada frente tem ganho medido no microbench em ms por token g_f. Contende se g_f >= 1,91 ms (F_MIN x 14,69). Vence a de maior g_f se for >= 1,5x o de cada outra que contende; senão SEM ORDEM (vai ao coordenador com os números). Se nenhuma contende: NENHUMA vale sozinha e a decisão é combinar (H1+H3) ou parar.

Critério de sucesso e fracasso por etapa (limites numéricos congelados):
- Microbench (etapa 3): SUCESSO da frente = ganho medido por token >= 1,91 ms e dispersão das 9 repetições <= 5%; FRACASSO = < 0,95 ms (1,07x do passo, nem metade do piso); entre os dois = MARGINAL (não paga unidade sozinha, entra só se combinar com outra).
- Integração no motor (etapa 5): SUCESSO = decode sem sonda p2 e p4 >= 1,15x contra o controle da mesma janela e piso por prompt >= 1,05x (como G13), R1 <= 1,05 nos perfis, dispersão <= 10%; FRACASSO/REPROVA = qualquer ganho < 1,05x ou regressão do prefill abaixo de 0,95x (tok/s da fase prefill_resto, p2, p4, p3); a série H1/H2 exige IGUALDADE BIT A BIT do hash dos logits e dos ids nos 16 passos dos 4 prompts contra `ref` (reprova se qualquer hash difere); fusão só pode ser aceita nos limites D da G12/G13 (L2 <= 2,0e-6, abs <= 2,84e-5, ids iguais) SE o Breno autorizar explicitamente, porque o pedido é não mudar o resultado numérico.
- Como na G15: R1 (parede/desligado <= 1,05) e R2 (não atribuído <= 15%) valem para qualquer perfil de re-medida; contadores por token exatos (kernels, sobe, baixa, sync) provam que o caminho rodou, recalculados pelo analisador a partir de constantes; contagem divergente = SEM PROVA ("caminho não mostrou efeito"); chaves efetivas lidas e gravadas (nova `LASTRO_LANC`, ver seção 7) e todas as outras no padrão; uma execução por pasta; nada se repete após REPROVA/SEM PROVA sem aval.
- VRAM: teto nominal de 12 GiB mantido; grafo adiciona memória de exec (medir; reprova se o pico passar de 12,885 GB).

## 6. O mínimo para testar grafo CUDA no decode (o que o código impõe)

Existe `cuda-async/src/cuda_graph.rs` no pin 5759cb3 do cuda-rust (`CudaGraph::capture(stream, op)`, `launch()`, captura em modo relaxado, trava de execução, ponteiros fixados na captura, "para variar entrada, pré-aloque o buffer e faça memcpy antes de cada launch"). Restrições que o motor atual cria:
1. Sem alocação durante a captura: a unidade A já zerou `aloca` (0 por token) e os buffers do rascunho são fixos; é o pré-requisito principal e está cumprido (verificar `baixa()`/`baixa_varias` no caminho fixo: não verificado).
2. Sem sync dentro da captura: hoje cada lançamento espera. O grafo exige o caminho `async_on` (é o H1; por isso H1 vem antes do grafo e é pré-requisito dele).
3. Viagens ao host por camada (impedem um grafo do token inteiro): (a) baixa da saída do mixer + soma residual + sobe; (b) baixa de xn2; (c) baixa dos logits + `decide` (top-k, pesos, depende de dado); (d) `cache_pedir` (cópia de experts, sync, CPU); (e) baixa final x3 + soma. Segmentos possíveis sem mudar a numérica: S1 = norma + mixer inteiro (um por camada), S2 = norma + roteador, S3 = experts + shared + soma. Com a soma residual na GPU (H3e, add F32 bit-exato) S1 e S2 fundem: 2 segmentos por camada = 80 replays/token contra 972 lançamentos.
4. Dependência de dado do roteador: o grafo de S3 NÃO pode ter endereços de experts fixos; a boa notícia é que `gemv_q8_v2_grade` já lê endereços de uma TABELA no buffer fixo `scr.tab_d`, então S3 é capturável com a tabela atualizada por memcpy FORA do grafo antes de cada replay (a cópia já é enfileirada sem espera em `enfileira_em`).
5. Escalares que variam por token e ficariam presos na captura: os 8 pesos de `moe_acc_grade` (vêm do top-k de cada token) e, na atenção, o `pos` (offset do `memcpy_dtod_async` no KV, `lens`, tabela de rope). Soluções (a decidir): mover os pesos para um tensor de 8 floats no buffer fixo (mesma conta, mesma ordem) e atualizar os nós por `cuGraphExecKernelNodeSetParams`/`MemcpyNodeSetParams` (NÃO verificado se o cuda-rust expõe update de nós; só há "update ops" no `CudaGraph`). Primeira versão: camadas de atenção (10 de 40) ficam FORA do grafo, só encadeadas (H1); camadas GDN têm estado em lugar fixo e entram.
6. JIT/cubin e cache de módulos do cutile têm de estar quentes antes da captura (warm-up de um token completo); `perfil_g6` (eventos por lançamento) não é capturável: o perfil por componente só existe no caminho sem grafo; a medição do grafo é por `decode_s` sem sonda e por contadores.
7. `confere_finito` do host (saída do mixer, attn_residual, ffn_out, l_out) some se a soma e as viagens saírem: precisa de um sinalizador de finitude na GPU lido uma vez por token (para não perder a trava NaN/Inf que a unidade A mantém).
Mínimo para a PRIMEIRA medida de grafo (microbench, sem tocar o motor): capturar S3 de uma camada (experts 4 + shared 6 + `moe_soma` = 11 lançamentos) com pesos fixos como na G13 (PESOS) e tabela por memcpy fora do grafo; comparar B (espera por lançamento), A (encadeado), G (replay). Segundo: capturar S1 de uma camada GDN (norma + 5 + 5 + 4 cópias + gemv de saída, cerca de 16 nós). Atenção fica de fora.

## 7. Etapas ordenadas

| # | etapa | onde | custo |
|---|---|---|---|
| 0 | Inventário e congelamento: tabela de lançamentos/viagens por camada (seção 3 e 6) conferida por contagem em teste puro contra 972/182/253/40; critério da seção 5 com sha256 antes de dado; roteiro e analisador no padrão G15 (`janela-g16.sh`, `analisa-g16.py`, `CONGELADO.sha256`) | CPU local, sem GPU | pequeno |
| 1 | Pré-janela sem GPU: (a) microbench `tests/microbench_g16.rs` no padrão G13 com camada GDN e cauda MoE reais e modos B, A, G (grafo), mais alpha/beta F32 e gemv do shared isolados (preenche o buraco de medida); (b) testes puros: plano dos anéis, comparador bit a bit, compilação até IR e cubin `sm_120` dos kernels novos; (c) autoteste do analisador e mutantes no padrão das unidades anteriores | compilar e testes puros no Debian (ssh debian, `~/.cargo/bin`, carga com teto/TasksMax como na rodada de mutantes, `CARGO_TARGET_DIR` em `~/.cache`, nunca `/tmp`); local só leve | médio |
| 2 | JANELA 1 (a mínima, abaixo): microbench GPU decide H1, H2, H4 por medida | 5090, envelope `janela-gpu-strata.sh`, 10 a 15 min | uma janela |
| 3 | Análise sem GPU, regra de decisão da seção 5, relatório com proposta; volta ao coordenador | CPU | pequeno |
| 4 | Implementação da(s) frente(s) vencedora(s) atrás de chave nova, padrão DESLIGADO: `LASTRO_LANC=espera|encadeado|grafo` (nome a decidir; ref continua o comportamento atual), com revisão e mutantes no Debian | CPU/Debian | grande |
| 5 | JANELA 2: integração no motor, p2, p4, p3 contra controle da mesma janela, critério de integração da seção 5, igualdade bit a bit contra `ref`, perfil só do que o grafo permite | 5090 | uma janela |

Ordem entre as frentes: H1 antes de H2 (o grafo exige H1), H3 só depois da medida (cada fusão é um kernel novo a provar), H4 por último e só se a janela 1 deixar espaço de execução (seção 2).

## 8. O que roda só em CPU/Debian

Todo código novo, testes puros (contagens, planos, comparadores, compilação até IR/cubin quando houver `tileiras`), analisador e seus mutantes, autoteste do roteiro, transporte (`lanca-g16.sh` derivando a lista do `CONGELADO.sha256`). Cargo e suítes pesadas só no Debian, com `TasksMax`; `pkill -f` só com padrão entre colchetes; nenhum `rm -rf` com variável.

## 9. Primeira janela mínima (JANELA 1)

Uma janela única na 5090, um processo por estágio, ordem: (1) controle de ruído e do passo por lançamento: kernels isolados da G8 já medidos NÃO se repetem, só os que faltam (alpha/beta F32, norma, router F32 e porta, shared no meio do passo); (2) camada GDN real, 30 repetições, modos B, A, G; (3) cauda MoE real (11 lançamentos), modos B, A, G; (4) token sintético de 40 camadas (30 GDN + 10 atenção, atenção só em B e A) em B, A, G para produzir "ms por token" comparável com 14,69. 9 repetições por modo mais 1 descartada, mediana, mínimo, máximo, eventos de GPU em volta; teto de 15 minutos (estimativa 8 a 10), sem tocar nenhum arquivo do motor, GPU livre conferida e Strata religado pelo envelope. Entrega: us por segmento e por token para B, A, G, e o intervalo de L embutido em "kernel" (diferença B menos A), que dá o teto real de H1 e H2; execução pura dos três alvos contra pico, que dá o teto de H4. Nada disso decide produto: decide só a ordem das frentes.

## 10. Riscos

- Medida e causa: a G15 já avisa que L e C são intervalos; o microbench é cadeia de kernels sem a política do cache e sem top-k do host, então a economia medida nele é teto da integração, não previsão (a seção 5 trata o gate como teto e a integração decide).
- Grafo preso a escalares e ponteiros (seção 6, itens 4 e 5): se o cuda-rust não expõe update de nós, só a cauda S3 com pesos em buffer e as camadas GDN rendem; a atenção fica de fora.
- Viagens ao host dominam O (2,77 ms) e não somem com grafo: o ganho do grafo pode ficar limitado a L (1,15x a 1,39x no teto, prático 1,07x a 1,16x), colado em TETO_MIN.
- Fusão muda a ordem de soma/redução se não for cuidadosa: bit a bit é a trava; se falhar, a frente é descartada, não relaxada.
- Perda do perfil por componente com grafo e a trava de finitude (seção 6, itens 6 e 7).
- Janela cedida pelo Strata: só pelo envelope, só depois do aviso do coordenador, um estágio por processo.
- JIT frio e variação térmica entre modos: descarte de 1 repetição, ordem entrelaçada dos modos e dispersão <= 5% como critério de validade.

## 11a. Decisoes tomadas pelo exec em 19/11 (Breno: "pode commitar e seguir"; coordenador: seguir por conta propria)

1. Autorizada a janela 1 (so microbench) pelo janela-gpu-strata.sh, depois de plano congelado, revisao e mutantes no Debian.
2. Bit a bit igual ao ref em todas as frentes; fusao que mude a ordem de reducao fica fora desta unidade.
3. Escopo do grafo na 1a versao: camadas GDN e cauda MoE; atencao fora (so encadeada). Soma residual na GPU vira unidade propria.

## 11. Decisões que dependiam do coordenador/Breno (resolvidas em 11a)

1. Autorizar a JANELA 1 (microbench GPU, 10 a 15 min na 5090 pelo envelope) e escolher a data, antes da implementação de qualquer chave no motor.
2. Se o resultado numérico tem de ser bit a bit igual ao `ref` em TODAS as frentes (padrão deste plano para H1/H2) ou se fusões que mudam a ordem de redução podem ser aceitas nos limites D da G12/G13 sem ampliação.
3. Escopo do grafo na primeira versão: só camadas GDN e cauda MoE (atenção fora, 10 de 40 camadas), ou também mover pesos do top-k e `pos` para buffers/atualização de nós (mais código, mais risco); e se a soma residual na GPU (que tira viagens ao host) entra na mesma unidade ou vira unidade própria sobre a frente O.

## 12. O que não consegui verificar no código (lacunas)

- Se `cuda-core`/`cuda-async` do pin 5759cb3 expõe atualização de parâmetros de nós de kernel/memcpy num grafo instanciado (só vi `CudaGraph::capture`, `launch` e os "update ops"); e se a captura funciona com o `async_on` do cutile (o teste do repo é de `value(...)`, não de kernel cutile).
- Se o lançamento cutile (`.generics(...).async_on`) faz alguma chamada proibida em captura (consulta de atributo, carga de módulo) depois do warm-up.
- Os tempos do kernel F32 de alpha/beta, de norma, de roteador/porta e do `gdn_*`/`atn_*` isolados (não há microbench); a conta da seção 2 usa só G8 e G13.
- Se o caminho fixo de `baixa`/`baixa_varias` realmente não aloca (a contagem `aloca 0` da G15 sugere que sim, mas não li `rascunho_fixo.rs` linha a linha).
- Se o Debian tem `tileiras` e versão de CUDA para compilar até o cubin `sm_120` (a G15 compilou no computador da 5090 por `compila-g15.sh`); os testes puros rodam sem ele.
- Quanto do `cache_pedir` (40 por token, 0,03 ms no decode) permanece fora do caminho crítico quando o resto encadear (depende da ordem real de enfileiramento).
- Números por kernel do passo vêm de medida com sonda (R1 ~ 1,0, ok), mas as frações de L e C são intervalo; o plano usa o intervalo, não um ponto.

## 13. Estado da etapa 1 (pré-janela, 19/11, sem GPU)

Entregue: `CRITERIO.md` (seção 5 em regra executável, congelado por `CRITERIO-ANTES-DE-DADOS.sha256` e `CONGELADO.sha256`), `rust/moe-rt/tests/microbench_g16.rs` (camada GDN real, cauda MoE de 11 lançamentos, isolados, token sintético de 40 camadas; modos B, A e G), `analisa-g16.py` (autoteste, falha fechada), `janela-g16.sh`, `lanca-g16.sh`, `compila-g16.sh`, `test-janela-g16.sh`, `mutantes-g16.sh` e os dois `.env.exemplo`. Nenhum arquivo de `rust/moe-rt/src` mudou. O grafo usa `cuda_async::cuda_graph::{CudaGraph, Scope}` do pin 5759cb3 (captura por `Scope::record`, cópias cruas na mesma stream como nós de memcpy); se a captura falhar em tempo de execução o estágio imprime `GRAFO-INDISPONIVEL`, grava `grafo/disponivel = 0` no resumo e o analisador dá H2 = SEM PROVA sem derrubar B e A. Lacuna que continua aberta: o cuda-rust do pin não expõe atualização de parâmetros de nós de kernel (escalares e ponteiros ficam presos na captura). O Debian tem `tileiras` (CUDA 13.5) e o cubin `sm_120` dos kernels novos compila (`cubin ok: 4`). Falta a JANELA 1, que depende de autorização do Breno e do aviso ao coordenador.
