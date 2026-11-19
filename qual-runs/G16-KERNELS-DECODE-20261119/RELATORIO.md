# G16 JANELA 1: relatório da etapa pré-janela (19/11, sem GPU)

Pasta: /home/brenoperucchi/Devs/lastro-rust/qual-runs/G16-KERNELS-DECODE-20261119/

## Entregue
- CRITERIO.md, PLANO.md (seção 13), CRITERIO-ANTES-DE-DADOS.sha256, CONGELADO.sha256 (109 caminhos relativos à raiz)
- analisa-g16.py (analisar, autoteste), janela-g16.sh, lanca-g16.sh (--so-preflight, --dry-run), compila-g16.sh
- test-janela-g16.sh, mutantes-g16.sh, g16.env.exemplo, g16-local.env.exemplo
- /home/brenoperucchi/Devs/lastro-rust/rust/moe-rt/tests/microbench_g16.rs (nenhum arquivo de rust/moe-rt/src mudou; G15 intacto)

## O que o microbench mede
Kernels reais do moe-rt em três modos: B (sync_on por kernel), A (async_on encadeado, uma espera no fim), G (CudaGraph::scope + Scope::record, replay). Estágios independentes: isolados (B, A), gdn (camada GDN S1: 11 kernels + 5 cópias), cauda (11 kernels + 1 cópia), token sintético de 40 camadas (970 kernels, 250 cópias). Saída bit a bit comparada com B.
Grafo: camadas GDN e cauda MoE (no token também o S2); atenção fica em B e A, fora do grafo. Em G o token tem 120 kernels e 100 cópias diretos e 110 replays. Se a captura falhar, o estágio registra GRAFO-INDISPONIVEL e o analisador dá H2 = SEM PROVA sem derrubar H1.

## Resultados (rodada final, após a revisão 288)
- Testes puros Rust (Debian): 14 anunciados, 10 passam; cubin sm_120 compila (`cubin ok: 4`).
- Autoteste do analisador: OK (206 verificações), com a função REAL escreve_validade como produtora.
- test-janela-g16.sh com compilação real no Debian: OK (143 verificações, 0 FALHA; log `~/g5/g16-tj2.log` no Debian).
- Mutantes (Debian, 4 em paralelo, TasksMax=300, vigia, timeout 4 h): **195 de 195 detectados em 33 min 15 s**; a contabilidade do script confere um veredito `ok` e um `.rc` por mutante, 0 FALHA. Histórico: 174 de 193 (19 escapes corrigidos), 191 de 191 (antes da revisão), 194 de 195 (um oráculo desatualizado, corrigido) e 195 de 195.
- Hashes finais: CRITERIO.md = CRITERIO-ANTES-DE-DADOS.sha256 = c78c3a8c182e02f064448fa3933b772b92e8288ce5d3bf59dca4d412b93b3b1b; sha256 do CONGELADO.sha256 = 17926f18de3d5ce8e66b51ea069857db8221f1b0cb88da5348bac6d0dea26abc (109 entradas conferidas no repositório e no Debian).
- **O CRITERIO.md foi alterado depois da revisão 288 e antes de qualquer dado** (nenhuma janela rodou); os hashes acima são os congelados novos.

## Revisão 288 (REQUEST_CHANGES): achados e o que mudou
| achado | o que mudou |
|---|---|
| P2-1 (rev-1 e rev-2): erro de replay de G na equivalência e nos contadores derrubava B e A | microbench_g16.rs: as 3 fases de G tratam falha de lançamento (espera, `grafo_falha_no_replay` com motivo, G sai do cenário, B e A seguem; rotação de ordem mantém os 3 modos). Analisador aceita a falta de igual_b_g e dos contadores de G só com `grafo_falha_no_replay`. Fixture `gi-replay-pre`, guarda de texto no test-janela e 3 mutantes novos. CRITERIO 4.7 limita a promessa a falha de lançamento (contexto CUDA pegajoso continua derrubando tudo). |
| P2 rev-1: linha de TSV com modo fora do conjunto do cenário escapava | analisador rejeita (antes de particionar) modo fora de b/a (isolados) ou b/a/g (demais); fixtures modo x com tempo positivo e com nan, e g em isolados; 2 mutantes com oráculo específico; CRITERIO 4.5. |
| P2-2 rev-2: H4 contradizia o PLANO | opção (b): H4 só relato; sem frente contendendo o veredito é sempre NENHUMA CONTENDE com o número de H4 anexado; CRITERIO 5 e 6.4 alinhados ao PLANO 5; fixtures e mutantes de H4 ajustados (experts 44, gdn_proj 50, shared 14 dá NENHUMA CONTENDE). |
| P3-1: "nós gravados" | CRITERIO 3 e 4.7 passam a dizer "chamadas de gravação contadas pelo harness". **Lacuna registrada:** o harness não lê nós do grafo (o pin não expõe o CUgraph), então nó extra criado pelo cutile não é detectado; a proteção funcional é igual_b_g. |
| P3-2: PLANO desatualizado e VRAM | PLANO: cabeçalho "etapas 0 e 1 executadas (13)" e seção 11 "resolvidas em 11a"; CRITERIO 9 registra que VRAM e memória de execução do grafo ficam para a etapa 5; `VRAM-VIOLACAO` removido do veredito_micro (e o mutante e o teste correspondentes). |
| P3-3: SEM ORDEM entre H1 e H2 | CRITERIO 6.2 registra que é esperado e significa "H1, depois decidir H2"; regra inalterada. |

## Lacunas do plano
- Update de parâmetros de nós de kernel: NÃO resolvida; o cuda-rust do pin 5759cb3 não expõe. Escalares e ponteiros ficam presos na captura (fora do escopo, CRITERIO seção 9).
- async_on dentro de captura: não provável sem GPU. O harness captura sob catch_unwind e as cópias dtod cruas entram como nós de memcpy; a prova é na janela.
- Tileiras e cubin sm_120 no Debian: resolvida (tileiras presente, cubin gerado).

## Riscos da janela 1
1. A captura do grafo e a compatibilidade de async_on em captura só se provam na GPU; o pior caso é GRAFO-INDISPONIVEL (H2 SEM PROVA).
2. O microbench nunca rodou numa GPU: erros de harness (VRAM, anel de pesos, tempos por estágio) só aparecem na janela; cada estágio tem teto próprio.
3. O resultado é teto da integração (sem viagens ao host, top-k nem política do cache).
4. Dispersão acima de 5% torna a frente SEM PROVA.
5. A janela depende de autorização do Breno e de aviso ao coordenador; uma execução por pasta de saída.

## Resultado da janela 1 (19/11 10:01, pasta resultado-20261119-100104)

Medida VALIDA nos 4 estagios (grafo disponivel: 10, 10 e 30 grafos capturados). Analise em analise-decide-20261119.txt (critério congelado, sem alteração após os dados).
- Token sintetico de 40 camadas: B 10,617 ms, A (encadeado sem espera) 5,600 ms, G (grafo) 5,685 ms; todas as saídas A e G iguais bit a bit ao ref.
- **H1: SUCESSO**, ganho 5,017 ms/token (dispersao 0,43%), muito acima do limite de 1,91 ms.
- **H2: NAO PAGA sobre H1** (margem -0,086 ms, limite 0,44 ms): grafo fica fora da primeira versao.
- H3 fora de escopo; H4 so relato (estimativa 2,005 ms, nao decide).
- Veredito: H1 vence. E teto de integracao do microbench (sem viagens ao host, top-k, politica do cache); o ganho real so se mede no motor.
- Proposta: etapa 4 = encadear sem espera (async_on) no decode do motor atras de chave, bit a bit igual ao ref; depois janela do motor com os criterios de motor do plano (>=1,15x em p2/p4, piso 1,05x por prompt, R1<=1,05, R2<=15%, prefill >=0,95x). Aguarda aval do coordenador antes de virar código.
