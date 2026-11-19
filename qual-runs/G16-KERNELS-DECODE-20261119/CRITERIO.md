# G16, JANELA 1: critério congelado (microbench de lançamento, encadeamento e grafo CUDA)

Este arquivo é a seção 5 do PLANO.md em forma de regra executável, com os números fechados. Vale só depois de congelado por sha256 (CRITERIO-ANTES-DE-DADOS.sha256 e CONGELADO.sha256) ANTES de qualquer dado; o analisador `analisa-g16.py` recalcula tudo a partir das constantes DESTE arquivo (nunca do que o roteiro ou o microbench declaram). Uma execução por pasta de saída; nada se repete depois de REPROVA ou SEM PROVA sem aval do Breno.

## 1. Escopo (decisões de 19/11 registradas)

1. Saída bit a bit igual ao `ref` (modo B) em toda frente. Fusão que mude a ordem de redução ou de soma está FORA da unidade (H3 não é medida aqui).
2. O grafo da primeira versão cobre as camadas GDN (segmento S1) e a cauda MoE (S3; no token, também o S2). A atenção fica só em B e A, nunca no grafo.
3. A soma residual na GPU é unidade própria: o token sintético NÃO a tem (970 kernels em vez de 972; a norma final e a cabeça de saída também ficam fora).
4. A janela 1 é SÓ microbench: não toca o motor (`rust/moe-rt/src` não muda). O resultado é TETO da integração (sem as viagens ao host, sem top-k, sem a política do cache).

## 2. O que se mede

Binário `microbench_g16` (rust/moe-rt/tests/microbench_g16.rs), um processo por estágio, na RTX 5090, com os pesos reais do Groot (camada 0 = GDN e MoE, camada 3 = atenção) replicados em conjuntos para leitura fria (anel de pesos maior que 4 vezes a L2).

Modos: B = espera por lançamento (um `sync_on` por kernel, como o motor); A = encadeado (`async_on`, uma espera no fim); G = grafo CUDA (captura por `CudaGraph::scope` + `Scope::record`, replay por `GraphLaunch`).

| estágio | cenários | modos | unidades por repetição |
|---|---|---|---|
| isolados | alfabeta (2 lançamentos), norma (1), roteador (1), porta (1), shared (6), experts (4), gdn_proj (5) | B, A | 64 |
| gdn | camada GDN real S1 (11 kernels + 5 cópias) | B, A, G | 30 |
| cauda | cauda MoE (11 kernels + 1 cópia da tabela) | B, A, G | 40 |
| token | 30 camadas GDN + 10 de atenção (atenção só em B e A) | B, A, G | 16 tokens |

Por repetição o microbench mede o tempo de parede de N unidades (mais um intervalo de eventos CUDA nos modos A e G). 9 repetições medidas mais 1 descartada (rodada 0) por modo e cenário; a ordem dos modos é ENTRELAÇADA por rotação a cada rodada. Saída: `<prefixo>.tsv` e `<prefixo>.resumo.tsv` (arquivos NOVOS). A equivalência bit a bit é observada em UMA unidade a partir de estado zerado em cada modo e comparada com B (`igual_b_a`, `igual_b_g`).

## 3. Constantes (o analisador as repete e o autoteste as sabota)

| constante | valor | origem |
|---|---|---|
| PASSO_REF_MS | 14,69 | G15, decode p2 sem sonda |
| F_MIN | 0,1304 (G_MIN = F_MIN x PASSO_REF_MS = 1,91 ms) | G15 (TETO_MIN 1,15) |
| G_FRACASSO | 0,95 ms | plano seção 5 (1,07x do passo) |
| MARGEM | 1,5 | G15 |
| DISP (dispersão máxima) | 0,05 | G13 e plano |
| H2_MARGINAL_MIN | 0,44 ms (3% do passo) | plano |
| REALIZAVEL (só H4) | 0,5 | G15 |
| REPS, DESCARTE | 9, 1 | G13 |
| CAMADAS, GDN, ATENÇÃO | 40, 30, 10 | Groot |
| N_UNID | 64 isolados, 30 gdn, 40 cauda, 16 token | microbench |
| GPU | nome com "RTX 5090", 170 SMs | G15 |

Dispersão = desvio padrão amostral dividido pela média das 9 repetições medidas (us por unidade). Mediana de 9 valores. Nenhum outlier é descartado.

Contadores por unidade (lançados de fato pelo harness; o analisador recalcula a partir das constantes de forma, não do que o resumo diz esperar):

| cenário | kernels B e A | cópias B e A | G: kernels diretos | G: cópias diretas | G: replays |
|---|---|---|---|---|---|
| alfabeta | 2 | 0 | n/a | n/a | n/a |
| norma, roteador, porta | 1 | 0 | n/a | n/a | n/a |
| shared | 6 | 0 | n/a | n/a | n/a |
| experts | 4 | 1 | n/a | n/a | n/a |
| gdn_proj | 5 | 0 | n/a | n/a | n/a |
| gdn | 11 | 5 | 0 | 0 | 1 |
| cauda | 11 | 1 | 0 | 1 | 1 |
| token | 970 | 250 | 120 | 100 | 110 |

Kernels do token: 30 x (11 + 2 + 11) + 10 x (12 + 2 + 11) = 970. Cópias: 30 x (5 + 1) + 10 x (6 + 1) = 250. Em G: 10 camadas de atenção x 12 kernels = 120 diretos; 40 tabelas + 10 x 6 cópias da atenção = 100 cópias diretas; 3 replays por camada GDN e 2 por camada de atenção = 110. Chamadas de gravação contadas pelo harness por grafo (primeiro grafo de cada segmento): S1 = 11 kernels e 5 cópias; S2 = 2 kernels; S3 = 11 kernels. São contagens do próprio harness, não nós lidos do grafo (o pin não expõe o `CUgraph`): não detectam nó extra criado pelo cutile; a proteção funcional é `igual_b_g`.

## 4. Validade (qualquer falha = SEM PROVA do conjunto, nunca decisão)

Para CADA estágio (isolados, gdn, cauda, token):

1. `validade-g16.txt` da janela: `estado=VALIDA`, `rc=0`, `veredito_<estágio>=VALIDO`, e os sha256 do `.tsv` e do `.resumo.tsv` batem com os arquivos lidos.
2. Resumo: `_placa nome` contém "RTX 5090" e `sms` = 170; `reps` = 9, `descarte` = 1, `estagio` = o estágio; `_geral estagio_concluido` = 1; `_plano conjuntos_de_pesos` entre 8 e 16; nenhuma chave repetida.
3. Por cenário e modo existente: n_unid conforme a seção 3; `<modo>_reps_medidas` = 9; as 10 linhas do TSV (rep 0 a 9) com `descartado` = 1 só na rep 0; `us_unid` = `tempo_ms` x 1000 / n_unid (tolerância 0,1%); `ordem` = a rotação declarada (`modos[(ordem + rep) mod n]`); medianas e dispersões do resumo iguais às recomputadas do TSV (tolerância 0,1%); tempos finitos e positivos.
4. Contadores da seção 3 iguais, em B, A e G, aos esperados.
5. Modos: toda linha do TSV cujo modo não pertença ao conjunto do cenário (isolados: b, a; gdn, cauda e token: b, a, g) é SEM PROVA antes de qualquer outra conta, mesmo com tempos válidos. Isolados só B e A; gdn, cauda e token sempre B e A, e G se o grafo estiver disponível.
6. Equivalência: `igual_b_a` = 1 em gdn, cauda e token e `igual_b_g` = 1 onde o modo G existe. Diferença = REPROVA da frente correspondente (a saída não é igual ao ref); isolados também precisam de `igual_b_a` = 1 (só relato, mas diferença invalida o conjunto: SEM PROVA).
7. Grafo: `grafo disponivel` é 0 ou 1 em cada estágio com cenário de grafo. Se 0 em qualquer um deles, ou se houver `grafo_falha_no_replay`, o resultado é explícito: "grafo-indisponivel" e H2 = SEM PROVA, sem derrubar B e A. A promessa vale para FALHA DE LANÇAMENTO do replay (erro devolvido por `launch`), em qualquer fase (equivalência, contadores ou repetições): o harness espera a stream, grava `grafo_falha_no_replay` com o motivo, tira G do cenário e segue com B e A; só nesse caso o analisador aceita a falta de `igual_b_g` e dos contadores de G. Um contexto CUDA pegajoso (erro que inutiliza a stream) continua derrubando o estágio inteiro. Se 1, as chamadas de gravação contadas pelo harness e o número de grafos (um por conjunto de pesos por segmento) precisam bater com a seção 3.

## 5. Ganhos por frente (ms por token, no cenário token, medianas, B menos o modo da frente)

- T_B, T_A, T_G = mediana de us por token do cenário token dividida por 1000.
- H1 (encadear sem espera): g_H1 = T_B - T_A.
- H2 (grafo): g_H2 = T_B - T_G, e só vale se a margem sobre H1 passar de H2_MARGINAL_MIN: T_A - T_G > 0,44 ms. Sem essa margem H2 é "NAO PAGA SOBRE H1" (não contende).
- H4 (execução pura dos kernels pesados): estimativa, NÃO medida: REALIZAVEL x (40 x experts_A + 30 x gdn_proj_A + 40 x shared_A) / 1000, com as medianas de us por unidade do modo A dos isolados. H4 é SÓ RELATO: nunca decide nada; aparece anexado quando nenhuma frente contende (seção 6, item 4).
- H3 (fusão): FORA da unidade, fica registrada como "fora do escopo".
- Dispersão da frente: o maior valor entre as dispersões dos dois modos da conta (H1: B e A; H2: B, A e G). Frente com dispersão > 0,05 é SEM PROVA (não contende).
- Classificação (frentes H1 e H2): SUCESSO = g >= 1,91 ms e dispersão <= 0,05; FRACASSO = g < 0,95 ms; MARGINAL = entre os dois.
- Também são relatados (sem entrar na decisão): ganhos por camada em gdn e cauda convertidos em ms por token (x30 e x40), a razão T_B / (14,69), e a leitura de cada cenário isolado.

## 6. Regra de decisão entre frentes

1. Contendem as frentes H1 e H2 válidas com SUCESSO (g >= 1,91 ms).
2. Vence a de maior g se for >= 1,5 x o g de CADA outra que contende; senão SEM ORDEM (vai ao coordenador com os números). Como g_H2 já inclui g_H1 (o grafo exige o encadeamento), SEM ORDEM entre H1 e H2 é esperado em parte dos casos e quer dizer "fazer H1 e depois decidir H2"; a regra não muda.
3. Se só uma contende, ela vence.
4. Se nenhuma contende: o veredito é sempre "NENHUMA CONTENDE: combinar H1+H3 ou parar", com o número de H4 anexado só como relato (alinhado ao PLANO seção 5: REALIZAVEL é só relato; H4 nunca vira veredito).
5. Frente com saída diferente do ref é REPROVA e sai da decisão; H2 sem grafo é SEM PROVA e sai da decisão sem derrubar H1.
6. Se H1 for SEM PROVA ou REPROVA (B e A são a base de tudo), o veredito é SEM PROVA; não há decisão.

## 7. Fail-closed

O analisador roda sob uma única guarda: qualquer exceção, arquivo faltando, formato fora do esperado ou conjunto de chaves da validade diferente do exato (15 chaves, seção 8) vira "SEM PROVA" com o motivo, nunca uma decisão e nunca um número. O autoteste do analisador (e os mutantes de `mutantes-g16.sh`) provam que cada verificação acima é necessária.

## 8. Formato da validade (`validade-g16.txt`, escrita pelo EXIT da janela)

Primeira linha `G16-VALIDADE v1`; depois, uma chave por linha, `chave=valor`, nesta ordem: `estado`, `rc`, `chaves_ambiente`, `veredito_isolados`, `veredito_gdn`, `veredito_cauda`, `veredito_token`, e para cada estágio (isolados, gdn, cauda, token) `<estágio>_tsv_sha256` e `<estágio>_resumo_sha256`; termina em `FIM-VALIDADE`. `chaves_ambiente` vale `limpo` (nenhuma das variáveis LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_CACHE, LASTRO_CACHE_FIOS, LASTRO_LANC estava definida para o teste). O analisador compara exatamente esse conjunto.

## 9. Fora desta unidade

VRAM e memória de execução do grafo (a regra de pico do PLANO seção 5) NÃO são medidas na janela 1 (a sonda só lista processos): ficam para a etapa 5. Qualquer mudança no motor (`LASTRO_LANC`), soma residual na GPU, fusões (H3), atualização de parâmetros de nós de grafo (o cuda-rust do pin não expõe; escalares e ponteiros ficam presos na captura), grafo da atenção. A decisão é do coordenador e do Breno.
