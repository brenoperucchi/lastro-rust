# G3a: simulador do cache de experts quantizados (14/11/2026)

Plano: `docs/PLANO-fase-modelo-maior-que-a-placa-20261114.md` (linha G3a/G3b da seção 2). Só CPU, nenhum peso alocado, sem GPU, sem Strata. Código: `rust/moe-rt/src/cache_sim.rs`; testes: `rust/moe-rt/tests/cache_sim.rs`; TSV desta pasta geradas pelo teste `traco_real_do_groot` (`--test-threads=1`, ordem estável, regeneradas duas vezes com sha256 idêntico).

Comando (pastas informadas explicitamente; `$DUMPS` é a pasta que contém `g1-p1`, `g1-p2`, `g1-p3` do G-1; `$SAIDA` é esta pasta; sem `LASTRO_G3A_SAIDA` o teste não grava nada no repositório):
`cd rust/moe-rt && G1_DUMP_P1=$DUMPS/g1-p1 G1_DUMP_P2=$DUMPS/g1-p2 G1_DUMP_P3=$DUMPS/g1-p3 LASTRO_G3A_SAIDA=$SAIDA LASTRO_EXIGE_MODELOS=1 CUDA_VISIBLE_DEVICES= cargo test --release --test cache_sim -- --test-threads=1`

## O que o simulador modela (e o que declara)

- **Entradas reais:** tamanhos do manifesto do Groot Q8_0 (`qual-runs/G1-REFERENCIA-20261114/manifesto-A-groot-q8.tsv`) e traço de roteamento `ffn_moe_topk-N` dos dumps p1, p2, p3 do G-1 (prefill + 4 passos de decode; 40 camadas; a camada 39 do prefill só tem o último token, tratado como as últimas posições).
- **Unidade de cache:** o expert inteiro de uma camada (gate+up+down): 3 × 1.114.112 = **3.342.336 bytes**, igual nas 40 camadas, portanto **uma classe de tamanho só** (5.120 itens, 17,11 GB = 15,94 GiB de experts). Cada fatia é 32.768 blocos Q8_0 de 34 bytes; 1.114.112 = 2^16 × 17, múltiplo de 65.536, então as fatias saem alinhadas dentro do tensor 3D. Os pools por classe estão implementados (`Particao::PorClasse`, testados à mão com classes de 10 e 30 bytes), mas aqui coincidem com o orçamento global (teste confere igualdade nos 3 traços).
- **Orçamento em bytes**; slots só diagnóstico (6 GiB = 1.927 slots de 5.120; 7,65 GiB = 2.459).
- **Regimes:** decode token a token (um lote por token e camada, 8 experts) e prefill em dois modos: `inteiro` (um lote por camada com a união dos experts de todos os tokens) e `chunk512` (ubatch de 512: um lote por chunk e camada). Os acessos de um lote são os experts distintos; hits+misses = acessos.
- **Em uso:** os itens do lote corrente nunca são despejados; falta que não cabe vira **bypass** (passa pelo staging, não fica).
- **Staging:** 256 MiB (parâmetro), só host; conta ondas por lote (no máximo 2 aqui: uma camada de prefill tem até 128 faltas = 428 MB). Não consome VRAM.
- **Políticas:** LRU; LFU (contagem desde a admissão); PROT-G1 (protege o que foi tocado nas últimas 2 gerações, entre os mais antigos sai o menos frequente, senão LRU); SEG (segmentada: itens tocados uma vez saem antes dos reutilizados); **SEM-DESPEJO-PREFILL** (na fase Prefill só admite com espaço livre, senão bypass e nada é despejado; no decode, LRU); **MIN** (Belady com bypass, admissão na ordem do uso mais próximo, desempate lexicográfico pelos usos seguintes). MIN é verificado contra programação dinâmica exaustiva em 60 traços pequenos aleatórios × 3 capacidades (igualdade, não só desigualdade) e é **exato para tamanhos uniformes** (o caso do Groot); com tamanhos mistos seria só heurística de referência.
- Um bug real apareceu e foi corrigido no desenvolvimento: o MIN ingênuo (ordem do lote fixa, desempate só pelo próximo uso) dava 12 faltas contra 11 do ótimo exaustivo num lote com dois itens disputando um slot; a ordem de admissão e o desempate fazem parte do ótimo.

### Residente em VRAM (cálculo sobre o inventário, NÃO medida)

Parâmetros declarados: placa de 12 GiB (12.884.901.888 bytes), reserva de **1,5 GiB** para contexto CUDA, ativações e workspace do cuBLAS (chute declarado), **área de pouso do bypass na VRAM de 256 MiB** (igual ao staging; o item não admitido ainda precisa estar na GPU para o kernel usá-lo, e o termo é conservador: se o bypass rodar na CPU, ele some e a sobra volta a 7,905 GiB), contexto de 4.096 tokens, KV em F16, embedding na GPU (variante sem).

| item | GiB |
|---|---|
| denso das 40 camadas (atenção, GDN, normas, roteador F32, shared expert) em Q8_0/F32 | 1,449 |
| `output.weight` + `output_norm` | 0,503 |
| `token_embd` (na GPU, por pedido; pode ficar na CPU) | 0,503 |
| KV F16 nas 10 camadas de atenção: 4.096 × (512+512) × 2 B por camada | 0,078 |
| estado GDN 128×128×32 F32 + conv 3×8192 F32, nas 30 camadas lineares (formas lidas dos dumps) | 0,061 |
| reserva declarada | 1,500 |
| área de pouso do bypass/falta em voo na VRAM (= staging, 256 MiB, declarada) | 0,250 |
| **residente total** | **4,345** |
| **sobra para o cache** (12 − 4,345) | **7,655** (8,159 sem o embedding na GPU) |

A camada MTP (blk.40, 0,438 GiB) é ignorada. Consequência direta: **orçamentos de 8 (só sem embedding na GPU: 8,159), 9 e 10 GiB não cabem numa placa de 12 GiB**; as linhas existem como referência para placas maiores. O cabível é até ~7,65 GiB de cache, ou seja ~48% dos experts em slots.

## Conjuntos de trabalho (o fato mais importante do traço)

| traço | tokens prefill | experts distintos (de 5.120) | bytes compulsórios |
|---|---|---|---|
| p1 | 5 | 1.578 (31%) | 5,27 GB |
| p2 | 53 | 3.185 (62%) | 10,65 GB |
| p3 | 2.217 | 4.921 (96%) | 16,45 GB |

O prefill longo toca praticamente o modelo inteiro. Sobreposição de experts entre tokens consecutivos no decode (média das 40 camadas, de 8): p1 43%, p2 47%, p3 25% (`sobreposicao-decode.tsv`). A localidade token a token é fraca.

## Resultados, p3 (traço principal), orçamento em GiB

Taxa de acerto em % / bytes por token em MB (RAM para GPU). `*` = não cabe em 12 GiB. Tabelas completas em `resumo.tsv` (3 traços × 2 regimes × 6 políticas × 10 orçamentos × 3 fases).

**Decode (4 tokens, cache aquecido pelo prefill), regime chunk512:**

| política | 1 | 2 | 4 | 6 | 8* | 9* | 10* | 12* | 16* |
|---|---|---|---|---|---|---|---|---|---|
| LRU, PROT-G1 | 21,3 / 841 | 37,0 / 674 | 46,9 / 568 | 58,4 / 445 | 69,1 / 330 | 75,1 / 267 | 81,4 / 199 | 93,0 / 75 | 98,7 / 14 |
| LFU, SEG | 16,4 / 894 | 37,0 / 674 | 46,9 / 568 | 58,4 / 445 | 69,1 / 330 | 75,1 / 267 | 81,4 / 199 | 93,0 / 75 | 98,7 / 14 |
| MIN (oráculo) | 59,8 / 430 | 84,9 / 161 | 96,7 / 35 | 96,7 / 35 | 96,7 / 35 | 96,7 / 35 | 96,7 / 35 | 96,7 / 35 | 98,7 / 14 |

Sem cache (0 GiB) cada token de decode transfere 1.069.547.520 bytes (8 experts × 40 camadas × 3,34 MB). Regime `inteiro` no decode: LRU 21,3 / 841 (1), 45,1 / 587 (4), 54,2 / 490 (6), 63,0 / 395 (8*), 98,7 / 14 (16*); o prefill diferente deixa outro conteúdo no cache.

**Bytes totais transferidos no p3 (prefill + 4 passos), GB:**

| regime / política | 0 | 1 | 2 | 4 | 6 | 8* | 10* | 12* | 16* |
|---|---|---|---|---|---|---|---|---|---|
| inteiro, LRU | 20,7 | 19,8 | 19,1 | 18,7 | 18,3 | 18,0 | 17,6 | 17,2 | 16,4 |
| inteiro, SEM-DESPEJO-PREFILL | 20,7 | 19,7 | 19,0 | 18,6 | 18,1 | 17,8 | 17,4 | 17,1 | 16,4 |
| inteiro, MIN | 20,7 | 18,1 | 17,0 | 16,4 | 16,4 | 16,4 | 16,4 | 16,4 | 16,4 |
| chunk512, LRU | 79,1 | 78,2 | 77,5 | 77,1 | 76,6 | 76,1 | 75,6 | 75,1 | 16,4 |
| chunk512, SEM-DESPEJO-PREFILL | 79,1 | 73,9 | 69,0 | 60,7 | 52,3 | 44,0 | 35,7 | 27,4 | 16,4 |
| chunk512, MIN | 79,1 | 72,2 | 66,9 | 57,8 | 49,2 | 40,6 | 32,0 | 23,4 | 16,4 |

**Prefill:** taxa de acerto do LRU, LFU, PROT e SEG no prefill é **0,0% em todo orçamento abaixo do modelo inteiro**: cada passada por 40 camadas é uma varredura cíclica maior que o cache, o pior caso do LRU (cada item sai antes de voltar). Em `inteiro` não há reutilização nenhuma dentro do prefill (cada camada é visitada uma vez), qualquer política dá 7,4 MB/token (16,4 GB para 2.217 tokens). Em `chunk512` cada chunk recarrega o modelo todo: 33,7 MB/token (74,8 GB), e só quem não despeja durante a varredura ganha. Acerto no prefill do p3 em chunk512 (orçamentos 1, 2, 4, 6, 8*, 10*, 12* GiB): SEM-DESPEJO-PREFILL 5,7 / 11,2 / 21,7 / 32,2 / 42,8 / 53,4 / 64,0%; MIN 5,7 / 11,5 / 23,0 / 34,4 / 45,9 / 57,4 / 68,9%; LRU, LFU, PROT e SEG 0%. Em `inteiro` ninguém acerta no prefill.

**SEM-DESPEJO-PREFILL contra LRU e MIN (p3, chunk512, bytes totais, GB):** 1 GiB 73,9 / 78,2 / 72,2; 2 GiB 69,0 / 77,5 / 66,9; 4 GiB 60,7 / 77,1 / 57,8; 6 GiB 52,3 / 76,6 / 49,2; 8 GiB* 44,0 / 76,1 / 40,6 (ordem: nova política / LRU / MIN). Fração do ganho do MIN sobre o LRU que a nova política captura: 72% (1 GiB), 80% (2), 85% (4), 89% (6), 90% (8). Em 6 GiB: 52,3 GB totais contra 76,6 do LRU e 49,2 do MIN. Em `inteiro` ela quase não muda nada (18,1 GB contra 18,3 do LRU e 16,4 do MIN). No decode dos 3 traços ela fica perto do LRU (nos orçamentos que cabem em 12 GiB, de 0,8 ponto abaixo (p2, 6 GiB) a 6,1 pontos acima (p1, 2 GiB) do LRU; nos orçamentos maiores chega a 4,8 abaixo (p3 `chunk512`, 12 GiB*); ponto de referência: p3 `chunk512` com 6 GiB, 61,2% contra 58,4%). Teste de limite inferior (faltas >= MIN) e de conservação passam para ela nos 3 traços, 2 regimes e todos os orçamentos.

**p1 e p2 (contexto curto), decode, LRU:** p1 62,3% / 403 MB/token em 4 GiB, 64,6% / 379 em 6 GiB (teto do oráculo e do cache grande 64,6%: o resto é compulsório dos 4 passos); p2 58,8% / 440 em 4 GiB, 68,8% / 334 em 6 GiB. Prefill de p1: 752 MB/token (3,76 GB para 5 tokens); p2: 187 MB/token (9,9 GB para 53 tokens).

**Despejo por camada (LRU, p3, chunk512, 6 GiB, decode):** camadas 0 e 1: 21,9%; camada 20: 37,5%; camada 38: 90,6%; camada 39: 46,9%. As camadas altas acertam porque o prefill acabou nelas (recência da varredura), não por localidade medida (`por-camada.tsv`, 4 e 6 GiB).

**Distribuição por classe (`classes.tsv`):** classe 0, 5.120 itens de 3.342.336 bytes; pico de residência = orçamento (ex.: 6 GiB: 6.440.681.472 bytes = 1.927 slots).

## Banda de PCIe (25 GB/s úteis é parâmetro, não fato)

Os números de decode desta tabela valem para os 4 primeiros passos depois do prefill (acerto por passo no LRU com 6 GiB, p3 chunk512: 42,5%, 51,3%, 70,0% e 69,7%; em `inteiro`, 34,7% a 68,1%); o regime estável não foi medido e precisa do traço de decode longo. A banda de ~4,5 GB/s para 10 tok/s não é uma necessidade estável, é o valor desses 4 passos.

Teto de decode imposto só pelo PCIe = 25 GB/s ÷ bytes/token (ignora compute, cópia mmap→pinned, faltas de página e o custo de lançar as cópias):

| cache (LRU, p3, chunk512, média dos 4 primeiros passos de decode) | bytes/token | teto tok/s a 25 GB/s | banda para 10 tok/s | para 25 tok/s |
|---|---|---|---|---|
| 0 | 1.070 MB | 23 | 10,7 GB/s | 26,7 GB/s |
| 1 GiB | 841 MB | 30 | 8,4 | 21,0 |
| 4 GiB | 568 MB | 44 | 5,7 | 14,2 |
| 6 GiB | 445 MB | 56 | 4,5 | 11,1 |

Prefill (só transferência a 25 GB/s): p3 `inteiro` 16,4 GB = 0,66 s (~3,4 mil tok/s de teto); p3 `chunk512` LRU 74,8 GB = 3,0 s (~740 tok/s); p1 3,76 GB = 0,15 s para 5 tokens; p2 9,9 GB = 0,40 s para 53 tokens. Referência para comparação: o llama.cpp em CPU decodificou a ~9,7 tok/s (G-1).

## Conclusões (com a força que os dados permitem)

1. **O traço cabe em 12 GiB só pela metade:** o residente calculado é 4,35 GiB (com a área de pouso de 256 MiB) e sobram ~7,65 GiB, ~48% dos experts. Tudo acima disso é só referência de placa maior.
2. **Prefill:** em `inteiro` o cache não ajuda (cada expert é usado uma vez por camada: 16,4 GB compulsórios, 0% de acerto em qualquer política). Em `chunk512` (o modelo todo é recarregado a cada chunk, 74,8 GB no LRU) as políticas vulneráveis a varredura (LRU, LFU, PROT, SEG) também não ajudam, mas o ganho possível é grande: o MIN atinge 34,4% de acerto no prefill e 49,2 GB totais com 6 GiB, e a política SEM-DESPEJO-PREFILL chega a 32,2% e 52,3 GB (89% do ganho do MIN sobre o LRU; 85% com 4 GiB). Isto pesa na decisão de regime do prefill do G3b/G4 (lote grande por camada, chunks com cache sem despejo na varredura, ou experts frios do prefill na CPU).
3. **Decode, só nos 4 primeiros passos depois do prefill** (acerto por passo 42% a 70% no LRU 6 GiB; o regime estável não foi medido, precisa do traço de decode longo): 6 GiB corta ~58% das faltas (1.070 → 445 MB/token médios) e a banda média desses passos para 10 tok/s é ~4,5 GB/s. Não é necessidade estável nem medida.
4. **LRU, LFU, PROT-G1 e SEG são indistinguíveis neste traço no decode** (LFU/SEG só pioram um pouco em 1 GiB; PROT-G1 = LRU), por falta de decode longo; não conclua que a política não importa. A diferença que aparece é a do prefill (SEM-DESPEJO-PREFILL).
5. **MIN em decode não é um limite informativo aqui:** com só 4 tokens futuros ele sabe exatamente o que manter (96,7% já em 4 GiB, 35 MB/token). O limite útil é o do prefill, onde fica dito na conclusão 2.
6. Hits+misses=acessos e bytes transferidos = bytes das faltas valem nos testes de conservação (recomputados a partir dos eventos, com replay do conjunto residente nunca acima do orçamento e nunca despejando item em uso).

## Ressalvas honestas

- **Decode real curto:** só 4 passos (4 tokens) por prompt, 1.280 acessos de decode no p3. Taxas de decode têm incerteza grande e carregam o efeito da recência do prefill. Não existe traço de decode longo.
- **p1 e p2 têm contexto curto (5 e 53 tokens)** e conjuntos de trabalho menores; só o p3 (2.217 tokens) é o traço principal, e é um único prompt.
- **O residente é cálculo sobre o inventário, não medida**; a reserva de 1,5 GiB e a área de pouso de 256 MiB (termo conservador do bypass na VRAM) são declaradas, não medidas; o KV F16 de 4.096 tokens e o embedding na GPU são escolhas declaradas. Nenhuma medida de VRAM.
- **Nenhuma medida de PCIe** (25 GB/s é parâmetro), nem de cópia mmap→pinned, faltas de página, latência de lançamento de cópia; o staging não é modelado em tempo.
- O traço vem do llama.cpp em CPU com a referência do G-1; o roteamento do nosso motor pode divergir em quase-empates (plano, seção 3 item 6).
- Os lotes de prefill assumem que o motor processa uma camada por vez sobre todos os tokens do chunk (união de experts); outro ordenamento (por token) mudaria o prefill. `ubatch` 512 é o padrão do llama.cpp, não escolha do nosso motor.
- LFU zera contagem ao despejar; PROT-G1 e SEG são desenhos meus, não a política final do G3b.
- O MIN é exato só com tamanhos uniformes (verdade aqui); uma classe só significa que o suporte a pools por classe fica testado só com catálogos sintéticos, não com tamanhos reais mistos (o B tem tipos mistos).

## Decode longo: como gerar (NÃO gerado agora)

Barato: o `g1-dump` (compilado fora da árvore do llama.cpp) já tem o modo reduzido do p3; basta restringi-lo a `ffn_moe_topk` e rodar N = 256 a 512 passos de decode greedy depois do prefill do p3 em CPU (~10 tok/s no llama.cpp ⇒ cerca de 1 minuto, mais o prefill de ~2,2 mil tokens). Cada passo grava 40 arquivos de 8 ids; o simulador já lê `s<passo>-ffn_moe_topk-<camada>` para qualquer número de passos (o teste de traço real hoje exige exatamente 5 passos e precisa ser afrouxado). Com ele, medir taxa de acerto em regime de decode estável, onde as políticas se separam e o MIN fica informativo.

## O que ficou sem fazer

- Traço de decode longo e comparação das políticas com ele.
- Medida de PCIe, VRAM e do custo de staging (G3b/janela).
- Tamanhos mistos reais (modelo B), e política final para o G3b.
- Revisão nível 2 e commit (fora do escopo desta entrega).

Arquivos desta pasta: `resumo.tsv` (todas as combinações), `por-camada.tsv` (4 e 6 GiB), `classes.tsv`, `bytes-por-passo.tsv`, `sobreposicao-decode.tsv`, `compulsorios.tsv`, `vram.tsv`.
