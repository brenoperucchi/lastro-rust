# B: plano da unidade da cópia de experts do cache (preparação sem GPU)

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. A G14 decidiu, no prefill, B (cópia de experts e cache): no p2, G1 = 17,86 ms de 36,50 ms por token (48,9%); no p3, 29,8 ms de 49,1 (60,7%). No decode G1 é 0,2% (cache quente). A unidade A (rascunho fixo) cortou o decode e deixou o padrão da chave `LASTRO_RASCUNHO` em `ref` por decisão pendente do Breno. Esta etapa NÃO usou GPU.

## 1. O fluxo de uma falta, do código e dos números (o que a G14 mede, de verdade)

`moe_gpu::com_lote` chama `CacheExperts::pedir(camada, experts, fase, geração)` (op `cache_pedir`, inclusiva) uma vez por camada e por token (40 por token). Para cada falta, `DispositivoCuda::copiar_para_device(slot, [gate, up, down])` passa as TRÊS fatias do expert, que no GGUF são três tensores 3D separados (não contíguos entre si), uma de cada vez por um anel pinned de 4 regiões (staging de 16 MiB, regiões de 4 MiB, `cuMemHostAlloc`): espera o evento da região (`cache_espera`), `memcpy` do mmap do GGUF para a região (`cache_memcpy`, uma thread só), `cuMemcpyHtoDAsync` + `cuEventRecord` (`cache_h2d`). No fim do `pedir` há um `cuStreamSynchronize` (`cache_sync`). Cada fatia tem 1.114.112 B (expert = 3.342.336 B), então são 3 operações de cada tipo por falta (G14: 9.750 cópias para 3.250 faltas no p2, estado estacionário).

Medida na G14 (prefill_resto, parede, soma de todas as camadas; `perfil-p*.fases.tsv` e `perfil-p*.lotes.tsv`):

| prompt | G1 (`cache_pedir`) | `cache_memcpy` (% de G1) | `cache_h2d` | `cache_espera` | `cache_sync` | bytes por operação | taxa do memcpy |
|---|---|---|---|---|---|---|---|
| p2 (52 tokens) | 928,1 ms | 814,7 ms (87,8%) | 16,8 ms | 2,8 ms | 89,6 ms | 1.114.112 | 12,88 GB/s |
| p4 (36 tokens) | 482,6 ms | 417,6 ms (86,5%) | 8,5 ms | 1,5 ms | 52,7 ms | 1.114.112 | 12,91 GB/s |
| p3 (2.216 tokens) | 65.991 ms | 59.798 ms (90,6%) | 1.209 ms | 207 ms | 4.523 ms | 1.114.112 | 12,78 GB/s |

Em `p2` e `p3` todas as faltas do prefill são bypass (a política `SemDespejoNoPrefill` não admite com o cache cheio): os bytes são copiados do mmap, usados e descartados, a cada token. O estado do cache é estacionário a partir do 2º pedido de cada prompt (G14: `cache_bytes_transferidos` idêntico nos pedidos 2 a 7; p2 10.862.592.000 B, p3 765.090.791.424 B), o que permite exigir igualdade exata de bytes e operações entre as duas vias.

Conclusão numérica: o gargalo de G1 é o `memcpy` da CPU, com UMA thread, a cerca de 12,8 GB/s, igual em três prompts (a taxa de uma thread copiando de páginas do mmap para memória pinned). A DMA (`h2d` + `sync`) soma 10% a 12% de G1 e a espera de região é desprezível. O enlace PCIe da placa aguenta bem mais que 12,8 GB/s, então a cópia de uma thread só é o limite, não o enlace.

## 2. Candidatos avaliados, com decisão

| candidato | decisão | justificativa (números e código) |
|---|---|---|
| Memória pinned para a origem das cópias (`cuMemHostAlloc` ou `cuMemHostRegister`) | NÃO nesta unidade | O staging do cache JÁ é pinned (`cuMemHostAlloc` em `DispositivoCuda::novo`); a premissa de "Vec paginável" do parecer 271 vale para as descidas e subidas do rascunho da unidade A, não para este caminho. Registrar o mmap do GGUF (cerca de 20 GB, `MAP_PRIVATE` somente leitura, páginas do cache de páginas do kernel) eliminaria o `memcpy`, mas: (a) fixa 20 GB de RAM do host (o computador da 5090 tem 94 GB, com 35 GB disponíveis e swap de 95 GB medidos em 17/11, fora da janela); (b) `cuMemHostRegister` de mapeamento de arquivo depende de suporte do driver e do sistema de arquivos e não tenho como provar sem GPU; (c) registrar e desregistrar por expert custa mais que os 270 us de cópia. Fica como candidato posterior, com decisão e medida próprias. |
| Agrupar as 3 fatias em menos `memcpy` ou menos `HtoD` | NÃO | As 3 fatias não são contíguas no mmap (tensores separados), então não há um `memcpy` único sem copiar a mais. As 3 `HtoD` somam 16,8 ms em 9.417 operações (1,8 us cada, 1,8% de G1 no p2): o ganho máximo é desprezível. |
| Remover o `cache_sync` do fim do `pedir` | NÃO | Custa 89,6 ms (9,7% de G1) no p2 e é o tempo da DMA da última região, real. O contrato do `pedir` (a cópia terminou quando volta) e o `liberar` dependem dele; cada kernel seguinte também espera a stream (`Lanc::Sync`), então tirar o sync só move a espera para o primeiro kernel, sem ganho. |
| Sobrepor a cópia de experts com cálculo (stream de cópia + evento) | NÃO | Os experts da camada L+1 só são conhecidos depois que a camada L termina e o roteador roda (dependência de dados); só a parte da própria camada poderia sobrepor com o cálculo dos experts da mesma camada, e `moe_gpu` precisa de todos os endereços antes de lançar a grade dos 8 experts. Exigiria reordenar o motor (unidade G4 inteira) e mudaria a ordem dos lançamentos. |
| Prefetch dos experts da próxima camada | NÃO | Especulação: copiaria bytes que talvez não sejam usados, o que viola "mesmos bytes copiados" desta unidade, e disputaria o anel de 4 regiões. |
| **`memcpy` paralelo em N fios (a chave `LASTRO_CACHE=paralelo`)** | **SIM** | Ataca a causa medida (87% a 91% de G1, uma thread a 12,8 GB/s). Mesmos pedaços, mesmos destinos, mesmo anel, mesmos `cuMemcpyHtoDAsync`: só a cópia do pedaço de 1,1 MB do mmap para a região é dividida em faixas entre 3 fios (a thread do motor e dois trabalhadores). Bit a bit igual ao `ref` por construção (a cópia termina inteira antes do `HtoD` do pedaço). Sem VRAM nova (os fios só tocam RAM do host), sem RAM pinned nova. |

## 3. Alterações concretas (todas atrás de `LASTRO_CACHE=paralelo`; padrão `ref`)

1. `src/cache_copia.rs` (novo): a chave `LASTRO_CACHE` = `ref` (padrão, também sem a variável) ou `paralelo`, exatamente em minúsculas, qualquer outro texto é erro (`le_chave`, `chave_do_texto`, `resolve` com um `compare_exchange`, `define_chave` para o harness); os fios por `LASTRO_CACHE_FIOS` (padrão 3, de 2 a 8, inteiro decimal sem sinal, senão erro); `faixa(n, fios, i)` (faixas contíguas, disjuntas, em ordem, cobrem `0..n`, início múltiplo de 64 B); `PoolCopia` (trabalhadores persistentes, espera ativa de 20.000 giros e depois `park_timeout`, uma cópia por vez, `Drop` junta as threads); pedaços abaixo de `LIMIAR_PARALELO` (256 KiB) vão por uma thread só; contadores de pedaços e bytes por chave e de pedaços divididos.
2. `src/cache_experts.rs`: `DispositivoCuda` ganha o campo `pool: Option<PoolCopia>` (criado na primeira cópia em `paralelo`; em `ref` nunca existe) e `copiar_para_device` lê a chave por chamada (inválida = erro, não `ref` em silêncio). Em `paralelo` o `memcpy` do pedaço vai para `PoolCopia::copia`; o resto do laço (região, evento, `HtoD`, contadores `copias` e `bytes_copiados`) é o mesmo.
3. `src/lib.rs`: `pub mod cache_copia;`.
4. `tests/cache_integra.rs`, `tests/cache_copia_gpu.rs`: harness e testes de GPU (seção 6).

## 4. Riscos

- Corretude: nenhuma conta numérica muda; o risco é a cópia terminar depois do `HtoD` (dado antigo lido pela GPU) ou duas faixas se sobreporem. Mitigação: `copia` só volta com o contador de pendentes em zero (Acquire/Release) e testes puros de cobertura exata e de não escrever fora do destino em todos os tamanhos e fios; C1 a C3 em 4 prompts e testes `#[ignore]` na GPU.
- Desempenho: a unidade ganha se o limite for a banda de uma thread; se for a banda de memória do host ou o mmap (páginas), os fios ganham pouco. A contagem por fase (G1 por token, memcpy, h2d, sync) separa "o mecanismo não agiu" de "agiu e não ganhou". A espera ativa dos trabalhadores consome CPU nos 2 núcleos durante o prefill (e durante o decode, em que quase não há faltas; o `park_timeout` os põe para dormir depois de cerca de 1 ms ocioso).
- Medida: o ganho do `memcpy` em 3 fios e a espera em giros (20.000 giros, `park_timeout` de 1 ms) não foram medidos; um NAO MELHORA pode vir da latência de acordar o pool e isso não refuta a ideia de copiar em paralelo.
- Interferência com a thread do motor e com a CPU do computador da 5090: o `ref` fica a 100% como antes; só o `paralelo` usa mais 2 núcleos.
- VRAM: +0 B (C4 verifica de qualquer forma). RAM pinned: +0 B.
- Estado do cache entre pedidos: o cache é estacionário a partir do 2º pedido de um prompt (G14); por isso o roteiro descarta os dois primeiros pedidos de cada prompt pequeno e exige igualdade exata de bytes e cópias só entre os medidos.

## 5. Meta mínima realista (congelada no CRITERIO.md, seção 3)

Se o `memcpy` ficar s vezes mais rápido (e a DMA acompanhar), G1 passa a G1 x (0,88/s + 0,12) (a fração de 88% é a do p2). Com s = 1,4 (muito abaixo dos 3 fios, mais ainda abaixo do que 25 GB/s do enlace permitiriam), G1 cai a 75% do `ref`. As metas são:
- G1 por token do prefill (contagem em modo parede, p2, p4 e p3): razão `paralelo/ref` <= 0,75 em CADA um (p2: 17,86 para <= 13,4 ms; p3: 29,8 para <= 22,4 ms).
- Prefill (tok/s do `prefill_resto`, razão `paralelo/ref`): >= 1,10 nos p2 e p4 agregados e >= 1,10 no p3. Consistência: G1 em 75% economiza 4,5 ms dos 36,5 (p2, 1,14x), 3,3 ms dos 32 (p4, 1,12x) e 7,5 ms dos 49,1 (p3, 1,18x); a meta de 1,10 fica abaixo desses valores, para que o SUCESSO não dependa do G1 chegar além do mínimo.
- Decode sem regressão: razão `ref/paralelo` dos ms por passo >= 0,95 (no decode G1 é 0,2%; o alvo é não piorar).
- Ambicioso (só relato, não decide): G1 <= 50% do `ref` e prefill >= 1,25x.
Constantes minhas e contestáveis até a janela; escolhidas antes de qualquer dado desta unidade.

## 6. Testes (sem GPU e `#[ignore]`)

- Biblioteca: 10 testes de `cache_copia` (chave, resolução única, fios, cobertura exata das faixas para 2 a 8 fios e 16 tamanhos, `faixa` fora dos fios é erro, cópia paralela igual à de uma thread sem escrever fora do destino, 400 cópias seguidas no mesmo pool, pool ocioso que dorme e acorda e `Drop` que junta as threads, fios fora do intervalo recusados, contadores).
- `tests/cache_copia_gpu.rs`: 1 teste puro (a fatia do Groot passa do limiar e cabe numa região) e 3 de GPU `#[ignore]` (expert de 3 fatias igual em `ref` e `paralelo` com as mesmas contagens; regiões pequenas e resto ímpar, pedaço pequeno não dividido; alternar as chaves 6 vezes no mesmo dispositivo).
- `tests/cache_integra.rs`: roteiro de 21 pedidos e 6 contagens; testes puros do roteiro, dos limites cruzados e da agregação; 1 teste de GPU `gpu_b_integra`.

## 7. O que não foi feito

NADA rodou em GPU. A janela falsa usa binários, `nvidia-smi` e `cargo` falsos. O ganho do `memcpy` em fios não foi medido em lugar nenhum: a estimativa vem só da taxa de uma thread (12,8 GB/s) e da fração de G1 da G14.
