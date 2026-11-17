# B: critério da cópia de experts do cache (memcpy paralelo), escrito e com hash registrado ANTES de qualquer dado

Isto é uma MEDIDA com regra fixa, não uma aprovação de produto nem a troca do padrão da chave. Mede, no modelo completo (Groot-19B-A3B Q8_0, mesmo carregamento, mesmo orçamento de 12 GiB e mesmo cache de experts da G4e a G14), o motor com a chave `LASTRO_CACHE` = `ref` (o caminho atual: o `memcpy` do mmap do GGUF para a região pinned feito por uma thread) contra `paralelo` (o mesmo `memcpy` dividido em faixas entre 3 fios). O ponto de partida é a G14 (prefill dominado por G1, a cópia de experts e cache; decode já fora de questão); o PLANO.md tem o fluxo da falta, os candidatos descartados e a justificativa da meta. A placa é identificada por variável lida de arquivo local fora do git (`b.env.exemplo`, `b-local.env.exemplo`); nada aqui contém nome de máquina, IP ou UUID.

## 1. O que muda no código (e o que NÃO muda)

- `src/cache_copia.rs` (novo): a chave `LASTRO_CACHE` = `ref` (padrão, também sem a variável) ou `paralelo`; os fios `LASTRO_CACHE_FIOS` (padrão 3, 2 a 8); a divisão em faixas (`faixa`), o pool de threads (`PoolCopia`) e os contadores de pedaços por chave.
- `src/cache_experts.rs`: `DispositivoCuda::copiar_para_device` usa o pool no `memcpy` do pedaço quando a chave é `paralelo` (o pool nasce na primeira cópia; em `ref` nunca existe). `src/lib.rs` declara o módulo.
- NÃO muda: nenhum kernel, nenhuma aritmética, os pedaços (tamanho e ordem), as regiões do anel e seus eventos, os `cuMemcpyHtoDAsync` (destino, tamanho, ordem), a política do cache, a VRAM, o teto de 12 GiB, o `sync` do fim do `pedir`. É esperado bit a bit igual ao `ref`; isso NÃO é exigido (só C2), é registrado em `igual_ref_bit_a_bit`.
- As chaves `LASTRO_GEMV`, `LASTRO_GEMV_EXPERT`, `LASTRO_EXPERTS_GRADE`, `LASTRO_RASCUNHO`, `LASTRO_CACHE` e `LASTRO_CACHE_FIOS` ficam fora do ambiente do teste; as chaves efetivas têm de ser `v2a`, `v2a`, `grade` e rascunho `ref` (as da G14), a cópia alternada por pedido e os fios 3.

## 2. Numérica de ponta a ponta: o que é exigido, declarado ANTES dos dados

Quatro prompts do G-1: p2 (53 tokens), p4 (37), p1 (5), p3 (2.217). Passos 1 a 4 forçados com o argmax do dump; os prompts pequenos têm 16 passos de decode (11 livres), o p3 tem 4 (todos forçados).

- C1, contra o dump, em TODO pedido de TODA via e de TODO prompt: os limites D da G4d2 sem ampliação (L2 relativo e |diferença| máxima dos logits dos 5 primeiros passos); argmax do p2 igual ao do dump; nos demais, regra da G4e (igual, a menos que a margem do dump caiba em 2 x o limite absoluto). Falha em qualquer pedido = REPROVA.
- C2, `paralelo` contra `ref`, a referência sendo o primeiro pedido do mesmo prompt (`ref` descartado), nos logits dos 5 passos forçados: L2 relativo <= `CRUZ_L2` = 2,0e-6 e |diferença| máxima <= `CRUZ_ABS` = 2,8371810914e-05 (os da G9, G12, G13 e A). Tolerância experimental; se o `paralelo` for bit a bit igual, o cruzado dá 0.
- C3, ids: os ids de um pedido `paralelo` são validados contra os do pedido de referência do MESMO prompt ATÉ O PRIMEIRO id divergente, INCLUSIVE. O primeiro desvio só é aceito em passo LIVRE (>= 5) com gap <= 2 x `CRUZ_ABS`; desvio em passo forçado ou com gap maior é REPROVA. O sufixo depois do primeiro desvio não é comparado.
- C4: VRAM de pico do processo <= 12 GiB nominais (12.884.901.888 B), a mesma conta do G4e. A unidade não adiciona VRAM. Violação = REPROVA.
- Contagens que a unidade promete IGUAIS (mesmos bytes copiados, mesmas operações): (a) nos pedidos MEDIDOS de cada prompt, `dispositivo_bytes_copiados`, `dispositivo_copias`, `cache_hits`, `cache_misses`, `cache_bypass` e `cache_despejos`: PRIMEIRO os pedidos `ref` medidos do prompt têm de concordar entre si (o cache é estacionário a partir do 2º pedido do prompt, G14; os pedidos descartados ficam de fora); se não concordam, é NAO DECIDE (cache não estacionário, sem culpar o `paralelo`); só se os `ref` concordam e algum pedido `paralelo` difere é REPROVA; (b) em cada contagem de G1 (p2, p4, p3), `ref` e `paralelo` têm os mesmos `tokens`, bytes copiados, cópias, acertos, faltas, bypass, despejos e as mesmas operações do perfil `memcpy`, `h2d`, `pedir` e `sync`. Diferença em qualquer uma = REPROVA (a unidade mudou o que prometeu manter).
- Reprodutibilidade da referência: os pedidos `ref` de um mesmo prompt dão os mesmos ids entre si (recalculado das tabelas, mais a bandeira `ref_ids_iguais`); senão NAO DECIDE.
- Prova de caminho (o hash dos logits não prova nada, o `paralelo` pode ser bit a bit igual): em todo pedido e em toda contagem, os contadores de pedaços de `cache_copia` da via pedida são iguais às cópias e aos bytes do próprio dispositivo e os da outra via são zero; em `paralelo` TODOS os pedaços foram divididos entre os fios (`copia_divididos` igual a `copia_pedacos_paralelo`; as fatias do Groot têm 1.114.112 B, acima do limiar de 256 KiB) e em `ref` nenhum; `rascunho_chamadas_fixo` é 0; o agrupamento dos experts conta `(n + d) x 40` chamadas em `grade` e zero em `ref`; os bytes do dispositivo coincidem com `cache_bytes_transferidos`. Divergência = SEM PROVA.

## 3. Desempenho: medida e regra de decisão (congelada; aplicada por `analisa-b.py`)

Janela única (envelope do Strata; teto único de 1.200 s, máximo aceito 1.500 s; envelope com `--teto 1260`), em duas etapas no mesmo envelope: (1) `gpu_b_integra` (`rust/moe-rt/tests/cache_integra.rs`), que DECIDE; (2) `cache_copia_gpu` (3 testes de cópia na GPU, só RELATO: falha, ausência ou atraso não invalidam a etapa 1).

Roteiro da etapa 1, 21 pedidos, ordem fixa, sem sonda (`Modo::Desligado`, relógio de parede ao redor de cada `prefill` e `decode`), seguidos de 6 pedidos de CONTAGEM (p2, p4 e p3, cada um com `ref` e `paralelo`, `Modo::Parede`, só o prefill, o primeiro token descartado):
- p2, p4 e p1 (6 pedidos cada, 16 passos): `ref` (descartado), `paralelo` (descartado), depois `ref`, `paralelo`, `paralelo`, `ref` (medidos, ordem cruzada).
- p3 (3 pedidos, 4 passos): `ref` (descartado, referência), `paralelo` (medido), `ref` (medido).

Definições: `prefill_resto` = tempo do `prefill` dos tokens depois do primeiro (o do JIT fica de fora, como na G14). `P(p2+p4)` = soma de `prefill_resto_s(ref)` / soma de `prefill_resto_s(paralelo)` dos pedidos medidos de p2 e p4 (o p1 só tem 4 tokens depois do primeiro e não entra); `P(p3)` = o mesmo razão no p3. `D` = soma das médias de `decode_mediana_ms(ref)` / soma das de `paralelo` sobre p2, p4 e p1. `G(c)` = `pedir_ms_token` de `paralelo` / `pedir_ms_token` de `ref` na contagem do prompt `c` (soma de `cache_pedir` de todas as camadas dividida pelos tokens da contagem).

Classes, nesta ordem (só com validade da mesma execução: `validade-b.txt` com `estado=VALIDA`, `rc=0`, `veredito=VALIDO` e os hashes das duas tabelas iguais; senão SEM PROVA, e `veredito=REPROVA` do teste vira REPROVA):
1. SEM PROVA (estrutura): tabelas ausentes, ilegíveis, com célula não numérica, NaN, não inteira onde deve ser inteira ou negativa, sem os 21 pedidos e as 6 contagens, roteiro, limites diferentes dos congelados, chaves efetivas diferentes de v2a, v2a, grade e rascunho ref, fios diferentes de 3, contagem com `tokens` diferente do prompt menos 1, com `memcpy_n` ou `h2d_n` diferente das cópias do dispositivo, com `pedir_n` ou `sync_n` diferente de 40 por token, ou com tempo de G1 não positivo.
2. REPROVA: C1, C2 ou C3 falhou em qualquer pedido; ou C4 (a VRAM acima do teto é avaliada antes das contagens); ou as contagens que deviam ser iguais diferem (seção 2). Estas vêm antes de qualquer SEM PROVA de caminho ou de efeito.
3. SEM PROVA (caminho e efeito do mecanismo): contadores de caminho diferentes do esperado (seção 2), inclusive pedaços não divididos entre os fios em `paralelo`.
4. NAO DECIDE: referência não reprodutível; ou os pedidos `ref` medidos de um prompt discordam entre si em bytes, cópias, acertos, faltas, bypass ou despejos (cache não estacionário; vem depois do SEM PROVA de caminho e depois do REPROVA, que só vale quando os `ref` concordam); ou as duas medidas de uma via em um mesmo prompt pequeno diferem mais de 5% da média (5,0% passa), no decode (p2, p4, p1) ou no `prefill_resto` (p2, p4).
5. NAO MELHORA (REGRIDE): corretude ok e `P(p2+p4) < 0,95`, `P(p3) < 0,95` ou `D < 0,95` (0,95 passa). Guarda de regressão, não meta.
6. SUCESSO: corretude ok, sem regressão, `P(p2+p4) >= 1,10` E `P(p3) >= 1,10` E `G(p2) <= 0,75`, `G(p4) <= 0,75` e `G(p3) <= 0,75`.
7. NAO MELHORA nos demais casos: com os dois `P >= 1,10` mas algum `G > 0,75`, rótulo "G1 ACIMA DA META"; com `P` abaixo de 1,10, rótulo EMPATE se ambos `P <= 1,05`, senão ABAIXO DA META.

Justificativa das constantes (contestáveis, escolhidas antes dos dados): na G14 o `memcpy` do mmap para o staging é 87,8% de G1 (p2), 86,5% (p4) e 90,6% (p3), a 12,8 GB/s com uma thread; o enlace da placa passa folgado disso. G1 em 75% do `ref` exige o `memcpy` 1,4 vez mais rápido (G1 x (0,88/s + 0,12)), muito abaixo dos 3 fios. Em 75%, G1 economiza 4,5 ms dos 36,5 ms por token do p2 (1,14x), 3,3 ms dos 32 do p4 (1,12x) e 7,5 ms dos 49,1 do p3 (1,18x); o limite de 1,10 em `P` fica abaixo dos três, para que o SUCESSO não dependa de o G1 passar do mínimo. O ganho ambicioso (G1 <= 50% e `P >= 1,25`) é só RELATO, nunca decide. Piso de regressão 0,95 e dispersão 5% seguem a G13 e a unidade A.

## 4. O que NÃO se conclui

- Nada sobre outros prompts além de p1, p2, p3 e p4 do G-1, nem sobre contextos acima de 2.217 tokens, nem sobre a 3080 Ti ou outra placa, nem sobre outro número de fios, nem sobre um computador com menos núcleos livres ou outro limite de memória.
- A contagem de G1 vem do perfil em modo parede (G6), que tem custo de sonda; ela prova o mecanismo e a ordem de grandeza, o tempo de parede sem sonda vem do prefill dos pedidos medidos.
- SUCESSO NÃO troca o padrão da chave e não decide o escopo do padrão (motor inteiro, só o Lastro ou o servidor): é o relatório que o Breno lê. O `paralelo` usa mais 2 núcleos durante o prefill; o efeito sobre o Strata em produção não é medido aqui.
- Risco de medida (declarado antes dos dados): o ganho do `memcpy` em 3 fios e o custo de acordar os trabalhadores (espera ativa de 20.000 giros e depois `park_timeout` de 1 ms) NÃO foram medidos em lugar nenhum. Um NAO MELHORA pode vir da latência de acordar o pool, não do mecanismo de cópia paralela; isso não refuta a ideia, só esta implementação do pool nesta janela.
- Corretude de ponta a ponta aqui é "dentro dos limites declarados em 16 passos (5 no p3) de quatro prompts".

## 5. Testes existentes: o que vale com a chave em `ref`

O padrão é `ref`; toda a suíte existente roda como antes se `LASTRO_CACHE` não estiver definida. Os roteiros anteriores (G4e a G14 e A) estão congelados e não definem a chave.

## 6. Janela e invariantes

`janela-b.sh` é o da unidade A com as chaves e tabelas da B: confere o hash do que foi congelado, a placa (compute 12.0, memória total >= 30000 MiB), a GPU vazia, a base de memória, os dumps do G-1 (contra `DUMP-B.sha256`); confere com `--list` no binário REAL que o filtro `gpu_b_integra` lista exatamente um teste; roda cada teste com `timeout --foreground`; sonda a lista de processos a 1 Hz na etapa 1 (I6); encerra o que subiu (TERM, espera, KILL, confirma); sanea o log; nunca relê a placa depois do fim. Uma execução por carimbo; nenhuma repetição sem aval. Estimativa (não é limite): a etapa 1 leva de 12 a 16 minutos, dominada pelos 5 prefills do p3 (3 em `ref` e 2 em `paralelo`: 2 e 1 do roteiro, mais 1 de contagem em cada via).
