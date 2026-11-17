# A: critério dos lançamentos por token (rascunho fixo), escrito e com hash registrado ANTES de qualquer dado

Isto é uma MEDIDA com regra fixa, não uma aprovação de produto nem a troca do padrão da chave. Mede, no modelo completo (Groot-19B-A3B Q8_0, mesmo carregamento, mesmo orçamento de 12 GiB e mesmo cache de experts da G4e a G14), o motor com a chave `LASTRO_RASCUNHO` = `ref` (o caminho atual: tensores temporários por descida, subidas que alocam, uma espera por descida) contra `fixo` (buffers do rascunho reutilizados, subidas no lugar, descidas diretas para o Vec, as três descidas do moe_soma numa espera só, tabela de endereços dos experts num buffer fixo). A decisão G14 (decode 18,75 ms por passo, opção A) é o ponto de partida; o PLANO.md tem as alterações e a justificativa da meta. A placa é identificada por variável lida de arquivo local fora do git (`a.env.exemplo`, `a-local.env.exemplo`); nada aqui contém nome de máquina, IP ou UUID.

## 1. O que muda no código (e o que NÃO muda)

- `src/rascunho_fixo.rs` (novo): a chave `LASTRO_RASCUNHO` = `ref` (padrão, também sem a variável) ou `fixo`; as cópias diretas (`baixa_direta`, `baixa_varias`, `sobe_em`, `enfileira_em`), os contadores de chamadas de `MoeGpu::passo` por chave e a fórmula `contagem_decode` das operações por token.
- `src/moe_gpu.rs`, `src/camada_gpu.rs`, `src/modelo_gpu.rs`, `src/atn_gpu.rs`: no modo `fixo`, as subidas vão para o tensor que já existe, as descidas vão direto para o Vec do host, `bloco` não repete a subida de x quando vem de `passo`, o `acc_a` não é zerado no caminho da grade e a tabela de 24 endereços (192 B) do agrupamento vai por um buffer fixo (`tab_d`, espelho `tab_h` no host). `MoeRascunho` ganha 192 B (`DimsMoe::bytes_rascunho` e seu teste foram atualizados).
- `src/experts_grade.rs`: `escreve_tabela` (valida antes de copiar); `tabela_enderecos` passa a usá-la.
- NÃO muda: nenhum kernel, nenhuma aritmética, `q8_gpu*.rs`, o cache de experts, o teto de 12 GiB, a decisão G1c, os limites D. O `fixo` só move dados de outro jeito, então é esperado bit a bit igual ao `ref`; isso NÃO é exigido (só C2), é registrado em `igual_ref_bit_a_bit`.
- As chaves `LASTRO_GEMV`, `LASTRO_GEMV_EXPERT` e `LASTRO_EXPERTS_GRADE` ficam fora do ambiente do teste e as chaves efetivas têm de ser `v2a`, `v2a` e `grade` (as da G14); o teste recusa qualquer valor herdado de `LASTRO_RASCUNHO`.

## 2. Numérica de ponta a ponta: o que é exigido, declarado ANTES dos dados

Quatro prompts do G-1: p2 (53 tokens), p4 (37), p1 (5), p3 (2.217). Passos 1 a 4 forçados com o argmax do dump; os prompts pequenos têm 16 passos de decode (11 livres), o p3 tem 4 (todos forçados).

- C1, contra o dump, em TODO pedido de TODA via e de TODO prompt: os limites D da G4d2 sem ampliação (L2 relativo e |diferença| máxima dos logits dos 5 primeiros passos); argmax do p2 igual ao do dump; nos demais, regra da G4e (igual, a menos que a margem do dump caiba em 2 x o limite absoluto). Falha em qualquer pedido = REPROVA.
- C2, `fixo` contra `ref`, a referência sendo o primeiro pedido do mesmo prompt (`ref` descartado), nos logits dos 5 passos forçados: L2 relativo <= `CRUZ_L2` = 2,0e-6 e |diferença| máxima <= `CRUZ_ABS` = 2,8371810914e-05 (os da G9, G12 e G13). Tolerância experimental; se o `fixo` for bit a bit igual, o cruzado dá 0.
- C3, ids: os ids de um pedido `fixo` são validados contra os do pedido de referência do MESMO prompt ATÉ O PRIMEIRO id divergente, INCLUSIVE. O primeiro desvio só é aceito em passo LIVRE (>= 5) com gap <= 2 x `CRUZ_ABS`; desvio em passo forçado ou com gap maior é REPROVA. O sufixo depois do primeiro desvio não é comparado.
- C4: VRAM de pico do processo <= 12 GiB nominais (12.884.901.888 B), a mesma conta do G4e. Os 192 B novos entram na conta. Violação = REPROVA.
- Reprodutibilidade da referência: os pedidos `ref` de um mesmo prompt dão os mesmos ids entre si (recalculado das tabelas, mais a bandeira `ref_ids_iguais`); senão NAO DECIDE.
- Prova de caminho (o hash dos logits não prova nada, o `fixo` pode ser bit a bit igual): os contadores por pedido. Em um pedido de prompt com `n` tokens e `d` passos de decode, a via pedida conta exatamente `(n + d) x 40` chamadas de `MoeGpu::passo` e a outra via zero; o agrupamento dos experts conta o mesmo número em `grade` e zero em `ref`. Divergência = SEM PROVA.
- Prova de efeito, contagem de operações de GPU por token (pedido de contagem do p2, 16 passos livres, ref e fixo, `Modo::Parede`): (a) o número de kernels por token de `fixo` tem de ser IGUAL ao de `ref` (a unidade promete os mesmos kernels; diferente = REPROVA); (b) a alocação de `fixo` <= 2% da de `ref` (`ALOCA_MAX_FRAC`); (c) o total das operações de `fixo` <= 85% do de `ref` (`TOTAL_MAX_FRAC`; o plano espera cerca de 73%, 1.979 para 1.447). Falha em (b) ou (c) = SEM PROVA (o mecanismo não mostrou efeito). As contagens por tipo (kernel, aloca, sobe, baixa, sync) por token são relatadas.

## 3. Desempenho: medida e regra de decisão (congelada; aplicada por `analisa-a.py`)

Janela única (envelope do Strata; teto único de 720 s, máximo aceito 900 s; envelope com `--teto 780`), em duas etapas no mesmo envelope: (1) `gpu_a_integra` (`rust/moe-rt/tests/rascunho_integra.rs`), que DECIDE; (2) `rascunho_gpu` (5 testes de cópia na GPU, só RELATO: falha, ausência ou atraso não invalidam a etapa 1).

Roteiro da etapa 1, 21 pedidos, ordem fixa, sem sonda (`Modo::Desligado`, relógio de parede ao redor de cada `prefill` e `decode`), seguidos de 2 pedidos de contagem (p2, `ref` e `fixo`):
- p2, p4 e p1 (6 pedidos cada, 16 passos): `ref` (descartado), `fixo` (descartado), depois `ref`, `fixo`, `fixo`, `ref` (medidos, ordem cruzada).
- p3 (3 pedidos, 4 passos): `ref` (descartado, referência), `fixo` (medido), `ref` (medido). O p3 só entra no prefill e na corretude em contexto longo.

Definições: `M(prompt, via)` = média das duas `decode_mediana_ms` dos pedidos medidos; `ganho` = soma de `M(ref)` / soma de `M(fixo)` sobre p2, p4 e p1; `ganho(prompt)` por prompt. Prefill: `P` = soma de `prefill_s(ref)` / soma de `prefill_s(fixo)` dos pedidos medidos, nos três pequenos juntos e no p3 separado (razão de tok/s do `fixo` sobre o `ref`).

Classes, nesta ordem (só com validade da mesma execução: `validade-a.txt` com `estado=VALIDA`, `rc=0`, `veredito=VALIDO` e os hashes das duas tabelas iguais; senão SEM PROVA, e `veredito=REPROVA` do teste vira REPROVA):
- SEM PROVA (estrutura): tabelas ausentes, ilegíveis, com célula não numérica ou NaN, sem os 21 pedidos, roteiro, limites diferentes dos congelados, chaves efetivas diferentes de v2a, v2a e grade, contagem de operações ausente ou com `ops_tokens` diferente de 16.
- REPROVA: C1, C2 ou C3 falhou em qualquer pedido; ou C4 (a VRAM acima do teto é avaliada antes do caminho); ou o número de kernels por token mudou.
- SEM PROVA: contadores de caminho diferentes do esperado; alocação ou total de operações sem o efeito declarado.
- NAO DECIDE: referência não reprodutível; ou as duas medidas de uma via em um mesmo prompt pequeno diferem mais de 5% da média (5,0% passa).
- NAO MELHORA, REGRIDE NO PREFILL: corretude ok e `P < 0,95` nos pequenos ou no p3 (0,95 passa). Guarda de regressão, não meta.
- SUCESSO: corretude ok, prefill sem regressão, `ganho >= X_GANHO` = 1,08 e `ganho(prompt) >= X_PISO` = 1,04 em CADA um dos três prompts pequenos.
- NAO MELHORA (PISO POR PROMPT): `ganho >= 1,08` mas algum prompt abaixo de 1,04. NAO MELHORA nos demais casos (`ganho < 1,08`), com o rótulo EMPATE se `0,95 <= ganho <= 1,05`, PIOR se `ganho < 0,95`, ABAIXO DA META no resto.

Justificativa das constantes (contestáveis, escolhidas antes dos dados): o decode medido na G14 é 18,75 ms por passo; 1,08 equivale a cerca de 1,4 ms por passo (1,5 ms sobre 18,75 dá 1,087). O plano estima de 2 a 4 ms de economia (1,12x a 1,27x); a meta mínima fica no piso da faixa pessimista, abaixo do que a estimativa sustenta, para que o SUCESSO não dependa de a estimativa estar certa. O ganho ambicioso de 1,15 é só RELATO (`X_AMBICIOSA`), nunca decide. O G3o mostrou 6,1 ms de custo de lançamento por passo, o teto do que a unidade pode recuperar; 1,5 ms é cerca de um quarto disso. Piso por prompt 1,04, prefill 0,95 e dispersão 5% seguem a G13.

## 4. O que NÃO se conclui

- Nada sobre outros prompts além de p1, p2, p3 e p4 do G-1, nem sobre contextos acima de 2.217 tokens, nem sobre a 3080 Ti ou outra placa.
- O ganho de decode vem dos prompts pequenos; do p3 só se conclui prefill e corretude em contexto longo.
- SUCESSO NÃO troca o padrão da chave e não decide o escopo do padrão (motor inteiro, só o Lastro ou o servidor): é o relatório que o Breno lê.
- A contagem de operações é a do perfil G6 (cada `sync_op` conta uma operação); ela prova o mecanismo (menos alocações e subidas), não prova que cada operação custa o mesmo.
- Corretude de ponta a ponta aqui é "dentro dos limites declarados em 16 passos (5 no p3) de quatro prompts".

## 5. Testes existentes: o que vale com a chave em `ref`

O padrão é `ref`; toda a suíte existente roda como antes se `LASTRO_RASCUNHO` não estiver definida. Com `fixo` os testes de GPU calibrados com o caminho atual não se rodam assim. Os roteiros anteriores (G4e a G14) estão congelados e não definem a chave.

## 6. Janela e invariantes

`janela-a.sh` é o da G13 sem o microbench: confere o hash do que foi congelado, a placa (compute 12.0, memória total >= 30000 MiB), a GPU vazia, a base de memória, os dumps do G-1 (contra `DUMP-A.sha256`); roda cada teste com `timeout --foreground`; sonda a lista de processos a 1 Hz na etapa 1 (I6); encerra o que subiu (TERM, espera, KILL, confirma); sanea o log; nunca relê a placa depois do fim. Uma execução por carimbo; nenhuma repetição sem aval. Estimativa (não é limite): a etapa 1 leva de 7 a 10 minutos, dominada pelos 3 prefill do p3.
