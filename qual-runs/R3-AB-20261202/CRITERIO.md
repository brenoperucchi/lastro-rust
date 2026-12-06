# R3 residência total: critério congelado antes de qualquer pedido

Unidade `R3-AB-20261202`. Decide se a residência total dos experts na VRAM (chave `LASTRO_R3`) é adotável, por A/B de ponta a ponta medindo SÓ ms por passo de decode, com o protocolo e o aparato da `G17-ATTN-CHAIN-20261129` (analisador e roteiro adaptados; harness `tests/r3_integra.rs`, commit `26b07f9`). Os hashes deste arquivo e do analisador são capturados pelo roteiro da janela ANTES do primeiro pedido e gravados no arquivo de validade; nenhum número deste critério muda depois de ver dado.

## 1. Variantes e roteiro

- **A**: `LASTRO_ENCADEIA=on`, `LASTRO_ATTN_CHAIN=on`, `LASTRO_R3=off`, com o cache de experts no orçamento atual de 12 GiB (`sobra_cache`). É a configuração adotada na G17.
- **B**: igual a A com `LASTRO_R3=on` e um segundo cache com orçamento igual a `total_expert_bytes` (17.112.760.320 bytes), com `preload_all` e `enable_resident` feitos uma vez antes do primeiro pedido.
- **ref**: `LASTRO_ENCADEIA=ref`, `LASTRO_ATTN_CHAIN=off`, `LASTRO_R3=off`; só a referência bit a bit de cada prompt.
- Os dois caches ficam alocados durante toda a janela. Todas as outras chaves nos padrões vigentes (`LASTRO_RASCUNHO=fixo`, cópia paralela com 3 fios, gemv e experts em `v2a`, experts em `grade`, `LASTRO_S3_FUSE=off`), `LASTRO_PERFIL_SEG=off` e `LASTRO_EVENT_PROFILE=off`. O harness fixa as chaves e recusa qualquer uma delas definida no ambiente.
- Prompts p2 e p4; 64 passos de decode por pedido. Por prompt, 17 pedidos: `ref` (descartado), `A A B B` (aquecimento, descartados) e 3 blocos `A B B A` (12 medidos, 6 por variante). Total 34 pedidos, 24 medidos.
- **Pares**: em cada bloco, (1º A, 1º B) e (2º B, 2º A); 6 pares por prompt; `d = ms(B) − ms(A)`.
- **Métrica por pedido**: mediana dos ms de cada passo de decode (relógio de parede ao redor de cada `decode`).

## 2. Estatística (fixada, igual à G17)

Por prompt: `S` = média dos 6 `ms(A)`; `d̄` = média dos 6 `d`; `s` = desvio amostral dos `d`; intervalo de 95% = `d̄ ± 2,5706 · s/√6`; **ganho** = `−d̄ / S · 100` (positivo = B mais rápido). O intervalo exclui zero a favor de B quando `d̄ + 2,5706 · s/√6 < 0`. **Ruído**: desvio amostral dos 6 `ms(A)` sobre a média, em %.

## 3. Validade (qualquer falha = SEM PROVA)

1. rc do roteiro 0, sem rc 139, `estado=VALIDA` no arquivo de validade, `execucao` igual ao id gerado pelo lançador, e os hashes do critério, do roteiro e dos binários batendo com os do comprovante do preflight; a árvore de código é conferida contra o `CONGELADO.sha256` no preflight e de novo na janela. O hash da tabela nasce depois dos pedidos e é conferido contra o registrado na validade, sobre os mesmos bytes que o analisador interpreta.
2. O teste `gpu_r3_integra` imprime o marcador final depois das asserções; uma saída com `IGNORADO` ou `SEM PROVA` invalida a janela mesmo com rc 0.
3. A tabela tem os 34 pedidos, na ordem, com os números esperados por prompt e variante. A tabela do pré-teste nunca vale como amostra.
4. Saída bit a bit igual à do `ref` do mesmo prompt em TODO pedido, inclusive os descartados.
5. Caminho: `r3_calls` = 0 em `ref` e em A; em B, exatamente `NCAM · (n + 64)` por pedido, sendo `n` o tamanho do prompt (o harness confere o valor exato e reprova; o analisador confere de novo que em B o valor é múltiplo de 40, pelo menos `40 · 64` e igual em todos os pedidos B do mesmo prompt).
6. Cópias e acessos do cache de B não mudam entre o fim do `preload_all` e o fim da janela (nenhuma falta com R3 on).
7. Ruído de A por prompt `<= 1,0%`.
8. A regra de VRAM de 12 GiB do G4e NÃO se aplica a esta unidade (o R3 a dispensa por decisão de 01/12); a VRAM é registrada só como informação.
9. basalt: o envelope `janela-gpu-basalt.sh` (cópia do `janela-gpu-strata.sh` com `UNIDADE=basalt.service`, mesmos códigos de saída, conferido por `diff` em 02/12) o para e religa; o `llm-gateway-exec` confirma o HTTP 200 depois. O analisador não decide isso.

## 4. Decisão (só com validade; sobre os DOIS prompts)

- **ADOTAVEL**: ganho `>= 1,0%` em ambos os prompts e intervalo de 95% excluindo zero em ambos.
- **NENHUM**: qualquer outro resultado válido. A regra é parar e levar o número ao coordenador, sem faixa intermediária nem rodada extra.

## 5. Classificação de falhas

Valem as regras do item 5 do `CRITERIO.md` da `G17-ATTN-CHAIN-20261129`, com os nomes trocados (`g17` para `r3ab`), com o aparato da G17 (cada etapa em grupo próprio com o vigia que a encerra se o roteiro morrer) e o envelope do basalt (`janela-gpu-basalt.sh`) no lugar do envelope do Strata. O `--pretest` (1 `ref` + 1 `B` do p2, 8 passos) só prova que o caminho roda.

**Etapa de segurança**: o teste `gpu_encadeia_r3_x_on_bit_a_bit` do binário `encadeia_gpu`, pelo seletor exato, antes do A/B, com o mesmo aceite da janela de paridade de 02/12 (`1 passed; 0 failed; 0 ignored`, sem `IGNORADO` nem `SEM PROVA`).

## 6. Limites do que o resultado diz

- O ganho mistura duas coisas: o caminho residente (`passo_resident`, tabela de ponteiros na VRAM) e o fim das faltas do cache de 12 GiB. O A/B não separa as duas.
- A e B rodam com os dois caches alocados juntos; a medida de A não é a de A sozinho na placa.
- Só a RTX 5090, só p2 e p4, só decode de 1 token por vez. Contexto longo e outra placa ficam de fora.
- Com R3 on, o lastro ocupa uns 16 GiB a mais de VRAM e não convive com o basalt ou o Inkling na mesma placa. Isso é custo de adoção, não entra na decisão.
