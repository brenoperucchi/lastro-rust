# G10: re-perfil do Lastro com v2a na RTX 5090, relatório

Uma janela (roteiro 04:54:54 a 05:06:12, cerca de 11 min com o Strata parado), critério `CRITERIO.md` daf4beeb…, commit 8405320, revisões 256 e 257 (APPROVE x2 na 257). Janela VALIDA nos dois perfis (chave v2a, rc=0). Strata religado (active). Resultado em `resultado-20261116-045418/`. Comparação com a G6 feita pelo comando `compara`, com as tabelas da G6 conferidas por hash (`BASE-G6.sha256`).

Passo por token, v1 (G6) contra v2a (G10), mediana dos pedidos de parede:

| caso | v1 ms | v2a ms | razão |
|---|---|---|---|
| base, decode | 53,00 | 39,55 | 1,340 |
| p3, decode | 52,98 | 39,30 | 1,348 |
| base, prefill | 68,01 | 57,56 | 1,182 |
| p3, prefill | 79,88 | 69,05 | 1,157 |

R1 (parede/desligado) ficou entre 1,002 e 1,007 e R2 (não atribuído) entre 2,8% e 3,8%: o perfil vale.

Decode base, por componente (ms por passo, G6 contra G10): `experts.kernel` 23,13 contra 23,18 (58,6% do passo agora); `gdn_proj` 9,74 contra 2,43; `shared` 3,24 contra 1,93; `atn_proj` 2,79 contra 0,62; `lm_head` 3,33 contra 0,53. O ganho todo veio das projeções e do `lm_head`. Os kernels dos experts roteados não mudaram, porque `gemv_q8_expert` não está plugado ao v2a.

Grupos no decode base: execução de kernel 34,5 para 20,4 ms (51,6%); lançamento, espera e cópias pequenas 16,6 para 17,2 ms (43,4%); cópia de experts 0,04 ms.

Recomendação pela regra congelada: **C** (base e p3 em decode); no prefill, base "sem recomendação (B contra C)" e p3 B. Recomendação geral (decode base): **C**, concretamente os kernels de experts roteados (`experts.kernel`, 23 ms), que usam outro caminho (`gemv_q8_expert`). A parcela de lançamento e espera (17 ms) é o segundo bloco e vira o limite seguinte (A) depois disso.

O que NÃO se conclui: o ganho de um gemv de experts v2 (a G8 mediu o gemv denso; o de experts tem formas e padrão de acesso próprios: 128 experts, 8 por token); o efeito no prefill longo; que C esgote o ganho (o teto do decode, sem o gemv de experts, ainda seria cerca de 16 ms de lançamento e espera mais o resto). Só recomendação: cortes contestáveis, decisão técnica pela delegação.
