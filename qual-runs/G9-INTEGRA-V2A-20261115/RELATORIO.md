# G9: v2a no motor, v1 contra v2a, na RTX 5090, relatório

Uma janela (roteiro 01:23:12 a 01:23:49, 37 s; a pasta de resultado leva o carimbo 01:22:35), critério `CRITERIO.md` 1655f79e…, commit ccca3f9, revisões 252 a 254 (APPROVE x2 na 254). Janela VALIDA (rc=0, validade coerente). Strata religado (active). Resultado em `resultado-20261116-012235/`. Chave `LASTRO_GEMV=v1|v2a`, padrão continua v1.

Decisão da regra congelada (analisador): **SUCESSO** (corretude ok; ganho de decode 1,347x >= 1,25).

| medida (pedido p2, 53 tokens, 16 passos) | v1 | v2a |
|---|---|---|
| decode, ms/passo (média das 2 medidas) | 52,70 | 39,13 |
| decode, tok/s | 18,98 | 25,56 |
| prefill, s | 3,62 | 3,03 |
| ids gerados | 17 ids | os mesmos 17 ids |
| diferença de logits v2a contra v1 (L2 relativo / absoluto) | 0 | 8,0e-7 / 1,65e-5 |
| limite D contra o dump (L2) | 7,64e-2 | 7,64e-2 |
| pico de VRAM | 12,257 GB (11,4 GiB) | mesma execução |

Corretude: C1 (limites D existentes) ok; C2 (v2a contra v1 L2 <= 2,0e-6 e abs <= 2,837e-5) ok, com folga de 2,5x no L2 e 1,7x no abs; C3 (ids) iguais, sem desvio; C4 (VRAM de pico <= 12 GiB) ok. Medidas repetidas dentro de 1%, ordem v1 v2a v2a v1 sem deriva.

Leitura: o ganho medido no motor (13,6 ms por passo, 25%) é menor que o do kernel isolado (gemv de 30,4 para 5,9 ms): o resto do passo (atenção, GDN, MoE, cache, cópia) passa a dominar, com ~39 ms. O prefill também caiu 16% (3,62 para 3,03 s), efeito colateral, não critério.

O que NÃO se conclui: o caso p3 (2.217 tokens) e prefill longo; experts roteados (`gemv_q8_expert` não foi plugado); outras placas; a troca do padrão para v2a (decisão do Breno, outra unidade); qualidade em geração longa (só 16 passos, ids iguais).
