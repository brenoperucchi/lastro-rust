# G8: gemv_q8 v2 na RTX 5090, relatório

Uma janela (roteiro 22:55:01 a 22:55:11, 10 s; a pasta de resultado leva o carimbo 22:54:36), critério `CRITERIO.md` 79f1ac71…, commit 5c035fd, revisões 250 e 251 (APPROVE x2 na 251). Janela VALIDA (rc=0, validade-g8 coerente). Strata religado (active). Resultado em `resultado-20261115-225436/`. Medida do kernel isolado, não do motor completo.

Decisão da regra congelada (analisador): **ESCOLHA v2a: SUCESSO** (S1 a S4). v2b e v2c: NAO MELHORA (ficam mais de 5% mais lentos em expert_down e shexp_down).

| forma | atual µs | v2a µs | ganho | % do pico v2a |
|---|---|---|---|---|
| expert gate/up 512×2048 | 20,38 | 3,59 | 5,7x | 17,3 |
| expert down 2048×512 | 3,29 | 3,23 | 1,02x | 19,3 |
| gdn_qkv 8192×2048 | 127,70 | 20,42 | 6,3x | 48,7 |
| gdn_gate 4096×2048 | 73,32 | 11,85 | 6,2x | 42,0 |
| gdn_out 2048×4096 | 86,92 | 10,55 | 8,2x | 47,1 |
| atn_q 8192×2048 | 127,78 | 20,43 | 6,3x | 48,7 |
| atn_k 512×2048 | 20,40 | 3,59 | 5,7x | 17,3 |
| atn_out 2048×4096 | 86,97 | 10,56 | 8,2x | 47,1 |
| shexp gate/up | 20,40 | 3,59 | 5,7x | 17,3 |
| shexp down | 3,30 | 3,23 | 1,02x | 19,2 |
| lm_head 248320×2048 | 3313 | 512 | 6,5x | 58,9 |

Informativo: gemv de um passo de decode 30,4 ms (atual) contra 5,9 ms (v2a), 0,20x. Na G6 o passo todo levava ~53 ms; se o ganho se mantiver no motor, o gemv deixa de dominar e o gargalo passa a outras partes.

O que NÃO se conclui: o ganho no decode do motor completo (só o kernel isolado foi medido); o efeito na numérica de ponta a ponta (a ordem de redução mudou, o resultado não é bit a bit igual ao atual: equivalência dentro dos limites D, que não foram ampliados); nada sobre prefill, cópia de experts ou cache. Integrar o v2a ao motor é outra unidade, com os testes de fechamento e os goldens revistos.
