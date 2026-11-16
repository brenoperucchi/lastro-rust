# G7: microbench do gemv_q8 na RTX 5090, relatório

Uma janela (21:55:38 a 21:55:45, 7 s; o teste leva 5,8 s), critério `CRITERIO.md` 7aacd5e8…, commit 281c099, revisões 247 a 249 (APPROVE x2 na 249). Janela VALIDA (rc=0, I6 ok, `validade-g7.txt` coerente). Strata religado (active). Resultado em `resultado-20261115-215514/`. Medida, não aprovação de desempenho.

Placa: 170 SMs, L2 96 MiB, pico por consulta 1792 GB/s, cópia D2D medida 1507 GB/s. Equivalência: as 11 formas bit a bit com o kernel atual e dentro do limite D.

Decisão da regra congelada (analisador, §4): CONFIRMA latência. Todas as 11 formas na classe L (abaixo de 30% do pico, leitura fria `a_frio`):

| forma | % do pico | µs/op | b/a |
|---|---|---|---|
| expert gate/up 512×2048 | 3,1 | 20,27 | 1,22 |
| expert down 2048×512 | 18,9 | 3,29 | 2,31 |
| gdn_qkv 8192×2048 | 7,8 | 127,3 | 1,03 |
| gdn_gate 4096×2048 | 6,8 | 73,0 | 1,06 |
| gdn_out 2048×4096 | 5,7 | 86,8 | 1,05 |
| atn_q 8192×2048 | 7,8 | 127,4 | 1,04 |
| atn_k 512×2048 | 3,1 | 20,27 | 1,21 |
| atn_out 2048×4096 | 5,7 | 86,8 | 1,05 |
| shexp gate/up 512×2048 | 3,1 | 20,27 | 1,21 |
| shexp down 2048×512 | 18,9 | 3,30 | 2,32 |
| lm_head 248320×2048 | 9,1 | 3304,6 | 1,00 |

Leitura (informativa): as chamadas de gemv de um passo de decode somam 30,25 ms (leitura a_frio) a 35,52 ms (b_frio), contra ~53 ms por passo medidos na G6. O sync por operação (b/a) pesa pouco nas formas grandes (1,0 a 1,06) e mais nas pequenas (1,2 a 2,3). A forma com K=2048 e poucas linhas (512×2048) é 6 vezes mais lenta que a 2048×512 com os mesmos bytes: sugere que o laço sequencial sobre K com poucos blocos (64 na grade) é o limite, não a banda. Nenhuma forma passa de 19% do pico.

O que NÃO se conclui: o ganho que um kernel v2 trará (só ordem de grandeza: bandas de 40 a 60% do pico dariam o gemv do decode em 5 a 8 ms), nem o efeito no prefill, na cópia de experts ou na numérica de um kernel com outra ordem de redução (os limites D e a igualdade bit a bit precisam ser reexaminados na unidade seguinte). Se for preciso reempacotar pesos Q8_0, a decisão G1c ("bytes como no GGUF") volta ao Breno.
