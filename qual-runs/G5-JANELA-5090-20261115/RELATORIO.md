# G5: Lastro e llama.cpp na RTX 5090 (Debian), relatório

Uma janela (17:53 a 17:57, 247 s, rc=0), critério v6.4 (`CRITERIO.md` bc15ef95…), commit f920a28, revisões 239 a 243 (APPROVE x2 na 243). Envelope `janela-gpu-strata.sh`: Strata parado, GPU vazia confirmada, Strata religado (active) depois. Resultado em `resultado-20261115-175321/` (log saneado, 4 tabelas). Medida, não aprovação.

Lastro (G4e, modelo completo; orçamento de VRAM nominal de 12 GiB, o mesmo da 3080 Ti): L-base PASSA e L-p3 PASSA (VRAM dentro do orçamento, logits dentro do limite D). Pico de VRAM do processo 12,24 GB.
- base (p2, 53 tokens): prefill 5,16 tok/s (primeiro token frio 4,1 s; 8,42 tok/s nos demais), decode 11,45 tok/s.
- p3 (2.217 tokens): prefill 11,92 tok/s, decode (4 passos) 12,33 tok/s.

llama.cpp (medianas, tok/s; prefill / decode; ids IGUAL ao G-1; 5 pedidos no base, 3 no p3, S2 com 2):
| perfil | S1 KV F32 | S3 KV F16 | S2 (-b 2 -ub 1) |
|---|---|---|---|
| base | 1709,6 / 247,2 | 1721,5 / 248,0 | 288,2 / 251,7 |
| p3 | 11363 / 225,1 | 11387 / 231,1 | 293,7 / 232,6 |

Comparação: o Lastro na 5090 ficou abaixo da 3080 Ti (G4e: prefill 6,69 e 14,93; decode 18,88 e 14,34), o que indica gargalo fora da placa (transferência de experts e CPU), não de computação. O llama.cpp na 5090 ganhou muito (decode 247 contra 37 na 3080 Ti, ver G4f). Condições diferentes (Lastro com 12 GiB nominais e sem a 5090 inteira, llama.cpp com `--fit` sobre 32 GiB, sem cache de experts, decode em 15 passos contra 4, checkpoints da GDN, `-lv 4`) declaradas no critério.
