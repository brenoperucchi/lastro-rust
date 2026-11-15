# G4f: medida do llama.cpp no Groot Q8_0 (3080 Ti), relatório

Resultado: MEDIDO nos perfis base (p2, 53 tokens) e p3 (2.217 tokens), 3 séries cada, ids dos 4 primeiros passos IGUAIS ao G-1. Medida, não aprovação. Critério v5 (`CRITERIO.md` b8c7a793…), uma execução por perfil.

Histórico: a primeira janela base (commit 8861771) deu SEM PROVA nas 3 séries (I6 textual e S2 com `-b 1`), sem medida. Repetida com autorização do Breno de 15/11 16:55 depois de corrigir (v4/v5). A troca da S2 para `-b 2 -ub 1` foi decidida por delegação de 14/11, item 1 (coordenador, 15/11 ~17:02); o `-lv 4` está declarado no critério.

Medianas do llama.cpp (tok/s):

| perfil | série | prefill | decode |
|---|---|---|---|
| base | S1 KV F32, b2048/ub512 | 150,8 | 37,4 |
| base | S3 KV F16, b2048/ub512 | 172,2 | 40,0 |
| base | S2 KV F32, b2 ub1 | 40,6 | 39,0 |
| p3 | S1 | 1000,6 | 37,3 |
| p3 | S3 | 1048,4 | 40,5 |
| p3 | S2 (2 pedidos) | 40,8 | 37,7 |

Lastro (G4e, mesma placa): prefill 6,69 (base) e 14,93 (p3); decode 18,88 e 14,34.

Condições diferentes (declaradas): llama.cpp usa `--fit` (colocação própria), sem cache de experts, decode em 15 passos (Lastro 4 no p3), checkpoints da GDN no padrão do servidor, `-lv 4`. Portanto é referência de ordem de grandeza, não igualdade de condições. Placa: 3080 Ti, temp máx 61 C, voxtype parado e religado em cada janela. Logs e TSV em `resultado/`.
