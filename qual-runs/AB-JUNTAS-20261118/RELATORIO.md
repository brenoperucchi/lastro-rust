# Janela A+B juntas na 5090, 18/11/2026: SUCESSO

Janela 14:09:51 a 14:19:21, rc=0, validade VALIDA. Criterio 68ed2659...9131 (congelado antes dos dados), commit 22f0adb, revisoes 281 (REQUEST_CHANGES x2, corrigido) e 282 (APPROVE x2). Resultado em resultado-20261118-140949/ (veredito-ab.txt).

| Medida | Resultado | Minimo |
|---|---|---|
| decode ref/juntas | 1,278x (p2 1,286, p4 1,283, p1 1,266) | 1,217 (piso por prompt 1,04) |
| decode juntas vs fixo / vs paralelo | 0,996 / 1,279 | 0,95 |
| prefill p2+p4 ref/juntas | 1,409x | 1,164 |
| prefill p2+p4 juntas vs fixo / vs paralelo | 1,263 / 1,146 (relato dos sozinhos contra o ref: 1,115 e 1,229) | 0,95 |
| prefill p3 ref/juntas | 1,469x | 1,25 |
| prefill p3 juntas vs paralelo | 1,113 | 0,95 |
| saidas | bit a bit iguais ao ref em todos os pedidos | identicas |
| VRAM de pico | dentro de 12 GiB | 12 GiB |

Operacoes de GPU por token de decode (p2): ref 1979 (aloca 372), fixo 1447 (aloca 0), paralelo 1979, juntas como fixo. Strata religado e conferido no debian: active desde 14:19:21, NRestarts=0.
Proximo passo (decisao do Breno 13:29): trocar o padrao no codigo (LASTRO_RASCUNHO=fixo, LASTRO_CACHE=paralelo), com ref ainda por variavel, e revisao normal.
