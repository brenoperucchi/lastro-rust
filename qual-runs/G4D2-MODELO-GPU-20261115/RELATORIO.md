# G4d2: janela da 3080 Ti, modelo completo na GPU

Resultado: **PASSA**. Uma execução, 15/11/2026 05:23 (05:23:16 a 05:23:47), critério `CRITERIO.md` (sha256 `60e7115f…`) escrito antes da calibração e congelado por `CONGELADO.sha256` antes da janela.
Commit do código e do critério: 1abed32. Revisão nível 2: 230 (REQUEST_CHANGES x2, corrigidos: isenção indevida nas medidas contra o dump, embedding por bits) e 231 (APPROVE x2).

- Medidas: 8.894; acima do limite: 0; tokens: 107; trocas de conjunto de experts (GPU, CPU): 0.
- Maior razão contra o limite: 0,661 (`logits` contra o dump), 0,560 (`logit_abs` contra o dump), 0,554 (`result_norm` contra o dump); contra o CPU, no máximo 0,220 (`l_out`).
- Isenção só no argmax contra o dump: 1 (relato). Token-camadas com top-8 da GPU diferente do dump: 1.294 (relato, informativo).
- Testes: 2 passaram, 0 falharam, 30 s (teto 300 s). Voxtype parado pelo roteiro e religado, `active` ao fim.
- p3 ficou fora da janela, como declarado no critério (2.217 tokens, acima do teto de tempo; o dump do p3 não tem arquivos por camada). Fica para a G4e ou para janela própria.
- Log: `resultado-gpu-20261115-0523.log` (sha256 531fe9bf…); tabela: `erros-medidos-20261115-0523.tsv` (sha256 6dcfd0c2…).
