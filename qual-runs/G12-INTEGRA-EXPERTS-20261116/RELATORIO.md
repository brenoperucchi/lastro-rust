# G12: experts ea no motor, janela na RTX 5090 (16/11, 16:35)

Decisao do analisador: **SUCESSO** (corretude ok; ganho de decode 1,370x, limite 1,18). Janela VALIDA, rc 0, 33 s. Criterio a9232451, commit 616a95b, revisoes 260 e 261 (APPROVE x2 na 261). Uma execucao, sem repeticao.

## Numeros (p2, 16 passos, pedidos medidos 3 a 6)
- Decode: v1 38,755 ms/passo (25,80 tok/s); experts em v2a (ea) 28,279 ms/passo (35,36 tok/s). Ganho 1,370x. O denso fica em v2a nos dois modos, entao o ganho vem so dos experts.
- C2: cruzado v2a contra v1 com L2 maximo 7,28e-7 (limite 2,0e-6) e abs maximo 1,22e-5 (limite 2,84e-5). Os hashes de logits do v2a diferem dos do v1, ou seja, o ea rodou de fato. Os dois pedidos v2a deram o mesmo hash.
- C3: ids gerados iguais aos do v1 nos 16 passos, sem desvio.
- C4: VRAM de pico 12,257 GB (processo 12,242 GB), abaixo do teto nominal de 12,885 GB (12 GiB).
- Os dois pedidos v1 medidos tem hash e ids iguais (reprodutivel).

## Leitura
O passo do motor caiu cerca de 27% so com a troca do kernel dos experts. A G11 media 0,54 na cadeia de 8 experts isolada; ponta a ponta o ganho ficou em 1,37x do passo.

## Limites
Um prompt (p2) com 16 passos; prefill e outros prompts nao medidos. `experts.kernel` por fase nao e registrado, so o passo de parede. O padrao dos experts continua v1; a troca depende de decisao (chave `LASTRO_GEMV_EXPERT`).

Arquivos: `resultado-20261116-163427/` (g12.resumo.tsv, g12.passos.tsv, validade-g12.txt, analise-g12.txt).
