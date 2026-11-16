# G13: experts de cada token numa grade so, janela na RTX 5090 (16/11, 20:47)

Decisao do analisador: **SUCESSO** (corretude ok; ganho de decode 1,507x, minimo 1,15; piso por prompt 1,507x, minimo 1,05; prefill sem regressao). Janela VALIDA, rc 0, 8 min 19 s (20:47:51 a 20:56:10). Criterio 50319d80, commit 1d9704d, revisoes 263 a 265 (APPROVE x2 na 265). Uma execucao, sem repeticao. O Strata religou active.

## Decode (media dos 3 prompts p2, p4 e p1)
- ref (experts em v2a, um expert por vez): 28,246 ms/passo.
- grade (8 experts numa grade, 4 lancamentos por camada em vez de 40): 18,740 ms/passo.
- Ganho agregado 1,507x; por prompt p2 1,508x, p4 1,507x, p1 1,507x.

## Prefill (razao de tok/s grade/ref, minimo 0,95)
- Prompts pequenos 1,241; p3 (2.217 tokens) 1,167. Sem regressao: o prefill tambem melhorou.

## Corretude
- C2 (cruzado grade contra ref): L2 maximo 8,47e-7 (limite 2,0e-6); abs maximo 1,26e-5 (limite 2,84e-5).
- C3: ids gerados iguais aos do ref nos quatro prompts, sem desvio (div_gap vazio).
- C4: VRAM de pico 12,257 GB (processo 12,242 GB), abaixo do teto nominal de 12,885 GB (12 GiB).
- A igualdade bit a bit com o ref era so relato: o grade difere do ref em posicoes isoladas (microbench: dn 13.777 posicoes, diferenca relativa maxima 1,72e-7; acc 1.733 posicoes, 1,89e-7). Dentro da tolerancia C2 declarada, que e experimental, nao garantia.

## Microbench (cadeia de 8 experts por token, 32 tokens, anel de 128 copias)
- Encadeada (a, so execucao): ref 104,0 us/token, grade 44,4 us/token.
- Um sync por operacao (b, como o motor): ref 310,3 us/token, grade 70,9 us/token.
- Lancamentos por token: ref 40, grade 4. O tempo de lancamento e espera (b menos a) cai de 206 para 26 us por camada; a execucao pura cai de 104 para 44 us.

## Leitura
O passo do motor caiu cerca de 34% so com o agrupamento. Somado a G12 (passo de 38,76 para 28,28 ms), o decode do p2 foi de 38,76 ms para 18,74 ms nesta etapa do motor (G9, G12 e G13), em v2a nos experts.

## Limites e pendencias
- Tres prompts de decode (p2, p4, p1) com 16 passos e o prefill do p3; os prompts continuam fixos. `experts.kernel` por fase nao e registrado, so o passo de parede.
- O padrao do agrupamento continua `ref` (chave `LASTRO_EXPERTS_GRADE`); a troca depende de decisao.
- A tabela de 192 bytes por camada e por token e copiada para o device a cada chamada; um buffer fixo no MoeRascunho e candidato a otimizacao futura.
- Revisao 265, P3 do rev-2: os controles `preparo` e `morte` do `mutantes-g13.sh` so falham se o chamador tambem definir G13_MUT_FORCA_FALHA_SUB ou G13_MUT_FORCA_MORTE. Nao afeta a prova por mutantes (61 de 61); registrado sem recongelar.
- Os dumps de p1 e p4 foram copiados para o computador da 5090 antes da janela (conferidos pelo DUMP-G13.sha256 nos dois lados).

Arquivos: `resultado-20261116-204717/` (g13.resumo.tsv, g13.passos.tsv, g13-micro.resumo.tsv, g13-micro.tsv, validade-g13.txt, analise-g13.txt).
