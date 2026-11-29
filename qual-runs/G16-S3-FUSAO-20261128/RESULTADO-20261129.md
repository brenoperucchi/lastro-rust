# Resultado da janela G16-S3-FUSAO (29/11/2026, 11:32 a 11:34)

Decisao pela regra congelada: **DECISAO: NENHUM** (analyzer rc 0, window rc 0, envelope rc 0). O G16 fecha pela opcao (c).

Execucao 20261129-113149-7d6ad83af6105715, pasta `resultado-20261129-113149`. Pretest valido antes (`resultado-pretest-20261129-113031`: hash do B igual ao do ref, 320 camadas fundidas, rc 0). Validade: VALIDA, rc 0, seguranca OK, veredito VALIDO. Strata estava `inactive` e voltou ao mesmo estado; GPU vazia e sem unidades `lastro-limite-*` depois.

Dados (64 passos, A B B A, 2 aquecimentos descartados, 6 medidos por variante por prompt; saida igual bit a bit ao ref em todos os pedidos: p2 0d479b789284caa2, p4 938b3ecefd5eb127):
- p2: ganho +0,663% do passo (cerca de 0,13 ms de ~19,1 ms), intervalo de 95% pareado NAO exclui zero a favor do B, ruido de A dentro de 1%.
- p4: ganho +0,676% do passo, intervalo NAO exclui zero, ruido de A dentro de 1%.
- Extrapolacao para os 11 lancamentos (menor ganho x 11/2): +3,645%, que o analisador rotula como extrapolacao e nao medicao.

Leitura honesta: a estimativa pontual (0,66%) cai no tamanho da faixa cinza 0,5 a 1,0%, mas nos dois prompts o intervalo inclui zero, entao nao e reproduzivel e a regra congelada classifica como NENHUM. A extrapolacao de 3,6% nao foi medida e nao e adotada. A regra nao foi relaxada depois de ver dados. Qualquer nova medicao (mais repeticoes ou a H2) seria uma decisao nova do coordenador e do Breno, fora desta unidade.
