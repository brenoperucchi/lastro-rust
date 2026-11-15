# G6: perfil do Lastro na RTX 5090, relatório

Uma janela (19:37 a 19:50, 776 s, rc=0), critério v3 (`CRITERIO.md` ac07109c…), commit f1a3856, revisões 244 a 246 (APPROVE x2 na 246). Envelope `janela-gpu-strata.sh`; Strata religado (active). Orçamento nominal de 12 GiB mantido (decisão do Breno). Perfis base (7 pedidos) e p3 (4 pedidos), ambos VALIDO e PASSA. Resultado em `resultado-20261115-193717/`. Medida, não aprovação.

Nota de registro (P3 do rev-2 na 246): a nota v3 do PLANO lista `tests/perfil_g6.rs` (aab583d7…) entre os hashes substituídos, mas o arquivo não mudou.

## O que a medida mostra

1. O primeiro pedido (descartado) é a cache de experts fria. Base: prefill 4,98 tok/s e decode 11,0. Do segundo pedido em diante (cache quente): prefill 14,6 e decode 18,9. A G5 (5,16 e 11,45) mediu o pedido frio; por isso parecia abaixo da 3080 Ti. Com cache quente o decode da 5090 (18,9) é igual ao da 3080 Ti (18,88): o decode não depende da geração da placa.
2. Decode (cache quente, 848 ms por 16 passos, 53 ms/passo, copia de experts ~0): kernels dominam. Execução de kernel estimada 552 ms (65%) a 634 ms (75%, limite superior), lançamento e espera 183 a 265 ms (22 a 31%), CPU marcada <1%, não atribuído 2,8%. Maior item: kernel de experts 43,6%; depois gdn_proj 18,4%, lm_head 6,3%.
3. Prefill token a token (cache quente), base: 68 ms/token. cache_pedir 26% e cache_memcpy 23% (cópia do mmap para o staging fixado), kernel de experts 34%, gdn_proj 14%. h2d assíncrono só 0,5%. p3 (um pedido por modo): cache_pedir 37%, memcpy 34%, kernel de experts 29%. Dominância R3 no prefill do p3: "distribuído" (nenhum grupo passa de 40%); no base, "kernel" dominante.
4. memcpy do mmap para o staging é o maior trecho do cache: p3 transferiu 765 GB de misses em 59,9 s de memcpy (~12,8 GB/s). Todos os misses do pedido quente são bypass (o cache sem despejo não aceita mais experts).
5. Overhead da sonda: parede 1,004; eventos 1,055 a 1,080. R2 (não atribuído) 2 a 3%: decomposição completa.

## Limites (o que NÃO se conclui)

n pequeno (base 2 pedidos por modo, p3 1), sem barra de erro. A execução pura do kernel é só estimada (`ker − lanç`), não medida. Os números do decode são em 16 passos. Nada aqui diz o que ganharia com cache maior (teto de 12 GiB mantido, não liberado).

## Leitura para a próxima unidade (hipóteses a testar, não resultado)

Prefill é caro por ser token a token: cada token recopia os experts (cópia do host = ~50-70% do tempo no p3), então prefill em lote amortiza a cópia. A cópia em si gasta mais em memcpy de CPU do que em DMA: dá para testar registrar/fixar o mmap e copiar direto. O decode é de kernel: 3.340 operações por token com sincronização, candidatos são fusão de kernels, CUDA graphs e kernels de matvec Q8_0 mais rápidos.
