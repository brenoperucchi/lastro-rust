# G6: perfil do Lastro na RTX 5090, relatório

Uma janela (19:37 a 19:50, 776 s, rc=0), critério v3 (`CRITERIO.md` ac07109c…), commit f1a3856, revisões 244 a 246 (APPROVE x2 na 246). Envelope `janela-gpu-strata.sh`; Strata religado (active). Orçamento nominal de 12 GiB mantido (decisão do Breno). Perfis base (7 pedidos) e p3 (4 pedidos), ambos VALIDO e PASSA. Resultado em `resultado-20261115-193717/`. Medida, não aprovação.

Nota de registro (P3 do rev-2 na 246): a nota v3 do PLANO lista `tests/perfil_g6.rs` (aab583d7…) entre os hashes substituídos, mas o arquivo não mudou.

## O que a medida mostra

1. O primeiro pedido (descartado) é a cache de experts fria. Base: prefill 4,98 tok/s e decode 11,0. Do segundo pedido em diante (cache quente): prefill 14,6 e decode 18,9. A G5 (5,16 e 11,45) mediu o pedido frio; por isso parecia abaixo da 3080 Ti. Com cache quente o decode da 5090 (18,9) é igual ao da 3080 Ti (18,88): o decode não depende da geração da placa.
2. Decode (cache quente, 848 ms por 16 passos, 53 ms/passo, copia de experts ~0): kernels dominam. Execução de kernel estimada 552 ms (65%) a 634 ms (75%, limite superior), lançamento e espera 183 a 265 ms (22 a 31%), CPU marcada <1%, não atribuído 2,8%. Maior item: kernel de experts 43,6%; depois gdn_proj 18,4%, lm_head 6,3%.
3. Prefill token a token (cache quente), base: 68 ms/token. A cópia de experts inteira é `cache_pedir` (26% do token no base, 37% no p3), que é INCLUSIVO: já contém o `cache_memcpy` (23% e 34%), o `cache_h2d` e as esperas. Não somar os dois. Kernel de experts 34% (base) e 29% (p3), gdn_proj 14% e 12%. p3 (um pedido por modo): dominância R3 no prefill "distribuído" (nenhum grupo passa de 40%); no base, "kernel" dominante. Correção registrada em 15/11 (consultas lastro-rust-8): a primeira versão deste relatório e a mensagem de FIM somaram `cache_pedir` com `cache_memcpy` e disseram 49% e 71%; o correto é 26% e 37%.
4. O `memcpy` do mmap para o staging é a maior parte da cópia: no p3 foram 765 GB de misses em 59,9 s de memcpy (~12,8 GB/s, vazão efetiva de uma thread, não prova de saturação da RAM). O `cache_h2d` (0,5%) cronometra só a submissão assíncrona, não a duração do DMA. Todos os misses do pedido quente são bypass (o cache sem despejo enche cedo no prefill); o decode já usa LRU, e a simulação G3a mostrou que trocar a política não é automaticamente melhor.
5. Overhead da sonda: parede 1,004; eventos 1,055 a 1,080. R2 (não atribuído) 2 a 3%: decomposição completa.

## Limites (o que NÃO se conclui)

n pequeno (base 2 pedidos por modo, p3 1), sem barra de erro. A execução pura do kernel é só estimada (`ker − lanç`), não medida. Os números do decode são em 16 passos. Nada aqui diz o que ganharia com cache maior (teto de 12 GiB mantido, não liberado).

## Leitura para a próxima unidade (hipóteses a testar, não resultado)

Decisão técnica (exec, com a consulta lastro-rust-8, rev-1 e rev-2 concordam): ordem C, depois A, depois B, dentro do teto de 12 GiB. Primeiro um microbench do `gemv_q8` atual na 5090 (banda efetiva por forma real, com e sem sync), com critério congelado antes; se o kernel estiver longe da banda, a unidade 1 é um `gemv_q8` v2 (mais ocupação e bytes em voo, mesma assinatura e numérica). Prefill em lote (A) vem em seguida; a cópia sem memcpy de CPU e a política de cache (B) depois, com replay do traço. Não se conclui ganho previsto: só ordem de grandeza. Execução de kernel só estimada (`ker − lanç`); a igualdade do decode entre 5090 e 3080 Ti é compatível com kernel limitado por latência, mas não prova independência da geração da GPU.
