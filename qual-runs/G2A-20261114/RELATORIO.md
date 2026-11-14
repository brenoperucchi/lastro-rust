# G2a: bloco de uma camada do Groot em CPU/F32 contra os dumps do llama.cpp (14/11/2026)

Código: `rust/moe-rt/src/qwen35.rs`. Testes: `rust/moe-rt/tests/qwen35_camadas.rs` (12 testes, todos ok com GROOT_GGUF e o dump do p1 presentes; sem eles cada teste imprime IGNORADO, e com `LASTRO_EXIGE_MODELOS=1` falham). Nada rodou em GPU.

## Método
- A entrada de cada camada vem do dump (`model.input_embed` ou o `l_out` anterior), nos 5 passos do p1 (prefill de 5 tokens, depois 4 decodes, posições 0..8). O erro é o de uma camada; o estado (GDN e KV) acumula entre os passos.
- Colunas: erro absoluto máximo, erro relativo ao maior |ref| do tensor, erro L2 relativo; máximos sobre tokens e passos (n = quantos tensores entraram).
- Dois modos: `ativacao F32` (caminho do motor, decisão do G1c) e `emulada` (reproduz o backend CPU do ggml: requantiza a ativação Q8_0 com `gemv_q8_0_emulado`, KV em F16, flash attention F16, produtos F32 e funções do ggml, tinyBLAS por lote; revisto no G2b, ver abaixo). O modo emulado precisa receber o lote da referência (`Camada::usa_lote_emulado`: 5 no prefill, 1 nos decodes), o que o teste faz a cada passo. Ele serve de teste de arquitetura contra o llama.cpp; a parcela de quantização isolada NÃO é medida por ele (ver o RELATORIO do G2b).
- Critério numérico: não existe (`criterio.txt` ausente). Os testes só reprovam por NaN/Inf, formato, conjunto de experts diferente do dump (exceto, só no modo F32, quando cada id da diferença simétrica fica a menos de 2e-4 da fronteira entre o 8o e o 9o na probabilidade do meu roteador; isso é registrado como DIVERGENCIA-QUASE-EMPATE, é regra provisória do teste e não tolerância final; um caso contrário está em `quase_empate_so_vale_para_ids_trocados_na_fronteira`). Nos tokens de conjunto trocado, o shared expert é medido sempre e a saída total da FFN entra na categoria `ffn_out(conjunto trocado)`, sem o teto de sanidade (um expert diferente muda a saída por construção; camadas 0 e 20 no passo 4 token 0: L2 relativo de 1,3e-1 e 1,2e-1) e um teto de sanidade de L2 de 5%, que pega algoritmo errado e não é tolerância.

## Resultados (erros máximos medidos)
```
# camada 0 (ativacao F32, caminho do motor)
0	attn_norm	0.000e0	0.000e0	0.000e0	9
0	attn_output(gdn cru)	1.088e-3	3.091e-3	2.314e-3	9
0	attn_post_norm	1.173e-1	1.411e-2	3.749e-2	9
0	attn_residual	1.681e-3	3.382e-3	2.474e-2	9
0	conv_state_last	9.170e-2	2.947e-3	3.158e-3	5
0	ffn_moe_weights	1.879e-3	1.992e-2	1.450e-2	8
0	ffn_moe_weights_norm	4.450e-3	1.737e-2	1.338e-2	8
0	ffn_out	1.109e-3	1.906e-2	2.154e-2	8
0	ffn_out(conjunto trocado)	1.967e-3	9.448e-2	1.310e-1	1
0	ffn_shexp_gated	1.009e-3	2.762e-2	2.829e-2	9
0	l_out	2.443e-3	5.450e-3	3.225e-2	9
0	linear_attn_out	1.681e-3	4.238e-3	3.292e-2	9
0	new_state	4.492e-2	3.718e-3	3.841e-3	5
# camada 0 (ativacao Q8_0 emulada como o ggml)
0	attn_norm	0.000e0	0.000e0	0.000e0	9
0	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
0	attn_post_norm	0.000e0	0.000e0	0.000e0	9
0	attn_residual	0.000e0	0.000e0	0.000e0	9
0	conv_state_last	0.000e0	0.000e0	0.000e0	5
0	ffn_moe_weights	0.000e0	0.000e0	0.000e0	9
0	ffn_moe_weights_norm	0.000e0	0.000e0	0.000e0	9
0	ffn_out	0.000e0	0.000e0	0.000e0	9
0	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
0	l_out	0.000e0	0.000e0	0.000e0	9
0	linear_attn_out	0.000e0	0.000e0	0.000e0	9
0	new_state	0.000e0	0.000e0	0.000e0	5
# camada 20 (ativacao F32, caminho do motor)
20	attn_norm	0.000e0	0.000e0	0.000e0	9
20	attn_output(gdn cru)	8.092e-4	8.390e-3	7.326e-3	9
20	attn_post_norm	2.946e-2	3.852e-3	5.546e-3	9
20	attn_residual	6.690e-3	5.105e-3	4.340e-3	9
20	conv_state_last	5.130e-2	2.838e-3	5.556e-3	5
20	ffn_moe_weights	1.012e-3	8.771e-3	7.367e-3	8
20	ffn_moe_weights_norm	2.721e-3	8.150e-3	7.255e-3	8
20	ffn_out	4.823e-3	5.030e-2	1.598e-2	8
20	ffn_out(conjunto trocado)	8.813e-3	2.289e-2	1.216e-1	1
20	ffn_shexp_gated	4.318e-3	4.134e-2	1.840e-2	9
20	l_out	8.700e-3	7.889e-3	3.370e-2	9
20	linear_attn_out	6.690e-3	2.390e-2	2.777e-2	9
20	new_state	3.578e-2	6.046e-3	8.265e-3	5
# camada 20 (ativacao Q8_0 emulada como o ggml)
20	attn_norm	0.000e0	0.000e0	0.000e0	9
20	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
20	attn_post_norm	0.000e0	0.000e0	0.000e0	9
20	attn_residual	0.000e0	0.000e0	0.000e0	9
20	conv_state_last	0.000e0	0.000e0	0.000e0	5
20	ffn_moe_weights	0.000e0	0.000e0	0.000e0	9
20	ffn_moe_weights_norm	0.000e0	0.000e0	0.000e0	9
20	ffn_out	0.000e0	0.000e0	0.000e0	9
20	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
20	l_out	0.000e0	0.000e0	0.000e0	9
20	linear_attn_out	0.000e0	0.000e0	0.000e0	9
20	new_state	0.000e0	0.000e0	0.000e0	5
# camada 3 (ativacao F32, caminho do motor)
3	attn_norm	0.000e0	0.000e0	0.000e0	9
3	attn_output(apos wo)	3.335e-3	2.380e-2	1.707e-2	9
3	attn_post_norm	2.916e-2	4.174e-3	7.840e-3	9
3	attn_residual	3.335e-3	2.855e-3	4.351e-3	9
3	ffn_moe_weights	1.096e-3	1.182e-2	7.882e-3	9
3	ffn_moe_weights_norm	2.156e-3	1.024e-2	7.655e-3	9
3	ffn_out	2.483e-3	1.839e-2	1.655e-2	9
3	ffn_shexp_gated	2.473e-3	3.497e-2	1.761e-2	9
3	l_out	3.617e-3	3.760e-3	7.177e-3	9
# camada 3 (ativacao Q8_0 emulada como o ggml)
3	attn_norm	0.000e0	0.000e0	0.000e0	9
3	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
3	attn_post_norm	0.000e0	0.000e0	0.000e0	9
3	attn_residual	0.000e0	0.000e0	0.000e0	9
3	ffn_moe_weights	0.000e0	0.000e0	0.000e0	9
3	ffn_moe_weights_norm	0.000e0	0.000e0	0.000e0	9
3	ffn_out	0.000e0	0.000e0	0.000e0	9
3	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
3	l_out	0.000e0	0.000e0	0.000e0	9
# MoE isolada (camadas 11 e 39)
11	ffn_moe_weights	1.341e-7	9.121e-7	7.614e-7	9
11	ffn_moe_weights_norm	2.384e-7	7.457e-7	6.994e-7	9
11	ffn_out	1.102e-3	1.514e-2	1.902e-2	9
11	ffn_shexp_gated	1.197e-3	5.101e-2	1.390e-2	9
39	ffn_moe_weights	3.912e-8	1.112e-6	8.528e-7	5
39	ffn_moe_weights_norm	2.235e-7	1.293e-6	8.066e-7	5
39	ffn_out	1.842e-2	3.836e-3	7.287e-3	5
39	ffn_shexp_gated	1.446e-2	4.446e-3	7.529e-3	5
```

## Leitura
- Modo emulado (camadas 0, 3 e 20, com todas as emulações do G2b): **erro 0 em todos os operadores, nos 5 passos** (GDN, atenção, roteador, shared expert, estados, `l_out`), ids do top-8 todos iguais. Isso valida a recorrência, a convolução, as normas, a porta, a atenção, o roteador e o shared expert contra o fonte. Registro histórico: a primeira versão deste relatório tinha o emulado em 1e-7 a 2e-6 nas GDN e em 2e-4 abs na atenção, sem causa provada; o G2b explicou e fechou esse resíduo emulando a flash attention F16 do ggml (acumulador VKQ em F16), o `vec_dot`/`mad` F32 com FMA, o `silu`/`exp`/softmax polinomiais do ggml e o tinyBLAS por lote. O que separa o F32 do emulado é o desvio total entre o motor F32 e o backend CPU do ggml; não é só a requantização da ativação.
- Modo F32 (caminho do motor), tokens com o mesmo conjunto de experts: L2 relativo por operador de 1e-3 a 3,7e-2 nas camadas GDN (nos dois tokens de conjunto trocado, `ffn_out(conjunto trocado)` tem L2 de 1,3e-1 na camada 0 e 1,2e-1 na 20, categoria à parte) (`attn_post_norm` da camada 0: 3,7e-2; `l_out` 3,2e-2 e 3,4e-2), 7e-3 a 1,7e-2 na camada de atenção. As saídas absolutas ficam em 1e-3 a 1e-2 sobre valores de escala 0,1 a 1.
- Atenção (camada 3), modo emulado: erro 0 (`attn_output` e `l_out`). Histórico: eram 2e-4 abs antes da emulação da flash attention F16 (hipótese do acumulador `VKQ16` em F16, confirmada pelo G2b).
- Roteamento: no modo F32, 2 divergências de conjunto, as duas em quase-empate e as duas no passo 4 token 0: camada 0 (meu id 0 contra o 119 do dump, margem 8o-9o minha 4,0e-5) e camada 20 (113 contra 77, margem 7,0e-5). Também 1 troca só de ordem na camada 0 e 1 na camada 3. No modo emulado, nenhuma divergência de conjunto. Quase-empates com ids iguais ocorrem em várias camadas (margens 3e-6 a 1e-4), listados nos AVISOS da saída.
- Camada 39 (MoE isolada, 5 passos): ok; `ffn_out` abs 1,8e-2 sobre valores grandes (rel 3,8e-3).
- Continuidade (camadas 0 e 3): resultado e estado final bit a bit iguais para os fatiamentos [5], [2,3], [1,1,1,1,1], [4,1], com 1 e 4 threads, depois de `reset` (igual a estado novo) e com clone do estado no meio.

## Observações por camada (diagnóstico; NÃO são fonte de tolerância)
- O p1 foi consumido aqui como caso de calibração (desenvolvimento por camada). p2 e p3 ficam reservados como casos finais; o p1 não serve de validação do G2.
- O critério do G2 sai da fórmula da seção 3 do plano: ruído (i) medido na janela da 3080 Ti com `--no-op-offload` e (ii)(b) medido de ponta a ponta, fixados em `criterio.txt` antes de qualquer rodada sobre p2 e p3. Os números por camada deste relatório entram só como sanidade e ordem de grandeza local de (ii).
- Modo emulado (teste de arquitetura): hoje 0 nas camadas 0, 3 e 20 (p1, esta CPU e este build). Os testes seguem só com os tetos de sanidade; nenhum limite derivado destes números.

## Divergências entre o fonte do llama.cpp e o dump
- Nenhuma no algoritmo do GDN, da MoE e do roteamento. Pontos que o fonte define e o código segue: cabeça `h % 16` de q/k para a de v (ladrilhado), norma L2 `x/sqrt(sum+eps)`, softmax sobre os 128 antes do top-k e renormalização depois, sem `expert_weights_scale`.
- RoPE: assumi posições t/h/w iguais e a extra 0 (texto). Confirmado no fonte: `llama-batch.cpp:142-155` expande o token de texto para `[p, p, p, 0]` no M-RoPE, que é o que o código faz.
- O dump de `ffn_moe_weights` vem na ordem do top-k do llama.cpp; o teste alinha pelo id quando o conjunto é igual.

## O que ficou sem fazer
- Camadas fora de 0, 3, 11 (só MoE), 20 e 39 (só MoE); não rodei as 40. p2 e p3 não usados (o p3 só tem l_out e roteamento). Camada 39 inteira no prefill (só 1 token no dump).
- (Resolvido no G2b) Emulação do acumulador F16 da atenção do llama.cpp; o estado de `flash_attn` da referência foi registrado no G2b (auto, resolvido para enabled, KV F16).
- KV cache em F32 (o llama.cpp usa F16 por padrão): decisão pendente para o orçamento de memória e o contexto longo; a decisão (d) cobre só a ativação do produto Q8_0.
- MoE só sequencial por expert (sem paralelismo por expert); sem otimização de desempenho nem medida de tempo.
- Nenhuma geração nem modelo inteiro, como pedido.

## Como rodar
`cd rust/moe-rt && . <env-g1.sh> && CUDA_VISIBLE_DEVICES= cargo test --release --test qwen35_camadas -- --nocapture` (o dump do p1 vem de `G1_DUMP_P1` ou de `$TMPDIR/g1-p1`).
