# G2b: modelo completo do Groot em CPU contra o dump do p1 do llama.cpp (14/11/2026, revisto com o modo emulado fechado)

Código: `rust/moe-rt/src/qwen35_modelo.rs` (mais uma linha em `lib.rs`) e, só no modo emulado e em `forward_camada_isolada`, `rust/moe-rt/src/qwen35.rs`. Testes: `rust/moe-rt/tests/qwen35_modelo.rs`, **8 testes, todos ok** com GROOT_GGUF e o dump do p1 (sem eles cada teste imprime IGNORADO; `LASTRO_EXIGE_MODELOS=1` os transforma em falha). `tests/qwen35_camadas`: **12 testes ok** depois da mudança em `qwen35.rs`; `--lib quant`: 8 ok. Nada rodou em GPU.

## Ressalvas
- O p1 foi caso de DESENVOLVIMENTO/calibração (e agora também o caso em que o modo emulado foi ajustado até fechar). p2 e p3 não foram lidos nem usados; continuam sendo os casos finais, e a emulação só pode ser dada como validada se fechar neles sem novo ajuste.
- **Nenhuma tolerância foi derivada.** O modo emulado dá erro exatamente 0: os testes dele afirmam igualdade (bit a bit), que não é tolerância. Vale para esta CPU (Ryzen 9 5950X, AVX2/FMA/F16C, sem AVX-512) e para o build de referência (GGML_NATIVE, GCC 16.2). Os tetos do caminho F32 são de SANIDADE (L2 < 0,5; roteamento divergindo em menos da metade dos tokens-camada) e a regra provisória de quase-empate (margem do llama.cpp < 0,1 para aceitar troca de argmax) só vale para o caminho F32. **A margem de 0,1 e o teto L2 de 0,5 foram escolhidos DEPOIS de ver o p1: valem só como sanidade de desenvolvimento e ficam FORA do `criterio.txt`.**
- O caminho F32 do motor NÃO mudou (os números dele são idênticos aos da primeira versão deste relatório).
- Os números do modo emulado do G2a (`G2A-20261114/RELATORIO.md`, 6e-7, 2e-4 etc.) foram feitos antes destas correções e ficam superados; `qwen35_camadas` continua passando porque só tem tetos de sanidade.

## (2) Estado de flash attention da referência
O `g1-dump` não imprime as linhas de contexto no nível de log padrão (a saída dele só traz avisos). Com o `llama-completion` do MESMO build de referência (`LASTRO_REF_BUILD`), o mesmo modelo, `-ngl 0 -c 4096 -b 4096 -ub 4096`, prompt p1, `-n 1 -no-cnv -v` (uma execução curta, sem tocar na identidade do G-1):
```
llama_context: flash_attn            = auto
resolve_fused_ops: Flash Attention enabled
llama_kv_cache:        CPU KV buffer size =    80.00 MiB
```
O grafo tem nós `FLASH_ATTN_EXT` (140 nas linhas de depuração) e o KV de 80 MiB para 4096 posições confere com K e V em F16 (10 camadas de atenção, 2 cabeças KV, 256 dimensões). Ou seja, flash attention LIGADA (auto resolvido para enabled), KV F16, e o caminho é `ggml_compute_forward_flash_attn_ext_f16` (acumulador F32 de S, VKQ em F16 porque V é F16). Com 5 ou 9 tokens e `n_kv` menor que 512, vale `one_chunk` (não o split-KV nem o tiled, que exigem `n_kv >= 512` e `N >= 64`). Ainda: o log da execução também mostra `fused DeepSeek V4 HC` habilitado (irrelevante para o Groot); não aparece linha de GDN fundido no nível `I`, mas o fonte usa `ggml_compute_forward_gated_delta_net` no CPU (que o dump confirma).

## (1) Teacher forcing no emulado, 40 camadas (`g_teacher_forcing_emulado_nas_40_camadas`)
Cada camada recebe o `l_out` do dump da anterior (ou `model.input_embed`) nos 5 passos do p1, com o estado dela. ANTES das emulações novas (só o modo emulado com o K/V em F16 que já existia):
- **As 10 de atenção** (3, 7, ..., 39): L2 de `l_out` entre 2,3e-3 e 3,5e-3 (abs 4e-4 a 5,1e-3; camada 39 abs 3,3e-2), `attn_output` da camada 3 em 2,0e-3 e da 7 em 2,7e-3.
- **As 30 GDN+MoE NÃO ficaram todas em ~1e-6**: 15 delas em 1e-7, 6 (0, 8, 9, 10, 28, 30) em 1,8e-6 a 1,3e-5, e 9 em 1,4e-4 a 1,4e-3 (camadas 2, 4, 5, 13, 16, 22, 25, 26, 33). O erro vinha, portanto, das duas famílias. Nas GDN com erro, `attn_output` (GDN cru) e `new_state` já estavam em ~1e-7 e o erro aparecia em `ffn_shexp_gated`/`ffn_out` (L2 1e-3 a 5e-3) e em `attn_residual` (1e-5): o mixer vinha com 1 ulp de diferença e uma requantização Q8_0 da ativação caía do outro lado de um arredondamento (a quantização é descontínua), o que ampliava o ruído.
DEPOIS (resultado atual): **todas as 40 camadas, GDN e atenção, e todos os operadores internos comparados (attn_output, attn_residual, attn_post_norm, ffn_shexp_gated, ffn_out, new_state, conv_state_last): erro exatamente 0**. Ver as 300 linhas `TF ...` do TSV.

## (3) Emulação do ggml no modo emulado (o que foi implementado, por que, e o efeito medido)
Fonte lido: `ggml-cpu/ops.cpp`, `vec.h`, `vec.cpp`, `simd-mappings.h`, `unary-ops.cpp`, `llamafile/sgemm.cpp`, `ggml-cpu.c`. Tudo só quando o modo emulado está ligado (`kv_f16`), nenhuma mudança no caminho F32.
1. **Flash attention F16** (`fa_f16_ggml`): Q convertido para F16, `ggml_vec_dot_f16` AVX2 (4 acumuladores de 8 lanes, `fmadd`, redução x0+=x2, x1+=x3, x0+=x1, metades e dois `hadd`), softmax online com VKQ em F16 (`vec_scale_f16`/`vec_mad_f16`: conta em F32, arredonda para F16 a cada passo), S em F32, divisão final. Efeito: `attn_output` da camada 3 de 2,0e-3 (L2) para **0 exato**; `l_out` das 10 camadas de atenção em TF de ~3e-3 para 0. Resposta à pergunta: sim, cai (a ~1e-6 que se esperava foi a 0).
2. **GDN**: o fonte usa `ggml_vec_dot_f32` (4x8 lanes com FMA, não os 8 acumuladores sem FMA que o G2a tinha) e `ggml_vec_mad_f32` com FMA (`dot_f32_ggml` e `mul_add`). `ggml_silu` vetorial é o polinômio `ggml_v_expf` do AVX2 (`expf_ggml`, `silu_ggml`), não o `expf` da libm; aplicado em conv, gate do GDN, SwiGLU dos experts e do shared expert.
3. **Produtos F32 (alpha, beta, roteador)**: o llamafile/tinyBLAS só atua com `n >= 2` e `m % 4 == 0`. No prefill de 5 tokens vale `dot_tinyblas` (1 acumulador de 8 lanes, `fmadd`, `hsum`); no decode de 1 token, `ggml_vec_dot_f32`. Por isso o emulado precisa saber o **lote** em que a referência processou (`usa_lote_emulado`; `Modelo::avanca` usa `ids.len()`). Na ÚLTIMA camada do prefill, o llama.cpp corta para os tokens de saída antes da FFN, então o roteador dela usa lote 1 (`usa_lote_ffn_emulado`).
4. **Softmax do roteador**: `ggml_vec_soft_max_f32` (blocos de 8 com `expf_ggml`, soma por bloco em F32 e total em F64) e a soma dos 8 pesos em F64 (`sum_rows`), em vez de `exp` da libm e soma em F32 (`softmax_ggml`).
5. Medidas que NÃO ajudaram e foram desfeitas: FMA no `ssm_conv` (o `new_state` piorou: o `ssm_conv` do ggml soma em sequência, sem FMA); `softplus` com `logf(1+expf)` (o CPU usa `log1pf(expf(x))`, que era o que o código já fazia). Para achar o último desvio usei um dump extra do g1-dump (só nomes de intermediários da camada 2, em pasta de trabalho, fora do repositório): conv, z, alpha, beta, gate e `attn_output`; alpha, beta e gate eram o que diferia, e fecharam com os itens 3 e 5.
Mudanças em `qwen35.rs`: campos `lote` e `lote_ffn` e os métodos `usa_lote_emulado`/`usa_lote_ffn_emulado`; `mv_f32_m`/`mv_f32_lote`; ramos `if self.kv_f16` nas contas acima; funções `fa_f16_ggml`, `dot_f16_ggml`, `dot_f32_ggml`, `dot_tinyblas`, `expf_ggml`, `silu_ggml`, `softmax_ggml`; mais registros de traço `lastro.*` extras (só quando há traço) que viraram sobra de depuração e podem ser removidos. `qwen35_modelo.rs` ganhou `forward_camada_isolada`, `usa_lote_emulado`, `camada_eh_gdn` (diagnóstico).

## Ponta a ponta no emulado, antes e depois
- ANTES (só flash attention ainda não emulada): L2 de `l_out` crescendo de 1e-7 (camada 0) a 5,1e-2 (camada 19) e 6,7e-2 (38); logits L2 5,0e-2 no passo 0 e argmax do passo 0 trocado (264 contra 11751); roteamento 38 de 356 divergentes.
- DEPOIS FINAL: `l_out` das 40 camadas, `result_norm` e `result_output` (logits): **erro 0 em todos os 5 passos**; roteamento 0 de 356 tokens-camada com conjunto diferente (mesma regra de 2e-4 reportada: 0 fora); `embedding` 0.
- Passo 0 no emulado: **argmax igual (11751)**, margem 1o-2o do motor 0,0423 (igual à do llama.cpp, 0,0423); passo 1 argmax 13 margem 0,0607. Geração greedy emulada (`c2_...`): [11751, 13, 198, 32], idêntica ao llama.cpp, sem precisar da regra de quase-empate.
- No caminho F32 (que não mudou): o passo 0 continua divergindo (264 contra 11751) em quase-empate (margem do llama.cpp 0,042) e a geração dá [264, 3177, 421, 682]; roteamento 81 de 356 divergentes (50 fora da regra de 2e-4). Em F32 o desvio ponta a ponta é L2 3,8e-2 a 6,3e-2 nos logits. A atribuição desse desvio está na seção seguinte (não é só requantização).
- Tempo por token do emulado: 0,38 a 0,43 s (era 0,26 a 0,31 s; as contas explícitas de FMA e `mul_add` por lane o deixaram mais lento); F32 ~0,09 a 0,12 s por token. Pico de memória medido em 19,82 GB (RSS máximo, `getrusage`, porque `/usr/bin/time` não existe nesta máquina).

## Parcela (ii)(b) ponta a ponta: o que está demonstrado e o que NÃO foi medido
**Fatos demonstrados (p1, esta CPU e este build):**
- emulado contra llama.cpp = 0 (bit a bit) em `l_out` das 40 camadas, `result_norm` e logits, nos 5 passos, com 0 divergências de roteamento;
- motor F32 contra emulado = desvio agregado medido: L2 de 3,8e-2 a 6,3e-2 nos logits, até 1,2e-1 em `l_out` de camadas do meio, 81 trocas de expert (50 fora da regra de 2e-4, margem 8o-9o até 3,1e-3) e troca do 1o token no passo 0 (quase-empate de 0,0423). A razão emulado/F32 é 0 em todas as linhas do bloco `razao` do TSV porque o numerador é 0.

Esse número é o **desvio total entre o motor F32 e a emulação do backend CPU do ggml**, uma mistura de: requantização Q8_0 da ativação no produto, KV em F16, flash attention F16 (acumulador VKQ em F16), FMA e ordem dos produtos F32 do GDN, `silu`/`exp`/softmax polinomiais do ggml e tinyBLAS por lote.

**Atribuição NÃO isolada:** quanto desse desvio vem de cada componente não foi medido. Em particular, **a parcela isolada de requantização da ativação é NÃO medida** e este relatório não a atribui ao desvio total. O que se mostrou (teacher forcing) é que, com o resto do backend CPU emulado, uma requantização que cai do outro lado de um arredondamento amplifica ruído de 1 ulp; isso é um mecanismo, não uma fração.

**Comparação controlada que mediria a parcela de requantização:** dois modos que partilhem exatamente os mesmos ramos de GDN, KV em F16, atenção F16 e funções (`dot_f32_ggml`, `silu_ggml`, `softmax_ggml`, tinyBLAS por lote), diferindo só na política da ativação no produto Q8_0 (`gemv_q8_0` com a ativação em F32 contra `gemv_q8_0_emulado` com a ativação requantizada), ambos comparados ao dump do p1 ponta a ponta e em teacher forcing. A diferença entre os dois seria a parcela de requantização; as outras (KV F16, flash attention, funções) se medem alternando um ramo de cada vez. Não implementada nesta entrega.

## Roteamento (regra de 2e-4)
- Emulado: 0 divergências em 356 tokens-camada. F32: 81 (31 dentro da regra, 50 fora, margem 8o-9o máxima 3,1e-3).

## Geração greedy (N=4)
- F32: motor [264, 3177, 421, 682]; llama.cpp [11751, 13, 198, 32]; diverge no passo 0 em quase-empate (aceito pela regra provisória, margem 0,0423 do llama.cpp).
- Emulado: [11751, 13, 198, 32], igual.

## Continuidade, reset e erros (teste d) e teste e (`e_modo_emulado_liga_e_volta_ao_f32`)
Como antes: `avanca([a,b,c])` = `avanca([a])` + `avanca([b,c])` bit a bit nos logits, depois de `reset` e nos fatiamentos [2,3], [1x5], [4,1]; entrada vazia e id fora do vocabulário dão `Err` sem mexer no estado. O teste e (`e_modo_emulado_liga_e_volta_ao_f32`, antes com outro nome: não compara contagens de threads, só liga e desliga o modo emulado) liga e desliga o modo emulado e volta ao F32 idêntico. Atenção: no modo emulado a continuidade depende do lote (o prefill de N tokens e N decodes não são equivalentes bit a bit, como na referência).

## Tabela (idêntica a `erros-medidos.tsv`, gerada com `--test-threads=1`)
Colunas: camada/operador, erro absoluto máximo, relativo ao maior |ref|, L2 relativo, n. Linhas `L..` em cada bloco: `l_out` ponta a ponta; `TF L.. GDN|ATN`: teacher forcing por operador.
```
# modelo completo, ativacao F32 (caminho do motor)
L00	l_out	2.443e-3	5.450e-3	3.225e-2	9
L01	l_out	4.567e-3	6.579e-3	2.739e-2	9
L02	l_out	5.478e-3	5.706e-3	2.488e-2	9
L03	l_out	6.688e-3	9.304e-3	4.935e-2	9
L04	l_out	1.313e-2	1.795e-2	6.093e-2	9
L05	l_out	1.562e-2	1.784e-2	7.978e-2	9
L06	l_out	2.459e-2	1.804e-2	7.014e-2	9
L07	l_out	2.584e-2	2.350e-2	7.951e-2	9
L08	l_out	2.718e-2	2.457e-2	8.554e-2	9
L09	l_out	2.492e-2	3.055e-2	9.618e-2	9
L10	l_out	8.728e-2	5.358e-2	8.842e-2	9
L11	l_out	8.768e-2	3.284e-2	1.044e-1	9
L12	l_out	8.874e-2	3.400e-2	1.023e-1	9
L13	l_out	8.850e-2	6.194e-2	9.669e-2	9
L14	l_out	8.935e-2	4.750e-2	9.449e-2	9
L15	l_out	8.855e-2	3.288e-2	9.938e-2	9
L16	l_out	8.891e-2	4.262e-2	9.712e-2	9
L17	l_out	8.854e-2	3.247e-2	1.024e-1	9
L18	l_out	8.868e-2	2.932e-2	1.046e-1	9
L19	l_out	8.867e-2	3.143e-2	1.140e-1	9
L20	l_out	8.868e-2	5.754e-2	1.244e-1	9
L21	l_out	8.891e-2	3.626e-2	1.223e-1	9
L22	l_out	1.007e-1	2.964e-2	1.175e-1	9
L23	l_out	1.020e-1	2.665e-2	1.172e-1	9
L24	l_out	1.035e-1	3.780e-2	1.167e-1	9
L25	l_out	1.030e-1	2.923e-2	1.226e-1	9
L26	l_out	1.049e-1	3.275e-2	1.212e-1	9
L27	l_out	1.047e-1	3.492e-2	1.218e-1	9
L28	l_out	1.059e-1	3.272e-2	1.071e-1	9
L29	l_out	1.069e-1	2.534e-2	9.999e-2	9
L30	l_out	1.119e-1	2.373e-2	9.459e-2	9
L31	l_out	1.244e-1	7.973e-2	1.066e-1	9
L32	l_out	1.053e-1	6.723e-2	1.018e-1	9
L33	l_out	1.241e-1	6.517e-2	9.248e-2	9
L34	l_out	1.558e0	1.190e-1	1.047e-1	9
L35	l_out	1.793e-1	8.334e-2	8.297e-2	9
L36	l_out	1.049e-1	4.444e-2	9.084e-2	9
L37	l_out	1.133e-1	3.216e-2	9.491e-2	9
L38	l_out	3.372e-1	1.900e-2	7.527e-2	9
L39	l_out	2.431e-1	5.229e-2	7.350e-2	5
embedding	0.000e0	0.000e0	0.000e0	9
result_norm	7.349e-1	2.310e-2	6.418e-2	5
result_output	7.490e-1	5.413e-2	6.330e-2	5
# modelo completo, ativacao Q8_0 emulada como o ggml
L00	l_out	0.000e0	0.000e0	0.000e0	9
L01	l_out	0.000e0	0.000e0	0.000e0	9
L02	l_out	0.000e0	0.000e0	0.000e0	9
L03	l_out	0.000e0	0.000e0	0.000e0	9
L04	l_out	0.000e0	0.000e0	0.000e0	9
L05	l_out	0.000e0	0.000e0	0.000e0	9
L06	l_out	0.000e0	0.000e0	0.000e0	9
L07	l_out	0.000e0	0.000e0	0.000e0	9
L08	l_out	0.000e0	0.000e0	0.000e0	9
L09	l_out	0.000e0	0.000e0	0.000e0	9
L10	l_out	0.000e0	0.000e0	0.000e0	9
L11	l_out	0.000e0	0.000e0	0.000e0	9
L12	l_out	0.000e0	0.000e0	0.000e0	9
L13	l_out	0.000e0	0.000e0	0.000e0	9
L14	l_out	0.000e0	0.000e0	0.000e0	9
L15	l_out	0.000e0	0.000e0	0.000e0	9
L16	l_out	0.000e0	0.000e0	0.000e0	9
L17	l_out	0.000e0	0.000e0	0.000e0	9
L18	l_out	0.000e0	0.000e0	0.000e0	9
L19	l_out	0.000e0	0.000e0	0.000e0	9
L20	l_out	0.000e0	0.000e0	0.000e0	9
L21	l_out	0.000e0	0.000e0	0.000e0	9
L22	l_out	0.000e0	0.000e0	0.000e0	9
L23	l_out	0.000e0	0.000e0	0.000e0	9
L24	l_out	0.000e0	0.000e0	0.000e0	9
L25	l_out	0.000e0	0.000e0	0.000e0	9
L26	l_out	0.000e0	0.000e0	0.000e0	9
L27	l_out	0.000e0	0.000e0	0.000e0	9
L28	l_out	0.000e0	0.000e0	0.000e0	9
L29	l_out	0.000e0	0.000e0	0.000e0	9
L30	l_out	0.000e0	0.000e0	0.000e0	9
L31	l_out	0.000e0	0.000e0	0.000e0	9
L32	l_out	0.000e0	0.000e0	0.000e0	9
L33	l_out	0.000e0	0.000e0	0.000e0	9
L34	l_out	0.000e0	0.000e0	0.000e0	9
L35	l_out	0.000e0	0.000e0	0.000e0	9
L36	l_out	0.000e0	0.000e0	0.000e0	9
L37	l_out	0.000e0	0.000e0	0.000e0	9
L38	l_out	0.000e0	0.000e0	0.000e0	9
L39	l_out	0.000e0	0.000e0	0.000e0	5
embedding	0.000e0	0.000e0	0.000e0	9
result_norm	0.000e0	0.000e0	0.000e0	5
result_output	0.000e0	0.000e0	0.000e0	5
# razao: chave	l2_f32	l2_emulado	emulado/f32
L00	l_out	3.225e-2	0.000e0	0.000
L01	l_out	2.739e-2	0.000e0	0.000
L02	l_out	2.488e-2	0.000e0	0.000
L03	l_out	4.935e-2	0.000e0	0.000
L04	l_out	6.093e-2	0.000e0	0.000
L05	l_out	7.978e-2	0.000e0	0.000
L06	l_out	7.014e-2	0.000e0	0.000
L07	l_out	7.951e-2	0.000e0	0.000
L08	l_out	8.554e-2	0.000e0	0.000
L09	l_out	9.618e-2	0.000e0	0.000
L10	l_out	8.842e-2	0.000e0	0.000
L11	l_out	1.044e-1	0.000e0	0.000
L12	l_out	1.023e-1	0.000e0	0.000
L13	l_out	9.669e-2	0.000e0	0.000
L14	l_out	9.449e-2	0.000e0	0.000
L15	l_out	9.938e-2	0.000e0	0.000
L16	l_out	9.712e-2	0.000e0	0.000
L17	l_out	1.024e-1	0.000e0	0.000
L18	l_out	1.046e-1	0.000e0	0.000
L19	l_out	1.140e-1	0.000e0	0.000
L20	l_out	1.244e-1	0.000e0	0.000
L21	l_out	1.223e-1	0.000e0	0.000
L22	l_out	1.175e-1	0.000e0	0.000
L23	l_out	1.172e-1	0.000e0	0.000
L24	l_out	1.167e-1	0.000e0	0.000
L25	l_out	1.226e-1	0.000e0	0.000
L26	l_out	1.212e-1	0.000e0	0.000
L27	l_out	1.218e-1	0.000e0	0.000
L28	l_out	1.071e-1	0.000e0	0.000
L29	l_out	9.999e-2	0.000e0	0.000
L30	l_out	9.459e-2	0.000e0	0.000
L31	l_out	1.066e-1	0.000e0	0.000
L32	l_out	1.018e-1	0.000e0	0.000
L33	l_out	9.248e-2	0.000e0	0.000
L34	l_out	1.047e-1	0.000e0	0.000
L35	l_out	8.297e-2	0.000e0	0.000
L36	l_out	9.084e-2	0.000e0	0.000
L37	l_out	9.491e-2	0.000e0	0.000
L38	l_out	7.527e-2	0.000e0	0.000
L39	l_out	7.350e-2	0.000e0	0.000
embedding	0.000e0	0.000e0	NaN
result_norm	6.418e-2	0.000e0	0.000
result_output	6.330e-2	0.000e0	0.000
# diagnostico: camadas 1 e 2 emuladas com a entrada exata do dump
diag L01	l_out (entrada do dump, emulado)	0.000e0	0.000e0	0.000e0	9
diag L02	l_out (entrada do dump, emulado)	0.000e0	0.000e0	0.000e0	9
# teacher forcing, emulado, 40 camadas (entrada = l_out do dump da camada anterior)
TF L00 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L00 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L00 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L00 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L00 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L00 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L00 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L00 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L01 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L01 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L01 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L01 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L01 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L01 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L01 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L01 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L02 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L02 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L02 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L02 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L02 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L02 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L02 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L02 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L03 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L03 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L03 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L03 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L03 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L03 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L04 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L04 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L04 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L04 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L04 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L04 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L04 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L04 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L05 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L05 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L05 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L05 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L05 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L05 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L05 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L05 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L06 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L06 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L06 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L06 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L06 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L06 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L06 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L06 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L07 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L07 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L07 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L07 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L07 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L07 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L08 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L08 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L08 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L08 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L08 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L08 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L08 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L08 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L09 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L09 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L09 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L09 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L09 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L09 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L09 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L09 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L10 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L10 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L10 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L10 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L10 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L10 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L10 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L10 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L11 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L11 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L11 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L11 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L11 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L11 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L12 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L12 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L12 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L12 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L12 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L12 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L12 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L12 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L13 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L13 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L13 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L13 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L13 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L13 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L13 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L13 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L14 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L14 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L14 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L14 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L14 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L14 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L14 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L14 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L15 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L15 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L15 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L15 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L15 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L15 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L16 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L16 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L16 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L16 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L16 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L16 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L16 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L16 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L17 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L17 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L17 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L17 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L17 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L17 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L17 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L17 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L18 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L18 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L18 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L18 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L18 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L18 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L18 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L18 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L19 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L19 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L19 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L19 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L19 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L19 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L20 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L20 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L20 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L20 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L20 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L20 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L20 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L20 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L21 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L21 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L21 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L21 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L21 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L21 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L21 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L21 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L22 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L22 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L22 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L22 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L22 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L22 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L22 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L22 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L23 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L23 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L23 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L23 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L23 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L23 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L24 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L24 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L24 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L24 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L24 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L24 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L24 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L24 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L25 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L25 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L25 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L25 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L25 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L25 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L25 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L25 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L26 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L26 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L26 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L26 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L26 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L26 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L26 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L26 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L27 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L27 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L27 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L27 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L27 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L27 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L28 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L28 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L28 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L28 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L28 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L28 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L28 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L28 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L29 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L29 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L29 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L29 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L29 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L29 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L29 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L29 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L30 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L30 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L30 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L30 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L30 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L30 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L30 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L30 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L31 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L31 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L31 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L31 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L31 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L31 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L32 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L32 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L32 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L32 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L32 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L32 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L32 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L32 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L33 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L33 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L33 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L33 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L33 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L33 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L33 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L33 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L34 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L34 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L34 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L34 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L34 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L34 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L34 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L34 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L35 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	9
TF L35 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L35 ATN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L35 ATN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L35 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L35 ATN	l_out	0.000e0	0.000e0	0.000e0	9
TF L36 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L36 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L36 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L36 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L36 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L36 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L36 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L36 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L37 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L37 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L37 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L37 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L37 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L37 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L37 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L37 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L38 GDN	attn_output(gdn cru)	0.000e0	0.000e0	0.000e0	9
TF L38 GDN	attn_post_norm	0.000e0	0.000e0	0.000e0	9
TF L38 GDN	attn_residual	0.000e0	0.000e0	0.000e0	9
TF L38 GDN	conv_state_last	0.000e0	0.000e0	0.000e0	5
TF L38 GDN	ffn_out	0.000e0	0.000e0	0.000e0	9
TF L38 GDN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	9
TF L38 GDN	l_out	0.000e0	0.000e0	0.000e0	9
TF L38 GDN	new_state	0.000e0	0.000e0	0.000e0	5
TF L39 ATN	attn_output(apos wo)	0.000e0	0.000e0	0.000e0	5
TF L39 ATN	attn_post_norm	0.000e0	0.000e0	0.000e0	5
TF L39 ATN	attn_residual	0.000e0	0.000e0	0.000e0	5
TF L39 ATN	ffn_out	0.000e0	0.000e0	0.000e0	5
TF L39 ATN	ffn_shexp_gated	0.000e0	0.000e0	0.000e0	5
TF L39 ATN	l_out	0.000e0	0.000e0	0.000e0	5
```

## Decisões que dependem do Breno/exec (só registro, nada decidido aqui)
1. **Itens 3 e 6 do plano contra o F32 de ponta a ponta.** O item 6 ("divergência em margem larga é bug do roteador") e o item 3 não se aplicam como estão escritos ao F32 ponta a ponta: no p1 há 81 trocas de expert em 356 tokens-camada, 50 fora da regra de 2e-4, margem 8o-9o até 3,1e-3, por propagação do desvio da ativação F32 (o emulado tem 0). É preciso decidir como esses itens valem para o motor F32 antes de fixar o `criterio.txt`.
2. **Margem de 0,1 (aceite de argmax) e teto L2 de 0,5:** escolhidos depois de ver o p1, só sanidade de desenvolvimento, fora do `criterio.txt` (ver Ressalvas).
3. **Números para a decisão (d)** (ativação F32 contra emulado bit a bit): o F32 troca o 1o token do p1 num quase-empate de 0,0423 (264 contra 11751); o emulado bit a bit reproduz o llama.cpp (geração [11751, 13, 198, 32]) e custa 0,38 a 0,43 s por token contra 0,09 a 0,13 s do F32 (implementação sem otimização, 8 threads). Pico de RSS 19,8 GB.

## O que sobrou
- A validação é só no p1 e esta CPU/build. p2 e p3 NÃO foram usados: se o emulado não fechar neles, há comportamento do ggml ainda não emulado (por exemplo o tiled do flash attention com `N >= 64`, o split-KV com `n_kv >= 512`, outro tamanho de lote no `mul_mat`; o p2 tem 53 tokens e o p3 ~2,2 mil).
- Contexto longo: com `n_kv >= 512` o ggml usa o caminho split-KV e o tiled; o emulado ainda segue só o `one_chunk`.
- KV cache F32 no caminho do motor (decisão pendente), mmap (G3b), paralelismo por expert, otimização do emulado (mais lento), parada por token de fim e tokenizador.
- Remover os registros de traço `lastro.*` de depuração em `qwen35.rs` (inofensivos).
- Divergências do fonte do llama.cpp: nenhuma nova no algoritmo; a dependência do `mul_mat` do tamanho do lote (n >= 2) é do próprio ggml.

## Como rodar
`cd rust/moe-rt && . <env-g1.sh> && CUDA_VISIBLE_DEVICES= cargo test --release --test qwen35_modelo -- --test-threads=1` (`LASTRO_G2B_SAIDA=<arquivo>` grava o TSV; apague-o antes).
