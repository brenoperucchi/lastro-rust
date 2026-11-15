# G4d: forward de camada e de modelo na GPU, plano (15/11/2026)

Parte do `qual-runs/G4-GPU-20261115/PLANO-ETAPAS.md` (linha G4d). Decisões técnicas por delegação do Breno de 14/11 22:57. Ficam com o Breno: KV de 32 ou 16 bits, 5090, Strata, push.
Junta os blocos aprovados: G4a `gdn_gpu` (GDN e convolução F32, ed166ab), G4b `atn_gpu` (atenção Qwen3.5 com KV F32, cc64b9d), G4c `moe_gpu` (MoE com `CacheExperts` do G3b e kernel Q8_0, 4ab9ac5), o kernel Q8_0 do G1g (`q8_gpu`) e as contas de `orcamento_g4.rs`.
Nenhum arquivo coberto pelos `CRITERIO.sha256`/`CONGELADO.sha256` de G2, G2d, G4a, G4b e G4c foi alterado; a G4d usa módulo e testes novos.

## Divisão em duas medidas, em duas etapas

A G4d é grande demais para uma janela e para uma revisão só. Propus e implementei a divisão abaixo; só a G4d1 está pronta agora.

| etapa | medida | entrada de cada camada | estado | referência | limites |
|---|---|---|---|---|---|
| **G4d1** (esta) | (A) camada a camada | `l_out` da camada anterior do DUMP (teacher forcing, sem cascata) | GDN e KV F32 próprios da GPU, acumulando nos 5 passos | CPU F32 `Camada::forward_token_traco` com a mesma entrada, e o dump | só calibração p1/p2, como G4a a G4c |
| G4d2 (depois) | (B) modelo completo | embedding da GPU, 40 camadas ENCADEADAS, sem teacher forcing | idem | CPU F32 `Modelo` e dump (`result_norm`, `result_output`) | só calibração p1/p2, critério novo congelado antes da janela |

Por que separar. (i) A G4d2 só faz sentido se a camada composta passar: um erro de composição (ordem das normas, residual, índice do cache de experts, estado) apareceria como uma deriva de modelo difícil de localizar; com a camada a camada o erro tem endereço (caso, camada, passo, token). (ii) A G4d2 precisa de peças que a G4d1 não tem: embedding (`token_embd` Q8_0), `output_norm`, `lm_head` Q8_0 de cerca de 540 MB no kernel do G1g, o encadeamento das 40 camadas com 64 slots de cache atravessando todas, e uma métrica nova (logits, argmax, margem), cujos limites precisam de calibração própria (a do G2 vale para o CPU contra o llama.cpp, não para a GPU contra o CPU). (iii) Critérios congelados, uma execução cada: misturar as duas medidas daria um REPROVA sem causa.

### O que a G4d1 compõe e mede

Por token, para as 40 camadas (30 GDN e 10 de atenção; todas têm MoE): `xn = rms(x) * attn_norm`; mixer; `x1 = x + mixer`; `xn2 = rms(x1) * post_norm`; MoE com shared expert; `l_out = x1 + ffn`. Em p1 (5 + 4 tokens), p2 (53 + 4) e p4 (37 + 4): 107 tokens por camada, 4.280 tokens-camada; a camada 39 só tem o último token do passo 0 no dump (o llama.cpp corta o prefill antes da FFN), então 4.188 têm linha no dump. A GPU processa todos os tokens (o estado precisa deles); só a comparação com o dump falta nesses 92.

Na GPU (`rust/moe-rt/src/camada_gpu.rs`): as duas normas RMS (kernel novo `cam_rms`, divisão IEEE), as projeções densas no kernel Q8_0 (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q`, `attn_k`, `attn_v`, `attn_output`), `ssm_alpha` e `ssm_beta` F32 (kernel novo `cam_matvec`, a mesma conta do `moe_router`), o núcleo GDN ou de atenção e o MoE inteiro dos blocos aprovados. No host: as duas somas residuais (soma IEEE de F32, a mesma operação do CPU) e as fronteiras que as APIs congeladas de G4b e G4c impõem (a atenção recebe q/k/v no host e devolve `att_porta` no host; o MoE recebe `xn2` e devolve `ffn_out` no host). Cada fronteira do host é conferida como finita antes de ser usada. Isso custa viagens ao host que a G4e (velocidade) remove sem mexer na aritmética.

Medido por token (6 comparações): `attn_residual`, `l_out` e `topk_ids` contra o CPU e contra o dump; mais, ao fim de cada (caso, camada), o estado contra o CPU (GDN: `conv` e `ssm`; atenção: `k_cache` e `v_cache`). Total 25.644 medidas (conta no CRITERIO.md).

Referências com a MESMA entrada: o gerador `g4d1_gera_referencia_cpu` grava a entrada byte a byte; o teste da janela relê o dump e prova bit a bit que a entrada que a GPU recebe é a gravada (senão SEM PROVA). A referência CPU é o próprio `forward_token_traco` congelado (nenhuma réplica: o que a GPU compõe é comparado com o código de produção do CPU). A calibração usa um oráculo f64 independente da camada inteira (projeções dequantizadas, normas, GDN ou atenção, MoE, tudo em f64, com os ids de experts do CPU).

### O que a G4d1 NÃO cobre

Embedding, `output_norm`, `lm_head`, logits, argmax, encadeamento das camadas e geração (G4d2); VRAM medida, pico real, folga do contexto CUDA, regressão do Granite (suíte antiga do motor, BF16) e velocidade fim a fim, incluindo a retirada dos `sync_on` por lançamento e dos trajetos pelo host (G4e); contexto longo (p3), KV de 16 bits, prefill em lote, temperatura, prompts novos. Nada do Granite foi tocado.

### O que a G4d2 vai medir (esboço, o critério é de outra etapa)

Prefill de p1, p2 e p4 mais os 4 passos de decode forçados com o argmax do llama.cpp (os mesmos ids do G2), embedding na GPU, 40 camadas encadeadas com estado e KV F32 próprios, `output_norm` (o `cam_rms` desta etapa), `lm_head` Q8_0 no kernel do G1g, KV F32 (o 16 bits segue com o Breno). Compara `result_norm` e `result_output` (L2 relativo, argmax e margem top1-top2) contra o CPU F32 e o dump, com limites SÓ da calibração p1/p2 (as constantes e o método do G2 não são alterados: `qual-runs/G2-CRITERIO-20261114` e `G2C-FINAL-20261114` seguem como estão e valem para o CPU contra o llama.cpp). A deriva por posição e o roteamento (trocas de experts entre GPU, CPU e dump) entram como relato, como no G2. Teto de 300 s; o prefill token a token de 5, 53 e 37 tokens mais 12 decodes em 40 camadas cabe, pela medida da G4c (11 s para o MoE nos 4.188 tokens-camada), mas a estimativa será refeita com o tempo medido da G4d1.

## Decisões da G4d1

- Módulo novo `camada_gpu.rs`: campos privados (pesos, rascunho, estado), formas fixadas em `DimsCamada::valida` e na construção (bytes exatos de cada matriz Q8_0, até 2 GiB por matriz), tamanhos com `checked_*`, divisão `/` IEEE (IR conferido: nenhum `approx` nem `flush_to_zero`), `gemv_q8` sempre sobre um endereço que o módulo é dono.
- `CamadaGpu::passo` só aceita `CacheExperts<DispositivoCuda>` (restrição de `MoeGpu::passo`, achado P1 da revisão 226). O cache é liberado em qualquer saída por `com_lote`; um erro de liberação devolve o lote dentro de `ErroCamadaGpu::Moe(LiberarFalhou)`.
- Estado e erro: as recusas de entrada (tamanho, não finita) acontecem antes de qualquer lançamento e não mudam o estado nem inutilizam a camada. Qualquer erro depois disso inutiliza a camada (`Inutil`) até `reset`, porque o estado da GDN ou o KV podem estar pela metade. Finitude é conferida em cada fronteira do host (entrada, saída do mixer, q/k/v, `att_porta`, `attn_residual`, `attn_post_norm`, `ffn_out`, `l_out`) antes de a camada seguir para o passo que muda estado ou usa o valor.
- `CamadaRascunho` compartilhável entre as camadas (um por motor), validado contra as dimensões da camada a cada passo.
- KV da GPU com `max_len` 64 (o maior caso, p2, tem 57 posições); a capacidade é conferida antes de qualquer lançamento (G4b). Formato F32 apenas; F16 é recusado (decisão do Breno).
- Cache da janela: 64 slots e 16 de pouso, atravessando as 40 camadas (como a G4c), prefill sem despejo e decode LRU. Não muda nenhum número, só acerto, falta e bypass.
- A ordem das somas da GPU (`reduce_sum` do compilador) não é fixada; o critério mede o efeito.

## Tempo estimado da janela

A G4c fez 33.504 medidas em 11 s. A G4d1 refaz o MoE nos 4.280 tokens-camada e acrescenta as projeções densas (7 a 8 lançamentos Q8_0 por token-camada), os núcleos da GDN e da atenção (cerca de 10 lançamentos), duas normas e ao redor de 20 cópias device-host por token-camada, todas com espera. Estimativa: 30 a 90 s, bem abaixo do teto de 300 s. É estimativa, não medida; estourar o teto é REPROVA, sem repetição.

## Arquivos

Código `rust/moe-rt/src/camada_gpu.rs` (e `pub mod camada_gpu` em `lib.rs`); testes `tests/camada_gpu.rs` (gerador CPU, calibração, oráculo f64, proxy F32 da camada com somas em árvore (consumo máximo de 0,333 do limite C, em `l_out`), 7 testes de CPU, 2 testes de GPU ignorados sem `LASTRO_GPU_TESTES=1`) e `tests/camada_gpu_compila.rs` (IR até `sm_120`); nesta pasta `CRITERIO.md`, `CONGELADO.sha256`, `janela-g4d1.sh`, `REF.sha256`, `DUMP.sha256`, `agrega-calib.py`, `calib-bruta/`, `calib-g4d1-p1p2.tsv`. Referências CPU (fora do repositório): `~/.cache/lastro-testes/g4d1-ref`, 240 arquivos, 296 MB.
