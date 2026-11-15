# G4b: atenção do Qwen3.5 na GPU, plano curto (15/11/2026)

Parte do `qual-runs/G4-GPU-20261115/PLANO-ETAPAS.md` (linha G4b). Decisões técnicas por delegação do Breno de 14/11 22:57. Ficam com o Breno: KV de 32 ou 16 bits, 5090, Strata, push.

## O que a G4b mede

As 10 camadas de atenção do Groot-19B-A3B Q8_0 (camadas 3, 7, 11, 15, 19, 23, 27, 31, 35, 39), token a token, em p1 (5 + 4 tokens), p2 (53 + 4) e p4 (37 + 4), com o KV cache PRÓPRIO da GPU (zerado no começo de cada caso e camada, acumulando nos 5 passos, posição absoluta do dump). Passos de prefill (vários tokens, processados um a um como o CPU) e de decode.

Operadores novos na GPU (`rust/moe-rt/src/atn_gpu.rs`, 5 kernels): norma RMS por cabeça em Q e K (`attn_q_norm`, `attn_k_norm`), IMRoPE (64 de 256 dimensões, setores `[11, 11, 10, 0]`, pares `(i, i + 32)`), escrita de K (depois do RoPE) e V no cache da camada, atenção de decode GQA 16/2 com cabeça 256 em duas passadas (cópia dos kernels de `gpu.rs` com divisão IEEE no lugar de `true_div`) e a porta de saída `att * sigmoid(porta)`.

Medido por token: `q_norm`, `k_norm`, `q_rope`, `k_rope`, `att` (antes da porta), `att_porta` (entrada de `wo`), `attn_out` (depois de `wo`), `attn_res` (residual da atenção); por passo: `k_cache` e `v_cache` inteiros. Referências, com a MESMA entrada para todos:

- C, o CPU F32 de `qwen35.rs` (`Camada::forward_token_traco`, entrada tirada do dump: `model.input_embed` ou `l_out` da camada anterior, sem cascata entre camadas). O CPU congelado só expõe `attn_norm`, `attn_output` e `attn_residual`; os intermediários vêm de uma réplica local F32 do núcleo no teste, que o gerador obriga a reproduzir BIT A BIT o `attn_output` e o `attn_residual` do CPU em todos os tokens de p1, p2 e p4.
- D, o dump do llama.cpp (`attn_output` depois de `wo` e `attn_residual`; não há dump de Q, K, V nem de cache).

## Decisões

- Projeções `attn_q`, `attn_k`, `attn_v` e `attn_output` (Q8_0): a G4b NÃO usa o kernel Q8_0 do G1g para elas. `q` (com porta), `k` e `v` brutos entram prontos (projetados em CPU com o mesmo `gemv_q8_0` F32 do CPU de referência) e `wo` roda em CPU sobre o `att_porta` que a GPU devolve, o padrão da G4a (`ssm_out`). Motivo: é a escolha mais simples que mantém a medida honesta, porque GPU e referência recebem números idênticos e o erro medido é só dos operadores novos; o kernel Q8_0 já foi validado na G1g e sua ligação é G4c/G4d.
- KV F32 por padrão; `FormatoKv` (do `orcamento_g4`) é parâmetro de `DimsAtn`. O caminho F16 existe só em CPU (contas de bytes, igualdade com `orcamento_g4` nos dois formatos, `Camada::usa_kv_f16` do G2) e é RECUSADO na GPU (`ErroAtnGpu::Forma`), porque a escolha de 32 ou 16 bits é do Breno. Nenhum kernel F16 é escrito nesta etapa.
- Cache: dois tensores `[max_len, 512]` por camada, `max_len` múltiplo de 64, capacidade conferida antes de qualquer lançamento. No veredito `max_len = 64` (p2 usa 57 posições).
- Segurança: buffers e cache privados, lançamentos com formas fixadas na construção, aritmética de índices verificada, divisão `/` (sem `true_div`), rascunho compartilhável entre as 10 camadas.

## O que a G4b NÃO cobre

MoE, norma de entrada e pós-atenção, residual da FFN, kernel Q8_0 nas projeções, KV F16 na GPU, velocidade (cada lançamento espera a stream), prefill em lote, contexto longo. A atenção em várias fatias de 64 posições (`len > 64`) só roda no teste sintético de diagnóstico (640 posições, sem limite); p1, p2 e p4 têm no máximo 57 posições, então a segunda passada combina uma fatia só. p3 (2,2 mil tokens) fica fora da janela.

## Arquivos

Código `rust/moe-rt/src/atn_gpu.rs`; testes `tests/atn_gpu.rs` (gerador CPU, calibração, proxy, 2 testes de GPU) e `tests/atn_gpu_compila.rs` (IR até `sm_120`); nesta pasta `CRITERIO.md`, `CONGELADO.sha256`, `janela-g4b.sh`, `REF.sha256`, `DUMP.sha256`, `agrega-calib.py`, `calib-bruta/`, `calib-g4b-p1p2.tsv`. Próximas etapas: G4c (MoE), G4d, G4e como no plano geral.
