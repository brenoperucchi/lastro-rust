# G4d1: critério da janela de GPU (congelado por `CONGELADO.sha256` antes de qualquer execução em GPU)

Etapa: camada completa do Qwen3.5 na GPU (`rust/moe-rt/src/camada_gpu.rs`): norma RMS, mixer (GDN ou atenção, com as projeções Q8_0 do G1g), residual, norma RMS, MoE (roteador, top-8, experts pelo `CacheExperts` do G3b, shared expert), residual. Plano: `PLANO.md` (esta pasta) e `qual-runs/G4-GPU-20261115/PLANO-ETAPAS.md`.
Decisão técnica por delegação do Breno de 14/11/2026 22:57; KV de 32 ou 16 bits, 5090, Strata e push continuam com o Breno. Os critérios congelados de G2, G2d, G4a, G4b e G4c não foram alterados.

Teste: `rust/moe-rt/tests/camada_gpu.rs`, os dois testes `gpu_camada_*` (`--ignored --nocapture --test-threads=1`), Groot-19B-A3B Q8_0 real, RTX 3080 Ti, `LASTRO_GPU_TESTES=1`,
roteiro `janela-g4d1.sh` (esta pasta), **uma execução só**, teto de **300 s**, sem repetição depois de REPROVA ou SEM PROVA (nem com outro limite, outro binário ou outro log;
corrigir o código abre uma etapa nova com critério novo).

## 1. O que é medido

As 40 camadas (30 GDN e 10 de atenção em 3, 7, ..., 39; todas com MoE), token a token, em **p1** (5 + 4 tokens), **p2** (53 + 4) e **p4** (37 + 4): 107 tokens por camada, **4.280 tokens-camada**. A entrada de cada camada é a saída da anterior NO DUMP (`s<passo>-l_out-<il-1>`, ou `model.input_embed` na camada 0), sem cascata (teacher forcing, como G2d e G4a a G4c).
O estado (convolução e matriz recorrente da GDN; K e V da atenção, `max_len` 64, F32) é o PRÓPRIO da GPU e acumula nos 5 passos do caso; zera a cada (caso, camada). A camada 39 só tem o último token do passo 0 no dump (o llama.cpp corta o prefill antes da FFN): a GPU roda os 4.280 tokens-camada, mas só **4.188** têm linha no dump (`4.280 - (4 + 52 + 36)`).

A referência C é o CPU F32 de `qwen35.rs` (`Camada::forward_token_traco`, a mesma entrada, estado do CPU acumulado do mesmo jeito; arquivo coberto por G2/G2d, NÃO alterado). O gerador `g4d1_gera_referencia_cpu` grava, fora do repositório (`LASTRO_G4D1_REF`), por token: a entrada byte a byte, `attn_residual`, as probabilidades e o top-8 do roteador, `l_out` e a marca CPU-dump; por (caso, camada), o estado final do CPU.
O teste da janela relê a entrada do dump e prova bit a bit que a entrada que a GPU recebe é a gravada pelo gerador (e que a marca CPU-dump confere com o dump); senão, SEM PROVA. A referência D é o dump do llama.cpp CPU (G-1).

A GPU roda (ver `PLANO.md`): `cam_rms`, projeções Q8_0, `ssm_alpha`/`ssm_beta` F32, núcleos GDN ou de atenção, MoE com `CacheExperts` (64 slots, 16 de pouso, prefill sem despejo no passo 0 e decode LRU), e as duas somas residuais no host (soma IEEE F32 elemento a elemento).

Comparações (L2 relativo `||gpu - ref|| / ||ref||` em f64; se `||ref|| = 0`, a norma do erro; NaN/Inf = infinito):

| op | o que é | contra CPU (C) | contra dump (D) | quantas |
|---|---|---|---|---|
| `attn_residual` | `x + mixer` (2048) | sim, L2 | sim, L2 | 4.280 (C), 4.188 (D) |
| `topk_ids` | número de ids do top-8 diferentes (limite 0) | sim | sim | 4.280 (C), 4.188 (D) |
| `l_out` | `attn_residual + ffn` (2048) | sim, L2 | sim, L2 | 4.280 (C), 4.188 (D) |
| `conv`, `ssm` | estado final da GDN, por (caso, camada) | sim, L2 | não | 2 x 3 x 30 = 180 |
| `k_cache`, `v_cache` | KV final da atenção, por (caso, camada) | sim, L2 | não | 2 x 3 x 10 = 60 |

Total: `3 x 4.280 + 3 x 4.188 + 240 =` **25.644 medidas**. Não existe no dump o estado por (caso, camada) no mesmo ponto; o estado contra o dump é medido à parte pela G4a.

## 2. O limite e como foi justificado (SÓ com p1 e p2)

Tabela `calib-g4d1-p1p2.tsv` (gerada em CPU por `g4d1_gera_referencia_cpu` + `agrega-calib.py`, sem GPU; máximo sobre p1 e p2 por camada, op e referência: 40 camadas x 8 chaves = 320; nenhum número de p4 entrou: no p4 o gerador só grava as referências e a marca CPU-dump, sem comparar com nada).

- **Limite D** (GPU contra dump) `= max(ATOL, K_D * calib_dump(camada, op))`, `calib_dump` = erro do CPU F32 contra o dump no mesmo operador e camada, `K_D = 2` (o mesmo de G2d e G4a a G4c). `attn_residual` (4,4e-3 a 2,5e-2 de calibração) e `l_out` (5,2e-3 a 2,3e-2); limites de 8,7e-3 a 5,0e-2 e de 1,0e-2 a 4,5e-2.
  Grandes de propósito: o CPU F32 do motor já se afasta 1e-2 a 4e-2 do dump porque o llama.cpp requantiza a ativação em Q8_0 e o motor não (decisão do G1c). D pega erro grosso (camada trocada, norma ou residual esquecidos, expert errado, estado que não anda); NÃO pega erro fino.
  `l_out` contra o dump na calibração exclui os tokens em que o CPU e o dump escolhem conjuntos de experts diferentes (79 tokens-camada em p1 e p2, espalhados por 32 camadas; a contagem aparece na linha `tokens_conjunto_diferente_do_dump`, informativa).
- **Limite C** (GPU contra CPU) `= max(ATOL, K_C * calib_f64(camada, op))`, `calib_f64` = erro do CPU F32 contra um oráculo f64 independente da camada inteira (`oraculo_camada` em `tests/camada_gpu.rs`: projeções Q8_0 dequantizadas e somadas em f64, normas, GDN com convolução e regra delta, ou atenção com IMRoPE (a MESMA tabela F32 promovida) e cache, residuais, roteador, softmax, experts e shared expert; os ids de experts são os do CPU), com o estado do oráculo acumulando como o do CPU,
  ou seja, o arredondamento F32 puro do caminho CPU da camada em p1 e p2, com a cadeia de operações da camada. `K_C = 8` (o mesmo de G4a, G4b e G4c). Calibração e limites C: `attn_residual` 9,3e-8 a 1,1e-6 (limite 1,0e-6 a 8,9e-6); `l_out` 1,7e-7 a 1,1e-6 (1,4e-6 a 9,0e-6); `conv` 7,3e-8 a 1,1e-7 (todos no piso, 1,0e-6); `ssm` 1,7e-7 a 3,2e-7 (1,35e-6 a 2,6e-6); `k_cache` 1,3e-7 a 1,6e-7 (1,05e-6 a 1,25e-6); `v_cache` 7,7e-8 a 1,3e-7 (1,0e-6 a 1,06e-6); `probs_abs` 7,5e-8 a 3,3e-7 (1,0e-6 a 2,6e-6).
  Verificação feita em CPU, antes do congelamento e sem nenhum resultado de GPU: um modelo F32 da CAMADA INTEIRA (`proxy_f32_da_camada_com_somas_em_arvore_cabe_nos_limites_c` em `tests/camada_gpu.rs`: as duas normas com soma dos quadrados em árvore, projeções Q8_0 com 32 pistas e árvore, `ssm_alpha`/`ssm_beta` e roteador com 256 pistas e árvore, GDN ou atenção com as somas e fórmulas dos kernels, os dois residuais, MoE com `decide`; duas variantes, sem FMA e `exp` exato, e com FMA e `exp` com 2 ulp)
  sobre as entradas gravadas de p1 e p2 (só p1 e p2) consome no máximo, do limite C: `attn_residual` 0,248, `l_out` 0,333, `conv` 0,164, `ssm` 0,193, `k_cache` 0,197, `v_cache` 0,183; nenhum token-camada de p1 e p2 troca o top-8 no proxy (0 pulados). Está dentro da folga das etapas anteriores (até cerca de 0,4); `K_C` e `ATOL` NÃO foram mexidos por causa disso. Para comparação, as janelas dos blocos de G4a a G4c consumiram no máximo 0,38 do limite C.
- **`ATOL = 1e-6`**: piso (o mesmo de G2d, G4a, G4b e G4c). Os pisos aparecem em 14 camadas de `attn_residual`, 30 de `conv`, 17 de `probs_abs` e 7 de `v_cache`.
- **Regra do quase-empate (conjunto de experts diferente)**: não é limite de L2. A troca de conjunto entre GPU e CPU só é legal se cada id trocado estiver, na probabilidade do CPU do token, a no máximo `LIM_PROB = max(ATOL, K_C * calib_f64(camada, probs_abs))` da fronteira (média do 8º e do 9º), onde `probs_abs` é o erro ABSOLUTO máximo das probabilidades do CPU contra as do oráculo f64 da camada (7,5e-8 a 3,3e-7 por camada; limite 1,0e-6 a 2,6e-6).
  Troca legal: `topk_ids` e `l_out` (contra CPU) desse token são medidos, gravados com status `troca` e não contam como ACIMA; `attn_residual` (que vem antes do MoE) e os estados continuam com limite. Troca ilegal: ACIMA. Como o estado da GDN e o KV não dependem do MoE, uma troca de experts não contamina os estados nem o token seguinte (a entrada é a do dump).
  Contra o dump: `topk_ids` e `l_out` ficam `troca` quando a troca GPU-CPU é legal ou quando a marca do gerador diz que o CPU e o dump já divergem (conferida contra o dump); fora disso, `topk_ids` diferente do dump é ACIMA.
  As medidas `troca` continuam contadas, então o total é fixo; o teste imprime o número de tokens com troca GPU-CPU e o de tokens com a marca CPU-dump. NaN ou Inf nunca é dispensado: uma medida não finita é ACIMA mesmo com status de troca.
- Constantes (`ATOL`, `K_D`, `K_C`) estão no começo de `tests/camada_gpu.rs`, escolhidas ANTES de qualquer execução em GPU e nunca derivadas de um resultado da GPU nem de p4. A divisão dos kernels é `/` (IEEE):
  nenhum `true_div` (`tests/camada_gpu_compila.rs` confere `approx` e `flush_to_zero` ausentes no IR dos 2 kernels novos; os dos blocos de G4a a G4c já eram conferidos nas suítes deles).
- Limites declarados: (i) `K_C`, `K_D` e a regra do quase-empate são escolhas, não teoremas; (ii) a calibração é de CPU, então o limite C pressupõe que a GPU erre da mesma ordem do CPU contra a verdade: a soma dos quadrados das normas e as reduções são em árvore do compilador, e os pisos de 1e-6 em `conv` e em parte de `attn_residual`, `probs_abs`, `v_cache` ficam perto do que um `fma` e uma árvore diferentes produzem; se a GPU errar mais que isso, o veredito é REPROVA e vale, sem mudar constante depois;
  (iii) o teste roda com 8 de 128 experts por token e os mesmos 4.188 tokens com dump; (iv) o roteamento só é medido contra o CPU nas probabilidades indiretamente (pelo conjunto e por `l_out`); (v) as ativações ficam em F32 e o caminho do dump (Q8_0 requantizado) só entra pelos limites D; (vi) com o top-8 diferente em muitos tokens o critério não tem teto de contagem (cada troca precisa ser legal), e o teste imprime o total;
  (vii) o estado só é comparado ao fim de cada caso, NÃO token a token: gravar o estado por token mudaria `REF.sha256` e o tamanho das referências (cerca de 2 MiB por token-camada GDN), então fica como limite declarado; a G4a já mede o estado por passo isolado e um erro de estado aparece de qualquer forma em `l_out` dos tokens seguintes; (viii) KV com 64 posições, F32 apenas; (ix) as somas residuais rodam no host e as fronteiras do host são exatas (cópias), então a janela não mede nenhum kernel de residual.

## 3. REPROVA (qualquer um)

1. Qualquer medida (camada, op, referência, caso, passo, token) com status `ACIMA`, isto é, acima do limite da seção 2 e fora da regra de troca legal.
2. NaN ou Inf em qualquer saída da GPU (medida = infinito).
3. Erro de compilação, de lançamento de kernel, de CUDA ou do cache em `gpu_camada_a_camada` (o código sob teste falhou: o teste imprime `VEREDITO: REPROVA (erro de GPU: ...)`); lote, pino ou pouso preso no cache ao fim (`VEREDITO: REPROVA (o cache terminou com lote...)`).
4. O teto de 300 s estourar durante a execução (o teste de veredito não chegar ao fim).
5. Falha de `gpu_camada_erros_e_determinismo`: entrada curta ou não finita que não dê `ErroCamadaGpu::Forma`, recusa que avance o estado ou inutilize a camada, duas passagens com `reset` com bits diferentes (acerto e falta do cache), passo além de `max_len` que não falhe ou não inutilize a camada, `Inutil` que não volte no passo seguinte, camada que não volte aos mesmos bits depois do `reset`, lote ou pino preso, rascunho de outras dimensões aceito, erro de CUDA.

## 4. SEM PROVA (não é aprovação)

Qualquer linha `IGNORADO` na saída; `LASTRO_G4D1_REF` que não confere com `REF.sha256` (240 arquivos) ou com arquivos a mais; dumps do llama.cpp que não conferem com `DUMP.sha256` (3.633 arquivos); contagem de medidas diferente de **25.644** com os casos padrão (o roteiro zera `LASTRO_G4D1_CASOS`, `LASTRO_G4D1_CASO`,
`LASTRO_G4D1_CALIB`, `LASTRO_G4D1_TRAB`, `LASTRO_TESTES_DIR`, `LASTRO_DUMP_IR`, `G1_DUMP_P1` a `G1_DUMP_P4` e as variáveis de referência de G4a, G4b e G4c, então o teste usa os casos e dumps padrão da calibração); referência CPU ou dump ausente, de tamanho ou forma errada ou não finito, entrada do gerador diferente do dump em algum bit ou marca CPU/dump
que não confere (o teste imprime `SEM-PROVA ...`); `tok.bin` com número de registros diferente do que o dump pede; `est.bin` de tamanho diferente do esperado; calibração ausente ou sem alguma linha `(camada, op, referência)`; `CONGELADO.sha256` não conferir (o roteiro recusa antes de abrir CUDA);
nenhuma medida; o teste de veredito não ter rodado (`0 passed`); a placa, a potência (370 W) ou a lista de processos de computação diferentes do esperado (o roteiro recusa); dimensões do GGUF diferentes das do critério (40 camadas, 2048, 128 experts, 8 usados, 512 e 512, GDN 16/32/128, atenção 16/2/256, `n_rot` 64, setores `[11, 11, 10, 0]`) ou recorrência das camadas diferente da regra 4 em 4.

## 5. APROVA

Só se TODAS valerem, no log da execução única:
1. A linha `VEREDITO: PASSA` do teste `gpu_camada_a_camada` e nenhuma linha `VEREDITO: REPROVA` ou `VEREDITO: SEM PROVA`.
2. Nenhuma linha `IGNORADO`; `test result` mostra os testes `gpu_camada_` executados (2 passed).
3. Medidas: 25.644; o log mostra `medidas: 25644; acima do limite: 0` (tabela `LASTRO_G4D1_SAIDA`, coluna `status` só `ok` e `troca`).
4. O log mostra `tokens com a marca CPU-dump: 106` (9 em p1, 70 em p2, 27 em p4: número que não depende da GPU; outro valor indica insumo diferente do congelado). Informativo, não reprova por si.
5. Voxtype religado ao fim (`voxtype religado: active` se estava ativo).

O teste `gpu_camada_erros_e_determinismo` não tem limite numérico próprio: suas asserções são exatas (bits iguais) e estão na seção 3, item 5.

## 6. O que a janela NÃO cobre

- Velocidade: cada lançamento espera a stream, as ativações viajam pelo host nas fronteiras e a cópia do cache é síncrona por pedido; nada aqui mede latência por token nem desempenho do cache (a taxa de acerto impressa é informativa).
- Embedding, `output_norm`, `lm_head`, logits, argmax e o encadeamento das 40 camadas (G4d2); VRAM medida, regressão do Granite e velocidade fim a fim (G4e).
- Prefill em lote (a camada roda token a token, como o CPU), contexto longo, p3, KV de 16 bits.
- A ordem das somas da GPU não é fixada; o critério mede o efeito, não a ordem. Defeito F32 já presente no CPU está embutido na calibração.
- O dump não tem o estado em ponto comparável nem o roteamento dos logits; esses operadores só têm a referência CPU (C). Não há comparação dos pesos normalizados contra o dump (eles entram em `l_out`).
- Uso dos 128 experts com tokens reais além de p1, p2 e p4.

## 7. Congelamento

`CONGELADO.sha256` (esta pasta) fixa o sha256 de: este arquivo, `PLANO.md`, `calib-g4d1-p1p2.tsv`, `calib-bruta/calib-p1.tsv` e `calib-p2.tsv`, `agrega-calib.py`, `janela-g4d1.sh`, `REF.sha256` (sha256 dos 240 arquivos de referência CPU, que ficam fora do
repositório em `LASTRO_G4D1_REF`; o roteiro os confere antes de parar o voxtype), `DUMP.sha256` (os 3.633 arquivos de dump lidos, conferidos em `~/.cache/lastro-testes`), `src/camada_gpu.rs`, `src/lib.rs`, `tests/camada_gpu.rs`, `tests/camada_gpu_compila.rs`, os blocos compostos `src/gdn_gpu.rs`, `src/atn_gpu.rs` e `src/moe_gpu.rs`,
`src/cache_experts.rs`, `src/cache_sim.rs`, `src/gguf.rs`, `src/gpu.rs`, `src/q8_gpu.rs`, `src/orcamento_g4.rs`, `src/quant.rs`, `Cargo.toml`, `Cargo.lock` e, por conterem a referência CPU F32 que o teste usa, `src/qwen35.rs` e `src/qwen35_modelo.rs` (os mesmos bytes do `CRITERIO.sha256` do G2d e do `CONGELADO.sha256` de G4a a G4c; este critério não os altera, nem altera nenhum arquivo congelado de G4a, G4b ou G4c).
Mudou um byte de qualquer um depois do congelamento, o roteiro recusa a janela (SEM PROVA); a mudança abre uma versão nova deste critério, congelada antes da janela seguinte.
O binário da janela é `cargo test --release --test camada_gpu --no-run` a partir dessas fontes; o roteiro registra o sha256 do binário.
Reprodução em CPU da calibração e das referências: `g4d1_gera_referencia_cpu` com `LASTRO_G4D1_CASO=p1|p2|p4`, `LASTRO_G4D1_REF`, `LASTRO_G4D1_CALIB` (só p1 e p2) e `agrega-calib.py`; a regeneração de p1 com outro número de trabalhadores deu os mesmos sha256 dos arquivos de `REF.sha256`.
