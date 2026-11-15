# G4c: critério da janela de GPU (congelado por `CONGELADO.sha256` antes de qualquer execução em GPU)

Etapa: bloco MoE do Qwen3.5 na GPU (`rust/moe-rt/src/moe_gpu.rs`): roteador, top-8, experts pelo `CacheExperts` do G3b com o kernel Q8_0 do G1g, shared expert com porta sigmoide. Plano: `PLANO.md` (esta pasta) e `qual-runs/G4-GPU-20261115/PLANO-ETAPAS.md`.
Decisão técnica por delegação do Breno de 14/11/2026 22:57; KV de 32 ou 16 bits, 5090, Strata e push continuam com o Breno.

Teste: `rust/moe-rt/tests/moe_gpu.rs`, os dois testes `gpu_moe_*` (`--ignored --nocapture --test-threads=1`), Groot-19B-A3B Q8_0 real, RTX 3080 Ti, `LASTRO_GPU_TESTES=1`,
roteiro `janela-g4c.sh` (esta pasta), **uma execução só**, teto de **300 s**, sem repetição depois de REPROVA ou SEM PROVA (nem com outro limite, outro binário ou outro log;
corrigir o código abre uma etapa nova com critério novo).

## 1. O que é medido

As 40 camadas (todas têm MoE), token a token, em três casos do G1: **p1** (5 + 4 tokens), **p2** (53 + 4) e **p4** (37 + 4); 4.188 tokens (a camada 39 só tem o último token no passo 0, porque o llama.cpp corta o prefill
antes da FFN: `39 x (9 + 57 + 41) + 3 x 5`). A entrada é o `attn_post_norm` do dump (sem cascata entre camadas). O gerador `g4c_gera_referencia_cpu` roda `Camada::ffn` (CPU F32, `qwen35.rs`) sobre ela e grava, fora do repositório (`LASTRO_G4C_REF`),
a entrada byte a byte, os logits, as probabilidades, o top-8, os pesos, `moe_out`, `shexp_gated`, `ffn_out` e a marca de conjunto diferente entre CPU e dump. Ele exige que uma réplica local F32 (que usa o `decide` do módulo) reproduza BIT A BIT o traço do CPU
em todos os tokens de p1, p2 e p4. O teste da janela relê o `attn_post_norm` do dump e prova bit a bit que a entrada que a GPU recebe é a gravada pelo gerador (e que a marca confere com o dump); senão, SEM PROVA.

A GPU roda: logits do roteador (kernel F32), `decide` no host (a conta do CPU), experts pedidos ao `CacheExperts` (64 slots, 16 de pouso, prefill sem despejo no passo 0 e decode LRU), gate/up/down Q8_0, `silu * up`, soma ponderada na ordem do top-8,
shared expert, porta e soma final.

Comparações por token (L2 relativo `||gpu - ref|| / ||ref||` em f64; se `||ref|| = 0`, a norma do erro; NaN/Inf = infinito):

| op | o que é | contra CPU (C) | contra dump (D) |
|---|---|---|---|
| `probs` | softmax dos logits da GPU (128) | sim, limite L2 | não existe |
| `topk_ids` | número de ids do top-8 diferentes (limite 0) | sim | sim |
| `moe_out` | soma ponderada dos 8 experts (2048) | sim | não existe |
| `shexp_gated` | shared expert vezes a porta (2048) | sim | sim |
| `ffn_out` | `moe_out + shexp_gated` (2048) | sim | sim |

Total: 8 comparações por token = **33.504** medidas. Referência C = o CPU F32 de `qwen35.rs` (NÃO alterado). Referência D = o dump do llama.cpp CPU (G-1).

## 2. O limite e como foi justificado (SÓ com p1 e p2)

Tabela `calib-g4c-p1p2.tsv` (gerada em CPU por `g4c_gera_referencia_cpu` + `agrega-calib.py`, sem GPU; máximo sobre p1 e p2, por camada, op e referência: 40 camadas x 8 chaves = 320; nenhum número de p4 entrou na calibração: no p4 o gerador grava as referências e calcula só a marca CPU-dump, uma comparação CPU contra dump sem GPU e fora de qualquer limite).

- **Limite D** (GPU contra dump) `= max(ATOL, K_D * calib_dump(camada, op))`, `calib_dump` = erro do CPU F32 contra o dump no mesmo operador, `K_D = 2` (o mesmo do G2d, da G4a e da G4b). Só `shexp_gated` (2,2e-2 a 7,9e-2) e `ffn_out` (2,0e-2 a 7,2e-2).
  Grandes de propósito: o CPU F32 do motor já se afasta 1e-2 a 4e-2 do dump porque o llama.cpp requantiza a ativação em Q8_0 e o motor não (decisão do G1c). D pega erro grosso (expert trocado, peso errado, porta esquecida, shared expert ausente); NÃO pega erro fino.
  `ffn_out` contra o dump na calibração exclui tokens em que o CPU e o dump escolhem conjuntos de experts diferentes (em p1 e p2 não há nenhum).
- **Limite C** (GPU contra CPU) `= max(ATOL, K_C * calib_f64(camada, op))`, `calib_f64` = erro do CPU F32 contra um oráculo f64 independente do mesmo bloco (`oraculo_f64` em `tests/moe_gpu.rs`: roteador, softmax, pesos, SwiGLU e experts em f64, com os ids do CPU, entrada igual),
  ou seja, o arredondamento F32 puro do caminho CPU em p1 e p2. `K_C = 8` (o mesmo da G4a e da G4b). Limites C: `probs` 5,1e-6 a 7,7e-6; `moe_out` 3,9e-6 a 1,0e-5; `shexp_gated` 1,3e-6 a 7,6e-6; `ffn_out` 1,8e-6 a 8,2e-6.
  Verificação feita em CPU, antes do congelamento e sem nenhum resultado de GPU: um modelo F32 do que a GPU faz (`proxy_f32_com_somas_em_arvore_cabe_nos_limites_c`: 256 pistas com soma em árvore no roteador, 32 pistas por bloco Q8_0 com árvore, FMA nas duas variantes,
  `exp` com erro de 2 ulp) sobre as entradas de p1 consome no máximo 0,15 do limite C em `probs`, 0,16 em `moe_out`, 0,26 em `shexp_gated` e 0,22 em `ffn_out`; nenhum token de p1 troca o top-8 no proxy. `K_C` não foi mexido por causa disso.
- **`ATOL = 1e-6`**: piso (o mesmo do G2d, G4a e G4b). Todos os limites C ficam acima dele.
- **Regra do quase-empate (conjunto de experts diferente)**: não é limite de L2. A troca de conjunto entre GPU e CPU só é legal se cada id trocado estiver, na probabilidade do CPU, a no máximo `LIM_PROB = max(ATOL, K_C * calib_f64(camada, probs_abs))` da fronteira
  (média do 8º e do 9º), onde `probs_abs` é o erro ABSOLUTO máximo das probabilidades do CPU contra o oráculo f64 (1,0e-6 a 1,9e-6 por camada). É a regra provisória do G2a com a distância de 2e-4 trocada por um limite derivado da calibração (mais estreito, 100 vezes ou mais).
  Troca legal: `topk_ids`, `moe_out` e `ffn_out` (contra CPU) desse token são medidos, gravados com status `troca` e não contam como ACIMA; `probs` e `shexp_gated` continuam com limite. Troca ilegal: ACIMA.
  Contra o dump: `topk_ids` e `ffn_out` ficam `troca` quando a troca GPU-CPU é legal ou quando a marca do gerador diz que o CPU e o dump já divergem (conferida contra o dump); fora disso, `topk_ids` diferente do dump é ACIMA.
  As medidas `troca` continuam contadas (todo token tem as 8 comparações), então o total é fixo; o teste imprime o número de tokens com troca e o de tokens com a marca CPU-dump, e a tabela mostra cada uma. NaN ou Inf nunca é dispensado: uma medida não finita é ACIMA mesmo com status de troca (seção 3, item 2).
- Constantes (`ATOL`, `K_D`, `K_C`) estão no começo de `tests/moe_gpu.rs`, escolhidas ANTES de qualquer execução em GPU e nunca derivadas de um resultado da GPU nem de p4. A divisão dos kernels é `/` (IEEE):
  nenhum `true_div` (`tests/moe_gpu_compila.rs` confere `approx` e `flush_to_zero` ausentes no IR dos 5 kernels).
- Limites declarados: (i) `K_C`, `K_D` e a distância da regra do quase-empate são escolhas, não teoremas; (ii) a calibração é de CPU, então o limite C pressupõe que a GPU erre da mesma ordem do CPU contra a verdade: se a árvore do compilador ou o `exp` forem muito piores,
  o veredito é REPROVA e vale, sem mudar constante depois; (iii) o teste só roda com 8 de 128 experts por token e os mesmos 4.188 tokens; (iv) o roteamento só é medido contra o CPU nas probabilidades (o top-k é função delas); (v) as ativações ficam em F32 e o
  caminho do dump (Q8_0 requantizado) só entra pelos limites D; (vi) com o top-8 diferente em muitos tokens o critério não tem teto de contagem (cada troca precisa ser legal), e o teste imprime o total.

## 3. REPROVA (qualquer um)

1. Qualquer medida (camada, op, referência, caso, passo, token) com status `ACIMA`, isto é, acima do limite da seção 2 e fora da regra de troca legal.
2. NaN ou Inf em qualquer saída da GPU (medida = infinito).
3. Erro de compilação, de lançamento de kernel, de CUDA ou do cache em `gpu_moe_camada_a_camada` (o código sob teste falhou: o teste imprime `VEREDITO: REPROVA (erro de GPU: ...)`); lote, pino ou pouso preso no cache ao fim (`VEREDITO: REPROVA (o cache terminou com lote...)`).
4. O teto de 300 s estourar durante a execução (o teste de veredito não chegar ao fim).
5. Falha de `gpu_moe_erros_cache_e_determinismo`: acerto e falta, slot e pouso com bits diferentes, `PousoCheio` que não chegue como erro do cache, lote preso depois do erro, entrada recusada que não dê `ErroMoeGpu::Forma`, erro de CUDA.

## 4. SEM PROVA (não é aprovação)

Qualquer linha `IGNORADO` na saída; `LASTRO_G4C_REF` que não confere com `REF.sha256` (120 arquivos) ou com arquivos a mais; dumps do llama.cpp que não conferem com `DUMP.sha256` (4.803 arquivos); contagem de medidas diferente de **33.504** com os casos padrão (o roteiro zera `LASTRO_G4C_CASOS`, `LASTRO_G4C_CASO`,
`LASTRO_G4C_CALIB`, `LASTRO_G4C_TRAB`, `LASTRO_TESTES_DIR`, `LASTRO_DUMP_IR` e `G1_DUMP_P1` a `G1_DUMP_P4`, então o teste usa os casos e dumps padrão da calibração); referência CPU ou dump ausente, de tamanho ou forma errada ou não finito, entrada do gerador diferente do dump em algum bit ou marca CPU/dump
que não confere (o teste imprime `SEM-PROVA ...`); `tok.bin` com número de registros diferente do que o dump pede; calibração ausente ou sem alguma linha `(camada, op, referência)`; `CONGELADO.sha256` não conferir (o roteiro recusa antes de abrir CUDA);
nenhuma medida; o teste de veredito não ter rodado (`0 passed`); a placa, a potência (370 W) ou a lista de processos de computação diferentes do esperado (o roteiro recusa); dimensões do GGUF diferentes de 40 camadas, 128 experts, 8 usados, 512 e 512.

## 5. APROVA

Só se TODAS valerem, no log da execução única:
1. A linha `VEREDITO: PASSA` do teste `gpu_moe_camada_a_camada` e nenhuma linha `VEREDITO: REPROVA` ou `VEREDITO: SEM PROVA`.
2. Nenhuma linha `IGNORADO`; `test result` mostra os testes `gpu_moe_` executados (2 passed).
3. Medidas: 4.188 tokens x 8 comparações = 33.504; o log mostra `medidas: 33504; acima do limite: 0` (tabela `LASTRO_G4C_SAIDA`, coluna `status` só `ok` e `troca`).
4. Voxtype religado ao fim (`voxtype religado: active` se estava ativo).

O teste `gpu_moe_erros_cache_e_determinismo` não tem limite numérico próprio: suas asserções são exatas (bits iguais) e estão na seção 3, item 5.

## 6. O que a janela NÃO cobre

- Velocidade: cada lançamento espera a stream, as entradas sobem do host a cada token e a cópia do cache é síncrona por pedido; nada aqui mede latência por token, sobreposição de cópia com cálculo nem desempenho do cache (a taxa de acerto impressa é informativa).
- Norma pós-atenção, residual da FFN, integração com atenção e GDN, `lm_head`: G4d e G4e.
- Prefill em lote (o bloco roda token a token, como o CPU), contexto longo, p3.
- A ordem das somas da GPU não é fixada; o critério mede o efeito, não a ordem. Defeito F32 já presente no CPU está embutido na calibração.
- O dump não tem logits do roteador nem `moe_out`; esses operadores só têm a referência CPU (C). Não há comparação dos pesos normalizados contra o dump (eles entram em `moe_out` e `ffn_out`).
- Uso dos 128 experts com tokens reais além de p1, p2 e p4.

## 7. Congelamento

`CONGELADO.sha256` (esta pasta) fixa o sha256 de: este arquivo, `PLANO.md`, `calib-g4c-p1p2.tsv`, `calib-bruta/calib-p1.tsv` e `calib-p2.tsv`, `agrega-calib.py`, `janela-g4c.sh`, `REF.sha256` (sha256 dos 120 arquivos de referência CPU, que ficam fora do
repositório em `LASTRO_G4C_REF`; o roteiro os confere antes de parar o voxtype), `DUMP.sha256` (os 4.803 arquivos de dump lidos, conferidos em `~/.cache/lastro-testes`), `src/moe_gpu.rs`, `tests/moe_gpu.rs`, `tests/moe_gpu_compila.rs`, `src/cache_experts.rs`, `src/q8_gpu.rs`,
`src/orcamento_g4.rs`, `src/quant.rs` e, por conterem a referência CPU F32 que o teste usa, `src/qwen35.rs` e `src/qwen35_modelo.rs` (os mesmos bytes do `CRITERIO.sha256` do G2d e do `CONGELADO.sha256` da G4a e da G4b; este critério não os altera, nem altera nenhum arquivo congelado da G4a ou da G4b).
Mudou um byte de qualquer um depois do congelamento, o roteiro recusa a janela (SEM PROVA); a mudança abre uma versão nova deste critério, congelada antes da janela seguinte.
O binário da janela é `cargo test --release --test moe_gpu --no-run` a partir dessas fontes; o roteiro registra o sha256 do binário.
Reprodução em CPU da calibração e das referências: `g4c_gera_referencia_cpu` com `LASTRO_G4C_CASO=p1|p2|p4`, `LASTRO_G4C_REF`, `LASTRO_G4C_CALIB` (só p1 e p2) e `agrega-calib.py`.
