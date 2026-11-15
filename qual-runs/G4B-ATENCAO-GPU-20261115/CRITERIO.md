# G4b: critério da janela de GPU (congelado por `CONGELADO.sha256` antes de qualquer execução em GPU)

Etapa: bloco de atenção do Qwen3.5 na GPU (`rust/moe-rt/src/atn_gpu.rs`), F32, KV cache por camada na VRAM. Plano: `PLANO.md` (esta pasta) e `qual-runs/G4-GPU-20261115/PLANO-ETAPAS.md`.
Decisão técnica por delegação do Breno de 14/11/2026 22:57; KV de 32 ou 16 bits, 5090, Strata e push continuam com o Breno.

Teste: `rust/moe-rt/tests/atn_gpu.rs`, os dois testes `gpu_atn_*` (`--ignored --nocapture --test-threads=1`), Groot-19B-A3B Q8_0 real, RTX 3080 Ti, `LASTRO_GPU_TESTES=1`,
roteiro `janela-g4b.sh` (esta pasta), **uma execução só**, teto de **300 s**, sem repetição depois de REPROVA ou SEM PROVA (nem com outro limite, outro binário ou outro log;
corrigir o código abre uma etapa nova com critério novo).

## 1. O que é medido

Camada de atenção a camada (as 10 camadas de atenção das 40: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39), token a token, em três casos do G1: **p1** (prompt de 5 tokens + 4 decodes), **p2** (53 + 4) e
**p4** (37 + 4). Para cada camada e caso a GPU começa com o cache VAZIO (posição 0) e acumula o PRÓPRIO cache entre os 5 passos, na posição absoluta do dump; a capacidade do cache é de 64 posições.
As entradas do núcleo (`q` com porta, `k`, `v` brutos) vêm do CPU F32: `Camada::forward_token_traco` com a entrada da camada tirada do dump (`model.input_embed` ou `l_out` da camada anterior) dá o
`attn_norm`, e o gerador `g4b_gera_referencia_cpu` projeta `q`, `k`, `v` com `gemv_q8_0` (ativação F32, o mesmo do CPU) e roda uma réplica local F32 do núcleo; ele exige que a réplica
reproduza BIT A BIT o `attn_output` (depois de `wo`) e o `attn_residual` do traço do CPU em todos os tokens de p1, p2 e p4. A GPU e o CPU recebem exatamente os mesmos números.

Operadores (L2 relativo `||gpu - ref|| / ||ref||` em f64; se `||ref|| = 0`, a norma do erro):

| op | o que é | por | contra CPU (C) | contra dump (D) |
|---|---|---|---|---|
| `q_norm` | Q depois da norma RMS por cabeça (4096) | token | sim | não existe |
| `k_norm` | K depois da norma (512) | token | sim | não existe |
| `q_rope`, `k_rope` | depois do IMRoPE | token | sim | não existe |
| `att` | saída da atenção antes da porta (4096) | token | sim | não existe |
| `att_porta` | `att * sigmoid(porta)`, entrada de `wo` (4096) | token | sim | não existe |
| `attn_out` | `wo(att_porta)`: o `att_porta` da GPU multiplicado em CPU por `wo` Q8_0 com ativação F32 (`gemv_q8_0`), 2048 | token | sim | sim (`attn_output`) |
| `attn_res` | `x + attn_out`, o `attn_residual` (2048) | token | sim | sim (`attn_residual`) |
| `k_cache`, `v_cache` | cache inteiro até o fim do passo (`posições x 512`) | passo | sim | não existe |

Referência C = o CPU F32 de `qwen35.rs` (arquivo coberto pelo `CRITERIO.sha256` do G2/G2d, NÃO alterado) e, para os operadores internos, a réplica local F32 que o gerador prova idêntica a ele nas saídas. Referência D = o dump do llama.cpp CPU (G-1).
Na última camada (39) o llama.cpp corta o prefill para o último token antes da FFN, então o dump de `attn_residual` do passo 0 tem uma linha só (a do último token); só ela entra na comparação D desse passo.

## 2. O limite e como foi justificado (SÓ com p1 e p2)

Tabela de calibração `calib-g4b-p1p2.tsv` (gerada em CPU por `g4b_gera_referencia_cpu` + `agrega-calib.py`, sem GPU; máximo sobre p1 e p2, por camada, op e referência: 10 camadas x 12 pares = 120 chaves;
nenhum número de p4 entrou: no p4 o gerador grava só as referências e não calcula comparação nenhuma, p4 é cego para este critério).

- **Limite D** (GPU contra dump) `= max(ATOL, K_D * calib_dump(camada, op))`, `calib_dump` = erro do CPU F32 contra o dump nos mesmos operadores, `K_D = 2` (o mesmo fator do G2d e do G4a). Limites entre 1,2e-2 e 6,7e-2.
  Grandes de propósito: o CPU F32 do motor já se afasta 1e-2 a 3e-2 do dump porque o llama.cpp usa flash attention F16, KV em F16 e requantiza a ativação em Q8_0 e o motor não (decisão do G1c). D pega erro grosso (índice de cabeça trocado, posição errada, RoPE errado, porta esquecida); NÃO pega erro fino.
- **Limite C** (GPU contra CPU) `= max(ATOL, K_C * calib_f64(camada, op))`, `calib_f64` = erro do CPU F32 contra um oráculo f64 do mesmo núcleo (escrito de forma independente em `tests/atn_gpu.rs`, `nucleo_f64`) com as mesmas entradas
  e a MESMA tabela do RoPE (F32 promovida), ou seja, o arredondamento F32 puro do caminho CPU em p1 e p2 (6e-8 a 1,1e-6). `K_C = 8` (o mesmo da G4a, que passou com razão máxima 0,38): a GPU soma em outra ordem (árvore do compilador)
  e usa `exp` da GPU; a diferença esperada GPU-CPU é da ordem de uma a duas vezes esse arredondamento. Limites C: `q_norm`, `k_norm`, `q_rope`, `k_rope`, `k_cache`, `v_cache` ficam no piso de 1e-6; `att` 1,1e-6 a 5,8e-6;
  `att_porta` 1,7e-6 a 5,8e-6; `attn_out` 2,8e-6 a 8,7e-6; `attn_res` 1,05e-6 a 7,3e-6.
  Verificação feita em CPU, antes do congelamento: um proxy F32 do kernel com somas em árvore (256 dimensões, 64 posições, normas) e `exp` com erro de 2 ulp (`proxy_f32_com_somas_em_arvore_cabe_nos_limites_c`) consome no máximo
  0,09 do limite C em `q_rope`, 0,19 em `att` e 0,23 em `att_porta`.
- **`ATOL = 1e-6`**: piso (o mesmo do G2d e da G4a), vale quando a calibração é zero ou minúscula (`v_cache` é cópia exata de `v`; `k_cache`, `q_norm`, `k_norm`, `q_rope`, `k_rope` têm calibração de 6e-8 a 1,2e-7).
- Constantes (`ATOL`, `K_D`, `K_C`) estão no começo de `tests/atn_gpu.rs`, escolhidas ANTES de qualquer execução em GPU e nunca derivadas de um resultado da GPU nem de p4. A divisão dos kernels é `/` (IEEE, `nearest_even`):
  nenhum `true_div` (`grep -c approx` dá 0 no IR dos 5 kernels; `tests/atn_gpu_compila.rs` confere `approx` e `flush_to_zero` ausentes).
- Limites declarados: (i) `K_C` e `K_D` são escolhas, não teoremas; (ii) a calibração é de CPU, então o limite C pressupõe que a GPU erre da mesma ordem do CPU contra a verdade: se a árvore do compilador ou o `exp` forem muito piores,
  o veredito é REPROVA e vale, sem mudar constante depois; (iii) p1, p2 e p4 têm no máximo 57 posições (uma fatia de 64): a segunda passada (`atn_combine`) combina UM bloco e o caminho com várias fatias (`len > 64`)
  NÃO é coberto por este critério, só pelo teste sintético de diagnóstico, que não tem limite; (iv) o RoPE usa posições t/h/w iguais (texto) e a extra 0; (v) as projeções Q8_0 não rodam na GPU; (vi) KV F16 não é medido.

## 3. REPROVA (qualquer um)

1. Qualquer medida (camada, op, referência, caso, passo) acima do limite da seção 2.
2. NaN ou Inf em qualquer saída ou cache da GPU (medida = infinito).
3. Erro de compilação, de lançamento de kernel ou de CUDA em `gpu_atn_camada_a_camada` (o código sob teste falhou: o teste imprime `VEREDITO: REPROVA (erro de GPU: ...)`), ou posição da GPU diferente da absoluta.
4. O teto de 300 s estourar durante a execução (o teste de veredito não chegar ao fim).
5. Falha de `gpu_atn_sintetico_diagnostico` por NaN/Inf, erro de CUDA, passo com cache cheio que não devolva `ErroAtnGpu::Forma`, posição que mova depois de uma recusa, ou o passo 0 depois do `reset` diferir do primeiro (as asserções dele; os erros numéricos que ele imprime não têm limite).

## 4. SEM PROVA (não é aprovação)

Qualquer linha `IGNORADO` na saída; `LASTRO_G4B_REF` que não confere com `REF.sha256` (60 arquivos) ou com arquivos a mais; dumps do llama.cpp que não conferem com `DUMP.sha256` (603 arquivos); contagem de medidas diferente de **10.908**
com os casos padrão (p1, p2, p4; o roteiro zera `LASTRO_G4B_CASOS`, `LASTRO_G4B_CASO`, `LASTRO_G4B_CALIB`, `LASTRO_TESTES_DIR` e `G1_DUMP_P1` a `G1_DUMP_P4`, então o teste usa os casos e dumps padrão da calibração); referência CPU ou dump ausente, de tamanho ou forma
errada ou não finito (o teste imprime `SEM-PROVA ...`); calibração ausente ou sem alguma linha `(camada, op, referência)`; `CONGELADO.sha256` não conferir (o roteiro recusa antes de abrir CUDA); nenhuma medida; o teste de veredito não ter rodado (`0 passed`);
a placa, a potência (370 W) ou a lista de processos de computação diferentes do esperado (o roteiro recusa); dimensões do GGUF diferentes de 16/2/256/64 e setores `[11, 11, 10, 0]`.

## 5. APROVA

Só se TODAS valerem, no log da execução única:
1. A linha `VEREDITO: PASSA` do teste `gpu_atn_camada_a_camada` e nenhuma linha `VEREDITO: REPROVA` ou `VEREDITO: SEM PROVA`.
2. Nenhuma linha `IGNORADO`; `test result` mostra os testes `gpu_atn_` executados (2 passed).
3. Medidas: 10 camadas x (107 tokens x 10 comparações + 15 passos x 2 comparações) menos 92 comparações `attn_res` contra o dump que o llama.cpp não gera (última camada, passo 0: 4 + 52 + 36) = 10.908; o log mostra
   `medidas: 10908; acima do limite: 0` (tabela `LASTRO_G4B_SAIDA`, coluna `status` toda `ok`).
4. Voxtype religado ao fim (`voxtype religado: active` se estava ativo).

O teste sintético (`gpu_atn_sintetico_diagnostico`, entradas aleatórias contra o oráculo f64, 640 posições) é DIAGNÓSTICO nos números: imprime os erros, que não entram em nenhum limite; as asserções dele estão na seção 3, item 5.

## 6. O que a janela NÃO cobre

- As projeções Q8_0 que alimentam o núcleo (`attn_q`, `attn_k`, `attn_v`) e a que o consome (`attn_output` na GPU): as entradas vêm do CPU e `wo` roda em CPU sobre o `att_porta` da GPU. O kernel Q8_0 foi validado no G1g; a integração é G4c/G4d.
- MoE, norma de entrada, norma pós-atenção, residual da FFN, `lm_head`: G4c a G4e.
- Velocidade: cada lançamento espera a stream (`sync_on`) e as entradas sobem do host a cada passo; nada aqui mede latência por token nem ocupação da VRAM.
- Contexto longo: p3 fora da janela; atenção com mais de uma fatia de 64 posições só no sintético de diagnóstico.
- KV F16 na GPU (recusado pelo código; a escolha é do Breno). O KV F32 de 10 camadas em 32.768 posições ocupa 1.342.177.280 bytes (teste de CPU contra o `orcamento_g4`).
- Prefill em lote: o núcleo roda token a token, como o CPU.
- A ordem das somas da GPU não é fixada; o critério mede o efeito, não a ordem. Defeito F32 já presente no CPU está embutido na calibração (os limites C e D pressupõem o CPU correto, que é o piso do G1c/G2a).
- O dump não tem Q, K, V nem o cache; esses operadores só têm a referência CPU (C).

## 7. Congelamento

`CONGELADO.sha256` (esta pasta) fixa o sha256 de: este arquivo, `PLANO.md`, `calib-g4b-p1p2.tsv`, `calib-bruta/calib-p1.tsv` e `calib-p2.tsv`, `agrega-calib.py`, `janela-g4b.sh`, `REF.sha256` (sha256 dos 60 arquivos de referência CPU, que ficam fora do
repositório em `LASTRO_G4B_REF`; o roteiro os confere antes de parar o voxtype), `DUMP.sha256` (os 603 arquivos de dump lidos, conferidos em `~/.cache/lastro-testes`), `src/atn_gpu.rs`, `tests/atn_gpu.rs`, `tests/atn_gpu_compila.rs`, `src/orcamento_g4.rs`, `src/quant.rs` e, por
conterem a referência CPU F32 que o teste usa, `src/qwen35.rs` e `src/qwen35_modelo.rs` (os mesmos bytes do `CRITERIO.sha256` do G2d e do `CONGELADO.sha256` da G4a; este critério não os altera, nem altera nenhum arquivo congelado da G4a).
Mudou um byte de qualquer um depois do congelamento, o roteiro recusa a janela (SEM PROVA); a mudança abre uma versão nova deste critério, congelada antes da janela seguinte.
O binário da janela é `cargo test --release --test atn_gpu --no-run` a partir dessas fontes; o roteiro registra o sha256 do binário.
Reprodução em CPU da calibração e das referências: `g4b_gera_referencia_cpu` com `LASTRO_G4B_CASO=p1|p2|p4`, `LASTRO_G4B_REF`, `LASTRO_G4B_CALIB` (só p1 e p2) e `agrega-calib.py`.
