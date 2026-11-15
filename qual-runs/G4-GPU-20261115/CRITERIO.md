# G4a: critério da janela de GPU (congelado por `CONGELADO.sha256` antes de qualquer execução em GPU)

Etapa: núcleo recorrente do Gated DeltaNet na GPU (`rust/moe-rt/src/gdn_gpu.rs`), F32, estado por camada na VRAM. Plano das etapas:
`PLANO-ETAPAS.md` (esta pasta). Decisão técnica por delegação do Breno de 14/11/2026 22:57; KV 32/16 bits, 5090, Strata e push continuam com o Breno.

Teste: `rust/moe-rt/tests/gdn_gpu.rs`, os dois testes `gpu_gdn_*` (`--ignored --nocapture --test-threads=1`), Groot-19B-A3B Q8_0 real, RTX 3080 Ti,
`LASTRO_GPU_TESTES=1`, roteiro `janela-g4a.sh` (esta pasta), **uma execução só**, teto de **300 s**, sem repetição depois de REPROVA ou SEM PROVA
(nem com outro limite, outro binário ou outro log; corrigir o código abre uma etapa nova com critério novo).

## 1. O que é medido

Camada GDN a camada (as 30 camadas recorrentes das 40 do tronco), token a token, em três casos do G1: **p1** (prompt de 5 tokens + 4 decodes), **p2** (53 + 4) e
**p4** (37 + 4). Para cada camada e caso, a GPU começa com o estado ZERADO e acumula o PRÓPRIO estado entre os 5 passos (como o G2d). As entradas do núcleo
(`qkv`, `z`, `alpha`, `beta` brutos) vêm de `Camada::forward_token_traco` do CPU F32 com a entrada da camada tirada do dump (`model.input_embed` ou `l_out`
da camada anterior), gravadas por `g4a_gera_referencia_cpu` (CPU, sem GPU) em `LASTRO_G4A_REF`; a GPU e o CPU recebem exatamente os mesmos números. O `beta` bruto é reconstruído com a projeção F32 do CPU congelado (cópia local de `dot_f32`, 8 acumuladores) e o gerador exige que a sigmoide F32 dele coincida BIT A BIT com `lastro.beta_sigmoid` do CPU em todos os tokens de p1, p2 e p4 (revisão 222, P2).

Operadores (L2 relativo `||gpu - ref|| / ||ref||` em f64; se `||ref|| = 0`, a norma do erro):

| op | o que é | por | contra CPU (C) | contra dump (D) |
|---|---|---|---|---|
| `conv_silu` | saída da convolução causal + SiLU (8192) | token | sim | não existe no dump |
| `gdn_out` | saída da regra delta antes da norma (4096), o `attn_output` do dump | token | sim | sim |
| `lin_out` | `ssm_out(gn)`, o `linear_attn_out`: `gn` da GPU multiplicado em CPU pelo `ssm_out` Q8_0 com ativação F32 (`gemv_q8_0`) | token | sim | sim |
| `gate`, `bsig` | `softplus(alpha + dt_bias) * ssm_a` e `sigmoid(beta)` (32) | token | sim | não existe |
| `ssm` | estado recorrente `32 x 128 x 128` ao fim de cada passo | passo | sim | sim (`new_state`) |
| `conv` | estado da convolução `8192 x 3` ao fim de cada passo | passo | sim | sim (`conv_state_last`) |

Referência C = o CPU F32 de `qwen35.rs` (arquivo coberto pelo `CRITERIO.sha256` do G2/G2d, NÃO alterado). Referência D = o dump do llama.cpp CPU (G-1).

## 2. O limite e como foi justificado (SÓ com p1 e p2)

Tabela de calibração `calib-g4a-p1p2.tsv` (gerada em CPU por `g4a_gera_referencia_cpu` + `agrega-calib.py`, sem GPU; máximo sobre p1 e p2, por camada, op e
referência; nenhum número de p4 entrou: no p4 o gerador grava só as referências e não calcula comparação nenhuma, p4 é cego para este critério).

- **Limite D** (GPU contra dump) `= max(ATOL, K_D * calib_dump(camada, op))`, `calib_dump` = erro do CPU F32 contra o dump nos mesmos operadores, `K_D = 2` (o mesmo fator do G2d).
  Mede o quanto a GPU pode se afastar do llama.cpp sem ser pior que duas vezes o CPU. Os limites ficam entre 4,6e-3 e 7,1e-2 (conforme camada e op), grandes de propósito:
  o CPU F32 do motor já se afasta 1e-2 do dump porque o llama.cpp requantiza a ativação em Q8_0 e o motor não (decisão do G1c). A comparação D pega erro grosso
  (algoritmo errado, estado trocado, índice de cabeça errado); NÃO pega erro fino.
- **Limite C** (GPU contra CPU) `= max(ATOL, K_C * calib_f64(camada, op))`, `calib_f64` = erro do CPU F32 contra um oráculo f64 do mesmo núcleo (escrito de forma independente
  em `tests/gdn_gpu.rs`, `Oraculo`) com as mesmas entradas, ou seja, o arredondamento F32 puro do caminho CPU em p1 e p2 (1e-7 a 5e-7). `K_C = 8`: a GPU soma em outra
  ordem (árvore do compilador) e usa `exp` da GPU; a diferença esperada GPU-CPU é da ordem de uma a duas vezes esse arredondamento (|GPU - CPU| <= |GPU - verdade| + |CPU - verdade|),
  e o fator 8 dá folga de ordem de soma e de `exp` aproximado sem aceitar erro de algoritmo (que aparece em 1e-3 a 1e-1). Limites: 1,0e-6 a 4,14e-6.
  Verificação feita em CPU, antes do congelamento: um proxy F32 do kernel com somas em árvore e a conta de Kahan nas portas (com divisão IEEE `(log(u)*t)/du`, sem `true_div` aproximado; `grep -c approx` dá 0 nos IR dos 5 kernels) consome 0,14 do limite C do `gdn_out` e 0,09 do `ssm`
  (`proxy_f32_com_somas_em_arvore_cabe_nos_limites_c`); a conta ingênua `log(1+exp(x))` das portas consumia 2,15 do limite e por isso o kernel usa o truque de Kahan.
- **`ATOL = 1e-6`**: piso (o mesmo do G2d), vale quando a calibração é zero (o estado da convolução é cópia exata das entradas: `conv_silu`, `conv`).
- Constantes (`ATOL`, `K_D`, `K_C`) estão no começo de `tests/gdn_gpu.rs`, escolhidas ANTES de qualquer execução em GPU e nunca derivadas de um resultado da GPU nem de p4.
- Limites declarados: (i) `K_C` e `K_D` são escolhas, não teoremas; (ii) a calibração é de CPU, então o limite C pressupõe que a GPU erre da mesma ordem do CPU contra a
  verdade: se o kernel acumular em outra precisão ou a árvore do compilador for muito diferente, o veredito é REPROVA e vale, sem mudar constante depois; (iii) p1 e p2 têm até 57 tokens:
  não há termo de contexto (o GDN não tem contexto, o estado é de tamanho fixo, mas o erro do estado pode crescer com os tokens; p4 tem 41 e p3 de 2,2 mil NÃO está na janela).

## 3. REPROVA (qualquer um)

1. Qualquer medida (camada, op, referência, caso, passo) acima do limite da seção 2.
2. NaN ou Inf em qualquer saída ou estado da GPU (medida = infinito).
3. Erro de compilação, de lançamento de kernel ou de CUDA em `gpu_gdn_camada_a_camada` (o código sob teste falhou: o teste imprime `VEREDITO: REPROVA (erro de GPU: ...)`).
4. O teto de 300 s estourar durante a execução (o teste de veredito não chegar ao fim).

## 4. SEM PROVA (não é aprovação)

Qualquer linha `IGNORADO` na saída; `LASTRO_G4A_REF` que não confere com `REF.sha256` (180 arquivos) ou com arquivos a mais; contagem de medidas diferente de 24.270 com os casos padrão (p1, p2, p4; o roteiro zera `LASTRO_G4A_CASOS`, `LASTRO_TESTES_DIR` e `G1_DUMP_P*`, então o teste usa os casos e dumps padrão da calibração); referência CPU ou dump ausente, de tamanho ou forma errada ou não finito (o teste imprime `SEM-PROVA ...`); calibração ausente ou sem alguma
linha `(camada, op, referência)`; `CONGELADO.sha256` não conferir (o roteiro recusa antes de abrir CUDA); nenhuma medida; o teste de veredito não ter rodado (`0 passed`); a placa,
a potência (370 W) ou a lista de processos de computação diferentes do esperado (o roteiro recusa).

## 5. APROVA

Só se TODAS valerem, no log da execução única:
1. A linha `VEREDITO: PASSA` do teste `gpu_gdn_camada_a_camada` e nenhuma linha `VEREDITO: REPROVA` ou `VEREDITO: SEM PROVA`.
2. Nenhuma linha `IGNORADO`; `test result` mostra os testes `gpu_gdn_` executados (2 passed; se o sintético falhar por CUDA, o veredito já é REPROVA pelo item 3 da seção 3, pois o mesmo kernel falharia no principal).
3. Medidas: 30 camadas x (9 + 57 + 41) tokens x 7 comparações por token, mais 30 x 15 passos x 4 comparações por passo (tabela `LASTRO_G4A_SAIDA`, coluna `status` toda `ok`); o log mostra `medidas: 24270; acima do limite: 0`.
4. Voxtype religado ao fim (`voxtype religado: active` se estava ativo).

O teste sintético (`gpu_gdn_sintetico_diagnostico`, entradas aleatórias contra o oráculo f64) é SÓ DIAGNÓSTICO: imprime os erros e só falha por NaN/Inf ou erro de CUDA; os números dele não entram em nenhum limite.

## 6. O que a janela NÃO cobre

- As projeções Q8_0 que alimentam o núcleo (`attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`) e a que o consome (`ssm_out` na GPU): aqui as entradas vêm do CPU e a `ssm_out` roda em CPU sobre o `gn` da GPU. O kernel Q8_0 foi validado no G1g; sua integração é G4c/G4d.
- Camadas de atenção, MoE, norma de entrada, residual, `lm_head`, KV: G4b a G4e.
- Velocidade: cada lançamento espera a stream (`sync_on`); nada aqui mede latência por token nem ocupação da VRAM.
- Contexto longo (p3, 2,2 mil tokens): fora da janela; o estado GDN não depende do contexto.
- Prefill em lote: o núcleo roda token a token (como o CPU); um kernel de prefill por blocos (chunked) só entra se a medida pedir.
- A ordem das somas da GPU não é fixada (árvore do `reduce_sum`); o critério mede o efeito, não a ordem. Defeito F32 já presente no CPU está embutido na calibração (limite D e C pressupõem o CPU correto, que é o piso do G1c/G2a).
- Estados GDN em F16: não existe neste desenho (F32 sempre, decisão do plano).

## 7. Congelamento

`CONGELADO.sha256` (esta pasta) fixa o sha256 de: este arquivo, `calib-g4a-p1p2.tsv`, `agrega-calib.py`, `janela-g4a.sh`, `src/gdn_gpu.rs`, `tests/gdn_gpu.rs`, `tests/gdn_gpu_compila.rs`,
`PLANO-ETAPAS.md`, `REF.sha256` (sha256 dos 180 arquivos de referência CPU, que ficam fora do repositório em `LASTRO_G4A_REF`; o roteiro os confere antes de parar o voxtype) e, por conter a referência CPU F32 que o teste usa, `src/qwen35.rs` e `src/qwen35_modelo.rs` (os mesmos bytes do `CRITERIO.sha256` do G2d; este critério não os altera).
Mudou um byte de qualquer um depois do congelamento, o roteiro recusa a janela (SEM PROVA); a mudança abre uma versão nova deste critério, congelada antes da janela seguinte.
O binário da janela é `cargo test --release --test gdn_gpu --no-run` a partir dessas fontes; o roteiro registra o sha256 do binário.
Reprodução em CPU da calibração e das referências: `g4a_gera_referencia_cpu` com `LASTRO_G4A_CASO=p1|p2|p4`, `LASTRO_G4A_REF`, `LASTRO_G4A_CALIB` (só p1 e p2) e `agrega-calib.py`.
