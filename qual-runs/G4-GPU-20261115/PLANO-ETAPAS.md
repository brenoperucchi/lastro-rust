# G4 na GPU: plano das etapas (15/11/2026)

Base: `docs/PLANO-fase-modelo-maior-que-a-placa-20261114.md` (linha G4), `qual-runs/G4-INTEGRACAO-20261114/DESENHO.md` e `contas-vram.tsv` (orçamento, parte sem GPU, já entregue), kernel Q8_0 do
G1g, cache real do G3b. Groot-19B-A3B Q8_0 (`qwen35moe`: 40 camadas, 30 GDN + 10 atenção, 128 experts top-8 + shared expert), RTX 3080 Ti de 12 GB.
Decisões técnicas por delegação do Breno de 14/11 22:57 (contexto alvo 32.768 em KV F32 no orçamento). Ficam com o Breno: KV 32/16 bits, 5090, Strata, push.

## Regras comuns a todas as etapas

1. Uma etapa é pequena e verificável: um módulo novo, testes de CPU/IR que compilam sempre, UM teste de GPU `#[ignore]` com `LASTRO_GPU_TESTES=1`, e um critério.
2. **Critério congelado por sha256 (`CONGELADO.sha256`) antes da janela**, com revisão antes da janela. Uma execução, teto de 300 s, nunca repetir depois de REPROVA ou SEM PROVA (correção abre etapa/critério novo).
3. Limite derivado SÓ da calibração em CPU com p1 e p2 (dumps `~/.cache/lastro-testes/g1-p1`, `g1-p2`); p4 fica cego até a janela da etapa (o gerador de referência não calcula comparação em p4); p3 só como diagnóstico, se a etapa pedir contexto longo.
4. Referência de cada etapa: o CPU F32 de `qwen35.rs`/`qwen35_modelo.rs` com a ENTRADA tirada do dump (teacher forcing, sem cascata entre camadas, como o G2d), mais o próprio dump. Esses dois arquivos e os `CRITERIO.sha256` do G2/G2d não são alterados.
5. A GPU só roda em janela autorizada pelo Breno: roteiro baseado em `G3B-CACHE-REAL-20261114/janela-g3b.sh` (UUID da 3080 Ti por variável de ambiente, potência 370 W conferida, lista de processos vazia, voxtype parado e religado, nunca a 5090, nunca parar o Strata).
6. Cada etapa fecha com revisão nível 2 e commit próprio (como o resto da fase).
7. Kernels no padrão do crate (cutile-rs, sem `.cu`); cada etapa tem teste de compilação até o IR do Tile (`sm_120`) nas formas do Groot, que roda em CPU.
8. F32 sempre para estado GDN, conv e (por padrão) KV; KV F16 só depois da decisão do Breno (`FormatoKv` do orçamento).

## G4a: núcleo GDN + conv em F32 e estado por camada (ENTREGUE em CPU/IR; janela pendente)

- Código: `rust/moe-rt/src/gdn_gpu.rs` (5 kernels: `gdn_gates`, `gdn_conv`, `gdn_estado`, `gdn_saida`, `gdn_norma_porta`; `GdnGpu` com estado `[3, canais]` e `[32*128, 128]`; `GdnRascunho` compartilhável).
- Mede: `conv_silu`, `gdn_out`, `lin_out` por token; `gate`, `bsig`; estado `ssm` e `conv` ao fim de cada passo; em p1, p2 e p4, 30 camadas GDN, com estado próprio da GPU.
- Contra: CPU F32 (`Camada::forward_token_traco`, entrada do dump) e dump (`attn_output`, `linear_attn_out`, `new_state`, `conv_state_last`).
- Tolerância: `max(1e-6, 8 x erro F32 do CPU contra oráculo f64)` para GPU-CPU; `max(1e-6, 2 x erro CPU-dump)` para GPU-dump; ambos de p1+p2 (`CRITERIO.md`).
- NÃO cobre: projeções Q8_0, atenção, MoE, residual, velocidade, contexto longo, prefill em lote.
- VRAM: estado de 30 camadas 65.863.680 B (igual ao `orcamento_g4`), mais um rascunho compartilhado de 2,2 MiB; cópia device-para-device de 2 MiB por camada GDN por token (custo a medir no G4d).

## G4b: bloco de atenção Qwen3.5 completo (10 camadas), KV F32 parametrizável

- Escopo: projeção Q com porta (Q e gate juntos, `n_head * head_dim * 2`), K e V por Q8_0 (kernel G1g), norma RMS por cabeça em Q e K, IMRoPE (64 dims, setores `[11,11,10,0]`, pares `(i, i+32)`, posições t/h/w iguais em texto), escrita no KV por camada (`[max_len, 2*256]` por token, F32, `FormatoKv` como parâmetro), atenção GQA 16/2 com D=256 (`gpu_model::attention`, já testada no G1g), saída vezes `sigmoid(porta)`, projeção de saída Q8_0, residual.
- Mede: Q/K pós-norma, Q/K pós-RoPE, saída da atenção antes e depois da `wo`, `l_out` parcial (residual da atenção), K e V gravados no cache; token a token em p1, p2 e p4 (as 10 camadas), KV próprio da GPU acumulando nos 5 passos; posição absoluta do dump.
- Contra: `Camada` do CPU F32 (camada de atenção, entrada do dump) e dump (`attn_output`, `attn_residual`); tolerância `max(atol, K x calib)` por operador, da calibração em CPU com p1 e p2 (mesmo método do G4a: CPU-dump com K=2, e CPU-f64 com K a justificar para a soma de 256 e de 2048 termos).
- NÃO cobre: MoE, contexto longo (p3 só como diagnóstico, com `n` de posições grande, para ver o erro da atenção crescer), KV F16, prefill em lote, tamanho de `max_len` além do contexto alvo.
- Pontos de atenção: o `attn_split` tem `BN=64` posições por fatia; o cache precisa de `max_len` múltiplo de 64; a porta e o RoPE parcial (só 64 das 256 dims) são operadores novos de kernel; um teste de CPU confere `rope_cache` contra a fórmula por posição.

## G4c: MoE (roteador, top-8, shared expert) com `CacheExperts` e kernel Q8_0

- Escopo: roteador F32 (`ffn_gate_inp`, `128 x 2048`) em GPU ou host (decisão da etapa: o top-8 sobre 128 valores é barato no host, o que força uma sincronização por camada, como o `gpu_model` faz hoje), softmax e renormalização dos 8, expert por `gemv_q8_expert` sobre o slot do `CacheExperts` (gate, up, SwiGLU, down), shared expert com porta sigmoide, soma ponderada; eventos de acerto, falta, bypass e despejo do G3b em uso real.
- Mede: `ffn_moe_topk` (conjunto), `ffn_moe_weights_norm`, `ffn_shexp_gated`, `ffn_out`; por camada (40) em p1, p2 e p4; o cache com orçamento real (sobra do `orcamento_g4`) e experts lidos do arquivo.
- Contra: CPU F32 (`Camada::ffn`, entrada do dump) e dump. A regra do G2/G2d para troca de expert em quase-empate (conjunto trocado só com teto grosseiro, medida e relatada) vale igual; a calibração p1/p2 define os limites por camada e o teto de troca.
- NÃO cobre: velocidade do cache (taxa de acerto sob carga real), contexto longo, concorrência com o Strata.
- Pontos de atenção: erro do roteador F32 em GPU vs CPU pode trocar expert em quase-empate com mais frequência (soma de 2048 termos em ordem diferente); o critério reporta quantas trocas e a distância à fronteira, sem aceitar troca longe da fronteira (regra do G2a).

## G4d: forward completo de camada e depois do modelo (teacher forcing e livre)

- G4d-1, camada: norma de entrada, mixer (GDN ou atenção), residual, norma pós-atenção, MoE, residual; `l_out` camada a camada com a entrada do dump, as 40 camadas, p1, p2 e p4. Referência: `Modelo::forward_camada_isolada` e dump `l_out`; limite por camada pelo método do G2d (`max(atol, K3 x calib)` p1+p2, K3 = 2) com a regra de tokens sem troca de expert.
- G4d-2, modelo: embedding na GPU, 40 camadas encadeadas (sem teacher forcing), `output_norm`, `lm_head` Q8_0 (540 MB), logits. Referência: CPU F32 (`Modelo`) e `result_output` do dump; os critérios do G2 (greedy dos ids de p1, p2, p4, margem, KL dos logits) sobre a GPU, calibrados em p1/p2.
- NÃO cobre: texto longo (p3 só como diagnóstico), temperatura, prompts novos.
- Aqui entra a primeira medida de velocidade (tokens por segundo, latência por camada) e a remoção dos `sync_on` por lançamento (cadeia assíncrona com uma sincronização por camada pelo top-8), sem mexer na aritmética (os kernels de G4a a G4c ficam congelados).

## G4e: orçamento de VRAM medido, regressão Granite e fechamento

- Mede de fora (NVML) e por `cuMemGetInfo`: VRAM antes e depois de cada alocação (pesos densos, output, embedding, estado GDN/conv, KV por contexto 4.096, 16.384 e 32.768, workspace, rascunho, pools do cache), pico real do passo, folga real do contexto CUDA e do cuBLAS (declarada em 1 GiB, a medir), pouso do bypass; confronta com `orcamento_g4::orcamento()` e `contas-vram.tsv`; a diferença decide a folga e o `sobra_cache`.
- Regressão Granite: a suíte antiga do motor (BF16, `granitemoe`) passa igual, com os hashes dos logits do A1 conferidos; nenhum arquivo do Granite é alterado nas etapas anteriores.
- Contexto: geração até 32.768 posições em GPU para medir a VRAM do KV F32 (só a medida; a qualidade em contexto longo fica no diagnóstico p3).
- Entrega ao Breno: tabela de VRAM medida, F32 contra F16 do KV com os números de contexto longo (a decisão é dele), recomendação do cache mínimo.
- NÃO cobre: B (`qwen4exp`), 5090, Strata.

## Ordem e dependências

G4a (feito em CPU/IR) -> janela G4a -> G4b -> G4c (usa G3b e G1g) -> G4d-1 -> G4d-2 -> G4e. G4b e G4c são independentes entre si (podem ser escritas em paralelo; as janelas são sequenciais). Cada janela usa a 3080 Ti por poucos minutos e exige aval do Breno.
