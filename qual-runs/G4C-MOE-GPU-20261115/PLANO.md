# G4c: bloco MoE do Qwen3.5 na GPU, plano curto (15/11/2026)

Parte do `qual-runs/G4-GPU-20261115/PLANO-ETAPAS.md` (linha G4c). Decisões técnicas por delegação do Breno de 14/11 22:57. Ficam com o Breno: KV de 32 ou 16 bits, 5090, Strata, push.

## O que a G4c mede

As 40 camadas do Groot-19B-A3B Q8_0 têm MoE (as 30 camadas GDN e as 10 de atenção; o MoE é a FFN de todas, com 128 experts, 8 usados, 512 por expert e um shared expert de 512), token a token, em p1 (5 + 4 tokens), p2 (53 + 4) e p4 (37 + 4). A entrada é o `attn_post_norm` do dump do llama.cpp (sem cascata entre camadas); na camada 39 o llama.cpp corta o prefill para o último token antes da FFN, então o passo 0 tem uma linha só (4.188 tokens no total, `39 x 107 + 15`).

Operadores novos na GPU (`rust/moe-rt/src/moe_gpu.rs`, 5 kernels): produto F32 do roteador (`moe_router`, também usado para a porta do shared expert com uma linha), `silu(gate) * up` com divisão IEEE, soma ponderada `acc + dn * peso`, porta `shexp * sigmoid(p)` e a soma final. Os produtos Q8_0 dos experts e do shared expert usam o kernel do G1g (`q8_gpu::gemv_q8_expert` e `gemv_q8`) sobre os slots do `CacheExperts` do G3b (experts) e sobre bytes próprios na VRAM (shared expert).

Medido por token: contra o CPU `probs`, `topk_ids`, `moe_out` (soma ponderada dos experts), `shexp_gated`, `ffn_out`; contra o dump `topk_ids`, `shexp_gated`, `ffn_out` (8 comparações, 33.504 no total). Referências com a MESMA entrada para todos:

- C, o CPU F32 de `qwen35.rs` (`Camada::ffn` sobre o `attn_post_norm` do dump; arquivo coberto pelo `CRITERIO.sha256` do G2/G2d, NÃO alterado). O gerador (`g4c_gera_referencia_cpu`) grava a entrada byte a byte e exige que uma réplica local F32 (roteador, `decide` do módulo, `gemv_q8_0` por expert, SwiGLU, soma ponderada, shared expert) reproduza BIT A BIT probabilidades, top-8, pesos normalizados, `moe_out`, `shexp_gated` e `ffn_out` do traço do CPU, em todos os tokens de p1, p2 e p4. A GPU relê o `attn_post_norm` do dump e o teste prova bit a bit que é a entrada gravada pelo gerador.
- D, o dump do llama.cpp (`ffn_moe_topk`, `ffn_shexp_gated`, `ffn_out`).

## Troca de conjunto de experts entre GPU e CPU

O roteador roda em duas partes: os logits na GPU (produto F32 `[128, 2048] x [2048]`) e, no host, `decide` (softmax, top-8 com desempate pelo menor índice, normalização dos pesos), cópia exata das contas do CPU provada bit a bit contra o traço do CPU no gerador. O host precisa dos ids para pedir os experts ao cache, então o top-8 é função dos logits e só pode diferir do CPU por causa dos logits da GPU. O critério mede os logits (as `probs`, softmax deles, L2 com limite da calibração) e o top-8 à parte:

- Mesmo conjunto: a GPU compara `moe_out`, `ffn_out` etc. com o limite normal. Se só a ordem muda, a soma ponderada muda por arredondamento e o limite cobre.
- Conjunto diferente: legal só pela regra do quase-empate do G2a, com limite derivado da calibração: cada id trocado precisa estar, na probabilidade do CPU, a no máximo `max(1e-6, 8 x calibração do erro absoluto das probabilidades CPU contra f64)` da fronteira (média do 8º e do 9º). Troca legal: `topk_ids`, `moe_out` e `ffn_out` desse token são MEDIDOS e gravados com status `troca` e ficam fora do limite (o expert diferente muda a saída por construção); `shexp_gated` e `probs` seguem com o limite. Troca fora da regra: ACIMA (REPROVA).
- A contagem de medidas não muda com as trocas (todas as 8 comparações existem em todo token), por isso o total esperado é fixo.
- Contra o dump a mesma regra vale; além disso, se o CPU e o dump já escolhem conjuntos diferentes (marca `flag` gravada pelo gerador e conferida contra o dump), `topk_ids`/`ffn_out` contra o dump ficam `troca`. Em p1 e p2 isso não ocorre (0 tokens).

## Decisões

- Roteador e porta em F32 na GPU; softmax, top-k e normalização no host (determinístico, bit a bit igual ao CPU dado o mesmo logit). Mover o top-k para a GPU não ajuda: o host precisa dos ids para o cache.
- Experts acumulados na ordem do top-8 (a do CPU); a entrada de cada um no lote é achada por `Entrada::expert()`.
- Cache: `com_lote` pede, confere cada entrada com `valida`, trabalha e SEMPRE libera, também no erro; se o cache recusar a liberação, o lote volta dentro do erro. No veredito, 64 slots e 16 de pouso (prefill sem despejo, decode LRU): o cache faz acertos, faltas com despejo e bypass; o teste de erros mostra que acerto, falta e pouso dão os mesmos bits.
- Cada lançamento espera a stream (`sync_on`), então o `liberar` só acontece depois que os kernels terminaram.
- `MoeGpu::bloco` e `passo` só aceitam `CacheExperts<DispositivoCuda>` (os endereços dos slots vão para kernels `unsafe`; o trait `Dispositivo` é seguro e um backend simulado devolveria endereços falsos); `com_lote` fica genérico para os testes de protocolo em CPU. Dois doc-tests provam: o cache com um dispositivo simulado é recusado por `passo` (`compile_fail`) e aceito por `com_lote`.
- Segurança: buffers e pesos privados, formas fixadas na construção (`DimsMoe::valida`, potências de dois e limites), `Roteamento` só se constrói por `decide` e é reconferido em `bloco`, aritmética de tamanhos com `checked_*`, divisão `/` (sem `true_div`, IR conferido).

## Tempo estimado da janela

Cerca de 33.500 usos de expert de 3,3 MB (4.188 tokens x 8, quase todos faltas, porque 64 slots não seguram as 40 camadas), uns 110 GB de cópia mmap, staging e device, mais uns 200 mil lançamentos de kernel com espera. A 5 a 10 GB/s são 10 a 25 s de cópia; com os lançamentos, algumas dezenas de segundos a uns 2 minutos. O GGUF de 20 GB cabe no page cache. É uma estimativa, não uma medida (a vazão real do G3b não foi usada aqui); estourar o teto de 300 s é REPROVA, sem repetição.

## O que a G4c NÃO cobre

Velocidade (cada lançamento espera a stream, entradas sobem do host a cada token), sobreposição de cópia com cálculo, desempenho do cache (só a correção com acerto, falta e pouso), prefill em lote, integração com a atenção/GDN e a norma pós-atenção (G4d), `lm_head` (G4e), contexto longo, p3. As ativações são F32 sem requantizar (decisão do G1c); a diferença contra o dump que isso causa está na calibração.

## Arquivos

Código `rust/moe-rt/src/moe_gpu.rs`; testes `tests/moe_gpu.rs` (gerador CPU, calibração, proxy, testes de CPU com o cache e um dispositivo falso, 2 testes de GPU) e `tests/moe_gpu_compila.rs` (IR até `sm_120`); nesta pasta `CRITERIO.md`, `CONGELADO.sha256`, `janela-g4c.sh`, `REF.sha256`, `DUMP.sha256`, `agrega-calib.py`, `calib-bruta/`, `calib-g4c-p1p2.tsv`. Próximas etapas: G4d, G4e como no plano geral.
