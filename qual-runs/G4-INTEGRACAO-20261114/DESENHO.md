# G4: integração no motor, desenho (14/11/2026, sem GPU nesta etapa)

## O que entra agora (feito)
- `/home/USUARIO/Devs/lastro-rust/rust/moe-rt/src/orcamento_g4.rs`, funções puras, sem alocar nada:
  - `PlanoEstado`: um `EstadoCamada` por camada do tronco. `qwen35moe` lido de `ParamsQwen35Moe` (tipo por `camada_recorrente`): atenção = KV de `kv_heads x (dim_k + dim_v)` elementos por token (Groot: 2 x (256+256) = 1024), só em 10 de 40 camadas; GDN = conv `3 x 8192` + matriz `32 x 128 x 128`, sempre F32, 30 camadas, constante no contexto. Granite (`de_granite`): toda camada é de atenção, sem GDN.
  - `FormatoKv {F32, F16}`: parâmetro do orçamento (`ParamsOrcamento.formato_kv`). Padrão F32 até medir o item 5 do critério (decisão do Breno de 14/11, `.herdr/DECISAO-BRENO-CALIBRACAO-V2-CRITERIO-F32-KV-G5B-20261114-1858.txt`). Trocar para F16 só muda um enum e a conta; o estado GDN/conv não depende dele.
  - `InventarioBytes`: bytes por componente (denso, experts, output, output_norm, embedding, outros, MTP ignorada) do índice do GGUF, sem ler dados de tensor.
  - `LargurasWorkspace` + `bytes_workspace`: ativações F32 de `tokens_por_passo` posições (limite superior simples) + logits de uma posição.
  - `orcamento()`: residente + KV + estado + workspace + folga + pouso, e o que sobra para os pools do cache de experts do G3b. `contexto_maximo()`: maior contexto que ainda deixa um cache mínimo.
  - `granite_bytes_pesos_bf16()`: conta do `config.json` do Granite, conferida contra os safetensors em disco.
- `tests/orcamento_g4.rs` (tamanhos reais) e 8 testes unitários no próprio módulo.
- Regressão Granite: nenhum arquivo existente do motor foi alterado (só `pub mod orcamento_g4;` em `lib.rs`). A suíte antiga passa igual.

## O que fica fora (janela GPU do G4, outra entrega, critério congelado antes)
- Alocar KV/estado/workspace na VRAM e ligar ao `motor/` (`Backend`, `Engine`): o motor hoje é genérico sobre `Backend` e não tem KV de GPU para Qwen3.5; o núcleo de atenção D=256 com GQA 16/2 já existe e é testado (`gpu_model::attention`; `tests/q8_gpu_kernel.rs`, `gpu_atencao_cabeca_256_gqa_16_2_contra_a_cpu`), mas falta integrar a atenção do Qwen3.5 (Q com porta, Q/K norm, RoPE parcial, KV por camada) e o GDN com conv na GPU, com alocação e medição reais.
- Medir VRAM de fora (NVML), pico real, workspace real, reserva CUDA real, GDN/conv e KV em GPU contra a CPU F32.
- Fazer `CacheExperts` (G3b) receber seu orçamento desta conta (`sobra_cache`) em vez de um número fixo.
- Decidir F16 no KV com números de contexto longo.

## Contas de VRAM (12 GiB = 12.884.901.888 B; embedding na GPU; folga 1 GiB, pouso 256 MiB, passo de prefill 512; KV F32)
Declarados, não medidos: folga, pouso, passo de 512. Tabela completa: `contas-vram.tsv` (nesta pasta).

| Componente | Bytes | GiB |
|---|---|---|
| denso (camadas + outros, Q8/F32) | 1.555.540.480 | 1,449 |
| output + output_norm | 540.352.512 | 0,503 |
| embedding | 540.344.320 | 0,503 |
| estado GDN+conv, 30 camadas, F32 | 65.863.680 | 0,061 |
| workspace (512 posições + logits) | 104.146.944 | 0,097 |
| folga (contexto CUDA, cuBLAS) | 1.073.741.824 | 1,000 |
| pouso do bypass | 268.435.456 | 0,250 |
| **residente sem KV** | 4.148.425.216 | 3,863 |

KV (10 camadas, 40.960 B por token em F32, 20.480 em F16) e o que sobra para o cache de experts:

| Contexto | KV F32 GiB | sobra cache F32 GiB | KV F16 GiB | sobra cache F16 GiB |
|---|---|---|---|---|
| 4.096 | 0,156 | 7,980 | 0,078 | 8,058 |
| 16.384 | 0,625 | 7,511 | 0,313 | 7,824 |
| 32.768 | 1,250 | 6,886 | 0,625 | 7,511 |
| 65.536 | 2,500 | 5,636 | 1,250 | 6,886 |
| 131.072 | 5,000 | 3,136 | 2,500 | 5,636 |
| 262.144 (context_length do arquivo) | 10,000 | 0 (estoura) | 5,000 | 3,136 |

Contexto máximo com pelo menos 2 GiB de cache: 160.864 tokens em F32, 321.728 em F16. Com pelo menos 4 GiB em F32: 108.435. O experts total quantizado é 15,94 GiB, então o cache nunca guarda tudo; o KV cresce às custas do cache.

Diferença para o G3a (residente 4,345 GiB, sobra 7,655): o G4 troca a reserva de 1,5 GiB por folga de 1 GiB mais workspace calculado (0,097 GiB) e põe o KV em F32 (0,156 contra 0,078 GiB). Em 4.096 tokens o residente fica em 4,020 GiB e a sobra em 7,980; a diferença vem quase toda da folga menor, que é declarada e só a janela GPU confirma.

## Pergunta para o Breno
Qual o contexto máximo alvo desta fase? Proposta: 32.768 tokens em F32 (KV 1,25 GiB, sobra 6,89 GiB para o cache). O critério 5 pede "alguns milhares"; 65.536 em F32 ainda deixa 5,6 GiB. Acima de ~130 mil em F32 o cache de experts fica pequeno demais, e aí vale reabrir a decisão F16.

## Decisões técnicas desta etapa

Decidido por delegação de 14/11 (22:57), item 1: contexto máximo alvo da fase A = 32.768 tokens com KV em F32 (sobra de 6,89 GiB para o cache de experts); a folga de 1 GiB, o pouso de 256 MiB, o passo de prefill de 512 e o cache mínimo de 2 GiB em `contexto_maximo` ficam como valores declarados, não medidos, até a janela de GPU do G4 medir o pico real. Isso não decide F16 ou F32 no KV: essa decisão continua com o Breno, depois da medida de contexto longo.
