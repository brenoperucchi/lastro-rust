# G4e: fechamento da fase A na GPU, plano (15/11/2026)

Última etapa da fase A antes da G4f (prefill em lote). Decisões técnicas por delegação do Breno de 14/11 22:57. Ficam com o Breno: KV de 32 ou 16 bits, 5090, Strata, push.
Nesta etapa NÃO se rodou nada na GPU (`CUDA_VISIBLE_DEVICES` vazio), nem 5090, nem Strata, e não houve commit nem push. O que existe: teste, critério, roteiro, manifestos. A janela da 3080 Ti é uma etapa à parte, com aval.

## O que a G4e fecha

A G4d2 aprovou o modelo completo na GPU com um KV de 64 posições e um cache de experts de 64 slots. A G4e monta o MESMO `ModeloGpu` (módulo e critério da G4d2 intactos) no tamanho que o DESENHO da G4 prometeu e mede se a conta fecha:

| | G4d2 (feita) | G4e (esta) |
|---|---|---|
| KV | 64 posições, F32 | 32.768 posições, F32 (alvo da fase A) |
| cache de experts | 64 slots (214 MB) | toda a sobra do orçamento (cerca de 6,9 GiB, 2.200 slots) |
| o que se mede | erro numérico contra CPU e dump | VRAM medida contra o orçamento declarado, regressão do Granite, velocidade |
| correção | limite C e D, 8.894 medidas | só integração: logits do p2 contra o dump, limite D da G4d2 |

Nenhum kernel novo, nenhum arquivo de `src/` alterado, `lib.rs` intacto (por isso os manifestos de G2, G2d, G4a, G4b, G4c e G4d2 seguem 100% íntegros e o da G4d1 falha só em `lib.rs`, como já falhava desde a G4d2).

## As quatro frentes (detalhe e limites no `CRITERIO.md`)

- **(a) VRAM**: `cuMemGetInfo` em P0 (contexto), P1 (modelo), P2 (cache) e no pico (por token). Cinco limites (V1, V3, V4, V5, V6; V2 é só relato); o decisivo é V4: o sobrecusto real do processo (contexto CUDA, módulos, rascunho, fragmentação) tem de caber em folga de 1 GiB + workspace declarado de 0,097 GiB. É a primeira vez que a folga declarada e o passo de 512 do DESENHO são testados contra a placa.
- **(b) Granite**: três conferências sem alterar nada dele: `cargo test --release` inteiro em CPU; manifesto `GRANITE-INTOCADO.sha256` (195 arquivos de `rust/moe-rt` iguais ao commit `ffc98a7`); e, na janela, o binário `motor_gpu` (31 fixtures no `CudaBackend`, `MOE_RT_REQUIRE_GPU=1`, teto próprio de 60 s). O portão E4b do Granite fica fora (exige os modelos 1B e 3B, a 4090 e o `E4B_GPU_AUTORIZADO` do Breno); como o manifesto prova que o motor é o mesmo, vale o último registro dele.
- **(c) Velocidade**: só MEDIDA (tokens/s de prefill e de decode no p2, mediana por passo, primeiro passo à parte). Sem limite: não há referência do llama.cpp do Groot em GPU no repositório (só o decode CPU de 9,7 tokens/s do G-1, que entra como contexto); o motor é token a token com ida e volta ao host por camada; meta inventada seria número sem fonte. A razão contra o llama.cpp precisa de uma medição própria do llama.cpp na mesma placa e nos mesmos ids (pendência 3).
- **(d) p3**: token a token são 352 s só de prefill (2.217 x 40 x 3,97 ms), acima do teto de 300 s. Duas opções com contas no `CRITERIO.md`, seção 6: **A** janela própria `p3` com teto de 600 s (sem código novo, o roteiro e o teste já estão prontos); **B** prefill em lote, que exige kernel novo.

## O que exigiria kernel novo (separado em unidade própria, G4f)

Prefill em lote não cabe aqui: GEMM Q8_0 de M posições, varredura da GDN sobre T tokens num lançamento, atenção causal de T consultas, MoE agrupado por expert com lote do cache pela união dos experts. Cada ponta pede oráculo f64, calibração e limites no molde da G4a a G4d2. KV em F16 também exige kernel (o `atn_gpu` recusa F16 hoje) e a decisão 32 ou 16 do Breno depois de medir contexto longo. Nenhum dos dois entra na G4e; o critério declara a exclusão.

## Tempo estimado da janela (base)

Estimativa, não medida: Granite 5 a 20 s (limite 60 s); carga do Groot 1 s com o GGUF no cache de páginas (G4d2) até cerca de 90 s a frio; prefill do p2 53 x 40 x 3,97 ms = 8,4 s; decode 16 passos = 2,5 s; mais alocar 1,25 GiB de KV e 6,9 GiB de cache (cudaMalloc, segundos). Total esperado 30 a 150 s, abaixo do teto de 300 s. O perfil `p3` leva cerca de 355 a 450 s (teto 600 s).

## Como se executa (depois da revisão e do aval)

```
cargo test --release --test fechamento_g4e --no-run   # binário do Groot
cargo test --release --test motor_gpu --no-run        # binário do Granite
LASTRO_GPU_UUID=<uuid da 3080 Ti> LASTRO_JANELA_PERFIL=base \
LASTRO_JANELA_BIN=<fechamento_g4e-*> LASTRO_JANELA_BIN_GRANITE=<motor_gpu-*> \
LASTRO_JANELA_LOG=<log novo> GROOT_GGUF=<gguf> LASTRO_G4E_SAIDA=<tsv novo> \
  qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh
```

O roteiro confere os manifestos, a placa, os processos e o voxtype antes de abrir a CUDA, para e religa o voxtype, mede a base de memória do desktop e roda uma vez.

## Decisões e pendências

- **Do exec**: opção A ou B do p3 (marcada no `CRITERIO.md`, seção 6; recomendação A). Isso decide se o perfil `p3` roda.
- **Do Breno**: (1) KV de 32 ou 16 bits (a G4e mede só F32; F16 é unidade própria depois da decisão); (2) 5090 e Strata (nada nesta etapa); (3) se quer a medição do llama.cpp em GPU do Groot na 3080 Ti para dar razão à velocidade (janela e critério próprios); (4) push.
- **Risco declarado**: V4 testa uma folga que o DESENHO declarou sem medir. Se a CUDA gastar mais que 1 GiB + 0,097 GiB além do que é contado, a G4e REPROVA, e o resultado útil é o número real para um orçamento novo (unidade seguinte, critério novo), não repetição com limite mais frouxo.
- **Registrado**: a medida de VRAM amostra pontos, não é contínua; o orçamento desconta a base de memória do desktop medida de fora.

## Arquivos

Código novo: `rust/moe-rt/tests/fechamento_g4e.rs` (regras puras, 9 testes de CPU, 2 testes de GPU ignorados sem `LASTRO_GPU_TESTES=1`). Nesta pasta: `PLANO.md`, `CRITERIO.md`, `CRITERIO-ANTES-DE-DADOS.sha256`, `CONGELADO.sha256`, `janela-g4e.sh`, `DUMP.sha256` (22 arquivos do dump de p2 e p3), `GRANITE-INTOCADO.sha256` (195 arquivos).
