# G1g: kernel GPU do produto Q8_0 x F32 e teste isolado (14/11/2026)

Estado (atualizado em 14/11/2026): compilado E EXECUTADO na 3080 Ti em 14/11/2026, 18:54:54 a 18:54:57: os 5 testes de GPU passaram, 5 de 5 (log anexo: `resultado-gpu-20261114.log`, `test result: ok. 5 passed; 0 failed; 0 ignored`, 3,68 s). O texto abaixo foi escrito na preparação; as seções "O que falta" e "Resultados dos comandos que rodei" foram atualizadas, e o resto descreve o desenho e as tolerâncias que foram congeladas antes da execução.

## Arquivos

- `rust/moe-rt/src/q8_gpu.rs` (novo): módulo `q8_gpu` com o kernel Tile `q8_kernels::gemv_q8`, `gemv_q8` (lançador), `LayoutExpert`/`Mat`/`gemv_q8_expert` (variante de experts), `bytes_linha`, `bm_para`, `ErroQ8Gpu` e 3 testes de unidade de CPU.
- `rust/moe-rt/src/lib.rs`: +1 linha, `pub mod q8_gpu;`.
- `rust/moe-rt/tests/q8_gpu_kernel.rs` (novo): 6 testes de CPU e 5 de GPU (ignorados).
- Nenhum `.cu`, `build.rs`, feature ou dependência nova: o padrão do crate é kernel Tile do cutile-rs (`#[cutile::module]`, como `gpu.rs`, `hits.rs`); não há nvcc na máquina e o crate não usa CUDA C.

## O que foi implementado

- Pesos Q8_0 na VRAM como bytes do GGUF (34 bytes por bloco: f16 + 32 i8), saída F32, ativação F32 sem requantizar. O kernel lê por ponteiro (a linha tem 34·K/32 bytes, que não casa com uma partição de tile): `i8` em `linha + 34b + 2 + l` e a escala `f16` em `linha + 34b` (endereço par). Grade `linhas / BM`, `BM` em {8, 4, 2, 1} (o maior que divide as linhas).
- Variante de experts: `LayoutExpert { hidden, inter }` descreve o layout de um SLOT do cache da GPU (gate, up e down de um expert juntos, nessa ordem; quem monta o slot é o carregador/cache, G3b). No arquivo GGUF do Groot, gate, up e down de cada camada são três tensores 3D separados (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`); não existe fatia contígua por expert no arquivo. `LayoutExpert` calcula o deslocamento em bytes de cada matriz e o mesmo kernel roda sobre o ponteiro já somado. Limite: cada matriz cabe em 2 GiB (índices de byte `i32` no kernel; conferido no host).
- O lançador recusa no host: colunas zero ou não múltiplas de 32, x/y com forma errada, matriz acima de 2 GiB, endereço ímpar.

## Ordem de redução (o que o código garante)

Para a linha `r` e a pista `l` (0..32):
1. `acc[r][l]` começa em 0; para `b` = 0..K/32 em sequência: `acc += (d[r][b] * q[r][b][l]) * x[32b + l]`. `d * q` é exato em f32 (19 bits); o produto por `x` e a soma arredondam; o compilador pode fundir em `fma`.
2. `y[r] = reduce_sum` das 32 pistas.

Limite honesto: o cutile NÃO expõe `__shfl_*`. A redução do passo 2 é o `reduce` do Tile IR (o IR emitido tem `reduce dim=1` com `addf`); a árvore de warp que o compilador gera, e portanto a ordem exata das 31 somas, não é fixada pelo código nem foi observada (não rodou). O que é fixo: soma sequencial por pista sobre os blocos, depois uma redução de 32. A tolerância abaixo vale para qualquer ordem de árvore dentro dessa fronteira.

## Tolerâncias (fixadas no teste antes de qualquer execução em GPU)

`u = 2^-24`, `NB = colunas/32`, `gama(n) = n u / (1 - n u)`.
- Produto Q8_0, GPU contra f64 exato: `|y - exato| <= gama(NB + 5 + 2) * soma(|termos|) + 1e-30 * colunas`. `NB` é o laço sequencial, 5 a árvore de 32 pistas, 2 o produto e a margem do `fma`. É o limite rigoroso da análise padrão de soma, válido para qualquer ordem da árvore. Em 2048 colunas dá 4,2e-6 da soma dos |termos|; em 8192, 1,6e-5.
- O erro esperado é o do G1c, ~5e-8 da soma dos |termos|, muito abaixo do limite. O teste imprime o erro observado por caso; não falha por ele, só pelo limite rigoroso.
- GPU contra `quant::gemv_q8_0` (CPU): soma do limite da GPU com o da CPU (profundidade `NB/2 + 8`: dois acumuladores, 3 `fma`, combinação final e `hsum`).
- Casos exatos, sem tolerância: pesos 0 dá 0; x = 0 dá 0; todos os pesos -128 com escala 1 e x = 1 dá exatamente `-128 * colunas`; cancelamento alternado (+127/-127, x = 1) dá exatamente 0.
- Atenção (head_dim 256, 16 cabeças de Q, 2 de KV, G = 8): tolerância absoluta 1e-5 contra f64 exato e 2e-5 contra a réplica em f32 do núcleo de `qwen35::Camada::atencao` (a função é privada, o teste replica as linhas do laço). Justificativa: a saída é combinação convexa de linhas de V (|o| <= 1); erro do score ~1e-7 (256 termos, escala 1/16), exp da GPU alguns u e rescala do softmax online, ~1e-6 no pior caso plausível; as tolerâncias dão uma ordem de grandeza de folga.

## Casos cobertos pelo teste

- Sintéticos nas formas do Groot (linhas x colunas): 2048x2048, 512x2048, 2048x512, 8192x2048; formas pequenas e ímpares 1x32, 6x64, 12x96, 7x4096, 16x32 (BM 1, 2, 4, 8), 64x8192 (laço de 256 blocos).
- Extremos: zeros, x zero, pesos -128, escalas f16 extremas (0x7bff, 0xfbff, 0x0400, 0x8400, 0x0001, 0x8001, 0x0000 em rodízio, com q em {-128, 127, -1, 1, 0, 64, -64}), cancelamento.
- Linha real do Groot: as 3 linhas da fixture `qual-runs/G1C-ORACULO-Q8-20261114/fixture-linha-groot.bin` (`output.weight` linha 0, com 3 vetores x diferentes).
- Tensores reais via `gguf.rs` com `GROOT_GGUF` (até 8192 linhas): `blk.0.ffn_down_shexp`, `blk.0.ffn_gate_shexp`, `blk.3.attn_q`, `attn_k`, `attn_v`, `attn_output` (os que forem Q8_0 2D; os ausentes são avisados e o teste exige ao menos um) e o expert 5 da camada 0 (gate, up e down de `ffn_*_exps` juntados numa fatia contígua e lidos por `gemv_q8_expert`). `output.weight` inteiro fica de fora (540 MB).
- Experts sintéticos: 2 experts em fatia contígua, 3 matrizes cada, formas hidden 2048 e inter 512.
- Rejeição: colunas 1, 31, 33, 40 (e 0 no host), x e y com tamanho errado.
- Atenção: `gpu_model::attention` (os kernels `attn_split` e `attn_combine` do crate, que já são genéricos em `D` e `G`) com heads 16, kv 2, d 256, cache de 192 posições, `lens` = 1, 63, 64, 65, 130, 192 (fatias parciais e cheias) e q com amplitude 1 e 16 (softmax mais agudo).

## O que falta

- A execução dos 5 testes de GPU JÁ FOI FEITA (ver "Execução na GPU" abaixo) e saiu da lista de pendências: o JIT do cutile aceitou as leituras por ponteiro de `i8`/`f16` e a atenção com D = 256 (tile `[64, 256]` em f32).
- Desempenho não foi medido nem é critério aqui (o gather por ponteiro não é o caminho mais rápido; é o que garante os bytes do GGUF sem expandir).
- Integração (G4): este módulo não liga o produto Q8_0 ao motor nem à camada. Da atenção do Groot, só o núcleo `softmax(QK^T / sqrt(d)) V` com GQA está testado; faltam no G4 as projeções Q8_0 (q com porta, k, v, o), o RMSNorm por cabeça de Q e K, o RoPE parcial/IMRoPE, a porta sigmoide e o cache KV em F16 se for o caso. Nada disso existe como kernel de GPU.

## Comando para o exec (janela controlada da 3080 Ti)

Descobrir o UUID (uma vez): `nvidia-smi -L` e pegar o `GPU-...` da 3080 Ti.

```
cd rust/moe-rt && . ~/.cache/lastro-testes/env-g1.sh && \
CUDA_VISIBLE_DEVICES=GPU-<UUID-da-3080-Ti> LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 \
CARGO_TARGET_DIR=$HOME/.cache/lastro-g0-target TMPDIR=$HOME/.cache/lastro-testes \
cargo test --release --test q8_gpu_kernel -- --ignored --nocapture --test-threads=1
```

Sucesso: 5 testes `ok` e as linhas `OK GPU: ...` (sintético+fixture, formas inválidas, experts, tensores reais, atenção). Linha `IGNORADO` na saída = o teste voltou sem rodar (variável ou GPU ausente) e NÃO conta como prova. Cada caso imprime o erro observado contra o limite. Para só uma parte: acrescentar o nome do teste depois de `--ignored` (por exemplo `gpu_atencao_cabeca_256_gqa_16_2_contra_a_cpu`).

## Resultados dos comandos que rodei (todos com `CUDA_VISIBLE_DEVICES=` vazio e `LASTRO_GPU_TESTES` indefinida)

- `cargo build --release --lib`: compila (2 avisos de código morto que já existiam em `src/motor`).
- `cargo test --release --test q8_gpu_kernel`: `6 passed; 0 failed; 5 ignored`. Os 6: recusa de colunas, gate sem variável, referências de atenção em CPU (f64 contra f32), oráculo e comparador na CPU (inclui um erro injetado de 1e-4 da soma dos |termos| que o comparador reprova), compilação do kernel até o IR em 6 formas (BM/K: 8/2048, 8/512, 4/96, 2/64, 1/32, 8/8192), compilação até o IR de `attn_split` e `attn_combine` com D = 256, G = 8, BN = 64.
- Oráculo na CPU (`gemv_q8_0` contra f64) em todos os casos, incluindo a fixture real: erro máximo 4,0e-9 a 3,9e-8 da soma dos |termos| (o ~5e-8 do G1c); casos exatos exatos.
- `cargo test --release --test q8_gpu_kernel -- --ignored` sem a variável: 5 `ok`, todos devolvendo `IGNORADO` sem abrir contexto CUDA.
- `cargo test --release --lib`: `343 passed; 0 failed`.

## Execução na GPU (14/11/2026, 3080 Ti)

- Fonte: `resultado-gpu-20261114.log` (anexo): início 18:54:54, voxtype inicial `active` e religado `active`, `5 passed; 0 failed; 0 ignored; finished in 3.68s`. Os cinco testes: atenção com head_dim 256 e GQA 16/2 (12 casos), tensores reais do Groot (blk.0 shexp, blk.3 attn_q/k/v/output e o expert 5), experts em fatia contígua de teste (2 experts, 3 matrizes), recusa de formas inválidas e sintéticos mais fixture real (18 casos de gemv).
- Erros observados contra os limites congelados antes: gemv Q8_0, de 1e-9 a 3,0e-8 da soma dos |termos| (limites de 4,8e-7 a 1,6e-5); atenção contra f64 até 8,2e-7 (tolerância 1e-5) e contra a réplica f32 até 1,04e-6 (tolerância 2e-5). Nenhum caso encostou no limite; nenhum `IGNORADO` no log.
- O log NÃO traz a placa nem o limite de potência (sem saída de `nvidia-smi`). O que se sabe pelo exec: a janela foi aberta com o UUID fixo da 3080 Ti em `CUDA_VISIBLE_DEVICES` e a potência foi conferida pelo exec. A saída de `nvidia-smi --query-gpu=name,uuid,power.limit,memory.used --format=csv` da janela fica a anexar pelo exec, se ele a tiver. O teste de GPU não tem trava de UUID própria (`sessao()` só confere `LASTRO_GPU_TESTES=1` e abre o dispositivo 0); a trava vai para o código na integração (G4).
- Desempenho continua não medido.
