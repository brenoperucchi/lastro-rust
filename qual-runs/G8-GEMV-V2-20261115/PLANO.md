# G8: plano curto dos candidatos `gemv_q8` v2 na GPU da janela, preparação sem GPU

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. Origem: G7 (`../G7-MICROBENCH-GEMV-20261115/RELATORIO.md`) e consulta lastro-rust-8 (teto de 12 GiB mantido; pesos como no GGUF; commits e push só com aval).
Esta etapa NÃO usou GPU (nem a 5090, nem a 3080 Ti): tudo foi compilado e testado com `CUDA_VISIBLE_DEVICES` vazio e nenhum teste ignorado foi executado. O kernel `gemv_q8` (`src/q8_gpu.rs`, sha256 604f9ae8…, igual ao da G7) e o motor NÃO foram alterados; o motor não chama os candidatos.

## 1. O que o cutile deste repositório permite (leitura do código, `cutile-rs` fixado no commit 5759cb3)

Tiles de até 6 dimensões; `load_ptr_tko`, `reshape_ptr`, `broadcast_ptr` e `offset_tile` genéricos no rank; `iota`, `reshape`, `broadcast` e `reduce_sum(tile, eixo)` por um eixo de cada vez; sem `__shfl_*` exposto (a redução é a do Tile IR). Há operações atômicas no Tile IR, mas dependem de buffer auxiliar ou de ordem não determinística e foram deixadas de fora (CRITERIO seção 8). O kernel atual usa tiles `[BM, 32]` com laço sequencial; os candidatos usam tiles `[BM, U, 32]`, o que dá `U` vezes mais bytes em voo numa só operação de carga, sem shuffle e sem reempacotar.

## 2. O que foi feito

- `rust/moe-rt/src/q8_gpu_v2.rs` (novo; `lib.rs` ganhou a linha `pub mod q8_gpu_v2;`): o kernel `gemv_q8_v2<BM, K, U, UK>`, o enum `Candidato` (`v2a` BM 8 U 8; `v2b` BM 2 U 8; `v2c` BM 1 U 16), `parametros`, `profundidade`, `generics` e `gemv_q8_v2` (sync, mesma assinatura lógica de `gemv_q8` mais o candidato). 2 testes unitários.
- `rust/moe-rt/tests/microbench_g8.rs` (novo, a partir do `microbench_g7.rs`): o teste de GPU `gpu_g8_microbench` e 9 testes puros (plano, anel, mediana e pico, comparador, profundidade de soma dos candidatos <= atual nas 11 formas, bytes em voo, relatório de diferença, e a compilação de cada candidato até o IR do Tile para todas as formas). Referências (f64 exato, CPU) calculadas uma vez por forma; relatório de diferença bit a bit e erro máximo contra o f64 exato, a CPU e o atual por candidato.
- `analisa-g8.py` (regra do critério seção 4, com autoteste de fronteiras: 3,0 e 2,99 de ganho; 25% e 24,9%; 20% e 19,9%; 1,05 e 1,0501 de latência (S2); porcentagem do pico ausente em forma pequena, grande e lm_head, por candidato; 0,79 e 0,81 de tempo por token; REPROVADO nunca escolhido; empate; SUCESSO antes de PARCIAL; leitura instável, repetições incompletas, dado ausente; pico suspeito; os estados de validade).
- Roteiro no molde da G7: `janela-g8.sh`, `lanca-g8.sh`, `compila-g8.sh`, `g8.env.exemplo`, `g8-local.env.exemplo`, `validade-g8.txt` com estado, rc, veredito e hash; `test-janela-g8.sh` (binários e `nvidia-smi` falsos, janelas falsas, contenção, falha de encerramento, saneamento, validade) e `mutantes-g8.sh` (13 sabotagens de roteiro e de analisador; cada uma tem de fazer o autoteste falhar na verificação certa).
- Congelamento: `CONGELADO.sha256` e `CRITERIO-ANTES-DE-DADOS.sha256`. Como `lib.rs` mudou, o `CONGELADO.sha256` da G7 deixa de conferir (a G7 já foi executada e tem o relatório; não é refeita).

## 3. Como rodar (depois da revisão, fora desta etapa)

1. Arquivos de ambiente locais a partir dos `.exemplo` (o da G7 serve).
2. `lanca-g8.sh --so-preflight` e depois `lanca-g8.sh` (envelope com `--teto 420`; traz `resultado-<carimbo>/` com o log saneado, `microbench-g8.tsv`, `microbench-g8.resumo.tsv` e `validade-g8.txt`).
3. `python3 -I analisa-g8.py resultado-<carimbo>/microbench-g8` (lê o resumo e o `validade-g8.txt` da mesma pasta).
Uma execução por carimbo; nenhuma repetição sem aval.

## 4. O que não foi testado

- NADA rodou em GPU. Em particular: se o compilador do Tile IR aceita e otimiza bem as cargas rank-3 até o código de máquina (só a geração do IR do Tile foi testada), se `U` vezes mais bytes em voo realmente reduz a latência por iteração, e se o pedido de `BM` e `U` não estoura registradores ou ocupação em alguma forma. Um candidato pode compilar e ficar pior; é por isso que S2 existe.
- A ordem real de soma do `reduce_sum` do compilador não foi observada; a justificativa dos limites D vale para qualquer árvore dentro das fronteiras declaradas, com a premissa herdada.
- Equivalência (D, bit a bit contra o atual) só foi exercida no comparador da CPU e em testes de mutante; nenhum candidato rodou na GPU.
- A janela falsa usa binário e `nvidia-smi` falsos; o envelope real do Strata e o `ssh` real não foram usados.

## Nota de versao v2 (rodada 250, antes de qualquer dado)

Mudancas: (1) `analisa-g8.py` passa a exigir a porcentagem do pico antes de formatar e de aplicar S4; ausente ou invalida = o candidato NAO DECIDE e bloqueia a escolha global (nunca vira zero); autoteste remove a porcentagem numa forma pequena, numa grande e no lm_head, para cada candidato. (2) S2 fixada como LATENCIA: `us_candidato <= 1,05 x us_atual` (1,05 passa, 1,0501 nao); o corte antigo `ganho >= 0,95` aceitava ate 5,263% e foi retirado. (3) O teste puro de compilacao agora vai ate o cubin sm_120 (`bytecode()` + `run_tileiras`) quando o `tileiras` existe; `compila-g8.sh` o roda sem GPU antes da janela com `LASTRO_EXIGE_TILEIRAS=1` (sem `tileiras` ou falha = rc 4, nao lance); falha de compilacao continua fora do criterio (nao e REPROVADO). `mutantes-g8.sh` tem 13 sabotagens (novas: sem guarda da porcentagem, S2 de volta a 0,95).
Hashes anteriores (v1): CRITERIO b40b3e58, analisa-g8 36f8baa0, microbench_g8.rs 28aa37c7, janela-g8 344ea6e7, compila-g8 ca42248a, PLANO a66eb78a.
