# G7: plano curto do microbench do `gemv_q8` na GPU da janela, preparação sem GPU

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. Origem: relatório da G6 e consulta lastro-rust-8 (C, A, B; teto de 12 GiB mantido; commits e push só com aval).
Esta etapa NÃO usou GPU (nem a 5090, nem a 3080 Ti): tudo foi compilado e testado com `CUDA_VISIBLE_DEVICES` vazio, e nenhum teste ignorado foi executado. O kernel `gemv_q8` e o motor NÃO foram alterados.

## 1. O que foi feito

- `rust/moe-rt/tests/microbench_g7.rs` (novo): o teste de GPU `gpu_g7_microbench` (`#[ignore]`, gate `LASTRO_GPU_TESTES=1`) e cinco testes puros (plano das 11 formas, plano do anel, mediana e pico, comparador bit a bit e de limite D, sessão sem gate). Usa só `q8_gpu::{gemv_q8, bm_para, bytes_linha, q8_kernels}` (todos já públicos) e o GGUF; não inclui o `fechamento_g4e.rs` nem carrega o modelo na GPU.
- O lançamento assíncrono do teste usa o MESMO kernel e os MESMOS parâmetros (`bm`, `K`, ponteiro, `x`, `y`) que `gemv_q8`, com `async_on` no lugar de `sync_op`; a primeira leitura confere bit a bit que isso não muda o resultado.
- `analisa-g7.py` (regra da seção 4 do critério, com autoteste (os 17 casos da v1 mais os da v2: H, N e dispersão a partir de 11 formas P, e os quatro estados de validade): 29,9% e 30%, 60% com razão 2,0 e 1,9, forma mista, host 0,79 e 0,8, dispersão 0,25 e 0,26, repetições incompletas, equivalência faltando, pico suspeito, dado ausente).
- Roteiro no molde da G6: `janela-g7.sh` (preflight e janela, uma etapa), `compila-g7.sh`, `lanca-g7.sh`, `g7.env.exemplo`, `g7-local.env.exemplo`, `test-janela-g7.sh` (binários e `nvidia-smi` falsos; mesmas cenas de contenção, de falha de encerramento, de saneamento e de log pré-existente da G6, mais uma janela falsa de ponta a ponta).
- Congelamento: `CONGELADO.sha256` (todos os arquivos acima, o kernel e o critério) e `CRITERIO-ANTES-DE-DADOS.sha256`.

## 2. Como rodar (depois da revisão, fora desta etapa)

1. Preencher os arquivos de ambiente locais a partir dos `.exemplo` (o da G5/G6 serve: só `LASTRO_GPU_UUID` e `GROOT_GGUF`).
2. `lanca-g7.sh --so-preflight` (copia, compila SEM GPU no computador da 5090, confere hashes, sha do GGUF e memória).
3. `lanca-g7.sh` (preflight de novo, depois a janela dentro do envelope, `--teto 420`; traz `resultado-<carimbo>/` com o log saneado, `microbench-g7.tsv` e `microbench-g7.resumo.tsv`).
4. `python3 -I analisa-g7.py resultado-<carimbo>/microbench-g7` (lê o resumo e, na mesma pasta, o `validade-g7.txt` que o roteiro grava no fim do EXIT; só aplica a regra numérica se o estado for VALIDA e o sha256 do resumo bater; sem esse arquivo, ou com INVALIDA, imprime SEM PROVA e nenhuma decisão. `lanca-g7.sh` traz o arquivo junto com as tabelas).
Uma execução por carimbo; um NÃO DECIDE não se repete sem critério novo.

## 3. O que não foi testado

- NADA rodou em GPU: o laço assíncrono com `async_on`, os eventos, o anel, a consulta de pico e a cópia D2D de referência só foram compilados. Se `async_on` do kernel cutile reter ou sincronizar algo por lançamento, a leitura a sai como classe H (enfileiramento do host) e a janela vira achado, não decisão.
- O fator de dupla taxa do pico por consulta não foi conferido numa placa; a regra tem a guarda da cópia D2D (0,6 a 1,1).
- A numérica V1 a V3 foi exercida só no comparador (CPU) e no teste de mutante; o `gemv_q8` na GPU não rodou aqui.
- A janela falsa de `test-janela-g7.sh` usa binário e `nvidia-smi` falsos; o envelope real do Strata e o `ssh` real não foram usados.

## 4. Nota de versão v2 (rodada 247)

Hashes da v1, antes desta rodada: `CRITERIO.md` a44ecd93…, `janela-g7.sh` 8c4e3e59…, `analisa-g7.py` dbe84b3d…, `tests/microbench_g7.rs` 8775c7ca…, `PLANO.md` abffeeac…. Mudou também `lanca-g7.sh` (traz `validade-g7.txt`) e `test-janela-g7.sh`; `CONGELADO.sha256` e `CRITERIO-ANTES-DE-DADOS.sha256` foram regenerados.
- P2 rev-1: o analisador não decide (CONFIRMA ou INVERTE) com qualquer forma H ou N; NÃO DECIDE listando a forma (critério seção 4, item 1b).
- P2 rev-1 e P3 rev-2: `b_frio` gira o MESMO anel em voltas inteiras (`plano_sync`: múltiplo de K, mínimo 20); o corte de 100 operações saiu. Teste puro: sequência de endereços, cobertura e footprint frio para as 11 formas e L2 de 32, 64, 96 e 128 MiB (K = 362 cobre as 362 cópias antes de reusar a primeira, em a e em b).
- P2 rev-1: o roteiro grava `validade-g7.txt` (estado, rc, veredito, sha256 do resumo e das tabelas) depois dos controles, do encerramento e do saneamento; o analisador exige estado VALIDA e o hash do resumo lido.
- P3 rev-1: o 400 é alvo anterior à cobertura; teto efetivo testado (`n_max_efetivo`), máximo esperado 724 (L2 de 96 MiB). Nada disto foi executado em GPU.

## 5. Nota de versão v3 (rodada 248)

Hashes da v2, antes desta rodada: `CRITERIO.md` 7aacd5e8… (não mudou nesta rodada: o contrato escrito já exigia rc final zero e veredito VALIDO), `analisa-g7.py` 3feb278b…, `test-janela-g7.sh` b43ed300…, `PLANO.md` 54f82462….
- P2 rev-1: `analisa-g7.py` exige, no registro de validade, os campos estado, rc, veredito e resumo_sha256 e, antes da regra numérica, `rc == "0"` e `veredito == "VALIDO"`; campo ausente ou registro contraditório (estado VALIDA com rc=4 ou veredito SEM PROVA) dá SEM PROVA. O autoteste usa resumos que CONFIRMAM e que INVERTEM com: rc ausente, veredito ausente, os dois ausentes, rc=4 com veredito SEM PROVA, rc=4 com veredito VALIDO e rc=0 com veredito SEM PROVA; o registro completo e coerente segue como caso positivo.
- P2/P3: no `test-janela-g7.sh` as conferências das janelas falsas a, b, c e g voltaram a terminar em `|| ko` (uma inserção da v2 tinha separado o `|| ko` das verificações originais); a conferência da janela válida também checa rc=0 e veredito=VALIDO no arquivo. Provado por mutantes (cópias da pasta em `tmp/`, removidas depois): estado sempre INVALIDA quebra a janela a; REPROVA virando SEM PROVA quebra a b; I6 sempre verdadeiro quebra a c; tabelas_ok sempre verdadeiro quebra a g; estado sempre VALIDA quebra as cenas de validade. Em todos o autoteste falhou na verificação correspondente.
