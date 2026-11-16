# G10: plano curto do re-perfil do Lastro com o gemv_q8 v2a, preparação sem GPU

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. Origem: resultado da G9 (decode 52,7 para 39,1 ms por passo com a v2a; o gemv caiu de ~30 para ~6 ms mas o passo só caiu 13,6 ms). Decisão de 15/11 (`.herdr/DECISAO-BRENO-G5-PERFILAR-TETO-DERIVA-COMMITS-20261115-1855.txt`): perfilar, teto de 12 GiB mantido, commits e push só com aval.
Esta etapa NÃO usou GPU (nem a 5090, nem a 3080 Ti): compilação com `CUDA_VISIBLE_DEVICES` vazio e nenhum teste ignorado executado.

## 1. O que existe

- `rust/moe-rt/tests/perfil_g10.rs`: cópia adaptada de `perfil_g6.rs` (que NÃO foi alterado). Mudanças: nomes (`gpu_g10_perfil_base`, `gpu_g10_perfil_p3`, `LASTRO_G10_SAIDA`), `define_chave(Chave::V2a)` antes de qualquer lançamento (recusa SEM PROVA se `LASTRO_GEMV` existir no ambiente), linha `gemv_chave` no resumo. A instrumentação (`src/perfil_g6.rs`), o motor e o despacho não mudaram.
- Roteiros, no molde da G6: `janela-g10.sh` (preflight e janela; `validade-g10.txt`), `lanca-g10.sh` (lista do tar DERIVADA do `CONGELADO.sha256`), `compila-g10.sh` (testes puros, despacho e CUBIN do v2a antes da janela), `analisa-g10.py` (`resumo` herdado; `compara` novo; `autoteste`), `test-janela-g10.sh`, `mutantes-g10.sh`.
- `BASE-G6.sha256`: hashes das seis tabelas da G6 (`qual-runs/G6-PERFIL-LASTRO-20261115/resultado-20261115-193717/`), a referência da comparação.

## 2. Passos

1. Revisão nível 2 do critério, dos roteiros e do analisador (pedida pelo coordenador; ainda não feita).
2. `lanca-g10.sh --so-preflight` com o arquivo local preenchido: confere o congelado, copia só o que o manifesto lista, compila lá e roda o preflight (sha256 do GGUF de 20 GB), tudo antes de parar o Strata.
3. Aval do coordenador; `lanca-g10.sh` sem opção (envelope: teto do roteiro 2.000 s, do envelope 2.300 s). O coordenador confere depois que o Strata voltou.
4. `python3 -I analisa-g10.py compara <pasta G6> <pasta G10> BASE-G6.sha256` e `resumo <prefixo>` por perfil; relatório com R1 a R3, dominante por caso e recomendação (regra e cortes do critério, seção 5).

## 3. Riscos e o que não foi testado nesta etapa

(1) Nada rodou na GPU: o harness novo (`executa_g10`) só compila e passa nos testes puros; a fixação da chave v2a no meio do processo, a compilação do v2a em todas as formas do motor completo e o limite D do p3 com a v2a (2.217 tokens) nunca foram exercitados. (2) O p3 pode REPROVAR por logits acima do limite D sem que isso seja defeito do perfil: o critério manda não repetir nem alargar. (3) Os experts roteados continuam em v1. (4) A regra de recomendação e seus cortes (30%, 30%, 40%) são do autor e contestáveis. (5) A comparação com a G6 é entre duas janelas, com estado de cache de experts por pedido que pode diferir.

## Nota de versão v2 (rodada 256, antes de qualquer dado)

Corrigido (P2 do rev-1): o pacote derivado do CONGELADO omitia arquivos que os fontes incluem em tempo de compilação, e `cargo test --release --lib gemv_despacho` (compila-g10.sh) precisa deles. O CONGELADO passou a listar `rust/moe-rt/tests/fixtures/a1_sim_token_barreira.json` e `a2_sim_passo_barreira.json` (`cuda_backend.rs`, `motor/tests.rs`, `motor/passo_tests.rs`) e, achados pela varredura de `include_str!`/`include_bytes!` em `rust/moe-rt/src` e `tests`, também `qual-runs/G1C-ORACULO-Q8-20261114/fixture-linha-groot.bin` (`tests/q8_gpu_kernel.rs`) e `qual-runs/A2-LOTE-20261103/roda-cmp-lastro.sh` (teste do bin `primeira-palavra`). Os demais `include_*` estão em testes que o manifesto não transporta (`motor_gpu.rs`, `quant_oraculo.rs`). O transporte continua derivado do manifesto. `test-janela-g10.sh` ganhou a varredura de dependências (independente da igualdade pacote/manifesto) e a compilação real (`cargo test --release --offline --lib --no-run` e `--test perfil_g10 --no-run`, sem GPU, target em `~/.cache/cargo-target/g10-pacote`) no pacote extraído em destino novo; `mutantes-g10.sh` ganhou 5 sabotagens (cada dependência fora do manifesto; uma delas com a compilação real). `rust/moe-monitor` segue como preparação prévia (fora do manifesto).
Hashes anteriores (v1): CONGELADO.sha256 24bf4054, PLANO.md d7a5664a, CRITERIO.md 17951a61, test-janela-g10.sh 818ad93d, mutantes-g10.sh 6f938843; `lanca-g10.sh` 4cc6ee66, `janela-g10.sh` dafc743f, `compila-g10.sh` 3f83f29f e `analisa-g10.py` 4262e622 não mudaram.

