# G2c: motor F32 em p3 contra o llama.cpp CPU, critério congelado (14/11/2026)

Uma única rodada, sem repetição nem ajuste. Só p3 (2217 tokens no prompt, prefill numa chamada, mais 4 passos de decode forçados com o argmax do llama.cpp); F32 em CPU, sem GPU. p4 não foi rodado nem o emulado estrito.

## Veredito literal do analisador (`analisa-g2.py`, modo f32, código de saída 0)
`VEREDITO: PASSA`

- 40 camadas dentro do limite; maior razão L2/limite 0,940 (camada 16); logits e argmax: ver `analise-p3.txt` (tabela por passo).
- Roteamento (só informativo no F32): 26265 de 86624 tokens-camada com top-8 diferente.
- Tempo: 0,108 s por token (prefill 2217 tokens em 239,4 s; decodes 0,1 a 0,2 s). Teto 1,0 s/token.
- **ALERTA DE DERIVA: SIM** (não reprova; decisão do Breno antes de qualquer uso do resultado). Alerta (a) disparou nas camadas 26 a 38, todas na faixa de posição [1024,2048): máximo por token entre 0,56 e 0,82, acima de k2 x l2_rel_token_max(N) (0,34 a 0,59). O alerta (b) (média da faixa 2048+ contra 2x a da faixa 0-63) não disparou: médias do máximo por camada 0,115 (2048+) contra 0,151 (0-63). Resumo por faixa em `deriva-p3.tsv`.

## Comandos
```
cd rust/moe-rt && . <env-g1.sh> && LASTRO_EXIGE_MODELOS=1 CUDA_VISIBLE_DEVICES= CARGO_TARGET_DIR=<alvo> TMPDIR=<tmp> \
  LASTRO_G2C_SAIDA=<pasta do dump do motor> LASTRO_G2C_RESULTADO=qual-runs/G2C-FINAL-20261114 \
  cargo test --release --test qwen35_final -- --test-threads=1 --nocapture
```
O teste (`rust/moe-rt/tests/qwen35_final.rs`) confere `CRITERIO.sha256`, roda o motor, grava o dump em formato g1-dump e chama `analisa-g2.py --modo f32 --deriva` com `criterio.txt` e `desvio-ii-b.tsv`. Nenhum arquivo coberto pelo hash foi alterado. p4 só roda com `LASTRO_G2C_CASO=p4` e `LASTRO_G2C_LIBERA_P4=1`.

## Arquivos
`analise-p3.txt` (saída literal), `analise-p3.md`, `analise-p3.tsv` (por camada), `analise-p3.rc`, `deriva-p3.tsv`.
