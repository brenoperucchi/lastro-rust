# G2c em p4: rodada final (14/11/2026)

CPU, uma execução de cada rodada, sem repetição nem ajuste. Criterios G2 e G2d e 6 arquivos de sha conferidos antes (0 divergências, também depois).
Teste: `rust/moe-rt/tests/qwen35_final.rs` (não coberto pelo sha). Para rodar as rodadas 2 e 3 acrescentei a variável `LASTRO_G2C_MODO` (f32 padrão, inalterado; emulado; livre), pois o teste só tinha o caminho F32 forçado. Nada coberto por sha mudou.

| rodada | modo | veredito literal | horário | tempo |
|---|---|---|---|---|
| 1 | F32 forçado, 5 passos | `VEREDITO: PASSA` | 23:40:40 a 23:41:07 | 0,096 s/token |
| 2 | emulado estrito | `VEREDITO: PASSA` (erro 0 em todas as camadas e logits, roteamento 0 de 1604 diferentes, argmax igual) | 23:41:12 a 23:41:36 | 0,393 s/token |
| 3 | geração livre 16 tokens F32 | `Geracao livre: igual aos 16 ids` / `VEREDITO: PASSA` | 23:41:41 a 23:41:53 | 5,2 s os 16 tokens |

Alerta de deriva: nenhum impresso (p4 tem 37 tokens, faixas >= 512 não existem). Rodada 1: roteamento 505 de 1604 tokens-camada com top-8 diferente (informativo no F32); argmax igual nos 5 passos.
Comandos: `LASTRO_EXIGE_MODELOS=1 CUDA_VISIBLE_DEVICES= TMPDIR=~/.cache/lastro-testes G1_DUMP_P4=~/.cache/lastro-testes/g1-p4 LASTRO_G2C_CASO=p4 LASTRO_G2C_LIBERA_P4=1 [LASTRO_G2C_MODO=emulado|livre] LASTRO_G2C_SAIDA=<pasta> LASTRO_G2C_RESULTADO=<esta pasta> cargo test --release --test qwen35_final -- --test-threads=1 --nocapture` (livre também com `LASTRO_G2C_SAIDA_F32=<dump da rodada 1>`).
Arquivos: `analise-p4*.txt` (saída literal), `execucao-*.log`, `rodada*.inicio/fim`, `deriva-p4*.tsv`.

Correções após a revisão 221 (horários da tabela conforme rodada*.inicio/fim; registros originais preservados).
`qwen35_final.rs` usado (alterado antes da rodada 1, sem manifesto): sha256 ea3325f4e32a6288a57530bd46fbe89210c7c591469b207cf87e35b91b898dfd.
sha256sum -c da raiz após a revisão: G2 0 divergências, G2d 0 divergências. Decidido por delegação de 14/11, item 1 (extensão do teste final com LASTRO_G2C_MODO).
