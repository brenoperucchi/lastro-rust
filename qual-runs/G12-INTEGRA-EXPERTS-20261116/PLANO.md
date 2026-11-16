# G12: plano curto da integração do `ea` aos experts roteados, preparação sem GPU

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. Origem: G11 (`../G11-EXPERTS-V2-20261116/RELATORIO.md`: ESCOLHA ea, R_b 0,542, só kernel isolado), G9 (molde: `../G9-INTEGRA-V2A-20261115/`) e G10. Teto de 12 GiB mantido; pesos como no GGUF (G1c); commits e push só com aval; o padrão dos experts fica `v1`.
Esta etapa NÃO usou GPU (nem a 5090, nem a 3080 Ti): tudo foi compilado e testado com `CUDA_VISIBLE_DEVICES` vazio e nenhum teste ignorado foi executado.

## 1. O que foi feito

- `rust/moe-rt/src/gemv_despacho.rs`: `ChaveExpert`, `le_chave_expert`, `chave_expert_do_texto` (ausente = v1), `define_chave_expert`, `chave_expert` (`LASTRO_GEMV_EXPERT`, valor inválido = erro), `usa_ea` (regra de queda) e `gemv_q8_expert_sel` (o único despacho dos experts). 2 testes unitários novos (6 no módulo).
- `rust/moe-rt/src/moe_gpu.rs`: os três pontos de chamada de `gemv_q8_expert` em `experts()` passam a chamar `gemv_q8_expert_sel`; mais nada mudou (nem a assinatura, nem o cache, nem a ordem dos lançamentos).
- `rust/moe-rt/src/q8_gpu_expert_v2.rs`: `sync_on` passou a `sync_op(.., Op::Kernel)` (idêntico com o perfil desligado) para que o perfil da G6 atribua o kernel ao `experts.kernel`.
- `rust/moe-rt/tests/g12_integra.rs` (a partir do `g9_integra.rs`): carrega o modelo uma vez e roda os seis pedidos da G9 alternando a chave dos EXPERTS, com o denso fixo em `v2a`; recusa rodar com `LASTRO_GEMV` ou `LASTRO_GEMV_EXPERT` no ambiente; confere a chave efetiva dos experts e a do denso em cada pedido; grava `chave_densa=v2a` no resumo. Testes puros: roteiro, limites cruzados com round-trip exato, regra de divergência de ids, hash, serialização.
- `analisa-g12.py` (regra do critério seção 3; autoteste com a fronteira 1,18 (59,0/50,0 passa; 59,0/50,01 e 45,0 com v1 53,0 não), EMPATE, PIOR, dispersão 5%, descartados fora da decisão, v1 não reprodutível, corretude C1 a C4, limites do teste, validade).
- Roteiros: `janela-g12.sh`, `lanca-g12.sh` (pacote derivado do `CONGELADO.sha256`), `compila-g12.sh` (cada etapa exige o número exato de testes; o cubin do `ea` roda `--exact` o teste do `microbench_g11` e exige `cubin ok:`), `g12.env.exemplo`, `g12-local.env.exemplo`, `validade-g12.txt` (estado, rc, veredito, hashes das duas tabelas), `test-janela-g12.sh` (janela falsa, contenção, validade, cobertura do pacote, varredura de `include_str!`/`include_bytes!`, compilação real do pacote extraído, simulação do `exige` com `cargo` falso: zero testes, contagem errada, teste falho e linha ausente são recusados) e `mutantes-g12.sh`.
- Congelamento: `CONGELADO.sha256` e `CRITERIO-ANTES-DE-DADOS.sha256`. Como `moe_gpu.rs`, `gemv_despacho.rs` e `q8_gpu_expert_v2.rs` mudaram, os `CONGELADO.sha256` das unidades G9, G10 e G11 deixam de conferir nesta árvore (as janelas já foram executadas e têm relatório; não são refeitas).

## 2. Como rodar (depois da revisão, fora desta etapa)

1. Arquivos de ambiente locais a partir dos `.exemplo` (o da G9 serve).
2. `lanca-g12.sh --so-preflight` e depois `lanca-g12.sh` (envelope com `--teto 420`; traz `resultado-<carimbo>/` com o log saneado, `g12.resumo.tsv`, `g12.passos.tsv` e `validade-g12.txt`).
3. `python3 -I analisa-g12.py resultado-<carimbo>/g12`.
Uma execução por carimbo; nenhuma repetição sem aval.

## 3. O que não foi testado

- NADA rodou em GPU: nem o `ea` plugado no motor, nem o limite C2 dos logits com os experts em `v2a` (pode REPROVAR; ver o calibre no critério), nem o ganho de decode, nem os cubins no `tileiras` da 5090.
- Não há perfil por fase nesta unidade: `experts.kernel` não é registrado, só o passo de parede.
- Os roteiros antigos (G4e, G6, G9, G10) não removem `LASTRO_GEMV_EXPERT` do ambiente; com a variável definida e `v2a` os resultados deles não valem (critério seção 5).
- A janela falsa usa binário, `nvidia-smi` e `cargo` falsos; o envelope real do Strata e o `ssh` real não foram usados.

## 4. Correções da revisão 260 (antes de qualquer dado)

- Analisador: tabela ausente ou ilegível (inclusive na hora do hash) dá `DECISAO: SEM PROVA` sem traceback (`executa`, coberto no autoteste pela CLI: ambos ausentes, só o resumo, passos ilegíveis, diretório no lugar do arquivo). Mediana de decode ausente ou ilegível é SEM PROVA (a cláusula NAO DECIDE correspondente saiu do critério).
- Critério §3: o `ea` precisa mostrar efeito em cada pedido `v2a` (`logits_prefill_hash` diferente do pedido 1 ou `cruzado_l2_max` > 0), senão SEM PROVA; a VRAM acima do teto continua REPROVA antes dessa checagem.
- Comentários de cabeçalho de `gemv_despacho.rs`, `q8_gpu_expert_v2.rs` e `analisa-g12.py` atualizados. Hashes anteriores a esta correção: CRITERIO b8dc059e, CONGELADO c8fd384c, PLANO c5575181.
