# G13: plano curto do agrupamento dos 8 experts numa grade, preparação sem GPU

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. Origem: decisão do Breno de 16/11/2026 (`../../.herdr/DECISAO-BRENO-EXPERTS-V2A-PADRAO-E-G13-20261116-1640.txt`, item 2), G12 (molde: `../G12-INTEGRA-EXPERTS-20261116/`, passo de 28,28 ms com experts e denso em `ea`) e G11 (microbench cadeia8, modos a e b). Teto de 12 GiB mantido; pesos como no GGUF (G1c); commits e push só com aval; o padrão da chave fica `ref`.
Esta etapa NÃO usou GPU (nem a 5090, nem a 3080 Ti): tudo foi compilado e testado com `CUDA_VISIBLE_DEVICES` vazio e nenhum teste ignorado foi executado.

## 1. O que foi feito

- `rust/moe-rt/src/experts_grade.rs` (novo): chave `LASTRO_EXPERTS_GRADE` (`ref` padrão, `grade`, outro valor = erro), os kernels `gemv_q8_v2_grade` (corpo do `gemv_q8_v2`/`ea` sem alteração aritmética, endereço do slot lido de uma tabela de 24 `i64` via `int_to_ptr`, matriz escolhida por `pid / NB`), `moe_silu_mul_grade` e `moe_acc_grade` (soma sequencial dos 8, pesos como 8 escalares f32), o plano de lançamento, a tabela de endereços e `lanca_experts` (variantes síncrona e assíncrona), os contadores `conta_ref`/`conta_grade`. 7 testes unitários.
- `rust/moe-rt/src/moe_gpu.rs`: `experts()` despacha pela chave e conta a chamada; o corpo antigo é `experts_ref`, intacto; `experts_grade` (exige 8 usados e experts em `v2a`) monta a tabela na ordem de `rot.ids`, envia 192 bytes por camada e lança 4 kernels. Buffers novos no `MoeRascunho` (`gu8`, `h8`, `dn8`, `zero`; 120 KiB). `bytes_rascunho` e seu teste atualizados.
- `rust/moe-rt/tests/microbench_g13.rs`: a cadeia de 8 experts em quatro modos (`ref_a`, `ref_b`, `grade_a`, `grade_b`; a = só enfileira e espera no fim, b = espera a cada lançamento), com slots de camada 0 num anel maior que 4 vezes o L2 e pesos fixos; confere a equivalência de um token (dn de cada expert e acumulação final) com tolerância relativa 1e-3 e recusa rodar se `LASTRO_GEMV_EXPERT` ou `LASTRO_EXPERTS_GRADE` estiver definida. Mostra quanto do tempo é lançamento e espera. Teste de GPU `#[ignore]`; 6 testes puros, incluindo os 4 kernels até o cubin `sm_120`.
- `rust/moe-rt/tests/g13_integra.rs` (a partir do `g12_integra.rs`): carrega o modelo uma vez e roda 21 pedidos em quatro prompts (p2, p4, p1 com 6 pedidos e 16 passos; p3 com 3 pedidos e 4 passos), alternando `LASTRO_EXPERTS_GRADE` por pedido com experts e denso fixos em `v2a`. Mede prefill e decode, grava o hash de todos os logits, a igualdade bit a bit com a referência, os cruzados, o primeiro desvio de id e os contadores de `experts()` por caminho. Recusa rodar com `LASTRO_GEMV`, `LASTRO_GEMV_EXPERT` ou `LASTRO_EXPERTS_GRADE` no ambiente. Contador fora do esperado é só relato no teste (o analisador decide: SEM PROVA).
- `analisa-g13.py` (regra do critério seção 3; autoteste com as fronteiras do ganho agregado 1,15, do piso por prompt 1,05, do prefill 0,95, da dispersão 5%, da VRAM, dos contadores de caminho, de C2 e C3 por prompt, e da validade).
- Roteiros: `janela-g13.sh` (duas etapas; a do microbench é só relato e `validade-g13.txt` registra `micro=`), `lanca-g13.sh` (envelope com `--teto 780`; pacote derivado do `CONGELADO.sha256`), `compila-g13.sh` (contagem exata por etapa, cubin dos 4 kernels agrupados com a linha `cubin ok: 4`), `g13.env.exemplo`, `g13-local.env.exemplo`, `test-janela-g13.sh` (janela falsa com os dois binários falsos, contenção, validade, cobertura do pacote, varredura de `include_str!`/`include_bytes!`, compilação real do pacote extraído, simulação do `exige`) e `mutantes-g13.sh`.
- `DUMP-G13.sha256`: hashes de `ids.txt` e dos 5 `result_output` (raw e shape) de p1, p2, p3 e p4. As linhas de p2 e p3 coincidem com o `DUMP.sha256` do G4e; as de p1 e p4 coincidem com o `DUMP.sha256` da G4d2 (commit bc60863). Todos os quatro dumps têm fonte congelada anterior.
- Congelamento: `CONGELADO.sha256` e `CRITERIO-ANTES-DE-DADOS.sha256`. Como `moe_gpu.rs` e `lib.rs` mudaram, os `CONGELADO.sha256` das unidades G9 a G12 deixam de conferir nesta árvore (as janelas já foram executadas e têm relatório; não são refeitas).

## 2. Como rodar (depois da revisão, fora desta etapa)

1. Arquivos de ambiente locais a partir dos `.exemplo` (o da G12 serve; `~/.config/lastro/g13-local.env` já existe neste computador, fora do git).
2. `lanca-g13.sh --so-preflight` e depois `lanca-g13.sh` (envelope com `--teto 780`; traz `resultado-<carimbo>/` com o log saneado, `g13.resumo.tsv`, `g13.passos.tsv`, as tabelas do microbench e `validade-g13.txt`).
3. `python3 -I analisa-g13.py resultado-<carimbo>/g13`.
Uma execução por carimbo; nenhuma repetição sem aval.

## 3. O que não foi testado

- NADA rodou em GPU: nem os kernels agrupados em execução, nem o `grade` plugado no motor, nem C1 a C4 dos 21 pedidos, nem o ganho de decode, nem o prefill, nem o cubin no `tileiras` da 5090 (o cubin `sm_120` foi compilado aqui, sem GPU).
- A duração da janela (7 a 10 minutos) é estimativa; o p3 domina e o prefill de 2.217 tokens na 5090 não foi medido.
- A equivalência bit a bit entre `grade` e `ref` é esperada, não demonstrada; o critério só exige a tolerância C2.
- A janela falsa usa binários, `nvidia-smi` e `cargo` falsos; o envelope real do Strata e o `ssh` real não foram usados.

## 4. Pontos para o Breno contestar antes de congelar de verdade

- X = 1,15 de ganho agregado no decode (passo de 28,28 para até cerca de 24,6 ms), piso 1,05 por prompt, guarda de prefill 0,95, dispersão 5%: valores meus, declarados no critério com o raciocínio.
- Incluir o p3 (2.217 tokens) na janela: dá a medida de prefill e contexto longo, mas leva a janela de cerca de 3 para 7 a 10 minutos. Retirar o p3 muda `CASOS`, `ROTEIRO` e o critério, e tem de ser feito antes do congelamento.
- Pedidos descartados: 1 `ref` e 1 `grade` por prompt pequeno e 1 `ref` no p3 (o JIT dos kernels novos cai no p2).

## 5. Correção da rodada 263 (antes de qualquer dado)

- Achado P2 do rev-1: `analisa-g13.py` validava só o cabeçalho; linha TSV curta ou com coluna a mais virava valor `None` e encerrava o analisador com `TypeError`/`AttributeError`, sem `DECISAO:`, podendo apagar uma REPROVA já registrada pela janela. Agora `le_tsv` e `organiza()` recusam, com `ValueError`, linha com coluna ausente (valor `None`) ou excedente (chave `None`); a CLI lê os hashes primeiro, e uma tabela ilegível com os hashes certos segue pela classificação da validade (VALIDA vira `SEM PROVA (tabela ilegivel ...)`, REPROVA da janela continua `REPROVA (... analise das tabelas: SEM PROVA (tabela ilegivel ...))`, hash que não bate continua SEM PROVA). Nenhuma exceção é capturada indiscriminadamente (só `ValueError`, `OSError`, `UnicodeDecodeError` e `csv.Error` na leitura). O critério não mudou (hash 08f58744 mantido).
- Autoteste novo: linha curta no resumo e nos passos, `ids_gerados` sem a coluna `valor`, colunas excedentes nos dois TSV, cada um com validade VALIDA, REPROVA e SEM PROVA com os hashes certos, hash errado e validade ausente; entradas diretas de `decide()` com `None`, chave `None` e coluna removida. 6 mutantes novos para isso.
- `mutantes-g13.sh` agora roda as cópias em paralelo (8 por padrão, `G13_MUT_JOBS`) e imprime o tempo; `test-janela-g13.sh` usa marcadores de `sleep` únicos por execução para poder rodar em várias cópias ao mesmo tempo. Cobertura igual (todos os mutantes anteriores mantidos). Tempo medido do `mutantes-g13.sh` completo (8 em paralelo): cerca de 7 min, contra cerca de 65 min em sequência (o tempo da versão corrigida na rodada 264 está na seção 6).
- Hashes anteriores a esta correção: `analisa-g13.py` 2105aa86, `CONGELADO.sha256` e2398aec, `PLANO.md` c299b80c.

## 6. Correção da rodada 264 (antes de qualquer dado)

- P2 (rev-1 e rev-2): o `mutantes-g13.sh` paralelo dava OK com mutante não aplicado (o `exit 3` do `sub()` matava o worker antes do `FALHA`; dois mutantes tinham o texto antigo do analisador; o script tem 61 chamadas, não 58). Agora: `sub()` devolve 3 em vez de `exit`; verificação prévia (fase 1) de que os 61 alvos de substituição existem nos arquivos congelados, antes de criar qualquer pasta, com `FALHA ... (preparo da copia falhou ...)` e rc 1; cada worker publica um `.rc`; no fim, exatamente um veredito (`ok` ou `FALHA`) e um status por mutante planejado, arquivo sem veredito ou sem status conta como FALHA, e `NOK + NF` tem de igualar o planejado. Os mutantes `analisador-cli-sem-oserror` e `analisador-cli-hash-fora-do-try` foram reescritos para o texto atual (guarda `except OSError` em volta da leitura dos hashes). Controles do próprio script (ganchos `G13_MUT_SO_CONTROLE=texto|preparo|morte`, só para teste): texto inexistente sai rc 1 com "preparo da copia falhou" e nada executado; falha de preparo no worker, rc 1 "preparo da copia falhou, rc=3"; worker morto antes de publicar, rc 1 "sem resultado".
- P3 (rev-2): em `test-janela-g13.sh` a variável `MB` dos marcadores de `sleep` era reatribuída ao caminho do `microbench_g13.rs` (agora `MBRS`), o que quebrava `$((MB+11))` e impedia a criação de `f2.sh`; o teste agora confere que `f2.sh` existe com o `sleep` do marcador.
- P3 (rev-2): a proveniência dos dumps p1 e p4 estava descrita como "primeiro uso"; conferido por mim com `comm -13` (0 linhas) que as 22 linhas de p1 e p4 de `DUMP-G13.sha256` estão no `DUMP.sha256` da G4d2 (bc60863). `CRITERIO.md` §4 e este plano corrigidos; hash anterior do critério: 08f58744 (novo em `CRITERIO-ANTES-DE-DADOS.sha256`). Só a proveniência mudou; nenhuma regra, limite ou constante.
- Hashes anteriores a esta correção: `PLANO.md` a45a9760, `CONGELADO.sha256` a4e8e922, `test-janela-g13.sh` adfd8bbb, `mutantes-g13.sh` 07ab63d5; `analisa-g13.py` e4983437 não mudou.
- Para depois (não implementado, observação do rev-2): se o ganho ficar perto de X, a tabela de 192 bytes pode ganhar buffer fixo no `MoeRascunho` (hoje há uma alocação de device por camada e por token).
