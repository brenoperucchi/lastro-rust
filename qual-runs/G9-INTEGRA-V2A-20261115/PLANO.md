# G9: plano curto da integração do `gemv_q8` v2a no motor, preparação sem GPU

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação, e não troca o padrão. Origem: `../G8-GEMV-V2-20261115/RELATORIO.md` (v2a SUCESSO no kernel isolado).
Esta etapa NÃO usou GPU (nem a 5090, nem a 3080 Ti): tudo foi compilado e testado com `CUDA_VISIBLE_DEVICES` vazio e nenhum teste ignorado foi executado. O kernel `gemv_q8` (`src/q8_gpu.rs`, sha256 604f9ae8…) e `src/q8_gpu_v2.rs` NÃO foram alterados.

## 1. O que foi feito

- `rust/moe-rt/src/gemv_despacho.rs` (novo; `lib.rs` ganhou `pub mod gemv_despacho;`): `Chave` (`v1`, `v2a`), `le_chave` (só `v1` e `v2a`; outro texto é erro), `chave` (lê `LASTRO_GEMV` uma vez; ausente = `v1`), `define_chave` (para o harness), `usa_v2a` (regra de queda) e `gemv_q8_sel` (a única função de despacho, com `sync_op` do perfil G6). 4 testes puros: chave, variável ausente = v1, regra de queda (7 formas do Groot usam o v2a; 12 formas fora da regra caem para o atual) e nomes; três sabotagens manuais da regra e do padrão foram detectadas e revertidas (não estão no script de mutantes porque exigem recompilar o crate).
- Pontos de chamada trocados para `gemv_q8_sel` (só o nome da função e o `use`): `camada_gpu.rs` (7 chamadas), `moe_gpu.rs` (3, shared expert), `modelo_gpu.rs` (1, `lm_head`). `gemv_q8_expert` (experts roteados) ficou como estava.
- `rust/moe-rt/tests/g9_integra.rs` (novo): o harness de GPU `gpu_g9_integra` (modelo completo, 6 pedidos, chaves alternadas, TSV de resumo e de passos) e 6 testes puros (roteiro, limites cruzados, regra de empate por gap, serialização round-trip, hash), além dos do G4e incluídos como módulo. Reusa `fechamento_g4e.rs` e `perfil_g6` como a G6.
- `analisa-g9.py` (regra do critério seção 3, com autoteste de fronteiras: ganho 1,25 e 1,2471; dispersão 5,0% e 5,7%; limites cruzados L2 e abs no limite e 1% acima; primeiro id divergente em passo forçado, livre com gap largo e livre com gap no limite e 1% acima, duas divergências no mesmo pedido, formato exato do Rust; VRAM; limites do teste diferentes dos congelados; roteiro e passos incompletos; mediana inconsistente; os estados de validade).
- Roteiro no molde da G6 e da G8: `janela-g9.sh` (um estágio, teto 240 s, máximo 300 s, `validade-g9.txt` com estado, rc, veredito e os hashes das duas tabelas), `lanca-g9.sh` (envelope `--teto 420`), `compila-g9.sh` (compila e roda SEM GPU o despacho, os testes puros e o v2a até o cubin das 11 formas; falha = rc 4, não lance), `g9.env.exemplo`, `g9-local.env.exemplo`, `test-janela-g9.sh` (binários e `nvidia-smi` falsos, janelas falsas, validade, saneamento) e `mutantes-g9.sh` (sabotagens do roteiro e do analisador; cada uma tem de fazer o autoteste falhar na verificação certa).

## 2. Como se roda (uma vez, com aval do Breno)

1. `lanca-g9.sh --so-preflight` (compila e testa no computador da 5090 sem GPU; preflight sem GPU).
2. `lanca-g9.sh` (envelope com `--teto 420`; traz `resultado-<carimbo>/` com o log saneado, `g9.resumo.tsv`, `g9.passos.tsv` e `validade-g9.txt`).
3. `python3 -I analisa-g9.py resultado-<carimbo>/g9` (lê as duas tabelas e o `validade-g9.txt` da mesma pasta).
Nenhum commit nem push; resultado só com o relatório para o Breno.

## 3. O que NÃO foi testado

- NADA rodou em GPU: o v2a plugado no motor completo, a numérica de ponta a ponta, o ganho no decode e o JIT dos kernels do v2a dentro do motor são desconhecidos até a janela. O v2a foi compilado até o cubin `sm_120` para as 11 formas (G8), e o despacho foi testado só nas regras puras (chave e queda).
- O `gemv_q8_sel` não teve teste de GPU próprio (o `v1` com chave padrão chama o mesmo kernel de antes; o `v2a` só roda na janela).
- Os testes de GPU existentes (camada, moe, modelo, fechamento) não foram executados; valem em `v1` e não em `v2a` (CRITERIO.md, seção 5).
- A janela não mede prefill, p3, experts roteados nem outras placas.

## Nota de versão v2 (rodada 252, antes de qualquer dado)

Mudanças: (1) `g9_integra.rs` serializa limites, margens, gap e valores de corretude com round-trip exato (`{:e}`); antes `{:.6e}` gravava `2.837181e-5` e o analisador dava SEM PROVA em toda janela. Teste puro Rust (`serializacao_dos_limites_e_dos_valores_e_round_trip_exata`) e autoteste Python com a linha exata do Rust (`2.8371810914e-5`) mais o caso negativo `2.837181e-5`; tolerância do analisador inalterada (1e-9 relativa). (2) C3 valida os ids até o primeiro desvio inclusive; o sufixo depois dele não é comparado, e isto NÃO permite alegar que os 17 ids foram verificados. (3) Evidência do empate: gap entre o logit máximo da referência v1 e o logit que ela dá ao id escolhido pelo v2a (`div_gap`), aceito se <= 2 x `CRUZ_ABS`, só em passo livre; testes em Rust e Python (`[1, 1-eps, -1]`, empate entre mais de 2 tokens, limite exato, duas divergências nos dois sentidos). O analisador também recalcula `v1_ids_iguais` das tabelas. (4) `janela-g4e.sh` (era 30c311b4, agora 23f069aa) e `janela-g6.sh` (era 470ecedb, agora df5afa9a) removem `LASTRO_GEMV` do ambiente do teste; os `CONGELADO.sha256` das duas unidades tiveram só essa linha atualizada (outras linhas deles já divergiam por mudanças de `src/` das unidades G8 e G9 e não foram tocadas), com `NOTA-20261115-LASTRO_GEMV.txt` em cada pasta; os dois roteiros entram no `CONGELADO.sha256` da G9. (5) C2 reescrito como tolerância experimental, não garantia (CRITERIO e comentário do teste); C1 e C2 não foram ampliados. `mutantes-g9.sh` passou de 21 para 28 sabotagens na v2 (volta ao formato de precisão fixa, gap com precisão fixa, roteiros antigos sem o unset, tolerância frouxa, desvio só pela margem, sufixo comparado, v1 só pela bandeira).
Hashes anteriores (v1): CRITERIO 94647bc2, analisa-g9 071e91ee, janela-g9 e966db13, lanca-g9 d3043df7, compila-g9 c56f110e, PLANO a53893ed, mutantes-g9 4529e487, test-janela-g9 6248a269, gemv_despacho 2d6a9192, g9_integra 6c8d966b.

## Nota de versão v3 (rodada 253, antes de qualquer dado)

Mudança única: `lanca-g9.sh` passa a mandar no tar os dois roteiros exigidos pelo `CONGELADO.sha256` (`qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh` e `qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh`); antes uma preparação remota limpa, ou com as versões antigas, recusava (rc 2) na checagem do manifesto de `compila-g9.sh`, antes do preflight. `test-janela-g9.sh` ganhou a guarda de cobertura (cada entrada do manifesto é coberta pela lista REAL do tar do `lanca-g9.sh`) e a simulação do transporte numa árvore de destino nova e noutra com versões antigas dos dois roteiros (a extração os substitui), com `sha256sum -c` do manifesto completo antes de qualquer compilação. `mutantes-g9.sh` ganhou 3 sabotagens (sem o roteiro G6, sem o roteiro G4e, sem as fontes) e passa a ter 31. Nenhum arquivo Rust mudou.
Hashes anteriores (v2): lanca-g9 d3043df7, test-janela-g9 eb93216b, mutantes-g9 e933ce4f, PLANO f0f41178 (CRITERIO 1655f79e, analisa-g9 91fdfa93, janela-g9 e966db13, compila-g9 c56f110e, g9_integra fe2aa147 e gemv_despacho 2d6a9192 não mudaram).

