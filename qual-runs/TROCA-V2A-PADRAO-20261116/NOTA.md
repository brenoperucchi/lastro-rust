# Troca do padrão do gemv_q8 para v2a (decisão do Breno, 16/11/2026, 01:52)

Registro da decisão: `.herdr/DECISAO-BRENO-V2A-PADRAO-20261116-0152.txt`. Base: G9 SUCESSO (decode 1,347x, mesmos 17 ids, logits dentro dos limites, VRAM 11,4 GiB).

Mudanças:
1. `rust/moe-rt/src/gemv_despacho.rs`: sem `LASTRO_GEMV` o motor usa `v2a`; `v1` continua disponível por `LASTRO_GEMV=v1`; valor inválido continua sendo erro. Teste `variavel_ausente_e_v2a_o_padrao`.
2. Janelas de unidades já executadas que medem o v1 (goldens bit a bit) passam a fixar `LASTRO_GEMV=v1`: `qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh` (export depois do unset) e `qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh` (variável depois dos `-u` do env). Os hashes desses dois roteiros mudam; os `CONGELADO.sha256` da G4e, G6 e G9 guardam os hashes anteriores e deixam de conferir nessas linhas (são unidades já executadas; os arquivos antigos estão no git).
3. `qual-runs/G9-INTEGRA-V2A-20261115/test-janela-g9.sh` descreve o estado de antes da troca (espera variável ausente e os hashes antigos): 6 falhas esperadas, não é regressão. A G9 não é repetida.
4. Testes de GPU de camada, moe, modelo, gdn/atn, `fechamento_g4e` e `perfil_g6` só valem em v1: rodá-los à mão exige `LASTRO_GEMV=v1`. `g9_integra` e as janelas G9 e G10 fixam a chave por conta própria.

5. Ordem de aplicação (decisão do exec, revisão 255): a troca só entra na árvore principal DEPOIS da janela da G10, porque o `CONGELADO.sha256` da G10 congela `gemv_despacho.rs`; a G10 fixa a chave por conta própria. As janelas G4a a G4d2 e G5 não fixam a chave e hoje já são recusadas pelo próprio manifesto delas. Uma guarda `define_chave(Chave::V1)` ou recusa clara nos testes de GPU de v1 fica para o próximo recongelamento dessas unidades.
