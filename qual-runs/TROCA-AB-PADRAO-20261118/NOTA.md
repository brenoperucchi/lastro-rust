# Troca do padrão das unidades A e B (decisão do Breno, 18/11/2026, 13:29)

Registro da decisão: `.herdr/DECISAO-BRENO-UNIDADES-A-B-PADRAO-20261118-1329.txt` ("aprovado A e B"). Evidência: janela A+B juntas na 5090, SUCESSO (decode 1,278x, prefill 1,409x e 1,469x, saídas iguais à referência), `qual-runs/AB-JUNTAS-20261118/RELATORIO.md`; cada unidade sozinha em `qual-runs/A-LANCAMENTOS-20261117/RELATORIO.md` e `qual-runs/B-CACHE-EXPERTS-20261117/`.

## Mudanças
1. `rust/moe-rt/src/rascunho_fixo.rs`: sem `LASTRO_RASCUNHO` o padrão é `fixo` (unidade A). `ref` continua por variável; valor inválido continua erro.
2. `rust/moe-rt/src/cache_copia.rs`: sem `LASTRO_CACHE` o padrão é `paralelo` (unidade B), com `LASTRO_CACHE_FIOS` padrão 3 (inalterado). `ref` continua por variável; valor inválido continua erro.
3. Comentários e doc-comments que diziam "padrão ref" foram atualizados; os testes puros `chave_ausente_e_fixo_o_padrao_ref_so_com_...` (rascunho) e `chave_ausente_e_paralelo_o_padrao_ref_so_com_...` (cache) conferem: ausente = novo, `ref` = ref, valores inválidos = erro.
4. Roteiros que medem o ref (G4E, G6, G9, G10) passam a fixar `LASTRO_RASCUNHO=ref` e `LASTRO_CACHE=ref` (e removem `LASTRO_CACHE_FIOS` do ambiente), como nas trocas anteriores.
5. Harnesses (achado da revisão 283): só o `ab_integra` fixava as duas chaves. O `cache_integra` (B) exigia o rascunho em `ref` sem fixá-lo (com o padrão novo todo pedido reprovaria); agora `fixa_chaves_base_b()` fixa v2a, v2a e rascunho `ref` por pedido, a proibição de `LASTRO_RASCUNHO`/`LASTRO_CACHE` no ambiente continua, e um teste puro confere a configuração efetiva (rascunho `ref`, cópia alternando `ref`/`paralelo`). O `rascunho_integra` (A) agora fixa a cópia em `ref` e confere por pedido (antes mediria os dois braços com a cópia `paralelo`). Por causa do teste novo, `compila-b.sh`, `mutantes-b.sh` e `test-janela-b.sh` (janela B, congelada e já travada pelo `CONGELADO.sha256`) passaram a exigir `cache_integra` com 23 anunciados e 20 passando (eram 22 e 19); `janela-a.sh` e `janela-b.sh` não mudaram.

Nada mais mudou: motor (`moe_gpu`, `atn_gpu`, `camada_gpu`, `modelo_gpu`, `cache_experts`) e kernels estão iguais ao commit 388946a, assim como `ab_integra`, `cache_copia_gpu` e G12, G13 e G14 (estes três não fixam as chaves e passam a rodar com fixo e paralelo).

## Voltar ao ref
`LASTRO_RASCUNHO=ref` e/ou `LASTRO_CACHE=ref` no ambiente do processo. As duas chaves são independentes.

## Limite honesto
A e B são esperadas bit a bit iguais ao `ref` (o contador de caminho, não o hash, prova qual rodou); foi medido na 5090 e a placa de medida atual é outra. Os roteiros e testes de janelas antigas que contam operações do `ref` (por exemplo G14, que mede "os padrões do motor") passam a medir fixo+paralelo se rodarem sem fixar.

## Teste
`qual-runs/TROCA-AB-PADRAO-20261118/test-troca.sh` (sem GPU, mutantes de cópia em `/home/brenoperucchi/.cache`).
