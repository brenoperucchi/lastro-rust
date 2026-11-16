# Troca do padrão dos experts roteados para v2a (ea) (decisão do Breno, 16/11/2026, 16:40)

Registro da decisão: `.herdr/DECISAO-BRENO-EXPERTS-V2A-PADRAO-E-G13-20261116-1640.txt` (item 1: "Sim, v2a padrão"). Base: G12 SUCESSO (decode de 38,755 para 28,279 ms/passo, 1,370x; C2 e C3 ok; VRAM de pico 12,26 GB). Limite registrado pela própria G12: 1 prompt de 16 passos, prefill não medido.

## Mudanças
1. `rust/moe-rt/src/gemv_despacho.rs`: sem `LASTRO_GEMV_EXPERT` o motor usa `v2a` (o `ea` da G11); `v1` continua disponível por `LASTRO_GEMV_EXPERT=v1`; valor inválido continua sendo erro. `chave_expert_do_texto(None)` passa a dar `V2a`. Testes: o teste misto antigo (esperava `None => V1`) perdeu essa linha e ganhou `variavel_dos_experts_ausente_e_v2a_o_padrao` (ausente = v2a, `v1` e `v2a` aceitos, `""` e `ea` erro). Comentários do módulo e da seção da G12 atualizados. Comentário de `q8_gpu_expert_v2.rs` (padrão) atualizado.
2. Roteiros de unidades já executadas que medem v1 como golden bit a bit passam a fixar `LASTRO_GEMV_EXPERT=v1` do mesmo modo que fixam `LASTRO_GEMV=v1`:
   - `qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh`: a chave entra no `unset` e há `export LASTRO_GEMV_EXPERT=v1` depois dele.
   - `qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh`: `-u LASTRO_GEMV_EXPERT` na lista e `LASTRO_GEMV_EXPERT=v1` depois de todos os `-u`.
   - `qual-runs/G9-INTEGRA-V2A-20261115/janela-g9.sh` e `qual-runs/G10-PERFIL-V2A-20261116/janela-g10.sh`: `-u LASTRO_GEMV_EXPERT` e `LASTRO_GEMV_EXPERT=v1` depois dos `-u` (os experts dessas duas unidades foram medidos em v1; os harnesses g9_integra e perfil_g10 só recusam `LASTRO_GEMV`, não a chave dos experts).
3. G12 não foi alterada: `janela-g12.sh` já remove as duas chaves do ambiente e `g12_integra.rs` as fixa por pedido (e recusa as duas no ambiente).
4. `qual-runs/TROCA-V2A-PADRAO-20261116/test-troca.sh`: a guarda "g6 nao remove mais a variavel" usava `grep -- '-u LASTRO_GEMV'`, que passou a casar também `-u LASTRO_GEMV_EXPERT`; agora exige a palavra inteira (`-u LASTRO_GEMV( |$)`). Mesmo comportamento para o que ela guardava.

## Hashes (sha256, depois da troca)
```
2c6132968c974c3e9dd567e863f90722bbff79715d615c9edc5b46582d53a6ef  qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh
226273060989a93d7c3d25f175879ff7107050d56c6d876414658393d66e98da  qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh
9c453421b267d90feea1a350537517cf8d4a529270e5880505c2bdb98c886e86  qual-runs/G9-INTEGRA-V2A-20261115/janela-g9.sh
4fe1df0c3b61a0146144be24103daaa176f583a38096ffaac8e38b3c137f5a18  qual-runs/G10-PERFIL-V2A-20261116/janela-g10.sh
c3445059b3e3a9444b488db2f2946c5708918dd99d82373bcab8ff0333924a29  rust/moe-rt/src/gemv_despacho.rs
a0f8aa0d95b3b56c9fa98a76421edc34b2423b91bd21fa0fc7dbf125503a0b69  rust/moe-rt/src/q8_gpu_expert_v2.rs
```

## Efeito nos `CONGELADO.sha256` e nos `test-janela` antigos (falhas esperadas, não é regressão)
- Os `CONGELADO.sha256` da G4e, G6, G9, G10 e G12 guardam os hashes de antes da troca e deixam de conferir nestas linhas: janelas g4e, g6, g9, g10 (as quatro mudadas) e `gemv_despacho.rs` (G9, G10, G12), `q8_gpu_expert_v2.rs` (G12). São unidades já executadas; os arquivos antigos estão no git. Outras linhas já divergiam antes desta troca (`lib.rs`, `moe_gpu.rs`, `camada_gpu.rs`, `modelo_gpu.rs` etc., por commits anteriores) e não são efeito dela.
- `G9-INTEGRA-V2A-20261115/test-janela-g9.sh`: continua com as 6 falhas que já tinha depois da troca do denso (recebe `LASTRO_GEMV=v1` do g6, hashes antigos); a troca dos experts acrescenta só a divergência de hash. `test-janela-g6.sh` mantém a falha única do dry-run que já tinha. `test-janela-g10.sh` e `test-janela-g12.sh` acusam falhas de pacote/dry-run/compilação do pacote; elas vêm de o manifesto da G10 e da G12 deixar de conferir depois da troca (consequência esperada, registrada acima); nenhuma menciona a chave.
- Janelas G4a a G4d2 e G5 não fixam nenhuma chave e já eram recusadas pelo próprio manifesto (ver `TROCA-V2A-PADRAO-20261116/NOTA.md`, item 5).
- Testes de GPU de camada, moe, modelo, gdn/atn, `fechamento_g4e` e `perfil_g6` só valem em v1: rodá-los à mão exige `LASTRO_GEMV=v1 LASTRO_GEMV_EXPERT=v1`. `g9_integra` e `perfil_g10` fixam só o denso por conta própria: as janelas g9 e g10 fixam os experts em v1; `g12_integra` fixa as duas.

## Verificação sem GPU
`test-troca.sh` (nesta pasta): padrão v2a no código, teste do padrão, v1 por chave e inválido erro, nenhum teste esperando `None => v1`, roteiros g4e/g6/g9/g10 fixam v1 (posição depois dos `-u`), env real entrega v1, G12 intocada, e 16 mutantes por sabotagem de cópia (cópias em `/home/brenoperucchi/.cache/troca-experts-mutantes`, apagadas ao fim por nome literal).
