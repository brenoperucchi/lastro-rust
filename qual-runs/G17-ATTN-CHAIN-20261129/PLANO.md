# G17 atenção encadeada: plano

Unidade `G17-ATTN-CHAIN-20261129`. Critério: `CRITERIO.md` (congelado por sha256 em `CRITERIO-ANTES-DE-DADOS.sha256` antes de qualquer pedido).

## O que muda

Com `LASTRO_ENCADEIA=on`, a camada de atenção ainda faz 24 esperas por passo (projeções q/k/v síncronas, q/k/v e `att_porta` descendo ao host para a conferência de finitude e subindo de novo). A GDN faz 4. A chave nova `LASTRO_ATTN_CHAIN` (`off|on`, padrão `off`) põe a atenção inteira na stream:

1. q, k, v: 3 `gemv_q8_sel_l` em `Lanc::Async` direto para o rascunho fixo.
2. Contagem de não finitos de q, k e v no device (kernel `attn_chain_kernels::attn_nonfinite_count`, um bloco, `!(x < +inf && -inf < x)`, soma num float).
3. `AtnGpu::step_chained`: as mesmas formas, posição, tabela RoPE, `lens` e rascunho fixo conferidos antes; cópias device a device para o rascunho 2-D; os mesmos 7 kernels na mesma ordem (`fn kernels`, compartilhada com o `off`).
4. `att_porta` copiada device a device, contada, e a projeção `o` em `Async`.
5. Uma única descida (`rascunho_fixo::baixa_varias`) de `sa` e dos 4 contadores; a primeira contagem diferente de zero (ordem q, k, v, `att_porta`, os rótulos do `off`) vira o erro do passo; antes de devolver o erro, `AtnGpu::discard_last_position` zera de novo a linha do cache K/V, volta a posição e marca a camada inutilizada (exige `reset`).

`LASTRO_ATTN_CHAIN=on` com `LASTRO_ENCADEIA` diferente de `on` é erro explícito. A chave é lida do ambiente uma vez (`attn_chain::key`) e a camada decide uma vez por passo (`decide_step`, dentro de `passo_interno`).

## Provas sem GPU

- Testes puros: `attn_chain::tests` (10), `encadeia::tests` (22, guardas de fonte atualizados), `g17_integra` (13 de 16), `encadeia_gpu` (10 puros de 21).
- `g17_count_kernel`: o kernel novo até o cubin `sm_120` nas formas do Groot ("cubin ok: 3").
- `mutantes-g17.sh`: N de N detectados, com controles que têm de sair com rc 1.
- `test-janela-g17.sh`, `compila-g17.sh` no Debian.

## Provas na janela (só com autorização; não fazem parte desta entrega)

- Etapa de segurança: os 9 testes `gpu_encadeia_` (incluindo off x on bit a bit, finitude detectada no device com reset e on sem encadeia).
- `--pretest`: 1 `ref` + 1 `B` do p2, 8 passos, 80 camadas de atenção encadeadas, mesmo hash.
- A/B: 34 pedidos, decisão pelo `analisa-g17.py` (ADOTAVEL ou NENHUM).
