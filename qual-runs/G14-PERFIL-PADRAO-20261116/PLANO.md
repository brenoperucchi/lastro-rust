# G14: plano curto do re-perfil com os padrões atuais, preparação sem GPU

Critério: `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`). Medida, não aprovação. Ordem combinada com o Breno: C (kernels, feito nas G12 e G13), depois A (lançamentos e esperas restantes), depois B (cópia de experts e cache). A G14 mede e diz, por regra congelada antes dos dados, qual vem primeiro e o teto de ganho de cada um.
Esta etapa NÃO usou GPU: tudo foi compilado até o cubin e testado com janela falsa e mutantes.

## 1. O que foi feito

- `rust/moe-rt/tests/perfil_g14.rs` (a partir do `perfil_g10.rs`): não fixa chave nenhuma. Recusa (SEM PROVA) se `LASTRO_GEMV`, `LASTRO_GEMV_EXPERT` ou `LASTRO_EXPERTS_GRADE` existir no ambiente, lê as chaves efetivas antes de carregar o modelo, exige v2a/v2a/grade não explícito e registra `gemv_chave`, `gemv_expert_chave`, `experts_grade_chave`, `experts_grade_explicita` e, por pedido, os contadores `experts_chamadas_ref` (esperado 0) e `experts_chamadas_grade` (esperado (n+passos)*40). Perfis p2 e p4 (7 pedidos cada) e p3 (4 pedidos).
- `analisa-g14.py`: `resumo`, `decide` e `autoteste` (fronteiras do piso de ganho, da margem, de R1, de R2, da dispersão, discordância p2/p4, SEM PROVA por chave, hash, contador e número de pedidos). Relata lançamentos por token e a fração do passo fora do kernel, os tetos de A e de B e a ordem no prefill e no decode do p3 (só relato).
- `janela-g14.sh`, `lanca-g14.sh`, `compila-g14.sh`, `test-janela-g14.sh`, `mutantes-g14.sh`: no molde da G13. Os roteiros removem as três chaves do ambiente e nunca atribuem chave. `compila-g14.sh` exige contagem exata de testes e a prova de cubin dos kernels densos e agrupados.
- `DUMP-G14.sha256` (idêntico ao `DUMP-G13.sha256`), `CONGELADO.sha256`, `CRITERIO-ANTES-DE-DADOS.sha256`.
- `~/.config/lastro/g14-local.env` (fora do git, modo 600, copiado do g13).

## 2. Como rodar (depois da revisão, fora desta etapa)

1. `lanca-g14.sh --so-preflight` e depois `lanca-g14.sh` (envelope `janela-gpu-strata.sh`, teto 2300 s; uma execução).
2. `python3 -I analisa-g14.py decide resultado-<carimbo>` (e `resumo <prefixo>` por perfil).
Uma execução por carimbo; nenhuma repetição sem aval.

## 3. O que não foi testado

- NADA rodou em GPU: nem o perfil em eventos, nem os contadores no motor real, nem o cubin no `tileiras` da 5090.
- A duração da janela é estimativa.
- A janela falsa usa binário, `nvidia-smi` e `cargo` falsos; o envelope real e o `ssh` real não foram usados.
- As constantes da regra (piso 1,15x, margem 1,5, R1 1,05, R2 15%, dispersão 10%, realizável 0,5) são minhas e contestáveis até a janela.
