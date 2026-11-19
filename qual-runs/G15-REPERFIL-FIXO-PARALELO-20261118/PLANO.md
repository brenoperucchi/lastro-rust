# G15: plano do re-perfil com os padrões novos (rascunho fixo e cópia em paralelo)

Estado: PREPARADO, nada rodou em GPU. A janela só abre depois do aviso do coordenador (a medição da U14 do cerebro usa o Strata) e sempre pelo envelope `janela-gpu-strata.sh`, liberada pelo Breno. O critério está em `CRITERIO.md` (hash em `CRITERIO-ANTES-DE-DADOS.sha256`) e o conjunto congelado em `CONGELADO.sha256`.

## Objetivo

Depois das unidades A (rascunho fixo) e B (cópia de experts em paralelo), ambas padrão no commit 3f9c695, medir de novo onde o passo gasta o tempo e achar o PRÓXIMO gargalo por regra escrita antes dos dados. Resultado: relatório com a decomposição, a frente vencedora pela regra, os tetos de ganho e uma proposta de unidade que volta ao coordenador antes de virar código.

## O que roda (uma janela, um envelope)

Ordem: `p2, c2, p4, c4, p3`, um teste de GPU por estágio.
- Principal `p2`, `p4`, `p3`: padrões novos, nenhuma chave fixada nem herdada (as seis variáveis são removidas do ambiente pelo roteiro e recusadas pelo teste).
- Controle `c2`, `c4`: `LASTRO_RASCUNHO=ref LASTRO_CACHE=ref`, mesmo roteiro, só relato. O controle de p3 fica de fora (custaria cerca de 7 minutos e meio e a comparação do prefill do p3 já existe na AB-JUNTAS e na G14).
- `p4`, `c2`, `c4` e `p3` só rodam se `p2` terminou válido.

Tempo estimado: 8 a 12 minutos de relógio (p2 ~30 s, c2 ~35 s, p4 ~20 s, c4 ~25 s, p3 de 5 a 6 min). Tetos: etapas de 240 s (p2, c2, p4, c4) e 900 s (p3), roteiro 1.200 s, envelope 1.500 s.

## Passos

1. (feito, sem GPU) Harness `rust/moe-rt/tests/perfil_g15.rs`, analisador `analisa-g15.py` com autoteste, roteiros `janela-g15.sh`, `lanca-g15.sh`, `compila-g15.sh`, testes `test-janela-g15.sh` e `mutantes-g15.sh`, critério e congelamento.
2. Aviso do coordenador de que a 5090 está livre e liberação do Breno.
3. `lanca-g15.sh --so-preflight` (transporta o pacote, compila no computador da 5090 sem GPU, confere GGUF e dumps).
4. `lanca-g15.sh` (envelope: para o Strata, roda `janela-g15.sh janela`, religa).
5. `python3 -I analisa-g15.py decide <pasta do resultado>` e `resumo <prefixo>`; escrever `RELATORIO.md` com a linha `DECISAO`, o controle e a proposta da unidade seguinte.
6. Devolver ao coordenador; nenhuma implementação sem aval.

## Configuração

Variáveis fora do git em `~/.config/lastro/g15-local.env` (modelo em `g15-local.env.exemplo` e `g15.env.exemplo`). Nada de UUID, IP ou caminho de modelo nos arquivos da pasta.

## Verificações sem GPU já previstas

Autoteste do analisador, `test-janela-g15.sh` (janela falsa de ponta a ponta, preflight, pacote), `mutantes-g15.sh` (sabotagens dos roteiros e do analisador), `compila-g15.sh` com contagens exatas de testes, testes puros do `perfil_g15` e a suíte da biblioteca.
