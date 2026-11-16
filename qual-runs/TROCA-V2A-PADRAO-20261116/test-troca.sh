#!/usr/bin/env bash
# Teste sem GPU da troca do padrao para v2a. Roda a partir da raiz do repositorio.
set -u
ko=0
ok() { echo "ok   $1"; }
no() { echo "FALHA $1"; ko=$((ko+1)); }
# 1. o G6 passa v1 ao teste mesmo com v2a ou nada no ambiente pai
for pai in v2a v1 ""; do
  r=$(LASTRO_GEMV=$pai env -u X env -u LASTRO_G4E_CTX LASTRO_GEMV=v1 env | grep '^LASTRO_GEMV=')
  [ "$r" = "LASTRO_GEMV=v1" ] && ok "env pai '$pai' recebe v1" || no "env pai '$pai': $r"
done
# 2. a linha real do janela-g6.sh tem a atribuicao DEPOIS de todos os -u (env nao aceita -u depois de VAR=)
l=$(sed -n '/lanca_lastro "\$1" env -u LASTRO_G4E_CTX/,/LASTRO_G6_SAIDA/p' qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh | tr '\n' ' ')
ult_u=$(echo "$l" | grep -ob -- ' -u ' | tail -1 | cut -d: -f1); pos=$(echo "$l" | grep -ob 'LASTRO_GEMV=v1' | head -1 | cut -d: -f1)
[ -n "$pos" ] && [ "$pos" -gt "${ult_u:-0}" ] && ok "g6: LASTRO_GEMV=v1 depois do ultimo -u" || no "g6: posicao da atribuicao"
! grep -qE -- '-u LASTRO_GEMV( |$)' qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh && ok "g6 nao remove mais a variavel" || no "g6 ainda remove"
bash -n qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh && ok "g6 sintaxe" || no "g6 sintaxe"
# 3. g4e: unset e depois export v1
awk '/unset .*LASTRO_GEMV/{u=NR} /^export LASTRO_GEMV=v1/{e=NR} END{exit !(u && e && e>u)}' qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh && ok "g4e: unset e depois export v1" || no "g4e"
bash -n qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh && ok "g4e sintaxe" || no "g4e sintaxe"
# 4. o padrao no codigo
grep -q 'None => Ok(Chave::V2a)' rust/moe-rt/src/gemv_despacho.rs && ok "padrao v2a no codigo" || no "padrao no codigo"
grep -q 'fn variavel_ausente_e_v2a_o_padrao' rust/moe-rt/src/gemv_despacho.rs && ok "teste do padrao presente" || no "teste do padrao"
echo "test-troca: $ko falha(s)"; [ "$ko" = 0 ]
