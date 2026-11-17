#!/usr/bin/env bash
# Teste sem GPU da troca do padrao dos experts para v2a (ea). Roda a partir da raiz do repositorio.
# Cada guarda tem mutantes por sabotagem de COPIA (o original nunca e tocado) que a guarda tem de acusar.
set -u
ko=0
ok() { echo "ok   $1"; }
no() { echo "FALHA $1"; ko=$((ko+1)); }
D=rust/moe-rt/src/gemv_despacho.rs
G4E=qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh
G6=qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh
G9=qual-runs/G9-INTEGRA-V2A-20261115/janela-g9.sh
G10=qual-runs/G10-PERFIL-V2A-20261116/janela-g10.sh
# pasta literal de copias dos mutantes (fora do /tmp); arquivos mut-*, apagados pelo nome literal ao final
MD=/home/brenoperucchi/.cache/troca-experts-mutantes
mkdir -p /home/brenoperucchi/.cache/troca-experts-mutantes || exit 2

g_padrao() { grep -A3 'pub fn chave_expert_do_texto' "$1" | grep -q 'None => Ok(ChaveExpert::V2a)'; }
g_teste() { grep -A2 'fn variavel_dos_experts_ausente_e_v2a_o_padrao' "$1" | grep -q 'chave_expert_do_texto(None).unwrap(), ChaveExpert::V2a'; }
g_invalido() { grep -A3 'pub fn le_chave_expert' "$1" | grep -q '"v1" => Ok(ChaveExpert::V1)' && grep -q 'outro => Err(ErroQ8Gpu::Forma(format!("LASTRO_GEMV_EXPERT inv' "$1"; }
# g4e: unset e depois export v1
g_g4e() { awk '/unset .*LASTRO_GEMV_EXPERT/{u=NR} /^export LASTRO_GEMV_EXPERT=v1/{e=NR} END{exit !(u && e && e>u)}' "$1"; }
# env: -u da chave na lista e atribuicao DEPOIS de todos os -u. $1 = arquivo, $2 = inicio da chamada
g_env() {
  local l ult_u pos
  l=$(sed -n "/$2/,/--test-threads=1/p" "$1" | tr '\n' ' ')
  ult_u=$(echo "$l" | grep -ob -- ' -u ' | tail -1 | cut -d: -f1); pos=$(echo "$l" | grep -ob 'LASTRO_GEMV_EXPERT=v1' | head -1 | cut -d: -f1)
  echo "$l" | grep -q -- '-u LASTRO_GEMV_EXPERT ' && [ -n "$pos" ] && [ "$pos" -gt "${ult_u:-0}" ]
}
INI_G6='lanca_lastro "\$1" env -u LASTRO_G4E_CTX'
INI_G9='lanca_lastro "\$1" env -u LASTRO_G4E_CTX'
INI_G10='lanca_lastro "\$1" env -u LASTRO_GEMV'

# 1. codigo: padrao v2a, teste do padrao, v1 por chave, invalido erro
g_padrao $D && ok "padrao dos experts v2a no codigo" || no "padrao no codigo"
g_teste $D && ok "teste do padrao presente" || no "teste do padrao"
g_invalido $D && ok "v1 por chave e invalido erro no codigo" || no "v1/invalido no codigo"
! grep -q 'chave_expert_do_texto(None).unwrap(), ChaveExpert::V1' $D && ok "nenhum teste espera None => v1" || no "teste antigo (None => v1) ainda presente"
# 2. roteiros que medem v1 fixam as duas chaves
g_g4e $G4E && ok "g4e: unset e depois export LASTRO_GEMV_EXPERT=v1" || no "g4e"
g_env $G6 "$INI_G6" && ok "g6: LASTRO_GEMV_EXPERT=v1 depois do ultimo -u" || no "g6"
g_env $G9 "$INI_G9" && ok "g9: LASTRO_GEMV_EXPERT=v1 depois do ultimo -u" || no "g9"
g_env $G10 "$INI_G10" && ok "g10: LASTRO_GEMV_EXPERT=v1 depois do ultimo -u" || no "g10"
for f in $G4E $G6 $G9 $G10; do bash -n $f && ok "sintaxe $f" || no "sintaxe $f"; done
# 3. o env real entrega v1 ao filho com o pai v2a, v1 ou vazio
for pai in v2a v1 ""; do
  r=$(LASTRO_GEMV_EXPERT=$pai env -u X env -u LASTRO_G4E_CTX -u LASTRO_GEMV_EXPERT LASTRO_GEMV_EXPERT=v1 env | grep '^LASTRO_GEMV_EXPERT=')
  [ "$r" = "LASTRO_GEMV_EXPERT=v1" ] && ok "env pai '$pai' recebe v1" || no "env pai '$pai': $r"
done
# 4. G12 nao muda: o roteiro dela segue sem fixar v1 (os pedidos fixam a chave por conta propria)
! grep -q 'LASTRO_GEMV_EXPERT=v1' qual-runs/G12-INTEGRA-EXPERTS-20261116/janela-g12.sh && ok "g12 intocado (sem fixar v1 no roteiro)" || no "g12 foi alterado"

# 5. mutantes por sabotagem de copia: cada um tem de ser acusado
mut() { # $1 nome  $2 guarda  $3 original  $4 sed  [$5 inicio da chamada, so para g_env]
  local c=$MD/mut-$1; sed "$4" "$3" > "$c"
  if cmp -s "$3" "$c"; then no "mutante $1 nao alterou a copia"; return; fi
  if "$2" "$c" ${5:+"$5"}; then no "mutante $1 NAO acusado"; else ok "mutante $1 acusado"; fi
}
mut padrao-volta-v1 g_padrao $D 's/None => Ok(ChaveExpert::V2a)/None => Ok(ChaveExpert::V1)/'
mut teste-removido g_teste $D 's/fn variavel_dos_experts_ausente_e_v2a_o_padrao/fn outro_nome/'
mut invalido-vira-v1 g_invalido $D 's/outro => Err(ErroQ8Gpu::Forma(format!("LASTRO_GEMV_EXPERT inv/outro => Ok(ChaveExpert::V1) \/\/ inv/'
mut v1-removido g_invalido $D 's/"v1" => Ok(ChaveExpert::V1)/"v1" => Ok(ChaveExpert::V2a)/'
mut g4e-sem-export g_g4e $G4E 's/^export LASTRO_GEMV_EXPERT=v1/: sem/'
mut g4e-sem-unset g_g4e $G4E 's/ LASTRO_GEMV_EXPERT\( LASTRO_EXPERTS_GRADE\)\{0,1\}$/\1/'
mut g4e-export-antes g_g4e $G4E '/^export LASTRO_GEMV_EXPERT=v1/d;s/^unset \(.*\) LASTRO_GEMV_EXPERT$/export LASTRO_GEMV_EXPERT=v1\nunset \1 LASTRO_GEMV_EXPERT/'
mut g6-sem-atribuicao g_env $G6 's/LASTRO_GEMV_EXPERT=v1 //' "$INI_G6"
mut g6-sem-u g_env $G6 's/-u LASTRO_GEMV_EXPERT //' "$INI_G6"
mut g6-atribuicao-antes-dos-u g_env $G6 's/LASTRO_GEMV_EXPERT=v1 //;s/lanca_lastro "\$1" env -u /lanca_lastro "$1" env LASTRO_GEMV_EXPERT=v1 -u /' "$INI_G6"
mut g9-sem-atribuicao g_env $G9 's/LASTRO_GEMV_EXPERT=v1 //' "$INI_G9"
mut g9-sem-u g_env $G9 's/-u LASTRO_GEMV_EXPERT //' "$INI_G9"
mut g9-atribuicao-antes-dos-u g_env $G9 's/LASTRO_GEMV_EXPERT=v1 //;s/lanca_lastro "\$1" env -u /lanca_lastro "$1" env LASTRO_GEMV_EXPERT=v1 -u /' "$INI_G9"
mut g10-sem-atribuicao g_env $G10 's/LASTRO_GEMV_EXPERT=v1 //' "$INI_G10"
mut g10-sem-u g_env $G10 's/-u LASTRO_GEMV_EXPERT //' "$INI_G10"
mut g10-atribuicao-antes-dos-u g_env $G10 's/LASTRO_GEMV_EXPERT=v1 //;s/lanca_lastro "\$1" env -u /lanca_lastro "$1" env LASTRO_GEMV_EXPERT=v1 -u /' "$INI_G10"

# limpeza: nomes literais, na pasta literal
cd /home/brenoperucchi/.cache/troca-experts-mutantes && rm -f mut-* && cd .. && rmdir troca-experts-mutantes
echo "test-troca-experts: $ko falha(s)"; [ "$ko" = 0 ]
