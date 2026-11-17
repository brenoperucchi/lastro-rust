#!/usr/bin/env bash
# Teste sem GPU da troca do padrao dos experts agrupados para grade (LASTRO_EXPERTS_GRADE). Roda de qualquer pasta (entra na raiz do repositorio).
# Cada guarda tem mutantes por sabotagem de COPIA (o original nunca e tocado) que a guarda tem de acusar. Os mutantes rodam em paralelo; a contabilidade final
# exige exatamente um resultado valido por mutante planejado, e uma verificacao previa confere que todo alvo de substituicao existe no arquivo.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$AQUI/../.." || exit 2
BASE=8d90b6e   # ultimo commit antes da troca (G13 SUCESSO)
ko=0
ok() { echo "ok   $1"; }
no() { echo "FALHA $1"; ko=$((ko+1)); }
EG=rust/moe-rt/src/experts_grade.rs
MG=rust/moe-rt/src/moe_gpu.rs
G4E=qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh
G6=qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh
G9=qual-runs/G9-INTEGRA-V2A-20261115/janela-g9.sh
G10=qual-runs/G10-PERFIL-V2A-20261116/janela-g10.sh
G12=qual-runs/G12-INTEGRA-EXPERTS-20261116/janela-g12.sh
G13=qual-runs/G13-EXPERTS-GRADE-20261116/janela-g13.sh
G13T=rust/moe-rt/tests/g13_integra.rs
# pasta literal de copias (fora do /tmp); apagada pelo nome literal ao final
MD=/home/brenoperucchi/.cache/troca-grade-mutantes
[ ! -e "$MD" ] || { echo "RECUSADO: $MD ja existe (remova a mao)"; exit 2; }
mkdir -p /home/brenoperucchi/.cache || exit 2
mkdir "$MD" || exit 2
mkdir "$MD/res" || exit 2

g_padrao() { grep -A3 'pub fn chave_grade_do_texto' "$1" | grep -q 'None => Ok(ChaveGrade::Grade)'; }
g_teste() { grep -A2 'fn variavel_ausente_e_grade' "$1" | grep -q 'chave_grade_do_texto(None).unwrap(), ChaveGrade::Grade'; }
g_ref_chave() { grep -A3 'pub fn le_chave_grade' "$1" | grep -q '"ref" => Ok(ChaveGrade::Ref)' && grep -A4 'pub fn le_chave_grade' "$1" | grep -q '"grade" => Ok(ChaveGrade::Grade)'; }
g_invalido() { grep -q 'outro => Err(ErroQ8Gpu::Forma(format!("LASTRO_EXPERTS_GRADE inv' "$1"; }
g_fallback() { grep -A3 'pub fn caminho_efetivo' "$1" | grep -q 'chave == ChaveGrade::Grade && !explicita && (!experts_v2a || n_usados != N_EXPERTS_GRADE || !forma_ok)' && grep -A4 'pub fn caminho_efetivo' "$1" | grep -q 'ChaveGrade::Ref'; }
g_teste_fallback() { grep -q 'assert_eq!(caminho_efetivo(Grade, false, false, 8, true), Ref)' "$1" && grep -q 'assert_eq!(caminho_efetivo(Grade, true, false, 8, true), Grade)' "$1" && grep -q 'assert_eq!(caminho_efetivo(Grade, false, true, 8, false), Ref)' "$1" && grep -q 'assert_eq!(caminho_efetivo(Grade, true, true, 8, false), Grade)' "$1"; }
# estado unico: uma celula, o setter e o texto publicam o estado certo, a init nao passa pelo setter, a publicacao e um compare_exchange
reg_estado() { awk '/^fn estado_do_texto/{p=1} /^pub fn chave_grade\(\)/{exit} p' "$1"; }
g_estado() {
  ! grep -q 'CHAVE_EXPLICITA' "$1" && grep -q 'static ESTADO_GRADE: AtomicU8' "$1" \
  && grep -A3 'pub fn define_chave_grade' "$1" | grep -q 'E_GRADE_EXPL' \
  && reg_estado "$1" | grep -q '(ChaveGrade::Grade, false) => E_GRADE_IMPL' \
  && reg_estado "$1" | grep -q 'compare_exchange(E_NAO_DEF, novo' \
  && [ "$(reg_estado "$1" | grep -c 'define_chave_grade(')" = 1 ] \
  && grep -A2 'pub fn chave_grade_e_explicita' "$1" | grep -q 'resolve(&ESTADO_GRADE, inicial_do_ambiente)'
}
g_teste_estado() { grep -q 'fn estado_da_chave_publicado_de_uma_vez' "$1" && grep -q 'Barrier::new(8)' "$1" && grep -q 'leitor viu grade explícito' "$1" && grep -q 'v == E_NAO_DEF || v == E_GRADE_IMPL' "$1"; }
g_forma() { grep -A12 'pub fn forma_suportada' "$1" | grep -q 'plano_gemv(2 \* N_EXPERTS_GRADE, l_gu, c_gu, 0, false).is_ok() && plano_gemv(N_EXPERTS_GRADE, l_dn, c_dn, 2 \* N_EXPERTS_GRADE, true).is_ok()' && grep -A5 'pub fn forma_suportada' "$1" | grep -q '!p2(layout.inter) || !p2(layout.hidden)'; }
g_teste_forma() { grep -q 'fn forma_suportada_groot_fica_e_as_outras_caem' "$1" && grep -q 'assert!(forma_suportada(L))' "$1" && grep -q 'assert!(!forma_suportada(pequeno.layout()))' "$1" && grep -q 'ChaveGrade::Grade, true, true, 8, forma_suportada(pequeno.layout())), ChaveGrade::Grade' "$1"; }
g_motor() { grep -q 'chave_grade_e_explicita()' "$1" && grep -q 'forma_ok = crate::experts_grade::forma_suportada(lay)' "$1" && grep -q 'caminho_efetivo(chave, explicita, v2a, self.d.n_usados, forma_ok)' "$1"; }
g_nada_ref() { ! grep -q 'chave_grade_do_texto(None).unwrap(), ChaveGrade::Ref' "$1" && ! grep -q 'ausente = `ref`' "$1"; }
# corpo dos kernels (modulo grade_kernels) identico ao do commit base
kern() { awk '/^pub mod grade_kernels/{p=1} /^\/\/ ----/{if(p)exit} p' "$1"; }
g_kernels() { [ "$(kern "$1" | sha256sum)" = "$(git show $BASE:$EG | kern /dev/stdin | sha256sum)" ]; }
# experts_ref: o corpo da funcao identico ao do commit base
eref() { awk '/fn experts_ref\(/{p=1} p{print} p&&/^    }$/{exit}' "$1"; }
g_ref_intocado() { [ -n "$(eref "$1")" ] && [ "$(eref "$1" | sha256sum)" = "$(git show $BASE:$MG | eref /dev/stdin | sha256sum)" ]; }
# g4e: unset e depois export ref
g_g4e() { awk '/unset .*LASTRO_EXPERTS_GRADE/{u=NR} /^export LASTRO_EXPERTS_GRADE=ref/{e=NR} END{exit !(u && e && e>u)}' "$1"; }
# env: -u da chave na lista e atribuicao DEPOIS de todos os -u. $1 = arquivo, $2 = inicio da chamada
g_env() {
  local l ult_u pos
  l=$(sed -n "/$2/,/--test-threads=1/p" "$1" | tr '\n' ' ')
  ult_u=$(echo "$l" | grep -ob -- ' -u ' | tail -1 | cut -d: -f1); pos=$(echo "$l" | grep -ob 'LASTRO_EXPERTS_GRADE=ref' | head -1 | cut -d: -f1)
  echo "$l" | grep -q -- '-u LASTRO_EXPERTS_GRADE ' && [ -n "$pos" ] && [ "$pos" -gt "${ult_u:-0}" ]
}
INI_G6='lanca_lastro "\$1" env -u LASTRO_G4E_CTX'
INI_G9='lanca_lastro "\$1" env -u LASTRO_G4E_CTX'
INI_G10='lanca_lastro "\$1" env -u LASTRO_GEMV'
# G13: o roteiro remove a chave do ambiente e o harness a fixa por pedido; G12 segue sem mencionar a chave
g_g13() { [ "$(grep -o -- '-u LASTRO_EXPERTS_GRADE' "$1" | wc -l)" -ge 2 ]; }  # as duas chamadas (pacote e teste)
g_g13t() { grep -q 'define_chave_grade(ped.via)' "$1" && grep -q '"LASTRO_EXPERTS_GRADE"\]' "$1"; }
g_g12() { ! grep -q 'LASTRO_EXPERTS_GRADE' "$1"; }

# 1. codigo
g_padrao $EG && ok "padrao grade no codigo" || no "padrao no codigo"
g_teste $EG && ok "teste da variavel ausente = grade presente" || no "teste da variavel ausente"
g_ref_chave $EG && ok "ref e grade por chave" || no "ref/grade por chave"
g_invalido $EG && ok "valor invalido continua erro" || no "valor invalido"
g_fallback $EG && ok "padrao implicito cai no ref com experts v1 ou n_usados != 8; explicito nunca" || no "regra de queda"
g_teste_fallback $EG && ok "teste da regra de queda presente" || no "teste da regra de queda"
g_estado $EG && ok "chave e explicitude num estado atomico unico (init sem passar pelo setter)" || no "estado unico"
g_teste_estado $EG && ok "teste da init concorrente presente" || no "teste da init concorrente"
g_forma $EG && ok "forma_suportada reusa plano_gemv e potencias de dois" || no "forma_suportada"
g_teste_forma $EG && ok "teste da forma (Groot fica, 256x128 e inter 96 caem)" || no "teste da forma"
g_motor $MG && ok "o motor decide por caminho_efetivo" || no "motor"
g_nada_ref $EG && ok "nenhum teste ou comentario diz que o padrao e ref" || no "resto de padrao ref"
g_kernels $EG && ok "corpo dos kernels intocado (igual a $BASE)" || no "kernels alterados"
g_ref_intocado $MG && ok "experts_ref intocado (igual a $BASE)" || no "experts_ref alterado"
# 2. roteiros que medem o ref fixam a chave
g_g4e $G4E && ok "g4e: unset e depois export ref" || no "g4e"
g_env $G6 "$INI_G6" && ok "g6: =ref depois do ultimo -u" || no "g6"
g_env $G9 "$INI_G9" && ok "g9: =ref depois do ultimo -u" || no "g9"
g_env $G10 "$INI_G10" && ok "g10: =ref depois do ultimo -u" || no "g10"
for f in $G4E $G6 $G9 $G10; do bash -n $f && ok "sintaxe $f" || no "sintaxe $f"; done
# 3. o env real entrega ref ao filho com o pai grade, ref ou vazio
for pai in grade ref ""; do
  r=$(LASTRO_EXPERTS_GRADE=$pai env -u X env -u LASTRO_G4E_CTX -u LASTRO_EXPERTS_GRADE LASTRO_EXPERTS_GRADE=ref env | grep '^LASTRO_EXPERTS_GRADE=')
  [ "$r" = "LASTRO_EXPERTS_GRADE=ref" ] && ok "env pai '$pai' recebe ref" || no "env pai '$pai': $r"
done
# 4. G13 e G12 intocadas
g_g13 $G13 && ok "g13: roteiro remove a chave do ambiente" || no "g13 roteiro"
g_g13t $G13T && ok "g13_integra fixa a chave por pedido e recusa a do ambiente" || no "g13_integra"
git diff --quiet $BASE -- qual-runs/G13-EXPERTS-GRADE-20261116 $G13T rust/moe-rt/tests/microbench_g13.rs && ok "G13 intocada (igual a $BASE)" || no "G13 alterada"
g_g12 $G12 && ok "g12: roteiro nao menciona a chave (registrado na NOTA)" || no "g12 foi alterado"
git diff --quiet $BASE -- qual-runs/G12-INTEGRA-EXPERTS-20261116 rust/moe-rt/tests/g12_integra.rs && ok "G12 intocada (igual a $BASE)" || no "G12 alterada"

# 5. mutantes por sabotagem de copia. Plano = lista de (nome, guarda, original, antigo, novo [, inicio da chamada])
NPLAN=0; ERROS_ALVO=0; PLANO="$MD/plano.txt"; : > "$PLANO"
mut() {  # $1 nome $2 guarda $3 original $4 texto antigo $5 novo $6 inicio (so g_env)
  NPLAN=$((NPLAN+1)); echo "$1" >> "$PLANO"
  # verificacao previa: o alvo existe no original (texto literal, sem regex)
  if ! python3 -I -c 'import sys; sys.exit(0 if sys.argv[2] in open(sys.argv[1]).read() else 3)' "$3" "$4"; then
    echo "FALHA mutante $1 (preparo da copia falhou: alvo de substituicao inexistente em $3)"; ERROS_ALVO=$((ERROS_ALVO+1)); return
  fi
  [ "${FASE:-}" = executa ] || return 0
  ( c="$MD/mut-$1"
    python3 -I -c 'import sys; f,a,b,o=sys.argv[1:]; s=open(f).read(); open(o,"w").write(s.replace(a,b,1))' "$3" "$4" "$5" "$c" || { echo "FALHA mutante $1 (preparo da copia falhou)" > "$MD/res/$1.txt"; echo 3 > "$MD/res/$1.rc"; exit 0; }
    if cmp -s "$3" "$c"; then echo "FALHA mutante $1 nao alterou a copia"
    elif "$2" "$c" ${6:+"$6"}; then echo "FALHA mutante $1 NAO acusado"; else echo "ok   mutante $1 acusado"; fi > "$MD/res/$1.txt"
    echo 0 > "$MD/res/$1.rc" ) &
}
lista() {
mut padrao-volta-ref g_padrao $EG 'None => Ok(ChaveGrade::Grade)' 'None => Ok(ChaveGrade::Ref)'
mut teste-removido g_teste $EG 'fn variavel_ausente_e_grade' 'fn outro_nome'
mut teste-espera-ref g_teste $EG 'chave_grade_do_texto(None).unwrap(), ChaveGrade::Grade);
    }

    #[test]
    fn padrao_implicito' 'chave_grade_do_texto(None).unwrap(), ChaveGrade::Ref);
    }

    #[test]
    fn padrao_implicito'
mut ref-removido g_ref_chave $EG '"ref" => Ok(ChaveGrade::Ref)' '"ref" => Ok(ChaveGrade::Grade)'
mut grade-removido g_ref_chave $EG '"grade" => Ok(ChaveGrade::Grade)' '"grade" => Ok(ChaveGrade::Ref)'
mut invalido-vira-grade g_invalido $EG 'outro => Err(ErroQ8Gpu::Forma(format!("LASTRO_EXPERTS_GRADE inv' 'outro => Ok(ChaveGrade::Grade) // inv'
mut fallback-sem-v1 g_fallback $EG '!explicita && (!experts_v2a || n_usados != N_EXPERTS_GRADE || !forma_ok)' '!explicita && (n_usados != N_EXPERTS_GRADE || !forma_ok)'
mut fallback-sem-n-usados g_fallback $EG '(!experts_v2a || n_usados != N_EXPERTS_GRADE || !forma_ok)' '(!experts_v2a || !forma_ok)'
mut fallback-sem-forma g_fallback $EG ' || !forma_ok)' ')'
mut fallback-vale-no-explicito g_fallback $EG 'chave == ChaveGrade::Grade && !explicita &&' 'chave == ChaveGrade::Grade &&'
mut teste-fallback-removido g_teste_fallback $EG 'assert_eq!(caminho_efetivo(Grade, false, false, 8, true), Ref);' '// removido'
mut teste-explicito-removido g_teste_fallback $EG 'assert_eq!(caminho_efetivo(Grade, true, false, 8, true), Grade);' '// removido'
mut teste-forma-implicita-removido g_teste_fallback $EG 'assert_eq!(caminho_efetivo(Grade, false, true, 8, false), Ref);' '// removido'
mut teste-forma-explicita-removido g_teste_fallback $EG 'assert_eq!(caminho_efetivo(Grade, true, true, 8, false), Grade);' '// removido'
mut define-nao-marca-explicita g_estado $EG 'if c == ChaveGrade::Ref { E_REF } else { E_GRADE_EXPL }' 'if c == ChaveGrade::Ref { E_REF } else { E_GRADE_IMPL }'
mut env-grade-presente-vira-implicito g_estado $EG '(ChaveGrade::Grade, false) => E_GRADE_IMPL' '(ChaveGrade::Grade, false) => E_GRADE_EXPL'
mut estado-volta-a-duas-celulas g_estado $EG 'static ESTADO_GRADE: AtomicU8' 'static CHAVE_EXPLICITA: AtomicU8 = AtomicU8::new(0);
static ESTADO_GRADE: AtomicU8'
mut init-passa-pelo-setter g_estado $EG '    let novo = inicial()?;' '    let novo = inicial()?; define_chave_grade(ChaveGrade::Grade);'
mut publicacao-sem-compare-exchange g_estado $EG 'compare_exchange(E_NAO_DEF, novo' 'compare_exchange_weak(E_NAO_DEF, novo'
mut chave-sem-estado-unico g_estado $EG 'resolve(&ESTADO_GRADE, inicial_do_ambiente)' 'resolve(&AtomicU8::new(E_NAO_DEF), inicial_do_ambiente)'
mut teste-init-removido g_teste_estado $EG 'fn estado_da_chave_publicado_de_uma_vez' 'fn outro_nome_estado'
mut teste-init-sem-barreira g_teste_estado $EG 'Barrier::new(8)' 'Barrier::new(1)'
mut forma-sem-plano-down g_forma $EG ' && plano_gemv(N_EXPERTS_GRADE, l_dn, c_dn, 2 * N_EXPERTS_GRADE, true).is_ok()' ''
mut forma-sem-potencia-de-dois g_forma $EG '!p2(layout.inter) || !p2(layout.hidden)' 'false'
mut teste-forma-removido g_teste_forma $EG 'assert!(!forma_suportada(pequeno.layout()));' '// removido'
mut teste-forma-sem-groot g_teste_forma $EG 'assert!(forma_suportada(L));' '// removido'
mut motor-ignora-caminho g_motor $MG 'caminho_efetivo(chave, explicita, v2a, self.d.n_usados, forma_ok)' 'chave'
mut motor-sem-forma g_motor $MG 'self.d.n_usados, forma_ok)' 'self.d.n_usados, true)'
mut motor-sem-estado-unico g_motor $MG 'chave_grade_e_explicita()' 'chave_grade_e_explicita_x()'
mut comentario-padrao-ref g_nada_ref $EG 'ausente = `grade` (o padrão); presente' 'ausente = `ref` (o padrão); presente'
mut kernel-silu-alterado g_kernels $EG 'out.store((tg / (one + exp(negf(tg)))) * tu);' 'out.store((tg / (one + exp(negf(tg)))) * tu + one);'
mut kernel-acc-alterado g_kernels $EG 'a = a + d7 * w7.broadcast(const_shape![N]);' 'a = a + d7 * w6.broadcast(const_shape![N]);'
mut experts-ref-alterado g_ref_intocado $MG 'fn experts_ref(' 'fn experts_ref_x('
mut g4e-sem-export g_g4e $G4E 'export LASTRO_EXPERTS_GRADE=ref' ': sem'
mut g4e-sem-unset g_g4e $G4E 'LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE
' 'LASTRO_GEMV_EXPERT
'
mut g4e-export-valor-errado g_g4e $G4E 'export LASTRO_EXPERTS_GRADE=ref' 'export LASTRO_EXPERTS_GRADE=grade'
for n in g6:G6:INI_G6 g9:G9:INI_G9 g10:G10:INI_G10; do
  nome=${n%%:*}; r=${n#*:}; var=${r%%:*}; ini=${r#*:}
  mut $nome-sem-atribuicao g_env ${!var} 'LASTRO_EXPERTS_GRADE=ref ' '' "${!ini}"
  mut $nome-sem-u g_env ${!var} '-u LASTRO_EXPERTS_GRADE ' '' "${!ini}"
  mut $nome-valor-errado g_env ${!var} 'LASTRO_EXPERTS_GRADE=ref ' 'LASTRO_EXPERTS_GRADE=grade ' "${!ini}"
done
mut g6-atribuicao-antes-dos-u g_env $G6 'lanca_lastro "$1" env -u ' 'lanca_lastro "$1" env LASTRO_EXPERTS_GRADE=ref -u ' "$INI_G6"
mut g13-roteiro-sem-unset g_g13 $G13 '-u LASTRO_EXPERTS_GRADE' ''
mut g13-teste-sem-fixar g_g13t $G13T 'define_chave_grade(ped.via)' '// sem'
mut g13-teste-aceita-env g_g13t $G13T '"LASTRO_EXPERTS_GRADE"]' '"X"]'
mut g12-roteiro-ganha-chave g_g12 $G12 '-u LASTRO_GEMV_EXPERT ' '-u LASTRO_GEMV_EXPERT -u LASTRO_EXPERTS_GRADE '
}
lista   # fase 1: so confere os alvos
if [ "$ERROS_ALVO" != 0 ]; then
  echo "test-troca: $ERROS_ALVO alvo(s) de substituicao inexistente(s); mutantes nao executados"
  cd "$MD" && rm -f res/* plano.txt && rmdir res && cd .. && rmdir troca-grade-mutantes
  exit 1
fi
# fase 2: executa em paralelo (o plano e refeito, pois mut conta de novo; o contador e o arquivo de plano sao zerados antes)
NPLAN=0; : > "$PLANO"; FASE=executa
lista
wait
NOK=0; NF=0
while read -r nome; do
  v=$(grep -c -e '^ok   mutante ' -e '^FALHA mutante ' "$MD/res/$nome.txt" 2>/dev/null); v=${v:-0}
  if [ ! -f "$MD/res/$nome.rc" ]; then no "mutante $nome (sem resultado: o worker terminou sem publicar o status)"; NF=$((NF+1)); continue; fi
  if [ "$v" != 1 ]; then no "mutante $nome (sem resultado: $v linha(s) de veredito)"; NF=$((NF+1)); continue; fi
  l=$(grep -e '^ok   mutante ' -e '^FALHA mutante ' "$MD/res/$nome.txt"); echo "$l"
  case "$l" in ok*) NOK=$((NOK+1));; *) no "(acima) $nome"; NF=$((NF+1));; esac
done < "$PLANO"
[ "$((NOK + NF))" = "$NPLAN" ] || no "contabilidade: $NOK + $NF resultados para $NPLAN mutantes planejados"
echo "mutantes: $NOK de $NPLAN acusados"
# limpeza: nomes literais, na pasta literal
cd "$MD" && rm -f res/* mut-* plano.txt && rmdir res && cd .. && rmdir troca-grade-mutantes
echo "test-troca-grade: $ko falha(s)"; [ "$ko" = 0 ] && [ "$NOK" = "$NPLAN" ]
