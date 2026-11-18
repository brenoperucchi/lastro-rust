#!/usr/bin/env bash
# Teste sem GPU da troca do padrao para A (LASTRO_RASCUNHO=fixo) e B (LASTRO_CACHE=paralelo, 3 fios). Roda de qualquer pasta.
# Confere os padroes no codigo e nos testes, que ref e o erro por valor invalido seguem, que os roteiros que medem ref fixam as chaves e que a troca nao
# mexe em mais nada (so os 2 arquivos de src e os 4 roteiros). Mutantes por sabotagem de COPIA (o original nunca e tocado) em pasta sob ~/.cache.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$AQUI/../.." || exit 2
BASE=388946a   # ultimo commit antes da troca (janela AB-JUNTAS SUCESSO)
ko=0
ok() { echo "ok   $1"; }
no() { echo "FALHA $1"; ko=$((ko+1)); }
RF=rust/moe-rt/src/rascunho_fixo.rs
CC=rust/moe-rt/src/cache_copia.rs
G4E=qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh
G6=qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh
G9=qual-runs/G9-INTEGRA-V2A-20261115/janela-g9.sh
G10=qual-runs/G10-PERFIL-V2A-20261116/janela-g10.sh

g_rf_padrao() { grep -A3 'pub fn chave_do_texto' "$1" | grep -q 'None => Ok(ChaveRascunho::Fixo)'; }
g_cc_padrao() { grep -A3 'pub fn chave_do_texto' "$1" | grep -q 'None => Ok(ChaveCache::Paralelo)'; }
g_rf_teste() { grep -q 'assert_eq!(chave_do_texto(None).unwrap(), ChaveRascunho::Fixo)' "$1" && grep -q 'assert_eq!(chave_do_texto(Some("ref")).unwrap(), ChaveRascunho::Ref)' "$1"; }
g_cc_teste() { grep -q 'assert_eq!(chave_do_texto(None).unwrap(), ChaveCache::Paralelo)' "$1" && grep -q 'assert_eq!(chave_do_texto(Some("ref")).unwrap(), ChaveCache::Ref)' "$1"; }
g_rf_chaves() { grep -A5 'pub fn le_chave' "$1" | grep -q '"ref" => Ok(ChaveRascunho::Ref)' && grep -A5 'pub fn le_chave' "$1" | grep -q '"fixo" => Ok(ChaveRascunho::Fixo)'; }
g_cc_chaves() { grep -A5 'pub fn le_chave' "$1" | grep -q '"ref" => Ok(ChaveCache::Ref)' && grep -A5 'pub fn le_chave' "$1" | grep -q '"paralelo" => Ok(ChaveCache::Paralelo)'; }
g_rf_invalido() { grep -q 'outro => Err(format!("LASTRO_RASCUNHO inválida' "$1"; }
g_cc_invalido() { grep -q 'outro => Err(format!("LASTRO_CACHE inválida' "$1"; }
g_fios() { grep -q 'pub const FIOS_PADRAO: usize = 3;' "$1"; }
g_nada_ref() { ! grep -q 'ausente = `ref`' "$1" && ! grep -q 'PADRÃO nesta unidade' "$1" && ! grep -q 'ou sem a variável\.$' "$1"; }
# roteiros que medem ref: -u das tres chaves e atribuicao =ref DEPOIS de todos os -u (g6/g9/g10); g4e: unset e depois export
g_env() {
  local l ult_u p1 p2
  l=$(sed -n "/lanca_lastro \"\$1\" env -u/,/--test-threads=1/p" "$1" | tr '\n' ' ')
  ult_u=$(echo "$l" | grep -ob -- ' -u ' | tail -1 | cut -d: -f1)
  p1=$(echo "$l" | grep -ob 'LASTRO_RASCUNHO=ref' | head -1 | cut -d: -f1); p2=$(echo "$l" | grep -ob 'LASTRO_CACHE=ref' | head -1 | cut -d: -f1)
  echo "$l" | grep -q -- '-u LASTRO_RASCUNHO ' && echo "$l" | grep -q -- '-u LASTRO_CACHE ' && echo "$l" | grep -q -- '-u LASTRO_CACHE_FIOS ' \
    && [ -n "$p1" ] && [ -n "$p2" ] && [ "$p1" -gt "${ult_u:-0}" ] && [ "$p2" -gt "${ult_u:-0}" ]
}
CI=rust/moe-rt/tests/cache_integra.rs
RI=rust/moe-rt/tests/rascunho_integra.rs
JB=qual-runs/B-CACHE-EXPERTS-20261117
# harness B fixa o rascunho em Ref por pedido (via funcao unica) e o teste puro da configuracao efetiva existe; harness A fixa a copia em Ref
g_ci() { grep -A4 '^fn fixa_chaves_base_b' "$1" | grep -q 'moe_rt::rascunho_fixo::define_chave(ChaveRascunho::Ref);' && grep -q '^    fixa_chaves_base_b();$' "$1" && grep -q 'fn configuracao_efetiva_do_harness_b_com_ambiente_limpo_tem_rascunho_ref_e_copia_alternavel' "$1" && grep -q 'assert_eq!(chave_rascunho().ok(), Some(ChaveRascunho::Ref));' "$1"; }
g_ci_env() { grep -q '"LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS"\]' "$1"; }  # a proibicao de override externo continua
g_ri() { grep -q 'moe_rt::cache_copia::define_chave(moe_rt::cache_copia::ChaveCache::Ref);' "$1" && grep -q 'a chave da cópia efetiva não é ref' "$1"; }
g_contagem_b() { grep -q 'exige "testes puros do cache_integra" 23 20 "" --test cache_integra' "$1"; }
g_g4e() { awk '/^unset .*LASTRO_RASCUNHO.*LASTRO_CACHE.*LASTRO_CACHE_FIOS/{u=NR} /^export LASTRO_RASCUNHO=ref/{a=NR} /^export LASTRO_CACHE=ref/{b=NR} END{exit !(u && a && b && a>u && b>u)}' "$1"; }

g_rf_padrao $RF && ok "rascunho: padrao fixo no codigo" || no "rascunho: padrao"
g_cc_padrao $CC && ok "cache: padrao paralelo no codigo" || no "cache: padrao"
g_rf_teste $RF && ok "rascunho: teste puro (ausente=fixo, ref=ref)" || no "rascunho: teste"
g_cc_teste $CC && ok "cache: teste puro (ausente=paralelo, ref=ref)" || no "cache: teste"
g_rf_chaves $RF && ok "rascunho: ref e fixo por texto exato" || no "rascunho: chaves"
g_cc_chaves $CC && ok "cache: ref e paralelo por texto exato" || no "cache: chaves"
g_rf_invalido $RF && ok "rascunho: valor invalido continua erro" || no "rascunho: invalido"
g_cc_invalido $CC && ok "cache: valor invalido continua erro" || no "cache: invalido"
g_fios $CC && ok "cache: fios padrao 3" || no "cache: fios"
g_nada_ref $RF && g_nada_ref $CC && ok "nenhum comentario diz que o padrao e ref" || no "resto de padrao ref"
g_g4e $G4E && ok "g4e: unset e depois export ref das duas chaves" || no "g4e"
for n in G6 G9 G10; do g_env "${!n}" && ok "$n: -u das 3 chaves e =ref depois do ultimo -u" || no "$n"; done
for f in $G4E $G6 $G9 $G10; do bash -n $f && ok "sintaxe $f" || no "sintaxe $f"; done
g_ci $CI && ok "harness B: rascunho fixado em ref por pedido + teste puro da configuracao efetiva" || no "harness B nao fixa o rascunho"
g_ci_env $CI && ok "harness B: continua recusando override de LASTRO_RASCUNHO/LASTRO_CACHE no ambiente" || no "harness B aceita override"
g_ri $RI && ok "harness A: copia fixada em ref e conferida por pedido" || no "harness A nao fixa a copia"
g_contagem_b $JB/compila-b.sh && ok "compila-b: cache_integra 23 anunciados, 20 passam" || no "compila-b contagem"
# o env real entrega ref ao filho com o pai fixo/paralelo, ref ou vazio
for pai in fixo ref ""; do
  r=$(LASTRO_RASCUNHO=$pai LASTRO_CACHE=$pai env -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS LASTRO_RASCUNHO=ref LASTRO_CACHE=ref env | grep -c '^LASTRO_RASCUNHO=ref$\|^LASTRO_CACHE=ref$')
  [ "$r" = 2 ] && ok "env pai '$pai' entrega ref" || no "env pai '$pai'"
done
# a troca nao mexe em mais nada: so estes caminhos mudam em relacao ao commit base (a pasta da troca e nova)
PERM="${PERM_EXTRA:-} $RF $CC $G4E $G6 $G9 $G10 $CI $RI $JB/compila-b.sh $JB/mutantes-b.sh $JB/test-janela-b.sh qual-runs/TROCA-AB-PADRAO-20261118/NOTA.md qual-runs/TROCA-AB-PADRAO-20261118/test-troca.sh"
lista_alheios() { { git diff --name-only $BASE; git ls-files --others --exclude-standard qual-runs/TROCA-AB-PADRAO-20261118; echo "${ALHEIO_SIMULADO:-}"; } | grep -v '^$' | grep -v -x -F "$(echo $PERM | tr ' ' '\n')" || true; }
EXTRA=$(lista_alheios)
[ -z "$EXTRA" ] && ok "git diff contra $BASE so toca os arquivos esperados" || no "arquivos alheios alterados: $EXTRA"
# nada fora de rust/moe-rt/src dos dois modulos: kernels, moe_gpu, atn_gpu etc. intocados
git diff --quiet $BASE -- rust/moe-rt/src/moe_gpu.rs rust/moe-rt/src/atn_gpu.rs rust/moe-rt/src/camada_gpu.rs rust/moe-rt/src/modelo_gpu.rs rust/moe-rt/src/cache_experts.rs rust/moe-rt/src/experts_grade.rs && ok "motor e kernels intocados" || no "motor/kernels alterados"
# dos testes de integracao so cache_integra.rs e rascunho_integra.rs mudam (ab_integra, g12, g13, g14 etc. iguais ao base)
[ "$(git diff --name-only $BASE -- rust/moe-rt/tests | sort | tr '\n' ' ')" = "rust/moe-rt/tests/cache_integra.rs rust/moe-rt/tests/rascunho_integra.rs " ] && ok "testes de integracao: so cache_integra e rascunho_integra mudam" || no "testes de integracao alheios alterados"
# um caminho alheio TEM de ser acusado (sem este mutante a guarda de escopo poderia nunca falhar)
r=$(ALHEIO_SIMULADO=rust/moe-rt/src/qualquer_alheio.rs lista_alheios); [ "$r" = "rust/moe-rt/src/qualquer_alheio.rs" ] && ok "mutante: caminho alheio e acusado pela guarda de escopo" || no "guarda de escopo nao acusa caminho alheio"
# so linhas esperadas mudam nos dois modulos (a troca de valor, comentarios e o teste)
for f in $RF $CC; do
  n=$(git diff -U0 $BASE -- $f | grep -c '^[+-][^+-]')
  [ "$n" -le 40 ] && ok "$f: diff pequeno ($n linhas)" || no "$f: diff grande ($n linhas)"
done

# mutantes por sabotagem de copia
MD=/home/brenoperucchi/.cache/troca-ab-mutantes
[ ! -e "$MD" ] || { echo "RECUSADO: $MD ja existe (remova a mao)"; exit 2; }
mkdir -p /home/brenoperucchi/.cache && mkdir "$MD" || exit 2
NM=0; NOK=0
mut() {  # $1 nome $2 guarda $3 original $4 antigo $5 novo [$6 ... args da guarda]
  NM=$((NM+1)); local c="$MD/mut-$1"
  python3 -I -c 'import sys; f,a,b,o=sys.argv[1:]; s=open(f).read(); assert a in s; open(o,"w").write(s.replace(a,b,1))' "$3" "$4" "$5" "$c" || { no "mutante $1 (alvo inexistente)"; return; }
  if "$2" "$c"; then no "mutante $1 NAO acusado"; else ok "mutante $1 acusado"; NOK=$((NOK+1)); fi
}
mut rf-padrao-volta-ref g_rf_padrao $RF 'None => Ok(ChaveRascunho::Fixo)' 'None => Ok(ChaveRascunho::Ref)'
mut cc-padrao-volta-ref g_cc_padrao $CC 'None => Ok(ChaveCache::Paralelo)' 'None => Ok(ChaveCache::Ref)'
mut rf-teste-espera-ref g_rf_teste $RF 'chave_do_texto(None).unwrap(), ChaveRascunho::Fixo)' 'chave_do_texto(None).unwrap(), ChaveRascunho::Ref)'
mut cc-teste-espera-ref g_cc_teste $CC 'chave_do_texto(None).unwrap(), ChaveCache::Paralelo)' 'chave_do_texto(None).unwrap(), ChaveCache::Ref)'
mut rf-ref-removido g_rf_chaves $RF '"ref" => Ok(ChaveRascunho::Ref)' '"ref" => Ok(ChaveRascunho::Fixo)'
mut cc-ref-removido g_cc_chaves $CC '"ref" => Ok(ChaveCache::Ref)' '"ref" => Ok(ChaveCache::Paralelo)'
mut rf-invalido-vira-fixo g_rf_invalido $RF 'outro => Err(format!("LASTRO_RASCUNHO inválida' 'outro => Ok(ChaveRascunho::Fixo) // inv'
mut cc-invalido-vira-paralelo g_cc_invalido $CC 'outro => Err(format!("LASTRO_CACHE inválida' 'outro => Ok(ChaveCache::Paralelo) // inv'
mut fios-mudam g_fios $CC 'FIOS_PADRAO: usize = 3;' 'FIOS_PADRAO: usize = 4;'
mut rf-comentario-padrao-ref g_nada_ref $RF 'ausente = `fixo` (o padrão)' 'ausente = `ref` (o padrão)'
mut g6-sem-rascunho g_env $G6 'LASTRO_RASCUNHO=ref ' ''
mut g9-sem-cache g_env $G9 'LASTRO_CACHE=ref ' ''
mut g10-sem-u g_env $G10 '-u LASTRO_CACHE_FIOS ' ''
mut ci-sem-fixar-rascunho g_ci $CI '    moe_rt::rascunho_fixo::define_chave(ChaveRascunho::Ref);' '    // sem'
mut ci-teste-removido g_ci $CI 'fn configuracao_efetiva_do_harness_b_com_ambiente_limpo' 'fn outro_nome_b'
mut ci-aceita-override g_ci_env $CI '"LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS"]' '"LASTRO_CACHE", "LASTRO_CACHE_FIOS"]'
mut ri-sem-fixar-cache g_ri $RI 'moe_rt::cache_copia::define_chave(moe_rt::cache_copia::ChaveCache::Ref);' '// sem'
mut compila-b-contagem-antiga g_contagem_b $JB/compila-b.sh 'cache_integra" 23 20 ""' 'cache_integra" 22 19 ""'
mut g4e-sem-export g_g4e $G4E 'export LASTRO_CACHE=ref' ': sem'
echo "mutantes: $NOK de $NM acusados"
cd "$MD" && rm -f mut-* && cd .. && rmdir troca-ab-mutantes
echo "test-troca-ab: $ko falha(s)"; [ "$ko" = 0 ] && [ "$NOK" = "$NM" ]
