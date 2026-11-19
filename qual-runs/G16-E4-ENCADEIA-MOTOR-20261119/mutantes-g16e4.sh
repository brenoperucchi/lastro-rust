#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU) da G16 etapa 4: cada sabotagem do Rust (encadeia.rs, moe_gpu.rs, modelo_gpu.rs, camada_gpu.rs, gdn_gpu.rs, atn_gpu.rs, q8_gpu.rs, gemv_despacho.rs: os 20 testes puros de encadeia::tests), de janela-g16e4.sh, lanca-g16e4.sh, compila-g16e4.sh e analisa-g16e4.py tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g16e4 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU. TMPDIR dos autotestes = <copia>/tmp (nunca /tmp).
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere. Os mutantes de Rust compilam e rodam os testes puros (so no Debian, com CARGO_TARGET_DIR proprio fora de /tmp).
# Oraculos estreitos: cada mutante espera o TEXTO da verificacao que prova a causa (a mensagem do ok/ko ou da asserção), nao so um codigo de saida. G16E4_MUT_SO e um glob do nome (sem '|').
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g16e4"
CT=${G16E4_MUT_CARGO_TARGET:-${HOME:?}/.cache/cargo-target/g16e4-mut}   # alvo do cargo dos mutantes de Rust (fora de /tmp)
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G16E4_MUT_JOBS:-4}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G16E4_MUT_SO_CONTROLE=texto|preparo|morte roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G16E4_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G16E4_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G16E4_MUT_FORCA_FALHA_SUB:-}" ] || return 3
  python3 -I - "$1" "$2" "$3" <<'PY' || return 3
import sys
f, a, b = sys.argv[1:]
try:
    s = open(f).read()
except OSError as e:
    print("alvo ilegivel:", f, e); sys.exit(3)
if a not in s:
    print("texto antigo nao encontrado em", f + ":", a[:60].replace("\n", " ")); sys.exit(3)
open(f, "w").write(s.replace(a, b, 1))
PY
}
FASE=confere   # fase 1: so confere que cada alvo de substituicao existe no arquivo congelado (nada e criado); fase 2: executa
NPLAN=0; ERROS_ALVO=0
roda_um() {  # $1 = nome, $2 = arquivo a sabotar (relativo a pasta da unidade), $3 antigo, $4 novo, $5 = comando que deve FALHAR com saida contendo $6; imprime UMA linha ok/FALHA; devolve 3 se o preparo da copia falhar
  local d="$M/$1"; mkdir -p "$d" || return 3
  ( cd "$RAIZ" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | tar -cf - -T - ) | tar -C "$d" -xf - || return 3
  sub "$d/qual-runs/$PASTA/$2" "$3" "$4" || return 3
  [ -z "${G16E4_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && export TMPDIR="$M/tmp" && timeout -k 10 "${G16E4_MUT_TETO:-1500}" bash -c "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
  case "$1" in ${G16E4_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. G16E4_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
  if [ "$FASE" = confere ]; then
    NPLAN=$((NPLAN+1)); echo "$1" >> "$PLANO_LISTA"
    python3 -I - "$AQUI/$2" "$3" <<'PY' || { echo "FALHA mutante $1 (preparo da copia falhou: alvo de substituicao inexistente em $2)"; ERROS_ALVO=$((ERROS_ALVO+1)); }
import sys
try:
    s = open(sys.argv[1]).read()
except OSError:
    sys.exit(3)
sys.exit(0 if sys.argv[2] in s else 3)
PY
    return 0
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  ( roda_um "$@" > "$M/res/$1.txt" 2>&1; rc=$?
    [ "$rc" = 0 ] || echo "FALHA mutante $1 (preparo da copia falhou, rc=$rc)" >> "$M/res/$1.txt"
    echo "$rc" > "$M/res/$1.rc" ) &
}
J="G16E4_SEM_COMPILACAO=1 ./test-janela-g16e4.sh"
A="python3 -I analisa-g16e4.py autoteste"
RS="cd ../../rust/moe-rt && CARGO_TARGET_DIR=$CT CARGO_BUILD_JOBS=6 CUDA_VISIBLE_DEVICES= cargo test --release --offline --lib encadeia::tests"   # testes puros do encadeia (22), so no Debian
lista() {
roda placa-sem-memoria janela-g16e4.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" 'FALHA placa mem'
roda placa-sem-capacidade janela-g16e4.sh 'RTX 5090, 12\.0, [0-9]+$' 'RTX 5090, [0-9.]+, [0-9]+$' "$J" 'FALHA placa cc'
roda vazia-sempre-vazia janela-g16e4.sh '[ -z "$(printf '"'"'%s'"'"' "$1" | tr -d '"'"'[:space:]'"'"')" ]' 'true' "$J" 'FALHA ocupada'
roda i6-sempre-verdadeiro janela-g16e4.sh 'i6_lastro() { grep -q "${2:-g16e4_integra}" "$1" 2>/dev/null; }' 'i6_lastro() { true; }' "$J" 'FALHA I6 lastro sem'
roda i6-ignora-o-nome janela-g16e4.sh 'grep -q "${2:-g16e4_integra}" "$1"' 'grep -q "g16e4_integra" "$1"' "$J" 'FALHA I6 seguranca com'
roda veredito-reprova-vira-sem-prova janela-g16e4.sh '  if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi
' '' "$J" 'FALHA veredito reprova'
roda veredito-ignora-rc janela-g16e4.sh '[ "$2" = 0 ] && grep -q '"'"'^VEREDITO: PASSA'"'"'' 'grep -q '"'"'^VEREDITO: PASSA'"'"'' "$J" 'FALHA veredito rc124'
roda veredito-sem-ignorado janela-g16e4.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'VRAM-VIOLACAO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito ignorado com PASSA'
roda veredito-sem-violacao janela-g16e4.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'IGNORADO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito violacao'
roda limpa-sem-home janela-g16e4.sh '-e '"'"'s#/home/[^/ ]+#/<home>#g'"'"' ' '' "$J" 'FALHA limpa'
roda limpa-sem-uuid janela-g16e4.sh '-e '"'"'s/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g'"'"' ' '' "$J" 'FALHA limpa'
roda teto-sem-maximo janela-g16e4.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" 'FALHA teto'
roda binario-nao-unico janela-g16e4.sh '  [ "$n" = 1 ] || return 1
  printf' '  true
  printf' "$J" 'FALHA acha_binario 2'
roda binario-nao-executavel janela-g16e4.sh '[ -f "$f" ] && [ -x "$f" ] || continue' '[ -f "$f" ] || continue' "$J" 'FALHA acha_binario nx'
roda binario-aceita-extensao janela-g16e4.sh '    case ${f##*/} in *.*) continue;; esac
' '' "$J" 'FALHA acha_binario 1'
roda tabelas-aceita-so-cabecalho janela-g16e4.sh '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 2 ] || return 1' '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 1 ] || return 1' "$J" 'FALHA tabelas_ok so cabecalho'
roda tabelas-sem-controle-ref janela-g16e4.sh '-v k="ops_ref_$o"' '-v k="ops_xx_$o"' "$J" 'FALHA tabelas_ok 21'
roda tabelas-sem-modelo-de-esperas janela-g16e4.sh ' encadeia_esperas_ref_modelo:1447 encadeia_esperas_on_modelo:363' '' "$J" 'FALHA janela-g16e4: tabelas_ok sem o controle'
roda tabelas-modelo-de-esperas-errado janela-g16e4.sh 'encadeia_esperas_on_modelo:363' 'encadeia_esperas_on_modelo:364' "$J" 'FALHA tabelas_ok 21'
roda pedidos-esperados-errado janela-g16e4.sh 'npedidos=21' 'npedidos=22' "$J" 'FALHA janela falsa a'
roda dump-no-lugar-errado janela-g16e4.sh 'DUMP_SHA="$RAIZ/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"' 'DUMP_SHA="$AQUI/DUMP-AB.sha256"' "$J" 'FALHA janela falsa a'
roda dump-nao-confere-nao-recusa janela-g16e4.sh '2>&1 || recusa "os dumps do G-1' '2>&1 || true "os dumps do G-1' "$J" 'FALHA janela dump adulterado'
roda ambiente-herda-encadeia janela-g16e4.sh '-u LASTRO_ENCADEIA ' '' "$J" 'FALHA janela-g16e4 nao remove LASTRO_ENCADEIA'
roda estado-sempre-valida janela-g16e4.sh '[ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' 'est=VALIDA' "$J" 'FALHA validade'
roda estado-valida-sem-seguranca janela-g16e4.sh ' && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' ' && est=VALIDA' "$J" 'FALHA validade (valida-sem-seguranca)'
roda validade-sem-campo-seguranca janela-g16e4.sh '; echo "seguranca=${SEG_FINAL:-ausente}"' '' "$J" 'FALHA validade do produtor real ilegivel'
roda seguranca-etapa-removida janela-g16e4.sh 'estagio_seguranca
[ "$SEG_FINAL" = OK ] && estagio_integra' 'SEG_FINAL=OK
estagio_integra' "$J" 'FALHA janela falsa a: seguranca'
roda seguranca-medidas-rodam-apos-falha janela-g16e4.sh '[ "$SEG_FINAL" = OK ] && estagio_integra' 'estagio_integra' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-nao-rc3 janela-g16e4.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then VEREDITO_FINAL="SEM PROVA";' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-sem-sem-prova janela-g16e4.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then RC=3;' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-veredito-aceita-zero janela-g16e4.sh 'grep -qx "running $n tests" "$1" && ' '' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-ignora-rc janela-g16e4.sh 'if [ "$2" = 0 ] && grep -qx "running $n tests"' 'if grep -qx "running $n tests"' "$J" 'FALHA seguranca rc'
roda seguranca-veredito-aceita-ignorado janela-g16e4.sh '; 0 ignored; 0 measured; $4 filtered out" "$1" && !' '; [0-9]* ignored; 0 measured; $4 filtered out" "$1" && !' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-aceita-texto-ignorado janela-g16e4.sh ''"'"'IGNORADO|SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' ''"'"'SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' "$J" 'FALHA seguranca IGNORADO texto'
roda seguranca-veredito-n-nao-numerico janela-g16e4.sh '[[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo FALHA; return; }' '' "$J" 'FALHA seguranca esperado 0'
roda seguranca-n-errado janela-g16e4.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=3; TETO_SEG=300' "$J" 'FALHA janela-g16e4: N_SEG/TETO_SEG'
roda seguranca-teto-maior janela-g16e4.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=4; TETO_SEG=840' "$J" 'FALHA janela-g16e4: N_SEG/TETO_SEG'
roda seguranca-lista-nao-confere janela-g16e4.sh '[ "$N_LISTA_SEG" = "$N_SEG" ] || recusa' 'true || recusa' "$J" 'FALHA janela slista'
roda seguranca-i6-nao-invalida janela-g16e4.sh 'NAO apareceu na lista da placa"; v=FALHA; fi
  registra "G16E4 seguranca veredito' 'NAO apareceu na lista da placa"; fi
  registra "G16E4 seguranca veredito' "$J" 'FALHA janela falsa (si6)'
roda seguranca-sem-checar-filtrados janela-g16e4.sh '; 0 measured; $4 filtered out" "$1"' '; 0 measured; [0-9]* filtered out" "$1"' "$J" 'FALHA seguranca filtrados'
roda seguranca-lista-sem-filtro janela-g16e4.sh 'N_LISTA_SEG=$(lista_seguranca "$BINS" "$FILTRO_SEG")' 'N_LISTA_SEG=$(lista_seguranca "$BINS" "")' "$J" 'FALHA janela falsa a'
roda seguranca-funcao-ignora-filtro janela-g16e4.sh '  "$1" $2 --ignored --list 2>/dev/null' '  "$1" --ignored --list 2>/dev/null' "$J" 'FALHA janela falsa a'
roda seguranca-exec-sem-filtro janela-g16e4.sh '"$BINS" "~$FILTRO_SEG" "$BRUTO/seguranca"' '"$BINS" "-" "$BRUTO/seguranca"' "$J" 'FALHA janela falsa a'
roda seguranca-exec-filtro-exato janela-g16e4.sh 'case "$3" in "~"?*) filtro=("${3#\~}");; esac' 'case "$3" in "~"?*) filtro=("${3#\~}" --exact);; esac' "$J" 'FALHA janela falsa a'
roda seguranca-sem-binario-no-marcador janela-g16e4.sh 'echo "$BIN_SHA"; echo "$BINS_SHA"; })" = "$(cat' 'echo "$BIN_SHA"; })" = "$(cat' "$J" 'FALHA janela falsa a'
roda seguranca-rc-nao-lido janela-g16e4.sh '  v=$(veredito_seguranca "$out" "$rc" "$N_SEG" "$N_FILT_SEG")' '  v=$(veredito_seguranca "$out" 0 "$N_SEG" "$N_FILT_SEG")' "$J" 'FALHA janela falsa (srcruim)'
roda validade-cabecalho-do-ab janela-g16e4.sh 'echo "G16E4-VALIDADE v1"' 'echo "AB-VALIDADE v1"' "$J" 'FALHA validade do produtor real ilegivel'
roda validade-sem-hash-do-resumo janela-g16e4.sh '[ -f "$SAIDA/g16e4.resumo.tsv" ] && echo "resumo_sha256=$(sha256sum "$SAIDA/g16e4.resumo.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade'
roda fim-interrompida-nao-registra janela-g16e4.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" 'FALHA saneamento (fim-interrompida)'
roda saneamento-sem-rc janela-g16e4.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" 'FALHA saneamento (sane-rc0)'
roda cleanup-sem-rc janela-g16e4.sh '(pids:$PENDENTES)"; [ "$rc" -ne 0 ] || rc=4; }' '(pids:$PENDENTES)"; }' "$J" 'FALHA falha de cleanup (exit-rc0)'
roda marcador-nao-confere janela-g16e4.sh '= "$(cat "$SAIDA/.preflight-ok")" ] || recusa' '!= "" ] || recusa' "$J" 'FALHA janela marcador binario'
roda log-preexistente-nao-recusa janela-g16e4.sh '  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe' '  true || { echo "RECUSADO: o log ja existe' "$J" 'FALHA janela pre-existente'
roda congelado-nao-confere janela-g16e4.sh '>> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere' '>> "$LOG" 2>&1 || true "CONGELADO.sha256 nao confere' "$J" 'FALHA janela congelado'
roda i6-nao-invalida janela-g16e4.sh '[ "$v" != VALIDO ] || v="SEM PROVA"; fi' 'true; fi' "$J" 'FALHA janela falsa c'
roda tabelas-nao-conferidas janela-g16e4.sh 'if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos"; then' 'if false; then' "$J" 'FALHA janela falsa g'
roda estagio-falho-nao-rc3 janela-g16e4.sh '  [ "$v" = VALIDO ] || RC=3' '  true' "$J" 'FALHA janela falsa b'
roda nao-mata-descendente janela-g16e4.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" 'FALHA descendente que sobra'
roda compila-contagem-errada compila-g16e4.sh '(chave, pre-requisitos, esperas, Pendencia)" 22 22' '(chave, pre-requisitos, esperas, Pendencia)" 21 22' "$J" 'FALHA compila-g16e4: etapas'
roda compila-sem-binario-unico-do-encadeia-gpu compila-g16e4.sh 'for alvo in g16e4_integra encadeia_gpu; do' 'for alvo in g16e4_integra; do' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda compila-sem-puros-do-g16e4 compila-g16e4.sh 'exige "testes puros do g16e4_integra" 20 17 "" --test g16e4_integra
' '' "$J" 'FALHA compila-g16e4: etapas'
roda compila-sem-puros-do-encadeia-gpu compila-g16e4.sh 'exige "testes puros do encadeia_gpu" 16 10 "" --test encadeia_gpu
' '' "$J" 'FALHA compila-g16e4: etapas'
roda compila-sem-cubin-denso compila-g16e4.sh '"cubin ok: 9 " --test microbench_g8' '"cubin ok: 8 " --test microbench_g8' "$J" 'FALHA compila-g16e4: etapas'
roda compila-sem-tileiras compila-g16e4.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" 'FALHA compila-b sem LASTRO_EXIGE_TILEIRAS'
roda compila-aceita-zero-testes compila-g16e4.sh '"^test result: ok\. $np passed; 0 failed"' '"^test result: ok\. "' "$J" 'FALHA exige: zero passando'
roda compila-sem-checar-contagem compila-g16e4.sh 'printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && ' '' "$J" 'FALHA exige: contagem do running'
roda compila-sem-linha-extra compila-g16e4.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" 'FALHA exige: sem cubin ok'
roda compila-sem-binario-unico compila-g16e4.sh '  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario' '  true || { echo "FALHA: esperado exatamente um binario' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda lanca-lista-sem-um-caminho lanca-g16e4.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g16e4.sh)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-as-fontes lanca-g16e4.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-o-teste lanca-g16e4.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v g16e4_integra.rs)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-sem-o-proprio-manifesto lanca-g16e4.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-extrai-sem-substituir lanca-g16e4.sh '-xmf -' '-xmkf -' "$J" 'FALHA lanca: extracao remota'
roda lanca-teto-do-envelope lanca-g16e4.sh '--dry-run --teto 900' '--dry-run --teto 780' "$J" 'FALHA lanca dry-run'
roda lanca-caminho-absoluto lanca-g16e4.sh 'case "${!v}" in /*|*..*' 'case "${!v}" in *..*' "$J" 'FALHA lanca caminho'
roda analisador-ganho-min analisa-g16e4.py 'GANHO_MIN = 1.15 ' 'GANHO_MIN = 1.10 ' "$A" 'assert const == lit and txt in crit, (cons'
roda analisador-piso-prompt analisa-g16e4.py 'PISO_PROMPT = 1.05 ' 'PISO_PROMPT = 1.00 ' "$A" 'assert const == lit and txt in crit, (cons'
roda analisador-prefill-min analisa-g16e4.py 'PREFILL_MIN = 0.95 ' 'PREFILL_MIN = 0.90 ' "$A" 'assert const == lit and txt in crit, (cons'
roda analisador-disp analisa-g16e4.py 'DISP = 0.05 ' 'DISP = 0.06 ' "$A" 'assert const == lit and txt in crit, (cons'
roda analisador-teto-vram analisa-g16e4.py 'TETO_NOMINAL = 12 * 1024 ** 3 ' 'TETO_NOMINAL = 13 * 1024 ** 3 ' "$A" 'assert CRUZ_L2 == 2.0e-6 and CRUZ_ABS == 2'
roda analisador-cruz-abs analisa-g16e4.py 'CRUZ_ABS = 2.8371810914e-05' 'CRUZ_ABS = 2.9e-05' "$A" 'assert rust_e(CRUZ_ABS) == "2.8371810914e-'
roda analisador-esperas-on-modelo analisa-g16e4.py 'ESPERAS_REF_MODELO, ESPERAS_ON_MODELO = 1447, 363' 'ESPERAS_REF_MODELO, ESPERAS_ON_MODELO = 1447, 364' "$A" 'assert const == lit and txt in crit, (cons'
roda analisador-ops-tokens analisa-g16e4.py 'OPS_TOKENS = 16
' 'OPS_TOKENS = 15
' "$A" 'assert const == lit and txt in crit, (cons'
roda analisador-fios analisa-g16e4.py 'FIOS = 3
' 'FIOS = 4
' "$A" 'assert const == lit and txt in crit, (cons'
roda analisador-roteiro-p3 analisa-g16e4.py 'SEQ_P3 = [("ref", 1), ("encadeia", 0), ("ref", 0)]' 'SEQ_P3 = [("ref", 1), ("ref", 0), ("encadeia", 0)]' "$A" 'assert len(ROTEIRO) == 21 and ROTEIRO\[0\] ='
roda analisador-ganho-so-p2 analisa-g16e4.py 'GANHO_PROMPTS = ("p2", "p4")' 'GANHO_PROMPTS = ("p2",)' "$A" 'r = cl(ms=dec_enc(1.1499)); assert r.start'
roda analisador-razao-decode-invertida analisa-g16e4.py 'dprompt = {c: med[(c, "ref")] / med[(c, "encadeia")] for c in PEQUENOS}' 'dprompt = {c: med[(c, "encadeia")] / med[(c, "ref")] for c in PEQUENOS}' "$A" 'assert ok.startswith("SUCESSO"), ok'
roda analisador-razao-prefill-invertida analisa-g16e4.py 'pp, p3r = prp["ref"] / prp["encadeia"], p3["ref"] / p3["encadeia"]' 'pp, p3r = prp["encadeia"] / prp["ref"], p3["encadeia"] / p3["ref"]' "$A" 'assert ok.startswith("SUCESSO"), ok'
roda analisador-prefill-sem-p3 analisa-g16e4.py '(("p2+p4", pp), ("p3", p3r))' '(("p2+p4", pp),)' "$A" 'r = cl(pre=pre_enc(0.9499, ("p3",))); asse'
roda analisador-piso-frouxo analisa-g16e4.py 'if dprompt[c] < PISO_PROMPT]' 'if dprompt[c] < 0.5]' "$A" 'r = cl(ms={\*\*dec_enc(1.30), \*\*dec_enc(1.04'
roda analisador-nao-confirma-ignorado analisa-g16e4.py '    if abaixo:
' '    if False:
' "$A" 'r = cl(ms=dec_enc(1.1499)); assert r.start'
roda analisador-disp-ignorada analisa-g16e4.py 'if abs(ms[0] - ms[1]) / media > DISP:' 'if False:' "$A" 'r = cl(ms={a: m0 \* 0.97, b: m0 \* 1.03}); a'
roda analisador-disp-prefill-com-p1 analisa-g16e4.py '("prefill", "prefill_resto_s", pre, caso in PREFILL_PEQ)' '("prefill", "prefill_resto_s", pre, True)' "$A" 'assert cl(pre={pid("p1", "encadeia", 0): 0'
roda analisador-corretude-hash-ignorado analisa-g16e4.py 'if d["logits_hash"] != ref_hash:' 'if False:' "$A" 'r = cl(hashes={i: "ffffffffffffffff"}); as'
roda analisador-corretude-ids-ignorados analisa-g16e4.py 'if ids != ref_ids:' 'if False:' "$A" 'r = cl(idsd={i: {9: 999}}) if caso != "p3"'
roda analisador-corretude-falhas-ignoradas analisa-g16e4.py 'if num(d["falhas"]) != 0:' 'if False:' "$A" 'assert cl(falhas={i: 1}).startswith("REPRO'
roda analisador-corretude-campo-bit-a-bit analisa-g16e4.py 'if d["igual_ref_bit_a_bit"] != (' 'if False and d["igual_ref_bit_a_bit"] != (' "$A" 'assert decide(r2, p2x)\[0\].startswith("REPR'
roda analisador-vram-sem-teto analisa-g16e4.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" 'assert cl(pico=TETO_NOMINAL + 1).startswit'
roda analisador-vram-teto-exclusivo analisa-g16e4.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if float(geral["vram_pico_processo"]) >= TETO_NOMINAL:' "$A" 'assert cl(pico=TETO_NOMINAL).startswith("S'
roda analisador-contagens-ref-primeiro analisa-g16e4.py 'instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]' 'instavel = []' "$A" 'assert decide(r_, p_)\[0\].startswith("NAO D'
roda analisador-contagens-iguais-ignoradas analisa-g16e4.py 'if outro and outro != refs[k]:' 'if False:' "$A" 'assert decide(r_, p_)\[0\].startswith("REPRO'
roda analisador-caminho-sem-rascunho analisa-g16e4.py 'if (rf, rx) != (0, esp):' 'if False:' "$A" 'assert r.startswith("SEM PROVA (caminho") '
roda analisador-caminho-sem-divididos analisa-g16e4.py 'if inteiro(d["copia_divididos"]) != copias:' 'if False:' "$A" 'assert decide(r_, p_)\[0\].startswith("SEM P'
roda analisador-caminho-sem-passos-encadeia analisa-g16e4.py 'if (er, eo) != ((passos, 0) if via == "ref" else (0, passos)):' 'if False:' "$A" 'assert r.startswith("SEM PROVA (caminho") '
roda analisador-caminho-sem-passos-esperados analisa-g16e4.py 'if inteiro(d["encadeia_passos_esperados"]) != passos:' 'if False:' "$A" 'assert r.startswith("SEM PROVA (caminho") '
roda analisador-caminho-passos-sem-cauda-dupla analisa-g16e4.py 'passos = (n + TOKENS[caso]) * CAMADAS + (2 if TOKENS[caso] > 1 else 1) + n' 'passos = (n + TOKENS[caso]) * CAMADAS + 1 + n' "$A" 'assert ok.startswith("SUCESSO"), ok'
roda analisador-caminho-sem-chamadas-esperadas analisa-g16e4.py 'if inteiro(d["chamadas_esperadas"]) != esp:' 'if False:' "$A" 'assert r.startswith("SEM PROVA (caminho") '
roda analisador-controle-ref-com-aloca analisa-g16e4.py 'if o["aloca"] != 0:' 'if False:' "$A" 'assert cl(ops={"aloca": 1}).startswith("SE'
roda analisador-estrutura-sem-fios analisa-g16e4.py 'if inteiro(geral.get("fios")) != FIOS:' 'if False:' "$A" 'assert cl(fios=2).startswith("SEM PROVA") '
roda analisador-estrutura-sem-modelo-esperas analisa-g16e4.py 'if (inteiro(geral.get("encadeia_esperas_ref_modelo")), inteiro(geral.get("encadeia_esperas_on_modelo"))) != (ESPERAS_REF_MODELO, ESPERAS_ON_MODELO):' 'if False:' "$A" 'assert cl(ger={"encadeia_esperas_on_modelo'
roda analisador-estrutura-sem-chaves analisa-g16e4.py '        if geral.get(k) != v:
            return f"{k} do teste diferente de {v}"' '        if False:
            return f"{k} do teste diferente de {v}"' "$A" 'assert cl(chaves={kk: ("outra" if kk == k '
roda analisador-estrutura-sem-limites analisa-g16e4.py '        if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' '        if v is None:' "$A" 'assert cl(lims=l).startswith("SEM PROVA"),'
roda analisador-nao-decide-ignorado analisa-g16e4.py '    if nao_decide:' '    if False:' "$A" 'assert decide(r_, p_)\[0\].startswith("NAO D'
roda analisador-referencia-nao-reprodutivel analisa-g16e4.py '        if len(refs) != 1:' '        if False:' "$A" 'assert cl(hashes={pid("p2", "ref", 0): "00'
roda analisador-bandeiras-ref analisa-g16e4.py 'if geral.get("ref_ids_iguais") != "true" or geral.get("ref_hashes_iguais") != "true":
        return "NAO DECIDE' 'if False:
        return "NAO DECIDE' "$A" 'assert cl(ref_ids="false").startswith("NAO'
roda analisador-validade-sem-hash analisa-g16e4.py 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' 'if False:' "$A" 'assert decide_com_validade(r_, p_, t, "a",'
roda analisador-validade-contraditoria analisa-g16e4.py 'if v["rc"] != "0" or v["veredito"] != "VALIDO" or v["seguranca"] != "OK":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, t, "a",'
roda analisador-validade-sem-rodape analisa-g16e4.py ' or ls[-1] != "FIM-VALIDADE"' '' "$A" 'assert decide_com_validade(r_, p_, val().r'
roda analisador-validade-cabecalho analisa-g16e4.py 'VALIDADE_CAB = "G16E4-VALIDADE v1"' 'VALIDADE_CAB = "AB-VALIDADE v1"' "$A" 'assert VALIDADE_CAB == "G16E4-VALIDADE v1"'
roda analisador-validade-reprova-ignorada analisa-g16e4.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, val(est'
roda analisador-envoltorio-fraco analisa-g16e4.py 'return decide_interno(resumo, passos)
    except Exception as e:' 'return decide_interno(resumo, passos)
    except ZeroDivisionError as e:' "$A" 'TypeError'
roda analisador-envoltorio-validade-fraco analisa-g16e4.py 'return decide_com_validade_interno(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura)
    except Exception as e:' 'return decide_com_validade_interno(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura)
    except ZeroDivisionError as e:' "$A" 'ls = \[l.strip() for l in texto.splitlines('
roda analisador-cli-sem-envoltorio analisa-g16e4.py '        return executa_interno(pref)
    except Exception as e:' '        return executa_interno(pref)
    except ZeroDivisionError as e:' "$A" 'TypeError'
roda analisador-validade-sem-clausula-seguranca analisa-g16e4.py 'or v["veredito"] != "VALIDO" or v["seguranca"] != "OK":' 'or v["veredito"] != "VALIDO":' "$A" 'assert decide_com_validade(r_, p_, t, "a",'
roda analisador-sem-bloqueio-de-seguranca-falha analisa-g16e4.py '    if v["seguranca"] != "OK":
        return f"SEM PROVA (etapa de seguranca' '    if False:
        return f"SEM PROVA (etapa de seguranca' "$A" 'assert decide_com_validade(r_, p_, val(est'
roda analisador-campos-sem-seguranca analisa-g16e4.py '"veredito", "seguranca", "resumo_sha256", "passos_sha256")
' '"veredito", "resumo_sha256", "passos_sha256")
' "$A" 'assert VALIDADE_CAB == "G16E4-VALIDADE v1"'
roda rust-lanc-ref-async ../../rust/moe-rt/src/encadeia.rs '            ChaveEncadeia::Ref => Lanc::Sync,
            ChaveEncadeia::On => Lanc::Async,' '            ChaveEncadeia::Ref => Lanc::Async,
            ChaveEncadeia::On => Lanc::Sync,' "$RS" 'encadeia::tests::a_chave_vira_lanc_ref_sync_on_async ... FAILED'
roda rust-chave-padrao-on ../../rust/moe-rt/src/encadeia.rs '        None => Ok(ChaveEncadeia::Ref),' '        None => Ok(ChaveEncadeia::On),' "$RS" 'encadeia::tests::chave_ausente_e_ref_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro ... FAILED'
roda rust-chave-invalida-aceita ../../rust/moe-rt/src/encadeia.rs '        outro => Err(format!("LASTRO_ENCADEIA inválida '"'"'{outro}'"'"' (use ref ou on)")),' '        _ => Ok(ChaveEncadeia::Ref),' "$RS" 'encadeia::tests::chave_ausente_e_ref_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro ... FAILED'
roda rust-chave-aceita-maiuscula ../../rust/moe-rt/src/encadeia.rs '        "on" => Ok(ChaveEncadeia::On),' '        "on" | "ON" => Ok(ChaveEncadeia::On),' "$RS" 'encadeia::tests::chave_ausente_e_ref_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro ... FAILED'
roda rust-resolve-sem-compare-exchange ../../rust/moe-rt/src/encadeia.rs '    let vigente = match cell.compare_exchange(E_NAO_DEF, novo, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => novo,
        Err(outro) => outro,
    };' '    cell.store(novo, Ordering::SeqCst);
    let vigente = novo;' "$RS" 'encadeia::tests::resolve_publica_uma_vez_e_o_ambiente_so_vale_na_primeira_leitura ... FAILED'
roda rust-prereq-sem-rascunho ../../rust/moe-rt/src/encadeia.rs '    if !p.rascunho_fixo {' '    if false {' "$RS" 'encadeia::tests::prereq_on_sem_cada_requisito_e_erro_com_a_causa_na_mensagem ... FAILED'
roda rust-prereq-sem-grade ../../rust/moe-rt/src/encadeia.rs '    if !p.experts_grade {' '    if false {' "$RS" 'encadeia::tests::prereq_on_sem_cada_requisito_e_erro_com_a_causa_na_mensagem ... FAILED'
roda rust-prereq-sem-perfil ../../rust/moe-rt/src/encadeia.rs '    if !p.perfil_desligado {' '    if false {' "$RS" 'encadeia::tests::prereq_on_sem_cada_requisito_e_erro_com_a_causa_na_mensagem ... FAILED'
roda rust-ref-consulta-prereq ../../rust/moe-rt/src/encadeia.rs '            PASSOS_REF.fetch_add(1, Ordering::SeqCst);
            Ok(Lanc::Sync)' '            confere_prereq(prereq()?)?;
            PASSOS_REF.fetch_add(1, Ordering::SeqCst);
            Ok(Lanc::Sync)' "$RS" 'encadeia::tests::lanc_ref_nao_consulta_prerequisito_e_on_consulta_e_confere ... FAILED'
roda rust-on-sem-prereq ../../rust/moe-rt/src/encadeia.rs '        ChaveEncadeia::On => {
            confere_prereq(prereq()?)?;' '        ChaveEncadeia::On => {
            let _ = prereq;' "$RS" 'encadeia::tests::lanc_ref_nao_consulta_prerequisito_e_on_consulta_e_confere ... FAILED'
roda rust-on-sem-contador ../../rust/moe-rt/src/encadeia.rs '            PASSOS_ON.fetch_add(1, Ordering::SeqCst);' '' "$RS" 'encadeia::tests::contadores_contam_passos_por_chave_e_erro_de_prereq_nao_conta ... FAILED'
roda rust-ref-sem-contador ../../rust/moe-rt/src/encadeia.rs '            PASSOS_REF.fetch_add(1, Ordering::SeqCst);' '' "$RS" 'encadeia::tests::contadores_contam_passos_por_chave_e_erro_de_prereq_nao_conta ... FAILED'
roda rust-pendencia-drop-sem-espera ../../rust/moe-rt/src/encadeia.rs '        if self.pendente {
            self.espera.espera();' '        if false {
            self.espera.espera();' "$RS" 'encadeia::tests::drop_com_lancamento_pendente_espera_a_stream_e_sem_pendencia_nao_espera ... FAILED'
roda rust-pendencia-esperou-nao-limpa ../../rust/moe-rt/src/encadeia.rs '    pub fn esperou(&mut self) {
        self.pendente = false;' '    pub fn esperou(&mut self) {
        self.pendente = self.pendente;' "$RS" 'encadeia::tests::drop_com_lancamento_pendente_espera_a_stream_e_sem_pendencia_nao_espera ... FAILED'
roda rust-pendencia-lancou-nao-marca ../../rust/moe-rt/src/encadeia.rs '    pub fn lancou(&mut self) {
        self.pendente = true;' '    pub fn lancou(&mut self) {
        self.pendente = self.pendente;' "$RS" 'encadeia::tests::drop_com_lancamento_pendente_espera_a_stream_e_sem_pendencia_nao_espera ... FAILED'
roda rust-esperas-on-gdn ../../rust/moe-rt/src/encadeia.rs 'pub const ESPERAS_ON_GDN: u64 = 4;' 'pub const ESPERAS_ON_GDN: u64 = 5;' "$RS" 'encadeia::tests::modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento ... FAILED'
roda rust-esperas-on-atn ../../rust/moe-rt/src/encadeia.rs 'pub const ESPERAS_ON_ATN: u64 = 24;' 'pub const ESPERAS_ON_ATN: u64 = 25;' "$RS" 'encadeia::tests::modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento ... FAILED'
roda rust-esperas-on-fixas ../../rust/moe-rt/src/encadeia.rs 'pub const ESPERAS_ON_FIXAS: u64 = 3;' 'pub const ESPERAS_ON_FIXAS: u64 = 4;' "$RS" 'encadeia::tests::modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento ... FAILED'
roda rust-esperas-ref-gdn ../../rust/moe-rt/src/encadeia.rs 'pub const ESPERAS_REF_GDN: u64 = 32;' 'pub const ESPERAS_REF_GDN: u64 = 31;' "$RS" 'encadeia::tests::modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento ... FAILED'
roda rust-esperas-ref-atn ../../rust/moe-rt/src/encadeia.rs 'pub const ESPERAS_REF_ATN: u64 = 48;' 'pub const ESPERAS_REF_ATN: u64 = 47;' "$RS" 'encadeia::tests::modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento ... FAILED'
roda rust-esperas-ref-fixas ../../rust/moe-rt/src/encadeia.rs 'pub const ESPERAS_REF_FIXAS: u64 = 7;' 'pub const ESPERAS_REF_FIXAS: u64 = 8;' "$RS" 'encadeia::tests::modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento ... FAILED'
roda rust-esperas-on-conta-gdn-em-todas ../../rust/moe-rt/src/encadeia.rs 'ESPERAS_ON_GDN * g + ESPERAS_ON_ATN * f.atencao + ESPERAS_ON_FIXAS' 'ESPERAS_ON_GDN * f.camadas + ESPERAS_ON_ATN * f.atencao + ESPERAS_ON_FIXAS' "$RS" 'encadeia::tests::modelo_de_esperas_ref_bate_com_a_contagem_do_perfil_e_on_corta_74_por_cento ... FAILED'
roda rust-lanca-sync-so-enfileira ../../rust/moe-rt/src/encadeia.rs '        Lanc::Sync => op.sync_op(s, o),' '        Lanc::Sync => unsafe { op.async_on(s) },' "$RS" 'encadeia::tests::lanca_e_sincroniza_se_sync_mapeiam_sync_para_esperar_e_async_para_so_enfileirar ... FAILED'
roda rust-lanca-async-espera ../../rust/moe-rt/src/encadeia.rs '        Lanc::Async => unsafe { op.async_on(s) },' '        Lanc::Async => op.sync_op(s, o),' "$RS" 'encadeia::tests::lanca_e_sincroniza_se_sync_mapeiam_sync_para_esperar_e_async_para_so_enfileirar ... FAILED'
roda rust-sincroniza-async-espera ../../rust/moe-rt/src/encadeia.rs '        Lanc::Async => Ok(()),' '        Lanc::Async => unsafe { crate::perfil_g6::sincroniza(s) },' "$RS" 'encadeia::tests::lanca_e_sincroniza_se_sync_mapeiam_sync_para_esperar_e_async_para_so_enfileirar ... FAILED'
roda rust-sincroniza-sync-nao-espera ../../rust/moe-rt/src/encadeia.rs '        Lanc::Sync => unsafe { crate::perfil_g6::sincroniza(s) },' '        Lanc::Sync => Ok(()),' "$RS" 'encadeia::tests::lanca_e_sincroniza_se_sync_mapeiam_sync_para_esperar_e_async_para_so_enfileirar ... FAILED'
roda rust-moe-pendencia-nao-marcada ../../rust/moe-rt/src/moe_gpu.rs '            let mut pend = Pendencia::nova(EsperaStream(s));
            pend.lancou();
            let r = self.segmento_experts(' '            let mut pend = Pendencia::nova(EsperaStream(s));
            let r = self.segmento_experts(' "$RS" 'encadeia::tests::bloco_encadeado_roda_dentro_do_lote_com_a_pendencia_antes_do_primeiro_lancamento_e_espera_no_erro ... FAILED'
roda rust-moe-fecha-segmento-removido ../../rust/moe-rt/src/moe_gpu.rs '            crate::encadeia::fecha_segmento(r, &mut pend)' '            r' "$RS" 'encadeia::tests::bloco_encadeado_roda_dentro_do_lote_com_a_pendencia_antes_do_primeiro_lancamento_e_espera_no_erro ... FAILED'
roda rust-moe-erro-so-desarma-a-pendencia ../../rust/moe-rt/src/moe_gpu.rs '            crate::encadeia::fecha_segmento(r, &mut pend)' '            { pend.esperou(); r }' "$RS" 'encadeia::tests::bloco_encadeado_roda_dentro_do_lote_com_a_pendencia_antes_do_primeiro_lancamento_e_espera_no_erro ... FAILED'
roda rust-moe-injecao-removida ../../rust/moe-rt/src/moe_gpu.rs 'FALHA_SEGMENTO.load(Ordering::SeqCst) && FALHA_SEGMENTO.swap(false, Ordering::SeqCst)' 'false' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-moe-injecao-sem-registrar-pendencia ../../rust/moe-rt/src/moe_gpu.rs '            INJECAO_PENDENTE.store(pend.pendente(), Ordering::SeqCst);
' '' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-moe-injecao-sem-registrar-lote ../../rust/moe-rt/src/moe_gpu.rs '            INJECAO_LOTE.store(lote.entradas().len(), Ordering::SeqCst);
' '' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-fecha-sem-espera-no-erro ../../rust/moe-rt/src/encadeia.rs '        pend.espera_agora();
        ESPERAS_DE_ERRO' '        ESPERAS_DE_ERRO' "$RS" 'encadeia::tests::fecha_segmento_no_erro_espera_a_stream_antes_de_devolver_e_no_sucesso_nao_toca_na_pendencia ... FAILED'
roda rust-fecha-espera-agora-nao-espera ../../rust/moe-rt/src/encadeia.rs '    pub fn espera_agora(&mut self) {
        self.espera.espera();' '    pub fn espera_agora(&mut self) {
        let _ = &self.espera;' "$RS" 'encadeia::tests::fecha_segmento_no_erro_espera_a_stream_antes_de_devolver_e_no_sucesso_nao_toca_na_pendencia ... FAILED'
roda rust-fecha-espera-agora-nao-limpa ../../rust/moe-rt/src/encadeia.rs '        self.espera.espera();
        self.pendente = false;
    }
}

static ESPERAS_DE_ERRO' '        self.espera.espera();
    }
}

static ESPERAS_DE_ERRO' "$RS" 'encadeia::tests::fecha_segmento_no_erro_espera_a_stream_antes_de_devolver_e_no_sucesso_nao_toca_na_pendencia ... FAILED'
roda rust-fecha-espera-tambem-no-sucesso ../../rust/moe-rt/src/encadeia.rs '    if r.is_err() {
        pend.espera_agora();' '    if true {
        pend.espera_agora();' "$RS" 'encadeia::tests::fecha_segmento_no_erro_espera_a_stream_antes_de_devolver_e_no_sucesso_nao_toca_na_pendencia ... FAILED'
roda rust-fecha-sem-contador ../../rust/moe-rt/src/encadeia.rs '        ESPERAS_DE_ERRO.fetch_add(1, Ordering::SeqCst);
    }
    r' '    }
    r' "$RS" 'encadeia::tests::fecha_segmento_no_erro_espera_a_stream_antes_de_devolver_e_no_sucesso_nao_toca_na_pendencia ... FAILED'
roda rust-gdn-passo-l-publico-seguro ../../rust/moe-rt/src/gdn_gpu.rs 'pub(crate) unsafe fn passo_l(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut GdnRascunho,' 'pub fn passo_l(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut GdnRascunho,' "$RS" 'encadeia::tests::variantes_assincronas_do_gdn_e_da_atencao_sao_unsafe_e_so_a_camada_as_chama_e_nenhuma_pub_fn_nova_devolve_pendente ... FAILED'
roda rust-atn-passo-l-publico-seguro ../../rust/moe-rt/src/atn_gpu.rs 'pub(crate) unsafe fn passo_l(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut AtnRascunho,' 'pub fn passo_l(&mut self, s: &Arc<Stream>, lanc: Lanc, scr: &mut AtnRascunho,' "$RS" 'encadeia::tests::variantes_assincronas_do_gdn_e_da_atencao_sao_unsafe_e_so_a_camada_as_chama_e_nenhuma_pub_fn_nova_devolve_pendente ... FAILED'
roda rust-moe-shared-sync ../../rust/moe-rt/src/moe_gpu.rs '        self.shared(s, scr, Lanc::Async)?;' '        self.shared(s, scr, Lanc::Sync)?;' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-moe-experts-sync ../../rust/moe-rt/src/moe_gpu.rs '        self.experts(s, scr, lote, rot, lay, Lanc::Async)?;' '        self.experts(s, scr, lote, rot, lay, Lanc::Sync)?;' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-moe-soma-sync ../../rust/moe-rt/src/moe_gpu.rs 'lanca(s, Lanc::Async, OpPerfil::Kernel).map_err(cuda)? };
        let mut v = crate::rascunho_fixo::baixa_varias(' 'lanca(s, Lanc::Sync, OpPerfil::Kernel).map_err(cuda)? };
        let mut v = crate::rascunho_fixo::baixa_varias(' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-moe-esperou-antes-da-descida ../../rust/moe-rt/src/moe_gpu.rs '        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&scr.acc_a, n), (&scr.shg, n), (&scr.out, n)]).map_err(ErroMoeGpu::Cuda)?.into_iter();
        pend.esperou();' '        pend.esperou();
        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&scr.acc_a, n), (&scr.shg, n), (&scr.out, n)]).map_err(ErroMoeGpu::Cuda)?.into_iter();' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-moe-sem-desvio-para-o-encadeado ../../rust/moe-rt/src/moe_gpu.rs '        if lanc == Lanc::Async {
            // G16 etapa 4: o segmento dos experts' '        if false {
            // G16 etapa 4: o segmento dos experts' "$RS" 'encadeia::tests::bloco_com_so_desvia_para_o_encadeado_em_async_e_antes_do_caminho_ref ... FAILED'
roda rust-moe-soma-do-ref-async ../../rust/moe-rt/src/moe_gpu.rs '.lanca(s, Lanc::Sync, OpPerfil::Kernel).map_err(cuda) };' '.lanca(s, Lanc::Async, OpPerfil::Kernel).map_err(cuda) };' "$RS" 'encadeia::tests::bloco_com_so_desvia_para_o_encadeado_em_async_e_antes_do_caminho_ref ... FAILED'
roda rust-moe-experts-ref-aceita-async ../../rust/moe-rt/src/moe_gpu.rs '                if lanc == Lanc::Async {
                    return Err(forma("LASTRO_ENCADEIA=on exige o caminho dos experts grade (o laço' '                if false {
                    return Err(forma("LASTRO_ENCADEIA=on exige o caminho dos experts grade (o laço' "$RS" 'encadeia::tests::experts_ref_com_async_e_erro_e_grade_async_sem_rascunho_fixo_e_erro ... FAILED'
roda rust-moe-grade-async-sem-fixo ../../rust/moe-rt/src/moe_gpu.rs 'if lanc == Lanc::Async && !fx {' 'if false {' "$RS" 'encadeia::tests::experts_ref_com_async_e_erro_e_grade_async_sem_rascunho_fixo_e_erro ... FAILED'
roda rust-modelo-cauda-esperou-antes ../../rust/moe-rt/src/modelo_gpu.rs '        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&self.xn, e), (&self.logits, self.d.n_vocab)]).map_err(forma)?.into_iter();
        pend.esperou();' '        pend.esperou();
        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&self.xn, e), (&self.logits, self.d.n_vocab)]).map_err(forma)?.into_iter();' "$RS" 'encadeia::tests::cauda_encadeada_e_async_com_uma_descida_e_a_cauda_ref_continua_sync ... FAILED'
roda rust-modelo-cauda-norma-sync ../../rust/moe-rt/src/modelo_gpu.rs '.lanca(s, Lanc::Async, OpPerfil::Kernel).map_err(cuda)?;
            gemv_q8_sel_l(s, Lanc::Async,' '.lanca(s, Lanc::Sync, OpPerfil::Kernel).map_err(cuda)?;
            gemv_q8_sel_l(s, Lanc::Async,' "$RS" 'encadeia::tests::cauda_encadeada_e_async_com_uma_descida_e_a_cauda_ref_continua_sync ... FAILED'
roda rust-modelo-cauda-cabeca-sync ../../rust/moe-rt/src/modelo_gpu.rs 'gemv_q8_sel_l(s, Lanc::Async, addr(&self.lm_head)' 'gemv_q8_sel_l(s, Lanc::Sync, addr(&self.lm_head)' "$RS" 'encadeia::tests::cauda_encadeada_e_async_com_uma_descida_e_a_cauda_ref_continua_sync ... FAILED'
roda rust-modelo-sem-desvio-para-a-cauda ../../rust/moe-rt/src/modelo_gpu.rs '        if lanc == Lanc::Async {
            return self.cauda_encadeada(' '        if false {
            return self.cauda_encadeada(' "$RS" 'encadeia::tests::cauda_encadeada_e_async_com_uma_descida_e_a_cauda_ref_continua_sync ... FAILED'
roda rust-modelo-cauda-sem-marcar-pendencia ../../rust/moe-rt/src/modelo_gpu.rs '        pend.lancou();
        // SAFETY: `x` (parâmetro)' '        // SAFETY: `x` (parâmetro)' "$RS" 'encadeia::tests::cauda_encadeada_e_async_com_uma_descida_e_a_cauda_ref_continua_sync ... FAILED'
roda rust-modelo-le-a-chave-duas-vezes ../../rust/moe-rt/src/modelo_gpu.rs '        if lanc == Lanc::Async {
            return self.cauda_encadeada(s, &x, embedding, traco);
        }' '        let _ = crate::encadeia::lanc_do_passo(|| primeira.prereq_encadeia()).map_err(forma)?;
        if lanc == Lanc::Async {
            return self.cauda_encadeada(s, &x, embedding, traco);
        }' "$RS" 'encadeia::tests::camada_e_modelo_leem_a_chave_uma_vez_por_passo_e_nenhuma_funcao_de_lancamento_a_le ... FAILED'
roda rust-camada-atencao-async ../../rust/moe-rt/src/camada_gpu.rs 'let lanc_mixer = if self.eh_gdn() { lanc } else { Lanc::Sync };' 'let lanc_mixer = lanc;' "$RS" 'encadeia::tests::camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo ... FAILED'
roda rust-camada-projecao-q-async ../../rust/moe-rt/src/camada_gpu.rs 'gemv_q8_sel_l(s, Lanc::Sync, addr(q),' 'gemv_q8_sel_l(s, lanc, addr(q),' "$RS" 'encadeia::tests::camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo ... FAILED'
roda rust-camada-projecao-o-async ../../rust/moe-rt/src/camada_gpu.rs 'gemv_q8_sel_l(s, Lanc::Sync, addr(o),' 'gemv_q8_sel_l(s, lanc, addr(o),' "$RS" 'encadeia::tests::camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo ... FAILED'
roda rust-camada-gdn-saida-sync ../../rust/moe-rt/src/camada_gpu.rs 'gemv_q8_sel_l(s, lanc, addr(out), e,' 'gemv_q8_sel_l(s, Lanc::Sync, addr(out), e,' "$RS" 'encadeia::tests::camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo ... FAILED'
roda rust-camada-prereq-sem-perfil ../../rust/moe-rt/src/camada_gpu.rs 'perfil_desligado: crate::perfil_g6::modo() == crate::perfil_g6::Modo::Desligado,' 'perfil_desligado: true,' "$RS" 'encadeia::tests::camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo ... FAILED'
roda rust-camada-prereq-sem-grade ../../rust/moe-rt/src/camada_gpu.rs 'experts_grade: self.moe.usa_grade().map_err(|e| e.to_string())?,' 'experts_grade: true,' "$RS" 'encadeia::tests::camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo ... FAILED'
roda rust-camada-prereq-sem-fixo ../../rust/moe-rt/src/camada_gpu.rs 'rascunho_fixo: crate::rascunho_fixo::fixo()?,' 'rascunho_fixo: true,' "$RS" 'encadeia::tests::camada_a_atencao_mantem_norma_e_projecoes_em_sync_e_o_gdn_leva_o_lanc_do_passo ... FAILED'
roda rust-camada-le-a-chave-por-kernel ../../rust/moe-rt/src/camada_gpu.rs 'generics(vec![n.to_string()]).lanca(s, lanc, OpPerfil::Kernel)' 'generics(vec![n.to_string()]).lanca(s, crate::encadeia::lanc_do_passo(|| self.prereq_encadeia()).map_err(forma)?, OpPerfil::Kernel)' "$RS" 'encadeia::tests::camada_e_modelo_leem_a_chave_uma_vez_por_passo_e_nenhuma_funcao_de_lancamento_a_le ... FAILED'
roda rust-gdn-passo-async-por-padrao ../../rust/moe-rt/src/gdn_gpu.rs 'self.passo_l(s, Lanc::Sync, scr, qkv, z, alpha, beta)' 'self.passo_l(s, Lanc::Async, scr, qkv, z, alpha, beta)' "$RS" 'encadeia::tests::os_nomes_antigos_continuam_sync_e_so_as_versoes_com_lanc_recebem_o_parametro ... FAILED'
roda rust-gdn-kernel-sync ../../rust/moe-rt/src/gdn_gpu.rs '.lanca(s, lanc, OpPerfil::Kernel)' '.lanca(s, Lanc::Sync, OpPerfil::Kernel)' "$RS" 'encadeia::tests::gdn_e_atencao_lancam_todos_os_kernels_pelo_lanc_e_so_sincronizam_em_sync ... FAILED'
roda rust-gdn-sem-sincroniza ../../rust/moe-rt/src/gdn_gpu.rs '            crate::encadeia::sincroniza_se_sync(s, lanc).map_err(cuda)?;
' '' "$RS" 'encadeia::tests::gdn_e_atencao_lancam_todos_os_kernels_pelo_lanc_e_so_sincronizam_em_sync ... FAILED'
roda rust-atn-passo-async-por-padrao ../../rust/moe-rt/src/atn_gpu.rs 'self.passo_l(s, Lanc::Sync, scr, qfull, k, v)' 'self.passo_l(s, Lanc::Async, scr, qfull, k, v)' "$RS" 'encadeia::tests::os_nomes_antigos_continuam_sync_e_so_as_versoes_com_lanc_recebem_o_parametro ... FAILED'
roda rust-atn-kernel-sync ../../rust/moe-rt/src/atn_gpu.rs '.lanca(s, lanc, OpPerfil::Kernel)' '.lanca(s, Lanc::Sync, OpPerfil::Kernel)' "$RS" 'encadeia::tests::gdn_e_atencao_lancam_todos_os_kernels_pelo_lanc_e_so_sincronizam_em_sync ... FAILED'
roda rust-atn-sem-sincroniza ../../rust/moe-rt/src/atn_gpu.rs '            crate::encadeia::sincroniza_se_sync(s, lanc).map_err(cuda)?;
' '' "$RS" 'encadeia::tests::gdn_e_atencao_lancam_todos_os_kernels_pelo_lanc_e_so_sincronizam_em_sync ... FAILED'
roda rust-q8-gemv-async-por-padrao ../../rust/moe-rt/src/q8_gpu.rs 'unsafe { gemv_q8_l(s, Lanc::Sync, w_addr, linhas, colunas, x, y) }' 'unsafe { gemv_q8_l(s, Lanc::Async, w_addr, linhas, colunas, x, y) }' "$RS" 'encadeia::tests::os_nomes_antigos_continuam_sync_e_so_as_versoes_com_lanc_recebem_o_parametro ... FAILED'
roda rust-despacho-sel-async-por-padrao ../../rust/moe-rt/src/gemv_despacho.rs 'unsafe { gemv_q8_sel_l(s, Lanc::Sync, w_addr, linhas, colunas, x, y) }' 'unsafe { gemv_q8_sel_l(s, Lanc::Async, w_addr, linhas, colunas, x, y) }' "$RS" 'encadeia::tests::os_nomes_antigos_continuam_sync_e_so_as_versoes_com_lanc_recebem_o_parametro ... FAILED'
}
J_CTRL=1
lista_controle() {
  case "$G16E4_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g16e4.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g16e4.py 'GANHO_MIN = 1.15 ' 'GANHO_MIN = 1.10 ' "$A" 'assert const == lit and txt in crit, (cons' ;;
    *) echo "G16E4_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G16E4_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g16e4-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g16e4: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${G16E4_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-g16e4: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
mkdir "$M" || exit 2
mkdir "$M/res" || exit 2
mkdir "$M/tmp" || exit 2
INICIO=$(date +%s)
FASE=executa
chama_lista
wait
# contabilidade: exatamente um veredito (^ok ou ^FALHA) e um status de worker por mutante planejado; sem resultado ou sem status = FALHA
NOK=0; NF=0
while read -r nome; do
  v=$(grep -c -e '^ok   mutante ' -e '^FALHA mutante ' "$M/res/$nome.txt" 2>/dev/null); v=${v:-0}
  if [ ! -f "$M/res/$nome.rc" ]; then echo "FALHA mutante $nome (sem resultado: o worker terminou sem publicar o status)"; NF=$((NF+1)); continue; fi
  if [ "$v" != 1 ]; then echo "FALHA mutante $nome (sem resultado: $v linha(s) de veredito)"; NF=$((NF+1)); continue; fi
  l=$(grep -e '^ok   mutante ' -e '^FALHA mutante ' "$M/res/$nome.txt"); echo "$l"
  case "$l" in ok*) NOK=$((NOK+1));; *) NF=$((NF+1));; esac
done < "$PLANO_LISTA"
rm -f "$PLANO_LISTA"
[ "$((NOK + NF))" = "$NPLAN" ] || { echo "FALHA contabilidade: $NOK + $NF resultados para $NPLAN mutantes planejados"; NF=$((NF+1)); }
echo "mutantes-g16e4: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && find mut-g16e4 -delete
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g16e4: OK (todos detectados)"; else echo "mutantes-g16e4: $NF nao detectado(s) ou sem resultado"; exit 1; fi

