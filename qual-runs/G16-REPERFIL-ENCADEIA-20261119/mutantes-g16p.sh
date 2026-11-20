#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU) da G16 etapa 4: cada sabotagem do Rust (encadeia.rs, moe_gpu.rs, modelo_gpu.rs, camada_gpu.rs, gdn_gpu.rs, atn_gpu.rs, q8_gpu.rs, gemv_despacho.rs: os 20 testes puros de encadeia::tests), de janela-g16p.sh, lanca-g16p.sh, compila-g16p.sh e analisa-g16p.py tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g16p (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU. TMPDIR dos autotestes = <copia>/tmp (nunca /tmp).
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere. Os mutantes de Rust compilam e rodam os testes puros (so no Debian, com CARGO_TARGET_DIR proprio fora de /tmp).
# Oraculos estreitos: cada mutante espera o TEXTO da verificacao que prova a causa (a mensagem do ok/ko ou da asserção), nao so um codigo de saida. G16P_MUT_SO e um glob do nome (sem '|').
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g16p"
CT=${G16P_MUT_CARGO_TARGET:-${HOME:?}/.cache/cargo-target/g16p-mut}   # alvo do cargo dos mutantes de Rust (fora de /tmp)
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G16P_MUT_JOBS:-4}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G16P_MUT_SO_CONTROLE=texto|preparo|morte roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G16P_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G16P_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G16P_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${G16P_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && export TMPDIR="$M/tmp" && timeout -k 10 "${G16P_MUT_TETO:-1500}" bash -c "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
  case "$1" in ${G16P_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. G16P_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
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
J="G16P_SEM_COMPILACAO=1 ./test-janela-g16p.sh"
A="python3 -I analisa-g16p.py autoteste"
RS="cd ../../rust/moe-rt && CARGO_TARGET_DIR=$CT CARGO_BUILD_JOBS=6 CUDA_VISIBLE_DEVICES= cargo test --release --offline --lib encadeia::tests"   # testes puros do encadeia (22), so no Debian
RP="${RS%encadeia::tests} perfil_seg::tests"   # testes puros do perfil por segmento (10), so no Debian
lista() {
roda placa-sem-memoria janela-g16p.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" 'FALHA placa mem'
roda placa-sem-capacidade janela-g16p.sh 'RTX 5090, 12\.0, [0-9]+$' 'RTX 5090, [0-9.]+, [0-9]+$' "$J" 'FALHA placa cc'
roda vazia-sempre-vazia janela-g16p.sh '[ -z "$(printf '"'"'%s'"'"' "$1" | tr -d '"'"'[:space:]'"'"')" ]' 'true' "$J" 'FALHA ocupada'
roda i6-sempre-verdadeiro janela-g16p.sh 'i6_lastro() { grep -q "${2:-g16p_integra}" "$1" 2>/dev/null; }' 'i6_lastro() { true; }' "$J" 'FALHA I6 lastro sem'
roda i6-ignora-o-nome janela-g16p.sh 'grep -q "${2:-g16p_integra}" "$1"' 'grep -q "g16p_integra" "$1"' "$J" 'FALHA I6 seguranca com'
roda veredito-reprova-vira-sem-prova janela-g16p.sh '  if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi
' '' "$J" 'FALHA veredito reprova'
roda veredito-ignora-rc janela-g16p.sh '[ "$2" = 0 ] && grep -q '"'"'^VEREDITO: PASSA'"'"'' 'grep -q '"'"'^VEREDITO: PASSA'"'"'' "$J" 'FALHA veredito rc124'
roda veredito-sem-ignorado janela-g16p.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'VRAM-VIOLACAO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito ignorado com PASSA'
roda veredito-sem-violacao janela-g16p.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'IGNORADO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito violacao'
roda limpa-sem-home janela-g16p.sh '-e '"'"'s#/home/[^/ ]+#/<home>#g'"'"' ' '' "$J" 'FALHA limpa'
roda limpa-sem-uuid janela-g16p.sh '-e '"'"'s/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g'"'"' ' '' "$J" 'FALHA limpa'
roda teto-sem-maximo janela-g16p.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" 'FALHA teto'
roda binario-nao-unico janela-g16p.sh '  [ "$n" = 1 ] || return 1
  printf' '  true
  printf' "$J" 'FALHA acha_binario 2'
roda binario-nao-executavel janela-g16p.sh '[ -f "$f" ] && [ -x "$f" ] || continue' '[ -f "$f" ] || continue' "$J" 'FALHA acha_binario nx'
roda binario-aceita-extensao janela-g16p.sh '    case ${f##*/} in *.*) continue;; esac
' '' "$J" 'FALHA acha_binario 1'
roda tabelas-aceita-so-cabecalho janela-g16p.sh '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 2 ] || return 1' '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 1 ] || return 1' "$J" 'FALHA tabelas_ok so cabecalho'
roda tabelas-seg-sem-contar-linhas janela-g16p.sh '"$p.seg.tsv")" = $((esp * 20))' '"$p.seg.tsv")" = $((esp * 19))' "$J" 'FALHA tabelas_ok 24'
roda tabelas-seg-pedido-fora-do-roteiro janela-g16p.sh '[ "$(awk -F'"'"'\t'"'"' -v e="$esp" '"'"'NR>1 && ($1 !~ /^[0-9]+$/ || $1 < 1 || $1 > e) {c++} END {print c+0}'"'"' "$p.seg.tsv")" = 0 ] || return 1' 'true' "$J" 'FALHA tabelas_ok seg 999'
roda tabelas-sem-segmentos-gravados janela-g16p.sh ' segmentos_gravados:20; do' '; do' "$J" 'FALHA tabelas_ok sem segmentos_gravados'
roda tabelas-segmentos-gravados-qualquer janela-g16p.sh 'pedidos:$esp segmentos_gravados:20;' 'pedidos:$esp segmentos_gravados:19;' "$J" 'FALHA tabelas_ok 24'
roda tabelas-sem-pedidos-declarados janela-g16p.sh 'fios:3 pedidos:$esp ' 'fios:3 ' "$J" 'FALHA tabelas_ok sem pedidos'
roda pedidos-esperados-errado janela-g16p.sh 'npedidos=24' 'npedidos=25' "$J" 'FALHA janela falsa a'
roda ambiente-herda-perfil-seg janela-g16p.sh '-u LASTRO_PERFIL_SEG ' '' "$J" 'FALHA janela-g16p nao remove LASTRO_PERFIL_SEG'
roda validade-sem-hash-da-tabela-de-segmentos janela-g16p.sh '[ -f "$SAIDA/g16p.seg.tsv" ] && echo "seg_sha256=$(sha256sum "$SAIDA/g16p.seg.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade do produtor real ilegivel'
roda compila-sem-puros-do-g16p compila-g16p.sh 'exige "testes puros do g16p_integra" 20 17 "" --test g16p_integra
' '' "$J" 'FALHA compila-g16p: etapas'
roda compila-contagem-puros-g16p-errada compila-g16p.sh '"testes puros do g16p_integra" 20 17' '"testes puros do g16p_integra" 20 16' "$J" 'FALHA compila-g16p: etapas'
roda compila-sem-testes-do-perfil-seg compila-g16p.sh 'exige "testes do perfil por segmento (chave, contadores, guardas de fonte)" 10 10 "" --lib perfil_seg::tests
' '' "$J" 'FALHA compila-g16p: etapas'
roda compila-contagem-perfil-seg-errada compila-g16p.sh 'guardas de fonte)" 10 10' 'guardas de fonte)" 9 10' "$J" 'FALHA compila-g16p: etapas'
roda dump-no-lugar-errado janela-g16p.sh 'DUMP_SHA="$RAIZ/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"' 'DUMP_SHA="$AQUI/DUMP-AB.sha256"' "$J" 'FALHA janela falsa a'
roda dump-nao-confere-nao-recusa janela-g16p.sh '2>&1 || recusa "os dumps do G-1' '2>&1 || true "os dumps do G-1' "$J" 'FALHA janela dump adulterado'
roda ambiente-herda-encadeia janela-g16p.sh '-u LASTRO_ENCADEIA ' '' "$J" 'FALHA janela-g16p nao remove LASTRO_ENCADEIA'
roda estado-sempre-valida janela-g16p.sh '[ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' 'est=VALIDA' "$J" 'FALHA validade'
roda estado-valida-sem-seguranca janela-g16p.sh ' && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' ' && est=VALIDA' "$J" 'FALHA validade (valida-sem-seguranca)'
roda validade-sem-campo-seguranca janela-g16p.sh '; echo "seguranca=${SEG_FINAL:-ausente}"' '' "$J" 'FALHA validade do produtor real ilegivel'
roda seguranca-etapa-removida janela-g16p.sh 'estagio_seguranca
[ "$SEG_FINAL" = OK ] && estagio_integra' 'SEG_FINAL=OK
estagio_integra' "$J" 'FALHA janela falsa a: seguranca'
roda seguranca-medidas-rodam-apos-falha janela-g16p.sh '[ "$SEG_FINAL" = OK ] && estagio_integra' 'estagio_integra' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-nao-rc3 janela-g16p.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then VEREDITO_FINAL="SEM PROVA";' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-sem-sem-prova janela-g16p.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then RC=3;' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-veredito-aceita-zero janela-g16p.sh 'grep -qx "running $n tests" "$1" && ' '' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-ignora-rc janela-g16p.sh 'if [ "$2" = 0 ] && grep -qx "running $n tests"' 'if grep -qx "running $n tests"' "$J" 'FALHA seguranca rc'
roda seguranca-veredito-aceita-ignorado janela-g16p.sh '; 0 ignored; 0 measured; $4 filtered out" "$1" && !' '; [0-9]* ignored; 0 measured; $4 filtered out" "$1" && !' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-aceita-texto-ignorado janela-g16p.sh ''"'"'IGNORADO|SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' ''"'"'SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' "$J" 'FALHA seguranca IGNORADO texto'
roda seguranca-veredito-n-nao-numerico janela-g16p.sh '[[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo FALHA; return; }' '' "$J" 'FALHA seguranca esperado 0'
roda seguranca-n-errado janela-g16p.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=3; TETO_SEG=300' "$J" 'FALHA janela-g16p: N_SEG/TETO_SEG'
roda seguranca-teto-maior janela-g16p.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=4; TETO_SEG=840' "$J" 'FALHA janela-g16p: N_SEG/TETO_SEG'
roda seguranca-lista-nao-confere janela-g16p.sh '[ "$N_LISTA_SEG" = "$N_SEG" ] || recusa' 'true || recusa' "$J" 'FALHA janela slista'
roda seguranca-i6-nao-invalida janela-g16p.sh 'NAO apareceu na lista da placa"; v=FALHA; fi
  registra "G16P seguranca veredito' 'NAO apareceu na lista da placa"; fi
  registra "G16P seguranca veredito' "$J" 'FALHA janela falsa (si6)'
roda seguranca-sem-checar-filtrados janela-g16p.sh '; 0 measured; $4 filtered out" "$1"' '; 0 measured; [0-9]* filtered out" "$1"' "$J" 'FALHA seguranca filtrados'
roda seguranca-lista-sem-filtro janela-g16p.sh 'N_LISTA_SEG=$(lista_seguranca "$BINS" "$FILTRO_SEG")' 'N_LISTA_SEG=$(lista_seguranca "$BINS" "")' "$J" 'FALHA janela falsa a'
roda seguranca-funcao-ignora-filtro janela-g16p.sh '  "$1" $2 --ignored --list 2>/dev/null' '  "$1" --ignored --list 2>/dev/null' "$J" 'FALHA janela falsa a'
roda seguranca-exec-sem-filtro janela-g16p.sh '"$BINS" "~$FILTRO_SEG" "$BRUTO/seguranca"' '"$BINS" "-" "$BRUTO/seguranca"' "$J" 'FALHA janela falsa a'
roda seguranca-exec-filtro-exato janela-g16p.sh 'case "$3" in "~"?*) filtro=("${3#\~}");; esac' 'case "$3" in "~"?*) filtro=("${3#\~}" --exact);; esac' "$J" 'FALHA janela falsa a'
roda seguranca-sem-binario-no-marcador janela-g16p.sh 'echo "$BIN_SHA"; echo "$BINS_SHA"; })" = "$(cat' 'echo "$BIN_SHA"; })" = "$(cat' "$J" 'FALHA janela falsa a'
roda seguranca-rc-nao-lido janela-g16p.sh '  v=$(veredito_seguranca "$out" "$rc" "$N_SEG" "$N_FILT_SEG")' '  v=$(veredito_seguranca "$out" 0 "$N_SEG" "$N_FILT_SEG")' "$J" 'FALHA janela falsa (srcruim)'
roda validade-cabecalho-do-ab janela-g16p.sh 'echo "G16P-VALIDADE v1"' 'echo "AB-VALIDADE v1"' "$J" 'FALHA validade do produtor real ilegivel'
roda validade-sem-hash-do-resumo janela-g16p.sh '[ -f "$SAIDA/g16p.resumo.tsv" ] && echo "resumo_sha256=$(sha256sum "$SAIDA/g16p.resumo.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade'
roda fim-interrompida-nao-registra janela-g16p.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" 'FALHA saneamento (fim-interrompida)'
roda saneamento-sem-rc janela-g16p.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" 'FALHA saneamento (sane-rc0)'
roda cleanup-sem-rc janela-g16p.sh '(pids:$PENDENTES)"; [ "$rc" -ne 0 ] || rc=4; }' '(pids:$PENDENTES)"; }' "$J" 'FALHA falha de cleanup (exit-rc0)'
roda marcador-nao-confere janela-g16p.sh '= "$(cat "$SAIDA/.preflight-ok")" ] || recusa' '!= "" ] || recusa' "$J" 'FALHA janela marcador binario'
roda log-preexistente-nao-recusa janela-g16p.sh '  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe' '  true || { echo "RECUSADO: o log ja existe' "$J" 'FALHA janela pre-existente'
roda congelado-nao-confere janela-g16p.sh '>> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere' '>> "$LOG" 2>&1 || true "CONGELADO.sha256 nao confere' "$J" 'FALHA janela congelado'
roda i6-nao-invalida janela-g16p.sh '[ "$v" != VALIDO ] || v="SEM PROVA"; fi' 'true; fi' "$J" 'FALHA janela falsa c'
roda tabelas-nao-conferidas janela-g16p.sh 'if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos"; then' 'if false; then' "$J" 'FALHA janela falsa g'
roda estagio-falho-nao-rc3 janela-g16p.sh '  [ "$v" = VALIDO ] || RC=3' '  true' "$J" 'FALHA janela falsa b'
roda nao-mata-descendente janela-g16p.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" 'FALHA descendente que sobra'
roda compila-contagem-errada compila-g16p.sh '(chave, pre-requisitos, esperas, Pendencia)" 22 22' '(chave, pre-requisitos, esperas, Pendencia)" 21 22' "$J" 'FALHA compila-g16p: etapas'
roda compila-sem-binario-unico-do-encadeia-gpu compila-g16p.sh 'for alvo in g16p_integra encadeia_gpu; do' 'for alvo in g16p_integra; do' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda compila-sem-puros-do-encadeia-gpu compila-g16p.sh 'exige "testes puros do encadeia_gpu" 16 10 "" --test encadeia_gpu
' '' "$J" 'FALHA compila-g16p: etapas'
roda compila-sem-cubin-denso compila-g16p.sh '"cubin ok: 9 " --test microbench_g8' '"cubin ok: 8 " --test microbench_g8' "$J" 'FALHA compila-g16p: etapas'
roda compila-sem-tileiras compila-g16p.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" 'FALHA compila-b sem LASTRO_EXIGE_TILEIRAS'
roda compila-aceita-zero-testes compila-g16p.sh '"^test result: ok\. $np passed; 0 failed"' '"^test result: ok\. "' "$J" 'FALHA exige: zero passando'
roda compila-sem-checar-contagem compila-g16p.sh 'printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && ' '' "$J" 'FALHA exige: contagem do running'
roda compila-sem-linha-extra compila-g16p.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" 'FALHA exige: sem cubin ok'
roda compila-sem-binario-unico compila-g16p.sh '  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario' '  true || { echo "FALHA: esperado exatamente um binario' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda lanca-lista-sem-um-caminho lanca-g16p.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g16p.sh)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-as-fontes lanca-g16p.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-o-teste lanca-g16p.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v g16p_integra.rs)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-sem-o-proprio-manifesto lanca-g16p.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-extrai-sem-substituir lanca-g16p.sh '-xmf -' '-xmkf -' "$J" 'FALHA lanca: extracao remota'
roda lanca-teto-do-envelope lanca-g16p.sh '--dry-run --teto 900' '--dry-run --teto 780' "$J" 'FALHA lanca dry-run'
roda lanca-caminho-absoluto lanca-g16p.sh 'case "${!v}" in /*|*..*' 'case "${!v}" in *..*' "$J" 'FALHA lanca caminho'
roda analisador-overhead-max analisa-g16p.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' "$A" 'AssertionError: (0\.04, 0\.03, '"'"'3,0%'"'"')'
roda analisador-nao-atrib-max analisa-g16p.py 'NAO_ATRIB_MAX = 0.15 ' 'NAO_ATRIB_MAX = 0.20 ' "$A" 'AssertionError: (0\.2, 0\.15, '"'"'15%'"'"')'
roda analisador-disp analisa-g16p.py 'DISP = 0.05 ' 'DISP = 0.06 ' "$A" 'AssertionError: (0\.06, 0\.05, '"'"'5,0%'"'"')'
roda analisador-dominante analisa-g16p.py 'DOMINANTE = 0.08 ' 'DOMINANTE = 0.07 ' "$A" 'AssertionError: (0\.07, 0\.08, '"'"'8%'"'"')'
roda analisador-empate analisa-g16p.py 'EMPATE = 0.005 ' 'EMPATE = 0.004 ' "$A" 'AssertionError: (0\.004, 0\.005, '"'"'0,5 ponto percentual'"'"')'
roda analisador-teto-vram analisa-g16p.py 'TETO_NOMINAL = 12 * 1024 ** 3 ' 'TETO_NOMINAL = 13 * 1024 ** 3 ' "$A" 'assert CRUZ_L2 == 2\.0e-6 and CRUZ_ABS == 2\.8371810914e-05 an'
roda analisador-cruz-abs analisa-g16p.py 'CRUZ_ABS = 2.8371810914e-05' 'CRUZ_ABS = 2.9e-05' "$A" 'assert rust_e(CRUZ_ABS) == "2\.8371810914e-5" and rust_e(CRUZ'
roda analisador-fios analisa-g16p.py 'FIOS = 3
' 'FIOS = 4
' "$A" 'AssertionError: (4, 3, '"'"'3 fios'"'"')'
roda analisador-camadas analisa-g16p.py 'CAMADAS = 40
' 'CAMADAS = 41
' "$A" 'assert n == 4 \* 16 and cam == {"gdn": 4 \* 16 \* 30, "atn": 4 '
roda analisador-atencao analisa-g16p.py 'ATENCAO = 10
' 'ATENCAO = 11
' "$A" 'assert n == 4 \* 16 and cam == {"gdn": 4 \* 16 \* 30, "atn": 4 '
roda analisador-tokens-p2 analisa-g16p.py 'TOKENS = {"p2": 53,' 'TOKENS = {"p2": 54,' "$A" 'r_, p_, s_ = sint(); \[x\.update(valor="54") for x in r_ if x\['
roda analisador-roteiro-sem-descartado analisa-g16p.py 'SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("sem", 0), ("com", 0), ("com", 0), ("sem", 0)]' 'SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("sem", 0), ("com", 0), ("sem", 0), ("com", 0)]' "$A" 'assert ROTEIRO\[:7\] == \[("p2", "ref", 1), ("p2", "sem", 1), ('
roda analisador-alvo-so-p2 analisa-g16p.py 'ALVO_PROMPTS = ("p2", "p4")' 'ALVO_PROMPTS = ("p2",)' "$A" 'assert "ranking em p2 e p4" in txt and "1\. s3_kernels" in tx'
roda analisador-grupo-atencao-sem-nucleo analisa-g16p.py '("atn", "atn_nucleo"), ("atn", "mixer_fim")], "4b' '("atn", "mixer_fim")], "4b' "$A" 'assert sorted(cobertos) == sorted(PARES) and len(cobertos) ='
roda analisador-grupo-residual-sem-host analisa-g16p.py 'for s in ("pos_mixer", "host_moe", "host_camada")]' 'for s in ("pos_mixer", "host_moe")]' "$A" 'assert sorted(cobertos) == sorted(PARES) and len(cobertos) ='
roda analisador-grupo-cauda-com-embedding analisa-g16p.py '"cauda": ([("tok", "cauda")]' '"cauda": ([("tok", "cauda"), ("tok", "embedding")]' "$A" 'assert sorted(cobertos) == sorted(PARES) and len(cobertos) ='
roda analisador-dominante-por-grupo analisa-g16p.py 'if max(por_par.values()) <= fr(DOMINANTE):' 'if max(por_g.values()) <= fr(DOMINANTE):' "$A" 'assert r\.startswith("VALIDA (SEM ALVO DOMINANTE"), r'
roda analisador-dominante-inclusivo analisa-g16p.py 'if max(por_par.values()) <= fr(DOMINANTE):' 'if max(por_par.values()) < fr(DOMINANTE):' "$A" 'assert escolhe({"a": 0\.5, "b": 0\.1}, pp(0\.08))\[0\] == "SEM_AL'
roda analisador-empate-ignorado analisa-g16p.py '    if por_g[top] - por_g[segundo] < fr(EMPATE):' '    if False:' "$A" 'assert escolhe({"a": 0\.20, "b": 0\.1951}, pp(0\.2))\[0\] == "EMP'
roda analisador-empate-inclusivo analisa-g16p.py '    if por_g[top] - por_g[segundo] < fr(EMPATE):' '    if por_g[top] - por_g[segundo] <= fr(EMPATE):' "$A" 'assert escolhe({"a": 0\.25, "b": 0\.245}, pp(0\.2))\[0\] == "ALVO'
roda analisador-empate-em-float analisa-g16p.py '    if por_g[top] - por_g[segundo] < fr(EMPATE):' '    if float(por_g[top]) - float(por_g[segundo]) < EMPATE:' "$A" 'assert escolhe({"a": 0\.12, "b": 0\.115}, pp(0\.2))\[0\] == "ALVO'
roda analisador-overhead-so-p2 analisa-g16p.py 'for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]' 'for c in PEQUENOS[:1] if over[c] > fr(OVERHEAD_MAX)]' "$A" 'AssertionError: p4'
roda analisador-overhead-inclusivo analisa-g16p.py 'for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]' 'for c in PEQUENOS if over[c] >= fr(OVERHEAD_MAX)]' "$A" 'assert cl(ms={\*\*msv("sem", 10\.1), \*\*msv("com", 10\.403)})\.sta'
roda analisador-overhead-em-float analisa-g16p.py 'for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]' 'for c in PEQUENOS if float(med[(c, "com")]) / float(med[(c, "sem")]) - 1 > OVERHEAD_MAX]' "$A" 'assert cl(ms={\*\*msv("sem", 10\.1), \*\*msv("com", 10\.403)})\.sta'
roda analisador-nao-atrib-so-p2 analisa-g16p.py 'for c in PEQUENOS if nao_atr[c] > fr(NAO_ATRIB_MAX)]' 'for c in PEQUENOS[:1] if nao_atr[c] > fr(NAO_ATRIB_MAX)]' "$A" 'r = cl(seg=sg_); assert r\.startswith("SEM PROVA (parcela nao'
roda analisador-nao-atrib-inclusivo analisa-g16p.py 'for c in PEQUENOS if nao_atr[c] > fr(NAO_ATRIB_MAX)]' 'for c in PEQUENOS if nao_atr[c] >= fr(NAO_ATRIB_MAX)]' "$A" 'assert r\.startswith(esperado), (c, soma_ns, r)'
roda analisador-nao-atrib-em-float analisa-g16p.py 'for c in PEQUENOS if nao_atr[c] > fr(NAO_ATRIB_MAX)]' 'for c in PEQUENOS if (1 - float(sum(ranking(pedidos, ps, sg, (c,))[0].values())) / float(ranking(pedidos, ps, sg, (c,))[1])) > NAO_ATRIB_MAX]' "$A" 'assert r\.startswith(esperado), (c, soma_ns, r)'
roda analisador-disp-ignorada analisa-g16p.py 'if abs(ms[0] - ms[1]) / media > fr(DISP):' 'if False:' "$A" 'AssertionError: ('"'"'sem'"'"', '"'"'p2'"'"')'
roda analisador-disp-inclusiva analisa-g16p.py 'if abs(ms[0] - ms[1]) / media > fr(DISP):' 'if abs(ms[0] - ms[1]) / media >= fr(DISP):' "$A" 'AssertionError: ('"'"'sem'"'"', '"'"'p2'"'"')'
roda analisador-fracao-do-float analisa-g16p.py '    return Fraction(str(x)) if isinstance(x, float) else Fraction(x)' '    return Fraction(x)' "$A" 'assert escolhe({"a": 0\.12, "b": 0\.115}, pp(0\.2))\[0\] == "ALVO'
roda analisador-ranking-ordem-invertida analisa-g16p.py 'ordem = sorted(por_g, key=lambda g: (-por_g[g], g))
    top, segundo' 'ordem = sorted(por_g, key=lambda g: (por_g[g], g))
    top, segundo' "$A" 'assert r0\.startswith("VALIDA (ALVO: s3_kernels"), r0'
roda analisador-ranking-sem-p4 analisa-g16p.py '        for i in medidos(pedidos, caso, "com"):
            nsd = ns_do_pedido(sg, i)' '        for i in medidos(pedidos, caso, "com")[:1]:
            nsd = ns_do_pedido(sg, i)' "$A" 'assert n == 4 \* 16 and cam == {"gdn": 4 \* 16 \* 30, "atn": 4 '
roda analisador-grupos-parcela-sem-parede analisa-g16p.py 'return {g: sum(acc[p] for p in pares) / parede for g, (pares, _) in GRUPOS.items()}' 'return {g: sum(acc[p] for p in pares) / (parede + 1e9) for g, (pares, _) in GRUPOS.items()}' "$A" 'assert abs(sum(g\.values()) + sum(acc\[p\] for p in FORA) / par'
roda analisador-overhead-invertido analisa-g16p.py 'over = {c: med[(c, "com")] / med[(c, "sem")] - 1 for c in PEQUENOS}' 'over = {c: med[(c, "sem")] / med[(c, "com")] - 1 for c in PEQUENOS}' "$A" 'r = cl(over=0\.031); assert r\.startswith("SEM PROVA (a propri'
roda analisador-nao-atrib-sem-sinal analisa-g16p.py 'nao_atr[c] = (parede - sum(acc.values())) / parede' 'nao_atr[c] = abs(parede - sum(acc.values())) / parede * 0' "$A" 'r = cl(seg=sg_); assert r\.startswith("SEM PROVA (parcela nao'
roda analisador-soma-maior-que-interna analisa-g16p.py 'if ext is None or not (soma <= par <= ext + 100 * n):' 'if ext is None:' "$A" 'assert cl(cam={(ic, "perfil_parede_ns"): 1000})\.startswith("'
roda analisador-soma-passos-cronometrados analisa-g16p.py 'if passos != n or cg != GDN * n or ca != ATENCAO * n:' 'if False:' "$A" 'assert cl(cam={(ic, "perfil_passos"): 15})\.startswith("SEM P'
roda analisador-via-sem-com-contou analisa-g16p.py 'if (soma, passos, par, cg, ca) != (0, 0, 0, 0, 0):' 'if False:' "$A" 'AssertionError: ('"'"'ref'"'"', '"'"'perfil_passos'"'"')'
roda analisador-segmento-nulo-aceito analisa-g16p.py '            if nulos:
' '            if False:
' "$A" 'r = cl(seg={(ic, "atn", "atn_qkv"): 0}); assert r\.startswith'
roda analisador-pares-invalidos analisa-g16p.py 'if inteiro(d["perfil_ns_pares_invalidos"]) != 0:
                return f"pedido {i} ({caso} com)' 'if False:
                return f"pedido {i} ({caso} com)' "$A" 'assert cl(cam={(ic, "perfil_ns_pares_invalidos"): 3})\.starts'
roda analisador-perfil-chave-nao-confere analisa-g16p.py 'if d["perfil_chave"] != ("on" if via == "com" else "off"):' 'if False:' "$A" 'assert cl(cam={(i, "perfil_chave"): "on"})\.startswith("SEM P'
roda analisador-soma-do-resumo-nao-confere analisa-g16p.py 'if inteiro(d["perfil_soma_ns"]) != soma:' 'if False:' "$A" 'AssertionError: ('"'"'ref'"'"', '"'"'perfil_soma_ns'"'"')'
roda analisador-tabela-seg-via-ignorada analisa-g16p.py 'if any((c, v, x) != (caso, via, desc) for (_, _, _, c, v, x) in sg.get(i, [])):' 'if False:' "$A" 'assert decide(\*sint(segcol=f))\[0\]\.startswith("SEM PROVA"), f'
roda analisador-pares-fora-de-ordem analisa-g16p.py 'if [(t, s) for (t, s, _, _, _, _) in pl] != PARES:' 'if sorted((t, s) for (t, s, _, _, _, _) in pl) != sorted(PARES):' "$A" 'assert decide(\*sint(segcol=f))\[0\]\.startswith("SEM PROVA"), f'
roda analisador-segmentos-gravados analisa-g16p.py 'if inteiro(geral.get("segmentos_gravados")) != N_SEG:' 'if False:' "$A" 'assert cl(ger={"pedidos": "40"})\.startswith("SEM PROVA") and'
roda analisador-estrutura-sem-fios analisa-g16p.py 'if inteiro(geral.get("fios")) != FIOS:' 'if False:' "$A" 'assert cl(fios=2)\.startswith("SEM PROVA") and cl(fios=4)\.sta'
roda analisador-estrutura-sem-pedidos analisa-g16p.py 'if inteiro(geral.get("pedidos")) != len(ROTEIRO):' 'if False:' "$A" 'assert cl(ger={"pedidos": "40"})\.startswith("SEM PROVA") and'
roda analisador-estrutura-sem-chaves analisa-g16p.py '        if geral.get(k) != v:
            return f"{k} do teste' '        if False:
            return f"{k} do teste' "$A" 'AssertionError: chave_densa'
roda analisador-estrutura-sem-limites analisa-g16p.py '        if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' '        if v is None:' "$A" 'AssertionError: ('"'"'1e-6'"'"', None)'
roda analisador-corretude-hash-ignorado analisa-g16p.py 'if d["logits_hash"] != ref_hash:' 'if False:' "$A" 'r = cl(hashes={i: "ffffffffffffffff"}); assert r\.startswith('
roda analisador-corretude-ids-ignorados analisa-g16p.py 'if ids != ref_ids:' 'if False:' "$A" 'r = cl(idsd={i: {9: 999}}) if caso != "p3" else cl(idsd={i: '
roda analisador-corretude-falhas-ignoradas analisa-g16p.py 'if num(d["falhas"]) != 0:' 'if False:' "$A" 'AssertionError: ('"'"'p2'"'"', '"'"'sem'"'"')'
roda analisador-corretude-campo-bit-a-bit analisa-g16p.py 'if d["igual_ref_bit_a_bit"] != (' 'if False and d["igual_ref_bit_a_bit"] != (' "$A" 'assert decide(r2, p2x, s2)\[0\]\.startswith("REPROVA (corretude'
roda analisador-vram-sem-teto analisa-g16p.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" 'assert cl(pico=TETO_NOMINAL + 1)\.startswith("REPROVA (VRAM")'
roda analisador-vram-teto-exclusivo analisa-g16p.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if float(geral["vram_pico_processo"]) >= TETO_NOMINAL:' "$A" 'assert cl(pico=TETO_NOMINAL + 1)\.startswith("REPROVA (VRAM")'
roda analisador-contagens-ref-primeiro analisa-g16p.py 'instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]' 'instavel = []' "$A" 'assert decide(r_, p_, s_)\[0\]\.startswith("NAO DECIDE (") and '
roda analisador-contagens-iguais-ignoradas analisa-g16p.py 'if outro and outro != refs[k]:' 'if False:' "$A" 'assert decide(r_, p_, s_)\[0\]\.startswith("REPROVA (contagens"'
roda analisador-caminho-sem-rascunho analisa-g16p.py 'if (rf, rx) != (0, esp):' 'if False:' "$A" 'assert r\.startswith("SEM PROVA (caminho") or r\.startswith("R'
roda analisador-caminho-sem-divididos analisa-g16p.py 'if inteiro(d["copia_divididos"]) != copias:' 'if False:' "$A" 'assert decide(r_, p_, s_)\[0\]\.startswith("SEM PROVA (caminho"'
roda analisador-caminho-sem-passos-esperados analisa-g16p.py 'if inteiro(d["encadeia_passos_esperados"]) != passos:' 'if False:' "$A" 'assert r\.startswith("SEM PROVA (caminho") or r\.startswith("R'
roda analisador-caminho-sem-contagem-do-encadeia analisa-g16p.py '        if (er, eo) != esperado:' '        if False:' "$A" 'assert r\.startswith("SEM PROVA (caminho") or r\.startswith("R'
roda analisador-caminho-passos-sem-cauda-dupla analisa-g16p.py 'passos = (n + TOKENS[caso]) * CAMADAS + (2 if TOKENS[caso] > 1 else 1) + n' 'passos = (n + TOKENS[caso]) * CAMADAS + 1 + n' "$A" 'assert r0\.startswith("VALIDA (ALVO: s3_kernels"), r0'
roda analisador-caminho-sem-chamadas-esperadas analisa-g16p.py 'if inteiro(d["chamadas_esperadas"]) != esp:' 'if False:' "$A" 'assert r\.startswith("SEM PROVA (caminho") or r\.startswith("R'
roda analisador-nao-decide-ignorado analisa-g16p.py '    if nao_decide:' '    if False:' "$A" 'assert decide(r_, p_, s_)\[0\]\.startswith("NAO DECIDE (") and '
roda analisador-bandeiras-ref analisa-g16p.py 'if geral.get("ref_ids_iguais") != "true" or geral.get("ref_hashes_iguais") != "true":
        return "NAO DECIDE' 'if False:
        return "NAO DECIDE' "$A" 'assert cl(ref_ids="false")\.startswith("NAO DECIDE") and cl(r'
roda analisador-validade-sem-hash analisa-g16p.py 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos or v["seg_sha256"] != sha_seg:' 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' "$A" 'assert decide_com_validade(r_, p_, s_, t, "a", "b", "c")\[0\]\.'
roda analisador-validade-contraditoria analisa-g16p.py 'if v["rc"] != "0" or v["veredito"] != "VALIDO" or v["seguranca"] != "OK":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, s_, t, "a", "b", "c")\[0\]\.'
roda analisador-validade-sem-rodape analisa-g16p.py ' or ls[-1] != "FIM-VALIDADE"' '' "$A" 'assert decide_com_validade(r_, p_, s_, val()\.replace("FIM-VA'
roda analisador-validade-cabecalho analisa-g16p.py 'VALIDADE_CAB = "G16P-VALIDADE v1"' 'VALIDADE_CAB = "AB-VALIDADE v1"' "$A" 'assert VALIDADE_CAB == "G16P-VALIDADE v1" and VALIDADE_CAMPO'
roda analisador-validade-reprova-ignorada analisa-g16p.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, s_, val(estado="INVALIDA"'
roda analisador-validade-sem-clausula-seguranca analisa-g16p.py 'or v["veredito"] != "VALIDO" or v["seguranca"] != "OK":' 'or v["veredito"] != "VALIDO":' "$A" 'assert decide_com_validade(r_, p_, s_, t, "a", "b", "c")\[0\]\.'
roda analisador-sem-bloqueio-de-seguranca-falha analisa-g16p.py '    if v["seguranca"] != "OK":
        return f"SEM PROVA (etapa' '    if False:
        return f"SEM PROVA (etapa' "$A" 'assert decide_com_validade(r_, p_, s_, val(estado="INVALIDA"'
roda analisador-campos-sem-seg-sha analisa-g16p.py '"passos_sha256", "seg_sha256")' '"passos_sha256")' "$A" 'assert VALIDADE_CAB == "G16P-VALIDADE v1" and VALIDADE_CAMPO'
roda analisador-envoltorio-fraco analisa-g16p.py '        return decide_interno(resumo, passos, seg)
    except Exception as e:' '        return decide_interno(resumo, passos, seg)
    except ZeroDivisionError as e:' "$A" 'TypeError: '"'"'NoneType'"'"' object is not iterable'
roda analisador-envoltorio-validade-fraco analisa-g16p.py '        return decide_com_validade_interno(resumo, passos, seg, texto_validade, sha_resumo, sha_passos, sha_seg, erro_leitura)
    except Exception as e:' '        return decide_com_validade_interno(resumo, passos, seg, texto_validade, sha_resumo, sha_passos, sha_seg, erro_leitura)
    except ZeroDivisionError as e:' "$A" 'AttributeError: '"'"'int'"'"' object has no attribute '"'"'splitlines'"'"''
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
roda rust-seg-chave-padrao-on ../../rust/moe-rt/src/perfil_seg.rs '        None => Ok(ChavePerfilSeg::Desligado),' '        None => Ok(ChavePerfilSeg::Ligado),' "$RP" 'perfil_seg::tests::chave_ausente_e_off_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro ... FAILED'
roda rust-seg-chave-invalida-aceita ../../rust/moe-rt/src/perfil_seg.rs '        outro => Err(format!("LASTRO_PERFIL_SEG inválida '"'"'{outro}'"'"' (use off ou on)")),' '        _ => Ok(ChavePerfilSeg::Desligado),' "$RP" 'perfil_seg::tests::chave_ausente_e_off_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro ... FAILED'
roda rust-seg-chave-aceita-maiuscula ../../rust/moe-rt/src/perfil_seg.rs '        "on" => Ok(ChavePerfilSeg::Ligado),' '        "on" | "ON" => Ok(ChavePerfilSeg::Ligado),' "$RP" 'perfil_seg::tests::chave_ausente_e_off_o_padrao_so_o_texto_exato_vale_e_valor_invalido_e_erro ... FAILED'
roda rust-seg-resolve-sem-compare-exchange ../../rust/moe-rt/src/perfil_seg.rs '    let vigente = match cell.compare_exchange(E_NAO_DEF, novo, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => novo,
        Err(outro) => outro,
    };' '    cell.store(novo, Ordering::SeqCst);
    let vigente = novo;' "$RP" 'perfil_seg::tests::resolve_publica_uma_vez_e_o_ambiente_so_vale_na_primeira_leitura ... FAILED'
roda rust-seg-resolve-ignora-o-publicado ../../rust/moe-rt/src/perfil_seg.rs '    if let Some(c) = decodifica(cell.load(Ordering::SeqCst)) {
        return Ok(c);
    }
' '' "$RP" 'perfil_seg::tests::resolve_publica_uma_vez_e_o_ambiente_so_vale_na_primeira_leitura ... FAILED'
roda rust-seg-nome-do-segmento-trocado ../../rust/moe-rt/src/perfil_seg.rs '    pub fn nome(self) -> &'"'"'static str {
        NOMES_SEG[self as usize]' '    pub fn nome(self) -> &'"'"'static str {
        NOMES_SEG[(self as usize + 1) % NSEG]' "$RP" 'perfil_seg::tests::tabela_de_segmentos_tem_os_doze_nomes_unicos_na_ordem_do_enum_e_o_que_vale_em_cada_tipo ... FAILED'
roda rust-seg-vale-em-gdn-com-atencao ../../rust/moe-rt/src/perfil_seg.rs 'Tipo::Gdn => !matches!(self, Seg::Embedding | Seg::Cauda | Seg::AtnQkv | Seg::AtnNucleo),' 'Tipo::Gdn => !matches!(self, Seg::Embedding | Seg::Cauda | Seg::AtnQkv),' "$RP" 'perfil_seg::tests::tabela_de_segmentos_tem_os_doze_nomes_unicos_na_ordem_do_enum_e_o_que_vale_em_cada_tipo ... FAILED'
roda rust-seg-vale-em-tok ../../rust/moe-rt/src/perfil_seg.rs 'Tipo::Tok => matches!(self, Seg::Embedding | Seg::Cauda),' 'Tipo::Tok => matches!(self, Seg::Embedding),' "$RP" 'perfil_seg::tests::tabela_de_segmentos_tem_os_doze_nomes_unicos_na_ordem_do_enum_e_o_que_vale_em_cada_tipo ... FAILED'
roda rust-seg-tipo-invertido ../../rust/moe-rt/src/perfil_seg.rs 'l.tipo = if atencao { Tipo::Atn } else { Tipo::Gdn };' 'l.tipo = if atencao { Tipo::Gdn } else { Tipo::Atn };' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-tipo-nao-conta-camada ../../rust/moe-rt/src/perfil_seg.rs '        self.camadas[l.tipo as usize].fetch_add(1, Ordering::SeqCst);
' '' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-marca-embedding-e-cauda-no-tipo-da-camada ../../rust/moe-rt/src/perfil_seg.rs 'matches!(seg, Seg::Embedding | Seg::Cauda)' 'matches!(seg, Seg::Embedding)' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-marca-nao-avanca-a-ultima ../../rust/moe-rt/src/perfil_seg.rs '        l.ultima = Some(agora);
' '' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-marca-soma-no-tipo-errado ../../rust/moe-rt/src/perfil_seg.rs 'self.ns[tipo as usize][seg as usize].fetch_add(d, Ordering::SeqCst);' 'self.ns[Tipo::Gdn as usize][seg as usize].fetch_add(d, Ordering::SeqCst);' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-termina-conta-o-passo-com-erro ../../rust/moe-rt/src/perfil_seg.rs '        if l.ativo && ok {' '        if l.ativo {' "$RP" 'perfil_seg::tests::sem_passo_ativo_nada_e_contado_e_passo_com_erro_descarta_a_parede_e_apaga_o_estado ... FAILED'
roda rust-seg-termina-sem-contar-passo ../../rust/moe-rt/src/perfil_seg.rs '                self.passos.fetch_add(1, Ordering::SeqCst);
' '' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-termina-sem-parede ../../rust/moe-rt/src/perfil_seg.rs '                self.parede_ns.fetch_add(agora.saturating_duration_since(ini).as_nanos().min(u128::from(u64::MAX)) as u64, Ordering::SeqCst);
' '' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-termina-nao-apaga-o-estado ../../rust/moe-rt/src/perfil_seg.rs '        }
        *l = Local::novo();
    }
}

static GLOBAL' '        }
    }
}

static GLOBAL' "$RP" 'perfil_seg::tests::sem_passo_ativo_nada_e_contado_e_passo_com_erro_descarta_a_parede_e_apaga_o_estado ... FAILED'
roda rust-seg-inicia-nao-apaga-o-estado-do-erro ../../rust/moe-rt/src/perfil_seg.rs '} else { Local::novo() };' '} else { Local { ativo: l.ativo, tipo: l.tipo, inicio: l.inicio, ultima: l.ultima } };' "$RP" 'perfil_seg::tests::sem_passo_ativo_nada_e_contado_e_passo_com_erro_descarta_a_parede_e_apaga_o_estado ... FAILED'
roda rust-seg-zera-sem-parede ../../rust/moe-rt/src/perfil_seg.rs '        self.parede_ns.store(0, Ordering::SeqCst);
' '' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-zera-sem-camadas ../../rust/moe-rt/src/perfil_seg.rs 'for c in self.ns.iter().flatten().chain(self.camadas.iter()) {' 'for c in self.ns.iter().flatten() {' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-foto-soma-so-gdn ../../rust/moe-rt/src/perfil_seg.rs 'self.ns.iter().flatten().sum()' 'self.ns[0].iter().sum()' "$RP" 'perfil_seg::tests::soma_dos_trechos_e_menor_ou_igual_a_parede_e_cada_trecho_cai_no_tipo_e_segmento_certos ... FAILED'
roda rust-seg-inicia-sem-chave-do-encadeia ../../rust/moe-rt/src/perfil_seg.rs ' && crate::encadeia::chave()? == crate::encadeia::ChaveEncadeia::On;' ';' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-seg-inicia-sem-decode ../../rust/moe-rt/src/perfil_seg.rs 'decode_com_logits && chave()?' 'chave()?' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-seg-hash-da-camada ../../rust/moe-rt/src/perfil_seg.rs 'const HASH_CAMADA_ORIGINAL: u64 = 0xcb7ef9b000fcfcd6;' 'const HASH_CAMADA_ORIGINAL: u64 = 0xcb7ef9b000fcfcd7;' "$RP" 'perfil_seg::tests::tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao ... FAILED'
roda rust-seg-hash-do-moe ../../rust/moe-rt/src/perfil_seg.rs 'const HASH_MOE_ORIGINAL: u64 = 0x59b32b2857723095;' 'const HASH_MOE_ORIGINAL: u64 = 0x59b32b2857723096;' "$RP" 'perfil_seg::tests::tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao ... FAILED'
roda rust-seg-hash-do-modelo ../../rust/moe-rt/src/perfil_seg.rs 'const HASH_MODELO_ORIGINAL: u64 = 0x595b123ed8cb9ac6;' 'const HASH_MODELO_ORIGINAL: u64 = 0x595b123ed8cb9ac7;' "$RP" 'perfil_seg::tests::tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao ... FAILED'
roda rust-marca-removida-inicia ../../rust/moe-rt/src/modelo_gpu.rs 'crate::perfil_seg::inicia(fase == Fase::Decode && com_logits).map_err(forma)?;' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-termina ../../rust/moe-rt/src/modelo_gpu.rs 'crate::perfil_seg::termina(r.is_ok());' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-embedding ../../rust/moe-rt/src/modelo_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::Embedding);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-host-camada ../../rust/moe-rt/src/modelo_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::HostCamada);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-cauda ../../rust/moe-rt/src/modelo_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::Cauda);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-tipo ../../rust/moe-rt/src/camada_gpu.rs 'crate::perfil_seg::tipo(!self.eh_gdn());' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-atn-qkv ../../rust/moe-rt/src/camada_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnQkv);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-atn-nucleo ../../rust/moe-rt/src/camada_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::AtnNucleo);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-mixer-fim ../../rust/moe-rt/src/camada_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::MixerFim);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-pos-mixer ../../rust/moe-rt/src/camada_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::PosMixer);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-host-moe ../../rust/moe-rt/src/camada_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::HostMoe);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-roteador ../../rust/moe-rt/src/moe_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::Roteador);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-topk ../../rust/moe-rt/src/moe_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::TopK);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-cache-h2d ../../rust/moe-rt/src/moe_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::CacheH2d);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-removida-s3 ../../rust/moe-rt/src/moe_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);' '' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-duplicada-s3 ../../rust/moe-rt/src/moe_gpu.rs 'crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);' 'crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);
        crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);' "$RP" 'perfil_seg::tests::cada_marca_esta_no_arquivo_e_no_numero_certo_e_nenhum_outro_uso_do_modulo_aparece_nas_fontes_dos_lancamentos ... FAILED'
roda rust-marca-no-shared ../../rust/moe-rt/src/moe_gpu.rs 'fn shared(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lanc: Lanc) -> Result<(), ErroMoeGpu> {' 'fn shared(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lanc: Lanc) -> Result<(), ErroMoeGpu> {
        crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);' "$RP" 'perfil_seg::tests::nenhuma_marca_fica_dentro_das_funcoes_do_caminho_ref_nem_dos_lancamentos ... FAILED'
roda rust-marca-no-experts ../../rust/moe-rt/src/moe_gpu.rs 'fn experts(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lote: &Lote, rot: &Roteamento, lay: LayoutExpert, lanc: Lanc) -> Result<(), ErroMoeGpu> {' 'fn experts(&self, s: &Arc<Stream>, scr: &mut MoeRascunho, lote: &Lote, rot: &Roteamento, lay: LayoutExpert, lanc: Lanc) -> Result<(), ErroMoeGpu> {
        crate::perfil_seg::marca(crate::perfil_seg::Seg::S3);' "$RP" 'perfil_seg::tests::nenhuma_marca_fica_dentro_das_funcoes_do_caminho_ref_nem_dos_lancamentos ... FAILED'
roda rust-marca-no-logits-l ../../rust/moe-rt/src/moe_gpu.rs 'pub fn logits_l(&self, s: &Arc<Stream>, lanc: Lanc, scr: &mut MoeRascunho, xn: &[f32]) -> Result<Vec<f32>, ErroMoeGpu> {' 'pub fn logits_l(&self, s: &Arc<Stream>, lanc: Lanc, scr: &mut MoeRascunho, xn: &[f32]) -> Result<Vec<f32>, ErroMoeGpu> {
        crate::perfil_seg::marca(crate::perfil_seg::Seg::Roteador);' "$RP" 'perfil_seg::tests::nenhuma_marca_fica_dentro_das_funcoes_do_caminho_ref_nem_dos_lancamentos ... FAILED'
roda rust-camada-codigo-mudou-fora-das-marcas ../../rust/moe-rt/src/camada_gpu.rs 'let lanc_mixer = if self.eh_gdn() { lanc } else { Lanc::Sync };' 'let lanc_mixer = if self.eh_gdn() { lanc } else { lanc };' "$RP" 'perfil_seg::tests::tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao ... FAILED'
roda rust-moe-codigo-mudou-fora-das-marcas ../../rust/moe-rt/src/moe_gpu.rs 'if lanc == Lanc::Async && !fx {' 'if lanc == Lanc::Async && fx {' "$RP" 'perfil_seg::tests::tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao ... FAILED'
roda rust-modelo-codigo-mudou-fora-das-marcas ../../rust/moe-rt/src/modelo_gpu.rs 'gemv_q8_sel_l(s, Lanc::Async, addr(&self.lm_head)' 'gemv_q8_sel_l(s, Lanc::Sync, addr(&self.lm_head)' "$RP" 'perfil_seg::tests::tirando_as_linhas_de_marca_camada_moe_e_modelo_sao_o_codigo_de_antes_da_instrumentacao ... FAILED'
}
J_CTRL=1
lista_controle() {
  case "$G16P_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g16p.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g16p.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' "$A" 'assert const == lit and txt in crit, (cons' ;;
    *) echo "G16P_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G16P_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g16p-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g16p: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${G16P_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-g16p: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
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
echo "mutantes-g16p: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && find mut-g16p -delete
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g16p: OK (todos detectados)"; else echo "mutantes-g16p: $NF nao detectado(s) ou sem resultado"; exit 1; fi

