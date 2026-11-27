#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU) da G16 etapa 4: cada sabotagem do Rust (encadeia.rs, moe_gpu.rs, modelo_gpu.rs, camada_gpu.rs, gdn_gpu.rs, atn_gpu.rs, q8_gpu.rs, gemv_despacho.rs: os 20 testes puros de encadeia::tests), de janela-g16s.sh, lanca-g16s.sh, compila-g16s.sh e analisa-g16s.py tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g16s (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU. TMPDIR dos autotestes = <copia>/tmp (nunca /tmp).
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere. Os mutantes de Rust compilam e rodam os testes puros (so no Debian, com CARGO_TARGET_DIR proprio fora de /tmp).
# Oraculos estreitos: cada mutante espera o TEXTO da verificacao que prova a causa (a mensagem do ok/ko ou da asserção), nao so um codigo de saida. G16S_MUT_SO e um glob do nome (sem '|').
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g16s"
CT=${G16S_MUT_CARGO_TARGET:-${HOME:?}/.cache/cargo-target/g16s-mut}   # alvo do cargo dos mutantes de Rust (fora de /tmp)
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G16S_MUT_JOBS:-4}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
[[ "${G16S_MUT_TETO:-1500}" =~ ^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: G16S_MUT_TETO invalido '${G16S_MUT_TETO}' (inteiro positivo; 0 desligaria o timeout)"; exit 2; }
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G16S_MUT_SO_CONTROLE=texto|preparo|morte roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G16S_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G16S_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G16S_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${G16S_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && export TMPDIR="$M/tmp" && timeout -k 10 "${G16S_MUT_TETO:-1500}" bash -c "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
  case "$1" in ${G16S_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. G16S_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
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
J="G16S_SEM_COMPILACAO=1 ./test-janela-g16s.sh"
A="python3 -I analisa-g16s.py autoteste"
RS="cd ../../rust/moe-rt && CARGO_TARGET_DIR=$CT CARGO_BUILD_JOBS=6 CUDA_VISIBLE_DEVICES= cargo test --release --offline --lib encadeia::tests"   # testes puros do encadeia (22), so no Debian
RP="${RS%encadeia::tests} perfil_seg::tests"
RE="${RS%encadeia::tests} event_profile::tests"   # testes puros dos eventos por kernel (25), so no Debian
RT="${RS%--lib encadeia::tests}--test g16s_separa_gpu"   # testes do harness de GPU da separacao (so o de fontes roda sem GPU)
lista() {
roda placa-sem-memoria janela-g16s.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" 'FALHA placa mem'
roda placa-sem-capacidade janela-g16s.sh 'RTX 5090, 12\.0, [0-9]+$' 'RTX 5090, [0-9.]+, [0-9]+$' "$J" 'FALHA placa cc'
roda vazia-sempre-vazia janela-g16s.sh '[ -z "$(printf '"'"'%s'"'"' "$1" | tr -d '"'"'[:space:]'"'"')" ]' 'true' "$J" 'FALHA ocupada'
roda i6-sempre-verdadeiro janela-g16s.sh 'i6_lastro() { grep -q "${2:-g16s_integra}" "$1" 2>/dev/null; }' 'i6_lastro() { true; }' "$J" 'FALHA I6 lastro sem'
roda i6-ignora-o-nome janela-g16s.sh 'grep -q "${2:-g16s_integra}" "$1"' 'grep -q "g16s_integra" "$1"' "$J" 'FALHA I6 seguranca com'
roda veredito-reprova-vira-sem-prova janela-g16s.sh '  if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi
' '' "$J" 'FALHA veredito reprova'
roda veredito-ignora-rc janela-g16s.sh '[ "$2" = 0 ] && grep -q '"'"'^VEREDITO: PASSA'"'"'' 'grep -q '"'"'^VEREDITO: PASSA'"'"'' "$J" 'FALHA veredito rc124'
roda veredito-sem-ignorado janela-g16s.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'VRAM-VIOLACAO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito ignorado com PASSA'
roda veredito-sem-violacao janela-g16s.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'IGNORADO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito violacao'
roda limpa-sem-home janela-g16s.sh '-e '"'"'s#/home/[^/ ]+#/<home>#g'"'"' ' '' "$J" 'FALHA limpa'
roda limpa-sem-uuid janela-g16s.sh '-e '"'"'s/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g'"'"' ' '' "$J" 'FALHA limpa'
roda teto-sem-maximo janela-g16s.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" 'FALHA teto'
roda binario-nao-unico janela-g16s.sh '  [ "$n" = 1 ] || return 1
  printf' '  true
  printf' "$J" 'FALHA acha_binario 2'
roda binario-nao-executavel janela-g16s.sh '[ -f "$f" ] && [ -x "$f" ] || continue' '[ -f "$f" ] || continue' "$J" 'FALHA acha_binario nx'
roda binario-aceita-extensao janela-g16s.sh '    case ${f##*/} in *.*) continue;; esac
' '' "$J" 'FALHA acha_binario 1'
roda tabelas-aceita-so-cabecalho janela-g16s.sh '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 2 ] || return 1' '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 1 ] || return 1' "$J" 'FALHA tabelas_ok so cabecalho'
roda tabelas-seg-sem-contar-linhas janela-g16s.sh '"$p.seg.tsv")" = $((esp * 20))' '"$p.seg.tsv")" = $((esp * 19))' "$J" 'FALHA tabelas_ok 34'
roda tabelas-seg-pedido-fora-do-roteiro janela-g16s.sh '[ "$(awk -F'"'"'\t'"'"' -v e="$esp" '"'"'NR>1 && ($1 !~ /^[0-9]+$/ || $1 < 1 || $1 > e) {c++} END {print c+0}'"'"' "$p.seg.tsv")" = 0 ] || return 1' 'true' "$J" 'FALHA tabelas_ok seg 999'
roda tabelas-sem-segmentos-gravados janela-g16s.sh ' segmentos_gravados:20 stages_recorded' ' stages_recorded' "$J" 'FALHA tabelas_ok sem segmentos_gravados'
roda tabelas-segmentos-gravados-qualquer janela-g16s.sh 'pedidos:$esp segmentos_gravados:20 stages_recorded' 'pedidos:$esp segmentos_gravados:19 stages_recorded' "$J" 'FALHA tabelas_ok 34'
roda tabelas-sem-etapas-gravadas janela-g16s.sh ' stages_recorded:11; do' '; do' "$J" 'FALHA tabelas_ok sem stages_recorded'
roda tabelas-etapas-gravadas-qualquer janela-g16s.sh 'stages_recorded:11; do' 'stages_recorded:10; do' "$J" 'FALHA tabelas_ok 34'
roda tabelas-evt-sem-contar-linhas janela-g16s.sh '"$p.evt.tsv")" = $((esp * 11))' '"$p.evt.tsv")" = $((esp * 10))' "$J" 'FALHA tabelas_ok 34'
roda tabelas-evt-pedido-fora-do-roteiro janela-g16s.sh '$1 > e) {c++} END {print c+0}'"'"' "$p.evt.tsv")" = 0 ] || return 1' '$1 > e) {c++} END {print c+0}'"'"' "$p.evt.tsv")" = 0 ] || true' "$J" 'FALHA tabelas_ok evt 999'
roda ambiente-herda-perfil-evt janela-g16s.sh '-u LASTRO_EVENT_PROFILE ' '' "$J" 'FALHA janela-g16s nao remove LASTRO_EVENT_PROFILE'
roda validade-sem-hash-da-tabela-de-eventos janela-g16s.sh '[ -f "$SAIDA/g16s.evt.tsv" ] && echo "evt_sha256=$(sha256sum "$SAIDA/g16s.evt.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade do produtor real ilegivel'
roda compila-sem-testes-do-perfil-evt compila-g16s.sh 'exige "testes dos eventos por kernel (chave, contadores, fila, guardas de fonte)" 25 25 "" --lib event_profile::tests
' '' "$J" 'FALHA compila-g16s: etapas'
roda compila-contagem-perfil-evt-errada compila-g16s.sh 'guardas de fonte)" 25 25' 'guardas de fonte)" 24 25' "$J" 'FALHA compila-g16s: etapas'
roda tabelas-sem-pedidos-declarados janela-g16s.sh 'fios:3 pedidos:$esp ' 'fios:3 ' "$J" 'FALHA tabelas_ok sem pedidos'
roda pedidos-esperados-errado janela-g16s.sh 'npedidos=34' 'npedidos=35' "$J" 'FALHA janela falsa a'
roda ambiente-herda-perfil-seg janela-g16s.sh '-u LASTRO_PERFIL_SEG ' '' "$J" 'FALHA janela-g16s nao remove LASTRO_PERFIL_SEG'
roda validade-sem-hash-da-tabela-de-segmentos janela-g16s.sh '[ -f "$SAIDA/g16s.seg.tsv" ] && echo "seg_sha256=$(sha256sum "$SAIDA/g16s.seg.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade do produtor real ilegivel'
roda compila-sem-puros-do-g16s compila-g16s.sh 'exige "testes puros do g16s_integra" 20 17 "" --test g16s_integra
' '' "$J" 'FALHA compila-g16s: etapas'
roda compila-contagem-puros-g16s-errada compila-g16s.sh '"testes puros do g16s_integra" 20 17' '"testes puros do g16s_integra" 20 16' "$J" 'FALHA compila-g16s: etapas'
roda compila-sem-testes-do-perfil-seg compila-g16s.sh 'exige "testes do perfil por segmento (chave, contadores, guardas de fonte)" 10 10 "" --lib perfil_seg::tests
' '' "$J" 'FALHA compila-g16s: etapas'
roda compila-contagem-perfil-seg-errada compila-g16s.sh 'guardas de fonte)" 10 10' 'guardas de fonte)" 9 10' "$J" 'FALHA compila-g16s: etapas'
roda dump-no-lugar-errado janela-g16s.sh 'DUMP_SHA="$RAIZ/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"' 'DUMP_SHA="$AQUI/DUMP-AB.sha256"' "$J" 'FALHA janela falsa a'
roda dump-nao-confere-nao-recusa janela-g16s.sh '2>&1 || recusa "os dumps do G-1' '2>&1 || true "os dumps do G-1' "$J" 'FALHA janela dump adulterado'
roda ambiente-herda-encadeia janela-g16s.sh '-u LASTRO_ENCADEIA ' '' "$J" 'FALHA janela-g16s nao remove LASTRO_ENCADEIA'
roda estado-sempre-valida janela-g16s.sh '[ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' 'est=VALIDA' "$J" 'FALHA validade'
roda estado-valida-sem-seguranca janela-g16s.sh ' && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' ' && est=VALIDA' "$J" 'FALHA validade (valida-sem-seguranca)'
roda validade-sem-campo-seguranca janela-g16s.sh '; echo "seguranca=${SEG_FINAL:-ausente}"' '' "$J" 'FALHA validade do produtor real ilegivel'
roda seguranca-etapa-removida janela-g16s.sh 'estagio_seguranca
[ "$SEG_FINAL" = OK ] && estagio_integra' 'SEG_FINAL=OK
estagio_integra' "$J" 'FALHA janela falsa a: seguranca'
roda seguranca-medidas-rodam-apos-falha janela-g16s.sh '[ "$SEG_FINAL" = OK ] && estagio_integra' 'estagio_integra' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-nao-rc3 janela-g16s.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then VEREDITO_FINAL="SEM PROVA";' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-sem-sem-prova janela-g16s.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then RC=3;' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-veredito-aceita-zero janela-g16s.sh 'grep -Eqx "running $n tests?" "$1" && ' '' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-ignora-rc janela-g16s.sh 'if [ "$2" = 0 ] && grep -Eqx "running $n tests?"' 'if grep -Eqx "running $n tests?"' "$J" 'FALHA seguranca rc'
roda seguranca-veredito-aceita-ignorado janela-g16s.sh '; 0 ignored; 0 measured; $4 filtered out" "$1" && !' '; [0-9]* ignored; 0 measured; $4 filtered out" "$1" && !' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-aceita-texto-ignorado janela-g16s.sh ''"'"'IGNORADO|SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' ''"'"'SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' "$J" 'FALHA seguranca IGNORADO texto'
roda seguranca-veredito-n-nao-numerico janela-g16s.sh '[[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo FALHA; return; }' '' "$J" 'FALHA seguranca esperado 0'
roda seguranca-n-errado janela-g16s.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=3; TETO_SEG=300' "$J" 'FALHA janela-g16s: N_SEG/TETO_SEG'
roda seguranca-teto-maior janela-g16s.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=4; TETO_SEG=840' "$J" 'FALHA janela-g16s: N_SEG/TETO_SEG'
roda seguranca-lista-nao-confere janela-g16s.sh '[ "$N_LISTA_SEG" = "$N_SEG" ] || recusa' 'true || recusa' "$J" 'FALHA janela slista'
roda seguranca-i6-nao-invalida janela-g16s.sh 'NAO apareceu na lista da placa"; v=FALHA; fi
  registra "G16S seguranca veredito' 'NAO apareceu na lista da placa"; fi
  registra "G16S seguranca veredito' "$J" 'FALHA janela falsa (si6)'
roda seguranca-sem-checar-filtrados janela-g16s.sh '; 0 measured; $4 filtered out" "$1"' '; 0 measured; [0-9]* filtered out" "$1"' "$J" 'FALHA seguranca filtrados'
roda seguranca-lista-sem-filtro janela-g16s.sh 'N_LISTA_SEG=$(lista_seguranca "$BINS" "$FILTRO_SEG")' 'N_LISTA_SEG=$(lista_seguranca "$BINS" "")' "$J" 'FALHA janela falsa a'
roda seguranca-funcao-ignora-filtro janela-g16s.sh '  "$1" $2 --ignored --list 2>/dev/null' '  "$1" --ignored --list 2>/dev/null' "$J" 'FALHA janela falsa a'
roda seguranca-exec-sem-filtro janela-g16s.sh '"$BINS" "~$FILTRO_SEG" "$BRUTO/seguranca"' '"$BINS" "-" "$BRUTO/seguranca"' "$J" 'FALHA janela falsa a'
roda seguranca-exec-filtro-exato janela-g16s.sh 'case "$3" in "~"?*) filtro=("${3#\~}");; esac' 'case "$3" in "~"?*) filtro=("${3#\~}" --exact);; esac' "$J" 'FALHA janela falsa a'
roda seguranca-sem-binario-no-marcador janela-g16s.sh 'echo "$BIN_SHA"; echo "$BINS_SHA"; echo "$BIN_SEP_SHA"; })" = "$(cat' 'echo "$BIN_SHA"; })" = "$(cat' "$J" 'FALHA janela falsa a'
roda seguranca-rc-nao-lido janela-g16s.sh '  v=$(veredito_seguranca "$out" "$rc" "$N_SEG" "$N_FILT_SEG")' '  v=$(veredito_seguranca "$out" 0 "$N_SEG" "$N_FILT_SEG")' "$J" 'FALHA janela falsa (srcruim)'
roda validade-cabecalho-do-ab janela-g16s.sh 'echo "G16S-VALIDADE v1"' 'echo "AB-VALIDADE v1"' "$J" 'FALHA validade do produtor real ilegivel'
roda validade-sem-hash-do-resumo janela-g16s.sh '[ -f "$SAIDA/g16s.resumo.tsv" ] && echo "resumo_sha256=$(sha256sum "$SAIDA/g16s.resumo.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade'
roda fim-interrompida-nao-registra janela-g16s.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" 'FALHA saneamento (fim-interrompida)'
roda saneamento-sem-rc janela-g16s.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" 'FALHA saneamento (sane-rc0)'
roda cleanup-sem-rc janela-g16s.sh '(pids:$PENDENTES)"; [ "$rc" -ne 0 ] || rc=4; }' '(pids:$PENDENTES)"; }' "$J" 'FALHA falha de cleanup (exit-rc0)'
roda marcador-nao-confere janela-g16s.sh '= "$(cat "$SAIDA/.preflight-ok")" ] || recusa' '!= "" ] || recusa' "$J" 'FALHA janela marcador binario'
roda log-preexistente-nao-recusa janela-g16s.sh '  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe' '  true || { echo "RECUSADO: o log ja existe' "$J" 'FALHA janela pre-existente'
roda congelado-nao-confere janela-g16s.sh '>> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere' '>> "$LOG" 2>&1 || true "CONGELADO.sha256 nao confere' "$J" 'FALHA janela congelado'
roda i6-nao-invalida janela-g16s.sh '[ "$v" != VALIDO ] || v="SEM PROVA"; fi' 'true; fi' "$J" 'FALHA janela falsa c'
roda tabelas-nao-conferidas janela-g16s.sh 'if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos"; then' 'if false; then' "$J" 'FALHA janela falsa g'
roda estagio-falho-nao-rc3 janela-g16s.sh '  [ "$v" = VALIDO ] || RC=3' '  true' "$J" 'FALHA janela falsa b'
roda nao-mata-descendente janela-g16s.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" 'FALHA descendente que sobra'
roda compila-contagem-errada compila-g16s.sh '(chave, pre-requisitos, esperas, Pendencia)" 22 22' '(chave, pre-requisitos, esperas, Pendencia)" 21 22' "$J" 'FALHA compila-g16s: etapas'
roda compila-sem-binario-unico-do-encadeia-gpu compila-g16s.sh 'for alvo in g16s_integra g16s_separa_gpu encadeia_gpu; do' 'for alvo in g16s_integra g16s_separa_gpu; do' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda compila-sem-puros-do-encadeia-gpu compila-g16s.sh 'exige "testes puros do encadeia_gpu" 16 10 "" --test encadeia_gpu
' '' "$J" 'FALHA compila-g16s: etapas'
roda compila-sem-cubin-denso compila-g16s.sh '"cubin ok: 9 " --test microbench_g8' '"cubin ok: 8 " --test microbench_g8' "$J" 'FALHA compila-g16s: etapas'
roda compila-sem-tileiras compila-g16s.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" 'FALHA compila-b sem LASTRO_EXIGE_TILEIRAS'
roda compila-aceita-zero-testes compila-g16s.sh '"^test result: ok\. $np passed; 0 failed"' '"^test result: ok\. "' "$J" 'FALHA exige: zero passando'
roda compila-sem-checar-contagem compila-g16s.sh 'printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && ' '' "$J" 'FALHA exige: contagem do running'
roda compila-sem-linha-extra compila-g16s.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" 'FALHA exige: sem cubin ok'
roda compila-sem-binario-unico compila-g16s.sh '  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario' '  true || { echo "FALHA: esperado exatamente um binario' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda lanca-lista-sem-um-caminho lanca-g16s.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g16s.sh)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-as-fontes lanca-g16s.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-o-teste lanca-g16s.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v g16s_integra.rs)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-sem-o-proprio-manifesto lanca-g16s.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-extrai-sem-substituir lanca-g16s.sh '-xmf -' '-xmkf -' "$J" 'FALHA lanca: extracao remota'
roda lanca-teto-do-envelope lanca-g16s.sh '--dry-run --teto 1060' '--dry-run --teto 780' "$J" 'FALHA lanca dry-run'
roda lanca-caminho-absoluto lanca-g16s.sh 'case "${!v}" in /*|*..*' 'case "${!v}" in *..*' "$J" 'FALHA lanca caminho'
roda analisador-overhead-max analisa-g16s.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-disp analisa-g16s.py 'DISP = 0.05 ' 'DISP = 0.06 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-tol-soma analisa-g16s.py 'TOL_SUM_NS = 1000 ' 'TOL_SUM_NS = 1001 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-tol-ident analisa-g16s.py 'TOL_IDENT_NS = 25 ' 'TOL_IDENT_NS = 26 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-kernels-min analisa-g16s.py 'KERNELS_MIN = Fraction(1, 2)' 'KERNELS_MIN = Fraction(51, 100)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-dominante analisa-g16s.py 'DOMINANTE = 0.08 ' 'DOMINANTE = 0.07 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-teto-vram analisa-g16s.py 'TETO_NOMINAL = 12 * 1024 ** 3 ' 'TETO_NOMINAL = 13 * 1024 ** 3 ' "$A" 'assert CRUZ_L2 == 2\.0e-6 and CRUZ_ABS == 2\.8371810914e-05 and TETO_NOM'
roda analisador-fios analisa-g16s.py 'FIOS = 3
' 'FIOS = 4
' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-camadas analisa-g16s.py 'CAMADAS = 40
' 'CAMADAS = 41
' "$A" 'assert (CAMADAS, ATENCAO, GDN) == (40, 10, 30), (CAMADAS, ATENCAO, GDN'
roda analisador-atencao analisa-g16s.py 'ATENCAO = 10
' 'ATENCAO = 11
' "$A" 'assert (CAMADAS, ATENCAO, GDN) == (40, 10, 30), (CAMADAS, ATENCAO, GDN'
roda analisador-eventos-por-camada analisa-g16s.py 'EV_PER_LAYER = 2 * NET ' 'EV_PER_LAYER = NET ' "$A" 'assert NET == 11 == len(set(STAGES)) and EV_PER_LAYER == 22'
roda analisador-alvo-so-p2 analisa-g16s.py 'ALVO_PROMPTS = ("p2", "p4") ' 'ALVO_PROMPTS = ("p2",) ' "$A" 'assert "  decisao em p2 e p4 (medidas com e fila;" in txt'
roda analisador-nada-exclusivo analisa-g16s.py 'if max(Gp / W, L / W, O / W) <= lim:' 'if max(Gp / W, L / W, O / W) < lim:' "$A" 'assert classify(8 \* BIG + 1, 0, 0, 8 \* BIG + 1, 100 \* BIG) == "KERNELS"'
roda analisador-nada-em-float analisa-g16s.py 'if max(Gp / W, L / W, O / W) <= lim:' 'if max(float(Gp / W), float(L / W), float(O / W)) <= float(lim):' "$A" 'assert classify(8 \* BIG + 1, 0, 0, 8 \* BIG + 1, 100 \* BIG) == "KERNELS"'
roda analisador-nada-so-kernels analisa-g16s.py 'if max(Gp / W, L / W, O / W) <= lim:' 'if Gp / W <= lim:' "$A" 'assert classify(30, 200, 10, 240, W) == "LANCAMENTO"'
roda analisador-kernels-exclusivo analisa-g16s.py 'if Gp >= KERNELS_MIN * P:' 'if Gp > KERNELS_MIN * P:' "$A" 'assert classify(10 \* BIG, 5 \* BIG, 5 \* BIG + 1, 20 \* BIG + 1, 50 \* BIG) == "HOST"'
roda analisador-kernels-em-float analisa-g16s.py 'if Gp >= KERNELS_MIN * P:' 'if float(Gp) / float(P) >= 0.5:' "$A" 'assert classify(10 \* BIG, 5 \* BIG, 5 \* BIG + 1, 20 \* BIG + 1, 50 \* BIG) == "HOST"'
roda analisador-maior-exclusivo analisa-g16s.py 'if m / W <= lim:' 'if m / W < lim:' "$A" 'assert classify(70, 40, 30, 150, W) == "NADA"'
roda analisador-lancamento-exclusivo analisa-g16s.py 'return "LANCAMENTO" if L >= O else "HOST"' 'return "LANCAMENTO" if L > O else "HOST"' "$A" 'assert classify(100, 150, 150, 400, W) == "LANCAMENTO"'
roda analisador-fora-sem-piso analisa-g16s.py 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)' 'L, O = SP - Gp, P - SP' "$A" 'assert r\.startswith("VALIDA") and "nao e tempo do host, e o que sobra do span da via com depois do kernel puro): 0\.00%" in txt_'
roda analisador-overhead-inclusivo analisa-g16s.py 'if over[c] > fr(OVERHEAD_MAX)]' 'if over[c] >= fr(OVERHEAD_MAX)]' "$A" 'assert cl(ms={\*\*msv("sem", 10\.1), \*\*msv("com", 10\.403)})\.startswith("V'
roda analisador-overhead-so-p2 analisa-g16s.py 'for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]' 'for c in PEQUENOS[:1] if over[c] > fr(OVERHEAD_MAX)]' "$A" 'assert cl(ms=ms)\.startswith("SEM PROVA (os proprios eventos"), c'
roda analisador-overhead-em-float analisa-g16s.py 'for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]' 'for c in PEQUENOS if float(med[(c, "com")]) / float(med[(c, "sem")]) - 1 > OVERHEAD_MAX]' "$A" 'assert cl(ms={\*\*msv("sem", 10\.1), \*\*msv("com", 10\.403)})\.startswith("V'
roda analisador-overhead-invertido analisa-g16s.py 'over = {c: med[(c, "com")] / med[(c, "sem")] - 1 for c in PEQUENOS}' 'over = {c: med[(c, "sem")] / med[(c, "com")] - 1 for c in PEQUENOS}' "$A" 'r = cl(over=0\.031); assert r\.startswith("SEM PROVA (os proprios evento'
roda analisador-disp-ignorada analisa-g16s.py 'if abs(ms[0] - ms[1]) / media > fr(DISP):' 'if False:' "$A" 'assert cl(ms={a_: 9\.7499, b_: 10\.2501})\.startswith("SEM PROVA (janela '
roda analisador-disp-inclusiva analisa-g16s.py 'if abs(ms[0] - ms[1]) / media > fr(DISP):' 'if abs(ms[0] - ms[1]) / media >= fr(DISP):' "$A" 'assert cl(ms={a_: 9\.75, b_: 10\.25})\.startswith("VALIDA"), (via, c)'
roda analisador-soma-inclusiva analisa-g16s.py 'if G + F > P + TOL_SUM_NS * cam:' 'if G + F >= P + TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-soma-ignorada analisa-g16s.py 'if G + F > P + TOL_SUM_NS * cam:' 'if False:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-ident-inclusiva analisa-g16s.py 'if abs(SP - (G + F)) > TOL_IDENT_NS * cam:' 'if abs(SP - (G + F)) >= TOL_IDENT_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, sp, esperado, r)'
roda analisador-ident-so-um-lado analisa-g16s.py 'if abs(SP - (G + F)) > TOL_IDENT_NS * cam:' 'if SP - (G + F) > TOL_IDENT_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, sp, esperado, r)'
roda analisador-parede-acima-do-cronometro analisa-g16s.py 'if P > nsd[("gdn", "s3")] + nsd[("atn", "s3")]:' 'if P > nsd[("gdn", "s3")] + nsd[("atn", "s3")] + 1000:' "$A" 'r = cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 4}); assert r\.'
roda analisador-parede-cronometro-inclusiva analisa-g16s.py 'if P > nsd[("gdn", "s3")] + nsd[("atn", "s3")]:' 'if P >= nsd[("gdn", "s3")] + nsd[("atn", "s3")]:' "$A" 'assert cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 5})\.startsw'
roda analisador-parede-acima-do-harness analisa-g16s.py 'if ext is None or P > ext:' 'if ext is None:' "$A" 'r = cl(cam={(ic, "evt_s3_wall_ns"): ext + 1000}, seg={\*\*all1, (ic, '
roda analisador-eventos-perdidos-aceitos analisa-g16s.py 'if (reg, res, per) != (esp, esp, 0):' 'if False:' "$A" 'r = cl(cam={(ic, campo): valor}); assert r\.startswith("SEM PROVA (even'
roda analisador-etapa-sem-lancamento analisa-g16s.py 'if q != cam:' 'if False:' "$A" 'assert r\.startswith("SEM PROVA (eventos:") and "lancamentos" in r, (e,'
roda analisador-etapa-sem-tempo analisa-g16s.py 'if g == 0:' 'if False:' "$A" 'assert r\.startswith("SEM PROVA (eventos:") and "sem nenhum tempo" in r'
roda analisador-primeira-folga analisa-g16s.py 'if k == 0 and f != 0:' 'if False:' "$A" 'r = decide(r_, p_, s_, e_)\[0\]; assert r\.startswith("SEM PROVA (eventos'
roda analisador-validade-sem-evt-sha analisa-g16s.py ' or v["evt_sha256"] != sha_evt:' ':' "$A" 'assert decide_com_validade(r_, p_, s_, e_, t, "a", "b", "c", "d")\[0\]\.s'
roda analisador-validade-contraditoria analisa-g16s.py 'if v["rc"] != "0" or v["veredito"] != "VALIDO" or v["seguranca"] != "OK":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, s_, e_, t, "a", "b", "c", "d")\[0\]\.s'
roda analisador-validade-cabecalho analisa-g16s.py 'VALIDADE_CAB = "G16S-VALIDADE v1"' 'VALIDADE_CAB = "AB-VALIDADE v1"' "$A" 'assert VALIDADE_CAB == "G16S-VALIDADE v1" and VALIDADE_CAMPOS == ("est'
roda analisador-validade-reprova-ignorada analisa-g16s.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, s_, e_, val(estado="INVALIDA", rc="'
roda analisador-validade-sem-bloqueio-de-seguranca analisa-g16s.py '    if v["seguranca"] != "OK":
        return f"SEM PROVA (etapa' '    if False:
        return f"SEM PROVA (etapa' "$A" 'assert decide_com_validade(r_, p_, s_, e_, val(estado="INVALIDA", rc="'
roda analisador-envoltorio-fraco analisa-g16s.py '        return decide_interno(resumo, passos, seg, evt)
    except Exception as e:' '        return decide_interno(resumo, passos, seg, evt)
    except ZeroDivisionError as e:' "$A" 'TypeError: '"'"'NoneType'"'"' object is not iterable'
roda analisador-vram-sem-teto analisa-g16s.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" 'assert cl(pico=TETO_NOMINAL + 1)\.startswith("REPROVA (VRAM") and cl(pi'
roda analisador-vram-teto-exclusivo analisa-g16s.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if float(geral["vram_pico_processo"]) >= TETO_NOMINAL:' "$A" 'assert cl(pico=TETO_NOMINAL + 1)\.startswith("REPROVA (VRAM") and cl(pi'
roda analisador-eventos-antes-da-corretude analisa-g16s.py '    ok, motivos = corretude(pedidos, ps)
' '    erro = events_resolved(pedidos, ev)
    if erro:
        return f"SEM PROVA ({erro})", []
    ok, motivos = corretude(pedidos, ps)
' "$A" 'r = cl(cam={(ic, campo): valor}); assert r\.startswith("SEM PROVA (even'
roda analisador-estrutura-sem-eventos analisa-g16s.py '    if set(ev) != set(range(1, len(ROTEIRO) + 1)):' '    if False:' "$A" 'assert decide(\*sint(evcol=f))\[0\]\.startswith("SEM PROVA"), f'
roda analisador-corretude-hash-ignorado analisa-g16s.py 'if d["logits_hash"] != ref_hash:' 'if False:' "$A" 'r = cl(hashes={i: "ffffffffffffffff"}); assert r\.startswith("REPROVA ('
roda analisador-envoltorio-validade-fraco analisa-g16s.py '        return decide_com_validade_interno(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura)
    except Exception as e:' '        return decide_com_validade_interno(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura)
    except ZeroDivisionError as e:' "$A" 'AttributeError: '"'"'int'"'"' object has no attribute '"'"'splitlines'"'"''
roda rust-evt-chave-padrao-on ../../rust/moe-rt/src/event_profile.rs '        None => Ok(EventProfileKey::Off),' '        None => Ok(EventProfileKey::On),' "$RE" 'event_profile::tests::missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error ... FAILED'
roda rust-evt-chave-aceita-maiuscula ../../rust/moe-rt/src/event_profile.rs '        "on" => Ok(EventProfileKey::On),' '        "on" | "ON" => Ok(EventProfileKey::On),' "$RE" 'event_profile::tests::missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error ... FAILED'
roda rust-evt-chave-invalida-aceita ../../rust/moe-rt/src/event_profile.rs '        other => Err(format!("LASTRO_EVENT_PROFILE invalid '"'"'{other}'"'"' (use off, on or queue)")),' '        _ => Ok(EventProfileKey::Off),' "$RE" 'event_profile::tests::missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error ... FAILED'
roda rust-evt-resolve-sem-compare-exchange ../../rust/moe-rt/src/event_profile.rs '    let current = match cell.compare_exchange(E_UNSET, new, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => new,
        Err(other) => other,
    };' '    cell.store(new, Ordering::SeqCst);
    let current = new;' "$RE" 'event_profile::tests::resolve_publishes_once_and_the_environment_only_counts_on_the_first_read ... FAILED'
roda rust-evt-liga-sem-encadeia ../../rust/moe-rt/src/event_profile.rs 'decode_with_logits && evt != EventProfileKey::Off && chain_on' 'decode_with_logits && evt != EventProfileKey::Off' "$RE" 'event_profile::tests::turns_on_only_with_key_on_chain_on_and_decode_with_logits ... FAILED'
roda rust-evt-liga-sem-decode ../../rust/moe-rt/src/event_profile.rs 'decode_with_logits && evt != EventProfileKey::Off && chain_on' 'evt != EventProfileKey::Off && chain_on' "$RE" 'event_profile::tests::turns_on_only_with_key_on_chain_on_and_decode_with_logits ... FAILED'
roda rust-evt-nome-trocado ../../rust/moe-rt/src/event_profile.rs '"exp_gate_up", "exp_silu",' '"exp_silu", "exp_gate_up",' "$RE" 'event_profile::tests::stage_table_has_eleven_unique_names_in_enum_order ... FAILED'
roda rust-evt-gpu-nao-soma ../../rust/moe-rt/src/event_profile.rs 'self.gpu_ns[e].fetch_add(ns, Ordering::SeqCst);' 'self.gpu_ns[e].fetch_add(ns + 1, Ordering::SeqCst);' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-lanc-nao-conta ../../rust/moe-rt/src/event_profile.rs '                            self.launches[e].fetch_add(1, Ordering::SeqCst);
' '' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-resolvidos-um ../../rust/moe-rt/src/event_profile.rs 'self.resolved.fetch_add(2, Ordering::SeqCst);' 'self.resolved.fetch_add(1, Ordering::SeqCst);' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-folga-do-intervalo-errado ../../rust/moe-rt/src/event_profile.rs 'match el(p, i).ok().and_then(ns_from_ms) {' 'match el(p, f).ok().and_then(ns_from_ms) {' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-folga-perdida-nao-conta ../../rust/moe-rt/src/event_profile.rs '                                    None => self.lose(1),
                                }
                            }
                            first_start' '                                    None => {}
                                }
                            }
                            first_start' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-par-ilegivel-perde-um ../../rust/moe-rt/src/event_profile.rs '                        None => self.lose(2),' '                        None => self.lose(1),' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-evento-sem-par-nao-perde ../../rust/moe-rt/src/event_profile.rs '                    self.recorded.fetch_add(1, Ordering::SeqCst);
                    self.lose(1);' '                    self.recorded.fetch_add(1, Ordering::SeqCst);' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-span-nao-soma ../../rust/moe-rt/src/event_profile.rs '                    self.span_ns.fetch_add(s, Ordering::SeqCst);' '                    let _ = s;' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-camada-nao-conta ../../rust/moe-rt/src/event_profile.rs '        self.layers.fetch_add(1, Ordering::SeqCst);
        self.wall_ns' '        self.wall_ns' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-parede-nao-soma ../../rust/moe-rt/src/event_profile.rs '        self.wall_ns.fetch_add(wall_ns, Ordering::SeqCst);' '        let _ = wall_ns;' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-ms-trunca ../../rust/moe-rt/src/event_profile.rs '(f64::from(ms) * 1e6).round() as u64' '(f64::from(ms) * 1e6).floor() as u64' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-ms-aceita-negativo ../../rust/moe-rt/src/event_profile.rs 'if ms.is_finite() && ms >= 0.0 {' 'if ms.is_finite() {' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-termina-conta-erro ../../rust/moe-rt/src/event_profile.rs '        if l.active && ok {' '        if l.active {' "$RE" 'event_profile::tests::end_step_only_counts_an_active_error_free_step_and_always_clears_the_state ... FAILED'
roda rust-evt-termina-sem-ativo ../../rust/moe-rt/src/event_profile.rs '        if l.active && ok {' '        if ok {' "$RE" 'event_profile::tests::end_step_only_counts_an_active_error_free_step_and_always_clears_the_state ... FAILED'
roda rust-evt-termina-nao-apaga-o-estado ../../rust/moe-rt/src/event_profile.rs '        *l = Local::new();
    });
}

/// Abre' '    });
}

/// Abre' "$RE" 'event_profile::tests::end_step_only_counts_an_active_error_free_step_and_always_clears_the_state ... FAILED'
roda rust-evt-fim-usa-slot-do-ini ../../rust/moe-rt/src/event_profile.rs '    record(s, slot_after(e));' '    record(s, slot_before(e));' "$RE" 'event_profile::tests::before_records_the_before_slot_and_after_the_after_slot_of_the_same_stage ... FAILED'
roda rust-evt-ini-usa-slot-do-fim ../../rust/moe-rt/src/event_profile.rs '    record(s, slot_before(e));' '    record(s, slot_after(e));' "$RE" 'event_profile::tests::before_records_the_before_slot_and_after_the_after_slot_of_the_same_stage ... FAILED'
roda rust-evt-slot-fim-sem-mais-um ../../rust/moe-rt/src/event_profile.rs '    2 * e as usize + 1
}' '    2 * e as usize
}' "$RE" 'event_profile::tests::before_and_after_slots_cover_the_22_events_without_repeating_and_after_follows_before ... FAILED'
roda rust-evt-slot-ini-deslocado ../../rust/moe-rt/src/event_profile.rs 'const fn slot_before(e: Stage) -> usize {
    2 * e as usize' 'const fn slot_before(e: Stage) -> usize {
    2 * e as usize + 2' "$RE" 'event_profile::tests::before_and_after_slots_cover_the_22_events_without_repeating_and_after_follows_before ... FAILED'
roda rust-evt-fonte-sem-fecha ../../rust/moe-rt/src/moe_gpu.rs '        crate::event_profile::close_layer();
' '' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-evt-fonte-sem-abre ../../rust/moe-rt/src/moe_gpu.rs '        crate::event_profile::open_layer();
' '' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-evt-fonte-fim-vira-ini ../../rust/moe-rt/src/moe_gpu.rs '        crate::event_profile::after(s, crate::event_profile::Stage::Sum);' '        crate::event_profile::before(s, crate::event_profile::Stage::Sum);' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-fonte-etapa-trocada ../../rust/moe-rt/src/moe_gpu.rs '            crate::event_profile::before(s, crate::event_profile::Stage::ShUp);' '            crate::event_profile::before(s, crate::event_profile::Stage::ShSilu);' "$RE" 'event_profile::tests::[a-z_]* \.\.\. FAILED'
roda rust-evt-fonte-modelo-sem-termina ../../rust/moe-rt/src/modelo_gpu.rs '        crate::event_profile::end_step(r.is_ok());
' '' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-evt-fonte-grade-codigo-alterado ../../rust/moe-rt/src/experts_grade.rs 'pub const N_EXPERTS_GRADE: usize = 8;' 'pub const N_EXPERTS_GRADE: usize = 9;' "$RE" 'event_profile::tests::without_the_mark_lines_moe_model_and_grid_are_the_pre_instrumentation_code ... FAILED'
roda rust-evt-fonte-moe-codigo-alterado ../../rust/moe-rt/src/moe_gpu.rs '        crate::event_profile::descent_end();
' '        crate::event_profile::descent_end();
        let _ = 0;
' "$RE" 'event_profile::tests::without_the_mark_lines_moe_model_and_grid_are_the_pre_instrumentation_code ... FAILED'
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
            let _release_guard = crate::event_profile::release_guard();
            let r = self.segmento_experts(' '            let mut pend = Pendencia::nova(EsperaStream(s));
            let _release_guard = crate::event_profile::release_guard();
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
        crate::event_profile::after(s, crate::event_profile::Stage::Sum);' 'lanca(s, Lanc::Sync, OpPerfil::Kernel).map_err(cuda)? };
        crate::event_profile::after(s, crate::event_profile::Stage::Sum);' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
roda rust-moe-esperou-antes-da-descida ../../rust/moe-rt/src/moe_gpu.rs '        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&scr.acc_a, n), (&scr.shg, n), (&scr.out, n)]).map_err(ErroMoeGpu::Cuda)?.into_iter();
        crate::event_profile::descent_end();
        pend.esperou();' '        pend.esperou();
        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&scr.acc_a, n), (&scr.shg, n), (&scr.out, n)]).map_err(ErroMoeGpu::Cuda)?.into_iter();
        crate::event_profile::descent_end();' "$RS" 'encadeia::tests::segmento_experts_so_lanca_async_e_a_unica_espera_e_a_descida_baixa_varias ... FAILED'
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
roda analisador-fila-folga-max analisa-g16s.py 'QUEUE_GAP_MAX = Fraction(1, 20)' 'QUEUE_GAP_MAX = Fraction(1, 19)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-gp-kernel-max analisa-g16s.py 'GP_KERNEL_MAX = Fraction(11, 10)' 'GP_KERNEL_MAX = Fraction(12, 10)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-gp-total-max analisa-g16s.py 'GP_TOTAL_MAX = Fraction(21, 20)' 'GP_TOTAL_MAX = Fraction(22, 20)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-tol-gp analisa-g16s.py 'TOL_GP_NS = 500 ' 'TOL_GP_NS = 501 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-folga-inclusiva analisa-g16s.py 'if Fraction(F) > gap_limit:' 'if Fraction(F) >= gap_limit:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-folga-exclusiva analisa-g16s.py 'if Fraction(F) > gap_limit:' 'if Fraction(F) > gap_limit + 1:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-folga-ignorada analisa-g16s.py 'if Fraction(F) > gap_limit:' 'if False:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-folga-so-medidos analisa-g16s.py '    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        if via != "queue":
            continue
        d = pedidos[i]
        # (0) EVIDENCIA' '    for i, (caso, via, dd) in enumerate(ROTEIRO, start=1):
        if via != "queue" or dd:
            continue
        d = pedidos[i]
        # (0) EVIDENCIA' "$A" 'r = cl(evtab={(dq, "sum"): (DURATION0\[10\] \* nlayers + dl, Fok + 1, nlayers)}'
roda analisador-gp-kernel-inclusivo analisa-g16s.py 'if pk > GP_KERNEL_MAX * nk + TOL_GP_NS:' 'if pk >= GP_KERNEL_MAX * nk + TOL_GP_NS:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-gp-kernel-sem-tolerancia analisa-g16s.py 'if pk > GP_KERNEL_MAX * nk + TOL_GP_NS:' 'if pk > GP_KERNEL_MAX * nk:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-gp-kernel-ignorado analisa-g16s.py 'if pk > GP_KERNEL_MAX * nk + TOL_GP_NS:' 'if False:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-gp-total-inclusivo analisa-g16s.py 'if pt > GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' 'if pt >= GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' "$A" 'assert cl(dur_queue=split_evenly(tot))\.startswith("VALIDA")'
roda analisador-gp-total-sem-tolerancia analisa-g16s.py 'if pt > GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' 'if pt > GP_TOTAL_MAX * nt:' "$A" 'assert cl(dur_queue=split_evenly(tot))\.startswith("VALIDA")'
roda analisador-gp-total-ignorado analisa-g16s.py 'if pt > GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' 'if False:' "$A" 'r = cl(dur_queue=split_evenly(tot + 1)); assert r\.startswith("SEM PROVA (controle da fila cheia") and "G_puro total" in r, r'
roda analisador-gp-so-com-os-medidos-da-fila-trocados analisa-g16s.py '        for i in medidos(pedidos, caso, "queue"):
            cp += inteiro(pedidos[i]["evt_layers"])' '        for i in medidos(pedidos, caso, "com"):
            cp += inteiro(pedidos[i]["evt_layers"])' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-valida-fila-nao-chamada analisa-g16s.py '    erro = validate_queue(pedidos, ev)
    if erro:' '    erro = None
    if erro:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-falhas-ignoradas analisa-g16s.py 'if fl["evt_queue_failures"] != 0:' 'if False:' "$A" 'r = cl(cam={(i_, "evt_queue_failures"): 1}); assert r\.startswith("SEM PROVA") and "falhas da retencao" in r, (i_, r)'
roda analisador-fila-retencao-ignorada analisa-g16s.py 'if (fl["evt_queue_held"], fl["evt_queue_released"]) != (CAMADAS * n, CAMADAS * n):' 'if False:' "$A" 'r = cl(cam={(i_, campo): v}); assert r\.startswith("SEM PROVA") and "retida" in r, (i_, campo, v, r)'
roda analisador-fila-retidas-nao-conferidas analisa-g16s.py 'if (fl["evt_queue_held"], fl["evt_queue_released"]) != (CAMADAS * n, CAMADAS * n):' 'if (fl["evt_queue_released"],) != (CAMADAS * n,):' "$A" 'r = cl(cam={(i_, campo): v}); assert r\.startswith("SEM PROVA") and "retida" in r, (i_, campo, v, r)'
roda analisador-fila-liberadas-nao-conferidas analisa-g16s.py 'if (fl["evt_queue_held"], fl["evt_queue_released"]) != (CAMADAS * n, CAMADAS * n):' 'if (fl["evt_queue_held"],) != (CAMADAS * n,):' "$A" 'r = cl(cam={(i_, campo): v}); assert r\.startswith("SEM PROVA") and "retida" in r, (i_, campo, v, r)'
roda analisador-fila-conta-fora-da-via analisa-g16s.py 'elif any(fl.values()):' 'elif False:' "$A" 'assert cl(cam={(ic, campo): 1})\.startswith("SEM PROVA"), campo'
roda analisador-evt-chave-da-fila analisa-g16s.py '"queue": "queue"}   # LASTRO_EVENT_PROFILE de cada via' '"queue": "on"}   # LASTRO_EVENT_PROFILE de cada via' "$A" 'assert tuple(QUEUE_FIELDS) == ("evt_queue_held"'
roda analisador-vias-evt-so-com analisa-g16s.py 'EVT_LANES = ("com", "queue")' 'EVT_LANES = ("com",)' "$A" 'assert ROTEIRO\[30:\] == \[("p3", "ref", 1), ("p3", "sem", 0), ("p3", "com", 0), ("p3", "queue", 0)\]'
roda analisador-dispersao-sem-fila analisa-g16s.py 'if abs(ms[0] - ms[1]) / media > fr(DISP):' 'if via != "queue" and abs(ms[0] - ms[1]) / media > fr(DISP):' "$A" 'assert cl(ms={a_: 9\.7499, b_: 10\.2501})\.startswith("SEM PROVA (janela invalida"), (via, c)'
roda analisador-contagens-sem-fila analisa-g16s.py '            for v_evt in EVT_LANES:
                outro =' '            for v_evt in ("com",):
                outro =' "$A" 'assert decide(r_, p_, s_, e_)\[0\]\.startswith("REPROVA (contagens")'
roda analisador-roteiro-sem-fila-descartado analisa-g16s.py 'SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("queue", 1), ("sem", 0)' 'SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("sem", 0), ("queue", 0)' "$A" 'assert ROTEIRO\[:10\] == '
roda analisador-gpuro-sem-escala analisa-g16s.py 'Gp = Fraction(af["G"], af["cam"]) * ac["cam"]' 'Gp = Fraction(af["G"], af["cam"])' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" in r0'
roda analisador-l-usa-g-da-com analisa-g16s.py 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)' 'L, O = max(Fraction(0), SP - Fraction(ac["G"])), max(Fraction(0), P - SP)' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO" in r, r'
roda analisador-o-usa-span-da-fila analisa-g16s.py 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)' 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - Fraction(af["SP"]))' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO" in r, r'
roda analisador-componentes-vias-trocadas analisa-g16s.py 'ac, af, asm = sums(pedidos, ps, ev, casos, "com"), sums(pedidos, ps, ev, casos, "queue"), sums(pedidos, ps, ev, casos, "sem")' 'ac, af, asm = sums(pedidos, ps, ev, casos, "queue"), sums(pedidos, ps, ev, casos, "com"), sums(pedidos, ps, ev, casos, "sem")' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" in r0'
roda analisador-somas-ignora-a-via analisa-g16s.py '        for i in medidos(pedidos, caso, via):
            d = pedidos[i]
            for k, c in (("P"' '        for i in medidos(pedidos, caso, "com"):
            d = pedidos[i]
            for k, c in (("P"' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" in r0'
roda analisador-classe-usa-g-da-com analisa-g16s.py 'classe = classify(Gp, L, O, P, W)
    vars_ = variants(c)' 'classe = classify(Fraction(ac["G"]), L, O, P, W)
    vars_ = variants(c)' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO" in r, r'
roda rust-evt-fila-nao-e-chave-valida ../../rust/moe-rt/src/event_profile.rs '        "queue" => Ok(EventProfileKey::Queue),
' '' "$RE" 'event_profile::tests::missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error ... FAILED'
roda rust-evt-fila-codigo-de-on ../../rust/moe-rt/src/event_profile.rs '        EventProfileKey::Queue => E_QUEUE,' '        EventProfileKey::Queue => E_ON,' "$RE" 'event_profile::tests::missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error ... FAILED'
roda rust-evt-liga-so-com-on ../../rust/moe-rt/src/event_profile.rs 'decode_with_logits && evt != EventProfileKey::Off && chain_on' 'decode_with_logits && evt == EventProfileKey::On && chain_on' "$RE" 'event_profile::tests::turns_on_only_with_key_on_chain_on_and_decode_with_logits ... FAILED'
roda rust-evt-inicia-fila-sempre ../../rust/moe-rt/src/event_profile.rs 'k == EventProfileKey::Queue)' 'true)' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-evt-segura-sem-uma-vez-por-camada ../../rust/moe-rt/src/event_profile.rs 'if !l.queue || l.tried {' 'if !l.queue {' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-segura-sem-zerar-a-palavra ../../rust/moe-rt/src/event_profile.rs '                ret.write(0);
' '' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-wait-valor-errado ../../rust/moe-rt/src/event_profile.rs 'ret.dev, 1, cuda_core' 'ret.dev, 2, cuda_core' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-wait-flag-errada ../../rust/moe-rt/src/event_profile.rs 'CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_GEQ as u32' 'CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_EQ as u32' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-v1-reposto ../../rust/moe-rt/src/event_profile.rs '    fn alloc_host(&mut self) -> Result<*mut std::os::raw::c_void, String> {
        let mut p: *mut std::os::raw::c_void = std::ptr::null_mut();' '    fn alloc_host(&mut self) -> Result<*mut std::os::raw::c_void, String> {
        let mut v: std::os::raw::c_int = 0;
        // SAFETY: saida valida.
        let r = unsafe { cuda_core::sys::cuDeviceGetAttribute(&mut v, cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, 0) };
        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS || v == 0 {
            return Err(format!("sem suporte {v}"));
        }
        let mut p: *mut std::os::raw::c_void = std::ptr::null_mut();' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-segura-depois-do-evento ../../rust/moe-rt/src/event_profile.rs '        hold(&mut l, s);
' '' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-solta-escreve-zero ../../rust/moe-rt/src/event_profile.rs '                    ret.write(1);
                    false' '                    ret.write(0);
                    false' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-solta-nao-conta ../../rust/moe-rt/src/event_profile.rs '        g.queue_released.fetch_add(1, Ordering::SeqCst);
    }
}' '    }
}' "$RE" 'event_profile::tests::release_hold_only_counts_with_a_hold_and_is_idempotent_and_end_step_always_releases_even_on_error ... FAILED'
roda rust-evt-solta-nao-idempotente ../../rust/moe-rt/src/event_profile.rs '    if l.held {
        l.held = false;' '    if l.held {' "$RE" 'event_profile::tests::release_hold_only_counts_with_a_hold_and_is_idempotent_and_end_step_always_releases_even_on_error ... FAILED'
roda rust-evt-termina-nao-solta ../../rust/moe-rt/src/event_profile.rs '        release_hold(&mut l, g, false);
        *l = Local::new();' '        *l = Local::new();' "$RE" 'event_profile::tests::release_hold_only_counts_with_a_hold_and_is_idempotent_and_end_step_always_releases_even_on_error ... FAILED'
roda rust-evt-descida-ini-solta-depois ../../rust/moe-rt/src/event_profile.rs '            release_hold(&mut l, &GLOBAL, true);
            l.t_descent = Some(Instant::now());' '            l.t_descent = Some(Instant::now());
            release_hold(&mut l, &GLOBAL, true);' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-descida-ini-nao-solta ../../rust/moe-rt/src/event_profile.rs '            release_hold(&mut l, &GLOBAL, true);
            l.t_descent = Some(Instant::now());' '            l.t_descent = Some(Instant::now());' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-fecha-nao-solta ../../rust/moe-rt/src/event_profile.rs '        release_hold(&mut l, &GLOBAL, false);
        let Some(t0) = l.t_open.take() else { return };' '        let Some(t0) = l.t_open.take() else { return };' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-abre-nao-solta ../../rust/moe-rt/src/event_profile.rs '            release_hold(&mut l, &GLOBAL, false);
            *l = Local { active: true, queue: l.queue,' '            *l = Local { active: true, queue: l.queue,' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-abre-perde-a-via ../../rust/moe-rt/src/event_profile.rs 'queue: l.queue, t_open' 'queue: false, t_open' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-libera-vazia ../../rust/moe-rt/src/event_profile.rs 'LOCAL.with(|l| release_hold(&mut l.borrow_mut(), &GLOBAL, false));' 'LOCAL.with(|_l| ());' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-foto-sem-retidas ../../rust/moe-rt/src/event_profile.rs 'queue_held: self.queue_held.load(Ordering::SeqCst),' 'queue_held: 0,' "$RE" 'event_profile::tests::queue_counters_enter_the_snapshot_and_reset_clears_them ... FAILED'
roda rust-evt-zera-sem-fila ../../rust/moe-rt/src/event_profile.rs ', &self.queue_held, &self.queue_released, &self.queue_failures, &self.queue_order_ok, &self.queue_order_violation, &self.queue_order_missing] {' ']  {' "$RE" 'event_profile::tests::queue_counters_enter_the_snapshot_and_reset_clears_them ... FAILED'
roda rust-marca-removida-libera ../../rust/moe-rt/src/moe_gpu.rs '            crate::event_profile::release();
' '' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-marca-libera-antes-do-segmento ../../rust/moe-rt/src/moe_gpu.rs '            let r = self.segmento_experts(s, scr, lote, rot, lay, n, &mut pend);
            crate::event_profile::release();' '            crate::event_profile::release();
            let r = self.segmento_experts(s, scr, lote, rot, lay, n, &mut pend);' "$RE" 'event_profile::tests::s3_marks_follow_launch_order_and_each_pair_wraps_its_launch ... FAILED'
roda rust-espera-entre-abre-e-descida ../../rust/moe-rt/src/moe_gpu.rs '        self.shared(s, scr, Lanc::Async)?;
        crate::event_profile::before(s, crate::event_profile::Stage::Sum);' '        pend.esperou();
        self.shared(s, scr, Lanc::Async)?;
        crate::event_profile::before(s, crate::event_profile::Stage::Sum);' "$RE" 'event_profile::tests::s3_marks_follow_launch_order_and_each_pair_wraps_its_launch ... FAILED'
roda analisador-descida-ignorada analisa-g16s.py 'if D < SP - TOL_SUM_NS * cam:' 'if False:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or ("pedido %d" % iq in r and "descida incoerente com o span" in r)), (dq_, esperado, r)'
roda analisador-descida-inclusiva analisa-g16s.py 'if D < SP - TOL_SUM_NS * cam:' 'if D <= SP - TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-descida-sem-tolerancia analisa-g16s.py 'if D < SP - TOL_SUM_NS * cam:' 'if D < SP:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-descida-tolerancia-dobrada analisa-g16s.py 'if D < SP - TOL_SUM_NS * cam:' 'if D < SP - 2 * TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or ("pedido %d" % iq in r and "descida incoerente com o span" in r)), (dq_, esperado, r)'
roda analisador-descida-campo-trocado analisa-g16s.py 'F, SP, D = inteiro(d["evt_sum_gap_ns"]), inteiro(d["evt_span_ns"]), inteiro(d["evt_descent_ns"])' 'F, SP, D = inteiro(d["evt_sum_gap_ns"]), inteiro(d["evt_span_ns"]), inteiro(d["evt_s3_wall_ns"])' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or ("pedido %d" % iq in r and "descida incoerente com o span" in r)), (dq_, esperado, r)'
roda analisador-variants-sem-delta analisa-g16s.py '"sem o custo dos eventos": classify(Gp, max(Fraction(0), L - D), O, Pd, Wd),' '"sem o custo dos eventos": classify(Gp, L, O, P, W),' "$A" 'assert r\.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos") and "crua LANCAMENTO" in r'
roda analisador-variants-sem-base analisa-g16s.py '"sem a folga de base": classify(Gp, max(Fraction(0), L - base_gap), O, P, W),' '"sem a folga de base": classify(Gp, L, O, P, W),' "$A" 'assert variants({\*\*cv, "base_gap": Fraction(20)}) == {"crua": "LANCAMENTO"'
roda analisador-variants-so-as-duas-primeiras analisa-g16s.py '            "sem os dois": classify(Gp, max(Fraction(0), L - D - base_gap), O, Pd, Wd)}' '            "sem os dois": classify(Gp, L, O, P, W)}' "$A" 'assert variants({\*\*cv, "event_cost": Fraction(20)}) == {"crua": "LANCAMENTO"'
roda analisador-variants-base-e-delta analisa-g16s.py '"sem a folga de base": classify(Gp, max(Fraction(0), L - base_gap), O, P, W),' '"sem a folga de base": classify(Gp, max(Fraction(0), L - D), O, P, W),' "$A" 'assert variants({\*\*cv, "event_cost": Fraction(20)}) == {"crua": "LANCAMENTO"'
roda analisador-nao-decide-ignorado analisa-g16s.py 'if len(set(vars_.values())) != 1:' 'if False:' "$A" 'assert r\.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos") and "crua LANCAMENTO" in r'
roda analisador-nao-decide-so-crua-e-delta analisa-g16s.py 'if len(set(vars_.values())) != 1:' 'if vars_["crua"] != vars_["sem o custo dos eventos"]:' "$A" 'assert r\.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos ou da folga de base") and "crua LANCAMENTO" in r and "sem a folga de base NADA" in r, r'
roda analisador-delta-sem-piso analisa-g16s.py 'event_cost = max(Fraction(0), ac["W"] - asm["W"])' 'event_cost = ac["W"] - asm["W"]' "$A" 'assert any("custo dos proprios eventos (parede do passo com menos sem, nos mesmos prompts): 0\.0000 ms/token = 0\.00% do passo" in l for l in ls_), ls_'
roda analisador-delta-invertido analisa-g16s.py 'event_cost = max(Fraction(0), ac["W"] - asm["W"])' 'event_cost = max(Fraction(0), asm["W"] - ac["W"])' "$A" 'r, ls_ = decide(\*sint(over=0\.03, \*\*base_c)); assert r\.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos")'
roda analisador-delta-p-nao-corrigido analisa-g16s.py 'Pd, Wd = max(P - D, Fraction(1)), max(W - D, Fraction(1))' 'Pd, Wd = P, max(W - D, Fraction(1))' "$A" 'r, ls_ = decide(\*sint(over=0\.03, \*\*base_c)); assert r\.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos")'
roda analisador-base-e-a-folga-da-com analisa-g16s.py 'base_gap = Fraction(af["F"], af["cam"]) * ac["cam"] ' 'base_gap = Fraction(ac["F"]) ' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, r'
roda analisador-parte-i-invertida analisa-g16s.py '"interval_delta": Fraction(ac["G"]) - Gp,' '"interval_delta": Gp - Fraction(ac["G"]),' "$A" 'assert "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) -0\.1320 ms/token" in t_'
roda analisador-parte-ii-so-da-fila analisa-g16s.py '"com_gap": Fraction(ac["F"])}' '"com_gap": Fraction(af["F"])}' "$A" '"via com 1\.2000 ms/token, via fila (base, com a GPU segurada) 0\.0000 ms/token" in t_'
roda analisador-nome-host-no-relato analisa-g16s.py 'nao e tempo do host, e o que sobra do span da via com depois do kernel puro' 'o que o host acrescenta dentro do span' "$A" 'assert r\.startswith("VALIDA") and "nao e tempo do host, e o que sobra do span da via com depois do kernel puro): 0\.00%" in txt_, (r, txt_)'
roda analisador-rotulo-l-do-kernel analisa-g16s.py 'ms/token de delta do intervalo ini->fim, com menos fila' 'ms/token de L do kernel' "$A" 'assert "o que o host acrescenta" not in t_ and "o que o host acrescenta" not in r and "L do kernel" not in t_'
roda janela-sep-sem-etapa janela-g16s.sh '  [ "$v" = OK ] && separation_check
' '
' "$J" 'FALHA janela falsa (sepfalha)'
roda janela-sep-rc-nao-lido janela-g16s.sh 'v=$(veredito_seguranca "$out" "$rc" 1 "$SEP_FILTERED")' 'v=$(veredito_seguranca "$out" 0 1 "$SEP_FILTERED")' "$J" 'FALHA janela falsa (seprcruim)'
roda janela-sep-sem-linha-de-medidas janela-g16s.sh '[ "$v" != OK ] || grep -q '"'"'gpu(Sum) us: '"'"' "$out" ||' '[ "$v" != OK ] || true ||' "$J" 'FALHA janela falsa (sepnolinha)'
roda janela-sep-lista-nao-conferida janela-g16s.sh '[ "$SEP_LISTED" = 1 ] ||' '[ "$SEP_LISTED" -ge 0 ] ||' "$J" 'FALHA janela seplista'
roda janela-sep-teto-sem-limite janela-g16s.sh '[ "$SEP_TIMEOUT" -le 90 ]' '[ "$SEP_TIMEOUT" -le 3000 ]' "$J" 'FALHA janela septeto'
roda janela-sep-teto-acima-do-criterio janela-g16s.sh '[ "$SEP_TIMEOUT" -le 90 ]' '[ "$SEP_TIMEOUT" -le 300 ]' "$J" 'FALHA janela septeto 91'
roda janela-sep-teto-exclui-90 janela-g16s.sh '[ "$SEP_TIMEOUT" -le 90 ]' '[ "$SEP_TIMEOUT" -lt 90 ]' "$J" 'FALHA janela septeto 90'
roda janela-sep-padrao-maior janela-g16s.sh 'SEP_TIMEOUT=${G16S_SEP_TIMEOUT:-90}' 'SEP_TIMEOUT=${G16S_SEP_TIMEOUT:-300}' "$J" 'FALHA janela-g16s.sh: filtro da separacao diferente do teste Rust'
roda janela-sep-filtro-nao-exato janela-g16s.sh 'lanca_lastro_teste STAGE "$BIN_SEP" "$SEP_TEST" "$BRUTO/separacao"' 'lanca_lastro_teste STAGE "$BIN_SEP" "~gpu_g16s" "$BRUTO/separacao"' "$J" 'FALHA janela falsa (sepfalha)'
roda janela-sep-sem-sha-no-registro janela-g16s.sh 'registra "binario g16s_separa_gpu sha256: $BIN_SEP_SHA"
' '
' "$J" 'FALHA janela falsa: separacao na janela valida'
roda janela-sep-nome-do-teste janela-g16s.sh 'SEP_TEST=gpu_g16s_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock;' 'SEP_TEST=gpu_g16s_separa_a_espera;' "$J" 'FALHA janela-g16s.sh: filtro da separacao diferente do teste Rust'
roda compila-sem-binario-da-separacao compila-g16s.sh 'for alvo in g16s_integra g16s_separa_gpu encadeia_gpu; do' 'for alvo in g16s_integra encadeia_gpu; do' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda rust-evt-novo-consulta-device ../../rust/moe-rt/src/event_profile.rs '        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS || p.is_null() {' '        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS || p.is_null() || { let cu_device = 0; cu_device == 1 } {' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-teste-gpu-sem-espera-entre-marcas ../../rust/moe-rt/tests/g16s_separa_gpu.rs '        busy_wait(between_us);
' '
' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-ordem-sem-comparacao ../../rust/moe-rt/src/event_profile.rs '        Ok(ms) if ms.is_finite() && ms >= 0.0 => Order::Ok,' '        Ok(ms) if ms.is_finite() => Order::Ok,' "$RE" 'event_profile::tests::layer_order_only_counts_with_a_non_negative_time_and_an_unavailable_mark_refuses ... FAILED'
roda rust-ordem-zero-vira-violacao ../../rust/moe-rt/src/event_profile.rs '        Ok(ms) if ms.is_finite() && ms >= 0.0 => Order::Ok,' '        Ok(ms) if ms.is_finite() && ms > 0.0 => Order::Ok,' "$RE" 'event_profile::tests::layer_order_only_counts_with_a_non_negative_time_and_an_unavailable_mark_refuses ... FAILED'
roda rust-ordem-marca-indisponivel-aceita ../../rust/moe-rt/src/event_profile.rs '        _ => Order::Unavailable,
    }
}' '        _ => Order::Ok,
    }
}' "$RE" 'event_profile::tests::layer_order_only_counts_with_a_non_negative_time_and_an_unavailable_mark_refuses ... FAILED'
roda rust-ordem-fecha-nao-conta ../../rust/moe-rt/src/event_profile.rs '                GLOBAL.count_order(order_from_time(elapsed));' '                let _ = order_from_time(elapsed);' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-ordem-violacao-conta-como-ok ../../rust/moe-rt/src/event_profile.rs '            Order::Violation => self.queue_order_violation.fetch_add(1, Ordering::SeqCst),' '            Order::Violation => self.queue_order_ok.fetch_add(1, Ordering::SeqCst),' "$RE" 'event_profile::tests::queue_counters_enter_the_snapshot_and_reset_clears_them ... FAILED'
roda rust-guarda-removida-do-moe ../../rust/moe-rt/src/moe_gpu.rs '            let _release_guard = crate::event_profile::release_guard();
' '' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-guarda-antes-da-pendencia ../../rust/moe-rt/src/moe_gpu.rs '            let mut pend = Pendencia::nova(EsperaStream(s));
            pend.lancou();
            let _release_guard = crate::event_profile::release_guard();' '            let _release_guard = crate::event_profile::release_guard();
            let mut pend = Pendencia::nova(EsperaStream(s));
            pend.lancou();' "$RE" 'event_profile::tests::the_production_guard_calls_release_and_sits_after_the_pending_in_moe_gpu ... FAILED'
roda rust-guarda-drop-vazio ../../rust/moe-rt/src/event_profile.rs '        (self.release_hold)();
    }
}' '    }
}' "$RE" 'event_profile::tests::the_guard_releases_before_the_pending_wait_on_normal_end_and_on_panic ... FAILED'
roda rust-guarda-sem-liberar-no-erro ../../rust/moe-rt/src/moe_gpu.rs '            crate::event_profile::release();
' '' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-ordem-solta-sem-marca-de-controle ../../rust/moe-rt/src/event_profile.rs '                    release_sequence(&mut || ret.record_mark(), &mut || ret.query_mark(), &mut || ret.write(1), &mut || origin.elapsed(), MARK_DEADLINE)' '                    { ret.write(1); false }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda analisador-ordem-violacao-ignorada analisa-g16s.py '        if violation_o != 0:' '        if False:' "$A" 'assert r\.startswith("SEM PROVA (controle da fila cheia") and "antecede a marca de liberacao" in r'
roda analisador-ordem-sem-marca-ignorada analisa-g16s.py '        if missing_o != 0:' '        if False:' "$A" 'indisponivel em 1 camadas'
roda analisador-ordem-contagem-incompleta analisa-g16s.py '        if ok_o != nlayers_o:' '        if False:' "$A" 'conferida em %d de %d camadas'
roda analisador-ordem-ok-excede analisa-g16s.py '        if ok_o != nlayers_o:' '        if ok_o < nlayers_o:' "$A" 'order_ok"): nlayers + 1}).startswith'
roda analisador-descida-estrito analisa-g16s.py '        if D < SP - TOL_SUM_NS * cam:' '        if D <= SP - TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-descida-tolerancia-maior analisa-g16s.py '        if D < SP - TOL_SUM_NS * cam:' '        if D < SP - TOL_SUM_NS * cam - 1:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA"'
roda rust-liberacao-esquece-escrita-no-deadline ../../rust/moe-rt/src/event_profile.rs '    write1();
    confirmed' '    if confirmed {
        write1();
    }
    confirmed' "$RE" 'event_profile::tests::release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes ... FAILED'
roda rust-liberacao-esquece-escrita-no-erro ../../rust/moe-rt/src/event_profile.rs '                } else {
                    ret.write(1);
                    false' '                } else {
                    false' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-liberacao-aceita-consulta-com-erro ../../rust/moe-rt/src/event_profile.rs '            MarkQuery::Failed => return false,' '            MarkQuery::Failed => return true,' "$RE" 'event_profile::tests::release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes ... FAILED'
roda rust-liberacao-aceita-deadline-esgotado ../../rust/moe-rt/src/event_profile.rs '                if elapsed >= deadline {
                    return false;' '                if elapsed >= deadline {
                    return true;' "$RE" 'event_profile::tests::release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes ... FAILED'
roda rust-liberacao-escreve-antes-de-confirmar ../../rust/moe-rt/src/event_profile.rs '    let mut confirmed = false;
    if record() {' '    let mut confirmed = false;
    write1();
    if record() {' "$RE" 'event_profile::tests::release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes ... FAILED'
roda rust-liberacao-deadline-diferente-do-criterio ../../rust/moe-rt/src/event_profile.rs 'pub const MARK_DEADLINE: Duration = Duration::from_millis(50);' 'pub const MARK_DEADLINE: Duration = Duration::from_millis(500);' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-liberacao-volta-a-escrita-em-stream ../../rust/moe-rt/src/event_profile.rs '    fn record_mark(&self) -> bool {' '    fn record_mark(&self) -> bool {
        let _ = unsafe { cuda_core::sys::cuStreamWriteValue32_v2(self.ctl, 0, 1, 0) };' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-liberacao-marca-nao-confirmada-vale ../../rust/moe-rt/src/event_profile.rs '        l.mark_recorded = marked;' '        l.mark_recorded = true;' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-liberacao-outras-vias-ganham-comando ../../rust/moe-rt/src/event_profile.rs 'fn release_hold(l: &mut Local, g: &Counters, with_mark: bool) {
    if l.held {' 'fn release_hold(l: &mut Local, g: &Counters, with_mark: bool) {
    if l.held || l.queue {' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-liberacao-erro-grava-marca ../../rust/moe-rt/src/event_profile.rs '                } else {
                    ret.write(1);
                    false' '                } else {
                    ret.record_mark();
                    ret.write(1);
                    false' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-teste-gpu-sem-consulta-do-primeiro-evento ../../rust/moe-rt/tests/g16s_separa_gpu.rs '            if !event_profile::first_event_done_test_only(Duration::from_millis(200)) {' '            if false && !event_profile::first_event_done_test_only(Duration::from_millis(200)) {' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-descida-depende-do-caso ../../rust/moe-rt/tests/g16s_separa_gpu.rs '        event_profile::descent_start();
        busy_wait(long_us);' '        event_profile::descent_start();
        busy_wait(if early { 0 } else { long_us });' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-abertura-precoce-fora-do-lugar ../../rust/moe-rt/tests/g16s_separa_gpu.rs '        if early {
            // EARLY release' '        if early && between_us == u64::MAX {
            // EARLY release' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda analisador-descida-acima-da-parede-ignorada analisa-g16s.py '        if D > P:' '        if False:' "$A" 'r = cl(cam={(i, "evt_descent_ns"): Pq + 1}); assert r.startswith("SEM PROVA (intervalos incoerentes")'
roda analisador-descida-parede-folga-de-1ns analisa-g16s.py '        if D > P:' '        if D > P + 1:' "$A" 'r = cl(cam={(i, "evt_descent_ns"): Pq + 1}); assert r.startswith("SEM PROVA (intervalos incoerentes")'
roda analisador-descida-parede-exclusiva analisa-g16s.py '        if D > P:' '        if D >= P:' "$A" 'assert r\.startswith("VALIDA (NENHUM COMPONENTE")'
roda janela-deadline-guarda-removida janela-g16s.sh '[ "$((10#$teto))" -le 0 ]' '[ "$((10#$teto))" -lt 0 ]' "$J" 'FALHA deadline remaining 0'
roda janela-deadline-sem-validacao-inteiro janela-g16s.sh '! [[ "$teto" =~ ^[0-9]+$ ]] || ' '' "$J" "FALHA deadline ceiling"
roda janela-deadline-etapa-le-duas-vezes janela-g16s.sh '[ "$teto" != STAGE ] || teto=$(remaining)' '[ "$teto" != STAGE ] || { remaining > /dev/null; teto=$(remaining); }' "$J" 'FALHA deadline remaining'
roda janela-deadline-define-etapa-duas-leituras janela-g16s.sh 'DEADLINE=$((a + r))' 'DEADLINE=$(( $(now) + r ))' "$J" 'FALHA deadline define_etapa'
roda janela-deadline-kill-zero janela-g16s.sh '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { LASTRO_PID=; return 1; }' ':' "$J" 'FALHA deadline kill 0'
roda janela-deadline-seguranca-sem-guarda janela-g16s.sh ' || { registra "G16S: SEM PROVA, the stage deadline expired before launch (seguranca): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }' '' "$J" 'FALHA deadline: launches'
roda janela-deadline-separacao-sem-guarda janela-g16s.sh ' || { registra "G16S: SEM PROVA, the stage deadline expired before launch (separacao): the binary was not started"; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }' '' "$J" 'FALHA deadline: launches'
roda janela-deadline-eventos-sem-guarda janela-g16s.sh ' || { registra "G16S: SEM PROVA, the stage deadline expired before launch (eventos): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; return; }' '' "$J" 'FALHA deadline: launches'
roda janela-deadline-eventos-restante-duas-leituras janela-g16s.sh 'lanca_lastro_teste STAGE "$BINL"' 'lanca_lastro_teste "$(remaining)" "$BINL"' "$J" 'FALHA deadline: launches'
roda compila-deadline-teto-zero-aceito compila-g16s.sh '^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: G16S_TETO_COMPILA' '^[0-9]{1,6}$ ]] || { echo "RECUSADO: G16S_TETO_COMPILA' "$J" 'FALHA deadline compila ceiling'
roda mutantes-deadline-teto-zero-aceito mutantes-g16s.sh '^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: G16S_MUT_TETO' '^[0-9]{1,6}$ ]] || { echo "RECUSADO: G16S_MUT_TETO' "$J" 'FALHA deadline mutantes ceiling'
roda rust-deadline-done-sem-relogio ../../rust/moe-rt/src/event_profile.rs '            MarkQuery::Done => return elapsed <= deadline,' '            MarkQuery::Done => return true,' "$RE" 'event_profile::tests::release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes ... FAILED'
roda rust-deadline-fronteira-exclusiva ../../rust/moe-rt/src/event_profile.rs '            MarkQuery::Done => return elapsed <= deadline,' '            MarkQuery::Done => return elapsed < deadline,' "$RE" 'event_profile::tests::release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes ... FAILED'
roda rust-deadline-relogio-antes-da-consulta ../../rust/moe-rt/src/event_profile.rs '        let answer = query();
        let elapsed = now().saturating_sub(t0);' '        let elapsed = now().saturating_sub(t0);
        let answer = query();' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-deadline-escreve-duas-vezes ../../rust/moe-rt/src/event_profile.rs '    write1();
    confirmed
}' '    write1();
    write1();
    confirmed
}' "$RE" 'event_profile::tests::release_sequence_confirms_the_mark_before_the_host_writes_and_always_writes ... FAILED'
roda rust-deadline-preparacao-sem-relogio ../../rust/moe-rt/src/event_profile.rs '            &mut || origin.elapsed(),
            deadline,' '            &mut || Duration::ZERO,
            deadline,' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-deadline-liberacao-sem-relogio ../../rust/moe-rt/src/event_profile.rs '&mut || ret.write(1), &mut || origin.elapsed(), MARK_DEADLINE)
                } else {' '&mut || ret.write(1), &mut || Duration::ZERO, MARK_DEADLINE)
                } else {' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-teste-gpu-preparacao-sem-mensagem-distinta ../../rust/moe-rt/tests/g16s_separa_gpu.rs 'panic!("PREPARATION FAILURE:' 'panic!("failure:' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda janela-deadline-kill-config-sem-validacao janela-g16s.sh '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid' '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[0-9]{1,4}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid' "$J" 'FALHA deadline kill config'
roda janela-deadline-kill-config-sem-valor janela-g16s.sh 'RECUSADO: LASTRO_KILL_APOS invalid '"'"'${LASTRO_KILL_APOS}'"'"' (positive integer up to 9999; 0 would disable the safety KILL)' 'RECUSADO: LASTRO_KILL_APOS invalid (positive integer up to 9999; 0 would disable the safety KILL)' "$J" 'FALHA deadline kill config'
roda rust-teste-gpu-folga-queue-limite-relaxado ../../rust/moe-rt/tests/g16s_separa_gpu.rs 'assert!(f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' 'assert!(f50.sum_gap_ns() <= 1_000_000 * LAYERS, "queue lane gap above 1000 ns' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-folga-queue-assertion-removed ../../rust/moe-rt/tests/g16s_separa_gpu.rs 'assert!(f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' 'assert!(true || f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-folga-queue-volta-a-5-por-cento ../../rust/moe-rt/tests/g16s_separa_gpu.rs 'assert!(f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' 'assert!(f50.sum_gap_ns() as f64 <= 0.05 * f50.span_ns as f64, "queue lane gap above 1000 ns' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-drop-pool-destroys-events ../../rust/moe-rt/src/event_profile.rs 'context release reclaims them.
    }' 'context release reclaims them.
        for &e in &self.ev {
            unsafe { cuda_core::sys::cuEventDestroy_v2(e) };
        }
    }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-drop-hold-destroys-stream ../../rust/moe-rt/src/event_profile.rs 'while the mapped word is still alive.
    }' 'while the mapped word is still alive.
        unsafe { cuda_core::sys::cuStreamDestroy_v2(self.ctl) };
    }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-drop-hold-destroys-event ../../rust/moe-rt/src/event_profile.rs 'while the mapped word is still alive.
    }' 'while the mapped word is still alive.
        unsafe { cuda_core::sys::cuEventDestroy_v2(self.mark) };
    }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-drop-hold-frees-host-memory ../../rust/moe-rt/src/event_profile.rs 'while the mapped word is still alive.
    }' 'while the mapped word is still alive.
        unsafe { cuda_core::sys::cuMemFreeHost(self.host.cast()) };
    }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda analisador-fila-piso-constante-mais-um analisa-g16s.py 'QUEUE_GAP_FLOOR_NS = 1000 ' 'QUEUE_GAP_FLOOR_NS = 1001 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-piso-constante-menos-um analisa-g16s.py 'QUEUE_GAP_FLOOR_NS = 1000 ' 'QUEUE_GAP_FLOOR_NS = 999 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-piso-removido-da-regra analisa-g16s.py 'QUEUE_GAP_MAX * SP + QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_MAX * SP' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-piso-operador-menos analisa-g16s.py 'QUEUE_GAP_MAX * SP + QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_MAX * SP - QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3")'
roda analisador-fila-transicoes-igual-a-etapas analisa-g16s.py 'TRANSITIONS = NET - 1 ' 'TRANSITIONS = NET ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-transicoes-menos-uma analisa-g16s.py 'TRANSITIONS = NET - 1 ' 'TRANSITIONS = NET - 2 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-piso-sem-transicoes analisa-g16s.py 'QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_FLOOR_NS * cam' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-piso-sem-camadas analisa-g16s.py 'QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_FLOOR_NS * TRANSITIONS' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda rust-rollback-pool-sem-destruir ../../rust/moe-rt/src/event_profile.rs '    for e in ev.drain(..) {
        o.destroy_event(e);
    }' '    for e in ev.drain(..) {
        let _ = e;
    }' "$RE" 'event_profile::tests::a_pool_that_fails_on_any_event_rolls_back_every_created_event_exactly_once_and_repeated_attempts_do_not_accumulate ... FAILED'
roda rust-rollback-pool-destroi-duas-vezes ../../rust/moe-rt/src/event_profile.rs '    for e in ev.drain(..) {
        o.destroy_event(e);
    }' '    for e in ev.drain(..) {
        o.destroy_event(e);
        o.destroy_event(e);
    }' "$RE" 'event_profile::tests::a_pool_that_fails_on_any_event_rolls_back_every_created_event_exactly_once_and_repeated_attempts_do_not_accumulate ... FAILED'
roda rust-build-pool-sem-rollback ../../rust/moe-rt/src/event_profile.rs '                rollback_pool(o, &mut ev);
                return Err(m);' '                return Err(m);' "$RE" 'event_profile::tests::a_pool_that_fails_on_any_event_rolls_back_every_created_event_exactly_once_and_repeated_attempts_do_not_accumulate ... FAILED'
roda rust-rollback-hold-sem-liberar-host ../../rust/moe-rt/src/event_profile.rs '    if !host.is_null() {
        o.free_host(host);
    }' '    if false {
        o.free_host(host);
    }' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-rollback-hold-libera-host-duas-vezes ../../rust/moe-rt/src/event_profile.rs '    if !host.is_null() {
        o.free_host(host);
    }' '    if !host.is_null() {
        o.free_host(host);
        o.free_host(host);
    }' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-drop-hold-chama-o-rollback ../../rust/moe-rt/src/event_profile.rs 'while the mapped word is still alive.
    }' 'while the mapped word is still alive.
        rollback_hold(&mut RealOps, self.host.cast(), self.mark);
    }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-drop-pool-chama-o-rollback ../../rust/moe-rt/src/event_profile.rs 'context release reclaims them.
    }' 'context release reclaims them.
        rollback_pool(&mut RealOps, &mut self.ev);
    }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-rollback-hold-sem-destruir-evento ../../rust/moe-rt/src/event_profile.rs '    if !mark.is_null() {
        o.destroy_event(mark);
    }' '    if false {
        o.destroy_event(mark);
    }' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-rollback-hold-destroi-evento-duas-vezes ../../rust/moe-rt/src/event_profile.rs '    if !mark.is_null() {
        o.destroy_event(mark);
    }' '    if !mark.is_null() {
        o.destroy_event(mark);
        o.destroy_event(mark);
    }' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-build-hold-perde-o-evento-na-falha-da-stream ../../rust/moe-rt/src/event_profile.rs '            rollback_hold(o, host, mark);' '            rollback_hold(o, host, std::ptr::null_mut());' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-build-hold-sem-rollback-na-falha-da-stream ../../rust/moe-rt/src/event_profile.rs '            rollback_hold(o, host, mark);
            return Err(m);' '            return Err(m);' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-build-hold-sem-rollback-na-falha-do-ponteiro ../../rust/moe-rt/src/event_profile.rs '        Err(m) => {
            rollback_hold(o, host, std::ptr::null_mut());
            return Err(m);
        }
    };
    let mark' '        Err(m) => {
            return Err(m);
        }
    };
    let mark' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-build-hold-sem-rollback-na-falha-do-evento ../../rust/moe-rt/src/event_profile.rs '        Err(m) => {
            rollback_hold(o, host, std::ptr::null_mut());
            return Err(m);
        }
    };
    let ctl' '        Err(m) => {
            return Err(m);
        }
    };
    let ctl' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-build-hold-stream-criada-antes-do-evento ../../rust/moe-rt/src/event_profile.rs '    let mark = match o.create_event() {' '    let _early_stream = o.create_stream();
    let mark = match o.create_event() {' "$RE" 'event_profile::tests::a_hold_word_that_fails_after_the_mapped_allocation_returns_each_acquired_resource_exactly_once ... FAILED'
roda rust-rollback-hold-destroi-a-stream-de-volta ../../rust/moe-rt/src/event_profile.rs '    if !host.is_null() {
        o.free_host(host);
    }
}

/// A palavra' '    if !host.is_null() {
        o.free_host(host);
    }
    unsafe { cuda_core::sys::cuStreamDestroy_v2(std::ptr::null_mut()) };
}

/// A palavra' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-destroy-fora-do-rollback ../../rust/moe-rt/src/event_profile.rs '    let mut ev = Vec::with_capacity(n);
    for _ in 0..n {' '    let mut ev = Vec::with_capacity(n);
    RealOps.destroy_event(std::ptr::null_mut());
    for _ in 0..n {' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda analisador-fila-limite-mostrado-arredondado analisa-g16s.py 'str(gap_limit) if gap_limit.denominator == 1 else f"{gap_limit.numerator}/{gap_limit.denominator} (= {float(gap_limit):.3f})"' 'f"{float(gap_limit):.0f}"' "$A" 'assert f"total gap {F_} ns" in r'
roda analisador-fila-maior-folga-aceita-arredondada analisa-g16s.py 'max_ok=gap_limit.numerator // gap_limit.denominator' 'max_ok=round(gap_limit)' "$A" 'assert f"total gap {F_} ns" in r'
roda analisador-fila-maior-folga-aceita-mais-um analisa-g16s.py 'max_ok=gap_limit.numerator // gap_limit.denominator' 'max_ok=gap_limit.numerator // gap_limit.denominator + 1' "$A" 'assert f"total gap {F_} ns" in r'
}
J_CTRL=1
lista_controle() {
  case "$G16S_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g16s.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g16s.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' "$A" 'assert const == lit and txt in crit, (cons' ;;
    *) echo "G16S_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G16S_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g16s-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g16s: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${G16S_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-g16s: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
[ "$NPLAN" -gt 0 ] || { rm -f "$PLANO_LISTA"; echo "mutantes-g16s: FALHA: nenhum mutante planejado (0 de 0 nunca vale)"; exit 1; }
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
echo "mutantes-g16s: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && find mut-g16s -delete
if [ "$NF" = 0 ] && [ "$NPLAN" -gt 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g16s: OK (todos detectados)"; else echo "mutantes-g16s: $NF nao detectado(s) ou sem resultado"; exit 1; fi

