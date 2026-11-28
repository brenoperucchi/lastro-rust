#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU) da G16 etapa 4: cada sabotagem do Rust (encadeia.rs, moe_gpu.rs, modelo_gpu.rs, camada_gpu.rs, gdn_gpu.rs, atn_gpu.rs, q8_gpu.rs, gemv_despacho.rs: os 20 testes puros de encadeia::tests), de janela-g16t.sh, lanca-g16t.sh, compila-g16t.sh e analisa-g16t.py tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g16t (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU. TMPDIR dos autotestes = <copia>/tmp (nunca /tmp).
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere. Os mutantes de Rust compilam e rodam os testes puros (so no Debian, com CARGO_TARGET_DIR proprio fora de /tmp).
# Oraculos estreitos: cada mutante espera o TEXTO da verificacao que prova a causa (a mensagem do ok/ko ou da asserção), nao so um codigo de saida. G16T_MUT_SO e um glob do nome (sem '|').
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g16t"
CT=${G16T_MUT_CARGO_TARGET:-${HOME:?}/.cache/cargo-target/g16t-mut}   # alvo do cargo dos mutantes de Rust (fora de /tmp)
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G16T_MUT_JOBS:-4}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
[[ "${G16T_MUT_TETO:-1500}" =~ ^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: G16T_MUT_TETO invalido '${G16T_MUT_TETO}' (inteiro positivo; 0 desligaria o timeout)"; exit 2; }
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G16T_MUT_SO_CONTROLE=texto|preparo|morte|outra|rc0 roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G16T_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G16T_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G16T_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${G16T_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out crc; out=$(cd "$d/qual-runs/$PASTA" && export TMPDIR="$M/tmp" && timeout -k 10 "${G16T_MUT_TETO:-1500}" bash -c "$5" 2>&1); crc=$?
  # revisao 309: detectar exige as DUAS coisas: o comando FALHOU (rc != 0) E a saida traz o texto da assercao ESPECIFICA do mutante; so o texto (comando que sai com rc 0) ou so a falha (outra assercao) nao contam
  if [ "$crc" != 0 ] && printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado (rc=$crc)"; fi
}
roda() {
  case "$1" in ${G16T_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. G16T_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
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
J="G16T_SEM_COMPILACAO=1 ./test-janela-g16t.sh"
A="python3 -I analisa-g16t.py autoteste"
RS="cd ../../rust/moe-rt && CARGO_TARGET_DIR=$CT CARGO_BUILD_JOBS=6 CUDA_VISIBLE_DEVICES= cargo test --release --offline --lib encadeia::tests"   # testes puros do encadeia (22), so no Debian
RP="${RS%encadeia::tests} perfil_seg::tests"
RE="${RS%encadeia::tests} event_profile::tests"   # testes puros dos eventos por kernel (25), so no Debian
RT="${RS%--lib encadeia::tests}--test g16t_separa_gpu"   # testes do harness de GPU da separacao (so o de fontes roda sem GPU)
RI="${RS%--lib encadeia::tests}--test g16t_integra"   # testes puros do harness g16t_integra (so no Debian)
lista() {
roda placa-sem-memoria janela-g16t.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" 'FALHA placa mem'
roda placa-sem-capacidade janela-g16t.sh 'RTX 5090, 12\.0, [0-9]+$' 'RTX 5090, [0-9.]+, [0-9]+$' "$J" 'FALHA placa cc'
roda vazia-sempre-vazia janela-g16t.sh '[ -z "$(printf '"'"'%s'"'"' "$1" | tr -d '"'"'[:space:]'"'"')" ]' 'true' "$J" 'FALHA ocupada'
roda i6-sempre-verdadeiro janela-g16t.sh 'i6_lastro() { grep -q "${2:-g16t_integra}" "$1" 2>/dev/null; }' 'i6_lastro() { true; }' "$J" 'FALHA I6 lastro sem'
roda i6-ignora-o-nome janela-g16t.sh 'grep -q "${2:-g16t_integra}" "$1"' 'grep -q "g16t_integra" "$1"' "$J" 'FALHA I6 seguranca com'
roda veredito-reprova-vira-sem-prova janela-g16t.sh '  if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi
' '' "$J" 'FALHA veredito reprova'
roda veredito-ignora-rc janela-g16t.sh '[ "$2" = 0 ] && grep -q '"'"'^VEREDITO: PASSA'"'"'' 'grep -q '"'"'^VEREDITO: PASSA'"'"'' "$J" 'FALHA veredito rc124'
roda veredito-sem-ignorado janela-g16t.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'VRAM-VIOLACAO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito ignorado com PASSA'
roda veredito-sem-violacao janela-g16t.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'IGNORADO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito violacao'
roda limpa-sem-home janela-g16t.sh '-e '"'"'s#/home/[^/ ]+#/<home>#g'"'"' ' '' "$J" 'FALHA limpa'
roda limpa-sem-uuid janela-g16t.sh '-e '"'"'s/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g'"'"' ' '' "$J" 'FALHA limpa'
roda teto-sem-maximo janela-g16t.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" 'FALHA teto'
roda binario-nao-unico janela-g16t.sh '  [ "$n" = 1 ] || return 1
  printf' '  true
  printf' "$J" 'FALHA acha_binario 2'
roda binario-nao-executavel janela-g16t.sh '[ -f "$f" ] && [ -x "$f" ] || continue' '[ -f "$f" ] || continue' "$J" 'FALHA acha_binario nx'
roda binario-aceita-extensao janela-g16t.sh '    case ${f##*/} in *.*) continue;; esac
' '' "$J" 'FALHA acha_binario 1'
roda tabelas-aceita-so-cabecalho janela-g16t.sh '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 2 ] || return 1' '[ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 1 ] || return 1' "$J" 'FALHA tabelas_ok so cabecalho'
roda tabelas-seg-sem-contar-linhas janela-g16t.sh '"$p.seg.tsv")" = $((esp * 20))' '"$p.seg.tsv")" = $((esp * 19))' "$J" 'FALHA tabelas_ok 34'
roda tabelas-seg-pedido-fora-do-roteiro janela-g16t.sh '[ "$(awk -F'"'"'\t'"'"' -v e="$esp" '"'"'NR>1 && ($1 !~ /^[0-9]+$/ || $1 < 1 || $1 > e) {c++} END {print c+0}'"'"' "$p.seg.tsv")" = 0 ] || return 1' 'true' "$J" 'FALHA tabelas_ok seg 999'
roda tabelas-sem-segmentos-gravados janela-g16t.sh ' segmentos_gravados:20 stages_recorded' ' stages_recorded' "$J" 'FALHA tabelas_ok sem segmentos_gravados'
roda tabelas-segmentos-gravados-qualquer janela-g16t.sh 'pedidos:$esp segmentos_gravados:20 stages_recorded' 'pedidos:$esp segmentos_gravados:19 stages_recorded' "$J" 'FALHA tabelas_ok 34'
roda tabelas-sem-etapas-gravadas janela-g16t.sh ' stages_recorded:11 mode:$modo stride:$stride; do' ' mode:$modo stride:$stride; do' "$J" 'FALHA tabelas_ok sem stages_recorded'
roda tabelas-etapas-gravadas-qualquer janela-g16t.sh 'stages_recorded:11 mode:$modo stride:$stride; do' 'stages_recorded:10 mode:$modo stride:$stride; do' "$J" 'FALHA tabelas_ok 34'
roda tabelas-evt-sem-contar-linhas janela-g16t.sh '"$p.evt.tsv")" = $((esp * 11))' '"$p.evt.tsv")" = $((esp * 10))' "$J" 'FALHA tabelas_ok 34'
roda tabelas-evt-pedido-fora-do-roteiro janela-g16t.sh '$1 > e) {c++} END {print c+0}'"'"' "$p.evt.tsv")" = 0 ] || return 1' '$1 > e) {c++} END {print c+0}'"'"' "$p.evt.tsv")" = 0 ] || true' "$J" 'FALHA tabelas_ok evt 999'
roda ambiente-herda-perfil-evt janela-g16t.sh '-u LASTRO_EVENT_PROFILE ' '' "$J" 'FALHA janela-g16t nao remove LASTRO_EVENT_PROFILE'
roda validade-sem-hash-da-tabela-de-eventos janela-g16t.sh '[ -f "$SAIDA/g16t.evt.tsv" ] && echo "evt_sha256=$(sha256sum "$SAIDA/g16t.evt.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade do produtor real ilegivel'
roda compila-sem-testes-do-perfil-evt compila-g16t.sh 'exige "testes dos eventos por kernel (chave, amostragem, contadores, fila, guardas de fonte)" 30 30 "" --lib event_profile::tests
' '' "$J" 'FALHA compila-g16t: etapas'
roda compila-contagem-perfil-evt-errada compila-g16t.sh 'guardas de fonte)" 30 30' 'guardas de fonte)" 29 30' "$J" 'FALHA compila-g16t: etapas'
roda tabelas-sem-pedidos-declarados janela-g16t.sh 'fios:3 pedidos:$esp ' 'fios:3 ' "$J" 'FALHA tabelas_ok sem pedidos'
roda pedidos-esperados-errado janela-g16t.sh 'MODO_TESTE=full; NPED=34;' 'MODO_TESTE=full; NPED=35;' "$J" 'FALHA janela falsa a'
roda ambiente-herda-perfil-seg janela-g16t.sh '-u LASTRO_PERFIL_SEG ' '' "$J" 'FALHA janela-g16t nao remove LASTRO_PERFIL_SEG'
roda validade-sem-hash-da-tabela-de-segmentos janela-g16t.sh '[ -f "$SAIDA/g16t.seg.tsv" ] && echo "seg_sha256=$(sha256sum "$SAIDA/g16t.seg.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade do produtor real ilegivel'
roda compila-sem-puros-do-g16t compila-g16t.sh 'exige "testes puros do g16t_integra" 23 20 "" --test g16t_integra
' '' "$J" 'FALHA compila-g16t: etapas'
roda compila-contagem-puros-g16t-errada compila-g16t.sh '"testes puros do g16t_integra" 23 20' '"testes puros do g16t_integra" 23 19' "$J" 'FALHA compila-g16t: etapas'
roda compila-sem-testes-do-perfil-seg compila-g16t.sh 'exige "testes do perfil por segmento (chave, contadores, guardas de fonte)" 10 10 "" --lib perfil_seg::tests
' '' "$J" 'FALHA compila-g16t: etapas'
roda compila-contagem-perfil-seg-errada compila-g16t.sh 'guardas de fonte)" 10 10' 'guardas de fonte)" 9 10' "$J" 'FALHA compila-g16t: etapas'
roda dump-no-lugar-errado janela-g16t.sh 'DUMP_SHA="$RAIZ/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"' 'DUMP_SHA="$AQUI/DUMP-AB.sha256"' "$J" 'FALHA janela falsa a'
roda dump-nao-confere-nao-recusa janela-g16t.sh '2>&1 || recusa "os dumps do G-1' '2>&1 || true "os dumps do G-1' "$J" 'FALHA janela dump adulterado'
roda ambiente-herda-encadeia janela-g16t.sh '-u LASTRO_ENCADEIA ' '' "$J" 'FALHA janela-g16t nao remove LASTRO_ENCADEIA'
roda estado-sempre-valida janela-g16t.sh '[ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' 'est=VALIDA' "$J" 'FALHA validade'
roda estado-valida-sem-seguranca janela-g16t.sh ' && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' ' && est=VALIDA' "$J" 'FALHA validade (valida-sem-seguranca)'
roda validade-sem-campo-seguranca janela-g16t.sh '; echo "seguranca=${SEG_FINAL:-ausente}"' '' "$J" 'FALHA validade do produtor real ilegivel'
roda seguranca-etapa-removida janela-g16t.sh 'estagio_seguranca
[ "$SEG_FINAL" = OK ] && estagio_integra' 'SEG_FINAL=OK
estagio_integra' "$J" 'FALHA janela falsa a: seguranca'
roda seguranca-medidas-rodam-apos-falha janela-g16t.sh '[ "$SEG_FINAL" = OK ] && estagio_integra' 'estagio_integra' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-nao-rc3 janela-g16t.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then VEREDITO_FINAL="SEM PROVA";' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-falha-sem-sem-prova janela-g16t.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then RC=3;' "$J" 'FALHA janela falsa (sfalha)'
roda seguranca-veredito-aceita-zero janela-g16t.sh 'grep -Eqx "running $n tests?" "$1" && ' '' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-ignora-rc janela-g16t.sh 'if [ "$2" = 0 ] && grep -Eqx "running $n tests?"' 'if grep -Eqx "running $n tests?"' "$J" 'FALHA seguranca rc'
roda seguranca-veredito-aceita-ignorado janela-g16t.sh '; 0 ignored; 0 measured; $4 filtered out" "$1" && !' '; [0-9]* ignored; 0 measured; $4 filtered out" "$1" && !' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-aceita-texto-ignorado janela-g16t.sh ''"'"'IGNORADO|SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' ''"'"'SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' "$J" 'FALHA seguranca IGNORADO texto'
roda seguranca-veredito-n-nao-numerico janela-g16t.sh '[[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo FALHA; return; }' '' "$J" 'FALHA seguranca esperado 0'
roda seguranca-n-errado janela-g16t.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=3; TETO_SEG=300' "$J" 'FALHA janela-g16t: N_SEG/TETO_SEG'
roda seguranca-teto-maior janela-g16t.sh 'N_SEG=4; TETO_SEG=300' 'N_SEG=4; TETO_SEG=840' "$J" 'FALHA janela-g16t: N_SEG/TETO_SEG'
roda seguranca-lista-nao-confere janela-g16t.sh '[ "$N_LISTA_SEG" = "$N_SEG" ] || recusa' 'true || recusa' "$J" 'FALHA janela slista'
roda seguranca-i6-nao-invalida janela-g16t.sh 'NAO apareceu na lista da placa"; v=FALHA; fi
  registra "G16T seguranca veredito' 'NAO apareceu na lista da placa"; fi
  registra "G16T seguranca veredito' "$J" 'FALHA janela falsa (si6)'
roda seguranca-sem-checar-filtrados janela-g16t.sh '; 0 measured; $4 filtered out" "$1"' '; 0 measured; [0-9]* filtered out" "$1"' "$J" 'FALHA seguranca filtrados'
roda seguranca-lista-sem-filtro janela-g16t.sh 'N_LISTA_SEG=$(lista_seguranca "$BINS" "$FILTRO_SEG")' 'N_LISTA_SEG=$(lista_seguranca "$BINS" "")' "$J" 'FALHA janela falsa a'
roda seguranca-funcao-ignora-filtro janela-g16t.sh '  "$1" $2 --ignored --list 2>/dev/null' '  "$1" --ignored --list 2>/dev/null' "$J" 'FALHA janela falsa a'
roda seguranca-exec-sem-filtro janela-g16t.sh '"$BINS" "~$FILTRO_SEG" "$BRUTO/seguranca"' '"$BINS" "-" "$BRUTO/seguranca"' "$J" 'FALHA janela falsa a'
roda seguranca-exec-filtro-exato janela-g16t.sh 'case "$3" in "~"?*) filtro=("${3#\~}");; esac' 'case "$3" in "~"?*) filtro=("${3#\~}" --exact);; esac' "$J" 'FALHA janela falsa a'
roda seguranca-sem-binario-no-marcador janela-g16t.sh 'echo "$BIN_SHA"; echo "$BINS_SHA"; echo "$BIN_SEP_SHA"; })" = "$(cat' 'echo "$BIN_SHA"; })" = "$(cat' "$J" 'FALHA janela falsa a'
roda seguranca-rc-nao-lido janela-g16t.sh '  v=$(veredito_seguranca "$out" "$rc" "$N_SEG" "$N_FILT_SEG")' '  v=$(veredito_seguranca "$out" 0 "$N_SEG" "$N_FILT_SEG")' "$J" 'FALHA janela falsa (srcruim)'
roda validade-cabecalho-do-ab janela-g16t.sh 'echo "G16T-VALIDADE v1"' 'echo "AB-VALIDADE v1"' "$J" 'FALHA validade do produtor real ilegivel'
roda validade-sem-hash-do-resumo janela-g16t.sh '[ -f "$SAIDA/g16t.resumo.tsv" ] && echo "resumo_sha256=$(sha256sum "$SAIDA/g16t.resumo.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade'
roda fim-interrompida-nao-registra janela-g16t.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" 'FALHA saneamento (fim-interrompida)'
roda saneamento-sem-rc janela-g16t.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" 'FALHA saneamento (sane-rc0)'
roda cleanup-sem-rc janela-g16t.sh '(pids:$PENDENTES)"; [ "$rc" -ne 0 ] || rc=4; }' '(pids:$PENDENTES)"; }' "$J" 'FALHA falha de cleanup (exit-rc0)'
roda marcador-nao-confere janela-g16t.sh '= "$(cat "$SAIDA/.preflight-ok")" ] || recusa' '!= "" ] || recusa' "$J" 'FALHA janela marcador binario'
roda log-preexistente-nao-recusa janela-g16t.sh '  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe' '  true || { echo "RECUSADO: o log ja existe' "$J" 'FALHA janela pre-existente'
roda congelado-nao-confere janela-g16t.sh '>> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere' '>> "$LOG" 2>&1 || true "CONGELADO.sha256 nao confere' "$J" 'FALHA janela congelado'
roda i6-nao-invalida janela-g16t.sh '[ "$v" != VALIDO ] || v="SEM PROVA"; fi' 'true; fi' "$J" 'FALHA janela falsa c'
roda tabelas-nao-conferidas janela-g16t.sh 'if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos" "$MODO_TESTE" "$STRIDE"; then' 'if false; then' "$J" 'FALHA janela falsa g'
roda estagio-falho-nao-rc3 janela-g16t.sh '  [ "$v" = VALIDO ] || RC=3' '  true' "$J" 'FALHA janela falsa b'
roda nao-mata-descendente janela-g16t.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" 'FALHA descendente que sobra'
roda compila-contagem-errada compila-g16t.sh '(chave, pre-requisitos, esperas, Pendencia)" 22 22' '(chave, pre-requisitos, esperas, Pendencia)" 21 22' "$J" 'FALHA compila-g16t: etapas'
roda compila-sem-binario-unico-do-encadeia-gpu compila-g16t.sh 'for alvo in g16t_integra g16t_separa_gpu encadeia_gpu; do' 'for alvo in g16t_integra g16t_separa_gpu; do' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda compila-sem-puros-do-encadeia-gpu compila-g16t.sh 'exige "testes puros do encadeia_gpu" 16 10 "" --test encadeia_gpu
' '' "$J" 'FALHA compila-g16t: etapas'
roda compila-sem-cubin-denso compila-g16t.sh '"cubin ok: 9 " --test microbench_g8' '"cubin ok: 8 " --test microbench_g8' "$J" 'FALHA compila-g16t: etapas'
roda compila-sem-tileiras compila-g16t.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" 'FALHA compila-b sem LASTRO_EXIGE_TILEIRAS'
roda compila-aceita-zero-testes compila-g16t.sh '"^test result: ok\. $np passed; 0 failed"' '"^test result: ok\. "' "$J" 'FALHA exige: zero passando'
roda compila-sem-checar-contagem compila-g16t.sh 'printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && ' '' "$J" 'FALHA exige: contagem do running'
roda compila-sem-linha-extra compila-g16t.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" 'FALHA exige: sem cubin ok'
roda compila-sem-binario-unico compila-g16t.sh '  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario' '  true || { echo "FALHA: esperado exatamente um binario' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda lanca-lista-sem-um-caminho lanca-g16t.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g16t.sh)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-as-fontes lanca-g16t.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-lista-sem-o-teste lanca-g16t.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v g16t_integra.rs)' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-sem-o-proprio-manifesto lanca-g16t.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" 'FALHA pacote do lanca-b nao cobre'
roda lanca-extrai-sem-substituir lanca-g16t.sh '-xmf -' '-xmkf -' "$J" 'FALHA lanca: extracao remota'
roda lanca-teto-do-envelope lanca-g16t.sh 'JANELA_ARG=janela; ENVELOPE_TETO=1060;' 'JANELA_ARG=janela; ENVELOPE_TETO=780;' "$J" 'FALHA lanca dry-run'
roda lanca-caminho-absoluto lanca-g16t.sh 'case "${!v}" in /*|*..*' 'case "${!v}" in *..*' "$J" 'FALHA lanca caminho'
roda analisador-overhead-max analisa-g16t.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-disp analisa-g16t.py 'DISP = 0.05 ' 'DISP = 0.06 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-tol-soma analisa-g16t.py 'TOL_SUM_NS = 1000 ' 'TOL_SUM_NS = 1001 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-tol-ident analisa-g16t.py 'TOL_IDENT_NS = 25 ' 'TOL_IDENT_NS = 26 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-kernels-min analisa-g16t.py 'KERNELS_MIN = Fraction(1, 2)' 'KERNELS_MIN = Fraction(51, 100)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-dominante analisa-g16t.py 'DOMINANTE = 0.08 ' 'DOMINANTE = 0.07 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-teto-vram analisa-g16t.py 'TETO_NOMINAL = 12 * 1024 ** 3 ' 'TETO_NOMINAL = 13 * 1024 ** 3 ' "$A" 'assert CRUZ_L2 == 2\.0e-6 and CRUZ_ABS == 2\.8371810914e-05 and TETO_NOM'
roda analisador-fios analisa-g16t.py 'FIOS = 3
' 'FIOS = 4
' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-camadas analisa-g16t.py 'CAMADAS = 40
' 'CAMADAS = 41
' "$A" 'assert (CAMADAS, ATENCAO, GDN) == (40, 10, 30), (CAMADAS, ATENCAO, GDN'
roda analisador-atencao analisa-g16t.py 'ATENCAO = 10
' 'ATENCAO = 11
' "$A" 'assert (CAMADAS, ATENCAO, GDN) == (40, 10, 30), (CAMADAS, ATENCAO, GDN'
roda analisador-eventos-por-camada analisa-g16t.py 'EV_PER_LAYER = 2 * NET ' 'EV_PER_LAYER = NET ' "$A" 'assert NET == 11 == len(set(STAGES)) and EV_PER_LAYER == 22'
roda analisador-alvo-so-p2 analisa-g16t.py 'ALVO_PROMPTS = ("p2", "p4") ' 'ALVO_PROMPTS = ("p2",) ' "$A" 'assert "  decisao em p2 e p4 (medidas com e fila;" in txt'
roda analisador-nada-exclusivo analisa-g16t.py 'if max(Gp / W, L / W, O / W) <= lim:' 'if max(Gp / W, L / W, O / W) < lim:' "$A" 'assert classify(8 \* BIG + 1, 0, 0, 8 \* BIG + 1, 100 \* BIG) == "KERNELS"'
roda analisador-nada-em-float analisa-g16t.py 'if max(Gp / W, L / W, O / W) <= lim:' 'if max(float(Gp / W), float(L / W), float(O / W)) <= float(lim):' "$A" 'assert classify(8 \* BIG + 1, 0, 0, 8 \* BIG + 1, 100 \* BIG) == "KERNELS"'
roda analisador-nada-so-kernels analisa-g16t.py 'if max(Gp / W, L / W, O / W) <= lim:' 'if Gp / W <= lim:' "$A" 'assert classify(30, 200, 10, 240, W) == "LANCAMENTO"'
roda analisador-kernels-exclusivo analisa-g16t.py 'if Gp >= KERNELS_MIN * P:' 'if Gp > KERNELS_MIN * P:' "$A" 'assert classify(10 \* BIG, 5 \* BIG, 5 \* BIG + 1, 20 \* BIG + 1, 50 \* BIG) == "HOST"'
roda analisador-kernels-em-float analisa-g16t.py 'if Gp >= KERNELS_MIN * P:' 'if float(Gp) / float(P) >= 0.5:' "$A" 'assert classify(10 \* BIG, 5 \* BIG, 5 \* BIG + 1, 20 \* BIG + 1, 50 \* BIG) == "HOST"'
roda analisador-maior-exclusivo analisa-g16t.py 'if m / W <= lim:' 'if m / W < lim:' "$A" 'assert classify(70, 40, 30, 150, W) == "NADA"'
roda analisador-lancamento-exclusivo analisa-g16t.py 'return "LANCAMENTO" if L >= O else "HOST"' 'return "LANCAMENTO" if L > O else "HOST"' "$A" 'assert classify(100, 150, 150, 400, W) == "LANCAMENTO"'
roda analisador-fora-sem-piso analisa-g16t.py 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)' 'L, O = SP - Gp, P - SP' "$A" 'assert r\.startswith("VALIDA") and "fora do span 0\.00%" in r, r'
roda analisador-overhead-inclusivo analisa-g16t.py 'if over[c] > fr(OVERHEAD_MAX)]' 'if over[c] >= fr(OVERHEAD_MAX)]' "$A" 'assert not cl(ms={\*\*msv("sem", 10\.1), \*\*msv("com", 10\.403)})\.startswith("SEM PROVA"), cl(m'
roda analisador-overhead-so-p2 analisa-g16t.py 'for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]' 'for c in PEQUENOS[:1] if over[c] > fr(OVERHEAD_MAX)]' "$A" 'assert cl(ms=ms)\.startswith("SEM PROVA (os proprios eventos"), c'
roda analisador-overhead-em-float analisa-g16t.py 'for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]' 'for c in PEQUENOS if float(med[(c, "com")]) / float(med[(c, "sem")]) - 1 > OVERHEAD_MAX]' "$A" 'assert not cl(ms={\*\*msv("sem", 10\.1), \*\*msv("com", 10\.403)})\.startswith("SEM PROVA"), cl(m'
roda analisador-overhead-invertido analisa-g16t.py 'over = {c: med[(c, "com")] / med[(c, "sem")] - 1 for c in PEQUENOS}' 'over = {c: med[(c, "sem")] / med[(c, "com")] - 1 for c in PEQUENOS}' "$A" 'r = cl(over=0\.031); assert r\.startswith("SEM PROVA (os proprios evento'
roda analisador-disp-ignorada analisa-g16t.py '            if abs(ms[0] - ms[1]) / media > fr(DISP):' '            if False:' "$A" 'assert cl(ms={a_: 9\.7499, b_: 10\.2501})\.startswith("SEM PROVA (janela '
roda analisador-disp-inclusiva analisa-g16t.py '            if abs(ms[0] - ms[1]) / media > fr(DISP):' '            if abs(ms[0] - ms[1]) / media >= fr(DISP):' "$A" 'assert cl(ms={a_: 9\.75, b_: 10\.25})\.startswith("VALIDA"), (via, c)'
roda analisador-soma-inclusiva analisa-g16t.py 'if G + F > P + TOL_SUM_NS * cam:' 'if G + F >= P + TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-soma-ignorada analisa-g16t.py 'if G + F > P + TOL_SUM_NS * cam:' 'if False:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-ident-inclusiva analisa-g16t.py 'if abs(SP - (G + F)) > TOL_IDENT_NS * cam:' 'if abs(SP - (G + F)) >= TOL_IDENT_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, sp, esperado, r)'
roda analisador-ident-so-um-lado analisa-g16t.py 'if abs(SP - (G + F)) > TOL_IDENT_NS * cam:' 'if SP - (G + F) > TOL_IDENT_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, sp, esperado, r)'
roda analisador-parede-acima-do-cronometro analisa-g16t.py 'if P > nsd[("gdn", "s3")] + nsd[("atn", "s3")]:' 'if P > nsd[("gdn", "s3")] + nsd[("atn", "s3")] + 1000:' "$A" 'r = cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 4}); assert r\.'
roda analisador-parede-cronometro-inclusiva analisa-g16t.py 'if P > nsd[("gdn", "s3")] + nsd[("atn", "s3")]:' 'if P >= nsd[("gdn", "s3")] + nsd[("atn", "s3")]:' "$A" 'assert not cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 5})\.startswith("SEM PROVA")'
roda analisador-parede-acima-do-harness analisa-g16t.py 'if ext is None or P > ext:' 'if ext is None:' "$A" 'r = cl(cam={(ic, "evt_s3_wall_ns"): ext + 1000}, seg={\*\*all1, (ic, '
roda analisador-eventos-perdidos-aceitos analisa-g16t.py 'if (reg, res, per) != (esp, esp, 0):' 'if False:' "$A" 'r = cl(cam={(ic, campo): valor}); assert r\.startswith("SEM PROVA (even'
roda analisador-etapa-sem-lancamento analisa-g16t.py 'if q != cam:' 'if False:' "$A" 'assert r\.startswith("SEM PROVA (eventos:") and "lancamentos" in r, (e,'
roda analisador-etapa-sem-tempo analisa-g16t.py 'if g == 0:' 'if False:' "$A" 'assert r\.startswith("SEM PROVA (eventos:") and "sem nenhum tempo" in r'
roda analisador-primeira-folga analisa-g16t.py 'if k == 0 and f != 0:' 'if False:' "$A" 'r = decide(r_, p_, s_, e_)\[0\]; assert r\.startswith("SEM PROVA (eventos'
roda analisador-validade-sem-evt-sha analisa-g16t.py ' or v["evt_sha256"] != sha_evt:' ':' "$A" 'assert decide_com_validade(r_, p_, s_, e_, t, "a", "b", "c", "d")\[0\]\.s'
roda analisador-validade-contraditoria analisa-g16t.py 'if v["rc"] != "0" or v["veredito"] != "VALIDO" or v["seguranca"] != "OK":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, s_, e_, t, "a", "b", "c", "d")\[0\]\.s'
roda analisador-validade-cabecalho analisa-g16t.py 'VALIDADE_CAB = "G16T-VALIDADE v1"' 'VALIDADE_CAB = "AB-VALIDADE v1"' "$A" 'assert VALIDADE_CAB == "G16T-VALIDADE v1" and VALIDADE_CAMPOS == ("est'
roda analisador-validade-reprova-ignorada analisa-g16t.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" 'assert decide_com_validade(r_, p_, s_, e_, val(estado="INVALIDA", rc="'
roda analisador-validade-sem-bloqueio-de-seguranca analisa-g16t.py '    if v["seguranca"] != "OK":
        return f"SEM PROVA (etapa' '    if False:
        return f"SEM PROVA (etapa' "$A" 'assert decide_com_validade(r_, p_, s_, e_, val(estado="INVALIDA", rc="'
roda analisador-envoltorio-fraco analisa-g16t.py '        return r
    except Exception as e:' '        return r
    except ZeroDivisionError as e:' "$A" 'TypeError: '"'"'NoneType'"'"' object is not iterable'
roda analisador-vram-sem-teto analisa-g16t.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" 'assert cl(pico=TETO_NOMINAL + 1)\.startswith("REPROVA (VRAM") and cl(pi'
roda analisador-vram-teto-exclusivo analisa-g16t.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if float(geral["vram_pico_processo"]) >= TETO_NOMINAL:' "$A" 'assert cl(pico=TETO_NOMINAL + 1)\.startswith("REPROVA (VRAM") and cl(pi'
roda analisador-eventos-antes-da-corretude analisa-g16t.py '    ok, motivos = corretude(pedidos, ps)
' '    erro = events_resolved(pedidos, ev)
    if erro:
        return f"SEM PROVA ({erro})", []
    ok, motivos = corretude(pedidos, ps)
' "$A" 'r = cl(cam={(ic, campo): valor}); assert r\.startswith("SEM PROVA (even'
roda analisador-estrutura-sem-eventos analisa-g16t.py '    if set(ev) != set(range(1, len(ROTEIRO) + 1)):' '    if False:' "$A" 'assert decide(\*sint(evcol=f))\[0\]\.startswith("SEM PROVA"), f'
roda analisador-corretude-hash-ignorado analisa-g16t.py 'if d["logits_hash"] != ref_hash:' 'if False:' "$A" 'r = cl(hashes={i: "ffffffffffffffff"}); assert r\.startswith("REPROVA ('
roda analisador-envoltorio-validade-fraco analisa-g16t.py '        return decide_com_validade_interno(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura)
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
roda analisador-fila-folga-max analisa-g16t.py 'QUEUE_GAP_MAX = Fraction(1, 20)' 'QUEUE_GAP_MAX = Fraction(1, 19)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-gp-kernel-max analisa-g16t.py 'GP_KERNEL_MAX = Fraction(11, 10)' 'GP_KERNEL_MAX = Fraction(12, 10)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-gp-total-max analisa-g16t.py 'GP_TOTAL_MAX = Fraction(21, 20)' 'GP_TOTAL_MAX = Fraction(22, 20)' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-tol-gp analisa-g16t.py 'TOL_GP_NS = 500 ' 'TOL_GP_NS = 501 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-folga-inclusiva analisa-g16t.py 'if Fraction(F) > gap_limit:' 'if Fraction(F) >= gap_limit:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-folga-exclusiva analisa-g16t.py 'if Fraction(F) > gap_limit:' 'if Fraction(F) > gap_limit + 1:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-folga-ignorada analisa-g16t.py 'if Fraction(F) > gap_limit:' 'if False:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-folga-so-medidos analisa-g16t.py '    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        if via != "queue":
            continue
        d = pedidos[i]
        # (0) EVIDENCIA' '    for i, (caso, via, dd) in enumerate(ROTEIRO, start=1):
        if via != "queue" or dd:
            continue
        d = pedidos[i]
        # (0) EVIDENCIA' "$A" 'r = cl(evtab={(dq, "sum"): (DURATION0\[10\] \* nlayers + dl, Fok + 1, nlayers)}'
roda analisador-gp-kernel-inclusivo analisa-g16t.py 'if pk > GP_KERNEL_MAX * nk + TOL_GP_NS:' 'if pk >= GP_KERNEL_MAX * nk + TOL_GP_NS:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-gp-kernel-sem-tolerancia analisa-g16t.py 'if pk > GP_KERNEL_MAX * nk + TOL_GP_NS:' 'if pk > GP_KERNEL_MAX * nk:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-gp-kernel-ignorado analisa-g16t.py 'if pk > GP_KERNEL_MAX * nk + TOL_GP_NS:' 'if False:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-gp-total-inclusivo analisa-g16t.py 'if pt > GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' 'if pt >= GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' "$A" 'assert not cl(dur_queue=split_evenly(tot))\.startswith("SEM PROVA")   # exactly at the vali'
roda analisador-gp-total-sem-tolerancia analisa-g16t.py 'if pt > GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' 'if pt > GP_TOTAL_MAX * nt:' "$A" 'assert not cl(dur_queue=split_evenly(tot))\.startswith("SEM PROVA")   # exactly at the vali'
roda analisador-gp-total-ignorado analisa-g16t.py 'if pt > GP_TOTAL_MAX * nt + TOL_GP_NS * NET:' 'if False:' "$A" 'r = cl(dur_queue=split_evenly(tot + 1)); assert r\.startswith("SEM PROVA (controle da fila cheia") and "G_puro total" in r, r'
roda analisador-gp-so-com-os-medidos-da-fila-trocados analisa-g16t.py '        for i in medidos(pedidos, caso, "queue"):
            cp += inteiro(pedidos[i]["evt_layers"])' '        for i in medidos(pedidos, caso, "com"):
            cp += inteiro(pedidos[i]["evt_layers"])' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES\[k\]}" in r), (k, dk, esperado, r)'
roda analisador-valida-fila-nao-chamada analisa-g16t.py '    erro = validate_queue(pedidos, ev)
    if erro:' '    erro = None
    if erro:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-falhas-ignoradas analisa-g16t.py 'if fl["evt_queue_failures"] != 0:' 'if False:' "$A" 'r = cl(cam={(i_, "evt_queue_failures"): 1}); assert r\.startswith("SEM PROVA") and "falhas da retencao" in r, (i_, r)'
roda analisador-fila-retencao-ignorada analisa-g16t.py 'if (fl["evt_queue_held"], fl["evt_queue_released"]) != (sampled_layers(n), sampled_layers(n)):' 'if False:' "$A" 'r = cl(cam={(i_, campo): v}); assert r\.startswith("SEM PROVA") and "retida" in r, (i_, campo, v, r)'
roda analisador-fila-retidas-nao-conferidas analisa-g16t.py 'if (fl["evt_queue_held"], fl["evt_queue_released"]) != (sampled_layers(n), sampled_layers(n)):' 'if (fl["evt_queue_released"],) != (sampled_layers(n),):' "$A" 'r = cl(cam={(i_, campo): v}); assert r\.startswith("SEM PROVA") and "retida" in r, (i_, campo, v, r)'
roda analisador-fila-liberadas-nao-conferidas analisa-g16t.py 'if (fl["evt_queue_held"], fl["evt_queue_released"]) != (sampled_layers(n), sampled_layers(n)):' 'if (fl["evt_queue_held"],) != (sampled_layers(n),):' "$A" 'r = cl(cam={(i_, campo): v}); assert r\.startswith("SEM PROVA") and "retida" in r, (i_, campo, v, r)'
roda analisador-fila-conta-fora-da-via analisa-g16t.py 'elif any(fl.values()):' 'elif False:' "$A" 'assert cl(cam={(ic, campo): 1})\.startswith("SEM PROVA"), campo'
roda analisador-evt-chave-da-fila analisa-g16t.py '"queue": "queue"}   # LASTRO_EVENT_PROFILE de cada via' '"queue": "on"}   # LASTRO_EVENT_PROFILE de cada via' "$A" 'assert tuple(QUEUE_FIELDS) == ("evt_queue_held"'
roda analisador-vias-evt-so-com analisa-g16t.py 'EVT_LANES = ("com", "queue")' 'EVT_LANES = ("com",)' "$A" 'assert ROTEIRO\[30:\] == \[("p3", "ref", 1), ("p3", "sem", 0), ("p3", "com", 0), ("p3", "queue", 0)\]'
roda analisador-dispersao-sem-fila analisa-g16t.py '            if abs(ms[0] - ms[1]) / media > fr(DISP):' '            if via != "queue" and abs(ms[0] - ms[1]) / media > fr(DISP):' "$A" 'assert cl(ms={a_: 9\.7499, b_: 10\.2501})\.startswith("SEM PROVA (janela invalida"), (via, c)'
roda analisador-contagens-sem-fila analisa-g16t.py '            for v_evt in EVT_LANES:
                outro =' '            for v_evt in ("com",):
                outro =' "$A" 'assert decide(r_, p_, s_, e_)\[0\]\.startswith("REPROVA (contagens")'
roda analisador-roteiro-sem-fila-descartado analisa-g16t.py 'SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("queue", 1), ("sem", 0)' 'SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("sem", 0), ("queue", 0)' "$A" 'assert ROTEIRO\[:10\] == '
roda analisador-gpuro-sem-escala analisa-g16t.py 'Gp = Fraction(af["G"], af["cam"]) * ac["cam"]' 'Gp = Fraction(af["G"], af["cam"])' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" in r0'
roda analisador-l-usa-g-da-com analisa-g16t.py 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)' 'L, O = max(Fraction(0), SP - Fraction(ac["G"])), max(Fraction(0), P - SP)' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO" in r, r'
roda analisador-o-usa-span-da-fila analisa-g16t.py 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)' 'L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - Fraction(af["SP"]))' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO" in r, r'
roda analisador-componentes-vias-trocadas analisa-g16t.py 'ac, asm = sums(pedidos, ps, ev, casos, "com"), sums(pedidos, ps, ev, casos, "sem")' 'ac, asm = sums(pedidos, ps, ev, casos, "queue"), sums(pedidos, ps, ev, casos, "sem")' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO'
roda analisador-somas-ignora-a-via analisa-g16t.py '        for i in medidos(pedidos, caso, via):
            d = pedidos[i]
            # ESTIMATIVA' '        for i in medidos(pedidos, caso, "com"):
            d = pedidos[i]
            # ESTIMATIVA' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" in r0'
roda analisador-classe-usa-g-da-com analisa-g16t.py 'classe = classify(Gp, L, O, P, W)
    vars_ = variants(c)' 'classe = classify(Fraction(ac["G"]), L, O, P, W)
    vars_ = variants(c)' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO" in r, r'
roda rust-evt-fila-nao-e-chave-valida ../../rust/moe-rt/src/event_profile.rs '        "queue" => Ok(EventProfileKey::Queue),
' '' "$RE" 'event_profile::tests::missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error ... FAILED'
roda rust-evt-fila-codigo-de-on ../../rust/moe-rt/src/event_profile.rs '        EventProfileKey::Queue => E_QUEUE,' '        EventProfileKey::Queue => E_ON,' "$RE" 'event_profile::tests::missing_key_is_off_by_default_only_the_exact_text_counts_and_an_invalid_value_is_an_error ... FAILED'
roda rust-evt-liga-so-com-on ../../rust/moe-rt/src/event_profile.rs 'decode_with_logits && evt != EventProfileKey::Off && chain_on' 'decode_with_logits && evt == EventProfileKey::On && chain_on' "$RE" 'event_profile::tests::turns_on_only_with_key_on_chain_on_and_decode_with_logits ... FAILED'
roda rust-evt-inicia-fila-sempre ../../rust/moe-rt/src/event_profile.rs 'k == EventProfileKey::Queue,' 'true,' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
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
roda rust-evt-abre-nao-solta ../../rust/moe-rt/src/event_profile.rs '        release_hold(l, g, false);
        let idx = l.next_layer;' '        let idx = l.next_layer;' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-abre-perde-a-via ../../rust/moe-rt/src/event_profile.rs 'queue: l.queue, stride' 'queue: false, stride' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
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
roda analisador-descida-ignorada analisa-g16t.py 'if D < SP - TOL_SUM_NS * cam:' 'if False:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or ("pedido %d" % iq in r and "descida incoerente com o span" in r)), (dq_, esperado, r)'
roda analisador-descida-inclusiva analisa-g16t.py 'if D < SP - TOL_SUM_NS * cam:' 'if D <= SP - TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-descida-sem-tolerancia analisa-g16t.py 'if D < SP - TOL_SUM_NS * cam:' 'if D < SP:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-descida-tolerancia-dobrada analisa-g16t.py 'if D < SP - TOL_SUM_NS * cam:' 'if D < SP - 2 * TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or ("pedido %d" % iq in r and "descida incoerente com o span" in r)), (dq_, esperado, r)'
roda analisador-descida-campo-trocado analisa-g16t.py 'F, SP, D = inteiro(d["evt_sum_gap_ns"]), inteiro(d["evt_span_ns"]), inteiro(d["evt_descent_ns"])' 'F, SP, D = inteiro(d["evt_sum_gap_ns"]), inteiro(d["evt_span_ns"]), inteiro(d["evt_s3_wall_ns"])' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or ("pedido %d" % iq in r and "descida incoerente com o span" in r)), (dq_, esperado, r)'
roda analisador-variants-sem-delta analisa-g16t.py '"sem o custo dos eventos": classify(Gp, L_d, O, Pd, Wd),' '"sem o custo dos eventos": classify(Gp, L, O, P, W),' "$A" 'r, ls_ = decide(\*sint(over=0\.02, \*\*{\*\*base_c, "fora": 14000})); assert r\.startswith("NAO D'
roda analisador-variants-sem-base analisa-g16t.py '"sem a folga de base": classify(Gp, max(Fraction(0), L - base_gap), O, P, W),' '"sem a folga de base": classify(Gp, L, O, P, W),' "$A" 'assert variants({\*\*cv, "base_gap": Fraction(20)}) == {"crua": "LANCAMENTO"'
roda analisador-variants-so-as-duas-primeiras analisa-g16t.py '            "sem os dois": classify(Gp, L_dg, O, Pd, Wd)}' '            "sem os dois": classify(Gp, L, O, P, W)}' "$A" 'assert variants({\*\*cv, "event_cost": Fraction(20)}) == {"crua": "LANCAMENTO"'
roda analisador-variants-base-e-delta analisa-g16t.py '"sem a folga de base": classify(Gp, max(Fraction(0), L - base_gap), O, P, W),' '"sem a folga de base": classify(Gp, max(Fraction(0), L - D), O, P, W),' "$A" 'assert variants({\*\*cv, "event_cost": Fraction(20)}) == {"crua": "LANCAMENTO"'
roda analisador-nao-decide-ignorado analisa-g16t.py 'if len(set(vars_.values())) != 1:
        return "NAO DECIDE (a classe' 'if False:
        return "NAO DECIDE (a classe' "$A" 'r, ls_ = decide(\*sint(over=0\.02, \*\*{\*\*base_c, "fora": 14000})); assert r\.startswith("NAO D'
roda analisador-nao-decide-so-crua-e-delta analisa-g16t.py 'if len(set(vars_.values())) != 1:
        return "NAO DECIDE (a classe' 'if vars_["crua"] != vars_["sem o custo dos eventos"]:
        return "NAO DECIDE (a classe' "$A" 'assert r\.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos ou da folg'
roda analisador-delta-sem-piso analisa-g16t.py 'event_cost = max(Fraction(0), ac["W"] - asm["W"])' 'event_cost = ac["W"] - asm["W"]' "$A" 'assert cl(over=-0\.02)\.startswith("VALIDA")      # com mais rapido que sem dentro do ruido '
roda analisador-delta-invertido analisa-g16t.py 'event_cost = max(Fraction(0), ac["W"] - asm["W"])' 'event_cost = max(Fraction(0), asm["W"] - ac["W"])' "$A" 'r, ls_ = decide(\*sint(over=0\.02, \*\*{\*\*base_c, "fora": 14000})); assert r\.startswith("NAO D'
roda analisador-delta-p-nao-corrigido analisa-g16t.py 'Pd, Wd = max(P_s - D, Fraction(1)) * fac, max(W - D, Fraction(1))' 'Pd, Wd = P, max(W - D, Fraction(1))' "$A" 'r, ls_ = decide(\*sint(over=0\.02, \*\*{\*\*base_c, "fora": 14000})); assert r\.startswith("NAO D'
roda analisador-base-e-a-folga-da-com analisa-g16t.py 'base_gap = Fraction(af["F"], af["cam"]) * ac["cam"] ' 'base_gap = Fraction(ac["F"]) ' "$A" 'assert r\.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, r'
roda analisador-parte-i-invertida analisa-g16t.py '"interval_delta": Fraction(ac["G"]) - Gp,' '"interval_delta": Gp - Fraction(ac["G"]),' "$A" 'assert "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) -0\.0396 ms/tok'
roda analisador-parte-ii-so-da-fila analisa-g16t.py '"com_gap": Fraction(ac["F"]),' '"com_gap": Fraction(af["F"]),' "$A" '"via com 1\.2000 ms/token, via fila (base, com a GPU segurada) 0\.0000 ms/token" in t_'
roda analisador-nome-host-no-relato analisa-g16t.py 'nao e tempo do host, e o que sobra do span da via com depois do kernel puro' 'o que o host acrescenta dentro do span' "$A" 'assert r\.startswith("VALIDA") and "nao e tempo do host, e o que sobra do span da via com depois do kernel puro): 0\.00%" in txt_, (r, txt_)'
roda analisador-rotulo-l-do-kernel analisa-g16t.py 'ms/token de delta do intervalo ini->fim, com menos fila' 'ms/token de L do kernel' "$A" 'assert "o que o host acrescenta" not in t_ and "o que o host acrescenta" not in r and "L do kernel" not in t_'
roda janela-sep-sem-etapa janela-g16t.sh '  [ "$v" = OK ] && separation_check
' '
' "$J" 'FALHA janela falsa (sepfalha)'
roda janela-sep-rc-nao-lido janela-g16t.sh 'v=$(veredito_seguranca "$out" "$rc" 1 "$SEP_FILTERED")' 'v=$(veredito_seguranca "$out" 0 1 "$SEP_FILTERED")' "$J" 'FALHA janela falsa (seprcruim)'
roda janela-sep-sem-linha-de-medidas janela-g16t.sh '[ "$v" != OK ] || grep -q '"'"'gpu(Sum) us: '"'"' "$out" ||' '[ "$v" != OK ] || true ||' "$J" 'FALHA janela falsa (sepnolinha)'
roda janela-sep-lista-nao-conferida janela-g16t.sh '[ "$SEP_LISTED" = 1 ] ||' '[ "$SEP_LISTED" -ge 0 ] ||' "$J" 'FALHA janela seplista'
roda janela-sep-teto-sem-limite janela-g16t.sh '[ "$SEP_TIMEOUT" -le 90 ]' '[ "$SEP_TIMEOUT" -le 3000 ]' "$J" 'FALHA janela septeto'
roda janela-sep-teto-acima-do-criterio janela-g16t.sh '[ "$SEP_TIMEOUT" -le 90 ]' '[ "$SEP_TIMEOUT" -le 300 ]' "$J" 'FALHA janela septeto 91'
roda janela-sep-teto-exclui-90 janela-g16t.sh '[ "$SEP_TIMEOUT" -le 90 ]' '[ "$SEP_TIMEOUT" -lt 90 ]' "$J" 'FALHA janela septeto 90'
roda janela-sep-padrao-maior janela-g16t.sh 'SEP_TIMEOUT=${G16T_SEP_TIMEOUT:-90}' 'SEP_TIMEOUT=${G16T_SEP_TIMEOUT:-300}' "$J" 'FALHA janela-g16t.sh: filtro da separacao diferente do teste Rust'
roda janela-sep-filtro-nao-exato janela-g16t.sh 'lanca_lastro_teste STAGE "$BIN_SEP" "$SEP_TEST" "$BRUTO/separacao"' 'lanca_lastro_teste STAGE "$BIN_SEP" "~gpu_g16t" "$BRUTO/separacao"' "$J" 'FALHA janela falsa (sepfalha)'
roda janela-sep-sem-sha-no-registro janela-g16t.sh 'registra "binario g16t_separa_gpu sha256: $BIN_SEP_SHA"
' '
' "$J" 'FALHA janela falsa: separacao na janela valida'
roda janela-sep-nome-do-teste janela-g16t.sh 'SEP_TEST=gpu_g16t_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock;' 'SEP_TEST=gpu_g16t_separa_a_espera;' "$J" 'FALHA janela-g16t.sh: filtro da separacao diferente do teste Rust'
roda compila-sem-binario-da-separacao compila-g16t.sh 'for alvo in g16t_integra g16t_separa_gpu encadeia_gpu; do' 'for alvo in g16t_integra encadeia_gpu; do' "$J" 'FALHA compila-b: sem a checagem de binario unico'
roda rust-evt-novo-consulta-device ../../rust/moe-rt/src/event_profile.rs '        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS || p.is_null() {' '        if r != cuda_core::sys::cudaError_enum_CUDA_SUCCESS || p.is_null() || { let cu_device = 0; cu_device == 1 } {' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-teste-gpu-sem-espera-entre-marcas ../../rust/moe-rt/tests/g16t_separa_gpu.rs '        busy_wait(between_us);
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
roda analisador-ordem-violacao-ignorada analisa-g16t.py '        if violation_o != 0:' '        if False:' "$A" 'assert r\.startswith("SEM PROVA (controle da fila cheia") and "antecede a marca de liberacao" in r'
roda analisador-ordem-sem-marca-ignorada analisa-g16t.py '        if missing_o != 0:' '        if False:' "$A" 'indisponivel em 1 camadas'
roda analisador-ordem-contagem-incompleta analisa-g16t.py '        if ok_o != nlayers_o:' '        if False:' "$A" 'conferida em %d de %d camadas'
roda analisador-ordem-ok-excede analisa-g16t.py '        if ok_o != nlayers_o:' '        if ok_o < nlayers_o:' "$A" 'order_ok"): nlayers + 1}).startswith'
roda analisador-descida-estrito analisa-g16t.py '        if D < SP - TOL_SUM_NS * cam:' '        if D <= SP - TOL_SUM_NS * cam:' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-descida-tolerancia-maior analisa-g16t.py '        if D < SP - TOL_SUM_NS * cam:' '        if D < SP - TOL_SUM_NS * cam - 1:' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA"'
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
roda rust-teste-gpu-sem-consulta-do-primeiro-evento ../../rust/moe-rt/tests/g16t_separa_gpu.rs '            if !event_profile::first_event_done_test_only(Duration::from_millis(200)) {' '            if false && !event_profile::first_event_done_test_only(Duration::from_millis(200)) {' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-descida-depende-do-caso ../../rust/moe-rt/tests/g16t_separa_gpu.rs '        event_profile::descent_start();
        busy_wait(long_us);' '        event_profile::descent_start();
        busy_wait(if early { 0 } else { long_us });' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-abertura-precoce-fora-do-lugar ../../rust/moe-rt/tests/g16t_separa_gpu.rs '        if early {
            // EARLY release' '        if early && between_us == u64::MAX {
            // EARLY release' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda analisador-descida-acima-da-parede-ignorada analisa-g16t.py '        if D > P:' '        if False:' "$A" 'r = cl(cam={(i, "evt_descent_ns"): Pq + 1}); assert r.startswith("SEM PROVA (intervalos incoerentes")'
roda analisador-descida-parede-folga-de-1ns analisa-g16t.py '        if D > P:' '        if D > P + 1:' "$A" 'r = cl(cam={(i, "evt_descent_ns"): Pq + 1}); assert r.startswith("SEM PROVA (intervalos incoerentes")'
roda analisador-descida-parede-exclusiva analisa-g16t.py '        if D > P:' '        if D >= P:' "$A" 'assert r\.startswith("VALIDA (NENHUM COMPONENTE")'
roda janela-deadline-guarda-removida janela-g16t.sh '[ "$((10#$teto))" -le 0 ]' '[ "$((10#$teto))" -lt 0 ]' "$J" 'FALHA deadline remaining 0'
roda janela-deadline-sem-validacao-inteiro janela-g16t.sh '! [[ "$teto" =~ ^[0-9]+$ ]] || ' '' "$J" "FALHA deadline ceiling"
roda janela-deadline-etapa-le-duas-vezes janela-g16t.sh '[ "$teto" != STAGE ] || teto=$(remaining)' '[ "$teto" != STAGE ] || { remaining > /dev/null; teto=$(remaining); }' "$J" 'FALHA deadline remaining'
roda janela-deadline-define-etapa-duas-leituras janela-g16t.sh 'DEADLINE=$((a + r))' 'DEADLINE=$(( $(now) + r ))' "$J" 'FALHA deadline define_etapa'
roda janela-deadline-kill-zero janela-g16t.sh '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { LASTRO_PID=; return 1; }' ':' "$J" 'FALHA deadline kill 0'
roda janela-deadline-seguranca-sem-guarda janela-g16t.sh ' || { registra "G16T: SEM PROVA, the stage deadline expired before launch (seguranca): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }' '' "$J" 'FALHA deadline: launches'
roda janela-deadline-separacao-sem-guarda janela-g16t.sh ' || { registra "G16T: SEM PROVA, the stage deadline expired before launch (separacao): the binary was not started"; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }' '' "$J" 'FALHA deadline: launches'
roda janela-deadline-eventos-sem-guarda janela-g16t.sh ' || { registra "G16T: SEM PROVA, the stage deadline expired before launch (eventos): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; return; }' '' "$J" 'FALHA deadline: launches'
roda janela-deadline-eventos-restante-duas-leituras janela-g16t.sh 'lanca_lastro_teste STAGE "$BINL"' 'lanca_lastro_teste "$(remaining)" "$BINL"' "$J" 'FALHA deadline: launches'
roda compila-deadline-teto-zero-aceito compila-g16t.sh '^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: G16T_TETO_COMPILA' '^[0-9]{1,6}$ ]] || { echo "RECUSADO: G16T_TETO_COMPILA' "$J" 'FALHA deadline compila ceiling'
roda mutantes-deadline-teto-zero-aceito mutantes-g16t.sh '^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: G16T_MUT_TETO' '^[0-9]{1,6}$ ]] || { echo "RECUSADO: G16T_MUT_TETO' "$J" 'FALHA deadline mutantes ceiling'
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
roda rust-teste-gpu-preparacao-sem-mensagem-distinta ../../rust/moe-rt/tests/g16t_separa_gpu.rs 'panic!("PREPARATION FAILURE:' 'panic!("failure:' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda janela-deadline-kill-config-sem-validacao janela-g16t.sh '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid' '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[0-9]{1,4}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid' "$J" 'FALHA deadline kill config'
roda janela-deadline-kill-config-sem-valor janela-g16t.sh 'RECUSADO: LASTRO_KILL_APOS invalid '"'"'${LASTRO_KILL_APOS}'"'"' (positive integer up to 9999; 0 would disable the safety KILL)' 'RECUSADO: LASTRO_KILL_APOS invalid (positive integer up to 9999; 0 would disable the safety KILL)' "$J" 'FALHA deadline kill config'
roda rust-teste-gpu-folga-queue-limite-relaxado ../../rust/moe-rt/tests/g16t_separa_gpu.rs 'assert!(f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' 'assert!(f50.sum_gap_ns() <= 1_000_000 * LAYERS, "queue lane gap above 1000 ns' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-folga-queue-assertion-removed ../../rust/moe-rt/tests/g16t_separa_gpu.rs 'assert!(f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' 'assert!(true || f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
roda rust-teste-gpu-folga-queue-volta-a-5-por-cento ../../rust/moe-rt/tests/g16t_separa_gpu.rs 'assert!(f50.sum_gap_ns() <= 1000 * LAYERS, "queue lane gap above 1000 ns' 'assert!(f50.sum_gap_ns() as f64 <= 0.05 * f50.span_ns as f64, "queue lane gap above 1000 ns' "$RT" 'the_gpu_harness_only_uses_the_module_test_api_and_the_wait_comes_between_before_and_launch ... FAILED'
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
roda analisador-fila-piso-constante-mais-um analisa-g16t.py 'QUEUE_GAP_FLOOR_NS = 1000 ' 'QUEUE_GAP_FLOOR_NS = 1001 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-piso-constante-menos-um analisa-g16t.py 'QUEUE_GAP_FLOOR_NS = 1000 ' 'QUEUE_GAP_FLOOR_NS = 999 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-piso-removido-da-regra analisa-g16t.py 'QUEUE_GAP_MAX * SP + QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_MAX * SP' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-piso-operador-menos analisa-g16t.py 'QUEUE_GAP_MAX * SP + QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_MAX * SP - QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3")'
roda analisador-fila-transicoes-igual-a-etapas analisa-g16t.py 'TRANSITIONS = NET - 1 ' 'TRANSITIONS = NET ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-transicoes-menos-uma analisa-g16t.py 'TRANSITIONS = NET - 1 ' 'TRANSITIONS = NET - 2 ' "$A" 'assert const == lit and txt in crit, (const, lit, txt)'
roda analisador-fila-piso-sem-transicoes analisa-g16t.py 'QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_FLOOR_NS * cam' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
roda analisador-fila-piso-sem-camadas analisa-g16t.py 'QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam' 'QUEUE_GAP_FLOOR_NS * TRANSITIONS' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)'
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
roda analisador-fila-limite-mostrado-arredondado analisa-g16t.py 'str(gap_limit) if gap_limit.denominator == 1 else f"{gap_limit.numerator}/{gap_limit.denominator} (= {float(gap_limit):.3f})"' 'f"{float(gap_limit):.0f}"' "$A" 'assert f"total gap {F_} ns" in r'
roda analisador-fila-maior-folga-aceita-arredondada analisa-g16t.py 'max_ok=gap_limit.numerator // gap_limit.denominator' 'max_ok=round(gap_limit)' "$A" 'assert f"total gap {F_} ns" in r'
roda analisador-fila-maior-folga-aceita-mais-um analisa-g16t.py 'max_ok=gap_limit.numerator // gap_limit.denominator' 'max_ok=gap_limit.numerator // gap_limit.denominator + 1' "$A" 'assert f"total gap {F_} ns" in r'
roda rust-evt-stride-aceita-zero-a-esquerda ../../rust/moe-rt/src/event_profile.rs ' && !text.starts_with('"'"'0'"'"')' '' "$RE" 'event_profile::tests::the_stride_key_only_accepts_an_integer_from_1_to_64_and_absent_means_1 ... FAILED'
roda rust-evt-stride-maximo-65 ../../rust/moe-rt/src/event_profile.rs 'pub const MAX_STRIDE: u64 = 64;' 'pub const MAX_STRIDE: u64 = 65;' "$RE" 'event_profile::tests::the_stride_key_only_accepts_an_integer_from_1_to_64_and_absent_means_1 ... FAILED'
roda rust-evt-stride-aceita-sinal ../../rust/moe-rt/src/event_profile.rs ' && text.bytes().all(|b| b.is_ascii_digit())' '' "$RE" 'event_profile::tests::the_stride_key_only_accepts_an_integer_from_1_to_64_and_absent_means_1 ... FAILED'
roda rust-evt-stride-ausente-vale-2 ../../rust/moe-rt/src/event_profile.rs '        None => Ok(1),
        Some(t) => parse_stride(t),' '        None => Ok(2),
        Some(t) => parse_stride(t),' "$RE" 'event_profile::tests::the_stride_key_only_accepts_an_integer_from_1_to_64_and_absent_means_1 ... FAILED'
roda rust-evt-stride-fixa-zero ../../rust/moe-rt/src/event_profile.rs 'pub fn set_stride(k: u64) -> Result<(), String> {
    if (1..=MAX_STRIDE).contains(&k) {' 'pub fn set_stride(k: u64) -> Result<(), String> {
    if k <= MAX_STRIDE {' "$RE" 'event_profile::tests::the_stride_key_only_accepts_an_integer_from_1_to_64_and_absent_means_1 ... FAILED'
roda rust-evt-amostra-sem-passo ../../rust/moe-rt/src/event_profile.rs '    (layer + step) % stride == 0
' '    layer % stride == 0
' "$RE" 'event_profile::tests::sampling_follows_the_rotating_offset_and_stride_1_samples_every_layer ... FAILED'
roda rust-evt-amostra-produto ../../rust/moe-rt/src/event_profile.rs '    (layer + step) % stride == 0
' '    (layer * step) % stride == 0
' "$RE" 'event_profile::tests::sampling_follows_the_rotating_offset_and_stride_1_samples_every_layer ... FAILED'
roda rust-evt-amostra-resto-um ../../rust/moe-rt/src/event_profile.rs '    (layer + step) % stride == 0
' '    (layer + step) % stride == 1
' "$RE" 'event_profile::tests::sampling_follows_the_rotating_offset_and_stride_1_samples_every_layer ... FAILED'
roda rust-evt-conta-esperada-sem-ultimo-passo ../../rust/moe-rt/src/event_profile.rs '    (0..steps).map(|s| (0..layers)' '    (0..steps.saturating_sub(1)).map(|s| (0..layers)' "$RE" 'event_profile::tests::sampling_follows_the_rotating_offset_and_stride_1_samples_every_layer ... FAILED'
roda rust-evt-abre-nao-conta-vistas ../../rust/moe-rt/src/event_profile.rs '        g.layers_seen.fetch_add(1, Ordering::SeqCst);
' '' "$RE" 'event_profile::tests::an_unsampled_layer_gets_no_opening_time_and_every_layer_is_counted_as_seen ... FAILED'
roda rust-evt-abre-todas-com-relogio ../../rust/moe-rt/src/event_profile.rs 't_open: if sampled { Some(Instant::now()) } else { None }' 't_open: Some(Instant::now())' "$RE" 'event_profile::tests::an_unsampled_layer_gets_no_opening_time_and_every_layer_is_counted_as_seen ... FAILED'
roda rust-evt-abre-indice-nao-avanca ../../rust/moe-rt/src/event_profile.rs 'next_layer: idx + 1,' 'next_layer: idx,' "$RE" 'event_profile::tests::an_unsampled_layer_gets_no_opening_time_and_every_layer_is_counted_as_seen ... FAILED'
roda rust-evt-abre-metade-inclui-a-20 ../../rust/moe-rt/src/event_profile.rs 'first_half: idx < FIRST_HALF_LAYERS,' 'first_half: idx <= FIRST_HALF_LAYERS,' "$RE" 'event_profile::tests::an_unsampled_layer_gets_no_opening_time_and_every_layer_is_counted_as_seen ... FAILED'
roda rust-evt-abre-amostra-sempre ../../rust/moe-rt/src/event_profile.rs 'let sampled = is_sampled(idx, l.step_idx, l.stride);' 'let sampled = true;' "$RE" 'event_profile::tests::an_unsampled_layer_gets_no_opening_time_and_every_layer_is_counted_as_seen ... FAILED'
roda rust-evt-descida-inicio-sem-amostra ../../rust/moe-rt/src/event_profile.rs 'if l.active && l.sampled {
            // via `queue`: a fila' 'if l.active {
            // via `queue`: a fila' "$RE" 'event_profile::tests::unsampled_layers_do_nothing_in_the_descent_and_the_close_and_leave_the_counters_alone ... FAILED'
roda rust-evt-descida-fim-sem-amostra ../../rust/moe-rt/src/event_profile.rs 'if l.active && l.sampled {
            if let Some(t) = l.t_descent.take() {' 'if l.active {
            if let Some(t) = l.t_descent.take() {' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-metade-nao-soma-gpu ../../rust/moe-rt/src/event_profile.rs '            self.half_gpu_ns[e].fetch_add(*ns, Ordering::SeqCst);' '            self.half_gpu_ns[e].fetch_add(0, Ordering::SeqCst);' "$RE" 'event_profile::tests::the_first_half_subset_accumulates_only_what_it_is_given ... FAILED'
roda rust-evt-metade-nao-conta-camada ../../rust/moe-rt/src/event_profile.rs '        self.half_layers.fetch_add(1, Ordering::SeqCst);
        for (e, ns)' '        for (e, ns)' "$RE" 'event_profile::tests::the_first_half_subset_accumulates_only_what_it_is_given ... FAILED'
roda rust-evt-zera-sem-metade ../../rust/moe-rt/src/event_profile.rs '.chain(self.launches.iter()).chain(self.half_gpu_ns.iter())' '.chain(self.launches.iter())' "$RE" 'event_profile::tests::the_first_half_subset_accumulates_only_what_it_is_given ... FAILED'
roda rust-evt-zera-sem-vistas ../../rust/moe-rt/src/event_profile.rs 'for c in [&self.layers, &self.layers_seen, &self.half_layers, &self.steps,' 'for c in [&self.layers, &self.half_layers, &self.steps,' "$RE" 'event_profile::tests::the_first_half_subset_accumulates_only_what_it_is_given ... FAILED'
roda rust-evt-foto-sem-vistas ../../rust/moe-rt/src/event_profile.rs '            layers_seen: self.layers_seen.load(Ordering::SeqCst),
' '            layers_seen: 0,
' "$RE" 'event_profile::tests::an_unsampled_layer_gets_no_opening_time_and_every_layer_is_counted_as_seen ... FAILED'
roda rust-evt-foto-sem-metade-gpu ../../rust/moe-rt/src/event_profile.rs '            f.half_gpu_ns[e] = self.half_gpu_ns[e].load(Ordering::SeqCst);
' '' "$RE" 'event_profile::tests::the_first_half_subset_accumulates_only_what_it_is_given ... FAILED'
roda rust-evt-inicio-le-stride-sempre ../../rust/moe-rt/src/event_profile.rs 'if on { stride()? } else { 1 }' 'stride()?' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda rust-evt-inicio-passo-fixo ../../rust/moe-rt/src/event_profile.rs 'let step_idx = GLOBAL.steps.load(Ordering::SeqCst);' 'let step_idx = 0;' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-registra-sem-guarda-de-amostra ../../rust/moe-rt/src/event_profile.rs 'if !l.active || l.t_open.is_none() {
            return;
        }' 'if !l.active {
            return;
        }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-fecha-sem-guarda-de-amostra ../../rust/moe-rt/src/event_profile.rs 'let Some(t0) = l.t_open.take() else { return };' 'let t0 = l.t_open.take().unwrap_or_else(Instant::now);' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-fecha-sem-metade ../../rust/moe-rt/src/event_profile.rs 'if l.first_half {
                GLOBAL.add_first_half(&layer_gpu);
            }' 'if false {
                GLOBAL.add_first_half(&layer_gpu);
            }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-fecha-metade-sempre ../../rust/moe-rt/src/event_profile.rs 'if l.first_half {
                GLOBAL.add_first_half(&layer_gpu);
            }' 'if true {
                GLOBAL.add_first_half(&layer_gpu);
            }' "$RE" 'event_profile::tests::the_queue_lane_only_holds_with_an_active_queue_step_once_per_layer_and_open_layer_releases_before_restarting ... FAILED'
roda rust-evt-stride-lido-fora-do-comeco-do-passo ../../rust/moe-rt/src/event_profile.rs '(on, k == EventProfileKey::Queue, if on { stride()? } else { 1 })' '(on, k == EventProfileKey::Queue, 1)' "$RE" 'event_profile::tests::each_mark_is_in_its_file_the_right_number_of_times_and_no_other_source_cites_the_module ... FAILED'
roda harness-pretest-sem-ref ../../rust/moe-rt/tests/g16t_integra.rs 'vec![p(Ref, true), p(Sem, true), p(Com, true), p(Sem, false)' 'vec![p(Sem, true), p(Com, true), p(Sem, false)' "$RI" 'the_pretest_script_is_p2_only_with_ten_decode_steps_and_lanes_sem_and_com ... FAILED'
roda harness-pretest-nove-passos ../../rust/moe-rt/tests/g16t_integra.rs 'const DECODE_PRETESTE: usize = 10;' 'const DECODE_PRETESTE: usize = 9;' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-stride-padrao-7 ../../rust/moe-rt/tests/g16t_integra.rs 'const STRIDE_PADRAO: u64 = 8;' 'const STRIDE_PADRAO: u64 = 7;' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-metade-ate-21 ../../rust/moe-rt/tests/g16t_integra.rs '        for layer in 0..20u64 {
            if (layer + step) % stride == 0 {' '        for layer in 0..21u64 {
            if (layer + step) % stride == 0 {' "$RI" 'expected_sampled_counts_match_the_hand_computed_values_for_the_starting_stride ... FAILED'
roda harness-metade-sem-deslocamento ../../rust/moe-rt/tests/g16t_integra.rs '            if (layer + step) % stride == 0 {
                n += 1;' '            if layer % stride == 0 {
                n += 1;' "$RI" 'expected_sampled_counts_match_the_hand_computed_values_for_the_starting_stride ... FAILED'
roda harness-modo-aceita-qualquer ../../rust/moe-rt/tests/g16t_integra.rs '        Some(o) => Err(format!("LASTRO_G16T_MODE invalid '"'"'{o}'"'"' (use full or pretest)")),' '        Some(_) => Ok(false),' "$RI" 'the_pretest_script_is_p2_only_with_ten_decode_steps_and_lanes_sem_and_com ... FAILED'
roda harness-conta-esperada-sem-amostra ../../rust/moe-rt/tests/g16t_integra.rs 'let expected_evt_layers = expected_sampled_layers(40, expected_evt_steps, stride);' 'let expected_evt_layers = 40 * expected_evt_steps;' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-sem-conferir-vistas ../../rust/moe-rt/tests/g16t_integra.rs '            && (fe.layers_seen, fe.half_layers) == (if with_events { expected_seen } else { 0 }, expected_half)
' '' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-sem-fixar-o-stride ../../rust/moe-rt/tests/g16t_integra.rs '    event_profile::set_stride(stride).unwrap_or_else(|e| sem_prova(&e));
' '' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-stride-ambiente-permitido ../../rust/moe-rt/tests/g16t_integra.rs '"LASTRO_EVENT_PROFILE", "LASTRO_EVENT_PROFILE_STRIDE"].iter().any' '"LASTRO_EVENT_PROFILE"].iter().any' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-resumo-sem-stride ../../rust/moe-rt/tests/g16t_integra.rs '        ("stride", stride.to_string()),
' '' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-resumo-sem-modo ../../rust/moe-rt/tests/g16t_integra.rs '        ("mode", if pretest { "pretest" } else { "full" }.to_string()),
' '' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-tabela-sem-metade-gpu ../../rust/moe-rt/tests/g16t_integra.rs 'fe.gap_ns[e], fe.launches[e], fe.half_gpu_ns[e]));' 'fe.gap_ns[e], fe.launches[e], 0));' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-fila-esperada-40 ../../rust/moe-rt/tests/g16t_integra.rs 'let expected_queue = if ped.braco == Braco::Queue { expected_evt_layers } else { 0 };' 'let expected_queue = if ped.braco == Braco::Queue { expected_seen } else { 0 };' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-pedidos-do-modo-fixo ../../rust/moe-rt/tests/g16t_integra.rs '    let plano = script_for_mode(pretest);' '    let plano = roteiro();' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda harness-casos-do-modo-fixo ../../rust/moe-rt/tests/g16t_integra.rs '    for &(caso, decode) in &casos {
        let dir' '    for &(caso, decode) in CASOS.iter() {
        let dir' "$RI" 'the_harness_sets_the_frozen_stride_and_checks_every_sampled_count_and_table_column ... FAILED'
roda analisador-amostra-k-fixo analisa-g16t.py '    k = STRIDE if k is None else k
    return sum(1 for st in range(n) for ly in range(CAMADAS)' '    k = STRIDE
    return sum(1 for st in range(n) for ly in range(CAMADAS)' "$A" 'assert \[sampled_layers(n_) for n_ in (1, 2, 3)\] == \[5, 10, 15\] and sampled_layers(7, 7) =='
roda analisador-amostra-sem-deslocamento analisa-g16t.py 'for ly in range(CAMADAS) if (ly + st) % k == 0)' 'for ly in range(CAMADAS) if ly % k == 0)' "$A" 'assert \[sampled_layers(n_) for n_ in (1, 2, 3)\] == \[5, 10, 15\] and sampled_layers(7, 7) =='
roda analisador-metade-sem-deslocamento analisa-g16t.py 'for ly in range(FIRST_HALF) if (ly + st) % k == 0)' 'for ly in range(FIRST_HALF) if ly % k == 0)' "$A" 'assert sampled_half(1) == 3 and sampled_half(2) == 5 and sampled_half(8) == 20 and sampled'
roda analisador-metade-21 analisa-g16t.py 'FIRST_HALF = 20 ' 'FIRST_HALF = 21 ' "$A" 'assert (STRIDE, FIRST_HALF, TOL_HALF, RES_FLOOR_NS, DECODE_PRETEST) == (8, 20, Fraction(1,'
roda analisador-stride-7 analisa-g16t.py 'STRIDE = 8 ' 'STRIDE = 7 ' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-tolerancia-metade-larga analisa-g16t.py 'TOL_HALF = Fraction(1, 20)' 'TOL_HALF = Fraction(3, 50)' "$A" 'assert (STRIDE, FIRST_HALF, TOL_HALF, RES_FLOOR_NS, DECODE_PRETEST) == (8, 20, Fraction(1,'
roda analisador-tolerancia-metade-estrita analisa-g16t.py '            if abs(f1 - f2) > TOL_HALF:' '            if abs(f1 - f2) >= TOL_HALF:' "$A" 'assert frac_diff_pair(lane, d_ok) is None, (lane, d_ok, float(dmax))'
roda analisador-representatividade-desligada analisa-g16t.py '    erro = representativeness(pedidos, ev)
    if erro:' '    erro = None
    if erro:' "$A" 'r = cl(evcol=skew_lane(lane, D_OK\[lane\] + 1)); assert r\.startswith("NAO DECIDE (sample not'
roda analisador-representatividade-so-etapas analisa-g16t.py '        unidades = [(e, (e,)) for e in STAGES] + [(f"grupo {g}", st) for g, st in GROUPS]' '        unidades = [(e, (e,)) for e in STAGES]' "$A" 'assert group_shift(lane, lo) is None and r_hi is not None and r_hi\.startswith(f"lane {lane'
roda analisador-representatividade-so-com analisa-g16t.py '    for lane in EVT_LANES:
        tot, half, nl, nh' '    for lane in EVT_LANES[:1]:
        tot, half, nl, nh' "$A" 'assert r is not None and r\.startswith(f"lane {lane}: exp_gate_up weighs") and "above the l'
roda analisador-representatividade-sem-subconjunto analisa-g16t.py '        if nh == 0 or nl - nh == 0:' '        if False:' "$A" 'assert r4 is not None and r4\.startswith("lane com: one of the two layer subsets has no sam'
roda analisador-piso-estrito analisa-g16t.py '        if Fraction(af["gpu"][e]) / af["cam"] < RES_FLOOR_NS:' '        if Fraction(af["gpu"][e]) / af["cam"] <= RES_FLOOR_NS:' "$A" 'r, ls_ = decide(\*sint(dur=\[5000\] \* NET, gap=\[0\] \* NET)); t_ = "\\n"\.join(ls_); assert "(rep'
roda analisador-piso-4000 analisa-g16t.py 'RES_FLOOR_NS = 5000 ' 'RES_FLOOR_NS = 4000 ' "$A" 'assert (STRIDE, FIRST_HALF, TOL_HALF, RES_FLOOR_NS, DECODE_PRETEST) == (8, 20, Fraction(1,'
roda analisador-grupo-no-piso-estrito analisa-g16t.py '        res = "at or above the resolution floor" if per_layer >= RES_FLOOR_NS' '        res = "at or above the resolution floor" if per_layer > RES_FLOOR_NS' "$A" 'assert "group small: G_puro 5000 ns per sampled layer" in t_ and "group small: G_puro 5000 ns per sampled layer = " in t_'
roda analisador-grupo-small-com-sum-no-shared analisa-g16t.py '("shared_large", ("sh_gate", "sh_up", "sh_down")), ("small", ("sh_silu", "sh_router", "sh_router_mul", "sum")))' '("shared_large", ("sh_gate", "sh_up", "sh_down", "sum")), ("small", ("sh_silu", "sh_router", "sh_router_mul")))' "$A" 'assert "group shared_large: G_puro 14000 ns per sampled layer = 26\.92% of the pure kernel '
roda analisador-grupo-dominante-minimo analisa-g16t.py 'return lines, (max(eligible, key=lambda t: t[0])[1] if eligible else None)' 'return lines, (min(eligible, key=lambda t: t[0])[1] if eligible else None)' "$A" 'assert "dominant kernel group in the pure time: experts (fusion is decided by group, never'
roda analisador-candidata-sem-grupo analisa-g16t.py '    elif classe == "KERNELS":
        candidate +=' '    elif False:
        candidate +=' "$A" 'assert "dominant kernel group in the pure time: experts (fusion is decided by group, never by a stage below the floor of 5000 ns per sampled layer)" in r'
roda analisador-soma-sem-fator analisa-g16t.py '            fac = Fraction(inteiro(d["evt_layers_seen"]), inteiro(d["evt_layers"])) if' '            fac = Fraction(1) if' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" '
roda analisador-soma-fator-invertido analisa-g16t.py '            fac = Fraction(inteiro(d["evt_layers_seen"]), inteiro(d["evt_layers"])) if' '            fac = Fraction(inteiro(d["evt_layers"]), inteiro(d["evt_layers_seen"])) if' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" '
roda analisador-estrutura-vistas-nao-conferidas analisa-g16t.py '(ec["evt_steps"], ec["evt_layers"], ec["evt_layers_seen"], ec["evt_half_layers"]) != (n, sampled_layers(n), CAMADAS * n, sampled_half(n))' '(ec["evt_steps"], ec["evt_layers"], ec["evt_half_layers"]) != (n, sampled_layers(n), sampled_half(n))' "$A" 'r = cl(cam={(i_, campo): ruim}); assert r\.startswith("SEM PROVA"), (via, c, campo, ruim, r'
roda analisador-estrutura-metade-nao-conferida analisa-g16t.py '(ec["evt_steps"], ec["evt_layers"], ec["evt_layers_seen"], ec["evt_half_layers"]) != (n, sampled_layers(n), CAMADAS * n, sampled_half(n))' '(ec["evt_steps"], ec["evt_layers"], ec["evt_layers_seen"]) != (n, sampled_layers(n), CAMADAS * n)' "$A" 'r = cl(cam={(i_, campo): ruim}); assert r\.startswith("SEM PROVA"), (via, c, campo, ruim, r'
roda analisador-estrutura-camadas-sem-amostra analisa-g16t.py '(ec["evt_steps"], ec["evt_layers"], ec["evt_layers_seen"], ec["evt_half_layers"]) != (n, sampled_layers(n), CAMADAS * n, sampled_half(n))' '(ec["evt_steps"], ec["evt_layers"], ec["evt_layers_seen"], ec["evt_half_layers"]) != (n, CAMADAS * n, CAMADAS * n, sampled_half(n))' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" '
roda analisador-metade-gpu-maior-que-total analisa-g16t.py 'if hf is None or any(hf[e] > evd[e][0] for e in STAGES):' 'if hf is None:' "$A" 'assert cl(evcol=evmod(lambda x: str(int(x\["gpu_ns"\]) + 1), lane))\.startswith("SEM PROVA"),'
roda analisador-metade-gpu-em-via-sem-eventos analisa-g16t.py ' or any((ev_half(ev, i) or {None: 1}).values())' '' "$A" 'assert cl(evcol=lambda rows: \[dict(x, half_gpu_ns="1") if (x\["lane"\] == "sem" and x\["stage'
roda analisador-modo-nao-conferido analisa-g16t.py '    if geral.get("mode") != CURRENT_MODE:' '    if False:' "$A" 'assert e3 is not None and e3\.startswith("mode do teste ('"'"'pretest'"'"') diferente do modo anali'
roda analisador-stride-nao-conferido analisa-g16t.py '    if inteiro(geral.get("stride")) != STRIDE:' '    if False:' "$A" 'r = cl(ger={"stride": "1"}); assert r\.startswith("SEM PROVA (stride do teste") and "(8)" i'
roda analisador-modo-desconhecido-aceito analisa-g16t.py '    if m not in MODES:' '    if False:' "$A" 'assert cl(sem=("stride",))\.startswith("SEM PROVA") and cl(sem=("mode",))\.startswith("SEM P'
roda analisador-pretest-sem-limite analisa-g16t.py '    if over > fr(OVERHEAD_MAX):
        return f"NO-GO' '    if False:
        return f"NO-GO' "$A" 'assert clp(ms=msp(10\.1, 10\.4031))\.startswith("NO-GO (SEM PROVA: the sampled events cost"),'
roda analisador-pretest-limite-estrito analisa-g16t.py '    if over > fr(OVERHEAD_MAX):
        return f"NO-GO' '    if over >= fr(OVERHEAD_MAX):
        return f"NO-GO' "$A" 'assert not clp(ms=msp(10\.1, 10\.403))\.startswith("NO-GO (SEM PROVA"), clp(ms=msp(10\.1, 10\.4'
roda analisador-pretest-margem-invertida analisa-g16t.py '    margin = fr(OVERHEAD_MAX) - over' '    margin = over - fr(OVERHEAD_MAX)' "$A" 'assert r\.startswith("GO (overhead 1\.00% <= 3\.0%, margin 2\.00 points") and "pretest (K = '
roda analisador-pretest-sem-dispersao analisa-g16t.py '        if abs(ms[0] - ms[1]) / mean > fr(DISP):
            return f"NO-GO' '        if False:
            return f"NO-GO' "$A" 'assert clp(ms={a_: 9\.75, b_: 10\.25})\.startswith("GO") and clp(ms={a_: 9\.7499, b_: 10\.2501}'
roda analisador-pretest-sem-corretude analisa-g16t.py '    v, lines, _ = _common_checks(pedidos, geral, ps, sg, ev)
    if v:
        return v.replace' '    v = None
    lines = []
    if v:
        return v.replace' "$A" 'r = cl(ger={"mode": m_}); assert r\.startswith("SEM PROVA") or (m_ == "pretest" and r\.start'
roda analisador-pretest-sem-eventos analisa-g16t.py '    erro = events_resolved(pedidos, ev) or stages_ok(pedidos, ev)
    if erro:
        return f"NO-GO' '    erro = None
    if erro:
        return f"NO-GO' "$A" 'assert clp(cam={(pe_, "evt_lost"): 1})\.startswith("NO-GO (SEM PROVA: events:") and clp(ca'
roda analisador-pretest-sem-somas analisa-g16t.py '    erro = sum_vs_wall(pedidos, ps, sg, ev)
    if erro:
        return f"NO-GO' '    erro = None
    if erro:
        return f"NO-GO' "$A" 'assert clp(cam={(pe_, "evt_s3_wall_ns"): 1})\.startswith("NO-GO (SEM PROVA: intervals incon'
roda analisador-pretest-roteiro-sem-ref analisa-g16t.py 'PRETEST_SCRIPT = [("p2", "ref", 1), ' 'PRETEST_SCRIPT = [' "$A" 'assert len(ROTEIRO) == 7 and ROTEIRO\[0\] == ("p2", "ref", 1) and \[(v, d) for _, v, d in ROT'
roda analisador-pretest-dez-passos-vira-16 analisa-g16t.py '"pretest": {"ROTEIRO": list(PRETEST_SCRIPT), "CASOS": [("p2", 10)]' '"pretest": {"ROTEIRO": list(PRETEST_SCRIPT), "CASOS": [("p2", 16)]' "$A" 'assert len(ROTEIRO) == 7 and ROTEIRO\[0\] == ("p2", "ref", 1) and \[(v, d) for _, v, d in ROT'
roda analisador-modo-nao-restaura analisa-g16t.py '        globals().update(self.antes)
' '        pass
' "$A" 'assert cl(evcol=evmod(lambda x: str(int(x\["gpu_ns"\]) + 1), lane))\.startswith("SEM PROVA"),'
roda analisador-main-go-nao-e-rc0 analisa-g16t.py '(v.startswith("VALIDA") or v.startswith("GO"))' '(v.startswith("VALIDA"))' "$A" 'rc_go, out_go = roda_main(pre(over=0\.01)); assert rc_go == 0 and "DECISAO: GO" in out_go, '
roda analisador-eventos-resolvidos-camadas-cheias analisa-g16t.py '        cam = sampled_layers(dict(CASOS)[caso])
        reg, res, per' '        cam = CAMADAS * dict(CASOS)[caso]
        reg, res, per' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" '
roda analisador-etapas-lancamentos-camadas-cheias analisa-g16t.py '        cam = sampled_layers(dict(CASOS)[caso])
        for k, (e, (g, f, q))' '        cam = CAMADAS * dict(CASOS)[caso]
        for k, (e, (g, f, q))' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" '
roda analisador-somas-tolerancia-camadas-cheias analisa-g16t.py '        cam = sampled_layers(dict(CASOS)[caso])
        G, F, P, SP' '        cam = CAMADAS * dict(CASOS)[caso]
        G, F, P, SP' "$A" 'assert r\.startswith(esperado), (via, caso, P, esperado, r)'
roda analisador-fila-tolerancia-camadas-cheias analisa-g16t.py '        cam = sampled_layers(dict(CASOS)[caso])
        if D < SP' '        cam = CAMADAS * dict(CASOS)[caso]
        if D < SP' "$A" 'assert r\.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperad'
roda janela-pretest-pedidos-8 janela-g16t.sh 'NPED=7; MODO=janela;' 'NPED=8; MODO=janela;' "$J" 'FALHA pretest falso'
roda janela-pretest-teto-1000 janela-g16t.sh '&& echo 400 ||' '&& echo 1000 ||' "$J" 'FALHA janela-g16t: teto padrao'
roda janela-pretest-modo-nao-passado janela-g16t.sh 'LASTRO_G16T_MODE="$MODO_TESTE"' 'LASTRO_G16T_MODE=full' "$J" 'FALHA pretest: modo e K do teste'
roda janela-stride-7 janela-g16t.sh 'STRIDE=8   # K' 'STRIDE=7   # K' "$J" 'FALHA pretest: modo e K do teste'
roda janela-stride-herdado-nao-removido janela-g16t.sh '-u LASTRO_EVENT_PROFILE_STRIDE ' '' "$J" 'FALHA ambiente do teste'
roda janela-modo-herdado-nao-removido janela-g16t.sh '-u LASTRO_G16T_MODE ' '' "$J" 'FALHA janela-g16t nao remove LASTRO_G16T_MODE'
roda janela-tabelas-sem-modo janela-g16t.sh ' mode:$modo stride:$stride; do' ' stride:$stride; do' "$J" 'FALHA tabelas_ok pretest como full'
roda janela-tabelas-sem-stride janela-g16t.sh ' mode:$modo stride:$stride; do' ' mode:$modo; do' "$J" 'FALHA tabelas_ok stride'
roda janela-pretest-modo-nao-vira-janela janela-g16t.sh 'NPED=7; MODO=janela; }' 'NPED=7; }' "$J" 'FALHA pretest'
roda lanca-pretest-teto-900 lanca-g16t.sh 'JANELA_ARG=pretest; ENVELOPE_TETO=460;' 'JANELA_ARG=pretest; ENVELOPE_TETO=900;' "$J" 'FALHA lanca pretest'
roda lanca-pretest-roda-janela lanca-g16t.sh 'JANELA_ARG=pretest; ENVELOPE_TETO=460;' 'JANELA_ARG=janela; ENVELOPE_TETO=460;' "$J" 'FALHA lanca pretest'
roda lanca-pretest-sem-veredito lanca-g16t.sh 'python3 "$AQUI/analisa-g16t.py" "$DEST/g16t" > "$DEST/analise-pretest.txt" 2>&1; arc=$?' 'true; arc=0' "$J" 'FALHA lanca-g16t: o pretest roda o analisador'
roda analisador-delta-escala-estimada analisa-g16t.py 'max(P_s - D, Fraction(1)) * fac, max(W - D, Fraction(1))' 'max(P - D, Fraction(1)), max(W - D, Fraction(1))' "$A" 'r, ls_ = decide(\*sint(over=0\.02, \*\*{\*\*base_c, "fora": 14000})); assert r\.startswith("NAO D'
roda analisador-delta-w-nao-descontado analisa-g16t.py 'max(P_s - D, Fraction(1)) * fac, max(W - D, Fraction(1))' 'max(P_s - D, Fraction(1)) * fac, W' "$A" 'assert variants(cvW) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "LANCAMENTO", "s'
roda analisador-delta-p-sem-piso analisa-g16t.py 'max(P_s - D, Fraction(1)) * fac' '(P_s - D) * fac' "$A" 'assert variants(cvP) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "LANCAMENTO", "s'
roda analisador-delta-l-escala-estimada analisa-g16t.py 'L_d = max(Fraction(0), L_s - D) * fac' 'L_d = max(Fraction(0), L_s * fac - D)' "$A" 'assert variants(cvL) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "NADA", "sem a f'
roda analisador-delta-l-so-metade analisa-g16t.py 'L_d = max(Fraction(0), L_s - D) * fac' 'L_d = max(Fraction(0), L_s - D / 2) * fac' "$A" 'assert variants({\*\*cv, "event_cost": Fraction(19)})\["sem o custo dos eventos"\] == "HOST" a'
roda analisador-delta-folga-escala-estimada analisa-g16t.py 'L_dg = max(Fraction(0), L_s - D - base_gap / fac) * fac' 'L_dg = max(Fraction(0), L_s - D - base_gap) * fac' "$A" 'assert variants(cvB)\["sem os dois"\] == "LANCAMENTO" and variants(cvB)\["sem a folga de base'
roda analisador-delta-folga-nao-descontada analisa-g16t.py 'L_dg = max(Fraction(0), L_s - D - base_gap / fac) * fac' 'L_dg = max(Fraction(0), L_s - D) * fac' "$A" 'assert variants({\*\*cv, "base_gap": Fraction(20)}) == {"crua": "LANCAMENTO", "sem o custo d'
roda analisador-conflito-spe-estrito analisa-g16t.py '    if spe >= t["w"]:
' '    if spe > t["w"]:
' "$A" 'assert (r is None) if esperado is None else (r is not None and esperado in r), (sp1, r)'
roda analisador-conflito-sem-spe analisa-g16t.py '    if spe >= t["w"]:
' '    if False:
' "$A" 'assert (r is None) if esperado is None else (r is not None and esperado in r), (sp1, r)'
roda analisador-conflito-pe-w-estrito analisa-g16t.py '    if pe > t["w"] + tol:
' '    if pe >= t["w"] + tol:
' "$A" 'assert (r is None) if esperado is None else (r is not None and esperado in r and f"plus th'
roda analisador-conflito-sem-pe-w analisa-g16t.py '    if pe > t["w"] + tol:
' '    if False:
' "$A" 'assert (r is None) if esperado is None else (r is not None and esperado in r and f"plus th'
roda analisador-go-sem-veredito analisa-g16t.py '    if r["verdict"] != "GO":
' '    if False:
' "$A" 'assert "not GO" in go_check(txt_\.replace("verdict=GO", "verdict=NO-GO"), \*cc_)            '
roda analisador-go-sem-stride analisa-g16t.py '    if r["stride"] != str(STRIDE) or r["mode"] != "pretest":
' '    if False:
' "$A" 'assert "stride 1" in go_check(txt_\.replace("stride=8", "stride=1"), \*cc_) and "mode full" '
roda analisador-go-sem-criterio analisa-g16t.py '    for k, cur in (("criterio_sha256", criterio_sha), ("analyzer_sha256", analyzer_sha), ("script_sha256", script_sha)):
' '    for k, cur in (("analyzer_sha256", analyzer_sha), ("script_sha256", script_sha)):
' "$A" 'assert "another version" in go_check(txt_, \*ruim) and k_ in go_check(txt_, \*ruim), k_'
roda analisador-go-sem-analisador analisa-g16t.py '    for k, cur in (("criterio_sha256", criterio_sha), ("analyzer_sha256", analyzer_sha), ("script_sha256", script_sha)):
' '    for k, cur in (("criterio_sha256", criterio_sha), ("script_sha256", script_sha)):
' "$A" 'assert "another version" in go_check(txt_, \*ruim) and k_ in go_check(txt_, \*ruim), k_'
roda analisador-go-sem-roteiro analisa-g16t.py '    for k, cur in (("criterio_sha256", criterio_sha), ("analyzer_sha256", analyzer_sha), ("script_sha256", script_sha)):
' '    for k, cur in (("criterio_sha256", criterio_sha), ("analyzer_sha256", analyzer_sha)):
' "$A" 'assert "another version" in go_check(txt_, \*ruim) and k_ in go_check(txt_, \*ruim), k_'
roda analisador-go-sem-binarios analisa-g16t.py '    if bins is not None:
        for k, cur in zip(' '    if False:
        for k, cur in zip(' "$A" 'assert "other binaries" in go_check(txt_, \*cc_, \["0" \* 64, BINH\[1\], BINH\[2\]\]) and "other b'
roda analisador-go-binarios-so-o-primeiro analisa-g16t.py '        for k, cur in zip(("bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256"), bins):' '        for k, cur in zip(("bin_integra_sha256",), bins):' "$A" 'assert "other binaries" in go_check(txt_, \*cc_, \["0" \* 64, BINH\[1\], BINH\[2\]\]) and "other b'
roda analisador-go-sem-tabelas analisa-g16t.py '    if tables is not None:
        for k, cur in zip(' '    if False:
        for k, cur in zip(' "$A" 'assert "tables are not" in go_check(txt_, \*cc_, None, \["0" \* 64\] + tt_\[1:\]) and "tables ar'
roda analisador-go-tabelas-so-resumo analisa-g16t.py '        for k, cur in zip(("resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256"), tables):' '        for k, cur in zip(("resumo_sha256",), tables):' "$A" 'assert "tables are not" in go_check(txt_, \*cc_, None, \["0" \* 64\] + tt_\[1:\]) and "tables ar'
roda analisador-go-sem-reanalise analisa-g16t.py '        if not r.startswith("GO"):
            why =' '        if False:
            why =' "$A" 'assert rc_c == 1 and "re-analysis of the pretest tables is not GO" in bf_\.getvalue(), bf_\.'
roda analisador-go-exige-tabelas-ignorado analisa-g16t.py '    if need_tables and not have:
' '    if False:
' "$A" 'assert cli(\[dd_, "--require-tables"\])\[0\] == 1 and "not beside" in cli(\[dd_, "--require-tab'
roda analisador-grupo-piso-so-maior-que analisa-g16t.py '        if per_layer >= RES_FLOOR_NS:
            eligible' '        if per_layer > RES_FLOOR_NS:
            eligible' "$A" 'assert r\.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "dominant kernel group in the '
roda analisador-grupo-todos-elegiveis analisa-g16t.py '        if per_layer >= RES_FLOOR_NS:
            eligible' '        if True:
            eligible' "$A" 'assert r\.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "classe KERNELS (FUSION UNDECI'
roda analisador-grupo-piso-4999 analisa-g16t.py 'RES_FLOOR_NS = 5000 ' 'RES_FLOOR_NS = 4999 ' "$A" 'assert (STRIDE, FIRST_HALF, TOL_HALF, RES_FLOOR_NS, DECODE_PRETEST) == (8, 20, Fraction(1,'
roda analisador-pretest-sem-estabilidade analisa-g16t.py '    if len(set(vars_.values())) != 1:
' '    if False:
' "$A" 'assert r\.startswith("NO-GO (the stability readings of the pretest itself diverged") and "c'
roda analisador-pretest-estabilidade-sem-delta analisa-g16t.py '    vars_ = variants(c)
    cls =' '    vars_ = {'"'"'crua'"'"': variants(c)['"'"'crua'"'"']}
    cls =' "$A" 'assert r\.startswith("NO-GO (the stability readings of the pretest itself diverged") and "c'
roda analisador-pretest-sem-no-go-por-estabilidade analisa-g16t.py '    if len(set(vars_.values())) != 1:
        return "NO-GO' '    if len(set(vars_.values())) != 1:
        return "GO' "$A" 'assert r\.startswith("NO-GO (the stability readings of the pretest itself diverged") and "c'
roda lanca-go-nao-exigido lanca-g16t.sh '[ -n "$GO_RECORD" ] || { echo "RECUSADO: a janela completa exige' 'true || { echo "RECUSADO: a janela completa exige' "$J" 'FALHA lanca go ausente'
roda lanca-go-sem-tabelas lanca-g16t.sh 'go-check "$GO_RECORD" --require-tables ||' 'go-check "$GO_RECORD" ||' "$J" 'FALHA lanca go sotabelasfaltam'
roda lanca-go-check-ignorado lanca-g16t.sh ' || { echo "RECUSADO: o registro de GO do pre-teste nao vale' ' || true; true || { echo "RECUSADO: o registro de GO do pre-teste nao vale' "$J" 'FALHA lanca go nogo'
roda lanca-pretest-rc-perdido lanca-g16t.sh '  [ $rc != 0 ] || rc=$arc' '  true' "$J" 'FALHA guarda do go-check'
roda lanca-go-nao-vai-ao-remoto lanca-g16t.sh '[ -z "$GO_FILE" ] || REM_ENV="$REM_ENV G16T_GO_RECORD' '[ -z "$GO_FILE" ] || REM_ENV="$REM_ENV G16T_GO_XX' "$J" 'FALHA lanca com GO correspondente'
roda janela-go-nao-exigido janela-g16t.sh '[ -n "${G16T_GO_RECORD:-}" ] || recusa "the full window needs' 'true || recusa "the full window needs' "$J" 'FALHA janela go gosem'
roda janela-go-sem-binarios janela-g16t.sh ' --bins "$BIN_SHA" "$BINS_SHA" "$BIN_SEP_SHA" >> "$LOG"' ' >> "$LOG"' "$J" 'FALHA janela go gobinario'
roda janela-go-check-ignorado janela-g16t.sh '>> "$LOG" 2>&1 || recusa "the GO record of the pretest is absent' '>> "$LOG" 2>&1 || true # "the GO record of the pretest is absent' "$J" 'FALHA janela go gonogo'
roda janela-validade-sem-hash-binarios janela-g16t.sh 'echo "bin_encadeia_sha256=${BINS_SHA:-ausente}"; ' '' "$J" 'FALHA validade sem hashes dos binarios'
roda analisador-est-sem-desconto analisa-g16t.py '    pe, spe = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)
' '    pe, spe = t["ps_s"] * fac, t["sp_s"] * fac
' "$A" 'x0_, r0_ = spe_case(0); assert x0_ \* 8 >= Wd_ and r0_ is None, (x0_, r0_)'
roda analisador-est-span-sem-desconto analisa-g16t.py '    pe, spe = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)
' '    pe, spe = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)[0], t["sp_s"] * fac
' "$A" 'x0_, r0_ = spe_case(0); assert x0_ \* 8 >= Wd_ and r0_ is None, (x0_, r0_)'
roda analisador-est-parede-sem-desconto analisa-g16t.py '    pe, spe = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)
' '    pe, spe = t["ps_s"] * fac, corrected_estimates(t["ps_s"], t["sp_s"], D, fac)[1]
' "$A" 'assert estimate_conflict(pr_h, ps_h, sg_h, ev_h) is None, estimate_conflict(pr_h, ps_h, sg'
roda analisador-est-sem-tolerancia analisa-g16t.py '    tol = TOL_SUM_NS * t["seen"]
' '    tol = 0
' "$A" 'assert (r is None) if esperado is None else (r is not None and esperado in r and f"plus th'
roda analisador-est-tolerancia-por-amostrada analisa-g16t.py '    tol = TOL_SUM_NS * t["seen"]
' '    tol = TOL_SUM_NS * t["smp"]
' "$A" 'pc, sgc = scene(P1, 1000, BIG, 8); assert estimate_conflict(pc, ps_c, sgc, ev_c) is None'
roda analisador-est-tolerancia-so-no-s3 analisa-g16t.py '    if pe > t["w"] + tol:
' '    if pe > t["w"]:
' "$A" 'assert (r is None) if esperado is None else (r is not None and esperado in r and f"plus th'
roda analisador-est-delta-sem-sem analisa-g16t.py '                    r["w_sem"] += wl
' '                    r["w_sem"] += 0
' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" '
roda analisador-est-delta-sem-clamp analisa-g16t.py '    D = max(Fraction(0), t["w"] - t["w_sem"])
' '    D = t["w"] - t["w_sem"]
' "$A" 'assert estimate_conflict(pr_n, ps_n, sg_n, ev_n) is None, estimate_conflict(pr_n, ps_n, sg'
roda analisador-est-fac-agregado-sem-vistas analisa-g16t.py '    fac = t["seen"] / t["smp"]
' '    fac = Fraction(1)
' "$A" 'pc, sgc = scene(P1 + 1, 1000, BIG, 8); r = estimate_conflict(pc, ps_c, sgc, ev_c); assert '
roda analisador-corrigido-sem-fator analisa-g16t.py '    return tuple(max(Fraction(0), x - D) * fac + min(D, x) for x in (P_s, SP_s))' '    return tuple(max(Fraction(0), x - D) + min(D, x) for x in (P_s, SP_s))' "$A" 'assert r0\.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" '
roda analisador-corrigido-sem-piso analisa-g16t.py '    return tuple(max(Fraction(0), x - D) * fac + min(D, x) for x in (P_s, SP_s))' '    return tuple((x - D) * fac + min(D, x) for x in (P_s, SP_s))' "$A" 'assert corrected_estimates(Fraction(10), Fraction(20), Fraction(15), Fraction(8)) == (Frac'
roda analisador-corrigido-custo-inteiro analisa-g16t.py '    return tuple(max(Fraction(0), x - D) * fac + min(D, x) for x in (P_s, SP_s))' '    return tuple(max(Fraction(0), x - D) * fac + D for x in (P_s, SP_s))' "$A" 'assert corrected_estimates(Fraction(10), Fraction(20), Fraction(15), Fraction(8)) == (Frac'
roda analisador-corrigido-custo-ausente analisa-g16t.py '    return tuple(max(Fraction(0), x - D) * fac + min(D, x) for x in (P_s, SP_s))' '    return tuple(max(Fraction(0), x - D) * fac for x in (P_s, SP_s))' "$A" 'assert not cl(ms=msv("com", DEC\["sem"\] \* 1\.2, ("p3",)))\.startswith("SEM PROVA")   # p3 is '
roda analisador-relato-cru analisa-g16t.py '    Pp, SPp = corrected_estimates(c["P_s"], c["SP_s"], c["event_cost"], c["fac"])   # the reported estimates' '    Pp, SPp = P, SP   # the reported estimates' "$A" 'assert abs(float(m_\.group(2)) - s3_pct) < 0\.2 and float(cr_\["P"\] / cr_\["W"\]) \* 100 > float'
roda analisador-relato-por-prompt-cru analisa-g16t.py '    Pp, SPp = corrected_estimates(c["P_s"], c["SP_s"], c["event_cost"], c["fac"])
    return Pp, SPp, max(' '    Pp, SPp = c["P"], c["SP"]
    return Pp, SPp, max(' "$A" 'assert f"relato {c_x}: G_puro/parede do S3 {float(c2x\['"'"'Gp'"'"'\] / Pq_) \* 100:\.1f}%, L {float(m'
roda analisador-pretest-conflito-ignorado analisa-g16t.py '    if conflict:
        lines.append(f"  pretest estimates against the observed walls: CONFLICT' '    if False:
        lines.append(f"  pretest estimates against the observed walls: CONFLICT' "$A" 'assert r\.startswith("NO-GO (the estimates of the pretest conflict with the observed walls,'
roda analisador-pretest-sem-razoes analisa-g16t.py 'reported only): G_puro/S3 {float(c['"'"'Gp'"'"'] / c['"'"'P'"'"']) * 100:.2f}%, L {float(c['"'"'L'"'"'] / c['"'"'P'"'"'])' 'reported): G_puro/S3 {float(c['"'"'Gp'"'"'] / c['"'"'P'"'"']) * 100:.2f}%, L {float(c['"'"'L'"'"'] / c['"'"'P'"'"'])' "$A" 'assert "CONFLICT (" in t_ and "ratios inside the sampled layers (reported only)" in t_ and'
roda analisador-go-sem-prova-de-origem analisa-g16t.py '        if not (isinstance(got, str) and HEX64.match(got)):
            return None, f"the GO record cannot be written: the validity record has no proof' '        if False:
            return None, f"the GO record cannot be written: the validity record has no proof' "$A" 'assert rc_o == 1 and not os\.path\.exists(os\.path\.join(dd_o, "go-g16t\.txt")) and f"has no pr'
roda analisador-go-origem-nao-comparada analisa-g16t.py '        if got != cur:
            return None, f"the GO record cannot be written: the tables were collected' '        if False:
            return None, f"the GO record cannot be written: the tables were collected' "$A" 'assert rc_o == 1 and not os\.path\.exists(os\.path\.join(dd_o, "go-g16t\.txt")) and f"NO-GO (th'
roda analisador-go-origem-sem-criterio analisa-g16t.py '("origin_criterio_sha256", criterio_sha), ("origin_analyzer_sha256", analyzer_sha), ("origin_script_sha256", script_sha)):
        got' '("origin_analyzer_sha256", analyzer_sha), ("origin_script_sha256", script_sha)):
        got' "$A" 'assert rc_o == 1 and not os\.path\.exists(os\.path\.join(dd_o, "go-g16t\.txt")) and f"NO-GO (th'
roda analisador-go-origem-sem-analisador analisa-g16t.py '("origin_criterio_sha256", criterio_sha), ("origin_analyzer_sha256", analyzer_sha), ("origin_script_sha256", script_sha)):
        got' '("origin_criterio_sha256", criterio_sha), ("origin_script_sha256", script_sha)):
        got' "$A" 'assert rc_o == 1 and not os\.path\.exists(os\.path\.join(dd_o, "go-g16t\.txt")) and f"NO-GO (th'
roda analisador-go-origem-sem-roteiro analisa-g16t.py '("origin_criterio_sha256", criterio_sha), ("origin_analyzer_sha256", analyzer_sha), ("origin_script_sha256", script_sha)):
        got' '("origin_criterio_sha256", criterio_sha), ("origin_analyzer_sha256", analyzer_sha)):
        got' "$A" 'assert rc_o == 1 and not os\.path\.exists(os\.path\.join(dd_o, "go-g16t\.txt")) and f"NO-GO (th'
roda analisador-gocheck-binarios-da-validade-ignorados analisa-g16t.py '            if val.get(k) != rec_kv.get(k):
                why = f"the GO record and the validity' '            if False:
                why = f"the GO record and the validity' "$A" 'assert rcx == 1 and f"disagree on the binaries: {k_} differs" in ox, (k_, ox)'
roda analisador-gocheck-binarios-so-o-primeiro analisa-g16t.py '        for k in ("bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256"):
            if val.get(k)' '        for k in ("bin_integra_sha256",):
            if val.get(k)' "$A" 'assert rcx == 1 and f"disagree on the binaries: {k_} differs" in ox, (k_, ox)'
roda analisador-gocheck-origem-nao-cruzada analisa-g16t.py '                if val.get(ko) != rec_kv.get(kr):
' '                if False:
' "$A" 'assert rcx == 1 and f"not collected by the version of the GO record: {k_} differs" in ox, '
roda analisador-gocheck-origem-so-criterio analisa-g16t.py '("origin_criterio_sha256", "criterio_sha256"), ("origin_analyzer_sha256", "analyzer_sha256"), ("origin_script_sha256", "script_sha256")):
                if val' '("origin_criterio_sha256", "criterio_sha256"),):
                if val' "$A" 'assert rcx == 1 and f"not collected by the version of the GO record: {k_} differs" in ox, '
roda janela-sem-origem janela-g16t.sh 'echo "origin_criterio_sha256=${ORIG_CRIT:-ausente}"; ' '' "$J" 'FALHA validade a: sem a prova de origem'
roda janela-origem-do-roteiro-errado janela-g16t.sh 'ORIG_SCRIPT=$(sha256sum "${BASH_SOURCE[0]}" | cut -d'"'"' '"'"' -f1)' 'ORIG_SCRIPT=$(sha256sum "$CRITERIO" | cut -d'"'"' '"'"' -f1)' "$J" 'FALHA validade a: sem a prova de origem'
roda lanca-binarios-nao-comparados lanca-g16t.sh '[ -n "$REC_BINS" ] && [ "$REM_BINS" = "$REC_BINS" ] ||' 'true ||' "$J" 'FALHA lanca binario integra'
roda lanca-binarios-so-o-integra lanca-g16t.sh 'for k in integra encadeia separa; do sed -n "s/^bin_${k}_sha256=//p"' 'for k in integra; do sed -n "s/^bin_${k}_sha256=//p"' "$J" 'FALHA lanca com GO correspondente'
roda lanca-binarios-linhas-erradas lanca-g16t.sh 'sed -n 3,5p' 'sed -n 2,4p' "$J" 'FALHA lanca com GO correspondente'
roda lanca-binarios-recusa-sem-sair lanca-g16t.sh 'g16t_separa_gpu); the envelope was NOT called, Strata is untouched" >&2; exit 2; }' 'g16t_separa_gpu); the envelope was NOT called, Strata is untouched" >&2; }' "$J" 'FALHA lanca binario integra'
roda lanca-binarios-leitura-ignorada lanca-g16t.sh '.preflight-ok") || { echo "RECUSADO: could not read' '.preflight-ok") || { true; } || { echo "RECUSADO: could not read' "$J" 'FALHA lanca leitura do preflight'
roda analisador-compat-so-no-relato-janela analisa-g16t.py '        return f"NAO DECIDE (the event-cost correction is incompatible with the measured G_puro: {incompat}; the ratios are reported, no class, no ceiling and no recommendation is given)", linhas
' '        pass
' "$A" 'assert r_x.startswith("NAO DECIDE (the event-cost correction is incompatible'
roda analisador-compat-margem-sem-amplificacao analisa-g16t.py '    return TOL_SUM_NS * t["seen"] + (fac - 1) * t["spread"] / 2' '    return TOL_SUM_NS * t["seen"]' "$A" 'assert compat_margin({"seen": Fraction(400), "spread": Fraction(30)}, Fraction(8)) == 1000'
roda analisador-compat-margem-sem-tolerancia analisa-g16t.py '    return TOL_SUM_NS * t["seen"] + (fac - 1) * t["spread"] / 2' '    return (fac - 1) * t["spread"] / 2' "$A" 'assert compat_margin({"seen": Fraction(400), "spread": Fraction(30)}, Fraction(8)) == 1000'
roda analisador-compat-margem-sem-metade analisa-g16t.py '(fac - 1) * t["spread"] / 2' '(fac - 1) * t["spread"]' "$A" 'assert compat_margin('
roda analisador-compat-margem-fac-cheio analisa-g16t.py '(fac - 1) * t["spread"] / 2' 'fac * t["spread"] / 2' "$A" 'assert compat_margin('
roda analisador-s3-volta-a-decidir analisa-g16t.py '    return None


def s3_report(pedidos, ps, sg):' '    if pe > t["s3"] + tol:
        return "the estimated S3 wall is above the S3 total of the segment profile"
    return None


def s3_report(pedidos, ps, sg):' "$A" 'assert estimate_conflict(pc, ps_c, sgc, ev_c) is None and f"tolerance {float(TOL):\.0f} ns)'
roda analisador-s3-relato-omitido-janela analisa-g16t.py '    linhas.append("  " + s3_report(pedidos, ps, sg))
' '' "$A" 'assert r.startswith("VALIDA (") and "against the S3 total of the segment profile"'
roda analisador-s3-relato-omitido-pretest analisa-g16t.py '    lines.append("  " + s3_report(pedidos, ps, sg))
' '' "$A" 'S3 wall estimate without the event cost'
roda analisador-s3-relato-sem-tolerancia analisa-g16t.py '    state = "above" if pe > t["s3"] + tol else "within"' '    state = "above" if pe > t["s3"] else "within"' "$A" 'assert estimate_conflict(pc, ps_c, sgc, ev_c) is None and f"tolerance'
roda analisador-spread-zero analisa-g16t.py '                r["spread"] += max(walls) - min(walls)' '                r["spread"] += 0' "$A" 'assert w_a != w_b and _wall_sums(pr_sp, ps_sp, sg_sp)\["spread"\] == abs(w_a - w_b), (w_a, w'
roda analisador-spread-so-sem analisa-g16t.py '            if len(walls) >= 2:' '            if len(walls) >= 2 and via == "sem":' "$A" 'assert wc_a != wc_b and _wall_sums(pr_sc, ps_sc, sg_sc)\["spread"\] == abs(wc_a - wc_b), (wc'
roda analisador-spread-so-com analisa-g16t.py '            if len(walls) >= 2:' '            if len(walls) >= 2 and via == "com":' "$A" 'assert w_a != w_b and _wall_sums(pr_sp, ps_sp, sg_sp)\["spread"\] == abs(w_a - w_b), (w_a, w'
roda analisador-compat-zona-b-como-a analisa-g16t.py '    if zone == "B":   # compatible only' '    if False:   # compatible only' "$A" 'assert r_b\.startswith("NAO DECIDE (the event-cost correction is compatible with the measur'
roda analisador-compat-zona-b-sem-omissao analisa-g16t.py '        return f"NAO DECIDE (the event-cost correction is compatible with the measured G_puro only within' '        pass
        _unused = f"NAO DECIDE (the event-cost correction is compatible with the measured G_puro only within' "$A" 'assert r_b\.startswith("NAO DECIDE (the event-cost correction is compatible with the measur'
roda analisador-compat-zona-b-sem-marcador analisa-g16t.py '(RECOMMENDATION WITHHELD: compatible only within dispersion; the four readings agree)"' '"' "$A" 'assert r_b\.startswith("NAO DECIDE (the event-cost correction is compatible with the measur'
roda analisador-compat-zona-b-divergente-sem-marcador analisa-g16t.py '(RECOMMENDATION WITHHELD: compatible only within dispersion; raw reading' '(raw reading' "$A" 'assert r_zd\.startswith("NAO DECIDE (the event-cost correction is compatible with the measu'
roda analisador-compat-zona-b-divergente-como-estavel analisa-g16t.py '        if len(set(vars_.values())) == 1:   # the four readings agree' '        if True:   # the four readings agree' "$A" 'assert r_zd\.startswith("NAO DECIDE (the event-cost correction is compatible with the measu'
roda analisador-valida-texto-fracoes-corrigidas analisa-g16t.py 'G_puro/parede do S3 {float(Gp / P) * 100:.2f}%, L {float(L / P) * 100:.2f}%, fora do span {float(O / P) * 100:.2f}% (raw ratios' 'G_puro/parede do S3 {float(Gp / Pp) * 100:.2f}%, L {float(Lp / Pp) * 100:.2f}%, fora do span {float(Op / Pp) * 100:.2f}% (raw ratios' "$A" 'r_w3, m_w3, c_w3 = raw_text_check("window 3 shape", W3, bad=("121\.03%", "99\.08%"))'
roda analisador-valida-sem-rotulo-superior analisa-g16t.py "O' = max(0, P' - SP') is an UPPER BOUND" "O' = max(0, P' - SP')" "$A" 'r_w3, m_w3, c_w3 = raw_text_check("window 3 shape", W3, bad=("121\.03%", "99\.08%"))'
roda analisador-golden-sem-zona analisa-g16t.py '    zone = "B" if "only within the dispersion" in v else ("C" if "incompatible with the measured G_puro" in v else "-")
    return (m.group' '    zone = "-"
    return (m.group' "$A" 'assert not absent and not changed, (len(absent), len(changed), \[(h_, golden\[h_\], seen_d\[h_'
roda analisador-golden-categoria-fixa analisa-g16t.py '    return (m.group(1) if m else "?", k.group(1) if k else "-", zone)' '    return ("?", k.group(1) if k else "-", zone)' "$A" 'assert not absent and not changed, (len(absent), len(changed), \[(h_, golden\[h_\], seen_d\[h_'
roda analisador-golden-classe-fixa analisa-g16t.py '    return (m.group(1) if m else "?", k.group(1) if k else "-", zone)' '    return (m.group(1) if m else "?", "-", zone)' "$A" 'assert not absent and not changed, (len(absent), len(changed), \[(h_, golden\[h_\], seen_d\[h_'
roda analisador-compat-zona-c-sem-recusa analisa-g16t.py '    if zone == "C":   # the correction does not fit' '    if False:   # the correction does not fit' "$A" 'assert r_x\.startswith("NAO DECIDE (the event-cost correction is incompatible with the meas'
roda analisador-compat-zona-a-estrita analisa-g16t.py '    if Gp <= Pp + tol:' '    if Gp < Pp + tol:' "$A" 'assert z(1000) == ("A", None) and z(1001)\[0\] == "B" and "dispersion margin of 150 ns" in z'
roda analisador-compat-zona-b-estrita analisa-g16t.py '    if Gp <= Pp + margin:' '    if Gp < Pp + margin:' "$A" 'assert z(1000) == ("A", None) and z(1001)\[0\] == "B" and "dispersion margin of 150 ns" in z'
roda analisador-compat-zona-a-com-margem analisa-g16t.py '    if Gp <= Pp + tol:' '    if Gp <= Pp + margin:' "$A" 'assert z(1000) == ("A", None) and z(1001)\[0\] == "B" and "dispersion margin of 150 ns" in z'
roda analisador-compat-zona-a-sem-tolerancia analisa-g16t.py '    if Gp <= Pp + tol:' '    if Gp <= Pp:' "$A" 'assert z(1000) == ("A", None) and z(1001)\[0\] == "B" and "dispersion margin of 150 ns" in z'
roda analisador-compat-volta-a-perna-do-span analisa-g16t.py '    pe, _ = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)
    return compat_zone(Gp, pe,' '    pe, spe = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)
    return compat_zone(Gp, min(pe, spe),' "$A" 'assert cl(over=0\.0299)\.startswith(("VALIDA", "NAO DECIDE (a classe depende do custo dos pr'
roda analisador-compat-pretest-decide analisa-g16t.py '    lines.append("  pretest estimates against the observed walls: consistent (checked after the sums above' '    if zone != "A":
        return "NO-GO (the event-cost correction of the pretest is incompatible)", lines
    lines.append("  pretest estimates against the observed walls: consistent (checked after the sums above' "$A" 'assert clp(ms={a_: 9\.75, b_: 10\.25})\.startswith("GO") and clp(ms={a_: 9\.7499, b_: 10\.2501}'
roda analisador-compat-pretest-sem-linha analisa-g16t.py '    lines.append("  pretest correction against the measured G: "' '    _unused = ("  pretest correction against the measured G: "' "$A" 'assert not r_i\.startswith("NO-GO (the event-cost") and "INFORMATION ONLY, not a decision" '
roda analisador-limite-inferior-omitido analisa-g16t.py '    linhas.append("    SP'"'"' and L'"'"' above are LOWER BOUNDS' '    _unused = ("    SP'"'"' and L'"'"' above are LOWER BOUNDS' "$A" 'assert r_w\.startswith("VALIDA (") and "correction compatible with the measured G_puro" in '
roda analisador-nota-piso-removida analisa-g16t.py 'controle da fila cheia valido; {raw_floor_note(Gp, SP, P)})"' 'controle da fila cheia valido)"' "$A" 'r_f1, t_f1 = note_case("rev-1 fixture (G_puro > SP)", REV1, "-11\.49", "APPLIED", "not appl'
roda analisador-nota-piso-l-invertido analisa-g16t.py "raw L floor {'APPLIED' if Gp > SP else 'not applied'}" "raw L floor {'APPLIED' if Gp < SP else 'not applied'}" "$A" 'r_f1, t_f1 = note_case("rev-1 fixture (G_puro > SP)", REV1, "-11\.49", "APPLIED", "not appl'
roda analisador-nota-piso-r-sem-sinal analisa-g16t.py 'signed raw R/P {float((SP - Gp) / P) * 100:+.2f}%' 'signed raw R/P {float((SP - Gp) / P) * 100:.2f}%' "$A" 'assert re\.search(r"outside the span \[0-9\.\]+% \\(raw diagnostic ratios, NOT an additive comp'
roda analisador-nota-piso-o-sempre-nao analisa-g16t.py "raw O floor {'APPLIED' if SP > P else 'not applied'}" "raw O floor {'not applied'}" "$A" 'r_f3, t_f3 = note_case("SP above P by the tolerance (O floor)", dict(dur=\[5000\] \* NET, dur'
roda analisador-nota-piso-r-invertido analisa-g16t.py 'float((SP - Gp) / P) * 100:+.2f}%' 'float((Gp - SP) / P) * 100:+.2f}%' "$A" 'r_f1, t_f1 = note_case("rev-1 fixture (G_puro > SP)", REV1, "-11\.49", "APPLIED", "not appl'
roda analisador-nota-piso-o-no-limite analisa-g16t.py "raw O floor {'APPLIED' if SP > P else 'not applied'}" "raw O floor {'APPLIED' if SP >= P else 'not applied'}" "$A" 'assert "raw O floor not applied" in n_(500, 2000, 2000) and "raw O floor APPLIED" in n_(50'
roda analisador-nota-piso-l-no-limite analisa-g16t.py "raw L floor {'APPLIED' if Gp > SP else 'not applied'}" "raw L floor {'APPLIED' if Gp >= SP else 'not applied'}" "$A" 'r_f2, t_f2 = note_case("control (G_puro = SP)", {\*\*REV1, "dur_queue": \[5000\] \* NET}, "+0\.0'
roda analisador-nota-resumo-removida analisa-g16t.py "outside the span {float(O / P) * 100:.2f}% ({raw_floor_note(Gp, SP, P)}); {marker}; corrected S3" "outside the span {float(O / P) * 100:.2f}%; {marker}; corrected S3" "$A" 'assert re\.search(r"outside the span \[0-9\.\]+% \\(raw diagnostic ratios, NOT an additive comp'
roda analisador-nota-resumo-conflito-removida analisa-g16t.py "outside the span {float(O / P) * 100:.2f}% ({raw_floor_note(Gp, SP, P)}); ceilings omitted" "outside the span {float(O / P) * 100:.2f}%; ceilings omitted" "$A" 'assert re\.search(r"outside the span \[0-9\.\]+% \\(raw diagnostic ratios, NOT an additive comp'
roda analisador-golden-texto-normaliza-tudo analisa-g16t.py '    return RAW_FLOOR_NOTE_RE.sub("", t)' '    return t[:40]' "$A" 'assert not chg_t, ("text golden of 310", len(chg_t), chg_t\[:3\])'
}
J_CTRL=1
lista_controle() {
  case "$G16T_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g16t.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g16t.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' "$A" 'assert const == lit and txt in crit, (cons' ;;
    outra) roda controle-outra-assercao analisa-g16t.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' "$A" 'assert r_b\.startswith("NAO DECIDE (the event-cost correction is compatible with the measur' ;;   # falha deliberada em OUTRA assercao: NAO pode contar como deteccao (rc 1, "NAO detectado")
    rc0) roda controle-texto-sem-falha analisa-g16t.py 'OVERHEAD_MAX = 0.03 ' 'OVERHEAD_MAX = 0.04 ' 'echo "assert const == lit and txt in crit, (cons"; true' 'assert const == lit and txt in crit, (cons' ;;   # o texto aparece mas o comando sai com rc 0: NAO pode contar (rc 1)
    *) echo "G16T_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G16T_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g16t-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g16t: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${G16T_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-g16t: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
[ "$NPLAN" -gt 0 ] || { rm -f "$PLANO_LISTA"; echo "mutantes-g16t: FALHA: nenhum mutante planejado (0 de 0 nunca vale)"; exit 1; }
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
echo "mutantes-g16t: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && find mut-g16t -delete
if [ "$NF" = 0 ] && [ "$NPLAN" -gt 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g16t: OK (todos detectados)"; else echo "mutantes-g16t: $NF nao detectado(s) ou sem resultado"; exit 1; fi

