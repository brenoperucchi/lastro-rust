#!/usr/bin/env bash
# Os mutantes ainda sao os da G17 (atencao encadeada); nao cobrem o R3. So os controles sao usados pelo test-janela-r3ab.sh.
shopt -s extglob
# Prova por MUTANTES (sem GPU) da unidade R3AB-ATTN-CHAIN (atencao encadeada, LASTRO_ATTN_CHAIN): cada sabotagem do Rust (attn_chain.rs, camada_gpu.rs, atn_gpu.rs, r3_integra.rs, r3ab_count_kernel.rs), de janela-r3ab.sh, lanca-r3ab.sh, compila-r3ab.sh e analisa-r3ab.py tem de fazer a verificacao correspondente FALHAR no texto certo (contagens dos testes: nas linhas `exige` de compila-r3ab.sh).
# Trabalha numa copia em <repositorio>/tmp/mut-r3ab (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU. TMPDIR dos autotestes = <copia>/tmp (nunca /tmp).
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere. Os mutantes de Rust compilam e rodam os testes puros (so no Debian, com CARGO_TARGET_DIR proprio fora de /tmp).
# Oraculos estreitos: cada mutante espera o TEXTO da verificacao que prova a causa (a mensagem do ok/ko ou da asserção), nao so um codigo de saida. R3AB_MUT_SO e um glob do nome (extglob ligado: aceita @(a|b)).
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-r3ab"
CT=${R3AB_MUT_CARGO_TARGET:-${HOME:?}/.cache/cargo-target/r3ab-mut}   # alvo do cargo dos mutantes de Rust (fora de /tmp)
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${R3AB_MUT_JOBS:-4}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
[[ "${R3AB_MUT_TETO:-1500}" =~ ^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: R3AB_MUT_TETO invalido '${R3AB_MUT_TETO}' (inteiro positivo; 0 desligaria o timeout)"; exit 2; }
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): R3AB_MUT_SO_CONTROLE=texto|preparo|morte|outra|rc0|memoria roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (R3AB_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (R3AB_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${R3AB_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
# Teto duro de memoria por mutante (r3ab10: um mutante descontrolado levou o agregado a 35 GB em menos de 1 min): cada mutante roda num scope do systemd com MemoryMax (padrao 6G, R3AB_MUT_MEMMAX; 0 desliga) e sem swap; o processo morto pelo teto (rc 137/143) ou pelo timeout (rc 124) NUNCA conta como detectado, mesmo que o texto do oraculo ja tenha sido impresso
# Revisao 313: o teto e OBRIGATORIO. Se um teto positivo foi pedido (padrao 6G) e o scope com MemoryMax/MemorySwapMax nao funciona, a rodada e RECUSADA antes de qualquer worker (rc 2); so R3AB_MUT_MEMMAX=0 explicito roda sem teto, e nesse modo o controle de memoria tambem e recusado. O estado vai na primeira linha da saida (e portanto no log).
CAP_MEM=${R3AB_MUT_MEMMAX:-6G}; PREFIXO_TETO=()
if [ "$CAP_MEM" = 0 ]; then
  TETO_ESTADO="INATIVO (R3AB_MUT_MEMMAX=0 explicito: sem teto de memoria por mutante)"
else
  [[ "$CAP_MEM" =~ ^[1-9][0-9]*[KMGT]?$ ]] || { echo "RECUSADO: R3AB_MUT_MEMMAX invalido '$CAP_MEM' (tamanho positivo, ex. 6G; 0 = sem teto, explicito)"; exit 2; }
  if [ -z "${R3AB_MUT_SO_CONFERE:-}" ]; then
    if command -v systemd-run > /dev/null 2>&1 && systemd-run --user --scope -q -p "MemoryMax=$CAP_MEM" -p MemorySwapMax=0 true > /dev/null 2>&1; then
      PREFIXO_TETO=(systemd-run --user --scope -q -p "MemoryMax=$CAP_MEM" -p MemorySwapMax=0); TETO_ESTADO="ATIVO $CAP_MEM"
    else
      echo "teto de memoria por mutante: INATIVO (systemd-run --user --scope com MemoryMax/MemorySwapMax nao funciona)"
      echo "RECUSADO: o teto de memoria por mutante ($CAP_MEM) foi pedido e nao pode ser aplicado; nenhum worker foi iniciado (use R3AB_MUT_MEMMAX=0 so de proposito)"; exit 2
    fi
  else TETO_ESTADO="nao verificado (so confere os alvos)"; fi
fi
echo "teto de memoria por mutante: $TETO_ESTADO"
if [ "${R3AB_MUT_SO_CONTROLE:-}" = memoria ] && [ "$CAP_MEM" = 0 ]; then echo "RECUSADO: o controle de memoria aloca 9 GB e nao roda sem teto (R3AB_MUT_MEMMAX=0)"; exit 2; fi
NPLAN=0; ERROS_ALVO=0
roda_um() {  # $1 = nome, $2 = arquivo a sabotar (relativo a pasta da unidade), $3 antigo, $4 novo, $5 = comando que deve FALHAR com saida contendo $6; imprime UMA linha ok/FALHA; devolve 3 se o preparo da copia falhar
  local d="$M/$1"; mkdir -p "$d" || return 3
  ( cd "$RAIZ" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | tar -cf - -T - ) | tar -C "$d" -xf - || return 3
  sub "$d/qual-runs/$PASTA/$2" "$3" "$4" || return 3
  [ -z "${R3AB_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  # rust/moe-monitor (path dependency of the Cargo.toml) travels INSIDE the frozen list: the mutant tree uses the same copy as the remote tree (review 311, P2-2)
  local out crc; out=$(cd "$d/qual-runs/$PASTA" && export TMPDIR="$M/tmp" && ${PREFIXO_TETO[@]+"${PREFIXO_TETO[@]}"} timeout -k 10 "${R3AB_MUT_TETO:-1500}" bash -c "$5" 2>&1); crc=$?
  # revisao 309: detectar exige as DUAS coisas: o comando FALHOU (rc != 0) E a saida traz o texto da assercao ESPECIFICA do mutante; so o texto (comando que sai com rc 0) ou so a falha (outra assercao) nao contam
  if [ "$crc" = 124 ] || [ "$crc" = 137 ] || [ "$crc" = 143 ]; then echo "FALHA mutante $1 NAO detectado (morto pelo teto de tempo ou de memoria, rc=$crc)"
  elif [ "$crc" != 0 ] && printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado (rc=$crc)"; fi
}
roda() {
  case "$1" in ${R3AB_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. R3AB_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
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
J="R3AB_SEM_COMPILACAO=1 ./test-janela-r3ab.sh"
A="python3 -I analisa-r3ab.py autoteste"
CG="cd ../../rust/moe-rt && CARGO_TARGET_DIR=$CT CARGO_BUILD_JOBS=6 CUDA_VISIBLE_DEVICES= PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\" LD_LIBRARY_PATH=/usr/local/cuda/lib64 LASTRO_EXIGE_TILEIRAS=1 cargo test --release --offline"   # so no Debian
RA="$CG --lib attn_chain::tests"    # testes da chave LASTRO_ATTN_CHAIN, contadores de finitude e guardas de fonte da atencao encadeada (10)
RI="$CG --test r3_integra"     # testes puros do harness r3_integra (so no Debian)
RC="$CG --test r3ab_count_kernel -- --nocapture"   # o kernel de contagem de nao finitos ate o cubin (IR)
lista() {
roda placa-sem-memoria janela-r3ab.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" 'FALHA placa mem'
roda placa-sem-capacidade janela-r3ab.sh 'RTX 5090, 12\.0, [0-9]+$' 'RTX 5090, [0-9.]+, [0-9]+$' "$J" 'FALHA placa cc'
roda vazia-sempre-vazia janela-r3ab.sh '[ -z "$(printf '"'"'%s'"'"' "$1" | tr -d '"'"'[:space:]'"'"')" ]' 'true' "$J" 'FALHA ocupada'
roda i6-sempre-verdadeiro janela-r3ab.sh 'i6_lastro() { grep -q "${2:-r3_integra}" "$1" 2>/dev/null; }' 'i6_lastro() { true; }' "$J" 'FALHA I6 lastro sem'
roda i6-ignora-o-nome janela-r3ab.sh 'grep -q "${2:-r3_integra}" "$1"' 'grep -q "r3_integra" "$1"' "$J" 'FALHA I6 seguranca com'
roda veredito-reprova-vira-sem-prova janela-r3ab.sh '  if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi
' '' "$J" 'FALHA veredito reprova'
roda veredito-ignora-rc janela-r3ab.sh '[ "$2" = 0 ] && grep -q '"'"'^VEREDITO: PASSA'"'"'' 'grep -q '"'"'^VEREDITO: PASSA'"'"'' "$J" 'FALHA veredito rc124'
roda veredito-sem-ignorado janela-r3ab.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'VRAM-VIOLACAO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito ignorado com PASSA'
roda veredito-sem-violacao janela-r3ab.sh 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' 'IGNORADO|^VEREDITO: SEM PROVA' "$J" 'FALHA veredito violacao'
roda limpa-sem-home janela-r3ab.sh '-e '"'"'s#/home/[^/ ]+#/<home>#g'"'"' ' '' "$J" 'FALHA limpa'
roda limpa-sem-uuid janela-r3ab.sh '-e '"'"'s/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g'"'"' ' '' "$J" 'FALHA limpa'
roda teto-sem-maximo janela-r3ab.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" 'FALHA teto'
roda binario-nao-unico janela-r3ab.sh '  [ "$n" = 1 ] || return 1
  printf' '  true
  printf' "$J" 'FALHA acha_binario 2'
roda binario-nao-executavel janela-r3ab.sh '[ -f "$f" ] && [ -x "$f" ] || continue' '[ -f "$f" ] || continue' "$J" 'FALHA acha_binario nx'
roda binario-aceita-extensao janela-r3ab.sh '    case ${f##*/} in *.*) continue;; esac
' '' "$J" 'FALHA acha_binario 1'
roda ambiente-herda-perfil-evt janela-r3ab.sh '-u LASTRO_EVENT_PROFILE ' '' "$J" 'FALHA janela-r3ab nao remove LASTRO_EVENT_PROFILE'
roda compila-sem-testes-do-perfil-evt compila-r3ab.sh 'exige "testes dos eventos por kernel (chave, amostragem, contadores, fila, guardas de fonte)" 30 30 "" --lib event_profile::tests
' '' "$J" 'FALHA compila-r3ab: etapas'
roda compila-contagem-perfil-evt-errada compila-r3ab.sh 'guardas de fonte)" 30 30' 'guardas de fonte)" 29 30' "$J" 'FALHA compila-r3ab: etapas'
roda ambiente-herda-perfil-seg janela-r3ab.sh '-u LASTRO_PERFIL_SEG ' '' "$J" 'FALHA janela-r3ab nao remove LASTRO_PERFIL_SEG'
roda compila-sem-testes-do-perfil-seg compila-r3ab.sh 'exige "testes do perfil por segmento (chave, contadores, guardas de fonte)" 10 10 "" --lib perfil_seg::tests
' '' "$J" 'FALHA compila-r3ab: etapas'
roda compila-contagem-perfil-seg-errada compila-r3ab.sh 'guardas de fonte)" 10 10' 'guardas de fonte)" 9 10' "$J" 'FALHA compila-r3ab: etapas'
roda dump-no-lugar-errado janela-r3ab.sh 'DUMP_SHA="$RAIZ/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"' 'DUMP_SHA="$AQUI/DUMP-AB.sha256"' "$J" 'FALHA janela falsa a'
roda dump-nao-confere-nao-recusa janela-r3ab.sh '2>&1 || recusa "os dumps do G-1' '2>&1 || true "os dumps do G-1' "$J" 'FALHA janela dump adulterado'
roda ambiente-herda-encadeia janela-r3ab.sh '-u LASTRO_ENCADEIA ' '' "$J" 'FALHA janela-r3ab nao remove LASTRO_ENCADEIA'
roda estado-sempre-valida janela-r3ab.sh '[ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' 'est=VALIDA' "$J" 'FALHA validade'
roda estado-valida-sem-seguranca janela-r3ab.sh ' && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA' ' && est=VALIDA' "$J" 'FALHA validade (valida-sem-seguranca)'
roda validade-sem-campo-seguranca janela-r3ab.sh '; echo "seguranca=${SEG_FINAL:-ausente}"' '' "$J" 'FALHA validade: campo seguranca'
roda seguranca-etapa-removida janela-r3ab.sh 'estagio_seguranca
[ "$SEG_FINAL" = OK ] && estagio_integra' 'SEG_FINAL=OK
estagio_integra' "$J" 'FALHA janela falsa a: seguranca'
roda seguranca-medidas-rodam-apos-falha janela-r3ab.sh '[ "$SEG_FINAL" = OK ] && estagio_integra' 'estagio_integra' "$J" 'FALHA janela falsa d (rc='
roda seguranca-falha-nao-rc3 janela-r3ab.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then VEREDITO_FINAL="SEM PROVA";' "$J" 'FALHA janela falsa d (rc='
roda seguranca-falha-sem-sem-prova janela-r3ab.sh 'if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA";' 'if [ "$v" != OK ]; then RC=3;' "$J" 'FALHA deadline: refusal rc'
roda seguranca-veredito-aceita-zero janela-r3ab.sh 'grep -Eqx "running $n tests?" "$1" && ' '' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-ignora-rc janela-r3ab.sh 'if [ "$2" = 0 ] && grep -Eqx "running $n tests?"' 'if grep -Eqx "running $n tests?"' "$J" 'FALHA seguranca rc'
roda seguranca-veredito-aceita-ignorado janela-r3ab.sh '; 0 ignored; 0 measured; $4 filtered out" "$1" && !' '; [0-9]* ignored; 0 measured; $4 filtered out" "$1" && !' "$J" 'FALHA seguranca ignorado'
roda seguranca-veredito-aceita-texto-ignorado janela-r3ab.sh ''"'"'IGNORADO|SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' ''"'"'SEM PROVA|VRAM-VIOLACAO'"'"' "$1"; then echo OK' "$J" 'FALHA seguranca IGNORADO texto'
roda seguranca-veredito-n-nao-numerico janela-r3ab.sh '[[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo FALHA; return; }' '' "$J" 'FALHA seguranca esperado 0'
roda seguranca-n-errado janela-r3ab.sh 'N_SEG=9; TETO_SEG=300' 'N_SEG=5; TETO_SEG=300' "$J" 'FALHA janela-r3ab: N_SEG/TETO_SEG'
roda seguranca-teto-maior janela-r3ab.sh 'N_SEG=9; TETO_SEG=300' 'N_SEG=9; TETO_SEG=840' "$J" 'FALHA janela-r3ab: N_SEG/TETO_SEG'
roda seguranca-lista-nao-confere janela-r3ab.sh '[ "$N_LISTA_SEG" = "$N_SEG" ] || recusa' 'true || recusa' "$J" 'FALHA janela falsa g (rc='
roda seguranca-i6-nao-invalida janela-r3ab.sh 'NAO apareceu na lista da placa"; v=FALHA; fi
  registra "R3AB seguranca veredito' 'NAO apareceu na lista da placa"; fi
  registra "R3AB seguranca veredito' "$J" 'FALHA janela falsa n (rc='
roda seguranca-sem-checar-filtrados janela-r3ab.sh '; 0 measured; $4 filtered out" "$1"' '; 0 measured; [0-9]* filtered out" "$1"' "$J" 'FALHA seguranca filtrados'
roda seguranca-lista-sem-filtro janela-r3ab.sh 'N_LISTA_SEG=$(lista_seguranca "$BINS" "$FILTRO_SEG")' 'N_LISTA_SEG=$(lista_seguranca "$BINS" "")' "$J" 'FALHA janela falsa a'
roda seguranca-funcao-ignora-filtro janela-r3ab.sh '  "$1" $2 --ignored --list 2>/dev/null' '  "$1" --ignored --list 2>/dev/null' "$J" 'FALHA janela falsa a'
roda seguranca-exec-sem-filtro janela-r3ab.sh '"$BINS" "~$FILTRO_SEG" "$BRUTO/seguranca"' '"$BINS" "-" "$BRUTO/seguranca"' "$J" 'FALHA janela falsa a'
roda seguranca-exec-filtro-exato janela-r3ab.sh 'case "$3" in "~"?*) filtro=("${3#\~}");; esac' 'case "$3" in "~"?*) filtro=("${3#\~}" --exact);; esac' "$J" 'FALHA janela falsa a'
roda seguranca-rc-nao-lido janela-r3ab.sh '  v=$(veredito_seguranca "$out" "$rc" "$N_SEG" "$N_FILT_SEG")' '  v=$(veredito_seguranca "$out" 0 "$N_SEG" "$N_FILT_SEG")' "$J" 'FALHA janela falsa m (rc='
roda validade-cabecalho-do-ab janela-r3ab.sh 'echo "${CAB_VALIDADE:-R3AB-VALIDADE v1}"' 'echo "AB-VALIDADE v1"' "$J" 'FALHA validade a: AB-VALIDADE v1'
roda fim-interrompida-nao-registra janela-r3ab.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" 'FALHA saneamento (fim-interrompida)'
roda saneamento-sem-rc janela-r3ab.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" 'FALHA saneamento (sane-rc0)'
roda cleanup-sem-rc janela-r3ab.sh '(pids:$PENDENTES)"; [ "$rc" -ne 0 ] || rc=4; }' '(pids:$PENDENTES)"; }' "$J" 'FALHA falha de cleanup (exit-rc0)'
roda marcador-nao-confere janela-r3ab.sh "[ \"\$(printf '%s\\n' \"\$MARCADOR_ATUAL\" | grep -v '^gguf_')\" = \"\$(printf '%s\\n' \"\$MARCADOR_PREFLIGHT\" | grep -v '^gguf_')\" ]" 'true' "$J" 'FALHA janela marcador binario'
roda log-preexistente-nao-recusa janela-r3ab.sh '  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe' '  true || { echo "RECUSADO: o log ja existe' "$J" 'FALHA janela pre-existente'
roda congelado-nao-confere janela-r3ab.sh '>> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere' '>> "$LOG" 2>&1 || true "CONGELADO.sha256 nao confere' "$J" 'FALHA janela congelado'
roda i6-nao-invalida janela-r3ab.sh '[ "$v" != VALIDO ] || v="SEM PROVA"; fi' 'true; fi' "$J" 'FALHA janela falsa e (rc='
roda estagio-falho-nao-rc3 janela-r3ab.sh '  [ "$v" = VALIDO ] || RC=3' '  true' "$J" 'FALHA janela falsa b'
roda nao-mata-descendente janela-r3ab.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" 'FALHA descendente em sessao propria'
roda compila-contagem-errada compila-r3ab.sh '(chave, pre-requisitos, esperas, Pendencia)" 22 22' '(chave, pre-requisitos, esperas, Pendencia)" 21 22' "$J" 'FALHA compila-r3ab: etapas'
roda compila-sem-puros-do-encadeia-gpu compila-r3ab.sh 'exige "testes puros do encadeia_gpu" 21 10 "" --test encadeia_gpu
' '' "$J" 'FALHA compila-r3ab: etapas'
roda compila-sem-tileiras compila-r3ab.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" 'FALHA compila-r3ab: estrutura'
roda compila-aceita-zero-testes compila-r3ab.sh '"^test result: ok\. $np passed; 0 failed"' '"^test result: ok\. "' "$J" 'FALHA exige: zero passando'
roda compila-sem-checar-contagem compila-r3ab.sh 'printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && ' '' "$J" 'FALHA exige: contagem do running'
roda compila-sem-linha-extra compila-r3ab.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" 'FALHA exige: sem cubin ok'
roda compila-sem-binario-unico compila-r3ab.sh '  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario' '  true || { echo "FALHA: esperado exatamente um binario' "$J" 'FALHA compila-r3ab: estrutura'
roda lanca-lista-sem-um-caminho lanca-r3ab.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-r3ab.sh)' "$J" 'FALHA pacote nao cobre o CONGELADO'
roda lanca-lista-sem-as-fontes lanca-r3ab.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" 'FALHA pacote nao cobre o CONGELADO'
roda lanca-lista-sem-o-teste lanca-r3ab.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v r3_integra.rs)' "$J" 'FALHA pacote nao cobre o CONGELADO'
roda lanca-sem-o-proprio-manifesto lanca-r3ab.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" 'FALHA pacote nao cobre o CONGELADO'
roda lanca-extrai-sem-substituir lanca-r3ab.sh '-xmf -' '-xmkf -' "$J" 'FALHA lanca: extracao remota'
roda lanca-teto-do-envelope lanca-r3ab.sh 'JANELA_ARG=janela; ENVELOPE_TETO=1060;' 'JANELA_ARG=janela; ENVELOPE_TETO=780;' "$J" 'FALHA lanca dry-run'
roda lanca-caminho-absoluto lanca-r3ab.sh 'case "${!v}" in /*|*..*' 'case "${!v}" in *..*' "$J" 'FALHA lanca caminho'
roda janela-deadline-guarda-removida janela-r3ab.sh '[ "$((10#$teto))" -le 0 ]' '[ "$((10#$teto))" -lt 0 ]' "$J" 'FALHA deadline remaining 0'
roda janela-deadline-sem-validacao-inteiro janela-r3ab.sh '! [[ "$teto" =~ ^[0-9]+$ ]] || ' '' "$J" 'FALHA deadline ceiling'
roda janela-deadline-etapa-le-duas-vezes janela-r3ab.sh '[ "$teto" != STAGE ] || teto=$(remaining)' '[ "$teto" != STAGE ] || { remaining > /dev/null; teto=$(remaining); }' "$J" 'FALHA deadline remaining'
roda janela-deadline-define-etapa-duas-leituras janela-r3ab.sh 'DEADLINE=$((a + r))' 'DEADLINE=$(( $(now) + r ))' "$J" 'FALHA deadline define_etapa'
roda janela-deadline-kill-zero janela-r3ab.sh '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { LASTRO_PID=; return 1; }' ':' "$J" 'FALHA deadline kill 0'
roda janela-deadline-seguranca-sem-guarda janela-r3ab.sh ' || { registra "R3AB: SEM PROVA, the stage deadline expired before launch (seguranca): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }' '' "$J" 'FALHA deadline: launches'
roda janela-deadline-eventos-restante-duas-leituras janela-r3ab.sh 'lanca_lastro_teste STAGE "$BINL"' 'lanca_lastro_teste "$(remaining)" "$BINL"' "$J" 'FALHA deadline: launches'
roda compila-deadline-teto-zero-aceito compila-r3ab.sh '^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: R3AB_TETO_COMPILA' '^[0-9]{1,6}$ ]] || { echo "RECUSADO: R3AB_TETO_COMPILA' "$J" 'FALHA deadline compila ceiling'
roda janela-deadline-kill-config-sem-validacao janela-r3ab.sh '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid' '[[ "${LASTRO_KILL_APOS:-10}" =~ ^[0-9]{1,4}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid' "$J" 'FALHA deadline kill config'
roda janela-deadline-kill-config-sem-valor janela-r3ab.sh 'RECUSADO: LASTRO_KILL_APOS invalid '"'"'${LASTRO_KILL_APOS}'"'"' (positive integer up to 9999; 0 would disable the safety KILL)' 'RECUSADO: LASTRO_KILL_APOS invalid (positive integer up to 9999; 0 would disable the safety KILL)' "$J" 'FALHA deadline kill config'
roda janela-stride-herdado-nao-removido janela-r3ab.sh '-u LASTRO_EVENT_PROFILE_STRIDE ' '' "$J" 'FALHA ambiente do teste'
roda janela-validade-sem-hash-binarios janela-r3ab.sh 'echo "bin_encadeia_sha256=${BINS_SHA:-ausente}"; ' '' "$J" 'FALHA validade sem hashes dos binarios'
roda janela-sem-origem janela-r3ab.sh 'echo "origin_criterio_sha256=${ORIG_CRIT:-ausente}"; ' '' "$J" 'FALHA janela-r3ab: validade'
roda janela-origem-do-roteiro-errado janela-r3ab.sh 'ORIG_SCRIPT=$(sha256sum "${BASH_SOURCE[0]}" | cut -d'"'"' '"'"' -f1)' 'ORIG_SCRIPT=$(sha256sum "$CRITERIO" | cut -d'"'"' '"'"' -f1)' "$J" 'FALHA validade sem hashes dos binarios ou da origem'
roda analisador-comprovante-sem-script analisa-r3ab.py 'if validity.get("origin_script_sha256") != voucher["script_sha256"]:' 'if False:' "$A" 'AssertionError: origin_script_sha256'
roda analisador-comprovante-sem-gguf analisa-r3ab.py '    for k in ("script_sha256", "gguf_identity_sha256", "gguf_sha256"):
        got' '    for k in ("script_sha256",):
        got' "$A" 'AssertionError: (.gguf_identity_sha256., (.ADOTAVEL'
roda analisador-limite-adopta-2 analisa-r3ab.py 'GAIN_ADOPT = Fraction(1) ' 'GAIN_ADOPT = Fraction(2) ' "$A" 'assert (T95_DF5, GAIN_ADOPT, NOISE_MAX) == (Fraction(25706, 10000), 1, 1)'
roda analisador-limite-ruido-2 analisa-r3ab.py 'NOISE_MAX = Fraction(1) ' 'NOISE_MAX = Fraction(2) ' "$A" 'assert (T95_DF5, GAIN_ADOPT, NOISE_MAX) == (Fraction(25706, 10000), 1, 1)'
roda analisador-t-normal analisa-r3ab.py 'T95_DF5 = Fraction(25706, 10000)' 'T95_DF5 = Fraction(19600, 10000)' "$A" 'assert (T95_DF5, GAIN_ADOPT, NOISE_MAX) == (Fraction(25706, 10000), 1, 1)'
roda analisador-passos-63 analisa-r3ab.py 'STEPS = 64 ' 'STEPS = 63 ' "$A" 'assert (STEPS, WARMUP_PER_ARM, BLOCKS, PAIRS, LAYERS) == (64, 2, 3, 6, 10)'
roda analisador-blocos-2 analisa-r3ab.py 'BLOCKS = 3 ' 'BLOCKS = 2 ' "$A" 'assert (STEPS, WARMUP_PER_ARM, BLOCKS, PAIRS, LAYERS) == (64, 2, 3, 6, 10)'
roda analisador-camadas-9 analisa-r3ab.py 'LAYERS = 10 ' 'LAYERS = 9 ' "$A" 'assert (STEPS, WARMUP_PER_ARM, BLOCKS, PAIRS, LAYERS) == (64, 2, 3, 6, 10)'
roda analisador-aquecimento-1 analisa-r3ab.py 'WARMUP_PER_ARM = 2 ' 'WARMUP_PER_ARM = 1 ' "$A" 'assert (STEPS, WARMUP_PER_ARM, BLOCKS, PAIRS, LAYERS) == (64, 2, 3, 6, 10)'
roda analisador-adota-estrito analisa-r3ab.py 'if all(g >= GAIN_ADOPT for g in gains) and' 'if all(g > GAIN_ADOPT for g in gains) and' "$A" 'assert dec(build(b_ms=gain_case(1)))\[0\]\.startswith("ADOTAVEL")'
roda analisador-adota-qualquer analisa-r3ab.py 'if all(g >= GAIN_ADOPT for g in gains) and' 'if any(g >= GAIN_ADOPT for g in gains) and' "$A" 'assert dec(build(b_ms=mixed))\[0\]\.startswith("NENHUM")'
roda analisador-adota-sem-intervalo analisa-r3ab.py ' and all(e for _, e, _ in res.values()):' ':' "$A" 'assert r_wide\[0\]\.startswith("NENHUM") and "does not exclude zero in favor of B" in "\\n"\.jo'
roda analisador-adota-intervalo-so-um analisa-r3ab.py 'and all(e for _, e, _ in res.values()):' 'and any(e for _, e, _ in res.values()):' "$A" 'assert r_wide\[0\]\.startswith("NENHUM") and "does not exclude zero in favor of B" in "\\n"\.jo'
roda analisador-intervalo-ignorado analisa-r3ab.py 'excludes = mean_d < 0 and T95_DF5 ** 2 * var_d / PAIRS < mean_d ** 2' 'excludes = mean_d < 0' "$A" 'assert r_wide\[0\]\.startswith("NENHUM") and "does not exclude zero in favor of B" in "\\n"\.jo'
roda analisador-intervalo-sem-raiz-n analisa-r3ab.py 'T95_DF5 ** 2 * var_d / PAIRS < mean_d ** 2' 'T95_DF5 ** 2 * var_d < mean_d ** 2' "$A" 'assert r_wide\[0\]\.startswith("ADOTAVEL"), r_wide'
roda analisador-intervalo-sem-sinal analisa-r3ab.py 'excludes = mean_d < 0 and' 'excludes = True and' "$A" 'assert "does not exclude zero in favor of B" in "\\n"\.join(r_\[1\]) and "excludes zero in fav'
roda analisador-variancia-pop analisa-r3ab.py 'var_d = sum((x - mean_d) ** 2 for x in d) / (PAIRS - 1)' 'var_d = sum((x - mean_d) ** 2 for x in d) / PAIRS' "$A" 'assert not ex_ and g_ > 1, (g_, ex_)'
roda analisador-ruido-pop analisa-r3ab.py 'var_a = sum((x - s_a) ** 2 for x in a) / (PAIRS - 1)' 'var_a = sum((x - s_a) ** 2 for x in a) / PAIRS' "$A" 'assert loud\[0\] == "SEM PROVA" and "noise" in loud\[1\], loud'
roda analisador-ruido-estrito analisa-r3ab.py 'noisy = var_a * 10000 > s_a ** 2 * NOISE_MAX ** 2' 'noisy = var_a * 10000 >= s_a ** 2 * NOISE_MAX ** 2' "$A" 'assert n_ is False, "exactly 1\.0% noise is within the limit"'
roda analisador-ruido-ignorado analisa-r3ab.py 'if any(noisy for _, _, noisy in res.values()):' 'if False:' "$A" 'assert loud\[0\] == "SEM PROVA" and "noise" in loud\[1\], loud'
roda analisador-ruido-so-p2 analisa-r3ab.py 'if any(noisy for _, _, noisy in res.values()):' 'if res["p2"][2]:' "$A" 'assert dec(build(a_ms=loud_one, b_ms={c: \[Fraction("9\.8")\] \* 6 for c in CASES}))\[0\] == "SE'
roda analisador-ganho-sem-sinal analisa-r3ab.py 'gain = -mean_d / s_a * 100' 'gain = mean_d / s_a * 100' "$A" 'assert dec(build(b_ms=gain_case(1)))\[0\]\.startswith("ADOTAVEL")'
roda analisador-ganho-sobre-b analisa-r3ab.py 's_a = sum(a) / PAIRS
    mean_d' 's_a = sum(b) / PAIRS
    mean_d' "$A" 'assert dec(build(b_ms=gain_case(1)))\[0\]\.startswith("ADOTAVEL")'
roda analisador-diferenca-invertida analisa-r3ab.py 'd = [bb - aa for aa, bb in zip(a, b)]' 'd = [aa - bb for aa, bb in zip(a, b)]' "$A" 'assert dec(build(b_ms=gain_case(1)))\[0\]\.startswith("ADOTAVEL")'
roda analisador-pares-embaralhados analisa-r3ab.py 'd = [bb - aa for aa, bb in zip(a, b)]' 'd = [bb - aa for aa, bb in zip(a, b[::-1])]' "$A" 'assert r_\[0\]\.startswith("ADOTAVEL"), ("adjacent pairs", r_)'
roda analisador-hash-nao-comparado analisa-r3ab.py '        elif h != ref_hash.get(case):' '        elif False:' "$A" 'assert r\[0\] == "SEM PROVA" and "bit for bit" in r\[1\], (k, r)'
roda analisador-hash-so-medidos analisa-r3ab.py '        elif h != ref_hash.get(case):' '        elif not disc and h != ref_hash.get(case):' "$A" 'assert r\[0\] == "SEM PROVA" and "bit for bit" in r\[1\], (k, r)'
roda analisador-hash-so-braco-b analisa-r3ab.py '        elif h != ref_hash.get(case):' '        elif arm == "B" and h != ref_hash.get(case):' "$A" 'assert r\[0\] == "SEM PROVA" and "bit for bit" in r\[1\], (k, r)'
roda analisador-camadas-b-minimo-1 analisa-r3ab.py 'if int(fl) < STEPS * LAYERS:' 'if int(fl) < 1:' "$A" 'assert r\[0\] == "SEM PROVA" and "chained attention layers" in r\[1\], (k, r)'
roda analisador-camadas-b-sem-minimo analisa-r3ab.py 'if int(fl) < STEPS * LAYERS:' 'if False:' "$A" 'assert r\[0\] == "SEM PROVA" and "chained attention layers" in r\[1\], (k, r)'
roda analisador-camadas-a-aceita analisa-r3ab.py '        elif int(fl) != 0:' '        elif False:' "$A" 'assert r\[0\] == "SEM PROVA" and "chained attention layers" in r\[1\], (k, r)'
roda analisador-ordem-do-braco analisa-r3ab.py 'row["arm"] != arm or ' '' "$A" 'assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row\.update(arm="B") if kk == 2 e'
roda analisador-ordem-do-prompt analisa-r3ab.py 'row["case"] != case or ' '' "$A" 'assert r\[0\] == "SEM PROVA", (k, r)'
roda analisador-numero-do-pedido analisa-r3ab.py 'row["request"] != str(k) or ' '' "$A" 'assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row\.update(request="99") if kk ='
roda analisador-descartado-nao-conferido analisa-r3ab.py ' or row["discarded"] != str(disc)' '' "$A" 'assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row\.update(discarded="0") if kk '
roda analisador-passos-nao-conferidos analisa-r3ab.py 'if row["steps"] != str(STEPS):' 'if False:' "$A" 'assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row\.update(steps="63") if kk == '
roda analisador-contagem-frouxa analisa-r3ab.py 'if len(rows) != len(script):' 'if len(rows) < len(script):' "$A" 'assert dec(build(b_ms=gain_case(3)) + \[build()\[0\]\])\[0\] == "SEM PROVA"                     '
roda analisador-hash-formato analisa-r3ab.py 'if len(h) != 16 or any(ch not in "0123456789abcdef" for ch in h):' 'if False:' "$A" 'assert r\[0\] == "SEM PROVA" and "16 lower-case hex digits" in r\[1\], (bad_hash, r)'
roda analisador-ms-zero-aceito analisa-r3ab.py '    if v <= 0:' '    if v < 0:' "$A" 'assert r\[0\] == "SEM PROVA" and "ms_median" in r\[1\], (k, bad, r)'
roda analisador-ms-formato analisa-r3ab.py 'if not (1 <= len(parts) <= 2) or any(not p.isdigit() or not p.isascii() for p in parts) or (len(parts) == 2 and parts[1] == ""):' 'if False:' "$A" 'assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row, bad=bad: row\.update(ms_median=ba'
roda analisador-medidos-com-descartados analisa-r3ab.py '        if not disc:
            ms[(case, arm)].append(m)' '        if True:
            ms[(case, arm)].append(m)' "$A" 'assert dec(build(b_ms=gain_case(1)))\[0\]\.startswith("ADOTAVEL")'
roda analisador-seis-pares analisa-r3ab.py '    if len(a) != PAIRS or len(b) != PAIRS:' '    if len(a) < 1 or len(b) < 1:' "$A" 'raise AssertionError(f"{n_req} measured requests accepted")'
roda analisador-validade-estado analisa-r3ab.py 'validity.get("estado") != "VALIDA" or ' '' "$A" 'assert dec(build(b_ms=gain_case(3)), {\*\*good_v, k: v})\[0\] == "SEM PROVA", (k, v)'
roda analisador-validade-rc analisa-r3ab.py ' or validity.get("rc") != "0"' '' "$A" 'assert dec(build(b_ms=gain_case(3)), {\*\*good_v, k: v})\[0\] == "SEM PROVA", (k, v)'
roda analisador-validade-criterio analisa-r3ab.py 'validity.get("origin_criterio_sha256") != crit_sha or ' '' "$A" 'assert dec(build(b_ms=gain_case(3)), {\*\*good_v, k: v})\[0\] == "SEM PROVA", (k, v)'
roda analisador-validade-analisador analisa-r3ab.py ' or validity.get("origin_analisador_sha256") != analyzer_sha' '' "$A" 'assert dec(build(b_ms=gain_case(3)), {\*\*good_v, k: v})\[0\] == "SEM PROVA", (k, v)'
roda analisador-validade-tabela analisa-r3ab.py '    if validity.get("requests_sha256") != table_sha:' '    if False:' "$A" 'assert dec(build(b_ms=gain_case(3)), {\*\*good_v, k: v})\[0\] == "SEM PROVA", (k, v)'
roda analisador-validade-sem-marcador-final analisa-r3ab.py 'text[-1] != "FIM-VALIDADE" or text.count("FIM-VALIDADE") != 1' 'False' "$A" 'assert r\[0\] == 4 and "end marker" in r\[1\]'
roda analisador-validade-sem-cabecalho analisa-r3ab.py 'text[0] != "R3AB-VALIDADE v1" or ' '' "$A" 'assert r\[0\] == 4 and "header" in r\[1\]'
roda analisador-validade-campo-repetido analisa-r3ab.py '            if k in d:
                raise NoProof(f"validity file repeats {k}")
' '' "$A" 'x'
roda analisador-erro-interno-vira-decisao analisa-r3ab.py 'print(f"DECISAO: SEM PROVA (internal analyzer error: {e.__class__.__name__}: {e})")
        return 3' 'print(f"DECISAO: SEM PROVA (internal analyzer error: {e.__class__.__name__}: {e})")
        return 0' "$A" 'assert r\[0\] == 3 and "internal analyzer error: ZeroDivisionError" in r\[1\], r'
roda analisador-sem-prova-rc0 analisa-r3ab.py 'print(f"DECISAO: SEM PROVA ({e})")
        return 3' 'print(f"DECISAO: SEM PROVA ({e})")
        return 0' "$A" 'assert r\[0\] == 3 and '
roda analisador-erro-interno-nao-capturado analisa-r3ab.py '    except Exception as e:   # fail closed: nothing unexpected becomes a decision' '    except ZeroDivisionError as e:   # fail closed: nothing unexpected becomes a decision' "$A" 'r = io_capture(lambda: run(d))'
roda analisador-hash-do-criterio-do-arquivo-errado analisa-r3ab.py 'sha256_file(os.path.join(here, "CRITERIO.md")), sha256_file(os.path.abspath(__file__)), sha256_file(table), voucher)' 'sha256_file(os.path.abspath(__file__)), sha256_file(os.path.abspath(__file__)), sha256_file(table), voucher)' "$A" 'assert buf\[0\] == 0 and "DECISAO: ADOTAVEL" in buf\[1\], buf'
roda analisador-script-sem-ref-descartado analisa-r3ab.py '        s.append((c, "ref", 1))' '        s.append((c, "ref", 0))' "$A" 'assert len(script) == 34 and script\[0\] == ("p2", "ref", 1) and script\[17\] == ("p4", "ref",'
roda analisador-bloco-nao-palindromico analisa-r3ab.py '            s += [(c, "A", 0), (c, "B", 0), (c, "B", 0), (c, "A", 0)]' '            s += [(c, "A", 0), (c, "B", 0), (c, "A", 0), (c, "B", 0)]' "$A" 'assert \[x\[1\] for x in script\[1:17\]\] == \["A", "A", "B", "B"\] + \["A", "B", "B", "A"\] \* 3 and'
roda tabelas-requests-sem-cabecalho janela-r3ab.sh '"$(printf '"'"'request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls'"'"')" ] || return 1' '"$(printf '"'"'request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls'"'"')" ] || true' "$J" 'FALHA tabelas_ok cabecalho'
roda tabelas-requests-sem-contagem janela-r3ab.sh '[ "$(awk '"'"'END {print NR}'"'"' "$t")" = $((esp + 1)) ] || return 1' 'true' "$J" 'FALHA tabelas_ok 33'
roda tabelas-requests-contagem-uma-a-mais janela-r3ab.sh '= $((esp + 1)) ] || return 1' '= $((esp + 2)) ] || return 1' "$J" 'FALHA tabelas_ok 34'
roda tabelas-requests-sem-colunas janela-r3ab.sh 'NF != 8 || ' '' "$J" 'FALHA tabelas_ok colunas'
roda tabelas-requests-sem-ordem janela-r3ab.sh ' || $1 != NR-1' '' "$J" 'FALHA tabelas_ok ordem'
roda tabelas-requests-ordem-deslocada janela-r3ab.sh '$1 != NR-1' '$1 != NR' "$J" 'FALHA tabelas_ok 34'
roda validade-sem-hash-da-tabela-de-pedidos janela-r3ab.sh '[ -f "$SAIDA/r3ab.requests.tsv" ] && echo "requests_sha256=$(sha256sum "$SAIDA/r3ab.requests.tsv" | cut -d'"'"' '"'"' -f1)"' 'true' "$J" 'FALHA validade (valida-ok)'
roda validade-sem-origem-do-analisador janela-r3ab.sh 'echo "origin_analisador_sha256=${ORIG_ANALYZER:-ausente}"; ' '' "$J" 'FALHA validade a:'
roda validade-sem-origem-do-criterio janela-r3ab.sh 'echo "origin_criterio_sha256=${ORIG_CRIT:-ausente}"; ' '' "$J" 'FALHA validade a:'
roda validade-sem-cabecalho janela-r3ab.sh 'echo "${CAB_VALIDADE:-R3AB-VALIDADE v1}"; ' '' "$J" 'FALHA validade a:'
roda validade-sem-marcador-final janela-r3ab.sh 'echo "FIM-VALIDADE"; }' 'true; }' "$J" 'FALHA validade a:'
roda validade-releitura-sem-guarda-de-arquivo-regular janela-r3ab.sh '&& [ -f "${VALIDADE:-$SAIDA/validade-r3ab.txt}" ] && [ "$(tail' '&& [ "$(tail' "$J" 'FALHA validade: falta a guarda -f'   # sem a guarda, /dev/full no tail acumula memoria sem fim (rodado so sob teto de memoria; a deteccao e estatica)
roda origem-capturada-do-arquivo-errado janela-r3ab.sh 'ORIG_ANALYZER=$(sha256sum "$AQUI/analisa-r3ab.py" | cut -d'"'"' '"'"' -f1)' 'ORIG_ANALYZER=$(sha256sum "$CRITERIO" | cut -d'"'"' '"'"' -f1)' "$J" 'FALHA validade a:'
roda ambiente-herda-fusao janela-r3ab.sh '-u LASTRO_S3_FUSE ' '' "$J" 'FALHA janela-r3ab nao remove LASTRO_S3_FUSE'
roda ambiente-herda-atencao-encadeada janela-r3ab.sh '-u LASTRO_ATTN_CHAIN ' '' "$J" 'FALHA janela-r3ab nao remove LASTRO_ATTN_CHAIN'
roda ambiente-herda-saida-do-teste janela-r3ab.sh '-u LASTRO_R3_SAIDA ' '' "$J" 'FALHA janela-r3ab nao remove LASTRO_R3_SAIDA'
roda pedidos-esperados-35 janela-r3ab.sh 'NPED=34 ' 'NPED=35 ' "$J" 'FALHA janela falsa a'
roda integra-nome-do-teste janela-r3ab.sh 'TESTE_INTEGRA=gpu_r3_integra' 'TESTE_INTEGRA=gpu_r3_integra_antigo' "$J" 'FALHA janela falsa a'
roda lanca-sem-analisador lanca-r3ab.sh 'python3 -I "$AQUI/analisa-r3ab.py" --envelope-rc "$rc" --run-id "$EXEC_ID" "$DEST" > "$DEST/analise.txt" 2>&1; arc=$?' 'arc=0' "$J" 'FALHA lanca-r3ab: analisador'
roda lanca-rc-do-analisador-perdido lanca-r3ab.sh '[ -z "$ATENCAO" ] || echo "$ATENCAO" >> "$DEST/lanca-rc.txt"
exit $arc' '[ -z "$ATENCAO" ] || echo "$ATENCAO" >> "$DEST/lanca-rc.txt"
exit 0' "$J" 'FALHA lanca B divergente'
roda lanca-teto-do-envelope-maior lanca-r3ab.sh 'ENVELOPE_TETO=1060;' 'ENVELOPE_TETO=1500;' "$J" 'FALHA lanca-r3ab: teto do envelope'
roda compila-sem-testes-da-fusao compila-r3ab.sh 'exige "testes da chave LASTRO_S3_FUSE e guardas de fonte do caminho fundido" 7 7 "" --lib s3_fuse::tests
' '' "$J" 'FALHA compila-r3ab: etapas'
roda compila-contagem-da-fusao-errada compila-r3ab.sh 'caminho fundido" 7 7 ""' 'caminho fundido" 6 7 ""' "$J" 'FALHA compila-r3ab: etapas'
roda compila-sem-puros-do-r3ab compila-r3ab.sh 'exige "testes puros do r3_integra (roteiro, bracos, hash; 3 de GPU ignorados)" 16 13 "" --test r3_integra
' '' "$J" 'FALHA compila-r3ab: etapas'
roda compila-contagem-puros-r3ab-errada compila-r3ab.sh 'ignorados)" 16 13 ""' 'ignorados)" 16 12 ""' "$J" 'FALHA compila-r3ab: etapas'
roda compila-sem-testes-da-atencao-encadeada compila-r3ab.sh 'exige "testes da chave LASTRO_ATTN_CHAIN, contadores de finitude e guardas de fonte da atencao encadeada" 10 10 "" --lib attn_chain::tests
' '' "$J" 'FALHA compila-r3ab: etapas'
roda compila-contagem-da-atencao-encadeada-errada compila-r3ab.sh 'atencao encadeada" 10 10 ""' 'atencao encadeada" 9 10 ""' "$J" 'FALHA compila-r3ab: etapas'
roda compila-sem-cubin-da-contagem compila-r3ab.sh 'exige "o kernel de contagem de nao finitos ate o cubin sm_120 (IR com as comparacoes, os selects e a reducao)" 1 1 "cubin ok: 3 " --test r3ab_count_kernel -- --nocapture
' '' "$J" 'FALHA compila-r3ab: estrutura'
roda compila-sem-binario-unico-do-encadeia-gpu compila-r3ab.sh 'for alvo in r3_integra encadeia_gpu; do' 'for alvo in r3_integra; do' "$J" 'FALHA compila-r3ab: estrutura'
roda rust-chain-chave-padrao-on ../../rust/moe-rt/src/attn_chain.rs '        None => Ok(AttnChainKey::Off),' '        None => Ok(AttnChainKey::On),' "$RA" 'attn_chain::tests::the_key_accepts_only_off_and_on_and_the_default_is_off ... FAILED'
roda rust-chain-chave-aceita-maiuscula ../../rust/moe-rt/src/attn_chain.rs '        "on" => Ok(AttnChainKey::On),' '        "on" | "ON" => Ok(AttnChainKey::On),' "$RA" 'attn_chain::tests::the_key_accepts_only_off_and_on_and_the_default_is_off ... FAILED'
roda rust-chain-chave-invalida-aceita ../../rust/moe-rt/src/attn_chain.rs '        other => Err(format!("LASTRO_ATTN_CHAIN invalid '"'"'{other}'"'"' (use off or on)")),' '        _ => Ok(AttnChainKey::Off),' "$RA" 'attn_chain::tests::the_key_accepts_only_off_and_on_and_the_default_is_off ... FAILED'
roda rust-chain-on-sem-encadeia-aceito ../../rust/moe-rt/src/attn_chain.rs '            if lanc != Lanc::Async {' '            if false {' "$RA" 'attn_chain::tests::decide_takes_the_chain_only_in_an_attention_layer_with_on_and_on_without_the_chained_launch_is_an_error ... FAILED'
roda rust-chain-decide-em-gdn ../../rust/moe-rt/src/attn_chain.rs '        (_, false) | (AttnChainKey::Off, true) => Ok(false),
        (AttnChainKey::On, true) => {' '        (AttnChainKey::Off, _) => Ok(false),
        (AttnChainKey::On, _) => {' "$RA" 'attn_chain::tests::decide_takes_the_chain_only_in_an_attention_layer_with_on_and_on_without_the_chained_launch_is_an_error ... FAILED'
roda rust-chain-contador-reset-errado ../../rust/moe-rt/src/attn_chain.rs '    CALLS.store(0, Ordering::SeqCst);' '    CALLS.store(1, Ordering::SeqCst);' "$RA" 'attn_chain::tests::the_counter_counts_and_resets_and_set_key_is_followed ... FAILED'
roda rust-chain-contagem-dupla ../../rust/moe-rt/src/attn_chain.rs '    CALLS.fetch_add(1, Ordering::SeqCst);' '    CALLS.fetch_add(2, Ordering::SeqCst);' "$RA" 'attn_chain::tests::the_counter_counts_and_resets_and_set_key_is_followed ... FAILED'
roda rust-chain-set-key-ignorada ../../rust/moe-rt/src/attn_chain.rs '    STATE.store(encode(k), Ordering::SeqCst);' '    let _ = encode(k);' "$RA" 'attn_chain::tests::the_counter_counts_and_resets_and_set_key_is_followed ... FAILED'
roda rust-chain-contadores-ignoram-um ../../rust/moe-rt/src/attn_chain.rs '        if c == 0.0 {
            continue;' '        if c == 0.0 || i == 3 {
            continue;' "$RA" 'attn_chain::tests::check_counts_reports_the_first_slot_in_the_host_order_with_the_label_of_off ... FAILED'
roda rust-chain-contador-invalido-aceito ../../rust/moe-rt/src/attn_chain.rs '        if !(c.is_finite() && c >= 1.0 && c.fract() == 0.0) {' '        if !c.is_finite() {' "$RA" 'attn_chain::tests::check_counts_reports_the_first_slot_in_the_host_order_with_the_label_of_off ... FAILED'
roda rust-chain-espelho-sem-inf ../../rust/moe-rt/src/attn_chain.rs '!(v < f32::INFINITY && f32::NEG_INFINITY < v)' 'v.is_nan()' "$RA" 'attn_chain::tests::the_cpu_mirror_counts_nan_and_both_infinities_and_nothing_else ... FAILED'
roda rust-chain-bloco-acima-de-1024 ../../rust/moe-rt/src/attn_chain.rs '    let bk = (1usize << n.trailing_zeros().min(10)).min(1024);' '    let bk = 1usize << n.trailing_zeros().min(11);' "$RA" 'attn_chain::tests::count_block_covers_the_groot_vectors_exactly_and_refuses_what_it_cannot_count ... FAILED'
roda rust-chain-bloco-sem-limite ../../rust/moe-rt/src/attn_chain.rs '    if n == 0 || n > (1 << 24) {' '    if n == 0 {' "$RA" 'attn_chain::tests::count_block_covers_the_groot_vectors_exactly_and_refuses_what_it_cannot_count ... FAILED'
roda rust-chain-injecao-fora-do-intervalo ../../rust/moe-rt/src/attn_chain.rs 'slot.filter(|&i| i < COUNTER_LABELS.len())' 'slot' "$RA" 'attn_chain::tests::the_injection_is_taken_once_and_out_of_range_slots_are_ignored ... FAILED'
roda rust-chain-esperas-on ../../rust/moe-rt/src/attn_chain.rs 'pub const WAITS_ON_ATTN: u64 = crate::encadeia::ESPERAS_ON_GDN;' 'pub const WAITS_ON_ATTN: u64 = crate::encadeia::ESPERAS_ON_GDN + 1;' "$RA" 'attn_chain::tests::with_on_the_attention_layer_waits_as_much_as_a_gdn_layer ... FAILED'
roda rust-camada-proj-sincrona ../../rust/moe-rt/src/camada_gpu.rs '        gemv_q8_sel_l(s, Lanc::Async, addr(wk), kvd, e, &scr.xn, t_k)' '        gemv_q8_sel_l(s, Lanc::Sync, addr(wk), kvd, e, &scr.xn, t_k)' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-sem-contagem-de-v ../../rust/moe-rt/src/camada_gpu.rs '        crate::attn_chain::count_nonfinite(s, Lanc::Async, f_v, t_v).map_err(forma)?;
' '' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-contagem-ap-antes-da-copia ../../rust/moe-rt/src/camada_gpu.rs '            ra.copy_att_porta(s, t_ap).map_err(|er| ErroCamadaGpu::Atn(er.to_string()))?;
            if inject == Some(3) {' '            crate::attn_chain::count_nonfinite(s, Lanc::Async, f_ap, t_ap).map_err(forma)?;
            ra.copy_att_porta(s, t_ap).map_err(|er| ErroCamadaGpu::Atn(er.to_string()))?;
            if inject == Some(3) {' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-descida-sem-contador ../../rust/moe-rt/src/camada_gpu.rs '(&scr.sa, e), (&*f_q, 1), (&*f_k, 1), (&*f_v, 1), (&*f_ap, 1)])' '(&scr.sa, e), (&*f_q, 1), (&*f_k, 1), (&*f_v, 1), (&*f_q, 1)])' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-sem-conferir-contadores ../../rust/moe-rt/src/camada_gpu.rs '    if let Err(m) = crate::attn_chain::check_counts(&counts) {' '    if let Err(m) = Ok::<(), String>(()) {' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-erro-sem-descarte ../../rust/moe-rt/src/camada_gpu.rs '        return Err(match atn.discard_last_position(s) {' '        return Err(match Ok::<(), String>(()) {' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-conta-antes-de-conferir ../../rust/moe-rt/src/camada_gpu.rs '    if let Err(m) = crate::attn_chain::check_counts(&counts) {' '    crate::attn_chain::count_call();
    if let Err(m) = crate::attn_chain::check_counts(&counts) {' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-resto-sem-descarte ../../rust/moe-rt/src/camada_gpu.rs '            return Err(match atn.discard_last_position(s) {
                Ok(()) => er,' '            return Err(match Ok::<(), String>(()) {
                Ok(()) => er,' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-contadores-sem-descarte ../../rust/moe-rt/src/camada_gpu.rs '        return Err(match atn.discard_last_position(s) {
            Ok(()) => forma(m),' '        return Err(match Ok::<(), String>(()) {
            Ok(()) => forma(m),' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-atn-fila-sem-descarte ../../rust/moe-rt/src/atn_gpu.rs 'return Err(match self.discard_last_position(s) {' 'return Err(match Ok::<(), ErroAtnGpu>(()) {' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-atn-reset-reabilita-suja ../../rust/moe-rt/src/atn_gpu.rs 'self.inutil = self.dirty_row.is_some();' 'self.inutil = false;' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-atn-descarte-sem-marcar-suja ../../rust/moe-rt/src/atn_gpu.rs '                self.dirty_row = Some(p);
' '' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-camada-reset-ignora-suja ../../rust/moe-rt/src/camada_gpu.rs '                if atn.has_dirty_row() {' '                if false {' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda analisador-comprovante-sem-bytes analisa-r3ab.py 'if validity.get("preflight_sha256") != voucher.get("_bytes_sha256"):' 'if False:' "$A" 'AssertionError: preflight_sha256'
roda rust-camada-chave-lida-de-novo ../../rust/moe-rt/src/camada_gpu.rs 'let chain = crate::attn_chain::decide_step(!self.eh_gdn(), lanc).map_err(forma)?;' 'let chain = crate::attn_chain::decide_step(!self.eh_gdn(), lanc).map_err(forma)? && crate::attn_chain::key().map_err(forma)? == crate::attn_chain::AttnChainKey::On;' "$RA" 'attn_chain::tests::the_environment_variable_is_read_once_here_and_the_layer_decides_once_per_step ... FAILED'
roda rust-atn-descarte-sem-sincronizar ../../rust/moe-rt/src/atn_gpu.rs '                .and_then(|_| s.synchronize())
' '' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-atn-passo-encadeado-sem-conferir-lens ../../rust/moe-rt/src/atn_gpu.rs '        if lens != [(self.pos + 1) as i32] {' '        if false {' "$RA" 'attn_chain::tests::the_chained_mixer_queues_everything_waits_once_and_checks_the_counters_after_the_descent ... FAILED'
roda rust-cubin-contagem-sem-select ../../rust/moe-rt/src/attn_chain.rs '            let bad: Tile<f32, { [1, BK] }> = select(above, bad_high, one);
            acc = acc + bad;' '            acc = acc + bad_high;' "$RC" 'the IR should have the'
roda rust-cubin-contagem-sem-reducao ../../rust/moe-rt/src/attn_chain.rs '        out.store(r);' '        out.store(acc);' "$RC" 'src/attn_chain.rs'
roda rust-harness-sem-ref ../../rust/moe-rt/tests/r3_integra.rs '        v.push(Request { case, arm: Arm::Ref, discarded: true });
' '' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda rust-harness-ref-medido ../../rust/moe-rt/tests/r3_integra.rs '        v.push(Request { case, arm: Arm::Ref, discarded: true });' '        v.push(Request { case, arm: Arm::Ref, discarded: false });' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda rust-harness-bloco-nao-palindromico ../../rust/moe-rt/tests/r3_integra.rs 'for arm in [Arm::A, Arm::B, Arm::B, Arm::A] {' 'for arm in [Arm::A, Arm::B, Arm::A, Arm::B] {' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda rust-harness-aquecimento-1 ../../rust/moe-rt/tests/r3_integra.rs 'const WARMUP_PER_ARM: usize = 2;' 'const WARMUP_PER_ARM: usize = 1;' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda rust-harness-blocos-2 ../../rust/moe-rt/tests/r3_integra.rs 'const BLOCKS: usize = 3;' 'const BLOCKS: usize = 2;' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda rust-harness-passos-63 ../../rust/moe-rt/tests/r3_integra.rs 'const STEPS: usize = 64;' 'const STEPS: usize = 63;' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda rust-harness-prompts-sem-p4 ../../rust/moe-rt/tests/r3_integra.rs 'const CASES: [&str; 2] = ["p2", "p4"];' 'const CASES: [&str; 2] = ["p2", "p2"];' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda rust-harness-braco-b-sem-atencao-encadeada ../../rust/moe-rt/tests/r3_integra.rs '        if self == Arm::B {
            AttnChainKey::On' '        if self == Arm::A {
            AttnChainKey::On' "$RI" 'the_arms_only_change_the_chain_and_the_attention_keys ... FAILED'
roda rust-harness-braco-ref-encadeado ../../rust/moe-rt/tests/r3_integra.rs '        if self == Arm::Ref {
            ChaveEncadeia::Ref' '        if false {
            ChaveEncadeia::Ref' "$RI" 'the_arms_only_change_the_chain_and_the_attention_keys ... FAILED'
roda rust-harness-hash-sem-ids ../../rust/moe-rt/tests/r3_integra.rs '        h ^= u64::from(*i);' '        h ^= 0;' "$RI" 'the_output_hash_changes_with_one_bit_in_any_step_with_the_step_order_and_with_the_ids ... FAILED'
roda rust-harness-hash-sem-ordem ../../rust/moe-rt/tests/r3_integra.rs '        h ^= hash_f32(v);
        h = h.wrapping_mul(0x100000001b3);' '        h ^= hash_f32(v);' "$RI" 'the_output_hash_changes_with_one_bit_in_any_step_with_the_step_order_and_with_the_ids ... FAILED'
roda rust-harness-chave-nao-fixada ../../rust/moe-rt/tests/r3_integra.rs '        attn_chain::set_key(req.arm.attn());
' '' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-fusao-nao-fixada-em-off ../../rust/moe-rt/tests/r3_integra.rs '        s3_fuse::set_key(S3FuseKey::Off);
' '        // moved below
' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-contador-nao-zerado ../../rust/moe-rt/tests/r3_integra.rs '        attn_chain::reset_calls();
' '        let _ = 0;
' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-contador-lido-antes ../../rust/moe-rt/tests/r3_integra.rs '        let r3_calls = attn_chain::calls();
' '        let r3_calls = 0;
' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-hash-nao-comparado ../../rust/moe-rt/tests/r3_integra.rs '        } else if references.get(case) != Some(&hash) {' '        } else if false {' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-ref-nao-guardada ../../rust/moe-rt/tests/r3_integra.rs '            references.insert(case, hash);
' '' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-perfil-seg-ligado ../../rust/moe-rt/tests/r3_integra.rs '        perfil_seg::define_chave(ChavePerfilSeg::Desligado);
' '        perfil_seg::define_chave(ChavePerfilSeg::Ligado);
' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-eventos-ligados ../../rust/moe-rt/tests/r3_integra.rs '        event_profile::set_key(EventProfileKey::Off);
' '        event_profile::set_key(EventProfileKey::On);
' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-tempo-total ../../rust/moe-rt/tests/r3_integra.rs '        times_ms.push(t.elapsed().as_secs_f64() * 1000.0);' '        times_ms.push(1.0);' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-media-no-lugar-da-mediana ../../rust/moe-rt/tests/r3_integra.rs '        let med = mediana(&times_ms).unwrap_or(f64::NAN);' '        let med = times_ms.iter().sum::<f64>() / times_ms.len() as f64;' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-ambiente-fusao-herdado-aceito ../../rust/moe-rt/tests/r3_integra.rs '"LASTRO_ENCADEIA", "LASTRO_PERFIL_SEG", "LASTRO_EVENT_PROFILE", "LASTRO_EVENT_PROFILE_STRIDE", "LASTRO_S3_FUSE", "LASTRO_ATTN_CHAIN"]' '"LASTRO_ENCADEIA", "LASTRO_PERFIL_SEG", "LASTRO_EVENT_PROFILE", "LASTRO_EVENT_PROFILE_STRIDE", "LASTRO_S3_FUSE"]' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-linha-da-tabela-sem-camadas ../../rust/moe-rt/tests/r3_integra.rs '{hash:016x}\t{r3_calls}\n", req.discarded as u8));' '{hash:016x}\t0\n", req.discarded as u8));' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda analisador-sem-veredito-valido analisa-r3ab.py 'if validity.get("veredito") != "VALIDO":' 'if False:' "$A" 'assert dec(build(b_ms=gain_case(3)), v)\[0\] == ("STOP" if k == "seguranca" else "SEM PROVA"'
roda analisador-sem-hash-do-integra analisa-r3ab.py 'for k in ("bin_integra_sha256", "bin_encadeia_sha256"):' 'for k in ("bin_encadeia_sha256",):' "$A" 'assert dec(build(b_ms=gain_case(3)), v)\[0\] == ("STOP" if k == "seguranca" else "SEM PROVA"'
roda analisador-sem-hash-do-encadeia analisa-r3ab.py 'for k in ("bin_integra_sha256", "bin_encadeia_sha256"):' 'for k in ("bin_integra_sha256",):' "$A" 'assert dec(build(b_ms=gain_case(3)), v)\[0\] == ("STOP" if k == "seguranca" else "SEM PROVA"'
roda analisador-hash-da-validade-nao-compara analisa-r3ab.py 'if validity.get(k) != want:' 'if False:' "$A" 'assert dec(build(b_ms=gain_case(3)), v)\[0\] == ("STOP" if k == "seguranca" else "SEM PROVA"'
roda analisador-voucher-sem-formato-sha analisa-r3ab.py 'if len(want) != 64 or any(ch not in "0123456789abcdef" for ch in want):' 'if False:' "$A" 'assert r\[0\] == "SEM PROVA" and "not a sha256" in r\[1\], (k, bad_voucher, r)'
roda analisador-voucher-sem-criterio analisa-r3ab.py 'if voucher.get("criterio_sha256") != crit_sha:' 'if False:' "$A" 'assert dec(ok_rows, None, {\*\*good_voucher, "criterio_sha256": "X"})\[0\] == "SEM PROVA"'
roda rust-harness-sem-julgar-a-vram ../../rust/moe-rt/tests/r3_integra.rs 'println!("VRAM-VIOLACAO: {v}");' 'println!("VRAM: {v}");' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-pretest-sem-conferir-camadas ../../rust/moe-rt/tests/r3_integra.rs 'if pretest && req.arm == Arm::B && r3_calls != CHAIN_LAYERS_PER_STEP * steps as u64 {' 'if false && req.arm == Arm::B && r3_calls != CHAIN_LAYERS_PER_STEP * steps as u64 {' "$RI" 'the_run_sets_the_keys_per_request_counts_the_chained_layers_around_the_decode_and_compares_every_hash ... FAILED'
roda rust-harness-pretest-passos ../../rust/moe-rt/tests/r3_integra.rs 'const PRETEST_STEPS: usize = 8;' 'const PRETEST_STEPS: usize = 9;' "$RI" 'the_script_is_two_prompts_of_seventeen_requests_ref_first_then_a_a_b_b_then_three_palindromic_blocks ... FAILED'
roda janela-gguf-identidade-so-o-caminho janela-r3ab.sh "st=\$(stat -c '%d %i %s %.9Y %.9Z' \"\$real\" 2>/dev/null) || return 1" 'st=x' "$J" 'FALHA marcador_texto'
roda janela-gguf-sem-mtime-e-ctime janela-r3ab.sh "stat -c '%d %i %s %.9Y %.9Z'" "stat -c '%d %i %s'" "$J" 'FALHA marcador_texto'
roda janela-marcador-sem-caminho-canonico janela-r3ab.sh 'real=$(realpath "$1" 2>/dev/null) && [ -f "$real" ] || return 1' 'real=$1; [ -f "$real" ] || return 1' "$J" 'FALHA marcador_texto'
roda janela-nao-confere-o-gguf-do-marcador janela-r3ab.sh '[ "$(printf '"'"'%s\n'"'"' "$MARCADOR_ATUAL" | grep '"'"'^gguf_'"'"')" = "$(printf '"'"'%s\n'"'"' "$MARCADOR_PREFLIGHT" | grep '"'"'^gguf_'"'"')" ]' 'true' "$J" 'FALHA janela gguf'
roda janela-etapa-sem-setsid janela-r3ab.sh 'exec setsid bash -c' 'exec bash -c' "$J" 'FALHA grupo da etapa'
roda janela-etapa-sem-confirmar-o-grupo janela-r3ab.sh '  if [ -n "$g" ]; then
    if ! mata_grupo "$g"; then registra "ATENCAO: processo do grupo da etapa' '  if false; then
    if ! mata_grupo "$g"; then registra "ATENCAO: processo do grupo da etapa' "$J" 'FALHA espera_lastro sem vigia'
roda janela-grupo-sem-kill janela-r3ab.sh '[ -z "$GRUPO_LISTA" ] || kill -KILL -- "-$g" 2>/dev/null' 'true' "$J" 'FALHA espera_lastro sem vigia'
roda janela-vigia-erro-de-enumeracao-vira-vazio janela-r3ab.sh 'echo "ENUMERACAO-FALHOU-pgrep-rc$rc"; return 0;' 'return 0;' "$J" 'FALHA vigia com pgrep rc 2'
roda janela-pai-erro-de-enumeracao-vira-vazio janela-r3ab.sh 'if [ "$rc" -ge 2 ]; then registra "FALHA DE INFRAESTRUTURA: nao consegui enumerar o grupo' 'if false; then registra "FALHA DE INFRAESTRUTURA: nao consegui enumerar o grupo' "$J" 'FALHA espera_lastro com pgrep rc 2'
roda janela-mata-grupo-ignora-erro-de-enumeracao janela-r3ab.sh '  grupo_ler "$g" || return 1
  [ -n "$GRUPO_LISTA" ] || return 0' '  grupo_ler "$g"
  [ -n "$GRUPO_LISTA" ] || return 0' "$J" 'FALHA espera_lastro com pgrep rc 2'
roda janela-seguranca-com-8-testes janela-r3ab.sh 'N_SEG=9; TETO_SEG=300' 'N_SEG=8; TETO_SEG=300' "$J" 'FALHA janela-r3ab: N_SEG'
roda janela-pretest-sempre-ligado janela-r3ab.sh 'LASTRO_R3_PRETEST="${PRETEST_FLAG:-0}"' 'LASTRO_R3_PRETEST=1' "$J" 'FALHA janela falsa'
roda janela-pretest-sem-camadas janela-r3ab.sh '$8 != cam' '$8 < 0' "$J" 'FALHA pretest_ok'
roda janela-pretest-sem-hash janela-r3ab.sh ' || $8 != cam || $7 != h)' ' || $8 != cam)' "$J" 'FALHA pretest_ok'
roda janela-pretest-grava-a-validade-da-janela janela-r3ab.sh 'VALIDADE="$SAIDA/validade-pretest-r3ab.txt"; CAB_VALIDADE="R3AB-PRETEST v1"' 'VALIDADE="$SAIDA/validade-r3ab.txt"; CAB_VALIDADE="R3AB-VALIDADE v1"' "$J" 'FALHA janela falsa pretest'
roda janela-pretest-sem-conferir-a-tabela janela-r3ab.sh 'if [ "$v" = VALIDO ] && [ "$MODO" = pretest ] && ! pretest_ok "$pref"; then' 'if false; then' "$J" 'FALHA janela falsa pretest'
roda lanca-pretest-teto-da-janela lanca-r3ab.sh 'ENVELOPE_TETO=660; TETO_JANELA=600' 'ENVELOPE_TETO=1060; TETO_JANELA=' "$J" 'FALHA lanca pretest'
roda compila-encadeia-gpu-20 compila-r3ab.sh '"testes puros do encadeia_gpu" 21 10' '"testes puros do encadeia_gpu" 20 10' "$J" 'FALHA compila-r3ab'
roda janela-etapa-sem-vigia janela-r3ab.sh 'if ! kill -0 "$rot" 2>/dev/null; then limpa || infra "o roteiro morreu; o comando ainda rodava"; exit 143; fi' 'if false; then limpa || infra "o roteiro morreu; o comando ainda rodava"; exit 143; fi' "$J" 'FALHA KILL direto no grupo do roteiro'
roda janela-vigia-sem-trap-de-term janela-r3ab.sh 'limpa() { local i p; trap : TERM;' 'limpa() { local i p;' "$J" 'FALHA KILL direto no grupo do roteiro com descendente que IGNORA TERM'
roda janela-vigia-sai-sem-esperar-o-grupo janela-r3ab.sh 'if [ -n "$(membros)" ]; then limpa || infra "rc do comando $r (nao confirmado: o grupo nao esvaziou)"; fi' 'true' "$J" 'FALHA vigia da etapa so sai com o grupo vazio'
roda janela-vigia-perde-o-rc-do-comando janela-r3ab.sh 'wait "$c"; r=$?' 'wait "$c"; r=0' "$J" 'FALHA vigia da etapa so sai com o grupo vazio'
roda janela-sonda-consulta-sem-kill janela-r3ab.sh ' -k 2 "$q" nvidia-smi' ' "$q" nvidia-smi' "$J" 'FALHA sondador com consulta travada'
roda janela-sonda-consulta-sem-saldo-do-teto janela-r3ab.sh 'q=$((fim - SECONDS)); [ "$q" -le 10 ] || q=10;' 'q=10;' "$J" 'FALHA sondador com consulta travada'
roda analisador-envelope-rc-ignorado analisa-r3ab.py '    if envelope_rc in (None, 0):' '    if True:' "$A" 'assert r\[0\] == 3 and "internal analyzer error: ZeroDivisionError" in r\[1\] and r\[1\]\.count("'
roda analisador-envelope-3-relay-removido analisa-r3ab.py '    if envelope_rc == 3 and validity is not None and validity.get("rc") == "3" and run_id is not None' '    if False and run_id is not None' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and "STOPS" not in r\[1\], r'
roda analisador-relay-sem-id-na-validade analisa-r3ab.py ' and validity.get("execucao") == run_id' '' "$A" 'assert r\[0\] == 4 and "envelope rc 3 unexpected" in r\[1\], r'
roda analisador-relay-sem-id-recebido analisa-r3ab.py ' and run_id is not None' '' "$A" 'assert r\[0\] == 4 and "envelope rc 3 unexpected" in r\[1\], r'
roda analisador-atencao-sem-olhar-o-rc-da-validade analisa-r3ab.py ' if validity is not None and validity.get("rc") == "0" else None' ' if True else None' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and "ATENCAO" not in r\[1\] and "restaurac'
roda analisador-atencao-nao-vai-com-sem-prova analisa-r3ab.py '        if attention:   # review 316: the restore alert also goes' '        if False:   # review 316: the restore alert also goes' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and "noise" in r\[1\] and r\[1\]\.count(att(e'
roda analisador-atencao-nao-vai-com-erro-interno analisa-r3ab.py '    except Exception as e:   # fail closed: nothing unexpected becomes a decision
        if attention:' '    except Exception as e:   # fail closed: nothing unexpected becomes a decision
        if False:' "$A" 'assert r\[0\] == 3 and "internal analyzer error: ZeroDivisionError" in r\[1\] and r\[1\]\.count("'
roda analisador-voucher-indecodificavel-vira-erro-interno analisa-r3ab.py '    except UnicodeDecodeError as e:   # review 316: a voucher that is PRESENT' '    except KeyError as e:   # review 316: a voucher that is PRESENT' "$A" 'assert r\[0\] == 4 and "envelope rc 255 unexpected" in r\[1\] and "DECISAO" not in r\[1\], r'
roda analisador-validade-indecodificavel-nao-para analisa-r3ab.py 'except (OSError, UnicodeDecodeError) as e:   # review 316: an undecodable validity' 'except OSError as e:   # review 316: an undecodable validity' "$A" 'assert r\[0\] == 4 and "validity missing or incomplete" in r\[1\] and "DECISAO" not in r\[1\], r'
roda lanca-sem-run-id-no-analisador lanca-r3ab.sh ' --run-id "$EXEC_ID"' '' "$J" 'FALHA lanca envelope rc 3 relay'
roda lanca-id-nao-passado-a-janela lanca-r3ab.sh ' R3AB_EXECUCAO=$EXEC_ID' '' "$J" 'FALHA lanca envelope rc 3 relay'
roda janela-validade-sem-id-da-execucao janela-r3ab.sh 'echo "execucao=${R3AB_EXECUCAO:-ausente}"; ' '' "$J" 'FALHA janela id da execucao'
roda janela-id-da-execucao-nao-validado janela-r3ab.sh '[[ "$R3AB_EXECUCAO" =~ ^[0-9]{8}-[0-9]{6}-[0-9a-f]{16}$ ]] || ' '' "$J" 'FALHA janela id da execucao'
roda analisador-voucher-ausente-vira-sem-prova analisa-r3ab.py 'raise StopUnit(f"preflight voucher missing' 'raise NoProof(f"preflight voucher missing' "$A" 'assert r\[0\] == 4 and "preflight voucher missing" in r\[1\]'
roda analisador-validade-marcador-duplicado analisa-r3ab.py ' or text.count("FIM-VALIDADE") != 1' '' "$A" 'assert r\[0\] == 4 and "validity missing or incomplete" in r\[1\]'
roda analisador-validade-marcador-nao-e-o-ultimo analisa-r3ab.py 'text[-1] != "FIM-VALIDADE" or ' '' "$A" 'assert r\[0\] == 4 and "validity missing or incomplete" in r\[1\]'
roda lanca-sem-envelope-rc lanca-r3ab.sh '--envelope-rc "$rc" ' '' "$J" 'FALHA lanca ganho 3% envelope rc'
roda analisador-envelope-6-na-lista-de-sem-prova analisa-r3ab.py '    if envelope_rc in (5, 6):   # review 316' '    if envelope_rc in (5, 6):
        raise NoProof("the envelope ended with rc")
    if envelope_rc in (5, 6):   # review 316' "$A" 'assert r\[0\] == 3 and "internal analyzer error: ZeroDivisionError" in r\[1\] and r\[1\]\.count("'
roda analisador-envelope-255-como-5-6 analisa-r3ab.py 'if envelope_rc in (5, 6):' 'if envelope_rc in (5, 6, 255):' "$A" 'assert r\[0\] == 4 and "envelope rc 255 unexpected" in r\[1\] and "DECISAO" not in r\[1\], r'
roda analisador-atencao-nao-impressa analisa-r3ab.py '    if attention:
        print(attention)
' '' "$A" 'assert r\[0\] == 0 and f"ATENCAO: envelope rc {erc} (restauracao do servico), decisao mantid'
roda analisador-envelope-desconhecido-vira-sem-prova analisa-r3ab.py 'raise StopUnit(f"envelope rc {envelope_rc} unexpected' 'raise NoProof(f"envelope rc {envelope_rc} unexpected' "$A" 'assert r\[0\] == 4 and "envelope rc 255 unexpected" in r\[1\] and "DECISAO" not in r\[1\], r'
roda analisador-envelope-sem-prova-vira-parada analisa-r3ab.py 'raise NoProof(f"the envelope ended with rc' 'raise StopUnit(f"the envelope ended with rc' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and f"the envelope ended with rc {erc}" '
roda analisador-tabela-antes-do-voucher analisa-r3ab.py '        voucher_err = None
        voucher = None
' '        rows = read_table(table)
        voucher_err = None
        voucher = None
' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and r\[1\]\.count(att(6)) == 1, r'
roda analisador-envelope-antes-do-voucher analisa-r3ab.py '        voucher_err = None
        voucher = None
' '        attention = envelope_class(envelope_rc)
        voucher_err = None
        voucher = None
' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and "STOPS" not in r\[1\], r'
roda analisador-tabela-antes-do-envelope analisa-r3ab.py '        attention = envelope_class(envelope_rc, validity, run_id)
        rows, table_sha = read_table(table)
' '        rows, table_sha = read_table(table)
        attention = envelope_class(envelope_rc, validity, run_id)
' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and r\[1\]\.count(att(6)) == 1, r'
roda analisador-voucher-malformado-antes-do-envelope analisa-r3ab.py '            voucher_err = e
' '            raise
' "$A" 'assert r\[0\] == 3 and "DECISAO: SEM PROVA" in r\[1\] and r\[1\]\.count(att(5)) == 1, r'
roda analisador-voucher-marcador-nao-precisa-ser-o-ultimo analisa-r3ab.py ' or text[-1] != "FIM-PREFLIGHT"' '' "$A" 'the voucher parse accepted a malformed shape'
roda analisador-voucher-marcador-repetido analisa-r3ab.py ' or text.count("FIM-PREFLIGHT") != 1' '' "$A" 'the voucher parse accepted a malformed shape'
roda analisador-voucher-varias-quebras-finais analisa-r3ab.py '    if text and text[-1] == "":   # ONE final line break only' '    while text and text[-1] == "":   # ONE final line break only' "$A" 'the voucher parse accepted a malformed shape'
roda analisador-validade-varias-quebras-finais analisa-r3ab.py '    if text and text[-1] == "":   # ONE final line break (and' '    while text and text[-1] == "":   # ONE final line break (and' "$A" 'assert r\[0\] == 4 and "validity missing or incomplete" in r\[1\], r'
roda analisador-fixture-confere-so-um-arquivo analisa-r3ab.py 'for n in names)' 'for n in names[:1])' "$A" 'write_fixture(d2, 3)'
roda analisador-fixture-sem-conferencia analisa-r3ab.py 'if any(os.path.lexists(os.path.join(directory, n)) for n in names):' 'if False:' "$A" 'write_fixture(d, 0)'
roda lanca-sem-atencao-no-rc-txt lanca-r3ab.sh '[ -z "$ATENCAO" ] || echo "$ATENCAO" >> "$DEST/lanca-rc.txt"
' '' "$J" 'FALHA lanca ganho 3% envelope rc'
roda lanca-nao-repete-a-atencao lanca-r3ab.sh '[ -z "$ATENCAO" ] || echo "$ATENCAO"
' '' "$J" 'FALHA lanca ganho 3% envelope rc'
roda janela-vigia-ignora-falha-da-limpeza-no-fim janela-r3ab.sh 'limpa || infra "rc do comando' 'limpa || true "rc do comando' "$J" 'FALHA vigia: falha da limpeza'
roda janela-vigia-ignora-falha-da-limpeza-na-morte-do-roteiro janela-r3ab.sh 'limpa || infra "o roteiro morreu' 'limpa || true "o roteiro morreu' "$J" 'FALHA vigia (roteiro morto)'
roda janela-vigia-infra-sem-pids janela-r3ab.sh '(pids: $(membros | tr "\n" " "))' '(pids: )' "$J" 'FALHA vigia'
roda janela-vigia-infra-com-rc-zero janela-r3ab.sh 'exit 98; }' 'exit 0; }' "$J" 'FALHA vigia: falha da limpeza'
roda janela-gancho-de-teste-sempre-ativo janela-r3ab.sh '[ "${LASTRO_R3AB_TESTE:-}" != 1 ] || [ -n "${R3AB_ROTEIRO_REAL:-}" ] || kl=${LASTRO_VIGIA_KILL:-kill}' 'kl=${LASTRO_VIGIA_KILL:-kill}' "$J" 'FALHA gancho do vigia ativo'
roda lanca-gancho-nao-recusado lanca-r3ab.sh '[ "$MODO" = dry ] || [ -z "${LASTRO_R3AB_TESTE+x}${LASTRO_VIGIA_KILL+x}" ] || {' '[ "$MODO" = dry ] || true || {' "$J" 'FALHA lancador real com'
roda lanca-gancho-recusa-so-uma-variavel lanca-r3ab.sh '${LASTRO_R3AB_TESTE+x}${LASTRO_VIGIA_KILL+x}' '${LASTRO_VIGIA_KILL+x}' "$J" 'FALHA lancador real com'
roda lanca-gancho-no-env-local-nao-recusado lanca-r3ab.sh '[ "$MODO" = dry ] || [ -z "${LASTRO_R3AB_TESTE+x}${LASTRO_VIGIA_KILL+x}" ] || { echo "RECUSADO: o arquivo local' '[ "$MODO" = dry ] || true || { echo "RECUSADO: o arquivo local' "$J" 'FALHA lancador gancho no env local'
roda lanca-gancho-no-env-local-so-uma-variavel lanca-r3ab.sh '[ -z "${LASTRO_R3AB_TESTE+x}${LASTRO_VIGIA_KILL+x}" ] || { echo "RECUSADO: o arquivo local' '[ -z "${LASTRO_VIGIA_KILL+x}" ] || { echo "RECUSADO: o arquivo local' "$J" 'FALHA lancador gancho no env local'
roda lanca-gancho-no-env-local-recusado-no-dry-run lanca-r3ab.sh '[ "$MODO" = dry ] || [ -z "${LASTRO_R3AB_TESTE+x}${LASTRO_VIGIA_KILL+x}" ] || { echo "RECUSADO: o arquivo local' '[ -z "${LASTRO_R3AB_TESTE+x}${LASTRO_VIGIA_KILL+x}" ] || { echo "RECUSADO: o arquivo local' "$J" 'FALHA --dry-run recusado pela guarda do env local'
roda lanca-gancho-recusa-tambem-no-dry-run lanca-r3ab.sh '[ "$MODO" = dry ] || [ -z "${LASTRO_R3AB_TESTE+x}' '[ -z "${LASTRO_R3AB_TESTE+x}' "$J" 'FALHA --dry-run do lancador recusado'
roda janela-recusa-orfa-removida janela-r3ab.sh '[ -z "${LASTRO_VIGIA_KILL+x}" ] || {' 'true || {' "$J" 'FALHA janela real com'
roda janela-recusa-nao-distingue-a-flag janela-r3ab.sh 'if [ "${LASTRO_R3AB_TESTE:-}" != 1 ]; then echo "RECUSADO: LASTRO_VIGIA_KILL definida' 'if true; then echo "RECUSADO: LASTRO_VIGIA_KILL definida' "$J" 'FALHA janela real com'
roda janela-gancho-vale-no-roteiro-real janela-r3ab.sh ' || [ -n "${R3AB_ROTEIRO_REAL:-}" ]' '' "$J" 'FALHA gancho do vigia valeu no roteiro real'
roda janela-roteiro-real-nao-marcado janela-r3ab.sh 'R3AB_ROTEIRO_REAL=1   #' ': #' "$J" 'FALHA janela: o roteiro real nao marca'
roda mutantes-sem-recusa-do-teto mutantes-r3ab.sh '; nenhum worker foi iniciado (use R3AB_MUT_MEMMAX=0 so de proposito)"; exit 2' '; nenhum worker foi iniciado (use R3AB_MUT_MEMMAX=0 so de proposito)"' "$J" 'FALHA mutantes com systemd-run que falha'
roda mutantes-controle-de-memoria-sem-teto-roda mutantes-r3ab.sh '&& [ "$CAP_MEM" = 0 ]; then echo "RECUSADO: o controle de memoria' '&& false; then echo "RECUSADO: o controle de memoria' "$J" 'FALHA mutantes MEMMAX=0 + controle memoria'
roda mutantes-classificador-sem-137 mutantes-r3ab.sh '[ "$crc" = 124 ] || [ "$crc" = 137 ] || [ "$crc" = 143 ]' '[ "$crc" = 124 ] || [ "$crc" = 143 ]' "$J" 'FALHA mutantes controle memoria rc 137'
roda mutantes-aloc-nao-e-o-ultimo mutantes-r3ab.sh 'print(len(x))"}'"'"' '"'"'assert (T95' 'print(len(x))"}; exit 1'"'"' '"'"'assert (T95' "$J" 'FALHA mutantes controle memoria: a alocacao nao e o ultimo comando'   # o texto antigo e escrito com aspas partidas para NAO casar a propria linha do mutante (a primeira ocorrencia no arquivo seria esta, e nao a do controle)
roda lanca-rc-do-envelope-no-lugar-do-analisador lanca-r3ab.sh '[ -z "$ATENCAO" ] || echo "$ATENCAO" >> "$DEST/lanca-rc.txt"
exit $arc' '[ -z "$ATENCAO" ] || echo "$ATENCAO" >> "$DEST/lanca-rc.txt"
[ $rc != 0 ] || rc=$arc; exit $rc' "$J" 'FALHA lanca envelope rc'
roda lanca-validade-completa-sempre-ok lanca-r3ab.sh '[ -f "$v" ] && [ "$(sed -n 1p "$v")" = "R3AB-VALIDADE v1" ] && [ "$(tail -n 1 "$v")" = "FIM-VALIDADE" ]' 'true' "$J" 'FALHA lanca validade ausente/truncada'
roda lanca-validade-sem-conferir-o-fim lanca-r3ab.sh ' && [ "$(tail -n 1 "$v")" = "FIM-VALIDADE" ]
}
seguranca_ok' '
}
seguranca_ok' "$J" 'FALHA lanca validade ausente/truncada'
roda analisador-validade-ausente-vira-sem-prova analisa-r3ab.py 'raise StopUnit(f"validity missing or incomplete (file unreadable' 'raise NoProof(f"validity missing or incomplete (file unreadable' "$A" 'assert buf\[0\] == 4 and buf\[1\].startswith("STOPS THE UNIT (report to exec): validity missing or incomplete")'
roda janela-sonda-sem-teto janela-r3ab.sh 'while kill -0 "$rot" 2>/dev/null && [ "$SECONDS" -lt "$fim" ]; do q=$((fim - SECONDS)); [ "$q" -le 10 ] || q=10; [ "$q" -ge 1 ] || break;' 'while kill -0 "$rot" 2>/dev/null; do q=10;' "$J" 'FALHA o sondador passou do seu teto'
roda janela-sonda-sem-saida-com-o-roteiro janela-r3ab.sh 'while kill -0 "$rot" 2>/dev/null && [ "$SECONDS" -lt "$fim" ]; do' 'while [ "$SECONDS" -lt "$fim" ]; do' "$J" 'FALHA o sondador sobreviveu'
roda janela-gguf-sem-ctime janela-r3ab.sh 'stat -c '"'"'%d %i %s %.9Y %.9Z'"'"'' 'stat -c '"'"'%d %i %s %.9Y'"'"'' "$J" 'FALHA marcador_texto: o ctime'
roda janela-gguf-sha-sem-identidade-antes-e-depois janela-r3ab.sh '[ "$a" = "$b" ] || return 3' 'true' "$J" 'FALHA confere_gguf_sha rc 3'
roda janela-gguf-sha-nao-compara janela-r3ab.sh '[ "$h" = "$2" ] || return 2' 'true' "$J" 'FALHA confere_gguf_sha rc 2'
roda janela-comprovante-sem-confere-gguf janela-r3ab.sh 'par=$(confere_gguf_sha "$1" "$2"); rc=$?' 'par=$(sha256sum "$1" | cut -d'"'"' '"'"' -f1); rc=0' "$J" 'FALHA gera_comprovante_preflight rc 0'
roda janela-comprovante-sem-recheck-do-par janela-r3ab.sh 'gguf_igual "$1" "$id" || return 4' 'true' "$J" 'FALHA gera_comprovante_preflight troca na fronteira'
roda janela-comprovante-recheck-contra-identidade-nova janela-r3ab.sh 'gguf_igual "$1" "$id" || return 4' 'gguf_igual "$1" "$(gguf_id_sha "$1")" || return 4' "$J" 'FALHA gera_comprovante_preflight troca na fronteira'
roda janela-confere-sem-par janela-r3ab.sh 'printf '"'"'%s %s\n'"'"' "$h"' 'printf '"'"'%s %s\n'"'"' "$h" "$h"; return 0; #' "$J" 'FALHA confere_gguf_sha rc 0'
roda janela-preflight-sem-gera-comprovante janela-r3ab.sh 'COMPROVANTE=$(gera_comprovante_preflight "$GROOT" "$GGUF_SHA" "$ORIG_CRIT" "$ORIG_SCRIPT" "$BIN_SHA" "$BINS_SHA"); rcg=$?' 'COMPROVANTE=$(marcador_texto "$ORIG_CRIT" "$ORIG_SCRIPT" "$BIN_SHA" "$BINS_SHA" "$GROOT" "$GGUF_SHA"); rcg=$?' "$J" 'FALHA janela-r3ab: preflight sem confere_gguf_sha'
roda janela-sem-recheck-do-gguf-antes-do-teste janela-r3ab.sh 'gguf_igual "$GROOT" "$ID_GGUF" || recusa "o GGUF mudou depois da abertura' 'true || recusa "o GGUF mudou depois da abertura' "$J" 'FALHA janela-r3ab: recheck'
roda janela-validade-sem-rc-na-falha-de-escrita janela-r3ab.sh '(evidencia incompleta)"; [ "$rc" -ne 0 ] || rc=4; }' '(evidencia incompleta)"; }' "$J" 'FALHA validade /dev/full'
roda teste-mata-sintetico-sem-marca test-janela-r3ab.sh '| grep -qx "ATEST_MARK=$MARCA" || return 1' '| grep -q "" || return 1' "$J" 'FALHA mata_sintetico sinalizou'
roda lanca-sem-parada-de-seguranca lanca-r3ab.sh 'if ! seguranca_ok "$DEST"; then' 'if false; then' "$J" 'FALHA lanca seguranca falhou'
roda lanca-parada-de-seguranca-com-rc-3 lanca-r3ab.sh '  exit 4
fi
# review 315, one text' '  exit 3
fi
# review 315, one text' "$J" 'FALHA lanca seguranca falhou'
roda lanca-pretest-sem-hash-da-tabela lanca-r3ab.sh '[ "$(grep -c '"'"'^requests_sha256='"'"' "$v")" = 1 ] && [ "$(grep -cx "requests_sha256=$(sha256sum "$t" | cut -d'"'"' '"'"' -f1)" "$v")" = 1 ] || return 1' 'true' "$J" 'FALHA lanca pretest hash-errado'
roda lanca-pretest-sem-marcador-final lanca-r3ab.sh '[ "$(tail -n 1 "$v")" = "FIM-VALIDADE" ] || return 1' 'true' "$J" 'FALHA lanca pretest sem-fim'
roda lanca-aviso-so-nos-logs lanca-r3ab.sh '"$DEST"/* "$DEST"/.preflight-ok; then' '"$DEST"/*.log; then' "$J" 'FALHA lanca nao avisou o caminho pessoal'
roda analisador-sem-parada-de-seguranca analisa-r3ab.py '    if validity.get("seguranca") != "OK":
        raise StopUnit' '    if False:
        raise StopUnit' "$A" 'assert dec(build(b_ms=gain_case(3)), v)\[0\] == ("STOP" if k == "seguranca" else "SEM PROVA"'
roda analisador-parada-com-rc-3 analisa-r3ab.py '        print(f"STOPS THE UNIT (report to exec): {e}")
        return 4' '        print(f"STOPS THE UNIT (report to exec): {e}")
        return 3' "$A" 'assert buf\[0\] == 4 and buf\[1\]\.startswith("STOPS THE UNIT (report to exec): validity missing or incomplete")'
roda analisador-parada-imprime-decisao analisa-r3ab.py 'print(f"STOPS THE UNIT (report to exec): {e}")' 'print(f"DECISAO: SEM PROVA ({e})")' "$A" 'assert buf\[0\] == 4 and buf\[1\]\.startswith("STOPS THE UNIT (report to exec): validity missing or incomplete")'
roda analisador-confere-a-tabela-antes-da-seguranca analisa-r3ab.py '        check_safety(validity)   # BEFORE the table: a window that stopped in the safety stage has no table, and that is not a decision
' '' "$A" 'assert r\[0\] == 4 and "STOPS THE UNIT (report to exec)" in r\[1\] and "DECISAO" not in r\[1\] a'
roda analisador-veredito-reprova-vira-parada analisa-r3ab.py '    if validity.get("veredito") != "VALIDO":
        raise NoProof' '    if validity.get("veredito") != "VALIDO":
        raise StopUnit' "$A" 'assert dec(build(b_ms=gain_case(3)), v)\[0\] == ("STOP" if k == "seguranca" else "SEM PROVA"'
}
J_CTRL=1
lista_controle() {
  case "$R3AB_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-r3ab.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-r3ab.py 'NOISE_MAX = Fraction(1) ' 'NOISE_MAX = Fraction(2) ' "$A" 'assert (T95_DF5, GAIN_ADOPT, NOISE_MAX)' ;;
    memoria) roda controle-teto-de-memoria analisa-r3ab.py 'NOISE_MAX = Fraction(1) ' 'NOISE_MAX = Fraction(2) ' 'echo "assert (T95_DF5, GAIN_ADOPT, NOISE_MAX)"; ${R3AB_MUT_ALOC_FALSA:-python3 -I -c "x = bytearray(9 * 1024**3); print(len(x))"}' 'assert (T95_DF5, GAIN_ADOPT, NOISE_MAX)' ;;   # o texto do oraculo sai e a alocacao e o ULTIMO comando (o rc dela e o do mutante: 137 ao estourar o teto): NAO pode contar como detectado; R3AB_MUT_ALOC_FALSA troca a alocacao por um comando falso nos testes
    outra) roda controle-outra-assercao analisa-r3ab.py 'NOISE_MAX = Fraction(1) ' 'NOISE_MAX = Fraction(2) ' "$A" 'assert len(script) == 34' ;;   # falha deliberada em OUTRA assercao: NAO pode contar como detectado
    rc0) roda controle-texto-sem-falha analisa-r3ab.py 'NOISE_MAX = Fraction(1) ' 'NOISE_MAX = Fraction(2) ' 'echo "assert (T95_DF5, GAIN_ADOPT, NOISE_MAX)"; true' 'assert (T95_DF5, GAIN_ADOPT, NOISE_MAX)' ;;   # o texto aparece mas o comando sai com rc 0: NAO pode contar
    *) echo "R3AB_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${R3AB_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-r3ab-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-r3ab: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${R3AB_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-r3ab: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
[ "$NPLAN" -gt 0 ] || { rm -f "$PLANO_LISTA"; echo "mutantes-r3ab: FALHA: nenhum mutante planejado (0 de 0 nunca vale)"; exit 1; }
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
echo "mutantes-r3ab: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && find mut-r3ab -delete
if [ "$NF" = 0 ] && [ "$NPLAN" -gt 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-r3ab: OK (todos detectados)"; else echo "mutantes-r3ab: $NF nao detectado(s) ou sem resultado"; exit 1; fi

