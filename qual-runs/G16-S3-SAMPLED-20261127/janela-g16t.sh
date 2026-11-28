#!/usr/bin/env bash
# Roteiro da janela dos EVENTOS CUDA por kernel do S3 do decode com LASTRO_ENCADEIA=on (RTX 5090): eventos (LASTRO_EVENT_PROFILE off, on e queue, com o cronometro por segmento ligado em sem, com e fila) nas vias ref (referencia), sem, com e fila (o controle: a stream segurada ate o host soltar), na MESMA execucao, demais chaves nos padroes vigentes (rascunho fixo, copia paralela, v2a, grade). DUAS etapas no envelope do Strata, nesta ordem: (1) SEGURANCA: os 4 testes de GPU de encadeia_gpu (a instrumentacao toca o caminho on), (2) o teste gpu_g16t_integra. Criterio: CRITERIO.md ao lado (de VALIDADE, congelado antes dos dados).
# Roda NO computador da 5090, a partir de QUALQUER pasta. Dois modos:
#   janela-g16t.sh preflight   conferencia previa SEM GPU (hashes, binario, dumps, sha do GGUF, memoria). Cria G16T_SAIDA e o marcador .preflight-ok.
#   janela-g16t.sh janela      DENTRO do envelope do Strata (o envelope ja parou o Strata e confirmou a GPU livre). Repete so o que e barato, mede, nunca religa o Strata.
# Ambiente (arquivo G16T_ENV, local e fora do git, com LASTRO_GPU_UUID e GROOT_GGUF; ver g16t.env.exemplo):
#   G16T_ENV=<arquivo de ambiente>   G16T_SAIDA=<pasta de saida: NOVA no preflight, existente (do preflight) na janela>
#   G16T_TETO=<s> (opcional: teto da etapa, inteiro ate 1000; padrao 1000)
# Uma execucao por pasta de saida: o log, as tabelas e validade-g16t.txt nao podem existir . Nada e apagado. Nenhum UUID/IP/caminho pessoal vai ao log.
set -u; set -C
MODO=${1:-}; case $MODO in preflight|janela|pretest) ;; *) echo "uso: janela-g16t.sh preflight|pretest|janela" >&2; exit 2;; esac
# pretest = o MESMO envelope, preflight e etapa de seguranca da janela, mas o teste de integracao roda so o p2 (10 passos, vias ref, sem e com, 7 pedidos): GO ou NO-GO do overhead (CRITERIO.md 6A). A janela inteira so roda depois de um GO.
MODO_TESTE=full; NPED=34; [ "$MODO" != pretest ] || { MODO_TESTE=pretest; NPED=7; MODO=janela; }
STRIDE=8   # K das camadas amostradas: CONGELADO (CRITERIO.md 2A, analisa-g16t.py STRIDE); nao ha variavel que o mude
ENVF=${G16T_ENV:?defina G16T_ENV}
SAIDA=${G16T_SAIDA:?defina G16T_SAIDA}
TETO=${G16T_TETO-$([ "${1:-}" = pretest ] && echo 400 || echo 1000)}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G16T_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID no arquivo de ambiente}
GROOT=${GROOT_GGUF:-}
CUDA_HOME_=${G16T_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)          # copia do repositorio no computador da 5090
CRITERIO="$AQUI/CRITERIO.md"
DEPS="${CARGO_TARGET_DIR:-$RAIZ/rust/moe-rt/target}/release/deps"
CALIB="$RAIZ/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
DUMPS=${LASTRO_TESTES_DIR:-${HOME:?}/.cache/lastro-testes}
DUMP_SHA="$RAIZ/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"   # os dumps p1, p2, p3 e p4 do G-1 (os mesmos da A, da B e da AB)
GGUF_SHA=7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
if [ "$MODO" = preflight ]; then LOG="$SAIDA/preflight-g16t.log"; else LOG="$SAIDA/janela-g16t.log"; fi; BRUTO="$SAIDA/bruto"
TETO_MAX=1000
SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; FIM_REGISTRADO=; LOG_MEU=; RC=0; VEREDITO_FINAL=; SEG_FINAL=
N_SEG=4; TETO_SEG=300   # testes de GPU de encadeia_gpu selecionados pelo filtro (todos tem de rodar) e teto da etapa de seguranca (s), dentro do teto unico
SEP_TEST=gpu_g16t_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock; SEP_TIMEOUT=${G16T_SEP_TIMEOUT:-90}; SEP_FILTERED=1   # teste de separacao (revisao 296): espera conhecida do host cai em L e nao em G_puro, e a via fila retem e solta toda camada; filtro EXATO, 1 passado, 1 filtrado (o teste de fontes do mesmo binario), teto proprio dentro do teto unico
FILTRO_SEG=gpu_encadeia_; N_FILT_SEG=12   # filtro POSITIVO de substring (sem --exact): o binario encadeia_gpu tem 6 testes ignorados (2 do g4e, incluido por #[path]); o filtro pega so os 4; os outros 12 do binario (10 puros + 2 g4e) saem como filtered out

limpa() { sed -E -e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' -e 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' -e 's#/home/[^/ ]+#/<home>#g' -e 's#/Users/[^/ ]+#/<home>#g' \
  -e "s/$(hostname 2>/dev/null | sed 's/[^A-Za-z0-9_-]//g' | grep . || echo __sem_host__)/<host>/g"; }
registra() { if [ "${LOG_MEU:-}" = 1 ]; then echo "$*" | limpa | tee -a "$LOG"; else echo "$*" | limpa; fi; }   # so escreve no log que ESTA execucao criou (LOG_MEU=1)
recusa() { registra "RECUSADO: $*"; exit 2; }
trap saida EXIT
trap 'exit 143' INT TERM HUP

# --- blocos testaveis isoladamente (test-janela-g16t.sh) ---
#FUNC-INICIO
i6_lastro() { grep -q "${2:-g16t_integra}" "$1" 2>/dev/null; }   # $1 = arquivo do sondador (nomes da lista de processos), $2 = nome do binario (padrao g16t_integra)
confere_placa() {  # $1 = "nome, capacidade, memoria MiB" (nvidia-smi --query-gpu=name,compute_cap,memory.total, nounits)
  echo "$1" | grep -Eq 'RTX 5090, 12\.0, [0-9]+$' && [ "${1##*, }" -ge 30000 ]
}
confere_vazia() {  # $1 = saida de --query-compute-apps: so espaco = vazia
  [ -z "$(printf '%s' "$1" | tr -d '[:space:]')" ]
}
acha_binario() {  # $1 = pasta deps, $2 = nome do alvo: exatamente UM executavel <alvo>-<hash> sem extensao; imprime o caminho
  local f n=0 achado=
  for f in "$1"/"$2"-*; do
    case ${f##*/} in *.*) continue;; esac
    [ -f "$f" ] && [ -x "$f" ] || continue
    n=$((n+1)); achado=$f
  done
  [ "$n" = 1 ] || return 1
  printf '%s\n' "$achado"
}
veredito_lastro() {  # $1 = saida do teste, $2 = rc
  if grep -q '^VEREDITO: REPROVA' "$1"; then echo REPROVA; return; fi
  if [ "$2" = 0 ] && grep -q '^VEREDITO: PASSA' "$1" && ! grep -qE 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' "$1"; then echo VALIDO; else echo "SEM PROVA"; fi
}
veredito_seguranca() {  # $1 = saida do binario encadeia_gpu (filtro gpu_encadeia_ --ignored), $2 = rc, $3 = numero de testes de GPU esperado (>= 1), $4 = numero esperado de filtered out: OK so com rc 0, EXATAMENTE $3 testes executados e passados e $4 filtrados, nenhum ignorado nem IGNORADO/SEM PROVA no texto
  local n=$3
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo FALHA; return; }
  if [ "$2" = 0 ] && grep -Eqx "running $n tests?" "$1" && grep -Eq "^test result: ok\. $n passed; 0 failed; 0 ignored; 0 measured; $4 filtered out" "$1" && ! grep -qE 'IGNORADO|SEM PROVA|VRAM-VIOLACAO' "$1"; then echo OK; else echo FALHA; fi
}
lista_seguranca() {  # $1 = binario encadeia_gpu, $2 = filtro de substring: quantos testes ignorados o filtro lista (--list nao usa GPU)
  "$1" $2 --ignored --list 2>/dev/null | grep -c ': test$'
}
tabelas_ok() {  # $1 = prefixo (a): resumo e passos existem, tem cabecalho e dados (>= 2 linhas) e o resumo tem os $2 pedidos do roteiro (um logits_hash por pedido; coluna 5 = campo); $3 = modo (full ou pretest) e $4 = K, gravados UMA vez no resumo
  local p=$1 esp=$2 modo=${3:-full} stride=${4:-8} t n
  for t in resumo passos seg evt; do [ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 2 ] || return 1; done
  n=$(awk -F'\t' 'NR>1 && $5=="logits_hash" {c++} END {print c+0}' "$p.resumo.tsv")
  [ "$n" = "$esp" ] || return 1
  # o teste registra, UMA vez cada, que o gemv denso e os experts ficaram em v2a, o agrupamento em grade, a copia em 3 fios, o roteiro de $esp pedidos os 20 pares (tipo, seg) e as 11 etapas de eventos gravados: so as chaves LASTRO_ENCADEIA, LASTRO_PERFIL_SEG e LASTRO_EVENT_PROFILE mudam entre as vias
  local k v; for k in chave_densa:v2a chave_experts:v2a chave_agrupamento:grade fios:3 pedidos:$esp segmentos_gravados:20 stages_recorded:11 mode:$modo stride:$stride; do
    v=${k#*:}; k=${k%%:*}
    [ "$(awk -F'\t' -v k="$k" 'NR>1 && $5==k {c++; x=$6} END {print c+0 ":" x}' "$p.resumo.tsv")" = "1:$v" ] || return 1
  done
  # o pico de VRAM do processo existe UMA vez (um segundo registro sobrescreveria o primeiro na leitura) e a tabela de passos so tem pedidos de 1 a $esp
  [ "$(awk -F'\t' 'NR>1 && $5=="vram_pico_processo" {c++} END {print c+0}' "$p.resumo.tsv")" = 1 ] || return 1
  [ "$(awk -F'\t' -v e="$esp" 'NR>1 && ($1 !~ /^[0-9]+$/ || $1 < 1 || $1 > e) {c++} END {print c+0}' "$p.passos.tsv")" = 0 ] || return 1
  # a tabela de segmentos tem exatamente 20 linhas por pedido (os 20 pares) e so pedidos de 1 a $esp
  [ "$(awk -F'\t' 'NR>1 {c++} END {print c+0}' "$p.seg.tsv")" = $((esp * 20)) ] || return 1
  [ "$(awk -F'\t' -v e="$esp" 'NR>1 && ($1 !~ /^[0-9]+$/ || $1 < 1 || $1 > e) {c++} END {print c+0}' "$p.seg.tsv")" = 0 ] || return 1
  # a tabela de eventos tem exatamente 11 linhas por pedido (as 11 etapas) e so pedidos de 1 a $esp
  [ "$(awk -F'\t' 'NR>1 {c++} END {print c+0}' "$p.evt.tsv")" = $((esp * 11)) ] || return 1
  [ "$(awk -F'\t' -v e="$esp" 'NR>1 && ($1 !~ /^[0-9]+$/ || $1 < 1 || $1 > e) {c++} END {print c+0}' "$p.evt.tsv")" = 0 ] || return 1
}
alive() {  # processo vivo e nao zumbi; le /proc/PID/stat UMA vez so (processo que sai no meio conta como nao vivo)
  local s; s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  [ "$(printf '%s' "${s##*) }" | cut -c1)" != Z ]
}
descendentes() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do descendentes "$c"; echo "$c"; done; }
mata_lista() {  # TERM, espera curta (ESPERA_TERM s, padrao 5), KILL, e CONFIRMA o termino; retorna 1 se algo sobrou
  local l p i vivo
  l=$(printf '%s\n' "$@" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -u | grep -vx "$$")
  PENDENTES=
  [ -n "$l" ] || return 0
  for p in $l; do alive "$p" && kill -TERM "$p" 2>/dev/null; done
  for i in $(seq $(( ${ESPERA_TERM:-5} * 4 ))); do vivo=0; for p in $l; do alive "$p" && vivo=1; done; [ "$vivo" = 0 ] && break; sleep 0.25; done
  for p in $l; do alive "$p" && kill -KILL "$p" 2>/dev/null; done
  sleep 0.3
  for p in $l; do alive "$p" && PENDENTES="$PENDENTES $p"; done
  [ -z "$PENDENTES" ]   # retorna 1 e deixa em PENDENTES os PIDs que ainda estao vivos
}
derruba() {  # encerra TUDO que este roteiro subiu (sondador, teste do Lastro e descendentes) e confirma; retorna 1 se algo sobreviveu (identificadores PRESERVADOS, sem wait)
  local j lista=""
  for j in $(jobs -p); do lista="$lista $j $(descendentes "$j")"; done   # cobre a corrida entre criar o processo e registrar o PID
  for j in "$SONDA_PID" "$LASTRO_PID"; do [ -n "$j" ] && lista="$lista $j $(descendentes "$j")"; done
  lista="$lista $LASTRO_ARVORE"
  if ! mata_lista $lista; then registra "ATENCAO: processo do roteiro sobreviveu ao encerramento (pids:$PENDENTES)"; return 1; fi
  for j in $(jobs -p) "$SONDA_PID" "$LASTRO_PID"; do [ -n "$j" ] && wait "$j" 2>/dev/null; done
  SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; PENDENTES=
  return 0
}
derruba_ou_aborta() {  # falha de encerramento = falha de infraestrutura: registra e interrompe a janela (sem novas etapas)
  derruba || { registra "FALHA DE INFRAESTRUTURA: processo nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
}
saida() {  # EXIT: encerra tudo; falha de cleanup torna nao zero um rc que seria zero (sem apagar erro anterior); em QUALQUER saida registra o fim e saneia o log
  local rc=$?
  derruba || { registra "FALHA DE INFRAESTRUTURA no encerramento final (pids:$PENDENTES)"; [ "$rc" -ne 0 ] || rc=4; }
  if [ "${LOG_MEU:-}" = 1 ] && [ -f "$LOG" ]; then
    [ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"
    if grep -Eq 'GPU-[0-9a-fA-F]{8}|[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|/home/|/Users/' "$LOG"; then
      echo "SANEAMENTO: FALHOU (o log tem dado pessoal; nao publicar, revisar a mao)" | tee -a "$LOG"; [ "$rc" -ne 0 ] || rc=6
    fi
  fi
  # evidencia FINAL de validade da MESMA execucao (so no modo janela, depois de controles, encerramento e saneamento; arquivo novo, nunca sobrescreve):
  # o analisador so aplica a regra numerica se estado=VALIDA e se os hashes batem com as tabelas lidas
  if [ "${LOG_MEU:-}" = 1 ] && [ "${MODO:-}" = janela ] && [ -d "${SAIDA:-/nao}" ]; then
    local est=INVALIDA; [ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA
    { echo "G16T-VALIDADE v1"; echo "estado=$est"; echo "rc=$rc"; echo "veredito=${VEREDITO_FINAL:-ausente}"; echo "seguranca=${SEG_FINAL:-ausente}"; echo "bin_integra_sha256=${BIN_SHA:-ausente}"; echo "bin_encadeia_sha256=${BINS_SHA:-ausente}"; echo "bin_separa_sha256=${BIN_SEP_SHA:-ausente}"; echo "origin_criterio_sha256=${ORIG_CRIT:-ausente}"; echo "origin_analyzer_sha256=${ORIG_ANALYZER:-ausente}"; echo "origin_script_sha256=${ORIG_SCRIPT:-ausente}"
      [ -f "$SAIDA/g16t.resumo.tsv" ] && echo "resumo_sha256=$(sha256sum "$SAIDA/g16t.resumo.tsv" | cut -d' ' -f1)"
      [ -f "$SAIDA/g16t.passos.tsv" ] && echo "passos_sha256=$(sha256sum "$SAIDA/g16t.passos.tsv" | cut -d' ' -f1)"
      [ -f "$SAIDA/g16t.seg.tsv" ] && echo "seg_sha256=$(sha256sum "$SAIDA/g16t.seg.tsv" | cut -d' ' -f1)"
      [ -f "$SAIDA/g16t.evt.tsv" ] && echo "evt_sha256=$(sha256sum "$SAIDA/g16t.evt.tsv" | cut -d' ' -f1)"
      echo "FIM-VALIDADE"; } > "$SAIDA/validade-g16t.txt" 2>/dev/null
  fi
  exit $rc
}
now() { date +%s; }   # the ONLY clock source of the deadlines (the fake-window test replaces it)
remaining() { echo $((DEADLINE - $(now))); }
define_etapa() {  # $1 = stage ceiling (s): the smaller of it and what is left of the single ceiling, with ONE clock read
  local a r; a=$(now); r=$((DEADLINE_GLOBAL - a)); [ "$1" -lt "$r" ] && r=$1; DEADLINE=$((a + r))
}
lanca_lastro() {  # $1 = stage ceiling (s) or STAGE (what is left of the stage deadline, read NOW, once); the rest = command. A ceiling <= 0 or non-integer is REFUSED (rc 1) and the binary NEVER starts (`timeout 0` would disable the ceiling). `timeout --foreground` does NOT create its own group: the test stays in the script group and the envelope TERM/KILL on the group reaches it
  local teto=$1; shift
  [ "$teto" != STAGE ] || teto=$(remaining)
  if ! [[ "$teto" =~ ^[0-9]+$ ]] || [ "$((10#$teto))" -le 0 ]; then LASTRO_PID=; return 1; fi
  [[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { LASTRO_PID=; return 1; }   # defensive guard (the common configuration already refuses it): `-k 0` also disables the safety KILL
  ( exec timeout --foreground -k "${LASTRO_KILL_APOS:-10}" "$teto" "$@" ) &
  LASTRO_PID=$!
}
espera_lastro() {  # espera $LASTRO_PID guardando a arvore de descendentes; define LASTRO_RC; mata o que sobrar depois do fim do teste
  local p=$LASTRO_PID
  while alive "$p"; do LASTRO_ARVORE="$(descendentes "$p")"; sleep 0.5; done
  wait "$p"; LASTRO_RC=$?
  LASTRO_PID=
  if ! mata_lista $LASTRO_ARVORE; then registra "ATENCAO: descendente do teste sobreviveu (pids:$PENDENTES)"; LASTRO_ARVORE=$PENDENTES; return 1; fi
  LASTRO_ARVORE=
}
lanca_lastro_teste() {  # $1 = teto, $2 = binario, $3 = teste exato (ou ~texto = filtro POSITIVO de substring, sem --exact), $4 = prefixo das tabelas; usa UUID GROOT CALIB BASE_MIB DUMPS. A pasta de dumps conferida e passada ao teste; overrides herdados saem
  local filtro=("$3" --exact); case "$3" in "~"?*) filtro=("${3#\~}");; esac
  lanca_lastro "$1" env -u LASTRO_G4E_CTX -u LASTRO_G4E_KV -u LASTRO_G4E_SAIDA -u G1_DUMP_P1 -u G1_DUMP_P2 -u G1_DUMP_P3 -u G1_DUMP_P4 -u LASTRO_DUMP_IR \
    -u LASTRO_GEMV -u LASTRO_GEMV_EXPERT -u LASTRO_EXPERTS_GRADE -u LASTRO_ENCADEIA -u LASTRO_PERFIL_SEG -u LASTRO_EVENT_PROFILE -u LASTRO_EVENT_PROFILE_STRIDE -u LASTRO_G16T_MODE -u LASTRO_G16T_STRIDE -u LASTRO_AB_SAIDA -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA -u LASTRO_G10_SAIDA -u LASTRO_G11_SAIDA -u LASTRO_G12_SAIDA -u LASTRO_G16T_SAIDA -u LASTRO_B_SAIDA -u LASTRO_A_SAIDA -u LASTRO_G4D2_REF -u LASTRO_G4D2_CASOS -u LASTRO_G4D2_CALIB -u LASTRO_G4D2_TRAB -u LASTRO_G4D1_REF -u LASTRO_G4A_REF -u LASTRO_G4B_REF -u LASTRO_G4C_REF \
    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" LASTRO_G4E_CALIB_TSV="$CALIB" LASTRO_G16T_SAIDA="$4" LASTRO_G16T_MODE="$MODO_TESTE" LASTRO_G16T_STRIDE="$STRIDE" \
    LASTRO_G4E_BASE_BYTES=$((BASE_MIB * 1048576)) LASTRO_TESTES_DIR="$DUMPS" "$2" ${filtro[@]+"${filtro[@]}"} --ignored --nocapture --test-threads=1
}
#FUNC-FIM

# --- configuracao comum aos dois modos ---
[[ "$SEP_TIMEOUT" =~ ^[1-9][0-9]?$ ]] && [ "$SEP_TIMEOUT" -le 90 ] || { echo "RECUSADO: G16T_SEP_TIMEOUT invalido '$SEP_TIMEOUT' (inteiro de 1 a 90, o teto do CRITERIO; padrao 90)"; exit 2; }
[[ "$TETO" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || { echo "RECUSADO: G16T_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX)"; exit 2; }
[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid '${LASTRO_KILL_APOS}' (positive integer up to 9999; 0 would disable the safety KILL)"; exit 2; }
if [ "$MODO" = preflight ]; then
  [ ! -e "$SAIDA" ] || { echo "RECUSADO: a pasta de saida ja existe (uma execucao por pasta)"; exit 2; }
  mkdir -p "$BRUTO" || exit 2
  : > "$LOG" || exit 2; LOG_MEU=1   # noclobber: so sucesso na CRIACAO de um arquivo novo torna o log meu
else
  [ -d "$SAIDA" ] && [ -f "$SAIDA/.preflight-ok" ] || { echo "RECUSADO: sem preflight (marcador ausente)"; exit 2; }
  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe (uma execucao por pasta de saida)"; exit 2; }
  [ ! -e "$SAIDA/validade-g16t.txt" ] || { echo "RECUSADO: validade-g16t.txt ja existe (uma execucao por pasta de saida)"; exit 2; }
  : > "$LOG" || exit 2; LOG_MEU=1
fi
BRUTO=$(cd "$BRUTO" && pwd -P)
registra "modo: $MODO ($MODO_TESTE, K=$STRIDE, $NPED pedidos); teto ${TETO} s"
[ -n "$GROOT" ] && [ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
BINL=$(acha_binario "$DEPS" g16t_integra) || recusa "binario g16t_integra ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test g16t_integra)"
BINS=$(acha_binario "$DEPS" encadeia_gpu) || recusa "binario encadeia_gpu ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test encadeia_gpu)"
BIN_SEP=$(acha_binario "$DEPS" g16t_separa_gpu) || recusa "binario g16t_separa_gpu ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test g16t_separa_gpu)"
SEP_LISTED=$("$BIN_SEP" "$SEP_TEST" --exact --ignored --list 2>/dev/null | grep -c ': test$')
[ "$SEP_LISTED" = 1 ] || recusa "o filtro $SEP_TEST lista $SEP_LISTED testes no binario g16t_separa_gpu (esperado exatamente 1)"
# a etapa de seguranca lista E roda so o filtro positivo $FILTRO_SEG (sem --exact): tem de listar exatamente $N_SEG (--list nao usa GPU)
N_LISTA_SEG=$(lista_seguranca "$BINS" "$FILTRO_SEG")
[ "$N_LISTA_SEG" = "$N_SEG" ] || recusa "o binario encadeia_gpu lista $N_LISTA_SEG testes de GPU (esperado exatamente $N_SEG)"
# o filtro usado na janela (--exact) tem de listar EXATAMENTE um teste no binario real (--list nao usa GPU)
TESTE_INTEGRA=gpu_g16t_integra
N_LISTA=$("$BINL" "$TESTE_INTEGRA" --exact --ignored --list 2>/dev/null | grep -c ': test$')
[ "$N_LISTA" = 1 ] || recusa "o filtro $TESTE_INTEGRA lista $N_LISTA testes no binario g16t_integra (esperado exatamente 1)"
[ -f "$CRITERIO" ] && [ -f "$CALIB" ] || recusa "criterio ou calibracao ausente"
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere (fonte, teste, criterio ou roteiro mudou)"
[ -f "$DUMP_SHA" ] || recusa "DUMP-AB.sha256 (AB-JUNTAS-20261118) ausente"
( cd "$DUMPS" && sha256sum -c --quiet "$DUMP_SHA" ) >> "$LOG" 2>&1 || recusa "os dumps do G-1 (p1, p2, p3, p4) nao conferem com DUMP-AB.sha256"
MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); [ "${MEM_KB:-0}" -ge $((24 * 1048576)) ] || recusa "memoria disponivel ${MEM_KB:-0} kB < 24 GiB"
BIN_SHA=$(sha256sum "$BINL" | cut -d' ' -f1); BINS_SHA=$(sha256sum "$BINS" | cut -d' ' -f1); BIN_SEP_SHA=$(sha256sum "$BIN_SEP" | cut -d' ' -f1)
registra "git HEAD (copia do repositorio): sem .git; conferido por CONGELADO.sha256"
# PROVA DE ORIGEM (CRITERIO 6A, revisao 306): os hashes da versao capturados AQUI, antes de qualquer pedido, e gravados na validade; o GO so e emitido se coincidirem com a versao atual
ORIG_CRIT=$(sha256sum "$CRITERIO" | cut -d' ' -f1); ORIG_ANALYZER=$(sha256sum "$AQUI/analisa-g16t.py" | cut -d' ' -f1); ORIG_SCRIPT=$(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "binario g16t_integra sha256: $BIN_SHA"
registra "binario encadeia_gpu sha256: $BINS_SHA"
registra "binario g16t_separa_gpu sha256: $BIN_SEP_SHA"
if [ "$MODO" = preflight ]; then
  G=$(sha256sum "$GROOT" | cut -d' ' -f1); [ "$G" = "$GGUF_SHA" ] || recusa "I7: sha256 do GGUF diferente do G-1"
  registra "I7 groot: <dir>/$(basename "$GROOT") $(stat -c %s "$GROOT") bytes sha256 $G"
  { sha256sum "$CRITERIO" "${BASH_SOURCE[0]}" | cut -d' ' -f1; echo "$BIN_SHA"; echo "$BINS_SHA"; echo "$BIN_SEP_SHA"; } > "$SAIDA/.preflight-ok"
  registra "PREFLIGHT OK (nao usou GPU)"
  exit 0
fi
# modo janela: o marcador tem de ser do MESMO criterio, do MESMO roteiro e do MESMO binario
[ "$({ sha256sum "$CRITERIO" "${BASH_SOURCE[0]}" | cut -d' ' -f1; echo "$BIN_SHA"; echo "$BINS_SHA"; echo "$BIN_SEP_SHA"; })" = "$(cat "$SAIDA/.preflight-ok")" ] || recusa "o preflight e de outro criterio, roteiro ou binario"

# a janela COMPLETA so roda com o registro de GO de um pre-teste da MESMA versao congelada e dos MESMOS binarios (CRITERIO.md 6A): ausente, NO-GO, ilegivel ou de outra versao recusa ANTES da GPU
if [ "$MODO_TESTE" = full ]; then
  [ -n "${G16T_GO_RECORD:-}" ] || recusa "the full window needs the GO record of a pretest (G16T_GO_RECORD=<go-g16t.txt>)"
  python3 -I "$AQUI/analisa-g16t.py" go-check "$G16T_GO_RECORD" --bins "$BIN_SHA" "$BINS_SHA" "$BIN_SEP_SHA" >> "$LOG" 2>&1 || recusa "the GO record of the pretest is absent, not GO, unreadable or from another version or other binaries (go-check refused)"
  registra "GO record accepted: $(sha256sum "$G16T_GO_RECORD" | cut -d' ' -f1)"
fi

# --- GPU (dentro do envelope: o Strata esta parado e a GPU foi confirmada livre) ---
consulta() { SAIDA_NV=$(nvidia-smi -i "$UUID" "$@" 2>&1); local rc=$?; [ $rc -eq 0 ] || recusa "nvidia-smi $* falhou (rc=$rc)"; }
consulta --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits
confere_placa "$SAIDA_NV" || recusa "placa diferente da esperada (RTX 5090, 12.0, 30000 MiB ou mais)"
registra "placa: GPU-<uuid>, $SAIDA_NV (MiB)"
consulta --query-gpu=power.limit --format=csv,noheader; registra "limite de potencia (so registrado): $SAIDA_NV"
espera_vazia() { local t=0; while :; do consulta --query-compute-apps=pid,name --format=csv,noheader; confere_vazia "$SAIDA_NV" && return 0; [ $t -lt "${1:-0}" ] || return 1; t=$((t+1)); sleep 1; done; }
espera_vazia 0 || recusa "GPU ocupada: ha processo de computacao na placa"
registra "ocupacao: 0 processo(s) de computacao"
consulta --query-gpu=memory.used --format=csv,noheader,nounits
echo "$SAIDA_NV" | grep -Eq '^[0-9]+$' || recusa "memoria usada em formato invalido"
BASE_MIB=$SAIDA_NV
[ "$BASE_MIB" -lt 1500 ] || recusa "base G16T ${BASE_MIB} MiB >= 1500 MiB: a GPU nao esta livre"
registra "base G16T (memoria usada sem processo de computacao): ${BASE_MIB} MiB"
INICIO=$(now); DEADLINE_GLOBAL=$((INICIO + TETO)); DEADLINE=$DEADLINE_GLOBAL
registra "INICIO $(date +%T)"
estagio_seguranca() {
  local out rc v sonda rest_seg
  registra "== SEGURANCA (encadeia_gpu, filtro $FILTRO_SEG: $N_SEG testes de GPU, incluindo o erro dentro do segmento S3), teto da etapa $TETO_SEG s"
  espera_vazia 30 || { registra "G16T: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$TETO_SEG"
  rest_seg=$(remaining); [ "$rest_seg" -ge 60 ] || { registra "G16T: SEM PROVA, restam $rest_seg s do teto (seguranca)"; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }
  out="$BRUTO/seguranca.out"; sonda="$BRUTO/sonda-seguranca.txt"
  ( while :; do nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null; sleep 1; done ) > "$sonda" 2>/dev/null &
  SONDA_PID=$!
  lanca_lastro_teste STAGE "$BINS" "~$FILTRO_SEG" "$BRUTO/seguranca" > "$out" 2>&1 || { registra "G16T: SEM PROVA, the stage deadline expired before launch (seguranca): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "G16T seguranca: teste rc=$rc"
  v=$(veredito_seguranca "$out" "$rc" "$N_SEG" "$N_FILT_SEG")
  if i6_lastro "$sonda" encadeia_gpu; then registra "I6 seguranca: processo encadeia_gpu apareceu na lista de processos de computacao da placa"; else registra "I6 seguranca: o processo do teste NAO apareceu na lista da placa"; v=FALHA; fi
  registra "G16T seguranca veredito: $v"
  SEG_FINAL=$v
  if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA"; registra "G16T: a etapa de seguranca falhou: janela SEM PROVA, as medidas de desempenho nao rodam"; fi
  [ "$v" = OK ] && separation_check
}
separation_check() {  # segunda parte da SEGURANCA (antes dos pedidos): o teste de separacao prova na placa que a espera do host cai em L e nao em G_puro e que a retencao (cuStreamWaitValue32_v2) funciona e solta; falha, IGNORADO, skip ou timeout = SEM PROVA
  local out rc v rest_sep
  registra "== SEGURANCA (separacao da espera do host: teste $SEP_TEST, harness so de teste, teto da etapa $SEP_TIMEOUT s)"
  espera_vazia 30 || { registra "G16T: GPU nao ficou vazia: janela encerrada"; exit 4; }
  rest_sep=$((DEADLINE_GLOBAL - $(now))); [ "$rest_sep" -ge 30 ] || { registra "G16T: SEM PROVA, restam $rest_sep s do teto (separacao)"; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }
  define_etapa "$SEP_TIMEOUT"
  out="$BRUTO/separacao.out"
  lanca_lastro_teste STAGE "$BIN_SEP" "$SEP_TEST" "$BRUTO/separacao" > "$out" 2>&1 || { registra "G16T: SEM PROVA, the stage deadline expired before launch (separacao): the binary was not started"; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "G16T separacao: teste rc=$rc"
  v=$(veredito_seguranca "$out" "$rc" 1 "$SEP_FILTERED")
  [ "$v" != OK ] || grep -q 'gpu(Sum) us: ' "$out" || { registra "G16T separacao: o teste nao imprimiu as medidas (nao rodou o harness)"; v=FALHA; }
  registra "G16T separacao veredito: $v"
  if [ "$v" != OK ]; then SEG_FINAL=FALHA; RC=3; VEREDITO_FINAL="SEM PROVA"; registra "G16T: a separacao falhou: janela SEM PROVA, as medidas de desempenho nao rodam"; fi
}
estagio_integra() {
  local arg=$TESTE_INTEGRA max=$TETO out rc v sonda npedidos=$NPED rest_int
  registra "== eventos CUDA por kernel do S3 (LASTRO_ENCADEIA=on, LASTRO_EVENT_PROFILE off, on e queue, vias ref, sem, com e fila, teste $arg), teto da etapa $max s"
  espera_vazia 30 || { registra "G16T: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$max"
  rest_int=$(remaining); [ "$rest_int" -ge 60 ] || { registra "G16T: SEM PROVA, restam $rest_int s do teto"; RC=3; VEREDITO_FINAL="SEM PROVA"; return; }
  local pref="$SAIDA/g16t"; out="$BRUTO/g16t.out"; sonda="$BRUTO/sonda-g16t.txt"
  ( while :; do nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null; sleep 1; done ) > "$sonda" 2>/dev/null &
  SONDA_PID=$!
  lanca_lastro_teste STAGE "$BINL" "$arg" "$pref" > "$out" 2>&1 || { registra "G16T: SEM PROVA, the stage deadline expired before launch (eventos): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; return; }
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta   # sondador e qualquer resto; confirma o termino antes de seguir (falha = interrompe a janela)
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "G16T: teste rc=$rc"
  v=$(veredito_lastro "$out" "$rc")
  if i6_lastro "$sonda"; then registra "I6 G16T: processo g16t_integra apareceu na lista de processos de computacao da placa"; else registra "I6 G16T: o processo do teste NAO apareceu na lista da placa"; [ "$v" != VALIDO ] || v="SEM PROVA"; fi
  if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos" "$MODO_TESTE" "$STRIDE"; then registra "G16T: as tabelas faltam ou nao tem os $npedidos pedidos"; v="SEM PROVA"; fi
  registra "G16T veredito: $v"
  VEREDITO_FINAL=$v
  [ "$v" = VALIDO ] || RC=3
}

estagio_seguranca
[ "$SEG_FINAL" = OK ] && estagio_integra
registra "FIM $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio) rc=$RC"; FIM_REGISTRADO=1
# o saneamento do log e feito no saida (EXIT), em qualquer caminho de saida
exit $RC
