#!/usr/bin/env bash
# Roteiro da janela B (RTX 5090): copia dos experts do cache (chave LASTRO_CACHE ref|paralelo). DUAS etapas na MESMA janela do envelope do Strata: (1) o teste gpu_b_integra (cache_integra: modelo completo do Groot, 4 prompts, ref e paralelo na mesma execucao; denso, experts, agrupamento e rascunho no padrao nos dois modos, mais as contagens de G1 por token do prefill em p2, p4 e p3): e a etapa que DECIDE; (2) os testes de GPU de cache_copia_gpu (copia do dispositivo CUDA em ref e paralelo, 3 testes): so RELATO, a falha dele nao invalida a etapa 1. Criterio: CRITERIO.md ao lado, congelado por CONGELADO.sha256.
# Roda NO computador da 5090, a partir de QUALQUER pasta. Dois modos:
#   janela-b.sh preflight   conferencia previa SEM GPU (hashes, binario, dumps, sha do GGUF, memoria). Cria B_SAIDA e o marcador .preflight-ok.
#   janela-b.sh janela      DENTRO do envelope do Strata (o envelope ja parou o Strata e confirmou a GPU livre). Repete so o que e barato, mede, nunca religa o Strata.
# Ambiente (arquivo B_ENV, local e fora do git, com LASTRO_GPU_UUID e GROOT_GGUF; ver b.env.exemplo):
#   B_ENV=<arquivo de ambiente>   B_SAIDA=<pasta de saida: NOVA no preflight, existente (do preflight) na janela>
#   B_TETO=<s> (opcional: teto unico das duas etapas, inteiro ate 1500; padrao 1200)
# Uma execucao por pasta de saida: o log, as tabelas e validade-b.txt nao podem existir . Nada e apagado. Nenhum UUID/IP/caminho pessoal vai ao log.
set -u; set -C
MODO=${1:-}; case $MODO in preflight|janela) ;; *) echo "uso: janela-b.sh preflight|janela" >&2; exit 2;; esac
ENVF=${B_ENV:?defina B_ENV}
SAIDA=${B_SAIDA:?defina B_SAIDA}
TETO=${B_TETO-1200}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: B_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID no arquivo de ambiente}
GROOT=${GROOT_GGUF:-}
CUDA_HOME_=${B_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)          # copia do repositorio no computador da 5090
CRITERIO="$AQUI/CRITERIO.md"
DEPS="${CARGO_TARGET_DIR:-$RAIZ/rust/moe-rt/target}/release/deps"
CALIB="$RAIZ/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
DUMPS=${LASTRO_TESTES_DIR:-${HOME:?}/.cache/lastro-testes}
DUMP_SHA="$AQUI/DUMP-B.sha256"   # os dumps p1, p2, p3 e p4 do G-1 (a G4e so cobria p2 e p3)
GGUF_SHA=7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
if [ "$MODO" = preflight ]; then LOG="$SAIDA/preflight-b.log"; else LOG="$SAIDA/janela-b.log"; fi; BRUTO="$SAIDA/bruto"
TETO_MAX=1500
TETO_UNIT=60
UNIT_ESTADO=AUSENTE; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; FIM_REGISTRADO=; LOG_MEU=; RC=0; VEREDITO_FINAL=

limpa() { sed -E -e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' -e 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' -e 's#/home/[^/ ]+#/<home>#g' -e 's#/Users/[^/ ]+#/<home>#g' \
  -e "s/$(hostname 2>/dev/null | sed 's/[^A-Za-z0-9_-]//g' | grep . || echo __sem_host__)/<host>/g"; }
registra() { if [ "${LOG_MEU:-}" = 1 ]; then echo "$*" | limpa | tee -a "$LOG"; else echo "$*" | limpa; fi; }   # so escreve no log que ESTA execucao criou (LOG_MEU=1)
recusa() { registra "RECUSADO: $*"; exit 2; }
trap saida EXIT
trap 'exit 143' INT TERM HUP

# --- blocos testaveis isoladamente (test-janela-b.sh) ---
#FUNC-INICIO
i6_lastro() { grep -q 'cache_integra' "$1" 2>/dev/null; }   # $1 = arquivo do sondador (nomes da lista de processos)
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
tabelas_ok() {  # $1 = prefixo (a): resumo e passos existem, tem cabecalho e dados (>= 2 linhas) e o resumo tem os $2 pedidos do roteiro (um logits_hash por pedido; coluna 5 = campo)
  local p=$1 esp=$2 t n
  for t in resumo passos; do [ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 2 ] || return 1; done
  n=$(awk -F'\t' 'NR>1 && $5=="logits_hash" {c++} END {print c+0}' "$p.resumo.tsv")
  [ "$n" = "$esp" ] || return 1
  # o teste registra, UMA vez cada, que o gemv denso e os experts ficaram em v2a, o agrupamento em grade, o rascunho em ref e a copia em 3 fios: so a copia dos experts muda entre os modos
  local k v; for k in chave_densa:v2a chave_experts:v2a chave_agrupamento:grade chave_rascunho:ref fios:3 contagens:6; do
    v=${k#*:}; k=${k%%:*}
    [ "$(awk -F'\t' -v k="$k" 'NR>1 && $5==k {c++; x=$6} END {print c+0 ":" x}' "$p.resumo.tsv")" = "1:$v" ] || return 1
  done
  # o pico de VRAM do processo existe UMA vez (um segundo registro sobrescreveria o primeiro na leitura) e a tabela de passos so tem pedidos de 1 a $esp
  [ "$(awk -F'\t' 'NR>1 && $5=="vram_pico_processo" {c++} END {print c+0}' "$p.resumo.tsv")" = 1 ] || return 1
  [ "$(awk -F'\t' -v e="$esp" 'NR>1 && ($1 !~ /^[0-9]+$/ || $1 < 1 || $1 > e) {c++} END {print c+0}' "$p.passos.tsv")" = 0 ] || return 1
  # as 6 contagens de G1 (p2, p4 e p3, ref e paralelo) existem UMA vez cada (o campo pedir_ms_token de cada uma)
  local c w; for c in p2 p4 p3; do for w in ref paralelo; do
    local f; for f in pedir_ms_token cache_bytes_transferidos copia_bytes_ref copia_bytes_paralelo; do
      [ "$(awk -F'\t' -v k="g1_${c}_${w}_$f" 'NR>1 && $5==k {n++} END {print n+0}' "$p.resumo.tsv")" = 1 ] || return 1
    done
  done; done
}
unit_ok() {  # $1 = saida do cache_copia_gpu: os 3 testes de GPU rodaram e passaram (nenhum ignorado em silencio)
  [ -s "$1" ] && grep -q '^running 3 tests$' "$1" && grep -q '^test result: ok\. 3 passed; 0 failed; 0 ignored' "$1" && ! grep -q 'IGNORADO' "$1"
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
    local est=INVALIDA; [ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && est=VALIDA
    { echo "B-VALIDADE v1"; echo "estado=$est"; echo "rc=$rc"; echo "veredito=${VEREDITO_FINAL:-ausente}"
      [ -f "$SAIDA/b.resumo.tsv" ] && echo "resumo_sha256=$(sha256sum "$SAIDA/b.resumo.tsv" | cut -d' ' -f1)"
      [ -f "$SAIDA/b.passos.tsv" ] && echo "passos_sha256=$(sha256sum "$SAIDA/b.passos.tsv" | cut -d' ' -f1)"
      echo "unit=${UNIT_ESTADO:-AUSENTE}"   # so relato: a falha dos testes de GPU de cache_copia_gpu NAO invalida a etapa que decide
      echo "FIM-VALIDADE"; } > "$SAIDA/validade-b.txt" 2>/dev/null
  fi
  exit $rc
}
lanca_lastro() {  # $1 = teto da etapa (s); demais = comando. `timeout --foreground` NAO cria grupo proprio: o teste fica no grupo do roteiro e o TERM/KILL do envelope no grupo o alcanca
  local teto=$1; shift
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
lanca_lastro_teste() {  # $1 = teto, $2 = binario, $3 = teste, $4 = prefixo das tabelas; usa UUID GROOT CALIB BASE_MIB DUMPS. A pasta de dumps conferida e passada ao teste; overrides herdados saem
  lanca_lastro "$1" env -u LASTRO_G4E_CTX -u LASTRO_G4E_KV -u LASTRO_G4E_SAIDA -u G1_DUMP_P1 -u G1_DUMP_P2 -u G1_DUMP_P3 -u G1_DUMP_P4 -u LASTRO_DUMP_IR \
    -u LASTRO_GEMV -u LASTRO_GEMV_EXPERT -u LASTRO_EXPERTS_GRADE -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA -u LASTRO_G10_SAIDA -u LASTRO_G11_SAIDA -u LASTRO_G12_SAIDA -u LASTRO_B_SAIDA -u LASTRO_G4D2_REF -u LASTRO_G4D2_CASOS -u LASTRO_G4D2_CALIB -u LASTRO_G4D2_TRAB -u LASTRO_G4D1_REF -u LASTRO_G4A_REF -u LASTRO_G4B_REF -u LASTRO_G4C_REF \
    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" LASTRO_G4E_CALIB_TSV="$CALIB" LASTRO_B_SAIDA="$4" \
    LASTRO_G4E_BASE_BYTES=$((BASE_MIB * 1048576)) LASTRO_TESTES_DIR="$DUMPS" "$2" "$3" --exact --ignored --nocapture --test-threads=1
}
lanca_lastro_unit() {  # $1 = teto, $2 = binario do cache_copia_gpu; usa UUID. Sem modelo, calibracao nem dumps; chaves herdadas saem
  lanca_lastro "$1" env -u LASTRO_GEMV -u LASTRO_GEMV_EXPERT -u LASTRO_EXPERTS_GRADE -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_DUMP_IR \
    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1 "$2" --ignored --nocapture --test-threads=1
}
#FUNC-FIM

# --- configuracao comum aos dois modos ---
[[ "$TETO" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || { echo "RECUSADO: B_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX)"; exit 2; }
if [ "$MODO" = preflight ]; then
  [ ! -e "$SAIDA" ] || { echo "RECUSADO: a pasta de saida ja existe (uma execucao por pasta)"; exit 2; }
  mkdir -p "$BRUTO" || exit 2
  : > "$LOG" || exit 2; LOG_MEU=1   # noclobber: so sucesso na CRIACAO de um arquivo novo torna o log meu
else
  [ -d "$SAIDA" ] && [ -f "$SAIDA/.preflight-ok" ] || { echo "RECUSADO: sem preflight (marcador ausente)"; exit 2; }
  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe (uma execucao por pasta de saida)"; exit 2; }
  [ ! -e "$SAIDA/validade-b.txt" ] || { echo "RECUSADO: validade-b.txt ja existe (uma execucao por pasta de saida)"; exit 2; }
  : > "$LOG" || exit 2; LOG_MEU=1
fi
BRUTO=$(cd "$BRUTO" && pwd -P)
registra "modo: $MODO; teto unico ${TETO} s"
[ -n "$GROOT" ] && [ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
BINL=$(acha_binario "$DEPS" cache_integra) || recusa "binario cache_integra ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test cache_integra --test cache_copia_gpu)"
BINU=$(acha_binario "$DEPS" cache_copia_gpu) || recusa "binario cache_copia_gpu ausente ou ambiguo em target/release/deps"
# o filtro usado na janela (--exact) tem de listar EXATAMENTE um teste no binario real (--list nao usa GPU); o cache_copia_gpu roda sem filtro (todos os --ignored) e unit_ok confere os 3
TESTE_INTEGRA=gpu_b_integra
N_LISTA=$("$BINL" "$TESTE_INTEGRA" --exact --ignored --list 2>/dev/null | grep -c ': test$')
[ "$N_LISTA" = 1 ] || recusa "o filtro $TESTE_INTEGRA lista $N_LISTA testes no binario cache_integra (esperado exatamente 1)"
[ -f "$CRITERIO" ] && [ -f "$CALIB" ] || recusa "criterio ou calibracao ausente"
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere (fonte, teste, criterio ou roteiro mudou)"
[ -f "$DUMP_SHA" ] || recusa "DUMP-B.sha256 ausente"
( cd "$DUMPS" && sha256sum -c --quiet "$DUMP_SHA" ) >> "$LOG" 2>&1 || recusa "os dumps do G-1 (p1, p2, p3, p4) nao conferem com DUMP-B.sha256"
MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); [ "${MEM_KB:-0}" -ge $((24 * 1048576)) ] || recusa "memoria disponivel ${MEM_KB:-0} kB < 24 GiB"
BIN_SHA=$(sha256sum "$BINL" | cut -d' ' -f1); BINU_SHA=$(sha256sum "$BINU" | cut -d' ' -f1)
registra "git HEAD (copia do repositorio): sem .git; conferido por CONGELADO.sha256"
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "binario cache_integra sha256: $BIN_SHA"
registra "binario cache_copia_gpu sha256: $BINU_SHA"
if [ "$MODO" = preflight ]; then
  G=$(sha256sum "$GROOT" | cut -d' ' -f1); [ "$G" = "$GGUF_SHA" ] || recusa "I7: sha256 do GGUF diferente do G-1"
  registra "I7 groot: <dir>/$(basename "$GROOT") $(stat -c %s "$GROOT") bytes sha256 $G"
  { sha256sum "$CRITERIO" "${BASH_SOURCE[0]}" | cut -d' ' -f1; echo "$BIN_SHA"; echo "$BINU_SHA"; } > "$SAIDA/.preflight-ok"
  registra "PREFLIGHT OK (nao usou GPU)"
  exit 0
fi
# modo janela: o marcador tem de ser do MESMO criterio, do MESMO roteiro e dos MESMOS binarios
[ "$({ sha256sum "$CRITERIO" "${BASH_SOURCE[0]}" | cut -d' ' -f1; echo "$BIN_SHA"; echo "$BINU_SHA"; })" = "$(cat "$SAIDA/.preflight-ok")" ] || recusa "o preflight e de outro criterio, roteiro ou binario"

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
[ "$BASE_MIB" -lt 1500 ] || recusa "base B ${BASE_MIB} MiB >= 1500 MiB: a GPU nao esta livre"
registra "base B (memoria usada sem processo de computacao): ${BASE_MIB} MiB"
INICIO=$(date +%s); DEADLINE_GLOBAL=$((INICIO + TETO)); DEADLINE=$DEADLINE_GLOBAL
registra "INICIO $(date +%T)"
restante() { echo $((DEADLINE - $(date +%s))); }
define_etapa() {  # $1 = teto da etapa (s): o menor entre ele e o que resta do teto unico
  local r=$((DEADLINE_GLOBAL - $(date +%s))); [ "$1" -lt "$r" ] && r=$1; DEADLINE=$(( $(date +%s) + r ))
}
estagio_integra() {
  local arg=$TESTE_INTEGRA max=$TETO out rc v sonda npedidos=21
  registra "== B (copia dos experts do cache, ref contra paralelo, teste $arg), teto da etapa $max s"
  espera_vazia 30 || { registra "B: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$max"
  [ "$(restante)" -ge 60 ] || { registra "B: SEM PROVA, restam $(restante) s do teto unico"; RC=3; VEREDITO_FINAL="SEM PROVA"; return; }
  local pref="$SAIDA/b"; out="$BRUTO/b.out"; sonda="$BRUTO/sonda-b.txt"
  ( while :; do nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null; sleep 1; done ) > "$sonda" 2>/dev/null &
  SONDA_PID=$!
  # reserva do teto para os testes de GPU de cache_copia_gpu (so relato): a etapa que decide usa o que resta menos TETO_UNIT
  local teto_integra=$(( $(restante) - TETO_UNIT )); [ "$teto_integra" -ge 60 ] || teto_integra=$(restante)
  lanca_lastro_teste "$teto_integra" "$BINL" "$arg" "$pref" > "$out" 2>&1
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta   # sondador e qualquer resto; confirma o termino antes de seguir (falha = interrompe a janela)
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "B: teste rc=$rc"
  v=$(veredito_lastro "$out" "$rc")
  if i6_lastro "$sonda"; then registra "I6 B: processo cache_integra apareceu na lista de processos de computacao da placa"; else registra "I6 B: o processo do teste NAO apareceu na lista da placa"; [ "$v" != VALIDO ] || v="SEM PROVA"; fi
  if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos"; then registra "B: as tabelas faltam ou nao tem os $npedidos pedidos"; v="SEM PROVA"; fi
  registra "B veredito: $v"
  VEREDITO_FINAL=$v
  [ "$v" = VALIDO ] || RC=3
}

estagio_unit() {  # so relato: nunca altera RC nem VEREDITO_FINAL. Sem sondador I6: os 3 testes duram poucos segundos (menos que o periodo de 1 s da sonda); a prova e a saida do proprio teste
  local out rc v
  registra "== B testes de GPU do cache_copia_gpu (copia ref contra paralelo), teto da etapa $TETO_UNIT s (so relato)"
  if ! espera_vazia 30; then registra "B unit: GPU nao ficou vazia: etapa pulada"; UNIT_ESTADO=AUSENTE; return; fi
  define_etapa "$TETO_UNIT"
  if [ "$(restante)" -lt 20 ]; then registra "B unit: restam $(restante) s do teto unico: etapa pulada"; UNIT_ESTADO=AUSENTE; return; fi
  out="$BRUTO/a-unit.out"
  lanca_lastro_unit "$(restante)" "$BINU" > "$out" 2>&1
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste unit nao confirmado encerrado (pids:$PENDENTES); janela interrompida"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "B unit: teste rc=$rc"
  if [ "$rc" = 0 ] && unit_ok "$out"; then v=VALIDO; else v="SEM PROVA"; fi
  registra "B unit veredito: $v (so relato)"
  if [ "$v" = VALIDO ]; then UNIT_ESTADO=VALIDO; else UNIT_ESTADO=FALHOU; fi
}

estagio_integra
estagio_unit
registra "FIM $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio) rc=$RC"; FIM_REGISTRADO=1
# o saneamento do log e feito no saida (EXIT), em qualquer caminho de saida
exit $RC
