#!/usr/bin/env bash
# Roteiro da janela G5 (RTX 5090): Lastro (G4e) e llama.cpp (G4f v5) no MESMO envelope. Criterio: CRITERIO.md ao lado, congelado por CONGELADO.sha256.
# Roda NO computador da 5090, a partir de QUALQUER pasta. Dois modos:
#   janela-g5.sh preflight   conferencia previa SEM GPU (hashes, identidade, parse do llama-server, sha do GGUF, memoria). Cria G5_SAIDA e o marcador .preflight-ok.
#   janela-g5.sh janela      DENTRO do envelope do Strata (o envelope ja parou o Strata e confirmou a GPU livre). Repete so o que e barato, mede, nunca religa o Strata.
# Ambiente (arquivo G5_ENV, local e fora do git, com LASTRO_GPU_UUID e GROOT_GGUF; ver g5.env.exemplo):
#   G5_ENV=<arquivo de ambiente>   G5_SAIDA=<pasta de saida: NOVA no preflight, existente (do preflight) na janela>
#   G5_PERFIS="base p3" (opcional, padrao)   G5_TETO=<s> (opcional: teto unico, inteiro ate 2100; padrao 2100)
# Uma execucao por perfil e por pasta de saida: o log e as tabelas nao podem existir. Nada e apagado. Nenhum UUID/IP/caminho pessoal vai ao log.
set -u; set -C
MODO=${1:-}; case $MODO in preflight|janela) ;; *) echo "uso: janela-g5.sh preflight|janela" >&2; exit 2;; esac
ENVF=${G5_ENV:?defina G5_ENV}
SAIDA=${G5_SAIDA:?defina G5_SAIDA}
PERFIS=${G5_PERFIS:-base p3}
TETO=${G5_TETO-2100}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G5_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID no arquivo de ambiente}
GROOT=${GROOT_GGUF:-}
CUDA_HOME_=${G5_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)          # copia do repositorio no computador da 5090
G5=$(cd "$RAIZ/.." && pwd)                # pasta do preparo (contem lastro-rust/, llama.cpp/, llama-build-.../)
CRITERIO="$AQUI/CRITERIO.md"
ANALISA="$AQUI/../G4F-MEDIDA-LLAMACPP-20261115/analisa-g4f.py"
BUILD="$G5/llama-build-g4f-sm120"; BIN="$BUILD/bin/llama-server"; SRC="$G5/llama.cpp"
BINL="$RAIZ/rust/moe-rt/target/release/deps/fechamento_g4e-2ec20b8f547cbad1"
CALIB="$RAIZ/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
DUMPS=${LASTRO_TESTES_DIR:-${HOME:?}/.cache/lastro-testes}
COMMIT_OK=0893ec98f5eafad36a43a72cd1c3723d72b0d03a
GGUF_SHA=7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
if [ "$MODO" = preflight ]; then LOG="$SAIDA/preflight-g5.log"; else LOG="$SAIDA/janela-g5.log"; fi; BRUTO="$SAIDA/bruto"
TETO_MAX=2100
SERVIDOR_PID=; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; FIM_REGISTRADO=; LOG_MEU=; RC=0

limpa() { sed -E -e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' -e 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' -e 's#/home/[^/ ]+#/<home>#g' -e 's#/Users/[^/ ]+#/<home>#g' \
  -e "s/$(hostname 2>/dev/null | sed 's/[^A-Za-z0-9_-]//g' | grep . || echo __sem_host__)/<host>/g"; }
registra() { if [ "${LOG_MEU:-}" = 1 ]; then echo "$*" | limpa | tee -a "$LOG"; else echo "$*" | limpa; fi; }   # so escreve no log que ESTA execucao criou (LOG_MEU=1)
recusa() { registra "RECUSADO: $*"; exit 2; }
trap saida EXIT
trap 'exit 143' INT TERM HUP

# --- blocos testaveis isoladamente (test-janela-g5.sh) ---
#FUNC-INICIO
COMUM=(-t 8 -np 1 -c 32768 -lm none --no-webui --host 127.0.0.1 --fit on --fit-target 1280 -lv 4)
ARGS_S1=(--cache-type-k f32 --cache-type-v f32 -b 2048 -ub 512)
ARGS_S3=(--cache-type-k f16 --cache-type-v f16 -b 2048 -ub 512)
ARGS_S2=(--cache-type-k f32 --cache-type-v f32 -b 2 -ub 1)
CMAKE_ESPERADO=(CMAKE_BUILD_TYPE=Release CMAKE_CUDA_ARCHITECTURES=120 GGML_CUDA=ON GGML_NATIVE=ON GGML_LLAMAFILE=ON GGML_CPU_REPACK=ON GGML_CUDA_FA=ON GGML_CUDA_GRAPHS=ON LLAMA_CURL=OFF CMAKE_C_FLAGS= CMAKE_CXX_FLAGS= CMAKE_CUDA_FLAGS=)
confere_parse() {  # $1 = rotulo da serie, demais = argumentos proprios da serie
  local s=$1 out prc; shift
  out=$(CUDA_VISIBLE_DEVICES= timeout "${LASTRO_G4F_TIMEOUT_PARSE:-60}" "$BIN" -m "$GROOT" "${COMUM[@]}" --port 1 "$@" --version 2>&1 < /dev/null); prc=$?
  [ "$prc" = 0 ] || recusa "parse $s: rc=$prc $(echo "$out" | grep -iE 'error|invalid' | head -n1 | limpa)"
  echo "$out" | grep -q '^version: ' || recusa "parse $s: saida sem linha 'version:' $(echo "$out" | grep -iE 'error|invalid' | head -n1 | limpa)"
  registra "parse $s: ok"
}
confere_i6() {  # I6: o PID do servidor subido por este roteiro esta na lista de processos de computacao da placa $UUID e a VRAM esta acima da base B
  local l v; l=$(nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null) || return 1
  echo "$l" | awk -F, -v p="$1" '$1+0 == p {f=1} END {exit !f}' || return 1
  v=$(vram); [ "${v:-0}" -gt "$BASE_MIB" ] 2>/dev/null
}
i6_lastro() { grep -q 'fechamento_g4e' "$1" 2>/dev/null; }   # $1 = arquivo do sondador (nomes da lista de processos)
confere_bin() {  # o binario executado e o llama-server do build conferido
  [ "$(realpath -e -- "$BIN" 2>/dev/null)" = "$(realpath -e -- "$BUILD/bin/llama-server" 2>/dev/null)" ] || recusa "BIN nao e o bin/llama-server do build conferido"
}
confere_cmake() {  # $1 = CMakeCache.txt; I2 com valores esperados literais
  local par k e v
  for par in "${CMAKE_ESPERADO[@]}"; do
    k=${par%%=*}; e=${par#*=}; v=$(grep -m1 "^$k:" "$1" 2>/dev/null | cut -d= -f2-)
    [ "$v" = "$e" ] || recusa "I2: $k='$v' esperado '$e'"
  done
}
confere_placa() {  # $1 = "nome, capacidade, memoria MiB" (nvidia-smi --query-gpu=name,compute_cap,memory.total, nounits)
  echo "$1" | grep -Eq 'RTX 5090, 12\.0, [0-9]+$' && [ "${1##*, }" -ge 30000 ]
}
confere_vazia() {  # $1 = saida de --query-compute-apps: so espaco = vazia
  [ -z "$(printf '%s' "$1" | tr -d '[:space:]')" ]
}
veredito_lastro() {  # $1 = saida do teste, $2 = rc
  if grep -q '^VEREDITO: REPROVA' "$1"; then echo REPROVA; return; fi
  if [ "$2" = 0 ] && grep -q '^VEREDITO: PASSA' "$1" && ! grep -qE 'VRAM-VIOLACAO|IGNORADO|^VEREDITO: SEM PROVA' "$1"; then echo VALIDO; else echo "SEM PROVA"; fi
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
derruba() {  # encerra TUDO que este roteiro subiu (servidor, sondador, teste do Lastro e descendentes) e confirma; retorna 1 se algo sobreviveu (identificadores PRESERVADOS, sem wait)
  local j lista=""
  for j in $(jobs -p); do lista="$lista $j $(descendentes "$j")"; done   # cobre a corrida entre criar o processo e registrar o PID
  for j in "$SERVIDOR_PID" "$SONDA_PID" "$LASTRO_PID"; do [ -n "$j" ] && lista="$lista $j $(descendentes "$j")"; done
  lista="$lista $LASTRO_ARVORE"
  if ! mata_lista $lista; then registra "ATENCAO: processo do roteiro sobreviveu ao encerramento (pids:$PENDENTES)"; return 1; fi
  for j in $(jobs -p) "$SERVIDOR_PID" "$SONDA_PID" "$LASTRO_PID"; do [ -n "$j" ] && wait "$j" 2>/dev/null; done
  SERVIDOR_PID=; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; PENDENTES=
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
lanca_lastro_teste() {  # $1 = teto, $2 = binario, $3 = teste, $4 = tabela de saida; usa UUID GROOT CALIB BASE_MIB DUMPS. A pasta de dumps conferida e passada ao teste; overrides herdados saem
  lanca_lastro "$1" env -u LASTRO_G4E_CTX -u LASTRO_G4E_KV -u G1_DUMP_P1 -u G1_DUMP_P2 -u G1_DUMP_P3 -u G1_DUMP_P4 -u LASTRO_DUMP_IR \
    -u LASTRO_G4D2_REF -u LASTRO_G4D2_CASOS -u LASTRO_G4D2_CALIB -u LASTRO_G4D2_TRAB -u LASTRO_G4D1_REF -u LASTRO_G4A_REF -u LASTRO_G4B_REF -u LASTRO_G4C_REF \
    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" LASTRO_G4E_CALIB_TSV="$CALIB" LASTRO_G4E_SAIDA="$4" \
    LASTRO_G4E_BASE_BYTES=$((BASE_MIB * 1048576)) LASTRO_TESTES_DIR="$DUMPS" "$2" "$3" --ignored --nocapture --test-threads=1
}
#FUNC-FIM

# --- configuracao comum aos dois modos ---
[[ "$TETO" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || { echo "RECUSADO: G5_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX)"; exit 2; }
for p in $PERFIS; do case $p in base|p3) ;; *) echo "RECUSADO: perfil '$p' invalido"; exit 2;; esac; done
if [ "$MODO" = preflight ]; then
  [ ! -e "$SAIDA" ] || { echo "RECUSADO: a pasta de saida ja existe (uma execucao por pasta)"; exit 2; }
  mkdir -p "$BRUTO" || exit 2
  : > "$LOG" || exit 2; LOG_MEU=1   # noclobber: so sucesso na CRIACAO de um arquivo novo torna o log meu
else
  [ -d "$SAIDA" ] && [ -f "$SAIDA/.preflight-ok" ] || { echo "RECUSADO: sem preflight (marcador ausente)"; exit 2; }
  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe (uma execucao por pasta de saida)"; exit 2; }
  : > "$LOG" || exit 2; LOG_MEU=1
fi
BRUTO=$(cd "$BRUTO" && pwd -P)
registra "modo: $MODO; perfis: $PERFIS; teto unico ${TETO} s"
[ -n "$GROOT" ] && [ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
for f in "$BIN" "$BINL"; do [ -f "$f" ] && [ -x "$f" ] || recusa "binario ausente ou nao executavel: $(basename "$f")"; done
[ -f "$CRITERIO" ] && [ -f "$ANALISA" ] && [ -f "$CALIB" ] || recusa "criterio, analisador ou calibracao ausente"
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere"
( cd "$G5" && sha256sum -c --quiet "$AQUI/IDENTIDADE-5090.sha256" ) >> "$LOG" 2>&1 || recusa "IDENTIDADE-5090.sha256 nao confere (binario ou biblioteca mudou)"
( cd "$DUMPS" && sha256sum -c --quiet "$RAIZ/qual-runs/G4E-FECHAMENTO-GPU-20261115/DUMP.sha256" ) >> "$LOG" 2>&1 || recusa "os dumps do G-1 nao conferem com DUMP.sha256 da G4e"
( cd "$DUMPS" && sha256sum -c --quiet "$RAIZ/qual-runs/G4F-MEDIDA-LLAMACPP-20261115/IDS.sha256" ) >> "$LOG" 2>&1 || recusa "os ids do G-1 nao conferem com IDS.sha256 da G4f"
python3 -I "$ANALISA" autoteste >> "$LOG" 2>&1 || recusa "autoteste do analisador falhou"
confere_bin
confere_cmake "$BUILD/CMakeCache.txt"
[ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" = "$COMMIT_OK" ] || recusa "I1: commit do llama.cpp diferente de $COMMIT_OK"
[ -z "$(git -C "$SRC" status --porcelain 2>/dev/null)" ] || recusa "I1: arvore do llama.cpp com alteracoes"
MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); [ "${MEM_KB:-0}" -ge $((24 * 1048576)) ] || recusa "memoria disponivel ${MEM_KB:-0} kB < 24 GiB"
registra "git HEAD (copia do repositorio): sem .git; conferido por CONGELADO.sha256"
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "I1/I2/I3/I4 ok: llama.cpp $COMMIT_OK limpa; chaves do CMakeCache (arquitetura 120); shas de llama-server, bibliotecas e fechamento_g4e conferem com IDENTIDADE-5090.sha256"
registra "I5 llama-server --version: $(CUDA_VISIBLE_DEVICES= "$BIN" --version 2>&1 | tr '\n' ' ' | limpa)"
if [ "$MODO" = preflight ]; then
  confere_parse S1 "${ARGS_S1[@]}"; confere_parse S3 "${ARGS_S3[@]}"; confere_parse S2 "${ARGS_S2[@]}"
  G=$(sha256sum "$GROOT" | cut -d' ' -f1); [ "$G" = "$GGUF_SHA" ] || recusa "I7: sha256 do GGUF diferente do G-1"
  registra "I7 groot: <dir>/$(basename "$GROOT") $(stat -c %s "$GROOT") bytes sha256 $G"
  { sha256sum "$CRITERIO" "${BASH_SOURCE[0]}"; } | cut -d' ' -f1 > "$SAIDA/.preflight-ok"
  registra "PREFLIGHT OK (nao usou GPU)"
  exit 0
fi
# modo janela: o marcador tem de ser do MESMO criterio e do MESMO roteiro
[ "$(sha256sum "$CRITERIO" "${BASH_SOURCE[0]}" | cut -d' ' -f1)" = "$(cat "$SAIDA/.preflight-ok")" ] || recusa "o preflight e de outro criterio ou roteiro"
confere_parse S1 "${ARGS_S1[@]}"; confere_parse S3 "${ARGS_S3[@]}"; confere_parse S2 "${ARGS_S2[@]}"   # barato (--version, sem GPU)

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
vram() { nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1; }
restante() { echo $((DEADLINE - $(date +%s))); }
porta_livre() { python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
define_etapa() {  # $1 = teto da etapa (s): o menor entre ele e o que resta do teto unico
  local r=$((DEADLINE_GLOBAL - $(date +%s))); [ "$1" -lt "$r" ] && r=$1; DEADLINE=$(( $(date +%s) + r ))
}
verdito=; LASTRO_BASE=nao-rodou

estagio_lastro() {  # $1 = perfil
  local P=$1 arg max out rc v sonda
  case $P in base) arg=gpu_g4e_fechamento; max=300;; p3) arg=gpu_g4e_p3; max=600;; esac
  registra "== L-$P (Lastro $arg), teto da etapa $max s"
  if [ "$P" = p3 ] && [ "$LASTRO_BASE" != VALIDO ]; then registra "L-p3: SEM PROVA, nao executado (L-base foi $LASTRO_BASE)"; RC=3; return; fi
  espera_vazia 30 || { registra "L-$P: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$max"
  [ "$(restante)" -ge 30 ] || { registra "L-$P: SEM PROVA, restam $(restante) s do teto unico"; RC=3; return; }
  local tsv="$SAIDA/lastro-$P.tsv"; out="$BRUTO/lastro-$P.out"; sonda="$BRUTO/sonda-$P.txt"
  ( while :; do nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null; sleep 1; done ) > "$sonda" 2>/dev/null &
  SONDA_PID=$!
  lanca_lastro_teste "$(restante)" "$BINL" "$arg" "$tsv" > "$out" 2>&1
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta   # sondador e qualquer resto; confirma o termino antes de seguir (falha = interrompe a janela)
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "L-$P: teste rc=$rc"
  v=$(veredito_lastro "$out" "$rc")
  if i6_lastro "$sonda"; then registra "I6 L-$P: processo fechamento_g4e apareceu na lista de processos de computacao da placa"; else registra "I6 L-$P: o processo do teste NAO apareceu na lista da placa"; [ "$v" != VALIDO ] || v="SEM PROVA"; fi
  registra "L-$P veredito: $v"
  [ "$P" = base ] && LASTRO_BASE=$v
  [ "$v" = VALIDO ] || RC=3
}

# uma serie do llama.cpp: $1 = id, $2 = quantidade de medidas, demais = argumentos da serie
serie() {
  local S=$1 N=$2; shift 2
  local PORTA t0 t code rest bruto="$BRUTO/servidor-$PERFIL_ATUAL-$S.log" seq descarta ids http wall rc v tmp
  if [ "$(restante)" -lt 60 ]; then registra "SEM PROVA $S: restam $(restante) s da etapa"; RC=3; return; fi
  registra "== serie $S ($PERFIL_ATUAL): ${COMUM[*]} $* (medidas: $N)"
  PORTA=$(porta_livre) || { registra "SEM PROVA $S: sem porta livre"; RC=3; return; }
  t0=$(date +%s%N)
  CUDA_VISIBLE_DEVICES=$UUID "$BIN" -m "$GROOT" "${COMUM[@]}" --port "$PORTA" "$@" > "$bruto" 2>&1 < /dev/null &
  SERVIDOR_PID=$!
  while :; do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$PORTA/health" 2>/dev/null)
    [ "$code" = 200 ] && break
    kill -0 "$SERVIDOR_PID" 2>/dev/null || { registra "SEM PROVA $S: o servidor saiu antes de ficar pronto"; grep -iE 'error|fail|fit' "$bruto" | head -n 15 | limpa | tee -a "$LOG" > /dev/null; RC=3; derruba_ou_aborta; return; }
    [ "$(restante)" -gt 20 ] || { registra "SEM PROVA $S: servidor nao ficou pronto dentro do teto"; RC=3; derruba_ou_aborta; return; }
    sleep 0.5
  done
  registra "carga $S: $(( ($(date +%s%N) - t0) / 1000000 )) ms; VRAM depois da carga menos B: $(( $(vram) - BASE_MIB )) MiB"
  grep -iE 'fit|offload|layers|buffer size|KV|n_ctx|flash|ggml_cuda_init|Device|n_batch|n_ubatch|model loaded|load' "$bruto" | head -n 300 | limpa | tee -a "$LOG" > /dev/null
  confere_i6 "$SERVIDOR_PID" || { registra "SEM PROVA $S: I6 o PID do servidor nao aparece na lista de processos de computacao da placa, ou a VRAM nao passou da base B"; RC=3; derruba_ou_aborta; return; }
  registra "I6 $S: PID do servidor na lista de processos de computacao da placa, VRAM acima da base B"
  for seq in $(seq 0 "$N"); do
    if [ "$seq" = 0 ]; then descarta=1; ids="$DUMPS/g1-p2/ids.txt"; else descarta=0; ids=$IDS_MEDIDA; fi
    rest=$(restante); [ "$rest" -gt 15 ] || { registra "SEM PROVA $S: teto estourado antes do pedido $seq"; RC=3; break; }
    python3 -I "$ANALISA" pedido "$ids" "$BRUTO/pedido-$PERFIL_ATUAL-$S-$seq.json" || { registra "SEM PROVA $S: pedido $seq nao montado"; RC=3; break; }
    t=$(date +%s%N)
    http=$(curl -sS --max-time "$((rest - 5))" -X POST -H 'Expect:' -H 'Content-Type: application/json' --data-binary "@$BRUTO/pedido-$PERFIL_ATUAL-$S-$seq.json" -o "$BRUTO/resp-$PERFIL_ATUAL-$S-$seq.json" -w '%{http_code}' "http://127.0.0.1:$PORTA/completion" 2> "$BRUTO/resp-$PERFIL_ATUAL-$S-$seq.err"); rc=$?
    wall=$(( ($(date +%s%N) - t) / 1000000 )); [ $rc = 0 ] || http="curl$rc"
    v=$(( $(vram) - BASE_MIB ))
    tmp=$(nvidia-smi -i "$UUID" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1)
    python3 -I "$ANALISA" linha --resp "$BRUTO/resp-$PERFIL_ATUAL-$S-$seq.json" --ids "$ids" --serie "$S" --perfil "$PERFIL_ATUAL" --seq "$seq" --descartado "$descarta" --wall-ms "$wall" --http "$http" --vram "$v" >> "$TSV" 2>> "$LOG" || { registra "SEM PROVA $S: analisador falhou no pedido $seq"; RC=3; break; }
    registra "$S pedido $seq ($([ $descarta = 1 ] && echo descartado-p2 || echo medido-$PERFIL_ATUAL)): http=$http parede=${wall} ms VRAM-menos-B=${v} MiB temp=${tmp} C"
    grep -qE "SEM_PROVA" <<< "$(tail -n 1 "$TSV")" && { registra "SEM PROVA $S: pedido $seq invalido: $(tail -n 1 "$TSV" | cut -f5)"; RC=3; break; }
  done
  derruba_ou_aborta
  registra "== fim da serie $S"
}
estagio_llama() {  # $1 = perfil
  local P=$1 max n1 n2 n3
  case $P in base) max=400; n1=5; n2=5; n3=5; IDS_MEDIDA="$DUMPS/g1-p2/ids.txt";; p3) max=600; n1=3; n2=2; n3=3; IDS_MEDIDA="$DUMPS/g1-p3/ids.txt";; esac
  PERFIL_ATUAL=$P; TSV="$SAIDA/llama-$P.tsv"
  registra "== C-$P (llama.cpp S1, S3, S2), teto da etapa $max s"
  espera_vazia 30 || { registra "C-$P: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$max"
  python3 -I "$ANALISA" cabecalho > "$TSV" 2>> "$LOG" || { registra "C-$P: nao consegui criar a tabela"; RC=3; return; }
  serie S1 "$n1" "${ARGS_S1[@]}"
  serie S3 "$n3" "${ARGS_S3[@]}"
  serie S2 "$n2" "${ARGS_S2[@]}"
  registra "resumo C-$P (MEDIDO ou SEM PROVA por serie; estatistica so de serie completa):"
  python3 -I "$ANALISA" resumo "$TSV" "$P" "S1=$n1,S3=$n3,S2=$n2" 2>&1 | limpa | tee -a "$LOG"
}

for P in $PERFIS; do
  estagio_lastro "$P"
  estagio_llama "$P"
done
registra "FIM $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio) rc=$RC"; FIM_REGISTRADO=1
# o saneamento do log e feito no saida (EXIT), em qualquer caminho de saida
exit $RC
