#!/usr/bin/env bash
# Roteiro da janela G16 / JANELA 1 (RTX 5090): so MICROBENCH (nao toca o motor): 4 estagios, um processo por estagio (isolados, gdn, cauda, token), no envelope do Strata.
# Criterio: CRITERIO.md ao lado, congelado por CONGELADO.sha256. Roda NO computador da 5090, a partir de QUALQUER pasta. Dois modos:
#   janela-g16.sh preflight   conferencia previa SEM GPU (hashes, binario, sha do GGUF, memoria, ambiente limpo). Cria G16_SAIDA e o marcador .preflight-ok.
#   janela-g16.sh janela      DENTRO do envelope do Strata (o envelope ja parou o Strata e confirmou a GPU livre). Mede, nunca religa o Strata.
# Ambiente (arquivo G16_ENV, local e fora do git, com LASTRO_GPU_UUID e GROOT_GGUF; ver g16.env.exemplo):
#   G16_ENV=<arquivo de ambiente>   G16_SAIDA=<pasta de saida: NOVA no preflight, existente (do preflight) na janela>
#   G16_ESTAGIOS="isolados gdn cauda token" (opcional, padrao)   G16_TETO=<s> (opcional: teto unico, inteiro ate 1200; padrao 1200)
# Uma execucao por pasta de saida: o log, as tabelas e a validade nao podem existir. Nada e apagado. Nenhum UUID/IP/caminho pessoal vai ao log.
set -u; set -C
MODO=${1:-}; case $MODO in preflight|janela) ;; *) echo "uso: janela-g16.sh preflight|janela" >&2; exit 2;; esac
ENVF=${G16_ENV:?defina G16_ENV}
SAIDA=${G16_SAIDA:?defina G16_SAIDA}
ESTAGIOS=${G16_ESTAGIOS:-isolados gdn cauda token}
TETO=${G16_TETO-1200}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G16_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID no arquivo de ambiente}
GROOT=${GROOT_GGUF:-}
CUDA_HOME_=${G16_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)          # copia do repositorio no computador da 5090
CRITERIO="$AQUI/CRITERIO.md"
DEPS="${CARGO_TARGET_DIR:-$RAIZ/rust/moe-rt/target}/release/deps"
GGUF_SHA=7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
if [ "$MODO" = preflight ]; then LOG="$SAIDA/preflight-g16.log"; else LOG="$SAIDA/janela-g16.log"; fi; BRUTO="$SAIDA/bruto"
TETO_MAX=1200
SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; FIM_REGISTRADO=; LOG_MEU=; RC=0
V_ISOLADOS=nao-rodou; V_GDN=nao-rodou; V_CAUDA=nao-rodou; V_TOKEN=nao-rodou

limpa() { sed -E -e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' -e 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' -e 's#/home/[^/ ]+#/<home>#g' -e 's#/Users/[^/ ]+#/<home>#g' \
  -e "s/$(hostname 2>/dev/null | sed 's/[^A-Za-z0-9_-]//g' | grep . || echo __sem_host__)/<host>/g"; }
registra() { if [ "${LOG_MEU:-}" = 1 ]; then echo "$*" | limpa | tee -a "$LOG"; else echo "$*" | limpa; fi; }   # so escreve no log que ESTA execucao criou (LOG_MEU=1)
recusa() { registra "RECUSADO: $*"; exit 2; }
trap saida EXIT
trap 'exit 143' INT TERM HUP

# --- blocos testaveis isoladamente (test-janela-g16.sh e o autoteste do analisador) ---
#FUNC-INICIO
VARS_CHAVE="LASTRO_GEMV LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE LASTRO_RASCUNHO LASTRO_CACHE LASTRO_CACHE_FIOS LASTRO_LANC"
i6_micro() { grep -q 'microbench_g16' "$1" 2>/dev/null; }   # $1 = arquivo do sondador (nomes da lista de processos)
confere_placa() {  # $1 = "nome, capacidade, memoria MiB" (nvidia-smi --query-gpu=name,compute_cap,memory.total, nounits)
  echo "$1" | grep -Eq 'RTX 5090, 12\.0, [0-9]+$' && [ "${1##*, }" -ge 30000 ]
}
confere_vazia() {  # $1 = saida de --query-compute-apps: so espaco = vazia
  [ -z "$(printf '%s' "$1" | tr -d '[:space:]')" ]
}
ambiente_limpo() {  # nenhuma das variaveis de chave do motor definida no ambiente do roteiro (o microbench chama os kernels direto)
  local v; for v in $VARS_CHAVE; do [ -z "${!v+x}" ] || return 1; done
}
acha_binario() {  # $1 = pasta deps: exatamente UM executavel microbench_g16-<hash> sem extensao; imprime o caminho
  local f n=0 achado=
  for f in "$1"/microbench_g16-*; do
    case ${f##*/} in *.*) continue;; esac
    [ -f "$f" ] && [ -x "$f" ] || continue
    n=$((n+1)); achado=$f
  done
  [ "$n" = 1 ] || return 1
  printf '%s\n' "$achado"
}
veredito_micro() {  # $1 = saida do teste, $2 = rc ("GRAFO-INDISPONIVEL" e resultado explicito, nao invalida o estagio)
  if grep -q '^VEREDITO: REPROVA' "$1"; then echo REPROVA; return; fi
  if [ "$2" = 0 ] && grep -q '^VEREDITO: PASSA' "$1" && ! grep -qE 'IGNORADO|^VEREDITO: SEM PROVA' "$1"; then echo VALIDO; else echo "SEM PROVA"; fi
}
tabelas_micro() {  # $1 = prefixo (<saida>/<estagio>): as duas tabelas existem, tem cabecalho e dados (>= 2 linhas)
  local t; for t in tsv resumo.tsv; do [ -s "$1.$t" ] && [ "$(wc -l < "$1.$t")" -ge 2 ] || return 1; done
}
calcula_estado() {  # $1 = rc, $2 = chaves_ambiente, $3 a $6 = vereditos (isolados, gdn, cauda, token): VALIDA so com rc 0, ambiente limpo e os quatro VALIDO
  [ "$1" = 0 ] && [ "$2" = limpo ] && [ "$3" = VALIDO ] && [ "$4" = VALIDO ] && [ "$5" = VALIDO ] && [ "$6" = VALIDO ] && echo VALIDA || echo INVALIDA
}
escreve_validade() {  # $1 = pasta, $2 = estado, $3 = rc, $4 = chaves_ambiente, $5 a $8 = vereditos (isolados, gdn, cauda, token); arquivo novo, nunca sobrescreve
  local e t h f
  { echo "G16-VALIDADE v1"; echo "estado=$2"; echo "rc=$3"; echo "chaves_ambiente=$4"
    echo "veredito_isolados=$5"; echo "veredito_gdn=$6"; echo "veredito_cauda=$7"; echo "veredito_token=$8"
    for e in isolados gdn cauda token; do for t in tsv resumo; do
      if [ "$t" = tsv ]; then f="$1/$e.tsv"; else f="$1/$e.resumo.tsv"; fi
      if [ -f "$f" ]; then h=$(sha256sum "$f" | cut -d' ' -f1); else h=ausente; fi
      echo "${e}_${t}_sha256=$h"
    done; done
    echo "FIM-VALIDADE"; } > "$1/validade-g16.txt"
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
lanca_micro() {  # $1 = teto, $2 = binario, $3 = estagio, $4 = prefixo das tabelas; usa UUID GROOT. Nenhuma chave de motor e fixada nem herdada; saidas de outras unidades herdadas saem.
  lanca_lastro "$1" env -u LASTRO_GEMV -u LASTRO_GEMV_EXPERT -u LASTRO_EXPERTS_GRADE -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_LANC \
    -u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA -u LASTRO_G10_SAIDA -u LASTRO_G11_SAIDA -u LASTRO_G12_SAIDA -u LASTRO_G13_SAIDA -u LASTRO_G13_MICRO_SAIDA -u LASTRO_G14_SAIDA -u LASTRO_G15_SAIDA -u LASTRO_G4E_SAIDA \
    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1 GROOT_GGUF="$GROOT" LASTRO_G16_MICRO_SAIDA="$4" "$2" "gpu_g16_$3" --exact --ignored --nocapture --test-threads=1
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
  # evidencia FINAL de validade da MESMA execucao (so no modo janela, depois dos estagios, encerramento e saneamento; arquivo novo, nunca sobrescreve):
  # o analisador so usa a janela se o estado for VALIDA e se os hashes batem com as tabelas lidas
  if [ "${LOG_MEU:-}" = 1 ] && [ "${MODO:-}" = janela ] && [ -d "${SAIDA:-/nao}" ]; then
    escreve_validade "$SAIDA" "$(calcula_estado "$rc" limpo "$V_ISOLADOS" "$V_GDN" "$V_CAUDA" "$V_TOKEN")" "$rc" limpo "$V_ISOLADOS" "$V_GDN" "$V_CAUDA" "$V_TOKEN" 2>/dev/null
  fi
  exit $rc
}
#FUNC-FIM

# --- configuracao comum aos dois modos ---
[[ "$TETO" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || { echo "RECUSADO: G16_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX)"; exit 2; }
for p in $ESTAGIOS; do case $p in isolados|gdn|cauda|token) ;; *) echo "RECUSADO: estagio '$p' invalido"; exit 2;; esac; done
ambiente_limpo || { echo "RECUSADO: uma variavel de chave do motor ($VARS_CHAVE) esta definida no ambiente; o microbench chama os kernels direto"; exit 2; }
if [ "$MODO" = preflight ]; then
  [ ! -e "$SAIDA" ] || { echo "RECUSADO: a pasta de saida ja existe (uma execucao por pasta)"; exit 2; }
  mkdir -p "$BRUTO" || exit 2
  : > "$LOG" || exit 2; LOG_MEU=1   # noclobber: so sucesso na CRIACAO de um arquivo novo torna o log meu
else
  [ -d "$SAIDA" ] && [ -f "$SAIDA/.preflight-ok" ] || { echo "RECUSADO: sem preflight (marcador ausente)"; exit 2; }
  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe (uma execucao por pasta de saida)"; exit 2; }
  [ ! -e "$SAIDA/validade-g16.txt" ] || { echo "RECUSADO: validade-g16.txt ja existe (uma execucao por pasta de saida)"; exit 2; }
  : > "$LOG" || exit 2; LOG_MEU=1
fi
BRUTO=$(cd "$BRUTO" && pwd -P)
registra "modo: $MODO; estagios: $ESTAGIOS; teto unico ${TETO} s"
[ -n "$GROOT" ] && [ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
BINL=$(acha_binario "$DEPS") || recusa "binario microbench_g16 ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test microbench_g16)"
[ -f "$CRITERIO" ] || recusa "criterio ausente"
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere (fonte, teste, criterio ou roteiro mudou)"
MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); [ "${MEM_KB:-0}" -ge $((24 * 1048576)) ] || recusa "memoria disponivel ${MEM_KB:-0} kB < 24 GiB"
BIN_SHA=$(sha256sum "$BINL" | cut -d' ' -f1)
registra "git HEAD (copia do repositorio): sem .git; conferido por CONGELADO.sha256"
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "binario microbench_g16 sha256: $BIN_SHA"
if [ "$MODO" = preflight ]; then
  G=$(sha256sum "$GROOT" | cut -d' ' -f1); [ "$G" = "$GGUF_SHA" ] || recusa "I7: sha256 do GGUF diferente do G-1"
  registra "I7 groot: <dir>/$(basename "$GROOT") $(stat -c %s "$GROOT") bytes sha256 $G"
  { sha256sum "$CRITERIO" "${BASH_SOURCE[0]}" | cut -d' ' -f1; echo "$BIN_SHA"; } > "$SAIDA/.preflight-ok"
  registra "PREFLIGHT OK (nao usou GPU)"
  exit 0
fi
# modo janela: o marcador tem de ser do MESMO criterio, do MESMO roteiro e do MESMO binario
[ "$({ sha256sum "$CRITERIO" "${BASH_SOURCE[0]}" | cut -d' ' -f1; echo "$BIN_SHA"; })" = "$(cat "$SAIDA/.preflight-ok")" ] || recusa "o preflight e de outro criterio, roteiro ou binario"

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
poe_veredito() {  # $1 = estagio, $2 = veredito
  case $1 in isolados) V_ISOLADOS=$2;; gdn) V_GDN=$2;; cauda) V_CAUDA=$2;; token) V_TOKEN=$2;; esac
}

estagio_micro() {  # $1 = isolados | gdn | cauda | token: um processo por estagio
  local E=$1 max out rc v sonda pref="$SAIDA/$1"
  case $E in isolados) max=300;; gdn) max=300;; cauda) max=300;; token) max=400;; esac
  registra "== G16-$E (microbench gpu_g16_$E), teto da etapa $max s"
  espera_vazia 30 || { registra "G16-$E: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$max"
  [ "$(restante)" -ge 60 ] || { registra "G16-$E: SEM PROVA, restam $(restante) s do teto unico"; poe_veredito "$E" "SEM PROVA"; RC=3; return; }
  out="$BRUTO/$E.out"; sonda="$BRUTO/sonda-$E.txt"
  ( while :; do nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null; sleep 1; done ) > "$sonda" 2>/dev/null &
  SONDA_PID=$!
  lanca_micro "$(restante)" "$BINL" "$E" "$pref" > "$out" 2>&1
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta   # sondador e qualquer resto; confirma o termino antes de seguir (falha = interrompe a janela)
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "G16-$E: teste rc=$rc"
  v=$(veredito_micro "$out" "$rc")
  if i6_micro "$sonda"; then registra "I6 G16-$E: processo microbench_g16 apareceu na lista de processos de computacao da placa"; else registra "I6 G16-$E: o processo do teste NAO apareceu na lista da placa"; [ "$v" != VALIDO ] || v="SEM PROVA"; fi
  if [ "$v" = VALIDO ] && ! tabelas_micro "$pref"; then registra "G16-$E: as duas tabelas faltam ou estao vazias"; v="SEM PROVA"; fi
  registra "G16-$E veredito: $v"
  poe_veredito "$E" "$v"
  [ "$v" = VALIDO ] || RC=3
}

for E in $ESTAGIOS; do
  estagio_micro "$E"
done
registra "FIM $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio) rc=$RC"; FIM_REGISTRADO=1
# o saneamento do log e a validade sao feitos no saida (EXIT), em qualquer caminho de saida
exit $RC
