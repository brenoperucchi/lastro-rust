#!/usr/bin/env bash
# Roteiro da janela G15 (RTX 5090): RE-PERFIL do Lastro com os PADROES NOVOS do motor (teste perfil_g15, modelo completo do Groot; rascunho fixo, copia paralela, nenhuma chave fixada nem herdada) e um braco de CONTROLE
# ref/ref (LASTRO_RASCUNHO=ref LASTRO_CACHE=ref, o comportamento da G14) na MESMA janela, no envelope do Strata. Criterio: CRITERIO.md ao lado, congelado por CONGELADO.sha256.
# Roda NO computador da 5090, a partir de QUALQUER pasta. Dois modos:
#   janela-g15.sh preflight   conferencia previa SEM GPU (hashes, binario, dumps, sha do GGUF, memoria). Cria G15_SAIDA e o marcador .preflight-ok.
#   janela-g15.sh janela      DENTRO do envelope do Strata (o envelope ja parou o Strata e confirmou a GPU livre). Repete so o que e barato, mede, nunca religa o Strata.
# Ambiente (arquivo G15_ENV, local e fora do git, com LASTRO_GPU_UUID e GROOT_GGUF; ver g15.env.exemplo):
#   G15_ENV=<arquivo de ambiente>   G15_SAIDA=<pasta de saida: NOVA no preflight, existente (do preflight) na janela>
#   G15_PERFIS="p2 c2 p4 c4 p3" (opcional, padrao; p* = principal, c* = controle)   G15_TETO=<s> (opcional: teto unico, inteiro ate 1200; padrao 1200)
# Uma execucao por perfil e por pasta de saida: o log e as tabelas nao podem existir. Nada e apagado. Nenhum UUID/IP/caminho pessoal vai ao log.
set -u; set -C
MODO=${1:-}; case $MODO in preflight|janela) ;; *) echo "uso: janela-g15.sh preflight|janela" >&2; exit 2;; esac
ENVF=${G15_ENV:?defina G15_ENV}
SAIDA=${G15_SAIDA:?defina G15_SAIDA}
PERFIS=${G15_PERFIS:-p2 c2 p4 c4 p3}
TETO=${G15_TETO-1200}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G15_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID no arquivo de ambiente}
GROOT=${GROOT_GGUF:-}
CUDA_HOME_=${G15_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)          # copia do repositorio no computador da 5090
CRITERIO="$AQUI/CRITERIO.md"
DEPS="${CARGO_TARGET_DIR:-$RAIZ/rust/moe-rt/target}/release/deps"
CALIB="$RAIZ/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
DUMP_SHA="$AQUI/DUMP-G15.sha256"   # os dumps p1, p2, p3 e p4 do G-1 (os mesmos hashes do DUMP-G13.sha256)
DUMPS=${LASTRO_TESTES_DIR:-${HOME:?}/.cache/lastro-testes}
GGUF_SHA=7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
if [ "$MODO" = preflight ]; then LOG="$SAIDA/preflight-g15.log"; else LOG="$SAIDA/janela-g15.log"; fi; BRUTO="$SAIDA/bruto"
TETO_MAX=1200
SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; FIM_REGISTRADO=; LOG_MEU=; RC=0

limpa() { sed -E -e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' -e 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' -e 's#/home/[^/ ]+#/<home>#g' -e 's#/Users/[^/ ]+#/<home>#g' \
  -e "s/$(hostname 2>/dev/null | sed 's/[^A-Za-z0-9_-]//g' | grep . || echo __sem_host__)/<host>/g"; }
registra() { if [ "${LOG_MEU:-}" = 1 ]; then echo "$*" | limpa | tee -a "$LOG"; else echo "$*" | limpa; fi; }   # so escreve no log que ESTA execucao criou (LOG_MEU=1)
recusa() { registra "RECUSADO: $*"; exit 2; }
trap saida EXIT
trap 'exit 143' INT TERM HUP

# --- blocos testaveis isoladamente (test-janela-g15.sh) ---
#FUNC-INICIO
i6_lastro() { grep -q 'perfil_g15' "$1" 2>/dev/null; }   # $1 = arquivo do sondador (nomes da lista de processos)
confere_placa() {  # $1 = "nome, capacidade, memoria MiB" (nvidia-smi --query-gpu=name,compute_cap,memory.total, nounits)
  echo "$1" | grep -Eq 'RTX 5090, 12\.0, [0-9]+$' && [ "${1##*, }" -ge 30000 ]
}
confere_vazia() {  # $1 = saida de --query-compute-apps: so espaco = vazia
  [ -z "$(printf '%s' "$1" | tr -d '[:space:]')" ]
}
acha_binario() {  # $1 = pasta deps: exatamente UM executavel perfil_g15-<hash> sem extensao; imprime o caminho
  local f n=0 achado=
  for f in "$1"/perfil_g15-*; do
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
tabelas_ok() {  # $1 = prefixo (perfil-<p> ou controle-<p>), $2 = pedidos esperados, $3 = braco (principal|controle): as tres tabelas existem, tem cabecalho e dados (>= 2 linhas) e o mesmo numero de pedidos no resumo que o roteiro
  local p=$1 esp=$2 br=${3:-principal} t n
  for t in fases lotes resumo; do [ -s "$p.$t.tsv" ] && [ "$(wc -l < "$p.$t.tsv")" -ge 2 ] || return 1; done
  n=$(awk -F'\t' 'NR>1 && $5=="logits_prefill_hash" {c++} END {print c+0}' "$p.resumo.tsv")
  [ "$n" = "$esp" ] || return 1
  # as CHAVES EFETIVAS registradas pelo teste (UMA linha cada) tem de ser as do braco: principal fixo/paralelo/3/v2a/v2a/grade/false; controle ref/ref/3/v2a/v2a/grade/false
  local k v rs=fixo cp=paralelo; [ "$br" = controle ] && { rs=ref; cp=ref; }
  for k in braco:$br rascunho_chave:$rs cache_chave:$cp cache_fios:3 gemv_chave:v2a gemv_expert_chave:v2a experts_grade_chave:grade experts_grade_explicita:false; do
    [ "$(awk -F'\t' -v k="${k%%:*}" 'NR>1 && $5==k {c++} END {print c+0}' "$p.resumo.tsv")" = 1 ] && [ "$(awk -F'\t' -v k="${k%%:*}" 'NR>1 && $5==k {print $6}' "$p.resumo.tsv")" = "${k##*:}" ] || return 1
  done
  # contadores de caminho: um registro por pedido de cada; experts() so pela grade (ref zero em todo pedido); rascunho e copia so no caminho do braco (o caminho que nao e o do braco fica em zero em todo pedido);
  # os numeros exatos por pedido sao conferidos pelo analisador
  local c; for c in experts_chamadas_grade experts_chamadas_ref rascunho_chamadas_ref rascunho_chamadas_fixo copia_pedacos_ref copia_pedacos_paralelo copia_divididos; do
    [ "$(awk -F'\t' -v k="$c" 'NR>1 && $5==k {c++} END {print c+0}' "$p.resumo.tsv")" = "$esp" ] || return 1
  done
  local zr=rascunho_chamadas_fixo zc=copia_pedacos_paralelo; [ "$br" = controle ] || { zr=rascunho_chamadas_ref; zc=copia_pedacos_ref; }
  for c in experts_chamadas_ref $zr $zc; do
    [ "$(awk -F'\t' -v k="$c" 'NR>1 && $5==k && $6!=0 {c++} END {print c+0}' "$p.resumo.tsv")" = 0 ] || return 1
  done
}
chaves_efetivas() {  # $1 = prefixo: imprime rascunho/copia/fios/denso/experts/agrupamento registrados, ou "ausente"
  local p=$1 k v out= ok=1
  for k in rascunho_chave cache_chave cache_fios gemv_chave gemv_expert_chave experts_grade_chave; do
    v=$(awk -F'\t' -v k="$k" 'NR>1 && $5==k {print $6}' "$p.resumo.tsv" 2>/dev/null | head -1)
    [ -n "$v" ] || ok=0; out="$out${out:+/}$v"
  done
  if [ "$ok" = 1 ]; then echo "$out"; else echo ausente; fi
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
  # o analisador so usa um perfil se o veredito dele for VALIDO e se os hashes batem com as tabelas lidas
  if [ "${LOG_MEU:-}" = 1 ] && [ "${MODO:-}" = janela ] && [ -d "${SAIDA:-/nao}" ]; then
    local est=INVALIDA estp=INVALIDA t pf ch=ausente chc=ausente pre
    for pf in p2 p4 p3; do [ -f "$SAIDA/perfil-$pf.resumo.tsv" ] && { ch=$(chaves_efetivas "$SAIDA/perfil-$pf"); break; }; done
    for pf in c2 c4; do [ -f "$SAIDA/controle-p${pf#c}.resumo.tsv" ] && { chc=$(chaves_efetivas "$SAIDA/controle-p${pf#c}"); break; }; done
    [ "${LASTRO_P2:-}" = VALIDO ] && [ "${LASTRO_P4:-}" = VALIDO ] && [ "${LASTRO_P3:-}" = VALIDO ] && [ "$ch" = fixo/paralelo/3/v2a/v2a/grade ] && estp=VALIDA
    [ "$rc" -eq 0 ] && [ "$estp" = VALIDA ] && [ "${LASTRO_C2:-}" = VALIDO ] && [ "${LASTRO_C4:-}" = VALIDO ] && [ "$chc" = ref/ref/3/v2a/v2a/grade ] && est=VALIDA
    { echo "G15-VALIDADE v1"; echo "estado=$est"; echo "estado_principal=$estp"; echo "rc=$rc"; echo "chaves_efetivas=$ch"; echo "chaves_controle=$chc"
      echo "veredito_p2=${LASTRO_P2:-ausente}"; echo "veredito_p4=${LASTRO_P4:-ausente}"; echo "veredito_p3=${LASTRO_P3:-ausente}"; echo "veredito_c2=${LASTRO_C2:-ausente}"; echo "veredito_c4=${LASTRO_C4:-ausente}"
      for pf in p2 p4 p3 c2 c4; do case $pf in c*) pre="$SAIDA/controle-p${pf#c}";; *) pre="$SAIDA/perfil-$pf";; esac
        for t in fases lotes resumo; do [ -f "$pre.$t.tsv" ] && echo "${pf}_${t}_sha256=$(sha256sum "$pre.$t.tsv" | cut -d' ' -f1)"; done; done
      echo "FIM-VALIDADE"; } > "$SAIDA/validade-g15.txt" 2>/dev/null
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
lanca_lastro_teste() {  # $1 = teto, $2 = binario, $3 = teste, $4 = prefixo das tabelas, $5 = braco (principal|controle); usa UUID GROOT CALIB BASE_MIB DUMPS. A pasta de dumps conferida e passada ao teste; overrides herdados saem.
  # as seis variaveis de chave SAEM do ambiente em qualquer braco; so o controle recebe LASTRO_RASCUNHO=ref e LASTRO_CACHE=ref (o teste do controle exige exatamente isso); o principal nao recebe nenhuma
  local extra=(); [ "${5:-principal}" = controle ] && extra=(LASTRO_RASCUNHO=ref LASTRO_CACHE=ref)
  lanca_lastro "$1" env -u LASTRO_GEMV -u LASTRO_GEMV_EXPERT -u LASTRO_EXPERTS_GRADE -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA -u LASTRO_G10_SAIDA -u LASTRO_G11_SAIDA -u LASTRO_G12_SAIDA -u LASTRO_G13_SAIDA -u LASTRO_G13_MICRO_SAIDA -u LASTRO_G14_SAIDA -u LASTRO_G4E_CTX -u LASTRO_G4E_KV -u LASTRO_G4E_SAIDA -u G1_DUMP_P1 -u G1_DUMP_P2 -u G1_DUMP_P3 -u G1_DUMP_P4 -u LASTRO_DUMP_IR \
    -u LASTRO_G4D2_REF -u LASTRO_G4D2_CASOS -u LASTRO_G4D2_CALIB -u LASTRO_G4D2_TRAB -u LASTRO_G4D1_REF -u LASTRO_G4A_REF -u LASTRO_G4B_REF -u LASTRO_G4C_REF \
    "${extra[@]}" CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" LASTRO_G4E_CALIB_TSV="$CALIB" LASTRO_G15_SAIDA="$4" \
    LASTRO_G4E_BASE_BYTES=$((BASE_MIB * 1048576)) LASTRO_TESTES_DIR="$DUMPS" "$2" "$3" --exact --ignored --nocapture --test-threads=1
}
#FUNC-FIM

# --- configuracao comum aos dois modos ---
[[ "$TETO" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || { echo "RECUSADO: G15_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX)"; exit 2; }
for p in $PERFIS; do case $p in p2|p4|p3|c2|c4) ;; *) echo "RECUSADO: perfil '$p' invalido"; exit 2;; esac; done
if [ "$MODO" = preflight ]; then
  [ ! -e "$SAIDA" ] || { echo "RECUSADO: a pasta de saida ja existe (uma execucao por pasta)"; exit 2; }
  mkdir -p "$BRUTO" || exit 2
  : > "$LOG" || exit 2; LOG_MEU=1   # noclobber: so sucesso na CRIACAO de um arquivo novo torna o log meu
else
  [ -d "$SAIDA" ] && [ -f "$SAIDA/.preflight-ok" ] || { echo "RECUSADO: sem preflight (marcador ausente)"; exit 2; }
  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe (uma execucao por pasta de saida)"; exit 2; }
  [ ! -e "$SAIDA/validade-g15.txt" ] || { echo "RECUSADO: validade-g15.txt ja existe (uma execucao por pasta de saida)"; exit 2; }
  : > "$LOG" || exit 2; LOG_MEU=1
fi
BRUTO=$(cd "$BRUTO" && pwd -P)
registra "modo: $MODO; perfis: $PERFIS; teto unico ${TETO} s"
[ -n "$GROOT" ] && [ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
BINL=$(acha_binario "$DEPS") || recusa "binario perfil_g15 ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test perfil_g15)"
[ -f "$CRITERIO" ] && [ -f "$CALIB" ] || recusa "criterio ou calibracao ausente"
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere (fonte, teste, criterio ou roteiro mudou)"
[ -f "$DUMP_SHA" ] || recusa "DUMP-G15.sha256 ausente"
( cd "$DUMPS" && sha256sum -c --quiet "$DUMP_SHA" ) >> "$LOG" 2>&1 || recusa "os dumps do G-1 (p1, p2, p3, p4) nao conferem com DUMP-G15.sha256"
MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); [ "${MEM_KB:-0}" -ge $((24 * 1048576)) ] || recusa "memoria disponivel ${MEM_KB:-0} kB < 24 GiB"
BIN_SHA=$(sha256sum "$BINL" | cut -d' ' -f1)
registra "git HEAD (copia do repositorio): sem .git; conferido por CONGELADO.sha256"
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "binario perfil_g15 sha256: $BIN_SHA"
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
LASTRO_P2=nao-rodou; LASTRO_P4=nao-rodou; LASTRO_P3=nao-rodou; LASTRO_C2=nao-rodou; LASTRO_C4=nao-rodou
poe_veredito() {  # $1 = id (p2|p4|p3|c2|c4), $2 = veredito
  case $1 in p2) LASTRO_P2=$2;; p4) LASTRO_P4=$2;; p3) LASTRO_P3=$2;; c2) LASTRO_C2=$2;; c4) LASTRO_C4=$2;; esac
}

estagio_lastro() {  # $1 = id: p2, p4, p3 (principal) ou c2, c4 (controle ref/ref)
  local P=$1 arg max out rc v sonda npedidos br=principal pref pf=$1 rot=$1
  case $P in
    p2) arg=gpu_g15_perfil_p2; max=240; npedidos=7;; p4) arg=gpu_g15_perfil_p4; max=240; npedidos=7;; p3) arg=gpu_g15_perfil_p3; max=900; npedidos=4;;
    c2) arg=gpu_g15_controle_p2; max=240; npedidos=7; br=controle; pf=p2;; c4) arg=gpu_g15_controle_p4; max=240; npedidos=7; br=controle; pf=p4;;
  esac
  registra "== G15-$P (Lastro $arg, braco $br), teto da etapa $max s"
  if [ "$P" != p2 ] && [ "$LASTRO_P2" != VALIDO ]; then registra "G15-$P: SEM PROVA, nao executado (G15-p2 foi $LASTRO_P2)"; poe_veredito "$P" "nao-executado"; RC=3; return; fi
  espera_vazia 30 || { registra "G15-$P: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$max"
  [ "$(restante)" -ge 60 ] || { registra "G15-$P: SEM PROVA, restam $(restante) s do teto unico"; poe_veredito "$P" "SEM PROVA"; RC=3; return; }
  if [ "$br" = controle ]; then pref="$SAIDA/controle-$pf"; else pref="$SAIDA/perfil-$pf"; fi
  out="$BRUTO/$(basename "$pref").out"; sonda="$BRUTO/sonda-$P.txt"
  ( while :; do nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null; sleep 1; done ) > "$sonda" 2>/dev/null &
  SONDA_PID=$!
  lanca_lastro_teste "$(restante)" "$BINL" "$arg" "$pref" "$br" > "$out" 2>&1
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta   # sondador e qualquer resto; confirma o termino antes de seguir (falha = interrompe a janela)
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "G15-$P: teste rc=$rc"
  v=$(veredito_lastro "$out" "$rc")
  if i6_lastro "$sonda"; then registra "I6 G15-$P: processo perfil_g15 apareceu na lista de processos de computacao da placa"; else registra "I6 G15-$P: o processo do teste NAO apareceu na lista da placa"; [ "$v" != VALIDO ] || v="SEM PROVA"; fi
  if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos" "$br"; then registra "G15-$P: as tres tabelas, as chaves efetivas do braco $br ou os contadores de caminho faltam, ou nao ha $npedidos pedidos"; v="SEM PROVA"; fi
  registra "G15-$P veredito: $v"
  poe_veredito "$P" "$v"
  [ "$v" = VALIDO ] || RC=3
}

for P in $PERFIS; do
  estagio_lastro "$P"
done
registra "FIM $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio) rc=$RC"; FIM_REGISTRADO=1
# o saneamento do log e feito no saida (EXIT), em qualquer caminho de saida
exit $RC
