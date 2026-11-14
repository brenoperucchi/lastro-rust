#!/usr/bin/env bash
# [v2] Calibracao (i) CPU x CUDA parcial: UMA janela na 3080 Ti, criterio-v2.txt congelado em CRITERIO-v2.sha256 (o v1 e o roteiro v1 ficam como historico).
# Uso: roda-calibracao-janela-v2.sh [--seco] [--com-extra]
#   --seco       faz TODAS as conferencias (inclusive tetos, sha, GPU ocupacao) e imprime o que faria; nao para o voxtype, nao roda CUDA e NAO cria pasta nem lock
#                (usa um ancestral existente para o espaco em disco e, se o lock ja existir, so o testa).
#   --com-extra  inclui a configuracao extra (ngl 10, p1) depois da D1.
# Variaveis (env-exemplo.sh): LASTRO_REF_BUILD_CUDA GROOT_GGUF G1_SAIDA G1CAL_SAIDA G1CAL_LOGS G1CAL_LOCK; modo real exige G1CAL_AUTORIZADO=1 (aval do Breno).
# Opcionais (so podem REDUZIR): G1CAL_TETO_RUN (inteiro, 1..420) e G1CAL_TETO_JANELA (inteiro, 1..1200), validados antes de qualquer outra coisa.
# Codigos: 0 completa | 2 recusado (antes de tocar em voxtype/GPU; se o voxtype ja tinha sido parado, o trap o religa e grava um RESULTADO-janela.txt curto) | 3 REPROVA | 4 SEM PROVA | 5 voxtype nao religou.
# NUNCA repete sozinho: a primeira falha (REPROVA ou SEM PROVA) de C0..C3 e do extra encerra a janela (a D1 so e informativa quanto ao rc/timeout/debug do proprio dumper); nova tentativa = novo pedido e aval, pasta de logs nova.
set -u
set -C   # noclobber: um log existente nunca e sobrescrito
AQUI=$(cd "$(dirname "$0")" && pwd)
REF=$AQUI/../G1-REFERENCIA-20261114
source "$REF/g1-comum.sh"

UUID=GPU-00000000-0000-0000-0000-000000000000
POT_OK="370.00 W"
MAX_JANELA=1200; MAX_RUN=420
recusa() { echo "RECUSADO (nada foi tocado): $*" >&2; exit 2; }
# ---- tetos: so inteiros positivos e nunca acima dos congelados; antes de qualquer coisa
inteiro_ate() { # nome valor max
  [[ $2 =~ ^[1-9][0-9]{0,5}$ ]] || recusa "$1='$2' nao e inteiro positivo"
  [ "$2" -le "$3" ] || recusa "$1=$2 acima do teto congelado $3"
}
TETO_JANELA=${G1CAL_TETO_JANELA-$MAX_JANELA}; TETO_RUN=${G1CAL_TETO_RUN-$MAX_RUN}
inteiro_ate G1CAL_TETO_JANELA "$TETO_JANELA" "$MAX_JANELA"; inteiro_ate G1CAL_TETO_RUN "$TETO_RUN" "$MAX_RUN"

MODELO_BYTES=20230129536
MEM_MAX_MIB=1500
RE='model.input_embed|attn_norm-[0-9]+|attn_output-[0-9]+|linear_attn_out-[0-9]+|conv_state_last-[0-9]+|attn_residual-[0-9]+|attn_post_norm-[0-9]+|ffn_moe_topk-[0-9]+|ffn_moe_weights-[0-9]+|ffn_moe_weights_norm-[0-9]+|ffn_shexp_gated-[0-9]+|ffn_out-[0-9]+|l_out-[0-9]+|new_state-[0-9]+|result_norm|result_output'
# configuracoes: nome|ngl|prompt|forca|tipo   (D1 e diagnostica: informativa, so depois de C0..C3 aprovadas)
CFG_OBRIG=("ngl0-p1|0|p1|0|portao" "ngl16-p1|16|p1|1|medida" "ngl16-p2|16|p2|1|medida" "ngl16-p1-rep|16|p1|1|repeticao")
CFG_DIAG=("d1-ngl16-p1|16|p1|1|diag")
CFG_EXTRA=("ngl10-p1|10|p1|1|extra")
PROMPT_p1=$REF/prompts/p1-curto.txt; PROMPT_p2=$REF/prompts/p2-medio.txt
DIR_REF_p1=g1-p1; DIR_REF_p2=g1-p2
kdo() { if [ "$1" = 0 ]; then echo 99; else echo $((42 - $1)); fi; }   # primeira camada na GPU (posicoes 0..41, as ultimas N na GPU)

SECO=0; EXTRA=0
for a in "$@"; do case $a in --seco) SECO=1;; --com-extra) EXTRA=1;; *) recusa "argumento desconhecido: $a";; esac; done
CFGS=("${CFG_OBRIG[@]}" "${CFG_DIAG[@]}"); [ "$EXTRA" = 1 ] && CFGS+=("${CFG_EXTRA[@]}")

SMI=nvidia-smi; SYSCTL=systemctl; BIN_DUMP=
if [ "${G1CAL_TESTE:-}" = 1 ]; then
  [ -n "${NVIDIA_SMI:-}" ] && [ -n "${SYSTEMCTL:-}" ] && [ -n "${G1CAL_DUMP_BIN:-}" ] || recusa "G1CAL_TESTE=1 exige os TRES falsos (NVIDIA_SMI, SYSTEMCTL, G1CAL_DUMP_BIN)"
  SMI=$NVIDIA_SMI; SYSCTL=$SYSTEMCTL; BIN_DUMP=$G1CAL_DUMP_BIN
else [ -z "${NVIDIA_SMI:-}${SYSTEMCTL:-}${G1CAL_DUMP_BIN:-}" ] || recusa "NVIDIA_SMI/SYSTEMCTL/G1CAL_DUMP_BIN so valem com G1CAL_TESTE=1"; fi
exige LASTRO_REF_BUILD_CUDA GROOT_GGUF G1_SAIDA G1CAL_SAIDA G1CAL_LOGS G1CAL_LOCK
[ -n "$BIN_DUMP" ] || BIN_DUMP=$LASTRO_REF_BUILD_CUDA/bin/g1-dump
if [ "$SECO" = 0 ] && [ "${G1CAL_TESTE:-}" != 1 ]; then [ "${G1CAL_AUTORIZADO:-}" = 1 ] || recusa "falta G1CAL_AUTORIZADO=1 (aval do Breno para esta janela)"; fi

# ---------------------------------------------------------------- consultas validadas (status E saida em cada chamada)
FALHAS=(); f() { FALHAS+=("$*"); }
smi_q() { "$SMI" -i "$UUID" "$@" 2> /dev/null; }   # o chamador testa o status
APPS=""
# consulta_apps: 0 = lista obtida e valida (APPS pode ser vazio); 1 = ocupacao DESCONHECIDA (comando falhou ou saida fora do formato "<pid>, <nome>")
consulta_apps() {
  local o ln
  o=$(smi_q --query-compute-apps=pid,process_name --format=csv,noheader) || return 1
  while IFS= read -r ln; do [ -z "$ln" ] && continue; [[ $ln =~ ^[0-9]+,\ *[^[:space:]].*$ ]] || return 1; done <<< "$o"
  APPS=$o; return 0
}
estranhos() { awk -F', *' 'NF>=2 { n=$2; sub(".*/","",n); if (n!="voxtype") print }' <<< "$APPS"; }
# checa_gpu: 0 livre de estranhos | 1 processo estranho (REPROVA; MOTIVO) | 2 desconhecida (SEM PROVA; MOTIVO)
MOTIVO=""
checa_gpu() {
  consulta_apps || { MOTIVO="ocupacao da GPU desconhecida (nvidia-smi falhou ou saida invalida): nada e lancado"; return 2; }
  local e; e=$(estranhos); [ -z "$e" ] || { MOTIVO="GPU ocupada por outro processo: $(tr '\n' ';' <<< "$e")"; return 1; }
  return 0
}
digest_dump() { (cd "$1" && LC_ALL=C find . -type f ! -name ids.txt -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1); }

for c in timeout flock python3 sha256sum awk "$SMI" "$SYSCTL"; do command -v "$c" > /dev/null 2>&1 || f "comando ausente: $c"; done
( cd "$AQUI" && sha256sum -c --quiet CRITERIO-v2.sha256 > /dev/null 2>&1 ) || f "CRITERIO-v2.sha256 nao confere (criterio v2, roteiro, analisador, dumper ou referencia mudaram depois do congelamento)"
[ "$(cat "$LASTRO_REF_BUILD_CUDA/build.status" 2> /dev/null)" = "make rc=0" ] || f "build CUDA sem build.status 'make rc=0'"
( cd "$LASTRO_REF_BUILD_CUDA/bin" 2> /dev/null && sha256sum -c --quiet "$AQUI/BINARIOS-CUDA.sha256" > /dev/null 2>&1 ) || f "binarios do build CUDA nao conferem com BINARIOS-CUDA.sha256 (rebuild invalida a calibracao)"
[ -x "$BIN_DUMP" ] || f "g1-dump CUDA ausente: $BIN_DUMP"
[ "$(stat -c %s "$GROOT_GGUF" 2> /dev/null)" = "$MODELO_BYTES" ] || f "tamanho do GGUF diferente de $MODELO_BYTES"
for p in p1 p2; do
  d=DIR_REF_$p; d=${!d}; [ -d "$G1_SAIDA/$d" ] || { f "referencia CPU ausente: $d"; continue; }
  esp=$(awk -v k="$p" '$1==k{print $2}' "$REF/resultados/digests.txt"); got=$(digest_dump "$G1_SAIDA/$d")
  [ -n "$esp" ] && [ "$esp" = "$got" ] || f "digest da referencia CPU $p nao confere com resultados/digests.txt"
  pf=PROMPT_$p; [ -s "${!pf}" ] || f "prompt ausente: ${!pf}"
done
"$SMI" -L 2> /dev/null | grep -q "$UUID" || f "GPU $UUID (3080 Ti) nao aparece em nvidia-smi -L"
POT=$(smi_q --query-gpu=power.limit --format=csv,noheader | head -n 1 | sed 's/^ *//;s/ *$//')
[ "$POT" = "$POT_OK" ] || f "power.limit '$POT' (esperado $POT_OK; nao mexa no limite por este roteiro)"
if consulta_apps; then EST=$(estranhos); [ -z "$EST" ] || f "processo de computacao na GPU alem do voxtype: $(echo "$EST" | tr '\n' ';')"
else f "ocupacao da GPU desconhecida (nvidia-smi --query-compute-apps falhou ou saida invalida)"; fi
INI=$("$SYSCTL" --user is-active voxtype 2> /dev/null); case $INI in active|inactive) ;; *) f "estado do voxtype ilegivel ('$INI')";; esac
[ ! -e "$G1CAL_LOGS/RESULTADO-janela.txt" ] || f "janela ja encerrada nesta pasta de logs (sem repeticao automatica): $G1CAL_LOGS"
[ ! -e "$G1CAL_LOGS" ] || [ -z "$(ls -A "$G1CAL_LOGS" 2> /dev/null)" ] || f "pasta de logs nao esta vazia: $G1CAL_LOGS"
for c in "${CFGS[@]}"; do n=${c%%|*}; [ ! -e "$G1CAL_SAIDA/g1cal-$n" ] || f "dump ja existe (nunca sobrescreve): $G1CAL_SAIDA/g1cal-$n"; done
ANC=$G1CAL_SAIDA; while [ ! -d "$ANC" ] && [ "$ANC" != / ] && [ "$ANC" != . ]; do ANC=$(dirname "$ANC"); done
DISP=$(df -P -B1 "$ANC" 2> /dev/null | awk 'NR==2{print $4}')
[ "${DISP:-0}" -ge 8589934592 ] || f "menos de 8 GiB livres em G1CAL_SAIDA"
pgrep -x -u "$(id -u)" 'g1-dump|llama-.*' > /dev/null 2>&1 && f "ja existe um g1-dump/llama-* rodando"
if [ "$SECO" = 1 ]; then   # seco: nunca cria; so testa um lock que ja exista
  if [ -e "$G1CAL_LOCK" ]; then exec 200< "$G1CAL_LOCK" || f "nao abriu o lock $G1CAL_LOCK"; flock -n 200 || f "outra janela esta em curso (lock $G1CAL_LOCK)"; fi
else
  mkdir -p "$(dirname "$G1CAL_LOCK")" 2> /dev/null; exec 200>> "$G1CAL_LOCK" || f "nao abriu o lock $G1CAL_LOCK"
  flock -n 200 || f "outra janela esta em curso (lock $G1CAL_LOCK)"
fi

if [ ${#FALHAS[@]} -gt 0 ]; then echo "RECUSADO (nada foi tocado: voxtype, GPU e CUDA intactos):"; printf ' - %s\n' "${FALHAS[@]}"; exit 2; fi

# ---------------------------------------------------------------- plano
linha_cmd() { # nome ngl prompt forca tipo
  local d=DIR_REF_$3 forca="" extra=""; [ "$4" = 1 ] && forca=" --g1-forca \$G1_SAIDA/${!d}/ids.txt"
  [ "$5" = diag ] && extra=" -v (com GGML_SCHED_DEBUG=2; stderr gravado; informativa)"
  echo "CUDA_VISIBLE_DEVICES=<uuid da 3080 Ti> timeout -k 10 <min($TETO_RUN, restante da janela)> g1-dump -m <GGUF> -p <prompt $3> -ngl $2 --no-op-offload --no-host -fit off -t 16 -c 4096 -b 4096 -ub 4096 --g1-dir \$G1CAL_SAIDA/g1cal-$1 --g1-re <RE do G-1> --g1-steps 4$forca$extra"
}
echo "== plano da janela v2 (teto total ${TETO_JANELA}s; por execucao ate ${TETO_RUN}s); voxtype estado inicial: $INI =="
for c in "${CFGS[@]}"; do IFS='|' read -r n ngl pr fo tp <<< "$c"; echo "[$tp] $n  (verificacao imediata apos o dump: cobertura + analisador v2, K=$(kdo "$ngl"))"; echo "    $(linha_cmd "$n" "$ngl" "$pr" "$fo" "$tp")"; done
if [ "$SECO" = 1 ]; then
  echo "== --seco: conferencias todas OK (tetos, CRITERIO-v2.sha256, binarios, referencia CPU, GPU/UUID/potencia, ocupacao validada, pastas, lock). NAO parei o voxtype e NAO rodei CUDA. =="
  [ "$INI" = active ] && echo "(na janela real: systemctl --user stop voxtype, confirmar inactive, rodar, religar e confirmar active)"
  exit 0
fi

# ---------------------------------------------------------------- janela real
mkdir -p "$G1CAL_SAIDA" "$G1CAL_LOGS" || exit 2
LOG=$G1CAL_LOGS/janela.log; : > "$LOG" || exit 2
say() { echo "$*" | tee -a "$LOG"; }
# recusa DEPOIS de mexer no voxtype: o trap o religa; fica um resultado curto (nada de CUDA rodou)
recusa_tarde() {
  say "$*"
  { echo "janela v2: RECUSADA depois do stop do voxtype (codigo 2): $*"; echo "nenhuma execucao CUDA; o voxtype e religado pelo trap (ver janela.log); sem repeticao automatica"; } > "$G1CAL_LOGS/RESULTADO-janela.txt"
  echo "$(date -Is) $G1CAL_LOGS RECUSADA" >> "$G1CAL_LOCK"
  exit 2
}
ALTEROU=0; MONPIDS=()
restaura() {
  local rc=$? est
  for p in "${MONPIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2> /dev/null; done
  if [ "$ALTEROU" = 1 ]; then
    ALTEROU=0
    if ! "$SYSCTL" --user start voxtype; then echo "FALHA ao religar o voxtype (start saiu com erro)" | tee -a "$LOG"; rc=5
    else est=$("$SYSCTL" --user is-active voxtype 2> /dev/null); echo "voxtype religado: $est" | tee -a "$LOG"
      [ "$est" = active ] || { echo "FALHA: voxtype nao ficou active" | tee -a "$LOG"; rc=5; }; fi
  fi
  exit "$rc"
}
trap restaura EXIT; trap 'exit 143' TERM; trap 'exit 130' INT
if [ "$INI" = active ]; then
  ALTEROU=1
  "$SYSCTL" --user stop voxtype || recusa_tarde "stop do voxtype falhou: nada de CUDA foi chamado"
  sleep 3
  est=$("$SYSCTL" --user is-active voxtype 2> /dev/null)
  [ "$est" = inactive ] || recusa_tarde "voxtype continua '$est' apos o stop: nada de CUDA foi chamado"
fi
say "voxtype parado: inactive (estado inicial: $INI)"
consulta_apps || recusa_tarde "ocupacao da GPU desconhecida apos o stop do voxtype: nada de CUDA foi chamado (voxtype sera religado)"
[ -z "$APPS" ] || recusa_tarde "ainda ha processo de computacao na GPU com o voxtype parado: $(tr '\n' ';' <<< "$APPS"); nada de CUDA foi chamado"
MEMU=$(smi_q --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -dc 0-9)
[ "${MEMU:-99999}" -le "$MEM_MAX_MIB" ] || recusa_tarde "memoria de GPU em uso (${MEMU:-ilegivel} MiB) acima de $MEM_MAX_MIB MiB com o voxtype parado; nada de CUDA foi chamado"
{ echo "inicio=$(date -Is) criterio=v2 uuid=$UUID power.limit=$POT voxtype_inicial=$INI teste=${G1CAL_TESTE:-0} teto_janela=$TETO_JANELA teto_run=$TETO_RUN"
  echo "--- nvidia-smi --query-gpu=name,uuid,power.limit,memory.used (antes da primeira execucao)"; smi_q --query-gpu=name,uuid,power.limit,memory.used --format=csv || echo "(consulta falhou)"
  echo "--- processos de computacao na GPU (antes): ${APPS:-nenhum}"
  sha256sum "$BIN_DUMP"; cat "$LASTRO_REF_BUILD_CUDA/identidade-build.txt" 2> /dev/null; } >> "$LOG" 2>&1

RES=(); REPROVA=0; SEMPROVA=0; FEITAS=(); T0=$(date +%s); PARAR=0
nota() { RES+=("$*"); say "$*"; }
D1_FEITA=0
# verifica_dump nome ngl prompt: cobertura + digest (portao) + analisador v2 (contexto, finitude, camadas 0..B-1 iguais, limite da fronteira). 0 ok | 3 REPROVA | 4 SEM PROVA
verifica_dump() {
  local n=$1 ngl=$2 pr=$3 D=$G1CAL_SAIDA/g1cal-$1 dr=DIR_REF_$3 K cr ar rep=0 sem=0 esp got
  K=$(kdo "$ngl")
  python3 -I -B "$REF/cobertura.py" "$D" completo 4 > "$G1CAL_LOGS/$n.cobertura.txt" 2>&1; cr=$?
  python3 -I -B "$AQUI/analisa-calibracao-v2.py" --saida "$G1CAL_LOGS/analise-$n" --par "$n" "$G1_SAIDA/${!dr}" "$D" "$K" > "$G1CAL_LOGS/$n.analise.txt" 2>&1; ar=$?
  { echo "verificacao imediata $n: cobertura rc=$cr analisador rc=$ar"; cat "$G1CAL_LOGS/$n.analise.txt"; } >> "$LOG"
  if [ "$cr" != 0 ]; then sem=1; fi
  case $ar in 0) ;; 3) rep=1;; *) sem=1;; esac
  if [ "$K" = 99 ]; then
    esp=$(awk -v k="$pr" '$1==k{print $2}' "$REF/resultados/digests.txt"); got=$(digest_dump "$D"); echo "digest_portao=$got esperado=$esp" >> "$LOG"
    if [ "$got" != "$esp" ]; then VMOTIVO="portao: -ngl 0 diferente do digest da referencia CPU (esperado $esp, obtido $got)"; return 3; fi
  fi
  if [ "$rep" = 1 ]; then VMOTIVO="$(grep -E '^REPROVA' "$G1CAL_LOGS/$n.analise.txt" | head -n 3 | tr '\n' ' ')"; return 3; fi
  if [ "$sem" = 1 ]; then VMOTIVO="cobertura rc=$cr, analisador rc=$ar: $(grep -E '^SEM PROVA' "$G1CAL_LOGS/$n.analise.txt" | head -n 2 | tr '\n' ' ')"; return 4; fi
  VMOTIVO=""; return 0
}
for c in "${CFGS[@]}"; do
  IFS='|' read -r n ngl pr fo tp <<< "$c"
  DIAG=0; [ "$tp" = diag ] && DIAG=1
  if [ "$PARAR" = 1 ]; then
    if [ "$DIAG" = 1 ]; then nota "$n: D1 NAO EXECUTADA (janela encerrada por falha anterior)"; else nota "$n: NAO EXECUTADO (janela encerrada por falha anterior)"; SEMPROVA=1; fi
    continue
  fi
  REST=$((TETO_JANELA - ($(date +%s) - T0)))
  if [ "$REST" -le 20 ]; then
    if [ "$DIAG" = 1 ]; then nota "$n: D1 NAO EXECUTADA (teto de ${TETO_JANELA}s da janela esgotado; informativa)"; continue; fi
    nota "$n: NAO EXECUTADO (teto de ${TETO_JANELA}s da janela esgotado): SEM PROVA"; SEMPROVA=1; PARAR=1; continue
  fi
  TMO=$TETO_RUN; [ "$REST" -lt "$TMO" ] && TMO=$REST
  checa_gpu; CG=$?
  if [ "$CG" != 0 ]; then
    # a D1 NAO tem excecao: ocupacao desconhecida = SEM PROVA, processo estranho = REPROVA, e nada mais e lancado
    [ "$DIAG" = 1 ] && n_=" (D1 nao lancada)" || n_=""
    if [ "$CG" = 1 ]; then nota "$n: REPROVA ($MOTIVO, antes da execucao)$n_"; REPROVA=1; else nota "$n: SEM PROVA ($MOTIVO)$n_"; SEMPROVA=1; fi
    PARAR=1; continue
  fi
  D=$G1CAL_SAIDA/g1cal-$n; pf=PROMPT_$pr; dr=DIR_REF_$pr
  mkdir "$D" || { nota "$n: SEM PROVA (nao criou $D)"; SEMPROVA=1; PARAR=1; continue; }
  ARGS=(-m "$GROOT_GGUF" -p "$(cat "${!pf}")" -ngl "$ngl" --no-op-offload --no-host -fit off -t 16 -c 4096 -b 4096 -ub 4096 --g1-dir "$D" --g1-re "$RE" --g1-steps 4)
  [ "$fo" = 1 ] && ARGS+=(--g1-forca "$G1_SAIDA/${!dr}/ids.txt")
  ENVX=(CUDA_VISIBLE_DEVICES="$UUID")
  if [ "$DIAG" = 1 ]; then ARGS+=(-v); ENVX+=(GGML_SCHED_DEBUG=2); fi
  "$SMI" -i "$UUID" --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 1 > "$G1CAL_LOGS/$n.nvidia-smi.csv" 2>&1 & MONPIDS=($!)
  "$SMI" pmon -s um -d 1 > "$G1CAL_LOGS/$n.pmon.txt" 2>&1 & MONPIDS+=($!)
  say "[$tp] $n: ngl=$ngl prompt=$pr forca=$fo teto=${TMO}s inicio=$(date +%T)"
  TI=$(date +%s)
  env "${ENVX[@]}" timeout -k 10 "$TMO" "$BIN_DUMP" "${ARGS[@]}" > "$G1CAL_LOGS/$n.out" 2> "$G1CAL_LOGS/$n.err"; RC=$?
  DT=$(( $(date +%s) - TI ))
  for p in "${MONPIDS[@]}"; do kill "$p" 2> /dev/null; done; wait 2> /dev/null; MONPIDS=()
  echo "rc=$RC segundos=$DT" > "$G1CAL_LOGS/$n.rc"
  PICO=$(awk -F', *' 'NR>1{gsub(/[^0-9]/,"",$2); if($2+0>m)m=$2+0} END{print m+0}' "$G1CAL_LOGS/$n.nvidia-smi.csv" 2> /dev/null)
  VEZ="rc=$RC ${DT}s pico_memoria_gpu=${PICO}MiB"
  consulta_apps; CAPPS=$?; echo "processos de computacao apos $n: ${APPS:-nenhum} (consulta rc=$CAPPS)" >> "$LOG"
  if [ "$DIAG" = 1 ]; then   # D1: informativa, nunca anula C0..C3
    D1_FEITA=1
    if [ "$RC" = 0 ]; then nota "$n: D1 executada (informativa) $VEZ; stderr em $n.err"; else nota "$n: D1 FALHOU (informativa; nao anula C0..C3) $VEZ"; fi
    # so o rc do dumper, o timeout e a falta de debug da D1 sao informativos; as travas de ocupacao valem como nas demais
    if [ "$CAPPS" != 0 ]; then nota "$n: SEM PROVA (ocupacao da GPU desconhecida apos a D1)"; SEMPROVA=1; PARAR=1
    else E3=$(estranhos); if [ -n "$E3" ]; then nota "$n: REPROVA (processo estranho na GPU apos a D1: $(tr '\n' ';' <<< "$E3"))"; REPROVA=1; PARAR=1; fi; fi
    continue
  fi
  if [ "$RC" = 124 ] || [ "$RC" = 137 ]; then nota "$n: REPROVA (tempo estourado: teto ${TMO}s) $VEZ"; REPROVA=1; PARAR=1; FEITAS+=("$n"); continue; fi
  if [ "$RC" != 0 ]; then nota "$n: SEM PROVA (g1-dump saiu com $RC; ver $n.err) $VEZ"; SEMPROVA=1; PARAR=1; continue; fi
  if [ "$CAPPS" != 0 ]; then nota "$n: SEM PROVA (ocupacao da GPU desconhecida apos a execucao) $VEZ"; SEMPROVA=1; PARAR=1; FEITAS+=("$n"); continue; fi
  E2=$(estranhos); if [ -n "$E2" ]; then nota "$n: REPROVA (processo estranho na GPU apos a execucao: $(tr '\n' ';' <<< "$E2")) $VEZ"; REPROVA=1; PARAR=1; FEITAS+=("$n"); continue; fi
  FEITAS+=("$n")
  verifica_dump "$n" "$ngl" "$pr"; VR=$?
  if [ "$VR" = 3 ]; then nota "$n: REPROVA ($VMOTIVO) $VEZ"; REPROVA=1; PARAR=1; continue; fi
  if [ "$VR" = 4 ]; then nota "$n: SEM PROVA ($VMOTIVO) $VEZ"; SEMPROVA=1; PARAR=1; continue; fi
  if [ "$tp" = portao ]; then nota "$n: portao OK (digest igual a $pr da referencia CPU; verificacao imediata aprovada) $VEZ"; else nota "$n: executada e verificada (cobertura, contexto, finitude, camadas CPU, fronteira) $VEZ"; fi
done

# voxtype volta ANTES da analise agregada (a analise e so CPU)
ERRO_VOX=0
if [ "$ALTEROU" = 1 ]; then
  ALTEROU=0
  if "$SYSCTL" --user start voxtype; then est=$("$SYSCTL" --user is-active voxtype 2> /dev/null); say "voxtype religado: $est"; [ "$est" = active ] || { say "FALHA: voxtype nao ficou active"; ERRO_VOX=1; }
  else say "FALHA ao religar o voxtype"; ERRO_VOX=1; fi
fi

# ---------------------------------------------------------------- analise agregada (CPU, sem GPU)
ANA=(python3 -I -B "$AQUI/analisa-calibracao-v2.py" --saida "$G1CAL_LOGS/analise"); OF=()
tem() { local x; for x in "${FEITAS[@]:-}"; do [ "$x" = "$1" ] && return 0; done; return 1; }
for par in "ngl0-p1:p1:0" "ngl16-p1:p1:16" "ngl16-p2:p2:16" "ngl16-p1-rep:p1:16" "ngl10-p1:p1:10"; do IFS=: read -r n pr g <<< "$par"; tem "$n" && ANA+=(--par "$n" "$G1_SAIDA/g1-$pr" "$G1CAL_SAIDA/g1cal-$n" "$(kdo "$g")"); done
for n in ngl16-p1 ngl16-p2; do tem "$n" && OF+=("$n"); done
if tem ngl16-p1 && tem ngl16-p1-rep; then ANA+=(--det ngl16-p1-vs-rep "$G1CAL_SAIDA/g1cal-ngl16-p1" "$G1CAL_SAIDA/g1cal-ngl16-p1-rep" ngl16-p1-rep); fi
if [ ${#OF[@]} -gt 0 ]; then ANA+=(--oficial "$(IFS=,; echo "${OF[*]}")"); fi
AR=NA
if [ ${#FEITAS[@]} -gt 0 ]; then
  say "== analise agregada (CPU) =="; "${ANA[@]}" 2>&1 | tee -a "$LOG"; AR=${PIPESTATUS[0]}; say "analisador rc=$AR"
  case $AR in 0) ;; 3) REPROVA=1;; *) SEMPROVA=1;; esac
fi
if [ -s "$G1CAL_LOGS/d1-ngl16-p1.err" ]; then
  python3 -I -B "$AQUI/extrai-d1-sched.py" "$G1CAL_LOGS/d1-ngl16-p1.err" "$G1CAL_LOGS/d1-extrato.tsv" 25 26 > "$G1CAL_LOGS/d1-resumo.txt" 2>&1; say "extrato da D1 (informativo) rc=$?"
fi
for c in "${CFG_OBRIG[@]}"; do n=${c%%|*}; tem "$n" || SEMPROVA=1; done

# ---------------------------------------------------------------- resumo
if [ "$REPROVA" = 1 ]; then V=REPROVA; COD=3; elif [ "$SEMPROVA" = 1 ]; then V="SEM PROVA"; COD=4; else V=COMPLETA; COD=0; fi
[ "$ERRO_VOX" = 0 ] || COD=5
{ echo "janela v2: $V (codigo $COD) fim=$(date -Is) duracao=$(( $(date +%s) - T0 ))s voxtype_inicial=$INI erro_voxtype=$ERRO_VOX d1_executada=$D1_FEITA"; printf '%s\n' "${RES[@]}"; echo "analise agregada: rc=$AR (ver analise/RESULTADO.md); D1: d1-resumo.txt e d1-extrato.tsv"; echo "sem repeticao automatica: nova tentativa so por novo pedido e aval, em pasta de logs nova"; } > "$G1CAL_LOGS/RESULTADO-janela.txt"
echo "$(date -Is) $G1CAL_LOGS $V" >> "$G1CAL_LOCK"
cat "$G1CAL_LOGS/RESULTADO-janela.txt"
exit "$COD"
