#!/usr/bin/env bash
# Calibracao (i) CPU x CUDA parcial: UMA janela na 3080 Ti (regras da placa: DECISAO do Breno de 10/11, criterio.txt congelado).
# Uso: roda-calibracao-janela.sh [--seco] [--com-extra]
#   --seco       faz TODAS as conferencias e imprime o que faria; nao para o voxtype, nao roda CUDA, nao grava nada alem de leitura.
#   --com-extra  inclui a configuracao extra (ngl 10, p1) depois das obrigatorias.
# Variaveis (env-exemplo.sh): LASTRO_REF_BUILD_CUDA GROOT_GGUF G1_SAIDA G1CAL_SAIDA G1CAL_LOGS G1CAL_LOCK; modo real exige G1CAL_AUTORIZADO=1 (aval do Breno).
# Codigos: 0 completa | 2 recusado antes de tocar em voxtype/GPU | 3 REPROVA | 4 SEM PROVA | 5 voxtype nao religou.
# NUNCA repete sozinho: a primeira falha (REPROVA ou SEM PROVA) encerra a janela; nova tentativa = novo pedido, pasta de logs nova.
set -u
set -C   # noclobber: um log existente nunca e sobrescrito
AQUI=$(cd "$(dirname "$0")" && pwd)
REF=$AQUI/../G1-REFERENCIA-20261114
source "$REF/g1-comum.sh"

UUID=GPU-00000000-0000-0000-0000-000000000000
POT_OK="370.00 W"
TETO_JANELA=${G1CAL_TETO_JANELA:-1200}   # segundos, para TODA a janela (modelo unico)
TETO_RUN=${G1CAL_TETO_RUN:-420}          # segundos por execucao (limitado pelo que resta da janela)
MODELO_BYTES=20230129536
MEM_MAX_MIB=1500                         # memoria de GPU em uso por outros, com o voxtype parado
RE='model.input_embed|attn_norm-[0-9]+|attn_output-[0-9]+|linear_attn_out-[0-9]+|conv_state_last-[0-9]+|attn_residual-[0-9]+|attn_post_norm-[0-9]+|ffn_moe_topk-[0-9]+|ffn_moe_weights-[0-9]+|ffn_moe_weights_norm-[0-9]+|ffn_shexp_gated-[0-9]+|ffn_out-[0-9]+|l_out-[0-9]+|new_state-[0-9]+|result_norm|result_output'
# configuracoes: nome|ngl|prompt|forca(1 = sequencia forcada pelos ids da referencia CPU)|tipo
CFG_OBRIG=("ngl0-p1|0|p1|0|portao" "ngl16-p1|16|p1|1|medida" "ngl16-p2|16|p2|1|medida" "ngl16-p1-rep|16|p1|1|repeticao")
CFG_EXTRA=("ngl10-p1|10|p1|1|extra")
PROMPT_p1=$REF/prompts/p1-curto.txt; PROMPT_p2=$REF/prompts/p2-medio.txt
DIR_REF_p1=g1-p1; DIR_REF_p2=g1-p2

SECO=0; EXTRA=0
for a in "$@"; do case $a in --seco) SECO=1;; --com-extra) EXTRA=1;; *) echo "argumento desconhecido: $a" >&2; exit 2;; esac; done
CFGS=("${CFG_OBRIG[@]}"); [ "$EXTRA" = 1 ] && CFGS+=("${CFG_EXTRA[@]}")

recusa() { echo "RECUSADO (nada foi tocado): $*" >&2; exit 2; }
# nada de binario de teste em janela real
SMI=nvidia-smi; SYSCTL=systemctl; BIN_DUMP=
if [ "${G1CAL_TESTE:-}" = 1 ]; then SMI=${NVIDIA_SMI:-nvidia-smi}; SYSCTL=${SYSTEMCTL:-systemctl}; BIN_DUMP=${G1CAL_DUMP_BIN:-}
else [ -z "${NVIDIA_SMI:-}${SYSTEMCTL:-}${G1CAL_DUMP_BIN:-}" ] || recusa "NVIDIA_SMI/SYSTEMCTL/G1CAL_DUMP_BIN so valem com G1CAL_TESTE=1"; fi
exige LASTRO_REF_BUILD_CUDA GROOT_GGUF G1_SAIDA G1CAL_SAIDA G1CAL_LOGS G1CAL_LOCK
[ -n "$BIN_DUMP" ] || BIN_DUMP=$LASTRO_REF_BUILD_CUDA/bin/g1-dump
if [ "$SECO" = 0 ] && [ "${G1CAL_TESTE:-}" != 1 ]; then [ "${G1CAL_AUTORIZADO:-}" = 1 ] || recusa "falta G1CAL_AUTORIZADO=1 (aval do Breno para esta janela)"; fi

# ---------------------------------------------------------------- conferencias (so leitura)
FALHAS=()
f() { FALHAS+=("$*"); }
smi_q() { "$SMI" -i "$UUID" "$@" 2> /dev/null; }
apps_compute() { smi_q --query-compute-apps=pid,process_name --format=csv,noheader; }   # uma linha por processo de computacao na 3080 Ti
estranhos() { apps_compute | awk -F', *' 'NF>=2 { n=$2; sub(".*/","",n); if (n!="voxtype") print }'; }   # tudo que nao e o voxtype
digest_dump() { (cd "$1" && LC_ALL=C find . -type f ! -name ids.txt -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1); }

for c in timeout flock python3 sha256sum awk "$SMI" "$SYSCTL"; do command -v "$c" > /dev/null 2>&1 || f "comando ausente: $c"; done
( cd "$AQUI" && sha256sum -c --quiet CRITERIO.sha256 > /dev/null 2>&1 ) || f "CRITERIO.sha256 nao confere (criterio, roteiro, analisador, dumper ou referencia mudaram depois do congelamento)"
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
# GPU: UUID, potencia, ocupacao
"$SMI" -L 2> /dev/null | grep -q "$UUID" || f "GPU $UUID (3080 Ti) nao aparece em nvidia-smi -L"
POT=$(smi_q --query-gpu=power.limit --format=csv,noheader | head -n 1 | sed 's/^ *//;s/ *$//')
[ "$POT" = "$POT_OK" ] || f "power.limit '$POT' (esperado $POT_OK; a serie vale so no limite vigente; nao mexa no limite por este roteiro)"
EST=$(estranhos); [ -z "$EST" ] || f "processo de computacao na GPU alem do voxtype: $(echo "$EST" | tr '\n' ';')"
INI=$("$SYSCTL" --user is-active voxtype 2> /dev/null); case $INI in active|inactive) ;; *) f "estado do voxtype ilegivel ('$INI')";; esac
# pastas novas
[ ! -e "$G1CAL_LOGS/RESULTADO-janela.txt" ] || f "janela ja encerrada nesta pasta de logs (sem repeticao automatica): $G1CAL_LOGS"
[ ! -e "$G1CAL_LOGS" ] || [ -z "$(ls -A "$G1CAL_LOGS" 2> /dev/null)" ] || f "pasta de logs nao esta vazia: $G1CAL_LOGS"
for c in "${CFGS[@]}"; do n=${c%%|*}; [ ! -e "$G1CAL_SAIDA/g1cal-$n" ] || f "dump ja existe (nunca sobrescreve): $G1CAL_SAIDA/g1cal-$n"; done
mkdir -p "$G1CAL_SAIDA" 2> /dev/null; DISP=$(df -P -B1 "$G1CAL_SAIDA" 2> /dev/null | awk 'NR==2{print $4}')
[ "${DISP:-0}" -ge 6442450944 ] || f "menos de 6 GiB livres em G1CAL_SAIDA"
pgrep -x -u "$(id -u)" 'g1-dump|llama-.*' > /dev/null 2>&1 && f "ja existe um g1-dump/llama-* rodando"
# trava de janela unica
mkdir -p "$(dirname "$G1CAL_LOCK")" 2> /dev/null; exec 200>> "$G1CAL_LOCK" || f "nao abriu o lock $G1CAL_LOCK"
flock -n 200 || f "outra janela esta em curso (lock $G1CAL_LOCK)"

if [ ${#FALHAS[@]} -gt 0 ]; then echo "RECUSADO (nada foi tocado: voxtype, GPU e CUDA intactos):"; printf ' - %s\n' "${FALHAS[@]}"; exit 2; fi

# ---------------------------------------------------------------- plano
linha_cmd() { # nome ngl prompt forca
  local pf=PROMPT_$3 d=DIR_REF_$3; local forca=""; [ "$4" = 1 ] && forca=" --g1-forca \$G1_SAIDA/${!d}/ids.txt"
  echo "CUDA_VISIBLE_DEVICES=<uuid da 3080 Ti> timeout -k 10 <min($TETO_RUN, restante da janela)> g1-dump -m <GGUF> -p <prompt $3> -ngl $2 --no-op-offload --no-host -fit off -t 16 -c 4096 -b 4096 -ub 4096 --g1-dir \$G1CAL_SAIDA/g1cal-$1 --g1-re <RE do G-1> --g1-steps 4$forca"
}
echo "== plano da janela (teto total ${TETO_JANELA}s; por execucao ate ${TETO_RUN}s); voxtype estado inicial: $INI =="
for c in "${CFGS[@]}"; do IFS='|' read -r n ngl pr fo tp <<< "$c"; echo "[$tp] $n"; echo "    $(linha_cmd "$n" "$ngl" "$pr" "$fo")"; done
if [ "$SECO" = 1 ]; then
  echo "== --seco: conferencias todas OK (CRITERIO.sha256, binarios, referencia CPU, GPU/UUID/potencia, ocupacao, pastas, lock). NAO parei o voxtype e NAO rodei CUDA. =="
  [ "$INI" = active ] && echo "(na janela real: systemctl --user stop voxtype, confirmar inactive, rodar, religar e confirmar active)"
  exit 0
fi

# ---------------------------------------------------------------- janela real
mkdir -p "$G1CAL_LOGS" || exit 2
LOG=$G1CAL_LOGS/janela.log; : > "$LOG" || exit 2
say() { echo "$*" | tee -a "$LOG"; }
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
  "$SYSCTL" --user stop voxtype || { say "stop do voxtype falhou: nada de CUDA foi chamado"; exit 2; }
  sleep 3
  est=$("$SYSCTL" --user is-active voxtype 2> /dev/null)
  [ "$est" = inactive ] || { say "voxtype continua '$est' apos o stop: nada de CUDA foi chamado"; exit 2; }
fi
say "voxtype parado: inactive (estado inicial: $INI)"
[ -z "$(apps_compute)" ] || { say "ainda ha processo de computacao na GPU com o voxtype parado: $(apps_compute | tr '\n' ';'); nada de CUDA foi chamado"; exit 2; }
MEMU=$(smi_q --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -dc 0-9)
[ "${MEMU:-99999}" -le "$MEM_MAX_MIB" ] || { say "memoria de GPU em uso ($MEMU MiB) acima de $MEM_MAX_MIB MiB com o voxtype parado; nada de CUDA foi chamado"; exit 2; }
{ echo "inicio=$(date -Is) uuid=$UUID power.limit=$POT voxtype_inicial=$INI teste=${G1CAL_TESTE:-0}"; sha256sum "$BIN_DUMP"; cat "$LASTRO_REF_BUILD_CUDA/identidade-build.txt" 2> /dev/null; "$SMI" --query-gpu=name,driver_version,memory.total --format=csv,noheader; } >> "$LOG" 2>&1

RES=(); REPROVA=0; SEMPROVA=0; FEITAS=(); T0=$(date +%s); PARAR=0
nota() { RES+=("$*"); say "$*"; }
for c in "${CFGS[@]}"; do
  IFS='|' read -r n ngl pr fo tp <<< "$c"
  if [ "$PARAR" = 1 ]; then nota "$n: NAO EXECUTADO (janela encerrada por falha anterior)"; SEMPROVA=1; continue; fi
  REST=$((TETO_JANELA - ($(date +%s) - T0)))
  if [ "$REST" -le 20 ]; then nota "$n: NAO EXECUTADO (teto de ${TETO_JANELA}s da janela esgotado): SEM PROVA"; SEMPROVA=1; PARAR=1; continue; fi
  TMO=$TETO_RUN; [ "$REST" -lt "$TMO" ] && TMO=$REST
  if [ -n "$(estranhos)" ]; then nota "$n: REPROVA (GPU ocupada por outro processo antes da execucao: $(estranhos | tr '\n' ';'))"; REPROVA=1; PARAR=1; continue; fi
  D=$G1CAL_SAIDA/g1cal-$n; pf=PROMPT_$pr; dr=DIR_REF_$pr
  mkdir "$D" || { nota "$n: SEM PROVA (nao criou $D)"; SEMPROVA=1; PARAR=1; continue; }
  ARGS=(-m "$GROOT_GGUF" -p "$(cat "${!pf}")" -ngl "$ngl" --no-op-offload --no-host -fit off -t 16 -c 4096 -b 4096 -ub 4096 --g1-dir "$D" --g1-re "$RE" --g1-steps 4)
  [ "$fo" = 1 ] && ARGS+=(--g1-forca "$G1_SAIDA/${!dr}/ids.txt")
  "$SMI" -i "$UUID" --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 1 > "$G1CAL_LOGS/$n.nvidia-smi.csv" 2>&1 & MONPIDS=($!)
  "$SMI" pmon -s um -d 1 > "$G1CAL_LOGS/$n.pmon.txt" 2>&1 & MONPIDS+=($!)
  say "[$tp] $n: ngl=$ngl prompt=$pr forca=$fo teto=${TMO}s inicio=$(date +%T)"
  TI=$(date +%s)
  CUDA_VISIBLE_DEVICES=$UUID timeout -k 10 "$TMO" "$BIN_DUMP" "${ARGS[@]}" > "$G1CAL_LOGS/$n.out" 2> "$G1CAL_LOGS/$n.err"; RC=$?
  DT=$(( $(date +%s) - TI ))
  for p in "${MONPIDS[@]}"; do kill "$p" 2> /dev/null; done; wait 2> /dev/null; MONPIDS=()
  echo "rc=$RC segundos=$DT" > "$G1CAL_LOGS/$n.rc"
  PICO=$(awk -F', *' 'NR>1{gsub(/[^0-9]/,"",$2); if($2+0>m)m=$2+0} END{print m+0}' "$G1CAL_LOGS/$n.nvidia-smi.csv" 2> /dev/null)
  VEZ="rc=$RC ${DT}s pico_memoria_gpu=${PICO}MiB"
  if [ "$RC" = 124 ] || [ "$RC" = 137 ]; then nota "$n: REPROVA (tempo estourado: teto ${TMO}s) $VEZ"; REPROVA=1; PARAR=1; continue; fi
  if [ "$RC" != 0 ]; then nota "$n: SEM PROVA (g1-dump saiu com $RC; ver $n.err) $VEZ"; SEMPROVA=1; PARAR=1; continue; fi
  if [ -n "$(estranhos)" ]; then nota "$n: REPROVA (processo estranho na GPU apos a execucao: $(estranhos | tr '\n' ';')) $VEZ"; REPROVA=1; PARAR=1; continue; fi
  if [ "$tp" = portao ]; then
    esp=$(awk -v k="$pr" '$1==k{print $2}' "$REF/resultados/digests.txt"); got=$(digest_dump "$D")
    echo "digest_portao=$got esperado=$esp" >> "$LOG"
    if [ "$got" != "$esp" ]; then nota "$n: REPROVA (portao: -ngl 0 diferente do digest da referencia CPU; esperado $esp, obtido $got) $VEZ"; REPROVA=1; PARAR=1; continue; fi
    nota "$n: portao OK (digest igual a $pr da referencia CPU) $VEZ"
  else nota "$n: executada $VEZ"; fi
  FEITAS+=("$n")
done

# voxtype volta ANTES da analise (a analise e so CPU)
if [ "$ALTEROU" = 1 ]; then
  ALTEROU=0
  if "$SYSCTL" --user start voxtype; then est=$("$SYSCTL" --user is-active voxtype 2> /dev/null); say "voxtype religado: $est"; [ "$est" = active ] || { say "FALHA: voxtype nao ficou active"; ALTEROU=0; ERRO_VOX=1; }
  else say "FALHA ao religar o voxtype"; ERRO_VOX=1; fi
fi
ERRO_VOX=${ERRO_VOX:-0}

# ---------------------------------------------------------------- analise (CPU, sem GPU)
ANA=(python3 -I -B "$AQUI/analisa-calibracao.py" --saida "$G1CAL_LOGS/analise"); OF=()
tem() { local x; for x in "${FEITAS[@]:-}"; do [ "$x" = "$1" ] && return 0; done; return 1; }
if tem ngl0-p1; then ANA+=(--par ngl0-p1 "$G1_SAIDA/g1-p1" "$G1CAL_SAIDA/g1cal-ngl0-p1" 99); fi
for par in "ngl16-p1:p1:26" "ngl16-p2:p2:26" "ngl16-p1-rep:p1:26" "ngl10-p1:p1:32"; do IFS=: read -r n pr k <<< "$par"; tem "$n" && ANA+=(--par "$n" "$G1_SAIDA/g1-$pr" "$G1CAL_SAIDA/g1cal-$n" "$k"); done
for n in ngl16-p1 ngl16-p2; do tem "$n" && OF+=("$n"); done
if tem ngl16-p1 && tem ngl16-p1-rep; then ANA+=(--det ngl16-p1-vs-rep "$G1CAL_SAIDA/g1cal-ngl16-p1" "$G1CAL_SAIDA/g1cal-ngl16-p1-rep" ngl16-p1-rep); fi
if [ ${#OF[@]} -gt 0 ]; then ANA+=(--oficial "$(IFS=,; echo "${OF[*]}")"); fi
AR=NA
if [ ${#FEITAS[@]} -gt 0 ]; then
  say "== analise (CPU) =="; "${ANA[@]}" 2>&1 | tee -a "$LOG"; AR=${PIPESTATUS[0]}; say "analisador rc=$AR"
  for n in "${FEITAS[@]}"; do
    python3 -I -B "$REF/cobertura.py" "$G1CAL_SAIDA/g1cal-$n" completo 4 > "$G1CAL_LOGS/$n.cobertura.txt" 2>&1; CR=$?
    say "cobertura $n rc=$CR"; [ "$CR" = 0 ] || SEMPROVA=1
  done
  case $AR in 0) ;; 3) REPROVA=1;; *) SEMPROVA=1;; esac
fi
# configuracoes obrigatorias que nao rodaram contam como SEM PROVA
for c in "${CFG_OBRIG[@]}"; do n=${c%%|*}; tem "$n" || SEMPROVA=1; done

# ---------------------------------------------------------------- resumo
if [ "$REPROVA" = 1 ]; then V=REPROVA; COD=3; elif [ "$SEMPROVA" = 1 ]; then V="SEM PROVA"; COD=4; else V=COMPLETA; COD=0; fi
[ "$ERRO_VOX" = 0 ] || COD=5
{ echo "janela: $V (codigo $COD) fim=$(date -Is) duracao=$(( $(date +%s) - T0 ))s voxtype_inicial=$INI erro_voxtype=$ERRO_VOX"; printf '%s\n' "${RES[@]}"; echo "analise: rc=$AR (ver analise/RESULTADO.md)"; echo "sem repeticao automatica: nova tentativa so por novo pedido, em pasta de logs nova"; } > "$G1CAL_LOGS/RESULTADO-janela.txt"
echo "$(date -Is) $G1CAL_LOGS $V" >> "$G1CAL_LOCK"
cat "$G1CAL_LOGS/RESULTADO-janela.txt"
exit "$COD"
