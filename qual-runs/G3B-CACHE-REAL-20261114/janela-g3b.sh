#!/usr/bin/env bash
# Roteiro da janela ADICIONAL da 3080 Ti (G3b, criterio v2: CRITERIO-v2.md). Perfil FIXO: roda exatamente
#   gpu_cache_acerto_bytes_e_produto --exact --ignored --nocapture --test-threads=1
# com teto padrao de 300 s. NAO foi o roteiro usado em 14/11 (ver RELATORIO.md). So roda com aval do Breno.
# Uso (nenhum argumento; tudo por ambiente):
#   LASTRO_GPU_UUID=<uuid da 3080 Ti>   obrigatorio
#   LASTRO_JANELA_BIN=<binario de teste>  obrigatorio (arquivo executavel)
#   LASTRO_JANELA_LOG=<log novo>          obrigatorio (nao pode existir: uma execucao por log)
#   GROOT_GGUF=<gguf do Groot>            obrigatorio (arquivo regular existente); passado explicitamente ao teste
#   LASTRO_JANELA_TETO=<s>                opcional: inteiro positivo ate 300 (padrao 300)
# Tudo e validado ANTES de parar o voxtype e de abrir CUDA. Consulta que falhe ou volte em formato invalido recusa a janela e, se o
# voxtype ja foi parado, religa e confere. Depois do stop a lista de processos de computacao tem de estar VAZIA (qualquer PID,
# inclusive voxtype, recusa; o roteiro nunca mata processo alheio).
set -u; set -C
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID}
BIN=${LASTRO_JANELA_BIN:?defina LASTRO_JANELA_BIN}
LOG=${LASTRO_JANELA_LOG:?defina LASTRO_JANELA_LOG}
GROOT=${GROOT_GGUF:-}
TETO=${LASTRO_JANELA_TETO-300}
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CRITERIO="$AQUI/CRITERIO-v2.md"
ARGS=(gpu_cache_acerto_bytes_e_produto --exact --ignored --nocapture --test-threads=1)
ALTEROU=0
registra() { echo "$*" | tee -a "$LOG"; }
restaura() {
  local rc=$?
  if [ "$ALTEROU" = 1 ]; then
    ALTEROU=0; systemctl --user start voxtype; local e; e=$(systemctl --user is-active voxtype 2>/dev/null)
    registra "voxtype religado: $e"; [ "$e" = active ] || rc=5
  fi
  exit $rc
}
recusa() { registra "RECUSADO: $*"; exit 2; }
# 1. configuracao, antes de qualquer consulta, stop ou CUDA
[ ! -e "$LOG" ] || { echo "RECUSADO: o log $LOG ja existe (uma execucao por log)"; exit 2; }
: > "$LOG" || exit 2
trap restaura EXIT
[[ "$TETO" =~ ^[1-9][0-9]{0,2}$ ]] && [ "$TETO" -le 300 ] || recusa "LASTRO_JANELA_TETO invalido '$TETO' (inteiro positivo ate 300)"
[ -n "$GROOT" ] || recusa "GROOT_GGUF nao definido"
[ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
[ -f "$BIN" ] && [ -x "$BIN" ] || recusa "LASTRO_JANELA_BIN nao e um arquivo executavel"
[ -f "$CRITERIO" ] || recusa "CRITERIO-v2.md ausente ao lado do roteiro"
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "groot: <dir>/$(basename "$GROOT") $(stat -c %s "$GROOT") bytes"
registra "teste: ${ARGS[*]} (teto ${TETO} s)"
# 2. GPU
consulta() { SAIDA=$(nvidia-smi -i "$UUID" "$@" 2>&1); local rc=$?; [ $rc -eq 0 ] || recusa "nvidia-smi $* falhou (rc=$rc)"; }
ocupacao() {  # $1 = rotulo, $2 = 1 se o voxtype e tolerado (so antes do stop), 0 se a lista tem de estar vazia
  consulta --query-compute-apps=pid,name --format=csv,noheader
  local n=0 outros=0 l
  while IFS= read -r l; do
    [ -z "$l" ] && continue
    echo "$l" | grep -Eq '^[0-9]+, .+' || recusa "linha de processo em formato invalido: $l"
    n=$((n+1))
    if [ "$2" = 1 ] && echo "$l" | grep -q '/usr/bin/voxtype$'; then :; else outros=$((outros+1)); fi
  done <<< "$SAIDA"
  registra "ocupacao ($1): $n processo(s) de computacao, $outros nao tolerado(s)"
  [ "$outros" = 0 ] || recusa "GPU ocupada ($1)"
}
consulta --query-gpu=uuid,name,power.limit --format=csv,noheader
echo "$SAIDA" | grep -Eq "^$UUID, NVIDIA GeForce RTX 3080 Ti, 370\.00 W$" || recusa "placa/uuid/potencia diferentes do esperado: $SAIDA"
registra "placa: GPU-[uuid mascarado], NVIDIA GeForce RTX 3080 Ti, 370.00 W"
ocupacao antes-do-stop 1
INI=$(systemctl --user is-active voxtype 2>/dev/null); case $INI in active|inactive) ;; *) recusa "voxtype ilegivel: '$INI'";; esac
registra "voxtype inicial=$INI"
if [ "$INI" = active ]; then
  ALTEROU=1; systemctl --user stop voxtype || recusa "systemctl stop falhou"
  sleep "${LASTRO_JANELA_ESPERA_STOP:-3}"; [ "$(systemctl --user is-active voxtype 2>/dev/null)" = inactive ] || recusa "voxtype nao parou"
fi
ocupacao depois-do-stop 0
registra "binario sha256: $(sha256sum "$BIN" | cut -d' ' -f1)"
registra "inicio $(date +%T)"
CUDA_VISIBLE_DEVICES=$UUID LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" timeout -k 10 "$TETO" "$BIN" "${ARGS[@]}" >> "$LOG" 2>&1
rc=$?; registra "teste rc=$rc fim $(date +%T)"; exit $rc
