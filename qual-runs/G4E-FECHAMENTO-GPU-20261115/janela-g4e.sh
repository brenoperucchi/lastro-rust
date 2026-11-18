#!/usr/bin/env bash
# Roteiro da janela da 3080 Ti da G4e (criterio: CRITERIO.md ao lado, congelado por CONGELADO.sha256 ANTES da execucao). UMA execucao por log.
# Dois perfis FIXOS, escolhidos por LASTRO_JANELA_PERFIL (obrigatorio):
#   base  1. regressao do Granite na GPU: o binario de teste motor_gpu (31 fixtures do simulador, sem --ignored), com MOE_RT_REQUIRE_GPU=1, teto proprio de 60 s;
#         2. o teste gpu_g4e_fechamento do binario fechamento_g4e (VRAM medida, velocidade medida, logits contra o dump), com o que sobrar do teto total.
#         Teto TOTAL padrao de 300 s (maximo 300).
#   p3    so o teste gpu_g4e_p3 (2.217 tokens token a token). Teto padrao e maximo de 600 s. So roda com a decisao do exec registrada (ver CRITERIO.md, secao 6).
# Roda depois da revisao do criterio e do codigo, com aval do Breno ou por delegacao de 14/11 (item 2), registrado no relatorio. Roda a partir de QUALQUER pasta.
# Uso (nenhum argumento; tudo por ambiente):
#   LASTRO_GPU_UUID=<uuid da 3080 Ti>          obrigatorio (nunca a 5090)
#   LASTRO_JANELA_PERFIL=base|p3               obrigatorio
#   LASTRO_JANELA_BIN=<binario fechamento_g4e-*>   obrigatorio (arquivo executavel)
#   LASTRO_JANELA_BIN_GRANITE=<binario motor_gpu-*> obrigatorio no perfil base (executavel); ignorado no p3
#   LASTRO_JANELA_LOG=<log novo>               obrigatorio (nao pode existir)
#   GROOT_GGUF=<gguf do Groot>                 obrigatorio (arquivo regular legivel)
#   LASTRO_G4E_SAIDA=<tabela tsv nova>         obrigatorio (nao pode existir)
#   LASTRO_JANELA_TETO=<s>                     opcional: inteiro positivo, ate 300 (base) ou 600 (p3)
# Tudo e validado ANTES de parar o voxtype e de abrir CUDA. Depois do stop a lista de processos de computacao tem de estar VAZIA (qualquer PID, inclusive
# voxtype, recusa; o roteiro nunca mata processo alheio). A memoria usada pela placa nesse instante (nvidia-smi, MiB inteiro) vira LASTRO_G4E_BASE_BYTES: o que
# o desktop ocupa, descontado do orcamento e do pico do processo.
set -u; set -C
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID}
PERFIL=${LASTRO_JANELA_PERFIL:?defina LASTRO_JANELA_PERFIL (base ou p3)}
BIN=${LASTRO_JANELA_BIN:?defina LASTRO_JANELA_BIN}
BING=${LASTRO_JANELA_BIN_GRANITE:-}
LOG=${LASTRO_JANELA_LOG:?defina LASTRO_JANELA_LOG}
GROOT=${GROOT_GGUF:-}
SAIDA_TSV=${LASTRO_G4E_SAIDA:?defina LASTRO_G4E_SAIDA}
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CRITERIO="$AQUI/CRITERIO.md"
CALIB="$AQUI/../G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
RAIZ=$(cd "$AQUI/../.." && pwd)
case $PERFIL in
  base) TETO_PADRAO=300; TETO_MAX=300; ARGS=(gpu_g4e_fechamento --ignored --nocapture --test-threads=1) ;;
  p3)   TETO_PADRAO=600; TETO_MAX=600; ARGS=(gpu_g4e_p3 --ignored --nocapture --test-threads=1) ;;
  *)    echo "RECUSADO: LASTRO_JANELA_PERFIL '$PERFIL' invalido (base ou p3)"; exit 2 ;;
esac
TETO=${LASTRO_JANELA_TETO-$TETO_PADRAO}
TETO_GRANITE=60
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
[[ "$TETO" =~ ^[1-9][0-9]{0,2}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || recusa "LASTRO_JANELA_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX no perfil $PERFIL)"
[ -n "$GROOT" ] || recusa "GROOT_GGUF nao definido"
[ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
[ -f "$BIN" ] && [ -x "$BIN" ] || recusa "LASTRO_JANELA_BIN nao e um arquivo executavel"
if [ "$PERFIL" = base ]; then
  [ -n "$BING" ] && [ -f "$BING" ] && [ -x "$BING" ] || recusa "LASTRO_JANELA_BIN_GRANITE nao e um arquivo executavel (obrigatorio no perfil base)"
fi
[ -f "$CRITERIO" ] || recusa "CRITERIO.md ausente ao lado do roteiro"
[ -f "$CALIB" ] || recusa "calib-g4d2-p1p2.tsv ausente na pasta da G4d2"
[ -f "$AQUI/DUMP.sha256" ] && [ "$(wc -l < "$AQUI/DUMP.sha256")" = 22 ] || recusa "DUMP.sha256 ausente ou sem as 22 linhas (ids e result_output do p2 e do p3)"
( cd "${HOME:?}/.cache/lastro-testes" && sha256sum -c --quiet "$AQUI/DUMP.sha256" ) >> "$LOG" 2>&1 || recusa "os dumps do llama.cpp em ~/.cache/lastro-testes nao conferem com DUMP.sha256"
[ ! -e "$SAIDA_TSV" ] || recusa "a tabela $SAIDA_TSV ja existe (uma execucao por tabela)"
# tudo que o criterio congelou tem de conferir byte a byte (caminhos a partir da raiz do repositorio)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere: o criterio, o teste ou o roteiro mudaram depois do congelamento"
# o caminho do Granite continua IDENTICO ao commit de partida (criterio, secao 3, item b2)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/GRANITE-INTOCADO.sha256" ) >> "$LOG" 2>&1 || recusa "GRANITE-INTOCADO.sha256 nao confere: algum arquivo de rust/moe-rt mudou desde o commit de partida"
registra "git HEAD: $(git -C "$RAIZ" rev-parse HEAD 2>/dev/null || echo indisponivel)"
registra "git status --porcelain (linhas): $(git -C "$RAIZ" status --porcelain 2>/dev/null | wc -l)"
registra "perfil: $PERFIL"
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
consulta --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
echo "$SAIDA" | grep -Eq '^[0-9]+, [0-9]+$' || recusa "memoria da placa em formato invalido: $SAIDA"
BASE_MIB=${SAIDA%%,*}
registra "memoria usada pela placa sem processo de computacao (base de outros): ${BASE_MIB} MiB; total ${SAIDA##*, } MiB"
BASE_BYTES=$((BASE_MIB * 1048576))
registra "binario sha256: $(sha256sum "$BIN" | cut -d' ' -f1)"
[ "$PERFIL" = base ] && registra "binario do Granite sha256: $(sha256sum "$BING" | cut -d' ' -f1)"
INICIO=$(date +%s)
registra "inicio $(date +%T)"
# variaveis que mudam o que o teste mede nao podem vir do shell (contexto 32.768, KV F32, dumps padrao)
unset LASTRO_G4E_CTX LASTRO_G4E_KV LASTRO_TESTES_DIR G1_DUMP_P1 G1_DUMP_P2 G1_DUMP_P3 G1_DUMP_P4 LASTRO_DUMP_IR LASTRO_GEMV LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE LASTRO_RASCUNHO LASTRO_CACHE LASTRO_CACHE_FIOS
# desde 16/11/2026 o padrao do motor e v2a (denso e experts) e grade (experts agrupados); esta janela mede v1 e ref (goldens bit a bit)
export LASTRO_GEMV=v1
export LASTRO_GEMV_EXPERT=v1
export LASTRO_EXPERTS_GRADE=ref
# desde 18/11/2026 o padrao e rascunho fixo e copia paralela; esta janela mede ref
export LASTRO_RASCUNHO=ref
export LASTRO_CACHE=ref
unset LASTRO_G4D2_REF LASTRO_G4D2_CASOS LASTRO_G4D2_CALIB LASTRO_G4D2_TRAB LASTRO_G4D1_REF LASTRO_G4A_REF LASTRO_G4B_REF LASTRO_G4C_REF
RC=0
if [ "$PERFIL" = base ]; then
  # 3a. regressao do Granite (fixtures do simulador no backend CUDA); sem --ignored; MOE_RT_REQUIRE_GPU=1 falha se nao houver GPU
  CUDA_VISIBLE_DEVICES=$UUID MOE_RT_REQUIRE_GPU=1 timeout -k 10 "$TETO_GRANITE" "$BING" --test-threads=1 >> "$LOG" 2>&1
  rg=$?; registra "granite (motor_gpu) rc=$rg"
  [ $rg -eq 0 ] || RC=$rg
fi
AGORA=$(date +%s); RESTANTE=$((TETO - (AGORA - INICIO)))
if [ "$RESTANTE" -lt 20 ]; then registra "SEM PROVA: restam $RESTANTE s do teto para o teste do Groot"; [ $RC -ne 0 ] || RC=124; exit $RC; fi
# 3b. o teste do Groot
CUDA_VISIBLE_DEVICES=$UUID LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" LASTRO_G4E_CALIB_TSV="$CALIB" LASTRO_G4E_SAIDA="$SAIDA_TSV" LASTRO_G4E_BASE_BYTES="$BASE_BYTES" timeout -k 10 "$RESTANTE" "$BIN" "${ARGS[@]}" >> "$LOG" 2>&1
rc=$?; registra "teste rc=$rc fim $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio)"
[ $rc -eq 0 ] || RC=$rc
exit $RC
