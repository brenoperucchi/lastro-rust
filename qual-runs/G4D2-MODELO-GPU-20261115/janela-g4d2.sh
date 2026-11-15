#!/usr/bin/env bash
# Roteiro da janela da 3080 Ti do G4d2 (criterio: CRITERIO.md ao lado, congelado por CONGELADO.sha256 ANTES da execucao). Perfil FIXO: roda
#   gpu_modelo_ --ignored --nocapture --test-threads=1   (os dois testes de GPU do arquivo tests/modelo_gpu.rs: o do veredito e o de erros, falha no meio e determinismo)
# com teto padrao de 300 s. UMA execucao; depois de REPROVA ou SEM PROVA nao se repete (um log novo por execucao, sem reaproveitar).
# Roda depois da revisao do criterio e do codigo, com aval do Breno ou por delegacao de 14/11 (item 2), registrado no relatorio. Roda a partir de QUALQUER pasta; confere o CONGELADO.sha256 na raiz do repo.
# Uso (nenhum argumento; tudo por ambiente):
#   LASTRO_GPU_UUID=<uuid da 3080 Ti>      obrigatorio (nunca a 5090)
#   LASTRO_JANELA_BIN=<binario de teste modelo_gpu-*>  obrigatorio (arquivo executavel)
#   LASTRO_JANELA_LOG=<log novo>           obrigatorio (nao pode existir: uma execucao por log)
#   GROOT_GGUF=<gguf do Groot>             obrigatorio (arquivo regular existente)
#   LASTRO_G4D2_REF=<pasta das referencias CPU>   obrigatorio (pasta com p1/, p2/, p4/ gerados por g4d2_gera_referencia_cpu, 9 arquivos)
#   LASTRO_G4D2_SAIDA=<tabela tsv nova>     obrigatorio (nao pode existir)
#   LASTRO_JANELA_TETO=<s>                 opcional: inteiro positivo ate 300 (padrao 300)
# A calibracao (calib-g4d2-p1p2.tsv) e lida da pasta do roteiro; os dumps (DUMP.sha256) sao conferidos em ~/.cache/lastro-testes. Tudo e validado ANTES de parar o voxtype e de abrir CUDA. Consulta que
# falhe ou volte em formato invalido recusa a janela e, se o voxtype ja foi parado, religa e confere. Depois do stop a lista de processos
# de computacao tem de estar VAZIA (qualquer PID, inclusive voxtype, recusa; o roteiro nunca mata processo alheio).
set -u; set -C
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID}
BIN=${LASTRO_JANELA_BIN:?defina LASTRO_JANELA_BIN}
LOG=${LASTRO_JANELA_LOG:?defina LASTRO_JANELA_LOG}
GROOT=${GROOT_GGUF:-}
REF=${LASTRO_G4D2_REF:?defina LASTRO_G4D2_REF}
SAIDA_TSV=${LASTRO_G4D2_SAIDA:?defina LASTRO_G4D2_SAIDA}
TETO=${LASTRO_JANELA_TETO-300}
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CRITERIO="$AQUI/CRITERIO.md"
CALIB="$AQUI/calib-g4d2-p1p2.tsv"
RAIZ=$(cd "$AQUI/../.." && pwd)
ARGS=(gpu_modelo_ --ignored --nocapture --test-threads=1)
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
[ -f "$CRITERIO" ] || recusa "CRITERIO.md ausente ao lado do roteiro"
[ -f "$CALIB" ] || recusa "calib-g4d2-p1p2.tsv ausente ao lado do roteiro"
[ -d "$REF/p1" ] && [ -d "$REF/p2" ] && [ -d "$REF/p4" ] || recusa "LASTRO_G4D2_REF sem as pastas p1, p2 e p4"
[ -f "$AQUI/REF.sha256" ] || recusa "REF.sha256 ausente ao lado do roteiro"
[ "$(wc -l < "$AQUI/REF.sha256")" = 9 ] || recusa "REF.sha256 nao tem as 9 referencias"
( cd "$REF" && sha256sum -c --quiet "$AQUI/REF.sha256" ) >> "$LOG" 2>&1 || recusa "as referencias CPU em LASTRO_G4D2_REF nao conferem com REF.sha256"
[ "$(cd "$REF" && find p1 p2 p4 -type f | wc -l)" = 9 ] || recusa "LASTRO_G4D2_REF tem arquivos a mais ou a menos que os 9 do REF.sha256"
# os dumps do llama.cpp que o teste le (ids.txt, model.input_embed, result_norm, result_output, l_out e ffn_moe_topk das 40 camadas nos 5 passos de p1, p2 e p4) tambem sao congelados
[ -f "$AQUI/DUMP.sha256" ] && [ "$(wc -l < "$AQUI/DUMP.sha256")" = 2493 ] || recusa "DUMP.sha256 ausente ou sem as 2493 linhas"
( cd "${HOME:?}/.cache/lastro-testes" && sha256sum -c --quiet "$AQUI/DUMP.sha256" ) >> "$LOG" 2>&1 || recusa "os dumps do llama.cpp em ~/.cache/lastro-testes nao conferem com DUMP.sha256"
[ ! -e "$SAIDA_TSV" ] || recusa "a tabela $SAIDA_TSV ja existe (uma execucao por tabela)"
# tudo que o criterio congelou tem de conferir byte a byte (o CONGELADO.sha256 usa caminhos a partir da raiz do repositorio)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere: o criterio, o teste ou a calibracao mudaram depois do congelamento"
registra "git HEAD: $(git -C "$RAIZ" rev-parse HEAD 2>/dev/null || echo indisponivel)"
registra "git status --porcelain (linhas): $(git -C "$RAIZ" status --porcelain 2>/dev/null | wc -l)"
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "calibracao sha256: $(sha256sum "$CALIB" | cut -d' ' -f1)"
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
# variaveis que mudam o que o teste mede nao podem vir do shell (o teste usa os casos e dumps padrao, os mesmos da calibracao)
unset LASTRO_G4D2_CASOS LASTRO_G4D2_CALIB LASTRO_G4D2_TRAB LASTRO_TESTES_DIR G1_DUMP_P1 G1_DUMP_P2 G1_DUMP_P3 G1_DUMP_P4 LASTRO_DUMP_IR
unset LASTRO_G4D1_REF LASTRO_G4D1_CASOS LASTRO_G4D1_CASO LASTRO_G4D1_CALIB LASTRO_G4D1_CALIB_TSV LASTRO_G4D1_SAIDA LASTRO_G4D1_TRAB LASTRO_G4A_REF LASTRO_G4A_CASOS LASTRO_G4A_CASO LASTRO_G4B_REF LASTRO_G4B_CASOS LASTRO_G4B_CASO LASTRO_G4C_REF LASTRO_G4C_CASOS LASTRO_G4C_CASO LASTRO_G4C_SAIDA
CUDA_VISIBLE_DEVICES=$UUID LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" LASTRO_G4D2_REF="$REF" LASTRO_G4D2_CALIB_TSV="$CALIB" LASTRO_G4D2_SAIDA="$SAIDA_TSV" timeout -k 10 "$TETO" "$BIN" "${ARGS[@]}" >> "$LOG" 2>&1
rc=$?; registra "teste rc=$rc fim $(date +%T)"; exit $rc
