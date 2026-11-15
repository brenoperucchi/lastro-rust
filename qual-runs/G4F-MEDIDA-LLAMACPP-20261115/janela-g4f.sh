#!/usr/bin/env bash
# Roteiro da janela da 3080 Ti da G4f: MEDIDA do llama.cpp com o Groot Q8_0 (criterio: CRITERIO.md ao lado, congelado por CONGELADO.sha256 ANTES da execucao).
# UMA execucao por perfil e por log. Perfis: base (p2: 53 tokens + 16 passos; teto 600 s) e p3 (2.217 tokens + 16 passos; teto 900 s). Tres series (ordem S1, S3, S2), uma
# apos a outra, cada uma com um processo novo de llama-server. Roda a partir de QUALQUER pasta. Nao e aprovacao: so mede.
# Ambiente (tudo obrigatorio, exceto o que diz "opcional"):
#   LASTRO_GPU_UUID=<uuid da 3080 Ti>      (nunca a 5090)
#   LASTRO_JANELA_PERFIL=base|p3
#   LASTRO_G4F_BIN=<llama-server do build novo>      LASTRO_G4F_BUILD=<pasta desse build>
#   LASTRO_REF_BUILD_CUDA=<pasta do build CUDA do G-1>   LLAMA_SRC=<arvore do llama.cpp>
#   GROOT_GGUF=<gguf do Groot Q8_0>
#   LASTRO_JANELA_LOG=<log novo, sem UUID/IP/caminho pessoal>   LASTRO_G4F_SAIDA=<tabela tsv nova>   LASTRO_G4F_BRUTO=<pasta NOVA para os logs brutos do servidor, fora do git>
#   LASTRO_JANELA_TETO=<s> (opcional: inteiro positivo ate o maximo do perfil)     LASTRO_TESTES_DIR=<pasta dos dumps do G-1> (opcional; padrao $HOME/.cache/lastro-testes)
# Tudo e validado ANTES de parar o voxtype e de abrir CUDA. Depois do stop a lista de processos de computacao tem de estar VAZIA. O roteiro nunca mata processo alheio
# (so o PID do servidor que ele mesmo subiu) e nao apaga nada: os logs brutos ficam na pasta de bruto, para apagar a mao depois.
set -u; set -C
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID}
PERFIL=${LASTRO_JANELA_PERFIL:?defina LASTRO_JANELA_PERFIL (base ou p3)}
BIN=${LASTRO_G4F_BIN:?defina LASTRO_G4F_BIN}
BUILD=${LASTRO_G4F_BUILD:?defina LASTRO_G4F_BUILD}
REFCUDA=${LASTRO_REF_BUILD_CUDA:?defina LASTRO_REF_BUILD_CUDA}
SRC=${LLAMA_SRC:?defina LLAMA_SRC}
GROOT=${GROOT_GGUF:-}
LOG=${LASTRO_JANELA_LOG:?defina LASTRO_JANELA_LOG}
SAIDA_TSV=${LASTRO_G4F_SAIDA:?defina LASTRO_G4F_SAIDA}
BRUTO=${LASTRO_G4F_BRUTO:?defina LASTRO_G4F_BRUTO}
DUMPS=${LASTRO_TESTES_DIR:-${HOME:?}/.cache/lastro-testes}
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
CRITERIO="$AQUI/CRITERIO.md"; ANALISA="$AQUI/analisa-g4f.py"
BINARIOS_G1="$AQUI/../G1-CALIBRACAO-CPU-CUDA-20261114/BINARIOS-CUDA.sha256"
COMMIT_OK=0893ec98f5eafad36a43a72cd1c3723d72b0d03a
GGUF_SHA=7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
case $PERFIL in
  base) TETO_MAX=600; PIDS=p2; IDS_MEDIDA="$DUMPS/g1-p2/ids.txt"; N_S1=5; N_S2=5; N_S3=5 ;;
  p3)   TETO_MAX=900; PIDS=p3; IDS_MEDIDA="$DUMPS/g1-p3/ids.txt"; N_S1=3; N_S2=2; N_S3=3 ;;
  *)    echo "RECUSADO: LASTRO_JANELA_PERFIL '$PERFIL' invalido (base ou p3)"; exit 2 ;;
esac
IDS_DESCARTE="$DUMPS/g1-p2/ids.txt"
TETO=${LASTRO_JANELA_TETO-$TETO_MAX}
ALTEROU=0; SERVIDOR_PID=; RC=0
limpa() { sed -E -e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' -e 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' -e 's#/home/[^/ ]+#/<home>#g' -e 's#/Users/[^/ ]+#/<home>#g' \
  -e "s/$(hostname 2>/dev/null | sed 's/[^A-Za-z0-9_-]//g' | grep . || echo __sem_host__)/<host>/g"; }
registra() { echo "$*" | limpa | tee -a "$LOG"; }
derruba() {  # so o PID do servidor que este roteiro subiu
  local p=$SERVIDOR_PID i
  [ -n "$p" ] || return 0
  if kill -0 "$p" 2>/dev/null; then
    kill -TERM "$p" 2>/dev/null
    for i in $(seq 40); do kill -0 "$p" 2>/dev/null || break; sleep 0.25; done
    kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null
  fi
  wait "$p" 2>/dev/null; SERVIDOR_PID=
}
restaura() {
  local rc=$?
  derruba
  if [ "$ALTEROU" = 1 ]; then
    ALTEROU=0; systemctl --user start voxtype; local e; e=$(systemctl --user is-active voxtype 2>/dev/null)
    registra "voxtype religado: $e"; [ "$e" = active ] || rc=5
  fi
  exit $rc
}
recusa() { registra "RECUSADO: $*"; exit 2; }
# 1. configuracao, antes de qualquer consulta, stop ou CUDA
[ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe (uma execucao por log)"; exit 2; }
: > "$LOG" || exit 2
trap restaura EXIT
trap 'exit 143' INT TERM HUP
[[ "$TETO" =~ ^[1-9][0-9]{0,2}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || recusa "LASTRO_JANELA_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX no perfil $PERFIL)"
[ -n "$GROOT" ] && [ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
[ -f "$BIN" ] && [ -x "$BIN" ] || recusa "LASTRO_G4F_BIN nao e um arquivo executavel"
[ -d "$BUILD" ] && [ -f "$BUILD/CMakeCache.txt" ] && [ -f "$REFCUDA/CMakeCache.txt" ] || recusa "build novo ou build do G-1 sem CMakeCache.txt"
[ -f "$CRITERIO" ] && [ -f "$ANALISA" ] && [ -f "$BINARIOS_G1" ] || recusa "arquivo do criterio, do analisador ou BINARIOS-CUDA.sha256 ausente"
[ ! -e "$SAIDA_TSV" ] || recusa "a tabela ja existe (uma execucao por tabela)"
[ ! -e "$BRUTO" ] || recusa "a pasta de bruto ja existe (uma execucao por pasta)"
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere: o criterio, o roteiro ou o analisador mudaram depois do congelamento"
( cd "$DUMPS" && sha256sum -c --quiet "$AQUI/IDS.sha256" ) >> "$LOG" 2>&1 || recusa "os ids do G-1 nao conferem com IDS.sha256"
python3 -I "$ANALISA" autoteste >> "$LOG" 2>&1 || recusa "autoteste do analisador falhou"
mkdir -p "$BRUTO" || recusa "nao consegui criar a pasta de bruto"
BRUTO=$(cd "$BRUTO" && pwd -P)
MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); [ "${MEM_KB:-0}" -ge $((24 * 1048576)) ] || recusa "memoria disponivel ${MEM_KB:-0} kB < 24 GiB (o -lm none traz os pesos para a RAM)"
# argumentos das series (os mesmos da execucao e da defesa de parse)
COMUM=(-t 8 -np 1 -c 32768 -lm none --no-webui --host 127.0.0.1 --fit on --fit-target 1280 -lv 4)
ARGS_S1=(--cache-type-k f32 --cache-type-v f32 -b 2048 -ub 512)
ARGS_S3=(--cache-type-k f16 --cache-type-v f16 -b 2048 -ub 512)
ARGS_S2=(--cache-type-k f32 --cache-type-v f32 -b 2 -ub 1)  # -b 1 aborta na carga (sonda de 2 tokens, common.cpp get_sub_batch); -b 2 -ub 1 carrega e calcula token a token
# defesa de parse (GPU escondida, --version no FIM): QUALQUER falha de parse (rc diferente de 0, inclusive timeout, ou sem linha 'version: ') recusa ANTES do stop do voxtype
#FUNC-INICIO
confere_parse() {  # $1 = rotulo da serie, demais = argumentos proprios da serie
  local s=$1 out prc; shift
  out=$(CUDA_VISIBLE_DEVICES= timeout "${LASTRO_G4F_TIMEOUT_PARSE:-60}" "$BIN" -m "$GROOT" "${COMUM[@]}" --port 1 "$@" --version 2>&1 < /dev/null); prc=$?
  [ "$prc" = 0 ] || recusa "parse $s: rc=$prc $(echo "$out" | grep -iE 'error|invalid' | head -n1 | limpa)"
  echo "$out" | grep -q '^version: ' || recusa "parse $s: saida sem linha 'version:' $(echo "$out" | grep -iE 'error|invalid' | head -n1 | limpa)"
  registra "parse $s: ok"
}
confere_i6() {  # I6: prova de que o servidor subido por este roteiro usa a placa certa: o PID dele esta na lista de processos de computacao da placa $UUID e a VRAM esta acima da base B
  local l v; l=$(nvidia-smi -i "$UUID" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null) || return 1
  echo "$l" | awk -F, -v p="$1" '$1+0 == p {f=1} END {exit !f}' || return 1
  v=$(vram); [ "${v:-0}" -gt "$BASE_MIB" ] 2>/dev/null
}
confere_bin() {  # o binario executado tem de ser o llama-server do build conferido (I2/I3)
  [ "$(realpath -e -- "$BIN" 2>/dev/null)" = "$(realpath -e -- "$BUILD/bin/llama-server" 2>/dev/null)" ] || recusa "LASTRO_G4F_BIN nao e o bin/llama-server de LASTRO_G4F_BUILD"
}
#FUNC-FIM
confere_bin
confere_parse S1 "${ARGS_S1[@]}"
confere_parse S3 "${ARGS_S3[@]}"
confere_parse S2 "${ARGS_S2[@]}"
# identidade do binario (criterio, secao 5), tudo ANTES da GPU
[ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" = "$COMMIT_OK" ] || recusa "I1: commit do llama.cpp diferente de $COMMIT_OK"
[ -z "$(git -C "$SRC" status --porcelain 2>/dev/null)" ] || recusa "I1: arvore do llama.cpp com alteracoes"
for k in CMAKE_BUILD_TYPE CMAKE_CUDA_ARCHITECTURES GGML_CUDA GGML_NATIVE GGML_LLAMAFILE GGML_CPU_REPACK GGML_CUDA_FA GGML_CUDA_GRAPHS LLAMA_CURL CMAKE_C_COMPILER CMAKE_CXX_COMPILER \
         CMAKE_CUDA_COMPILER CMAKE_CUDA_HOST_COMPILER CMAKE_C_FLAGS CMAKE_CXX_FLAGS CMAKE_CUDA_FLAGS; do
  a=$(grep -m1 "^$k:" "$BUILD/CMakeCache.txt" | cut -d= -f2-); b=$(grep -m1 "^$k:" "$REFCUDA/CMakeCache.txt" | cut -d= -f2-)
  [ "$a" = "$b" ] || recusa "I2: $k difere do build do G-1 ('$a' x '$b')"
done
[ "$(grep -m1 '^CMAKE_CUDA_ARCHITECTURES:' "$BUILD/CMakeCache.txt" | cut -d= -f2-)" = 86 ] || recusa "I2: arquitetura CUDA do build novo nao e 86"
sha_lib() { sha256sum "$BUILD/bin/$1" 2>/dev/null | cut -d' ' -f1; }
BASE_ESP=$(awk '$2=="libggml-base.so.0.28.0" {print $1}' "$BINARIOS_G1"); [ -n "$BASE_ESP" ] && [ "$(sha_lib libggml-base.so.0.28.0)" = "$BASE_ESP" ] || recusa "I3: libggml-base.so.0.28.0 do build novo difere do G-1"
registra "git HEAD: $(git -C "$RAIZ" rev-parse HEAD 2>/dev/null || echo indisponivel)"
registra "git status --porcelain (linhas): $(git -C "$RAIZ" status --porcelain 2>/dev/null | wc -l)"
registra "perfil: $PERFIL (ids medidos: $PIDS; descarte por serie: p2) teto ${TETO} s"
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "llama.cpp commit: $COMMIT_OK, arvore limpa; build novo com as mesmas chaves do build CUDA do G-1 (arquitetura 86)"
for l in libggml-base.so.0.28.0 libggml-cuda.so.0.28.0 libggml-cpu.so.0.28.0 libllama.so.0.8.0 libllama-common.so.0.8.0; do
  n=$(sha_lib "$l"); e=$(awk -v f="$l" '$2==f {print $1}' "$BINARIOS_G1")
  registra "I3/I4 $l sha256 $n $([ "$n" = "$e" ] && echo igual-ao-G-1 || echo DIFERENCA-DECLARADA)"
done
registra "I5 llama-server sha256: $(sha256sum "$BIN" | cut -d' ' -f1)"
registra "I5 llama-server --version: $(CUDA_VISIBLE_DEVICES= "$BIN" --version 2>&1 | tr '\n' ' ' | limpa)"
G=$(sha256sum "$GROOT" | cut -d' ' -f1); [ "$G" = "$GGUF_SHA" ] || recusa "I7: sha256 do GGUF diferente do G-1"
registra "I7 groot: <dir>/$(basename "$GROOT") $(stat -c %s "$GROOT") bytes sha256 $G"
# 2. GPU
consulta() { SAIDA=$(nvidia-smi -i "$UUID" "$@" 2>&1); local rc=$?; [ $rc -eq 0 ] || recusa "nvidia-smi $* falhou (rc=$rc)"; }
ocupacao() {  # $1 rotulo, $2 = 1 se o voxtype e tolerado (so antes do stop)
  consulta --query-compute-apps=pid,name --format=csv,noheader
  local n=0 outros=0 l
  while IFS= read -r l; do
    [ -z "$l" ] && continue
    echo "$l" | grep -Eq '^[0-9]+, .+' || recusa "linha de processo em formato invalido"
    n=$((n+1))
    if [ "$2" = 1 ] && echo "$l" | grep -q '/usr/bin/voxtype$'; then :; else outros=$((outros+1)); fi
  done <<< "$SAIDA"
  registra "ocupacao ($1): $n processo(s) de computacao, $outros nao tolerado(s)"
  [ "$outros" = 0 ] || recusa "GPU ocupada ($1)"
}
consulta --query-gpu=uuid,name,power.limit --format=csv,noheader
echo "$SAIDA" | grep -Eq "^$UUID, NVIDIA GeForce RTX 3080 Ti, [0-9]+\.[0-9]+ W$" || recusa "placa ou uuid diferentes do esperado"
registra "placa: GPU-<uuid>, $(echo "$SAIDA" | cut -d, -f2,3)"
ocupacao antes-do-stop 1
INI=$(systemctl --user is-active voxtype 2>/dev/null); case $INI in active|inactive) ;; *) recusa "voxtype ilegivel: '$INI'";; esac
registra "voxtype inicial=$INI"
if [ "$INI" = active ]; then
  ALTEROU=1; systemctl --user stop voxtype || recusa "systemctl stop falhou"
  sleep "${LASTRO_JANELA_ESPERA_STOP:-3}"; [ "$(systemctl --user is-active voxtype 2>/dev/null)" = inactive ] || recusa "voxtype nao parou"
fi
ocupacao depois-do-stop 0
consulta --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
echo "$SAIDA" | grep -Eq '^[0-9]+, [0-9]+$' || recusa "memoria da placa em formato invalido"
BASE_MIB=${SAIDA%%,*}
registra "memoria usada pela placa sem processo de computacao (base B): ${BASE_MIB} MiB; total ${SAIDA##*, } MiB"
INICIO=$(date +%s); DEADLINE=$((INICIO + TETO))
registra "inicio $(date +%T)"
python3 -I "$ANALISA" cabecalho > "$SAIDA_TSV" 2>> "$LOG" || recusa "nao consegui criar a tabela"
restante() { echo $((DEADLINE - $(date +%s))); }
vram() { nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1; }
porta_livre() { python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
TEMP_ALTA=0
# uma serie: $1 = id, $2 = quantidade de medidas, demais = argumentos proprios da serie
serie() {
  local S=$1 N=$2; shift 2
  local PORTA t0 t k code rest bruto="$BRUTO/servidor-$S.log" ok=1 seq descarta ids http wall rc v tmp
  if [ "$(restante)" -lt 60 ]; then registra "SEM PROVA $S: restam $(restante) s do teto"; RC=3; return; fi
  registra "== serie $S: -c 32768 -lm none --fit on --fit-target 1280 (sem -ngl nem --n-cpu-moe) $* (medidas: $N)"
  PORTA=$(porta_livre) || { registra "SEM PROVA $S: sem porta livre"; RC=3; return; }
  t0=$(date +%s%N)
  CUDA_VISIBLE_DEVICES=$UUID "$BIN" -m "$GROOT" "${COMUM[@]}" --port "$PORTA" "$@" > "$bruto" 2>&1 < /dev/null &
  SERVIDOR_PID=$!
  while :; do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$PORTA/health" 2>/dev/null)
    [ "$code" = 200 ] && break
    kill -0 "$SERVIDOR_PID" 2>/dev/null || { registra "SEM PROVA $S: o servidor saiu antes de ficar pronto"; grep -iE 'error|fail|fit' "$bruto" | head -n 15 | limpa | tee -a "$LOG" > /dev/null; RC=3; derruba; return; }
    [ "$(restante)" -gt 20 ] || { registra "SEM PROVA $S: servidor nao ficou pronto dentro do teto"; RC=3; derruba; return; }
    sleep 0.5
  done
  registra "carga $S: $(( ($(date +%s%N) - t0) / 1000000 )) ms; VRAM depois da carga menos B: $(( $(vram) - BASE_MIB )) MiB"
  grep -iE 'fit|offload|layers|buffer size|KV|n_ctx|flash|compute capability|ggml_cuda_init|Device|n_batch|n_ubatch|model loaded|load' "$bruto" | head -n 300 | limpa | tee -a "$LOG" > /dev/null
  confere_i6 "$SERVIDOR_PID" || { registra "SEM PROVA $S: I6 o PID do servidor nao aparece na lista de processos de computacao da placa, ou a VRAM nao passou da base B"; RC=3; derruba; return; }
  registra "I6 $S: PID do servidor na lista de processos de computacao da placa, VRAM acima da base B"
  for seq in $(seq 0 "$N"); do
    if [ "$seq" = 0 ]; then descarta=1; ids=$IDS_DESCARTE; else descarta=0; ids=$IDS_MEDIDA; fi
    rest=$(restante); [ "$rest" -gt 15 ] || { registra "SEM PROVA $S: teto estourado antes do pedido $seq"; RC=3; break; }
    python3 -I "$ANALISA" pedido "$ids" "$BRUTO/pedido-$S-$seq.json" || { registra "SEM PROVA $S: pedido $seq nao montado"; RC=3; break; }
    t=$(date +%s%N)
    http=$(curl -sS --max-time "$((rest - 5))" -X POST -H 'Expect:' -H 'Content-Type: application/json' --data-binary "@$BRUTO/pedido-$S-$seq.json" -o "$BRUTO/resp-$S-$seq.json" -w '%{http_code}' "http://127.0.0.1:$PORTA/completion" 2> "$BRUTO/resp-$S-$seq.err"); rc=$?
    wall=$(( ($(date +%s%N) - t) / 1000000 )); [ $rc = 0 ] || http="curl$rc"
    v=$(( $(vram) - BASE_MIB ))
    tmp=$(nvidia-smi -i "$UUID" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1); [ "${tmp:-0}" -gt 80 ] 2>/dev/null && TEMP_ALTA=1
    python3 -I "$ANALISA" linha --resp "$BRUTO/resp-$S-$seq.json" --ids "$ids" --serie "$S" --perfil "$PERFIL" --seq "$seq" --descartado "$descarta" --wall-ms "$wall" --http "$http" --vram "$v" >> "$SAIDA_TSV" 2>> "$LOG" || { registra "SEM PROVA $S: analisador falhou no pedido $seq"; RC=3; break; }
    registra "$S pedido $seq ($([ $descarta = 1 ] && echo descartado-p2 || echo medido-$PIDS)): http=$http parede=${wall} ms VRAM-menos-B=${v} MiB temp=${tmp} C"
    grep -qE "SEM_PROVA" <<< "$(tail -n 1 "$SAIDA_TSV")" && { registra "SEM PROVA $S: pedido $seq invalido: $(tail -n 1 "$SAIDA_TSV" | cut -f5)"; RC=3; break; }
  done
  derruba
  registra "== fim da serie $S"
}
# ordem fixa S1, S3, S2: a serie cara (ub 1) por ultimo, um estouro do teto so a afeta
serie S1 "$N_S1" "${ARGS_S1[@]}"
serie S3 "$N_S3" "${ARGS_S3[@]}"
serie S2 "$N_S2" "${ARGS_S2[@]}"
registra "TEMP-ALTA (alguma amostra acima de 80 C): $TEMP_ALTA"
registra "resumo (MEDIDO ou SEM PROVA por serie; estatistica so de serie completa):"
python3 -I "$ANALISA" resumo "$SAIDA_TSV" "$PERFIL" "S1=$N_S1,S3=$N_S3,S2=$N_S2" 2>&1 | limpa | tee -a "$LOG"
registra "fim $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio) rc=$RC"
# saneamento do log: nada de UUID, IP, caminho pessoal nem nome de maquina
if grep -Eq 'GPU-[0-9a-fA-F]{8}|[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|/home/|/Users/' "$LOG"; then echo "SANEAMENTO: FALHOU (o log tem dado pessoal; nao publicar, revisar a mao)" | tee -a "$LOG"; [ $RC -ne 0 ] || RC=6; fi
exit $RC
