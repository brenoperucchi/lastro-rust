#!/usr/bin/env bash
# Roteiro da janela do A/B da RESIDENCIA TOTAL DOS EXPERTS (R3, LASTRO_R3 off x on, com ENCADEIA e ATTN_CHAIN on nos dois bracos, RTX 5090; adaptado da G16-S3-FUSAO): mede SO ms por passo de decode, sem eventos, sem cronometro por segmento, sem retencao. Criterio: CRITERIO.md ao lado.
# Roda NO computador da 5090, a partir de QUALQUER pasta. Dois modos:
#   janela-r3ab.sh preflight   conferencia previa SEM GPU (hashes, binario, dumps, sha do GGUF, memoria). Cria R3AB_SAIDA e o marcador .preflight-ok.
#   janela-r3ab.sh janela      DENTRO do envelope do basalt (janela-gpu-basalt.sh; o envelope ja parou o basalt e confirmou a GPU livre). Repete so o que e barato, mede, nunca religa o basalt.
#   janela-r3ab.sh pretest     DENTRO do envelope, como a janela, mas SO validade: a etapa de seguranca e a paridade R3 bit a bit (gpu_encadeia_r3_x_on_bit_a_bit), depois 1 ref + 1 B do p2 com 8 passos (CRITERIO.md 6, errata). NUNCA e dado de decisao.
# Ambiente (arquivo R3AB_ENV, local e fora do git, com LASTRO_GPU_UUID e GROOT_GGUF; ver r3ab.env.exemplo):
#   R3AB_ENV=<arquivo de ambiente>   R3AB_SAIDA=<pasta de saida: NOVA no preflight, existente (do preflight) na janela>
#   R3AB_TETO=<s> (opcional: teto da etapa, inteiro ate 1000; padrao 1000)
# Uma execucao por pasta de saida: o log, as tabelas e validade-r3ab.txt nao podem existir . Nada e apagado. Nenhum UUID/IP/caminho pessoal vai ao log.
set -u; set -C
R3AB_ROTEIRO_REAL=1   # review 315: NOT exported; the functions below (sourced alone by test-janela, where this is unset) honor the watchdog test hook only when this is unset
MODO=${1:-}; case $MODO in preflight|janela|pretest) ;; *) echo "uso: janela-r3ab.sh preflight|janela|pretest" >&2; exit 2;; esac
NPED=34   # pedidos do roteiro (CRITERIO.md 1): 2 prompts x (ref + A A B B + 3 blocos A B B A)
NPED_PRETEST=2; PASSOS_PRETEST=8; CAMADAS_POR_PASSO=40   # o pretest: 1 ref + 1 B do p2; o B conta 40*(n+8) passos MoE residentes (prefill incluido); o harness confere o valor exato, aqui: multiplo de 40 e ao menos 40*8
PRETEST_FLAG=0; [ "$MODO" != pretest ] || PRETEST_FLAG=1
ENVF=${R3AB_ENV:?defina R3AB_ENV}
SAIDA=${R3AB_SAIDA:?defina R3AB_SAIDA}
TETO=${R3AB_TETO-1000}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: R3AB_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
UUID=${LASTRO_GPU_UUID:?defina LASTRO_GPU_UUID no arquivo de ambiente}
GROOT=${GROOT_GGUF:-}
CUDA_HOME_=${R3AB_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)          # copia do repositorio no computador da 5090
CRITERIO="$AQUI/CRITERIO.md"
DEPS="${CARGO_TARGET_DIR:-$RAIZ/rust/moe-rt/target}/release/deps"
CALIB="$RAIZ/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
DUMPS=${LASTRO_TESTES_DIR:-${HOME:?}/.cache/lastro-testes}
DUMP_SHA="$RAIZ/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"   # os dumps p1, p2, p3 e p4 do G-1 (os mesmos da A, da B e da AB)
GGUF_SHA=7e414a5e4dbb5aa3074a69b36104b2c8cdc188432527956a6ed9c916906a1882
case $MODO in preflight) LOG="$SAIDA/preflight-r3ab.log";; pretest) LOG="$SAIDA/pretest-r3ab.log";; *) LOG="$SAIDA/janela-r3ab.log";; esac; BRUTO="$SAIDA/bruto"
if [ "$MODO" = pretest ]; then VALIDADE="$SAIDA/validade-pretest-r3ab.txt"; CAB_VALIDADE="R3AB-PRETEST v1"; else VALIDADE="$SAIDA/validade-r3ab.txt"; CAB_VALIDADE="R3AB-VALIDADE v1"; fi
TETO_MAX=1000
SONDA_PID=; LASTRO_PID=; LASTRO_PGID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; FIM_REGISTRADO=; LOG_MEU=; RC=0; VEREDITO_FINAL=; SEG_FINAL=
N_SEG=1; TETO_SEG=300   # testes de GPU de encadeia_gpu selecionados pelo filtro (todos tem de rodar) e teto da etapa de seguranca (s), dentro do teto unico
FILTRO_SEG=gpu_encadeia_r3_x_on_bit_a_bit; N_FILT_SEG=21   # filtro POSITIVO com --exact: 22 testes no binario: 10 puros e 12 ignorados (2 do g4e e 10 gpu_encadeia_*); o filtro exato pega 1 (o teste de paridade do R3), entao o numero esperado de testes rodados passa a 1 e os outros 21 do binario saem como filtered out (total do --include-ignored --list = 22, menos 1)

limpa() { sed -E -e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' -e 's/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g' -e 's#/home/[^/ ]+#/<home>#g' -e 's#/Users/[^/ ]+#/<home>#g' \
  -e "s/$(hostname 2>/dev/null | sed 's/[^A-Za-z0-9_-]//g' | grep . || echo __sem_host__)/<host>/g"; }
registra() { if [ "${LOG_MEU:-}" = 1 ]; then echo "$*" | limpa | tee -a "$LOG"; else echo "$*" | limpa; fi; }   # so escreve no log que ESTA execucao criou (LOG_MEU=1)
recusa() { registra "RECUSADO: $*"; exit 2; }
trap saida EXIT
trap 'exit 143' INT TERM HUP

# --- blocos testaveis isoladamente (test-janela-r3ab.sh) ---
#FUNC-INICIO
i6_lastro() { grep -q "${2:-r3_integra}" "$1" 2>/dev/null; }   # $1 = arquivo do sondador (nomes da lista de processos), $2 = nome do binario (padrao r3_integra)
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
veredito_seguranca() {  # $1 = saida do binario encadeia_gpu (filtro gpu_encadeia_ --ignored), $2 = rc, $3 = numero de testes de GPU esperado (>= 1), $4 = numero esperado de filtered out: OK so com rc 0, EXATAMENTE $3 testes executados e passados e $4 filtrados, nenhum ignorado nem IGNORADO/SEM PROVA no texto
  local n=$3
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo FALHA; return; }
  if [ "$2" = 0 ] && grep -Eqx "running $n tests?" "$1" && grep -Eq "^test result: ok\. $n passed; 0 failed; 0 ignored; 0 measured; $4 filtered out" "$1" && ! grep -qE 'IGNORADO|SEM PROVA|VRAM-VIOLACAO' "$1"; then echo OK; else echo FALHA; fi
}
lista_seguranca() {  # $1 = binario encadeia_gpu, $2 = seletor EXATO do teste da seguranca: quantos testes ignorados o seletor lista (--list nao usa GPU)
  "$1" $2 --exact --ignored --list 2>/dev/null | grep -c ': test$'
}
tabelas_ok() {  # $1 = prefixo (a), $2 = numero de pedidos esperado: r3ab.requests.tsv tem o cabecalho exato e EXATAMENTE $2 linhas de dados, com os pedidos 1..$2 em ordem e 8 colunas
  local p=$1 esp=$2 t="$1.requests.tsv"
  [ -s "$t" ] || return 1
  [ "$(head -n1 "$t")" = "$(printf 'request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls')" ] || return 1
  [ "$(awk 'END {print NR}' "$t")" = $((esp + 1)) ] || return 1
  [ "$(awk -F'\t' -v e="$esp" 'NR>1 && (NF != 8 || $1 "" != (NR-1) "") {c++} END {print c+0}' "$t")" = 0 ] || return 1
}
pretest_ok() {  # $1 = prefixo: a tabela do pretest = 1 ref e 1 B do p2, 8 passos, o B com r3_calls multiplo de 40 e ao menos 40*8 (o harness ja reprovou se nao for exatamente 40*(n+8)), o hash do B igual ao do ref (so validade, nunca dado de decisao)
  local t="$1.requests.tsv"
  tabelas_ok "$1" "$NPED_PRETEST" || return 1
  awk -F'\t' -v st="$PASSOS_PRETEST" -v cam="$((CAMADAS_POR_PASSO * PASSOS_PRETEST))" -v cpp="$CAMADAS_POR_PASSO" 'function decimal_remainder(s, c,   i, r) {r = 0; for (i = 1; i <= length(s); i++) r = (r * 10 + substr(s, i, 1)) % c; return r} function decimal_less_than(s, t) {return length(s) < length(t) || (length(s) == length(t) && (s "") < (t ""))} NR==2 && ($2 != "p2" || $3 != "ref" || $5 "" != st "" || $8 != "0") {bad=1} NR==2 {h=$7} NR==3 && ($2 != "p2" || $3 != "B" || $5 "" != st "" || ($8 !~ /^[1-9][0-9]*$/ || decimal_remainder($8, cpp) != 0 || decimal_less_than($8, cam "")) || $7 != h) {bad=1} END {exit bad+0}' "$t"
}
gguf_identidade() {  # $1 = arquivo: UMA linha com o caminho canonico, o dispositivo, o inode, o tamanho e o mtime e o ctime em nanossegundos (a substituicao no mesmo caminho, mesmo com mtime preservado, muda o inode e o ctime)
  local real st; real=$(realpath "$1" 2>/dev/null) && [ -f "$real" ] || return 1
  st=$(stat -c '%d %i %s %.9Y %.9Z' "$real" 2>/dev/null) || return 1
  printf '%s %s\n' "$real" "$st"
}
gguf_id_sha() {  # $1 = arquivo: o sha256 da identidade acima (o comprovante leva so ele, nunca o caminho em claro)
  local l; l=$(gguf_identidade "$1") || return 1
  printf '%s' "$l" | sha256sum | cut -d' ' -f1
}
gguf_igual() { [ -n "${2:-}" ] && [ "$(gguf_id_sha "$1")" = "$2" ]; }   # $1 = arquivo, $2 = sha da identidade gravada no comprovante
confere_gguf_sha() {  # $1 = arquivo, $2 = sha256 esperado: imprime o PAR "<sha lido> <sha da identidade verificada>" (rc 0; a identidade e a que foi conferida antes E depois da leitura, nunca uma consulta nova); rc 3 = a identidade antes e depois da leitura difere (troca durante o hash); rc 2 = sha diferente; rc 1 = ilegivel
  local a b h
  a=$(gguf_identidade "$1") || return 1
  h=$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)
  b=$(gguf_identidade "$1") || return 1
  [ "$a" = "$b" ] || return 3
  [ "$h" = "$2" ] || return 2
  printf '%s %s\n' "$h" "$(printf '%s' "$a" | sha256sum | cut -d' ' -f1)"
}
gera_comprovante_preflight() {  # $1 = GGUF, $2 = sha256 esperado, $3 = sha do criterio, $4 = do roteiro, $5 = do r3_integra, $6 = do encadeia_gpu: imprime o comprovante (rc 0) so se o arquivo ATUAL ainda tem a identidade do par verificado por confere_gguf_sha (troca entre a conferencia e a gravacao = rc 4, mesmo que a nova identidade fique estavel); rc 1/2/3 = os de confere_gguf_sha
  local par rc h id m
  par=$(confere_gguf_sha "$1" "$2"); rc=$?; [ $rc = 0 ] || return $rc
  h=${par%% *}; id=${par##* }
  m=$(marcador_texto "$3" "$4" "$5" "$6" "$1" "$h" "$id") || return 1
  gguf_igual "$1" "$id" || return 4
  printf '%s\n' "$m"
}
marcador_texto() {  # $1 = sha do criterio, $2 = sha do roteiro, $3 = sha do binario r3_integra, $4 = sha do binario encadeia_gpu, $5 = arquivo GGUF, $6 = sha256 do GGUF (o preflight o conferiu): o comprovante do preflight; a identidade do GGUF entra como HASH (nenhum caminho pessoal no arquivo, que o lancador copia para o pacote local)
  local idsha=${7:-}; [ -n "$idsha" ] || idsha=$(gguf_id_sha "$5") || return 1   # $7 (opcional) = a identidade JA verificada (preflight): o comprovante grava esse valor e nao consulta de novo
  printf 'R3AB-PREFLIGHT v1\ncriterio_sha256=%s\nscript_sha256=%s\nbin_integra_sha256=%s\nbin_encadeia_sha256=%s\ngguf_identity_sha256=%s\ngguf_sha256=%s\nFIM-PREFLIGHT\n' "$1" "$2" "$3" "$4" "$idsha" "$6"
}
alive() {  # processo vivo e nao zumbi; le /proc/PID/stat UMA vez so (processo que sai no meio conta como nao vivo)
  local s; s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  [ "$(printf '%s' "${s##*) }" | cut -c1)" != Z ]
}
descendentes() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do descendentes "$c"; echo "$c"; done; }
grupo_ler() {  # $1 = id do grupo: deixa em GRUPO_LISTA os membros vivos (nao zumbis) do grupo, mesmo se o lider ja saiu; review 316: um ERRO de enumeracao (pgrep rc >= 2) NAO e grupo vazio (rc 1 sem saida): registra a falha de infraestrutura, deixa o id do grupo em PENDENTES e retorna 2, para o termino NAO ser confirmado
  local p out rc; GRUPO_LISTA=
  out=$(pgrep -g "$1" 2>/dev/null); rc=$?
  if [ "$rc" -ge 2 ]; then registra "FALHA DE INFRAESTRUTURA: nao consegui enumerar o grupo $1 (pgrep rc $rc); o termino do grupo nao pode ser confirmado"; PENDENTES="grupo:$1(enumeracao-falhou)"; return 2; fi
  for p in $out; do alive "$p" && GRUPO_LISTA="$GRUPO_LISTA $p"; done
  return 0
}
mata_grupo() {  # $1 = id do grupo de uma etapa: TERM no grupo, espera curta, KILL no grupo e CONFIRMA que nenhum membro sobrou (o lider pode ja ter saido); nunca o grupo do proprio roteiro; retorna 1 e deixa em PENDENTES os que sobraram
  local g=$1 i own
  PENDENTES=
  [[ "$g" =~ ^[1-9][0-9]*$ ]] || return 0
  own=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
  [ "$g" != "$own" ] || { PENDENTES=$g; return 1; }
  grupo_ler "$g" || return 1
  [ -n "$GRUPO_LISTA" ] || return 0
  kill -TERM -- "-$g" 2>/dev/null
  for i in $(seq $(( ${ESPERA_TERM:-5} * 4 ))); do grupo_ler "$g" || return 1; [ -z "$GRUPO_LISTA" ] && break; sleep 0.25; done
  grupo_ler "$g" || return 1
  [ -z "$GRUPO_LISTA" ] || kill -KILL -- "-$g" 2>/dev/null
  sleep 0.3
  grupo_ler "$g" || return 1
  PENDENTES=${GRUPO_LISTA# }
  [ -z "$PENDENTES" ]
}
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
  for j in "$SONDA_PID" "${LASTRO_PGID:-}"; do   # cada etapa e o sondador vivem num grupo EXCLUSIVO (setsid): o grupo inteiro tem de ter terminado, mesmo se o lider ja saiu
    [ -n "$j" ] || continue
    mata_grupo "$j" || { registra "ATENCAO: grupo de processos do roteiro sobreviveu ao encerramento (pids:$PENDENTES)"; return 1; }
  done
  for j in $(jobs -p) "$SONDA_PID" "$LASTRO_PID"; do [ -n "$j" ] && wait "$j" 2>/dev/null; done
  SONDA_PID=; LASTRO_PID=; LASTRO_PGID=; LASTRO_ARVORE=; PENDENTES=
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
  if [ "${LOG_MEU:-}" = 1 ] && { [ "${MODO:-}" = janela ] || [ "${MODO:-}" = pretest ]; } && [ -d "${SAIDA:-/nao}" ]; then
    local est=INVALIDA; [ "$rc" -eq 0 ] && [ "${VEREDITO_FINAL:-}" = VALIDO ] && [ "${SEG_FINAL:-}" = OK ] && est=VALIDA
    { echo "${CAB_VALIDADE:-R3AB-VALIDADE v1}"; echo "estado=$est"; echo "rc=$rc"; echo "veredito=${VEREDITO_FINAL:-ausente}"; echo "seguranca=${SEG_FINAL:-ausente}"; echo "execucao=${R3AB_EXECUCAO:-ausente}"; echo "bin_integra_sha256=${BIN_SHA:-ausente}"; echo "bin_encadeia_sha256=${BINS_SHA:-ausente}"; echo "origin_criterio_sha256=${ORIG_CRIT:-ausente}"; echo "origin_analisador_sha256=${ORIG_ANALYZER:-ausente}"; echo "origin_script_sha256=${ORIG_SCRIPT:-ausente}"; echo "preflight_sha256=${PREFLIGHT_SHA:-ausente}"
      [ -f "$SAIDA/r3ab.requests.tsv" ] && echo "requests_sha256=$(sha256sum "$SAIDA/r3ab.requests.tsv" | cut -d' ' -f1)"
      echo "FIM-VALIDADE"; } > "${VALIDADE:-$SAIDA/validade-r3ab.txt}" 2>/dev/null && [ -f "${VALIDADE:-$SAIDA/validade-r3ab.txt}" ] && [ "$(tail -n 1 "${VALIDADE:-$SAIDA/validade-r3ab.txt}" 2>/dev/null)" = FIM-VALIDADE ] || {   # so um arquivo REGULAR e relido: `tail -n 1` num dispositivo infinito (/dev/zero, /dev/full) acumula a "linha" na memoria sem fim (r3ab10, 35 GB)
       registra "FALHA DE INFRAESTRUTURA: nao consegui gravar a validade completa (evidencia incompleta)"; [ "$rc" -ne 0 ] || rc=4; }
  fi
  exit $rc
}
now() { date +%s; }   # the ONLY clock source of the deadlines (the fake-window test replaces it)
remaining() { echo $((DEADLINE - $(now))); }
define_etapa() {  # $1 = stage ceiling (s): the smaller of it and what is left of the single ceiling, with ONE clock read
  local a r; a=$(now); r=$((DEADLINE_GLOBAL - a)); [ "$1" -lt "$r" ] && r=$1; DEADLINE=$((a + r))
}
lanca_lastro() {  # $1 = stage ceiling (s) or STAGE (what is left of the stage deadline, read NOW, once); the rest = command. A ceiling <= 0 or non-integer is REFUSED (rc 1) and the binary NEVER starts (`timeout 0` would disable the ceiling). The stage lives in its OWN session/group (setsid; id = PID of the leader), so the group of the script does not reach it: a WATCHDOG inside that group ends the whole group (TERM, 2 s, KILL) as soon as the script process is gone (script killed by KILL, by the oomd or by the envelope), so no test is left orphaned on the GPU; the normal end is confirmed by espera_lastro through the group
  local teto=$1 kl=kill; shift
  [ "$teto" != STAGE ] || teto=$(remaining)
  [ "${LASTRO_R3AB_TESTE:-}" != 1 ] || [ -n "${R3AB_ROTEIRO_REAL:-}" ] || kl=${LASTRO_VIGIA_KILL:-kill}   # review 315 test hook: the command that delivers the individual KILL (to simulate a delivery failure); valid ONLY with LASTRO_R3AB_TESTE=1 AND outside the real roteiro (test-janela sources the functions alone); the real roteiro refuses LASTRO_VIGIA_KILL up front and the real launcher refuses both variables
  if ! [[ "$teto" =~ ^[0-9]+$ ]] || [ "$((10#$teto))" -le 0 ]; then LASTRO_PID=; return 1; fi
  [[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { LASTRO_PID=; return 1; }   # defensive guard (the common configuration already refuses it): `-k 0` also disables the safety KILL
  # review 314: the watchdog leaves ONLY when the stage group (itself excluded) is EMPTY: when the main command ends it keeps the command rc, cleans the remaining members (TERM, 2 s, KILL one by one: the watchdog is in the group and must not kill itself) and only then returns; `trap : TERM` (a handler, not `''`) lets it survive its own TERM to the group
  ( exec setsid bash -c 'rot=$1; k=$2; t=$3; kl=$4; shift 4
      timeout --foreground -k "$k" "$t" "$@" & c=$!
      membros() { local p q out rc; out=$(pgrep -g $$ 2>/dev/null); rc=$?; if [ "$rc" -ge 2 ]; then echo "ENUMERACAO-FALHOU-pgrep-rc$rc"; return 0; fi; for p in $out; do [ "$p" = "$$" ] && continue; q=$(cat /proc/$p/stat 2>/dev/null) || continue; case "${q##*) }" in Z*) continue;; esac; [ "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d " ")" = "$$" ] && [ "$p" != "$c" ] && continue; echo "$p"; done; }
      infra() { echo "VIGIA: erro de infraestrutura: o grupo da etapa NAO esvaziou depois da escalada (pids: $(membros | tr "\n" " ")); $1" >&2; exit 98; }
      limpa() { local i p; trap : TERM; kill -TERM -- "-$$" 2>/dev/null; for i in 1 2 3 4; do [ -z "$(membros)" ] && return 0; sleep 0.5; done; for p in $(membros); do "$kl" -KILL "$p" 2>/dev/null; done; for i in 1 2 3 4; do [ -z "$(membros)" ] && return 0; sleep 0.5; done; return 1; }
      while kill -0 "$c" 2>/dev/null; do
        if ! kill -0 "$rot" 2>/dev/null; then limpa || infra "o roteiro morreu; o comando ainda rodava"; exit 143; fi
        sleep 0.5
      done
      wait "$c"; r=$?
      if [ -n "$(membros)" ]; then limpa || infra "rc do comando $r (nao confirmado: o grupo nao esvaziou)"; fi
      exit $r' _ "$$" "${LASTRO_KILL_APOS:-10}" "$teto" "$kl" "$@" ) &
  LASTRO_PID=$!; LASTRO_PGID=$LASTRO_PID
}
lanca_sonda() {  # $1 = arquivo de saida: o sondador da lista de processos de computacao da placa, em grupo proprio (setsid; a consulta do nvidia-smi fica NESSE grupo, `timeout --foreground -k 2` limitado ao saldo do teto, com escalada para KILL: nada sobrevive ao teto nem a morte do roteiro alem de poucos segundos), com TETO (SONDA_TETO s, padrao o teto maximo mais 60) e saida quando o roteiro morre (nunca fica vivo para sempre)
  setsid bash -c 'rot=$1; uuid=$2; fim=$((SECONDS + $3)); while kill -0 "$rot" 2>/dev/null && [ "$SECONDS" -lt "$fim" ]; do q=$((fim - SECONDS)); [ "$q" -le 10 ] || q=10; [ "$q" -ge 1 ] || break; timeout --foreground -k 2 "$q" nvidia-smi -i "$uuid" --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null; sleep 1; done' _ "$$" "$UUID" "${SONDA_TETO:-$((TETO_MAX + 60))}" > "$1" 2>/dev/null &
  SONDA_PID=$!
}
espera_lastro() {  # espera $LASTRO_PID guardando a arvore de descendentes; define LASTRO_RC; mata o que sobrar depois do fim do teste
  local p=$LASTRO_PID g=${LASTRO_PGID:-}
  while alive "$p"; do LASTRO_ARVORE="$(descendentes "$p")"; sleep 0.5; done
  wait "$p"; LASTRO_RC=$?
  [ "$LASTRO_RC" != 98 ] || registra "ATENCAO: o vigia da etapa devolveu rc 98 (erro de infraestrutura: o grupo nao esvaziou depois da escalada; os pids estao na saida do vigia); o roteiro confirma e limpa o grupo abaixo"   # review 315
  LASTRO_PID=
  if ! mata_lista $LASTRO_ARVORE; then registra "ATENCAO: descendente do teste sobreviveu (pids:$PENDENTES)"; LASTRO_ARVORE=$PENDENTES; return 1; fi
  LASTRO_ARVORE=
  # o grupo da etapa inteiro: um filho criado e reparentado entre as amostras (ou depois de o lider sair) ainda esta no grupo
  if [ -n "$g" ]; then
    if ! mata_grupo "$g"; then registra "ATENCAO: processo do grupo da etapa sobreviveu (pids:$PENDENTES)"; LASTRO_ARVORE=$PENDENTES; return 1; fi
    LASTRO_PGID=
  fi
}
lanca_lastro_teste() {  # $1 = teto, $2 = binario, $3 = teste exato (ou ~texto = filtro POSITIVO de substring, sem --exact), $4 = prefixo das tabelas; usa UUID GROOT CALIB BASE_MIB DUMPS. A pasta de dumps conferida e passada ao teste; overrides herdados saem
  local filtro=("$3" --exact); case "$3" in "~"?*) filtro=("${3#\~}");; esac
  lanca_lastro "$1" env -u LASTRO_G4E_CTX -u LASTRO_G4E_KV -u LASTRO_G4E_SAIDA -u G1_DUMP_P1 -u G1_DUMP_P2 -u G1_DUMP_P3 -u G1_DUMP_P4 -u LASTRO_DUMP_IR \
    -u LASTRO_GEMV -u LASTRO_GEMV_EXPERT -u LASTRO_EXPERTS_GRADE -u LASTRO_ENCADEIA -u LASTRO_PERFIL_SEG -u LASTRO_EVENT_PROFILE -u LASTRO_EVENT_PROFILE_STRIDE -u LASTRO_S3_FUSE -u LASTRO_ATTN_CHAIN -u LASTRO_R3 -u LASTRO_AB_SAIDA -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA -u LASTRO_G10_SAIDA -u LASTRO_G11_SAIDA -u LASTRO_G12_SAIDA -u LASTRO_R3_SAIDA -u LASTRO_R3_PRETEST -u LASTRO_B_SAIDA -u LASTRO_A_SAIDA -u LASTRO_G4D2_REF -u LASTRO_G4D2_CASOS -u LASTRO_G4D2_CALIB -u LASTRO_G4D2_TRAB -u LASTRO_G4D1_REF -u LASTRO_G4A_REF -u LASTRO_G4B_REF -u LASTRO_G4C_REF \
    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 GROOT_GGUF="$GROOT" LASTRO_G4E_CALIB_TSV="$CALIB" LASTRO_R3_SAIDA="$4" LASTRO_R3_PRETEST="${PRETEST_FLAG:-0}" \
    LASTRO_G4E_BASE_BYTES=$((BASE_MIB * 1048576)) LASTRO_TESTES_DIR="$DUMPS" "$2" ${filtro[@]+"${filtro[@]}"} --ignored --nocapture --test-threads=1
}
#FUNC-FIM

# --- configuracao comum aos dois modos ---
[[ "$TETO" =~ ^[1-9][0-9]{0,3}$ ]] && [ "$TETO" -le "$TETO_MAX" ] || { echo "RECUSADO: R3AB_TETO invalido '$TETO' (inteiro positivo ate $TETO_MAX)"; exit 2; }
[ -z "${R3AB_EXECUCAO+x}" ] || [[ "$R3AB_EXECUCAO" =~ ^[0-9]{8}-[0-9]{6}-[0-9a-f]{16}$ ]] || { echo "RECUSADO: R3AB_EXECUCAO invalido (identificador da execucao gerado pelo lancador: AAAAMMDD-HHMMSS-16 hex)"; exit 2; }
[ -z "${LASTRO_VIGIA_KILL+x}" ] || { if [ "${LASTRO_R3AB_TESTE:-}" != 1 ]; then echo "RECUSADO: LASTRO_VIGIA_KILL definida sem LASTRO_R3AB_TESTE=1 (variavel orfa do gancho de teste do vigia)"; else echo "RECUSADO: LASTRO_VIGIA_KILL (gancho de teste do vigia) nao vale no roteiro real"; fi; exit 2; }
[[ "${LASTRO_KILL_APOS:-10}" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "RECUSADO: LASTRO_KILL_APOS invalid '${LASTRO_KILL_APOS}' (positive integer up to 9999; 0 would disable the safety KILL)"; exit 2; }
if [ "$MODO" = preflight ]; then
  [ ! -e "$SAIDA" ] || { echo "RECUSADO: a pasta de saida ja existe (uma execucao por pasta)"; exit 2; }
  mkdir -p "$BRUTO" || exit 2
  : > "$LOG" || exit 2; LOG_MEU=1   # noclobber: so sucesso na CRIACAO de um arquivo novo torna o log meu
else
  [ -d "$SAIDA" ] && [ -f "$SAIDA/.preflight-ok" ] || { echo "RECUSADO: sem preflight (marcador ausente)"; exit 2; }
  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe (uma execucao por pasta de saida)"; exit 2; }
  [ ! -e "$VALIDADE" ] || { echo "RECUSADO: o arquivo de validade ja existe (uma execucao por pasta de saida)"; exit 2; }
  : > "$LOG" || exit 2; LOG_MEU=1
fi
BRUTO=$(cd "$BRUTO" && pwd -P)
registra "modo: $MODO ($NPED pedidos); teto ${TETO} s"
[ -n "$GROOT" ] && [ -f "$GROOT" ] && [ -r "$GROOT" ] || recusa "GROOT_GGUF nao e um arquivo regular legivel"
BINL=$(acha_binario "$DEPS" r3_integra) || recusa "binario r3_integra ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test r3_integra)"
BINS=$(acha_binario "$DEPS" encadeia_gpu) || recusa "binario encadeia_gpu ausente ou ambiguo em target/release/deps (compile com: cargo test --release --no-run --test encadeia_gpu)"
# a etapa de seguranca lista E roda so o seletor exato $FILTRO_SEG (--exact): tem de listar exatamente $N_SEG (--list nao usa GPU)
N_LISTA_SEG=$(lista_seguranca "$BINS" "$FILTRO_SEG")
[ "$N_LISTA_SEG" = "$N_SEG" ] || recusa "o binario encadeia_gpu lista $N_LISTA_SEG testes de GPU (esperado exatamente $N_SEG)"
# o filtro usado na janela (--exact) tem de listar EXATAMENTE um teste no binario real (--list nao usa GPU)
TESTE_INTEGRA=gpu_r3_integra
N_LISTA=$("$BINL" "$TESTE_INTEGRA" --exact --ignored --list 2>/dev/null | grep -c ': test$')
[ "$N_LISTA" = 1 ] || recusa "o filtro $TESTE_INTEGRA lista $N_LISTA testes no binario r3_integra (esperado exatamente 1)"
[ -f "$CRITERIO" ] && [ -f "$CALIB" ] || recusa "criterio ou calibracao ausente"
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) >> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere (fonte, teste, criterio ou roteiro mudou)"
[ -f "$DUMP_SHA" ] || recusa "DUMP-AB.sha256 (AB-JUNTAS-20261118) ausente"
( cd "$DUMPS" && sha256sum -c --quiet "$DUMP_SHA" ) >> "$LOG" 2>&1 || recusa "os dumps do G-1 (p1, p2, p3, p4) nao conferem com DUMP-AB.sha256"
MEM_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); [ "${MEM_KB:-0}" -ge $((24 * 1048576)) ] || recusa "memoria disponivel ${MEM_KB:-0} kB < 24 GiB"
BIN_SHA=$(sha256sum "$BINL" | cut -d' ' -f1); BINS_SHA=$(sha256sum "$BINS" | cut -d' ' -f1)
registra "git HEAD (copia do repositorio): sem .git; conferido por CONGELADO.sha256"
# PROVA DE ORIGEM (CRITERIO 6A, revisao 306): os hashes da versao capturados AQUI, antes de qualquer pedido, e gravados na validade; o GO so e emitido se coincidirem com a versao atual
ORIG_CRIT=$(sha256sum "$CRITERIO" | cut -d' ' -f1); ORIG_ANALYZER=$(sha256sum "$AQUI/analisa-r3ab.py" | cut -d' ' -f1); ORIG_SCRIPT=$(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)
registra "criterio sha256: $(sha256sum "$CRITERIO" | cut -d' ' -f1)"
registra "roteiro sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)"
registra "binario r3_integra sha256: $BIN_SHA"
registra "binario encadeia_gpu sha256: $BINS_SHA"
if [ "$MODO" = preflight ]; then
  COMPROVANTE=$(gera_comprovante_preflight "$GROOT" "$GGUF_SHA" "$ORIG_CRIT" "$ORIG_SCRIPT" "$BIN_SHA" "$BINS_SHA"); rcg=$?
  case $rcg in 0) ;; 2) recusa "I7: sha256 do GGUF diferente do G-1";; 3) recusa "o GGUF mudou durante a leitura do sha256 (a identidade antes e depois da leitura difere): rode o preflight de novo";; 4) recusa "o GGUF mudou entre o sha256 e o comprovante do preflight (a identidade verificada nao e a do arquivo atual)";; *) recusa "nao consegui ler a identidade do GGUF";; esac
  G=$(printf '%s\n' "$COMPROVANTE" | sed -n 's/^gguf_sha256=//p')
  registra "I7 groot: <dir>/$(basename "$GROOT") $(stat -c %s "$GROOT") bytes sha256 $G"
  printf '%s\n' "$COMPROVANTE" > "$SAIDA/.preflight-ok" || recusa "nao consegui gravar o comprovante do preflight"
  registra "PREFLIGHT OK (nao usou GPU)"
  exit 0
fi
# modos janela e pretest: o marcador tem de ser do MESMO criterio, do MESMO roteiro, dos MESMOS binarios e do MESMO GGUF (caminho canonico, tamanho, data e o sha que o preflight conferiu)
MARCADOR_ATUAL=$(marcador_texto "$ORIG_CRIT" "$ORIG_SCRIPT" "$BIN_SHA" "$BINS_SHA" "$GROOT" "$GGUF_SHA") || recusa "nao consegui ler a identidade do GGUF"
# review 318/319: UMA leitura do comprovante; a conferencia abaixo e o hash gravado na validade saem dos MESMOS bytes (o `x` preserva as quebras de linha finais)
PREFLIGHT_BRUTO=$(cat "$SAIDA/.preflight-ok"; printf x); PREFLIGHT_BRUTO=${PREFLIGHT_BRUTO%x}
MARCADOR_PREFLIGHT=$PREFLIGHT_BRUTO
PREFLIGHT_SHA=$(printf '%s' "$PREFLIGHT_BRUTO" | sha256sum | cut -d' ' -f1)
[ "$(printf '%s\n' "$MARCADOR_ATUAL" | grep -v '^gguf_')" = "$(printf '%s\n' "$MARCADOR_PREFLIGHT" | grep -v '^gguf_')" ] || recusa "o preflight e de outro criterio, roteiro ou binario"
[ "$(printf '%s\n' "$MARCADOR_ATUAL" | grep '^gguf_')" = "$(printf '%s\n' "$MARCADOR_PREFLIGHT" | grep '^gguf_')" ] || recusa "o GGUF mudou desde o preflight (caminho, dispositivo, inode, tamanho, mtime, ctime ou sha): rode um novo preflight fora do envelope"
ID_GGUF=$(printf '%s\n' "$MARCADOR_PREFLIGHT" | sed -n 's/^gguf_identity_sha256=//p')

# --- GPU (dentro do envelope: o basalt esta parado e a GPU foi confirmada livre) ---
consulta() { SAIDA_NV=$(nvidia-smi -i "$UUID" "$@" 2>&1); local rc=$?; [ $rc -eq 0 ] || recusa "nvidia-smi $* falhou (rc=$rc)"; }
consulta --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits
confere_placa "$SAIDA_NV" || recusa "placa diferente da esperada (RTX 5090, 12.0, 30000 MiB ou mais)"
registra "placa: GPU-<uuid>, $SAIDA_NV (MiB)"
consulta --query-gpu=power.limit --format=csv,noheader; registra "limite de potencia (so registrado): $SAIDA_NV"
espera_vazia() { local t=0; while :; do consulta --query-compute-apps=pid,name --format=csv,noheader; confere_vazia "$SAIDA_NV" && return 0; [ $t -lt "${1:-0}" ] || return 1; t=$((t+1)); sleep 1; done; }
espera_vazia 0 || recusa "GPU ocupada: ha processo de computacao na placa"
registra "ocupacao: 0 processo(s) de computacao"
gguf_igual "$GROOT" "$ID_GGUF" || recusa "o GGUF mudou depois da abertura da janela (identidade conferida de novo antes do primeiro teste de GPU)"
consulta --query-gpu=memory.used --format=csv,noheader,nounits
echo "$SAIDA_NV" | grep -Eq '^[0-9]+$' || recusa "memoria usada em formato invalido"
BASE_MIB=$SAIDA_NV
[ "$BASE_MIB" -lt 1500 ] || recusa "base R3AB ${BASE_MIB} MiB >= 1500 MiB: a GPU nao esta livre"
registra "base R3AB (memoria usada sem processo de computacao): ${BASE_MIB} MiB"
INICIO=$(now); DEADLINE_GLOBAL=$((INICIO + TETO)); DEADLINE=$DEADLINE_GLOBAL
registra "INICIO $(date +%T)"
estagio_seguranca() {
  local out rc v sonda rest_seg
  registra "== SEGURANCA (encadeia_gpu, filtro $FILTRO_SEG: $N_SEG testes de GPU, a paridade R3 off x on bit a bit), teto da etapa $TETO_SEG s"
  espera_vazia 30 || { registra "R3AB: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$TETO_SEG"
  rest_seg=$(remaining); [ "$rest_seg" -ge 60 ] || { registra "R3AB: SEM PROVA, restam $rest_seg s do teto (seguranca)"; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }
  out="$BRUTO/seguranca.out"; sonda="$BRUTO/sonda-seguranca.txt"
  lanca_sonda "$sonda"
  lanca_lastro_teste STAGE "$BINS" "$FILTRO_SEG" "$BRUTO/seguranca" > "$out" 2>&1 || { registra "R3AB: SEM PROVA, the stage deadline expired before launch (seguranca): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; SEG_FINAL=FALHA; return; }
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "R3AB seguranca: teste rc=$rc"
  v=$(veredito_seguranca "$out" "$rc" "$N_SEG" "$N_FILT_SEG")
  if i6_lastro "$sonda" encadeia_gpu; then registra "I6 seguranca: processo encadeia_gpu apareceu na lista de processos de computacao da placa"; else registra "I6 seguranca: o processo do teste NAO apareceu na lista da placa"; v=FALHA; fi
  registra "R3AB seguranca veredito: $v"
  SEG_FINAL=$v
  if [ "$v" != OK ]; then RC=3; VEREDITO_FINAL="SEM PROVA"; registra "R3AB: a etapa de seguranca falhou: janela SEM PROVA, as medidas de desempenho nao rodam"; fi
}
estagio_integra() {
  local arg=$TESTE_INTEGRA max=$TETO out rc v sonda npedidos=$NPED rest_int
  if [ "$MODO" = pretest ]; then npedidos=$NPED_PRETEST; registra "== PRETEST do A/B do R3 (1 ref + 1 B do p2, $PASSOS_PRETEST passos; so validade, NUNCA dado de decisao; teste $arg), teto da etapa $max s"; else registra "== A/B do R3 (LASTRO_ENCADEIA=on, LASTRO_R3 off x on, vias ref, A e B, teste $arg), teto da etapa $max s"; fi
  espera_vazia 30 || { registra "R3AB: GPU nao ficou vazia: janela encerrada"; exit 4; }
  define_etapa "$max"
  rest_int=$(remaining); [ "$rest_int" -ge 60 ] || { registra "R3AB: SEM PROVA, restam $rest_int s do teto"; RC=3; VEREDITO_FINAL="SEM PROVA"; return; }
  local pref="$SAIDA/r3ab"; out="$BRUTO/r3ab.out"; sonda="$BRUTO/sonda-r3ab.txt"
  lanca_sonda "$sonda"
  lanca_lastro_teste STAGE "$BINL" "$arg" "$pref" > "$out" 2>&1 || { registra "R3AB: SEM PROVA, the stage deadline expired before launch (A/B): the binary was not started"; derruba_ou_aborta; RC=3; VEREDITO_FINAL="SEM PROVA"; return; }
  espera_lastro || { registra "FALHA DE INFRAESTRUTURA: descendente do teste nao confirmado encerrado (pids:$PENDENTES); janela interrompida, sem novas etapas"; exit 4; }
  rc=$LASTRO_RC
  derruba_ou_aborta   # sondador e qualquer resto; confirma o termino antes de seguir (falha = interrompe a janela)
  limpa < "$out" | tee -a "$LOG" > /dev/null
  registra "R3AB: teste rc=$rc"
  v=$(veredito_lastro "$out" "$rc")
  if i6_lastro "$sonda"; then registra "I6 R3AB: processo r3_integra apareceu na lista de processos de computacao da placa"; else registra "I6 R3AB: o processo do teste NAO apareceu na lista da placa"; [ "$v" != VALIDO ] || v="SEM PROVA"; fi
  if [ "$v" = VALIDO ] && ! tabelas_ok "$pref" "$npedidos"; then registra "R3AB: as tabelas faltam ou nao tem os $npedidos pedidos"; v="SEM PROVA"; fi
  if [ "$v" = VALIDO ] && [ "$MODO" = pretest ] && ! pretest_ok "$pref"; then registra "R3AB pretest: a tabela do pretest nao e 1 ref + 1 B do p2 com $PASSOS_PRETEST passos, r3_calls do B inteiro, multiplo de $CAMADAS_POR_PASSO e ao menos $((CAMADAS_POR_PASSO * PASSOS_PRETEST)) (prefill incluido) e o mesmo hash do ref"; v="SEM PROVA"; fi
  registra "R3AB veredito: $v"
  VEREDITO_FINAL=$v
  [ "$v" = VALIDO ] || RC=3
}

estagio_seguranca
[ "$SEG_FINAL" = OK ] && estagio_integra
registra "FIM $(date +%T) ($(( $(date +%s) - INICIO )) s desde o inicio) rc=$RC"; FIM_REGISTRADO=1
# o saneamento do log e feito no saida (EXIT), em qualquer caminho de saida
exit $RC
