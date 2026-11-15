#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-g5.sh e do wrapper lanca-g5.sh (com ssh falso). Usa so arquivos novos em mktemp -d; nao apaga nada.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g5.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g5.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="g5t-$$-$RANDOM-$(date +%s%N)"; export G5TEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "G5TEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
}
mata_orfaos() { local p; for p in $(orfaos); do kill -KILL "$p" 2>/dev/null; done; sleep 0.3; }
trap mata_orfaos EXIT
F=0
ok() { echo "ok   $1"; }
ko() { echo "FALHA $1"; F=$((F+1)); }
# roda um trecho com os blocos carregados; stubs: registra, recusa (exit 2)
blk() { ( source "$T/limpa.sh"; registra() { :; }; recusa() { echo "RECUSADO: $*"; exit 2; }; source "$T/funcs.sh"; eval "$1" ) > "$T/saida.txt" 2>&1; }
# parse
mk ok.sh 'echo "version: 1 (build 1)"; exit 0'; mk dorme.sh 'sleep 5'; mk invalid.sh 'echo "error: invalid argument: --x"; exit 1'
parse() { blk "BIN=$1; GROOT=/nao.gguf; LASTRO_G4F_TIMEOUT_PARSE=1; confere_parse S2 -b 2 -ub 1"; }
parse "$T/ok.sh"; [ $? = 0 ] && ok "parse rc0 com version:" || ko "parse ok"
parse /usr/bin/true; [ $? = 2 ] && ok "parse rc0 sem version: recusa" || ko "parse true"
parse /usr/bin/false; [ $? = 2 ] && ok "parse rc1 recusa" || ko "parse false"
parse "$T/invalid.sh"; [ $? = 2 ] && ok "parse invalid argument recusa" || ko "parse invalid"
parse "$T/dorme.sh"; [ $? = 2 ] && ok "parse timeout recusa" || ko "parse timeout"
# argumentos congelados das series
blk 'echo "${COMUM[*]}|${ARGS_S1[*]}|${ARGS_S3[*]}|${ARGS_S2[*]}"'
[ "$(cat "$T/saida.txt")" = "-t 8 -np 1 -c 32768 -lm none --no-webui --host 127.0.0.1 --fit on --fit-target 1280 -lv 4|--cache-type-k f32 --cache-type-v f32 -b 2048 -ub 512|--cache-type-k f16 --cache-type-v f16 -b 2048 -ub 512|--cache-type-k f32 --cache-type-v f32 -b 2 -ub 1" ] && ok "argumentos das series iguais aos da G4f v5" || ko "argumentos das series"
# I2 (CMakeCache esperado)
printf 'CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=120\nGGML_CUDA:BOOL=ON\nGGML_NATIVE:BOOL=ON\nGGML_LLAMAFILE:BOOL=ON\nGGML_CPU_REPACK:BOOL=ON\nGGML_CUDA_FA:BOOL=ON\nGGML_CUDA_GRAPHS:BOOL=ON\nLLAMA_CURL:UNINITIALIZED=OFF\nCMAKE_C_FLAGS:STRING=\nCMAKE_CXX_FLAGS:STRING=\nCMAKE_CUDA_FLAGS:STRING=\n' > "$T/cache-ok.txt"
sed 's/=120/=86/' "$T/cache-ok.txt" > "$T/cache-86.txt"; sed 's/CMAKE_CUDA_FLAGS:STRING=/CMAKE_CUDA_FLAGS:STRING=-x/' "$T/cache-ok.txt" > "$T/cache-flag.txt"
blk "confere_cmake $T/cache-ok.txt"; [ $? = 0 ] && ok "I2 cache esperado passa" || ko "I2 ok"
blk "confere_cmake $T/cache-86.txt"; [ $? = 2 ] && ok "I2 arquitetura 86 recusa" || ko "I2 86"
blk "confere_cmake $T/cache-flag.txt"; [ $? = 2 ] && ok "I2 flag CUDA nao vazia recusa" || ko "I2 flag"
# placa
blk 'confere_placa "NVIDIA GeForce RTX 5090, 12.0, 32607"'; [ $? = 0 ] && ok "placa 5090 12.0 32607 MiB passa" || ko "placa ok"
blk 'confere_placa "NVIDIA GeForce RTX 4090, 8.9, 24564" || exit 2'; [ $? = 2 ] && ok "outra placa recusa" || ko "placa 4090"
blk 'confere_placa "NVIDIA GeForce RTX 5090, 12.0, 16000" || exit 2'; [ $? = 2 ] && ok "memoria total pequena recusa" || ko "placa mem"
blk 'confere_placa "NVIDIA GeForce RTX 5090, 8.9, 32607" || exit 2'; [ $? = 2 ] && ok "capacidade diferente de 12.0 recusa" || ko "placa cc"
# GPU vazia
blk 'confere_vazia ""'; [ $? = 0 ] && ok "lista vazia = GPU vazia" || ko "vazia"
blk 'confere_vazia "123, /usr/bin/algo" || exit 2'; [ $? = 2 ] && ok "processo na lista = ocupada" || ko "ocupada"
# I6 llama (PID na lista + VRAM > B)
i6() { ( UUID=x; BASE_MIB=500; recusa() { exit 2; }; LISTA_=$1; VR=$2; nvidia-smi() { printf "%s\n" "$LISTA_"; }; vram() { echo "$VR"; }; source "$T/funcs.sh"; confere_i6 "$3" ); }
i6 $'111, a\n222, llama-server' 9000 222; [ $? = 0 ] && ok "I6 PID presente e VRAM acima da base" || ko "I6 presente"
i6 $'111, a' 9000 222; [ $? != 0 ] && ok "I6 PID ausente recusa" || ko "I6 ausente"
i6 $'222, llama-server' 400 222; [ $? != 0 ] && ok "I6 VRAM abaixo da base recusa" || ko "I6 vram"
i6 $'2222, llama-server' 9000 222; [ $? != 0 ] && ok "I6 PID parecido nao conta" || ko "I6 parecido"
# I6 do Lastro (sondador) e veredito
printf '123, /x/fechamento_g4e-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
blk "i6_lastro $T/sonda-com.txt"; [ $? = 0 ] && ok "I6 Lastro: processo apareceu" || ko "I6 lastro com"
blk "i6_lastro $T/sonda-sem.txt || exit 2"; [ $? = 2 ] && ok "I6 Lastro: processo ausente recusa" || ko "I6 lastro sem"
v() { printf '%s\n' "$1" > "$T/o.txt"; blk "veredito_lastro $T/o.txt $2"; cat "$T/saida.txt"; }
[ "$(v 'VEREDITO: PASSA (p3: ok)' 0)" = VALIDO ] && ok "veredito PASSA rc0 = VALIDO" || ko "veredito valido"
[ "$(v 'VEREDITO: REPROVA (V4)' 101)" = REPROVA ] && ok "veredito REPROVA" || ko "veredito reprova"
[ "$(v 'VEREDITO: PASSA (x)' 124)" = "SEM PROVA" ] && ok "PASSA com rc de teto = SEM PROVA" || ko "veredito rc124"
[ "$(v $'VEREDITO: PASSA (x)\nVRAM-VIOLACAO: V4' 0)" = "SEM PROVA" ] && ok "PASSA com VRAM-VIOLACAO = SEM PROVA" || ko "veredito violacao"
[ "$(v 'IGNORADO: sem GPU' 0)" = "SEM PROVA" ] && ok "IGNORADO = SEM PROVA" || ko "veredito ignorado"
# saneamento
blk 'echo "GPU-aaaaaaaa-1111-2222-3333-444444444444 10.0.0.5 /home/fulano/x" | limpa'
[ "$(cat "$T/saida.txt")" = "GPU-<uuid> <ip> /<home>/x" ] && ok "limpa remove uuid, ip e home" || ko "limpa"
# janela-g5.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-g5.sh" preflight 2>&1 | head -1 | grep -q "defina G5_ENV" ) && ok "janela-g5 recusa sem G5_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/g5.env"
( env -i PATH="$PATH" HOME="$HOME" G5_ENV="$T/g5.env" G5_SAIDA="$T/s1" G5_TETO=9999 "$AQUI/janela-g5.sh" preflight 2>&1 | grep -q "G5_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" G5_ENV="$T/g5.env" G5_SAIDA="$T/s2" G5_PERFIS="zz" "$AQUI/janela-g5.sh" preflight 2>&1 | grep -q "perfil 'zz' invalido" ) && ok "perfil invalido recusa" || ko "perfil"
( env -i PATH="$PATH" HOME="$HOME" G5_ENV="$T/g5.env" G5_SAIDA="$T/s3" "$AQUI/janela-g5.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; timeout 3 cat > /dev/null; exit 0'
printf 'export G5_SSH_ALVO=alvo-ficticio\nexport G5_RAIZ_REMOTA=g5\nexport G5_ENV_REMOTO=g5/g5.env\nexport G5_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" G5_LOCAL_ENV="$T/local.env" "$AQUI/lanca-g5.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 2400 -- env G5_ENV=" "$T/ssh.log" && grep -q "janela-g5.sh preflight" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-g5 --dry-run monta preflight e envelope com teto 2400, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
printf 'export G5_SSH_ALVO=a\nexport G5_RAIZ_REMOTA=/abs\nexport G5_ENV_REMOTO=g5/g5.env\nexport G5_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
G5_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-g5.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-g5 recusa caminho remoto absoluto" || ko "lanca caminho"
# --- contencao do teste do Lastro: envelope falso (timeout + TERM/KILL no grupo), sleep no lugar do teste, com descendente ---
cat > "$T/h.sh" <<EOS
#!/usr/bin/env bash
set -u
source "$T/limpa.sh"; registra() { :; }; recusa() { echo R; exit 2; }
source "$T/funcs.sh"
saida() { local rc=\$?; derruba; exit \$rc; }
trap saida EXIT; trap 'exit 143' INT TERM HUP
SERVIDOR_PID=; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; ESPERA_TERM=1; LASTRO_KILL_APOS=1
lanca_lastro "\$ETAPA" "\$FAKE"
espera_lastro
echo "rc=\$LASTRO_RC" > "\$RCF"
EOS
sobrou() { pgrep -f "sleep $1" > /dev/null 2>&1; }   # pgrep -f com marcador unico: so acha os sleeps deste teste
limpa_marca() { mata_orfaos; }   # por marca de ambiente, nunca por padrao amplo de nome
cena() {  # $1 = nome, $2 = marcador, $3 = etapa(s), $4 = fake (corpo), $5 = acao do envelope (term|hup|teto|kill|nada), $6 = rc esperado ("" = nao confere)
  local n=$1 M=$2 etapa=$3 acao=$5 esp=$6 RCF="$T/rc-$2.txt" FAKE="$T/fake-$2.sh" pid
  printf '#!/usr/bin/env bash\n%s\n' "$4" > "$FAKE"; chmod +x "$FAKE"
  export ETAPA=$etapa FAKE RCF
  case $acao in
    term) timeout -k 3 100 bash "$T/h.sh" & pid=$!; sleep 2; kill -TERM $pid; sleep 2; kill -KILL -- -$pid 2>/dev/null; wait $pid 2>/dev/null ;;
    kill) timeout -k 3 100 bash "$T/h.sh" & pid=$!; sleep 2; kill -KILL -- -$pid 2>/dev/null; wait $pid 2>/dev/null ;;
    teto) timeout -k 3 3 bash "$T/h.sh" & pid=$!; wait $pid 2>/dev/null; kill -KILL -- -$pid 2>/dev/null ;;
    hup)  bash "$T/h.sh" & pid=$!; sleep 2; kill -HUP $pid; wait $pid 2>/dev/null ;;
    nada) bash "$T/h.sh"; ;;
  esac
  sleep 1
  local viv=0; sobrou "$M" && viv=1
  local rcok=1; [ -z "$esp" ] || { [ "$(cat "$RCF" 2>/dev/null)" = "rc=$esp" ] || rcok=0; }
  if [ $viv = 0 ] && [ $rcok = 1 ]; then ok "$n"; else ko "$n (sobrou=$viv, rc=$(cat "$RCF" 2>/dev/null))"; fi
  limpa_marca "$M"
}
cena "TERM do envelope no grupo: teste e descendente nao sobrevivem" 9101 300 'sleep 9101 & sleep 9101' term "" 2>> "$T/err-cenas.txt"
cena "KILL direto no grupo do envelope: teste e descendente nao sobrevivem" 9102 300 'sleep 9102 & sleep 9102' kill "" 2>> "$T/err-cenas.txt"
cena "teto externo (timeout do envelope): nada sobrevive" 9103 300 'sleep 9103 & sleep 9103' teto "" 2>> "$T/err-cenas.txt"
cena "HUP no roteiro: nada sobrevive" 9104 300 'sleep 9104 & sleep 9104' hup "" 2>> "$T/err-cenas.txt"
cena "timeout normal da etapa: rc 124 e nada sobrevive" 9105 2 'sleep 9105 & sleep 9105' nada 124 2>> "$T/err-cenas.txt"
cena "conclusao com rc 0" 9106 300 'exit 0' nada 0 2>> "$T/err-cenas.txt"
cena "descendente que sobra depois do fim do teste e morto" 9107 300 'sleep 9107 & sleep 1.2; exit 0' nada 0 2>> "$T/err-cenas.txt"
# --- pasta de dumps personalizada chega ao teste do Lastro; override herdado sai ---
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_g4e_fechamento "$T/t.tsv"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido ARG=gpu_g4e_fechamento BASE=3145728" ] && ok "Lastro recebe a pasta de dumps conferida; G1_DUMP_P2 e CTX herdados removidos; padrao ausente" || { ko "pasta de dumps do Lastro: $(cat "$T/env-visto.txt" 2>/dev/null)"; }
grep -q "can't read" "$T/err-cenas.txt" 2>/dev/null && ko "mensagem 'sed: can't read' apareceu no autoteste (corrida do alive)" || ok "autoteste sem a mensagem sed: can't read"
# --- falha de confirmacao de termino: propagada, registrada no log persistente, sem nova etapa, erro anterior preservado ---
cat > "$T/hf.sh" <<EOS
#!/usr/bin/env bash
set -u
source "$T/limpa.sh"; LOG="\$LOGF"; LOG_MEU=1; registra() { echo "\$*" >> "\$LOG"; }; recusa() { exit 2; }
source "$T/funcs.sh"
SERVIDOR_PID=; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; ESPERA_TERM=1; LASTRO_KILL_APOS=1
trap saida EXIT; trap 'exit 143' INT TERM HUP
[ "\${MOCKFALHA:-1}" = 1 ] && mata_lista() { PENDENTES=" 4242424"; return 1; }   # injeta: sobrou processo depois do KILL
case "\$CENA" in
  fim-de-etapa) SERVIDOR_PID=4242424; derruba_ou_aborta; echo proxima-serie >> "\$OUTF" ;;
  exit-rc0) SERVIDOR_PID=4242424; exit 0 ;;
  erro-anterior) SERVIDOR_PID=4242424; exit 7 ;;
  sane-aborto) echo "caminho /home/x" >> "\$LOGF"; SERVIDOR_PID=4242424; derruba_ou_aborta ;;
  sane-rc0) echo "caminho /home/x" >> "\$LOGF"; exit 0 ;;
  sane-rc7) echo "caminho /home/x" >> "\$LOGF"; exit 7 ;;
  fim-interrompida) exit 5 ;;
  espera-lastro) lanca_lastro 30 "\$T2/f2.sh"; espera_lastro || { registra "FALHA DE INFRAESTRUTURA espera (pids:\$PENDENTES arvore:\$LASTRO_ARVORE)"; exit 4; }; echo proxima-serie >> "\$OUTF" ;;
esac
EOS
printf '#!/usr/bin/env bash\nsleep 9111 &\nsleep 1.3\nexit 0\n' > "$T/f2.sh"; chmod +x "$T/f2.sh"
falha() {  # $1 = cena, $2 = rc esperado ("nz" = qualquer nao zero)
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" rc; : > "$LOGF"; : > "$OUTF"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  local bom=1
  { [ "$2" = nz ] && [ $rc != 0 ]; } || [ "$rc" = "$2" ] || bom=0
  grep -q "FALHA DE INFRAESTRUTURA\|ATENCAO" "$LOGF" || bom=0
  [ ! -s "$OUTF" ] || bom=0
  grep -q "4242424" "$LOGF" || bom=0   # identificador pendente preservado no diagnostico
  [ $bom = 1 ] && ok "falha de cleanup ($1): rc=$rc, diagnostico no log persistente, proxima etapa nao rodou, pendente preservado" || ko "falha de cleanup ($1): rc=$rc $(cat "$LOGF")"
}
falha fim-de-etapa 4
falha exit-rc0 4
falha erro-anterior 7
falha espera-lastro 4
sane() {  # $1 = cena, $2 = rc esperado, $3 = MOCKFALHA, $4 = texto esperado no log
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" rc; : > "$LOGF"; : > "$OUTF"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T MOCKFALHA=$3 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  [ "$rc" = "$2" ] && grep -q "$4" "$LOGF" && ok "saneamento/fim no EXIT ($1): rc=$rc e '$4' no log" || ko "saneamento ($1): rc=$rc $(cat "$LOGF")"
}
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-g5.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-g5.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-g5.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-g5.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" G5_ENV="$T/g5.env" G5_SAIDA="$T/pf-exist" "$AQUI/janela-g5.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" G5_ENV="$T/g5.env" G5_SAIDA="$T/jn-exist" "$AQUI/janela-g5.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-g5.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-g5.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" G5_ENV="$T/g5.env" G5_SAIDA="$T/jn-novo" "$AQUI/janela-g5.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-g5.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-g5.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-g5.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SERVIDOR_PID=4242424; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SERVIDOR_PID=$SERVIDOR_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SERVIDOR_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-g5: OK" || { echo "test-janela-g5: $F falha(s)"; exit 1; }
