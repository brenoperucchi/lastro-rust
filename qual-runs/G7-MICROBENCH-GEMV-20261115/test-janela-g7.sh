#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-g7.sh e do wrapper lanca-g7.sh (com ssh falso). Usa so arquivos novos em mktemp -d; nao apaga nada.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g7.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g7.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="g7t-$$-$RANDOM-$(date +%s%N)"; export G7TEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "G7TEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
}
mata_orfaos() { local p; for p in $(orfaos); do kill -KILL "$p" 2>/dev/null; done; sleep 0.3; }
trap mata_orfaos EXIT
F=0
ok() { echo "ok   $1"; }
ko() { echo "FALHA $1"; F=$((F+1)); }
# roda um trecho com os blocos carregados; stubs: registra, recusa (exit 2)
blk() { ( source "$T/limpa.sh"; registra() { :; }; recusa() { echo "RECUSADO: $*"; exit 2; }; source "$T/funcs.sh"; eval "$1" ) > "$T/saida.txt" 2>&1; }
# placa
blk 'confere_placa "NVIDIA GeForce RTX 5090, 12.0, 32607"'; [ $? = 0 ] && ok "placa 5090 12.0 32607 MiB passa" || ko "placa ok"
blk 'confere_placa "NVIDIA GeForce RTX 4090, 8.9, 24564" || exit 2'; [ $? = 2 ] && ok "outra placa recusa" || ko "placa 4090"
blk 'confere_placa "NVIDIA GeForce RTX 5090, 12.0, 16000" || exit 2'; [ $? = 2 ] && ok "memoria total pequena recusa" || ko "placa mem"
blk 'confere_placa "NVIDIA GeForce RTX 5090, 8.9, 32607" || exit 2'; [ $? = 2 ] && ok "capacidade diferente de 12.0 recusa" || ko "placa cc"
# GPU vazia
blk 'confere_vazia ""'; [ $? = 0 ] && ok "lista vazia = GPU vazia" || ko "vazia"
blk 'confere_vazia "123, /usr/bin/algo" || exit 2'; [ $? = 2 ] && ok "processo na lista = ocupada" || ko "ocupada"
# binario unico, tabelas e I6 do Lastro (sondador) e veredito
printf '123, /x/microbench_g7-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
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
# janela-g7.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-g7.sh" preflight 2>&1 | head -1 | grep -q "defina G7_ENV" ) && ok "janela-g7 recusa sem G7_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/g7.env"
( env -i PATH="$PATH" HOME="$HOME" G7_ENV="$T/g7.env" G7_SAIDA="$T/s1" G7_TETO=9999 "$AQUI/janela-g7.sh" preflight 2>&1 | grep -q "G7_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" G7_ENV="$T/g7.env" G7_SAIDA="$T/s2" G7_TETO=301 "$AQUI/janela-g7.sh" preflight 2>&1 | grep -q "G7_TETO invalido" ) && ok "teto 301 (acima de 300) recusa" || ko "teto 301"
( env -i PATH="$PATH" HOME="$HOME" G7_ENV="$T/g7.env" G7_SAIDA="$T/s3" "$AQUI/janela-g7.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; timeout 3 cat > /dev/null; exit 0'
printf 'export G7_SSH_ALVO=alvo-ficticio\nexport G7_RAIZ_REMOTA=g7\nexport G7_ENV_REMOTO=g7/g7.env\nexport G7_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" G7_LOCAL_ENV="$T/local.env" "$AQUI/lanca-g7.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 420 -- env G7_ENV=" "$T/ssh.log" && grep -q "janela-g7.sh preflight" "$T/ssh.log" && grep -q "compila-g7.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-g7 --dry-run monta preflight e envelope com teto 420, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
printf 'export G7_SSH_ALVO=a\nexport G7_RAIZ_REMOTA=/abs\nexport G7_ENV_REMOTO=g7/g7.env\nexport G7_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
G7_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-g7.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-g7 recusa caminho remoto absoluto" || ko "lanca caminho"
# --- contencao do teste do Lastro: envelope falso (timeout + TERM/KILL no grupo), sleep no lugar do teste, com descendente ---
cat > "$T/h.sh" <<EOS
#!/usr/bin/env bash
set -u
source "$T/limpa.sh"; registra() { :; }; recusa() { echo R; exit 2; }
source "$T/funcs.sh"
saida() { local rc=\$?; derruba; exit \$rc; }
trap saida EXIT; trap 'exit 143' INT TERM HUP
SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; ESPERA_TERM=1; LASTRO_KILL_APOS=1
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
# --- variaveis do teste: o gate e a saida chegam; overrides herdados saem ---
mk fake-env.sh 'echo "S=${LASTRO_G7_SAIDA-ausente} G4ES=${LASTRO_G4E_SAIDA-removido} G6S=${LASTRO_G6_SAIDA-removido} GATE=$LASTRO_GPU_TESTES ARGS=$*" > "$ENVF"'
(
  export ENVF="$T/env-visto.txt" LASTRO_G4E_SAIDA=/herdada LASTRO_G6_SAIDA=/herdada6 LASTRO_G7_SAIDA=/herdada7
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_g7_microbench "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "S=$T/pref G4ES=removido G6S=removido GATE=1 ARGS=gpu_g7_microbench --exact --ignored --nocapture --test-threads=1" ] && ok "teste recebe LASTRO_G7_SAIDA, o gate, --exact e --ignored; saidas herdadas removidas" || ko "ambiente do teste: $(cat "$T/env-visto.txt" 2>/dev/null)"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/microbench_g7-aaaa"; chmod +x "$T/deps1/microbench_g7-aaaa"; : > "$T/deps1/microbench_g7-aaaa.d"; : > "$T/deps1/microbench_g7-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/microbench_g7-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/microbench_g7-aaaa" "$T/deps2/microbench_g7-aaaa"; cp "$T/deps1/microbench_g7-aaaa" "$T/deps2/microbench_g7-cccc"; chmod +x "$T/deps2"/microbench_g7-*
blk "acha_binario $T/deps2 || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/microbench_g7-nx"; blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
# tabelas_ok: duas tabelas com dados e o resumo com o numero esperado de formas equivalentes
mk_tab() { printf 'a\tb\n1\t2\n' > "$1.tsv"; printf 'forma\tchave\tvalor\n_geral\tformas_equivalentes\t%s\n' "$2" > "$1.resumo.tsv"; }
mk_tab "$T/tab11" 11; blk "tabelas_ok $T/tab11 11"; [ $? = 0 ] && ok "tabelas_ok: 11 formas equivalentes" || ko "tabelas_ok 11"
mk_tab "$T/tab10" 10; blk "tabelas_ok $T/tab10 11 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: 10 formas recusa" || ko "tabelas_ok 10"
mk_tab "$T/tabv" 11; : > "$T/tabv.tsv"; blk "tabelas_ok $T/tabv 11 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela vazia recusa" || ko "tabelas_ok vazia"
blk "tabelas_ok $T/nao-existe 11 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela ausente recusa" || ko "tabelas_ok ausente"
# analisador (sem GPU): autoteste
python3 -I "$AQUI/analisa-g7.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-g7.py autoteste" || ko "analisa-g7 autoteste: $(cat "$T/an.txt")"
grep -q "can't read" "$T/err-cenas.txt" 2>/dev/null && ko "mensagem 'sed: can't read' apareceu no autoteste (corrida do alive)" || ok "autoteste sem a mensagem sed: can't read"
# --- falha de confirmacao de termino: propagada, registrada no log persistente, sem nova etapa, erro anterior preservado ---
cat > "$T/hf.sh" <<EOS
#!/usr/bin/env bash
set -u
source "$T/limpa.sh"; LOG="\$LOGF"; LOG_MEU=1; registra() { echo "\$*" >> "\$LOG"; }; recusa() { exit 2; }
source "$T/funcs.sh"
SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; PENDENTES=; ESPERA_TERM=1; LASTRO_KILL_APOS=1
trap saida EXIT; trap 'exit 143' INT TERM HUP
[ "\${MOCKFALHA:-1}" = 1 ] && mata_lista() { PENDENTES=" 4242424"; return 1; }   # injeta: sobrou processo depois do KILL
case "\$CENA" in
  fim-de-etapa) SONDA_PID=4242424; derruba_ou_aborta; echo proxima-serie >> "\$OUTF" ;;
  exit-rc0) SONDA_PID=4242424; exit 0 ;;
  erro-anterior) SONDA_PID=4242424; exit 7 ;;
  sane-aborto) echo "caminho /home/x" >> "\$LOGF"; SONDA_PID=4242424; derruba_ou_aborta ;;
  sane-rc0) echo "caminho /home/x" >> "\$LOGF"; exit 0 ;;
  sane-rc7) echo "caminho /home/x" >> "\$LOGF"; exit 7 ;;
  fim-interrompida) exit 5 ;;
  valida-ok) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; exit 0 ;;
  valida-cleanup) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; SONDA_PID=4242424; exit 0 ;;
  valida-sem-veredito) MODO=janela; SAIDA=\$SAIDAF; exit 0 ;;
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
validade() {  # $1 = cena, $2 = rc esperado, $3 = MOCKFALHA, $4 = estado esperado em validade-g7.txt
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" SD="$T/sd-$1" rc; mkdir -p "$SD"; : > "$LOGF"; : > "$OUTF"
  printf 'forma\tchave\tvalor\n' > "$SD/microbench-g7.resumo.tsv"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T SAIDAF=$SD MOCKFALHA=$3 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  [ "$rc" = "$2" ] && grep -qx "estado=$4" "$SD/validade-g7.txt" && grep -q "^resumo_sha256=" "$SD/validade-g7.txt" && ok "validade final ($1): rc=$rc, estado=$4" || ko "validade ($1): rc=$rc $(cat "$SD/validade-g7.txt" 2>/dev/null)"
}
validade valida-ok 0 0 VALIDA
validade valida-cleanup 4 1 INVALIDA
validade valida-sem-veredito 0 0 INVALIDA
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-g7.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-g7.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-g7.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-g7.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" G7_ENV="$T/g7.env" G7_SAIDA="$T/pf-exist" "$AQUI/janela-g7.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" G7_ENV="$T/g7.env" G7_SAIDA="$T/jn-exist" "$AQUI/janela-g7.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-g7.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-g7.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" G7_ENV="$T/g7.env" G7_SAIDA="$T/jn-novo" "$AQUI/janela-g7.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-g7.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-g7.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-g7.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
# --- compila-g7.sh recusa sem ambiente; lanca-g7 chama a compilacao antes do preflight ---
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g7.sh" 2>&1 | head -1 | grep -q "defina G7_ENV" ) && ok "compila-g7 recusa sem G7_ENV" || ko "compila sem env"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((6 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/G7-FALSO"; mkdir -p "$PQ" "$R/rust/moe-rt/target/release/deps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-g7.sh" "$PQ/janela-g7.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"
  ( cd "$R" && sha256sum qual-runs/G7-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport G7_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/cuda" > "$E/g7.env"
  cat > "$E/bin/nvidia-smi" <<'EON'
#!/usr/bin/env bash
case "$*" in
  *name,compute_cap*) echo "NVIDIA GeForce RTX 5090, 12.0, 32607";;
  *power.limit*) echo "575.00 W";;
  *query-compute-apps*) [ -e "$E2E_RODANDO" ] && [ -z "${E2E_SEM_I6:-}" ] && echo "123, /x/microbench_g7-fake"; true;;
  *memory.used*) echo 400;;
esac
exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/microbench_g7-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste; escreve as duas tabelas e o veredito conforme E2E_REPROVA
: > "$E2E_RODANDO"; sleep 2.2
p=$LASTRO_G7_SAIDA; n=${E2E_FORMAS:-11}
printf 'forma\ttensor\n' > "$p.tsv"; printf 'x\ty\n' >> "$p.tsv"
printf 'forma\tchave\tvalor\n_geral\tformas_equivalentes\t%s\n' "$n" > "$p.resumo.tsv"
rm -f "$E2E_RODANDO"
if [ -n "${E2E_REPROVA:-}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/microbench_g7-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g7.sh" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/microbench_g7-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G7_ENV="$E/g7.env" G7_SAIDA="$S" "$@" "$PQ/janela-g7.sh" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-g7.log"
  }
  janela_falsa a
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "G7 veredito: VALIDO" "$JLOG" && grep -q "I6 G7: processo microbench_g7 apareceu" "$JLOG" && ok "janela falsa: VALIDO, rc 0, I6 e tabelas conferidos" || ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"
  V="$E/saida-a/validade-g7.txt"
  grep -qx "estado=VALIDA" "$V" && grep -qx "rc=0" "$V" && grep -qx "veredito=VALIDO" "$V" && grep -q "^resumo_sha256=$(sha256sum "$E/saida-a/microbench-g7.resumo.tsv" | cut -d' ' -f1)$" "$V" && tail -n 1 "$V" | grep -qx FIM-VALIDADE && ok "janela falsa: validade-g7.txt VALIDA (rc 0, veredito VALIDO, hash do resumo)" || ko "validade da janela valida: $(cat "$V" 2>/dev/null)"
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  janela_falsa b E2E_REPROVA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G7 veredito: REPROVA" "$JLOG" && ok "janela falsa: REPROVA, rc 3" || ko "janela falsa b: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-b/validade-g7.txt" && grep -qx "rc=3" "$E/saida-b/validade-g7.txt" && ok "validade: REPROVA = INVALIDA" || ko "validade b: $(cat "$E/saida-b/validade-g7.txt" 2>/dev/null)"
  janela_falsa c E2E_SEM_I6=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "G7 veredito: SEM PROVA" "$JLOG" && ok "janela falsa: sem I6 (processo ausente da lista) = SEM PROVA" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-c/validade-g7.txt" && ok "validade: I6 ausente = INVALIDA (as tabelas existem, a decisao fica bloqueada)" || ko "validade c: $(cat "$E/saida-c/validade-g7.txt" 2>/dev/null)"
  janela_falsa g E2E_FORMAS=10
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "nao tem as 11 formas" "$JLOG" && grep -q "G7 veredito: SEM PROVA" "$JLOG" && ok "janela falsa: so 10 formas equivalentes = SEM PROVA" || ko "janela falsa g: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-g/validade-g7.txt" && ok "validade: 10 formas = INVALIDA" || ko "validade g: $(cat "$E/saida-g/validade-g7.txt" 2>/dev/null)"
  janela_falsa d G7_TETO=70
  grep -q "teto unico 70 s" "$JLOG" && grep -q "G7 veredito" "$JLOG" && ok "janela falsa: teto unico menor e aceito" || ko "janela falsa d"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-e"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g7.sh" | cut -d' ' -f1; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G7_ENV="$E/g7.env" G7_SAIDA="$S" "$PQ/janela-g7.sh" janela > "$E/out-e.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-g7.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa f
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 6 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-g7: OK" || { echo "test-janela-g7: $F falha(s)"; exit 1; }
