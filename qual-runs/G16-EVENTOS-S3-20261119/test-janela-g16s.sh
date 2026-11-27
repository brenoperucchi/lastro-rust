#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-g16s.sh e do wrapper lanca-g16s.sh (com ssh falso). Usa so arquivos novos numa pasta tja.XXXXXX dentro de <repositorio>/tmp (nunca em /tmp, que e RAM); no fim apaga so essa pasta, pelo nome literal do mktemp, a partir do pai.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PAI_T=$(cd "$AQUI/../.." && pwd)/tmp
mkdir -p "$PAI_T" || exit 2
T=$(mktemp -d -p "$PAI_T" tja.XXXXXX) || exit 2
TN=${T##*/}
export TMPDIR="$T"   # tudo que os subprocessos (autoteste do analisador, mktemp) criarem cai dentro de T, apagado no fim; nunca no /tmp (RAM)
limpa_T() { case "$TN" in tja.??????) [ -d "$PAI_T/$TN" ] && { cd "$PAI_T" && find -- "$TN" -delete; } ;; esac; }   # literal que o mktemp imprimiu (formato conferido), relativo ao pai; find -delete, sem rm recursivo
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g16s.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g16s.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="at-$$-$RANDOM-$(date +%s%N)"; export ATEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "ATEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
}
mata_orfaos() { local p; for p in $(orfaos); do kill -KILL "$p" 2>/dev/null; done; sleep 0.3; }
trap 'mata_orfaos; limpa_T' EXIT
MB=$(( 10000 + ($$ % 3000) * 20 ))   # marcadores de sleep unicos por execucao (os mutantes rodam varias copias em paralelo)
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
printf '123, /x/g16s_integra-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
blk "i6_lastro $T/sonda-com.txt"; [ $? = 0 ] && ok "I6 Lastro: processo apareceu" || ko "I6 lastro com"
blk "i6_lastro $T/sonda-sem.txt || exit 2"; [ $? = 2 ] && ok "I6 Lastro: processo ausente recusa" || ko "I6 lastro sem"
printf '123, /x/encadeia_gpu-abc\n' > "$T/sonda-seg.txt"
blk "i6_lastro $T/sonda-seg.txt encadeia_gpu"; [ $? = 0 ] && ok "I6 seguranca: processo encadeia_gpu apareceu" || ko "I6 seguranca com"
blk "i6_lastro $T/sonda-seg.txt || exit 2"; [ $? = 2 ] && ok "I6: o nome padrao e g16s_integra (encadeia_gpu na lista nao vale)" || ko "I6 nome padrao"
blk "i6_lastro $T/sonda-sem.txt encadeia_gpu || exit 2"; [ $? = 2 ] && ok "I6 seguranca: processo ausente recusa" || ko "I6 seguranca sem"
vs() { printf '%s\n' "$1" > "$T/o.txt"; blk "veredito_seguranca $T/o.txt $2 $3 ${4:-12}"; cat "$T/saida.txt"; }
SOK=$'running 4 tests\ntest a ... ok\ntest result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out; finished in 9.00s'
[ "$(vs "$SOK" 0 4)" = OK ] && ok "seguranca: 4 testes executados e passados, rc 0 = OK" || ko "seguranca ok"
[ "$(vs "$SOK" 101 4)" = FALHA ] && ok "seguranca: rc diferente de 0 = FALHA" || ko "seguranca rc"
[ "$(vs "${SOK/12 filtered out/0 filtered out}" 0 4)" = FALHA ] && ok "seguranca: filtered out diferente de 12 (filtro errado) = FALHA" || ko "seguranca filtrados"
[ "$(vs "$SOK" 0 5)" = FALHA ] && ok "seguranca: numero esperado diferente do executado = FALHA" || ko "seguranca n"
[ "$(vs $'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out' 0 0)" = FALHA ] && ok "seguranca: esperado 0 com zero testes executados = FALHA (zero testes nunca vale)" || ko "seguranca esperado 0"
[ "$(vs "$SOK" 0 x)" = FALHA ] && ok "seguranca: esperado nao numerico = FALHA" || ko "seguranca esperado x"
[ "$(vs $'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out' 0 4)" = FALHA ] && ok "seguranca: zero testes executados = FALHA" || ko "seguranca zero"
[ "$(vs $'running 4 tests\ntest result: ok. 4 passed; 0 failed; 1 ignored; 0 measured; 12 filtered out' 0 4)" = FALHA ] && [ "$(vs $'running 3 tests\ntest result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out' 0 4)" = FALHA ] && ok "seguranca: teste ignorado = FALHA" || ko "seguranca ignorado"
[ "$(vs $'running 4 tests\ntest result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured; 12 filtered out' 101 4)" = FALHA ] && ok "seguranca: teste que falhou = FALHA" || ko "seguranca falhou"
[ "$(vs "$SOK"$'\nIGNORADO: sem GPU' 0 4)" = FALHA ] && ok "seguranca: IGNORADO no texto (retorno silencioso) = FALHA" || ko "seguranca IGNORADO texto"
[ "$(vs "$SOK"$'\nVEREDITO: SEM PROVA (x)' 0 4)" = FALHA ] && ok "seguranca: SEM PROVA no texto = FALHA" || ko "seguranca sem prova texto"
v() { printf '%s\n' "$1" > "$T/o.txt"; blk "veredito_lastro $T/o.txt $2"; cat "$T/saida.txt"; }
[ "$(v 'VEREDITO: PASSA (p3: ok)' 0)" = VALIDO ] && ok "veredito PASSA rc0 = VALIDO" || ko "veredito valido"
[ "$(v 'VEREDITO: REPROVA (V4)' 101)" = REPROVA ] && ok "veredito REPROVA" || ko "veredito reprova"
[ "$(v 'VEREDITO: PASSA (x)' 124)" = "SEM PROVA" ] && ok "PASSA com rc de teto = SEM PROVA" || ko "veredito rc124"
[ "$(v $'VEREDITO: PASSA (x)\nVRAM-VIOLACAO: V4' 0)" = "SEM PROVA" ] && ok "PASSA com VRAM-VIOLACAO = SEM PROVA" || ko "veredito violacao"
[ "$(v 'IGNORADO: sem GPU' 0)" = "SEM PROVA" ] && ok "IGNORADO = SEM PROVA" || ko "veredito ignorado"
[ "$(v $'VEREDITO: PASSA (x)\nIGNORADO: sem GPU' 0)" = "SEM PROVA" ] && ok "PASSA com IGNORADO = SEM PROVA" || ko "veredito ignorado com PASSA"
# saneamento
blk 'echo "GPU-aaaaaaaa-1111-2222-3333-444444444444 10.0.0.5 /home/fulano/x" | limpa'
[ "$(cat "$T/saida.txt")" = "GPU-<uuid> <ip> /<home>/x" ] && ok "limpa remove uuid, ip e home" || ko "limpa"
# janela-g16s.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-g16s.sh" preflight 2>&1 | head -1 | grep -q "defina G16S_ENV" ) && ok "janela-b recusa sem G16S_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/b.env"
( env -i PATH="$PATH" HOME="$HOME" G16S_ENV="$T/b.env" G16S_SAIDA="$T/s1" G16S_TETO=9999 "$AQUI/janela-g16s.sh" preflight 2>&1 | grep -q "G16S_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" G16S_ENV="$T/b.env" G16S_SAIDA="$T/s2" G16S_TETO=1001 "$AQUI/janela-g16s.sh" preflight 2>&1 | grep -q "G16S_TETO invalido" ) && ok "teto 1001 (acima de 1000) recusa" || ko "teto 901"
( env -i PATH="$PATH" HOME="$HOME" G16S_ENV="$T/b.env" G16S_SAIDA="$T/s3" "$AQUI/janela-g16s.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; exit 0'
printf 'export G16S_SSH_ALVO=alvo-ficticio\nexport G16S_RAIZ_REMOTA=a\nexport G16S_ENV_REMOTO=a/b.env\nexport G16S_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
TAR_FAKE="$T/pacote.tar" LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" G16S_LOCAL_ENV="$T/local.env" "$AQUI/lanca-g16s.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 1060 -- env G16S_ENV=" "$T/ssh.log" && grep -q "janela-g16s.sh preflight" "$T/ssh.log" && grep -q "compila-g16s.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-b --dry-run monta preflight e envelope com teto 1060, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
printf 'export G16S_SSH_ALVO=a\nexport G16S_RAIZ_REMOTA=/abs\nexport G16S_ENV_REMOTO=a/b.env\nexport G16S_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
G16S_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-g16s.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-b recusa caminho remoto absoluto" || ko "lanca caminho"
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
espera_marca() { local k; for k in $(seq 150); do sobrou "$1" && return 0; sleep 0.1; done; return 1; }   # espera (ate 15 s) o fake do marcador subir antes de agir no envelope: sob carga o sleep fixo de 2 s corria antes do fake existir
limpa_marca() { mata_orfaos; }   # por marca de ambiente, nunca por padrao amplo de nome
cena() {  # $1 = nome, $2 = marcador, $3 = etapa(s), $4 = fake (corpo), $5 = acao do envelope (term|hup|teto|kill|nada), $6 = rc esperado ("" = nao confere)
  local n=$1 M=$2 etapa=$3 acao=$5 esp=$6 RCF="$T/rc-$2.txt" FAKE="$T/fake-$2.sh" pid
  printf '#!/usr/bin/env bash\n%s\n' "$4" > "$FAKE"; chmod +x "$FAKE"
  export ETAPA=$etapa FAKE RCF
  case $acao in
    term) timeout -k 3 100 bash "$T/h.sh" & pid=$!; espera_marca "$M"; sleep 1; kill -TERM $pid; sleep 2; kill -KILL -- -$pid 2>/dev/null; wait $pid 2>/dev/null ;;
    kill) timeout -k 3 100 bash "$T/h.sh" & pid=$!; espera_marca "$M"; sleep 1; kill -KILL -- -$pid 2>/dev/null; wait $pid 2>/dev/null ;;
    teto) timeout -k 3 3 bash "$T/h.sh" & pid=$!; wait $pid 2>/dev/null; kill -KILL -- -$pid 2>/dev/null ;;
    hup)  bash "$T/h.sh" & pid=$!; espera_marca "$M"; sleep 1; kill -HUP $pid; wait $pid 2>/dev/null ;;
    nada) bash "$T/h.sh"; ;;
  esac
  sleep 1
  local viv=0; sobrou "$M" && viv=1
  local rcok=1; [ -z "$esp" ] || { [ "$(cat "$RCF" 2>/dev/null)" = "rc=$esp" ] || rcok=0; }
  if [ $viv = 0 ] && [ $rcok = 1 ]; then ok "$n"; else ko "$n (sobrou=$viv, rc=$(cat "$RCF" 2>/dev/null))"; fi
  limpa_marca "$M"
}
cena "TERM do envelope no grupo: teste e descendente nao sobrevivem" $((MB+1)) 300 "sleep $((MB+1)) & sleep $((MB+1))" term "" 2>> "$T/err-cenas.txt"
cena "KILL direto no grupo do envelope: teste e descendente nao sobrevivem" $((MB+2)) 300 "sleep $((MB+2)) & sleep $((MB+2))" kill "" 2>> "$T/err-cenas.txt"
cena "teto externo (timeout do envelope): nada sobrevive" $((MB+3)) 300 "sleep $((MB+3)) & sleep $((MB+3))" teto "" 2>> "$T/err-cenas.txt"
cena "HUP no roteiro: nada sobrevive" $((MB+4)) 300 "sleep $((MB+4)) & sleep $((MB+4))" hup "" 2>> "$T/err-cenas.txt"
cena "timeout normal da etapa: rc 124 e nada sobrevive" $((MB+5)) 2 "sleep $((MB+5)) & sleep $((MB+5))" nada 124 2>> "$T/err-cenas.txt"
cena "conclusao com rc 0" $((MB+6)) 300 "exit 0" nada 0 2>> "$T/err-cenas.txt"
cena "descendente que sobra depois do fim do teste e morto" $((MB+7)) 300 "sleep $((MB+7)) & sleep 1.2; exit 0" nada 0 2>> "$T/err-cenas.txt"
# --- stage deadline (review 299/300): remaining <= 0 never starts the binary (timeout 0 would disable the ceiling); remaining 1 s kills with rc 124; the clock is read ONCE per decision ---
mk fake-deadline.sh 'touch "$DEADLINE_MARK"; sleep 5; exit 0'
deadline_case() {  # $1 = clock readings (space separated list, the last one repeats), $2 = DEADLINE_GLOBAL, $3 = action: etapa300 | lanca ; prints rc/deadline, clock reads and whether the binary started
  mkdir -p "$T/clk"; rm -f "$T/clk/n" "$T/deadline-mark"
  (
    export DEADLINE_MARK="$T/deadline-mark" CLK="$T/clk" LEIT="$1"
    source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
    now() { local n v; n=$(cat "$CLK/n" 2>/dev/null || echo 0); echo $((n+1)) > "$CLK/n"; set -- $LEIT; if [ "$((n+1))" -le "$#" ]; then eval "v=\${$((n+1))}"; else eval "v=\${$#}"; fi; echo "$v"; }
    UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"; LASTRO_KILL_APOS=1; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; ESPERA_TERM=1
    DEADLINE_GLOBAL=$2; DEADLINE=$2
    case "$3" in
      etapa300) define_etapa 300; echo "deadline=$DEADLINE" ;;
      lanca) lanca_lastro_teste STAGE "$T/fake-deadline.sh" t "$T/pref" > /dev/null 2>&1; r=$?; if [ $r = 0 ]; then espera_lastro; r=$LASTRO_RC; fi; echo "rc=$r" ;;
    esac
    echo "reads=$(cat "$CLK/n" 2>/dev/null || echo 0)"; if [ -e "$DEADLINE_MARK" ]; then echo "mark=1"; else echo "mark=0"; fi
  ) 2>&1 | tr '\n' ' '
  echo
}
r=$(deadline_case "1000" 1000 lanca); [ "$r" = "rc=1 reads=1 mark=0 " ] && ok "deadline: remaining 0 (clock at the deadline): lanca_lastro_teste refuses, rc 1, the binary never starts, ONE clock read" || ko "deadline remaining 0: $r"
r=$(deadline_case "999 1000" 1000 lanca); [ "$r" = "rc=124 reads=1 mark=1 " ] && ok "deadline: remaining 1 s: the longer process gets rc 124 (one read)" || ko "deadline remaining 1 s: $r"
r=$(deadline_case "1001" 1000 lanca); [ "$r" = "rc=1 reads=1 mark=0 " ] && ok "deadline: a negative remaining also refuses, the binary does not start" || ko "deadline negative remaining: $r"
r=$(deadline_case "999 1000" 1000 etapa300); [ "$r" = "deadline=1000 reads=1 mark=0 " ] && ok "deadline: define_etapa reads the clock ONCE and uses the smaller of the local and global deadlines (second crossing)" || ko "deadline define_etapa: $r"
for t in 0 -3 abc ""; do
  rm -f "$T/deadline-mark"
  ( source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"; DEADLINE_MARK="$T/deadline-mark"; export DEADLINE_MARK; lanca_lastro "$t" "$T/fake-deadline.sh"; r=$?; [ $r = 1 ] && [ -z "$LASTRO_PID" ] ) && [ ! -e "$T/deadline-mark" ] && ok "deadline: ceiling '$t' refused, the binary never starts" || ko "deadline ceiling '$t' started the binary"
done
rm -f "$T/deadline-mark"
( source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"; DEADLINE_MARK="$T/deadline-mark"; export DEADLINE_MARK; LASTRO_KILL_APOS=0; lanca_lastro 30 "$T/fake-deadline.sh"; r=$?; [ $r = 1 ] ) && [ ! -e "$T/deadline-mark" ] && ok "deadline: LASTRO_KILL_APOS=0 refused by the helper (would disable the KILL)" || ko "deadline kill 0 started the binary"
# safe environment: empty HOME and PATH without cargo (if the refusal is MISSING, compila has no cargo to run and mutantes only checks the targets and exits: it never compiles nor runs the real round)
mkdir -p "$T/home-prazo"
for t in 0 -1 abc 1.5 007x; do
  ( env -i PATH=/usr/bin:/bin HOME="$T/home-prazo" G16S_ENV="$T/b.env" G16S_TETO_COMPILA="$t" "$AQUI/compila-g16s.sh" 2>&1 | grep -q "G16S_TETO_COMPILA invalido" ) && ok "deadline: G16S_TETO_COMPILA='$t' refused (timeout 0 would disable the ceiling)" || ko "deadline compila ceiling '$t'"
  ( env -i PATH=/usr/bin:/bin HOME="$T/home-prazo" G16S_MUT_SO_CONFERE=1 G16S_MUT_SO=nenhum-nome-casa G16S_MUT_TETO="$t" "$AQUI/mutantes-g16s.sh" 2>&1 | grep -q "G16S_MUT_TETO invalido" ) && ok "deadline: G16S_MUT_TETO='$t' refused (timeout 0 would disable the ceiling)" || ko "deadline mutantes ceiling '$t'"
done
# the script: each of the 3 launches uses STAGE and treats the refusal as a SEM PROVA stage (no new measurements)
[ "$(grep -c 'lanca_lastro_teste STAGE ' "$AQUI/janela-g16s.sh")" = 3 ] && [ "$(grep -c 'the binary was not started"' "$AQUI/janela-g16s.sh")" = 3 ] && ! grep -q 'lanca_lastro_teste "\$(restante)"' "$AQUI/janela-g16s.sh" && ok "deadline: the 3 launches use the STAGE helper and log SEM PROVA when the binary does not start" || ko "deadline: launches"
[ "$(grep -c 'RC=3; VEREDITO_FINAL="SEM PROVA"' "$AQUI/janela-g16s.sh")" -ge 8 ] && ok "deadline: each refusal leaves RC=3 and a SEM PROVA verdict" || ko "deadline: refusal rc"
for t in 0 -1 abc 10000; do
  ( env -i PATH="$PATH" HOME="$HOME" G16S_ENV="$T/b.env" G16S_SAIDA="$T/kill-$t" LASTRO_KILL_APOS="$t" "$AQUI/janela-g16s.sh" preflight 2>&1 | grep -q "RECUSADO: LASTRO_KILL_APOS invalid '$t'" ) && ok "deadline: LASTRO_KILL_APOS='$t' refused in the common configuration, citing the variable and the value" || ko "deadline kill config '$t'"
done
# --- pasta de dumps personalizada chega ao teste do Lastro; override herdado sai ---
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} GEMV=${LASTRO_GEMV-removido} GEMVE=${LASTRO_GEMV_EXPERT-removido} GRADE=${LASTRO_EXPERTS_GRADE-removido} RAS=${LASTRO_RASCUNHO-removido} CAC=${LASTRO_CACHE-removido} CACF=${LASTRO_CACHE_FIOS-removido} ENC=${LASTRO_ENCADEIA-removido} PSEG=${LASTRO_PERFIL_SEG-removido} PEVT=${LASTRO_EVENT_PROFILE-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"; echo "S=${LASTRO_G16S_SAIDA-ausente} G4ES=${LASTRO_G4E_SAIDA-removido} G6S=${LASTRO_G6_SAIDA-removido} ARGS=$*" > "$ENVF.2"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 LASTRO_G4E_SAIDA=/herdada LASTRO_GEMV=v2a LASTRO_GEMV_EXPERT=v2a LASTRO_EXPERTS_GRADE=grade LASTRO_RASCUNHO=fixo LASTRO_CACHE=paralelo LASTRO_CACHE_FIOS=5 LASTRO_ENCADEIA=on LASTRO_PERFIL_SEG=on LASTRO_EVENT_PROFILE=on LASTRO_G6_SAIDA=/herdada6 LASTRO_G16S_SAIDA=/herdada9 HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_g16s_integra "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido GEMV=removido GEMVE=removido GRADE=removido RAS=removido CAC=removido CACF=removido ENC=removido PSEG=removido PEVT=removido ARG=gpu_g16s_integra BASE=3145728" ] && ok "teste recebe a pasta de dumps conferida; G1_DUMP_P2, CTX, LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_CACHE, LASTRO_CACHE_FIOS, LASTRO_ENCADEIA, LASTRO_PERFIL_SEG e LASTRO_EVENT_PROFILE herdados removidos" || ko "ambiente do teste: $(cat "$T/env-visto.txt" 2>/dev/null)"
[ "$(cat "$T/env-visto.txt.2" 2>/dev/null)" = "S=$T/pref G4ES=removido G6S=removido ARGS=gpu_g16s_integra --exact --ignored --nocapture --test-threads=1" ] && ok "teste recebe LASTRO_G16S_SAIDA, --exact e --ignored; saidas herdadas removidas" || ko "saida/argumentos do teste: $(cat "$T/env-visto.txt.2" 2>/dev/null)"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g16s.sh" 2>&1 | head -1 | grep -q "defina G16S_ENV" ) && ok "compila-b recusa sem G16S_ENV" || ko "compila sem env"
# --- o preflight do compila-g16s.sh: cada etapa exige o numero EXATO de testes (zero testes nunca passa) e a linha esperada; os filtros do cubin sao um unico #[test] real ---
TCD=$(sed -n 's/^TESTE_CUBIN_DENSO=//p' "$AQUI/compila-g16s.sh"); TCG=$(sed -n 's/^TESTE_CUBIN_GRADE=//p' "$AQUI/compila-g16s.sh")
MB8="$AQUI/../../rust/moe-rt/tests/microbench_g8.rs"; MB13="$AQUI/../../rust/moe-rt/tests/microbench_g13.rs"
[ -n "$TCD" ] && [ "$(grep -c "^fn $TCD()" "$MB8")" = 1 ] && [ "$(grep -B1 "^fn $TCD()" "$MB8" | grep -c '^#\[test\]')" = 1 ] && ok "compila-b: o TESTE_CUBIN_DENSO ($TCD) e exatamente um #[test] do microbench_g8" || ko "compila-b: TESTE_CUBIN_DENSO '$TCD' nao e um unico #[test] do microbench_g8"
[ -n "$TCG" ] && [ "$(grep -c "^fn $TCG()" "$MB13")" = 1 ] && [ "$(grep -B1 "^fn $TCG()" "$MB13" | grep -c '^#\[test\]')" = 1 ] && ok "compila-b: o TESTE_CUBIN_GRADE ($TCG) e exatamente um #[test] do microbench_g13" || ko "compila-b: TESTE_CUBIN_GRADE '$TCG' nao e um unico #[test] do microbench_g13"
grep -q '^exige "testes do despacho" 7 7 "" --lib gemv_despacho$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes do rascunho (chave, contagem, copias)" 7 7 "" --lib rascunho_fixo::tests$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes da copia paralela (chave, fios, faixas, pool)" 10 10 "" --lib cache_copia$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes do encadeia (chave, pre-requisitos, esperas, Pendencia)" 22 22 "" --lib encadeia::tests$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes puros do encadeia_gpu" 16 10 "" --test encadeia_gpu$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes do perfil por segmento (chave, contadores, guardas de fonte)" 10 10 "" --lib perfil_seg::tests$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes dos eventos por kernel (chave, contadores, fila, guardas de fonte)" 25 25 "" --lib event_profile::tests$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes do harness de GPU da separacao (o de GPU e ignorado; o de fontes passa)" 2 1 "" --test g16s_separa_gpu$' "$AQUI/compila-g16s.sh" && grep -q '^exige "testes puros do g16s_integra" 20 17 "" --test g16s_integra$' "$AQUI/compila-g16s.sh" && grep -q 'cubin ok: 9 " --test microbench_g8 "$TESTE_CUBIN_DENSO" -- --exact --nocapture$' "$AQUI/compila-g16s.sh" && grep -q 'cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN_GRADE" -- --exact --nocapture$' "$AQUI/compila-g16s.sh" && ok "compila-g16s: as etapas (despacho 7, rascunho 7, agrupamento 13, moe_gpu 5, cache_copia 10, encadeia 22, perfil_seg 10, event_profile 19, encadeia_gpu 10 de 16, g16s_integra 17 de 20, separacao 1 de 2, cubins) exigem a contagem exata" || ko "compila-g16s: etapas sem a contagem exata"
grep -q '^  \[ "\$n" = 1 \] || { echo "FALHA: esperado exatamente um binario \$alvo-<hash>, achei \$n"; exit 3; }$' "$AQUI/compila-g16s.sh" && grep -q '^for alvo in g16s_integra g16s_separa_gpu encadeia_gpu; do$' "$AQUI/compila-g16s.sh" && ok "compila-g16s: exige exatamente um binario de g16s_integra" || ko "compila-b: sem a checagem de binario unico"
grep -q 'LASTRO_EXIGE_TILEIRAS=1' "$AQUI/compila-g16s.sh" && ok "compila-b exige o tileiras" || ko "compila-b sem LASTRO_EXIGE_TILEIRAS"
grep -q '^TETO=${G16S_TETO-1000}$' "$AQUI/janela-g16s.sh" && grep -q 'npedidos=34' "$AQUI/janela-g16s.sh" && ok "janela-g16s: teto padrao 1000 s e roteiro de 34 pedidos" || ko "janela-g16s: teto padrao ou npedidos"
grep -q -- '--dry-run --teto 1060 --' "$AQUI/lanca-g16s.sh" && grep -q -- '--teto 1060 -- env' "$AQUI/lanca-g16s.sh" && ok "lanca-g16s: o envelope recebe --teto 1060 (1000 do roteiro mais folga)" || ko "lanca-g16s: teto do envelope"
grep -q '^N_SEG=4; TETO_SEG=300 ' "$AQUI/janela-g16s.sh" && ok "janela-g16s: etapa de seguranca com 4 testes e teto de 240 s" || ko "janela-g16s: N_SEG/TETO_SEG"
grep -q -- '-u LASTRO_ENCADEIA ' "$AQUI/janela-g16s.sh" && ok "janela-g16s: LASTRO_ENCADEIA herdada sai do ambiente do teste" || ko "janela-g16s nao remove LASTRO_ENCADEIA do ambiente"
grep -q 'segmentos_gravados:20 stages_recorded:11' "$AQUI/janela-g16s.sh" && grep -q 'for t in resumo passos seg evt; do' "$AQUI/janela-g16s.sh" && grep -q 'esp \* 20' "$AQUI/janela-g16s.sh" && grep -q 'esp \* 11' "$AQUI/janela-g16s.sh" && ok "janela-g16s: tabelas_ok exige a tabela de segmentos com 20 pares e a de eventos com 11 etapas por pedido, segmentos_gravados 20 e stages_recorded 11" || ko "janela-g16s: tabelas_ok sem as tabelas de segmentos e de eventos"
grep -q -- '-u LASTRO_PERFIL_SEG ' "$AQUI/janela-g16s.sh" && ok "janela-g16s: LASTRO_PERFIL_SEG herdada sai do ambiente do teste" || ko "janela-g16s nao remove LASTRO_PERFIL_SEG do ambiente"
grep -q -- '-u LASTRO_EVENT_PROFILE ' "$AQUI/janela-g16s.sh" && ok "janela-g16s: LASTRO_EVENT_PROFILE herdada sai do ambiente do teste" || ko "janela-g16s nao remove LASTRO_EVENT_PROFILE do ambiente"
grep -q 'seg_sha256=' "$AQUI/janela-g16s.sh" && grep -q 'evt_sha256=' "$AQUI/janela-g16s.sh" && ok "janela-g16s: a validade leva o hash da tabela de segmentos e o da tabela de eventos" || ko "janela-g16s: validade sem seg_sha256 ou evt_sha256"
mkdir -p "$T/fcargo"; printf '#!/bin/sh\ncat "$FAKE_SAIDA"; exit ${FAKE_RC:-0}\n' > "$T/fcargo/cargo"; chmod +x "$T/fcargo/cargo"
sed -n '/^exige() {/,/^}/p' "$AQUI/compila-g16s.sh" > "$T/exige.sh"
exige_com() {  # $1 = saida falsa, $2 = rc falso, $3 = esperados (n np extra); devolve o rc de exige
  printf '%b' "$1" > "$T/fsaida.txt"
  ( EX="$T/exige.sh"; export FAKE_SAIDA="$T/fsaida.txt" FAKE_RC=$2 PATH="$T/fcargo:$PATH"; T=60; . "$EX"; eval "exige rot $3 --lib x" ) > /dev/null 2>&1
}
exige_com 'running 6 tests\ntest result: ok. 6 passed; 0 failed; 0 ignored\n' 0 '6 6 ""'; [ $? = 0 ] && ok "exige: 6 testes passando = ok" || ko "exige: caso bom"
exige_com 'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: ZERO testes com rc 0 e recusado (rc 4)" || ko "exige: zero testes passou"
exige_com 'running 5 tests\ntest result: ok. 5 passed; 0 failed\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: numero diferente de testes e recusado" || ko "exige: contagem"
exige_com 'running 5 tests\ntest result: ok. 6 passed; 0 failed\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: running diferente do esperado com 6 passando e recusado" || ko "exige: contagem do running"
exige_com 'running 6 tests\ntest result: ok. 0 passed; 0 failed\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: running 6 com zero passando e recusado" || ko "exige: zero passando"
exige_com 'running 6 tests\ntest result: FAILED. 5 passed; 1 failed\n' 101 '6 6 ""'; [ $? = 4 ] && ok "exige: teste falho e recusado" || ko "exige: falha"
exige_com 'running 1 test\ntest result: ok. 1 passed; 0 failed\n' 0 '1 1 "cubin ok:"'; [ $? = 4 ] && ok "exige: sem a linha cubin ok: e recusado" || ko "exige: sem cubin ok"
exige_com 'running 1 test\ncubin ok: 6 combinacoes\ntest result: ok. 1 passed; 0 failed\n' 0 '1 1 "cubin ok:"'; [ $? = 0 ] && ok "exige: com cubin ok: passa" || ko "exige: cubin ok"

# --- pacote do lanca-b (capturado pelo ssh falso): cobre CADA entrada do CONGELADO, sem sobra; arvore de destino nova e com versoes antigas; manifesto confere antes de compilar ---
RAIZ10=$(cd "$AQUI/../.." && pwd)
PASTA10=$(basename "$AQUI")
{ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA10/CONGELADO.sha256"; } | sort -u > "$T/manifesto.txt"
if [ -s "$T/pacote.tar" ]; then tar -tf "$T/pacote.tar" | grep -v '/$' | sort -u > "$T/membros.txt"; else : > "$T/membros.txt"; fi
comm -23 "$T/manifesto.txt" "$T/membros.txt" > "$T/faltam.txt"; comm -13 "$T/manifesto.txt" "$T/membros.txt" > "$T/sobram.txt"
[ -s "$T/manifesto.txt" ] && [ ! -s "$T/faltam.txt" ] && ok "pacote do lanca-b cobre TODAS as entradas do CONGELADO (e leva o proprio manifesto): $(wc -l < "$T/manifesto.txt") arquivos" || ko "pacote do lanca-b nao cobre o CONGELADO; faltam: $(head -3 "$T/faltam.txt" | tr '\n' ' ')"
[ ! -s "$T/sobram.txt" ] && ok "pacote do lanca-b nao leva nada fora do CONGELADO" || ko "pacote do lanca-b leva fora do CONGELADO: $(head -3 "$T/sobram.txt" | tr '\n' ' ')"
grep -Eq 'tar -C [^ ]+ -xmf -' "$T/ssh.log" && ok "lanca-b: a extracao remota usa tar -xmf (substitui versoes antigas, nao as preserva)" || ko "lanca: extracao remota sem -xmf: $(grep -c . "$T/ssh.log") linhas no ssh.log"
transporta() {  # $1 = destino; $2 = antigo: pre-popula versoes antigas de arquivos que o manifesto exige (o tar -xm substitui)
  local D=$1 f; mkdir -p "$D"
  if [ "${2:-}" = antigo ]; then
    for f in qual-runs/$PASTA10/janela-g16s.sh qual-runs/$PASTA10/compila-g16s.sh rust/moe-rt/src/lib.rs; do mkdir -p "$D/$(dirname "$f")"; echo antigo > "$D/$f"; done
  fi
  tar -C "$D" -xmf "$T/pacote.tar" && ( cd "$D" && sha256sum -c --quiet "$D/qual-runs/$PASTA10/CONGELADO.sha256" ) > "$T/conf.txt" 2>&1
}
# --- dependencias de compilacao (include_str!/include_bytes!) dos .rs do manifesto: cada arquivo incluido tem de estar no manifesto (independe da igualdade pacote/manifesto) ---
python3 -I - "$RAIZ10" "$AQUI/CONGELADO.sha256" > "$T/deps.txt" 2>&1 <<'PY'
import os, re, sys
raiz, man = sys.argv[1], sys.argv[2]
lista = [l.split("  ", 1)[1].strip() for l in open(man) if "  " in l]
no_man = set(lista)
falta = []
for f in lista:
    if not f.endswith(".rs"):
        continue
    src = open(os.path.join(raiz, f), encoding="utf-8").read()
    for m in re.finditer(r'include_(?:str|bytes)!\(\s*(concat!\(\s*env!\("CARGO_MANIFEST_DIR"\)\s*,\s*"([^"]+)"\s*\)|"([^"]+)")\s*\)', src):
        if m.group(2):
            alvo = os.path.normpath(os.path.join("rust/moe-rt", m.group(2).lstrip("/")))
        else:
            alvo = os.path.normpath(os.path.join(os.path.dirname(f), m.group(3)))
        if alvo not in no_man:
            falta.append("%s inclui %s fora do manifesto" % (f, alvo))
    if re.search(r'include!\(', src):
        falta.append("%s usa include!(...) (nao analisado)" % f)
for x in falta:
    print(x)
sys.exit(1 if falta else 0)
PY
[ $? = 0 ] && ok "dependencias include_str!/include_bytes! dos .rs do manifesto estao todas no manifesto" || ko "dependencias: $(head -3 "$T/deps.txt" | tr '\n' ';')"
transporta "$T/dest-novo" && ok "destino novo: o manifesto confere (sha256sum -c) apos o transporte, antes de qualquer compilacao" || ko "destino novo: $(head -3 "$T/conf.txt")"
transporta "$T/dest-antigo" antigo && ok "destino com versoes antigas: substituidas, manifesto confere" || ko "destino antigo: $(head -3 "$T/conf.txt")"
# compilacao real do pacote extraido em destino NOVO (sem GPU; target em ~/.cache; moe-monitor e dependencia de preparacao, ligada do repositorio local): G16S_SEM_COMPILACAO=1 pula (so os mutantes)
if [ "${G16S_SEM_COMPILACAO:-}" != 1 ]; then
  ln -s "$RAIZ10/rust/moe-monitor" "$T/dest-novo/rust/moe-monitor" 2>/dev/null
  ( cd "$T/dest-novo/rust/moe-rt" && export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/g16s-pacote" CUDA_VISIBLE_DEVICES= && cargo test --release --offline --lib --no-run && cargo test --release --offline --no-run --test g16s_integra --test g16s_separa_gpu --test encadeia_gpu --test microbench_g13 ) > "$T/cargo-pacote.txt" 2>&1 && ok "compilacao dos testes (lib e g16s_integra) no destino extraido do pacote, sem GPU" || ko "compilacao do pacote em destino novo: $(grep -E '^error' "$T/cargo-pacote.txt" | head -3 | tr '\n' ';')"
else
  echo "pulado: compilacao do pacote (G16S_SEM_COMPILACAO=1)"
fi
# o binario REAL (so --list, sem GPU): o filtro da janela lista exatamente um teste; o nome antigo lista zero
if [ "${G16S_SEM_COMPILACAO:-}" != 1 ]; then
  BREAL=$(ls -t "${HOME:?}"/.cache/cargo-target/g16s-pacote/release/deps/g16s_integra-* 2>/dev/null | grep -v '\.d$' | head -1)
  TJ=$(sed -n 's/^TESTE_INTEGRA=//p' "$AQUI/janela-g16s.sh")
  if [ -x "$BREAL" ] && [ -n "$TJ" ] && [ "$(CUDA_VISIBLE_DEVICES= "$BREAL" "$TJ" --exact --ignored --list 2>/dev/null | grep -c ': test$')" = 1 ] && [ "$(CUDA_VISIBLE_DEVICES= "$BREAL" gpu_g16s_integra_antigo --exact --ignored --list 2>/dev/null | grep -c ': test$')" = 0 ]; then ok "binario real g16s_integra: o filtro da janela ($TJ) lista exatamente 1 teste e o nome antigo lista 0"; else ko "binario real: --list do filtro da janela ($TJ)"; fi
  BSEG=$(ls -t "${HOME:?}"/.cache/cargo-target/g16s-pacote/release/deps/encadeia_gpu-* 2>/dev/null | grep -v '\.d$' | head -1)
  NSEG=$(sed -n 's/^N_SEG=\([0-9]*\);.*/\1/p' "$AQUI/janela-g16s.sh"); FSEG=$(sed -n 's/^FILTRO_SEG=\([a-z_]*\);.*/\1/p' "$AQUI/janela-g16s.sh")
  if [ -x "$BSEG" ] && [ -n "$FSEG" ]; then
    CUDA_VISIBLE_DEVICES= blk "lista_seguranca $BSEG $FSEG"; C1=$(cat "$T/saida.txt")
    CUDA_VISIBLE_DEVICES= blk "lista_seguranca $BSEG ''"; C2=$(cat "$T/saida.txt")
    NOMES=$(CUDA_VISIBLE_DEVICES= "$BSEG" "$FSEG" --ignored --list 2>/dev/null | grep ': test$' | grep -vc "^$FSEG")
    TODOS=$(CUDA_VISIBLE_DEVICES= "$BSEG" --ignored --list 2>/dev/null | grep ': test$')
    [ "$C1" = "$NSEG" ] && [ "$C1" = 4 ] && ok "binario real encadeia_gpu: com o filtro $FSEG lista exatamente 4 testes (a checagem N_LISTA_SEG da janela passa, sem GPU)" || ko "binario real encadeia_gpu: com o filtro lista $C1 (esperado 4)"
    [ "$C2" = 6 ] && [ "$NOMES" = 0 ] && printf '%s\n' "$TODOS" | grep -q 'g4e::' && ok "binario real encadeia_gpu: sem filtro lista 6 (os 2 do g4e, incluido por #[path], entram), por isso a etapa usa o filtro; com o filtro nenhum g4e:: e selecionado" || ko "binario real encadeia_gpu: sem filtro $C2, nomes fora do filtro $NOMES"
  else ko "binario real encadeia_gpu ou filtro ausente"; fi
fi
if [ "${G16S_SEM_COMPILACAO:-}" != 1 ]; then
  BSEP=$(ls -t "${HOME:?}"/.cache/cargo-target/g16s-pacote/release/deps/g16s_separa_gpu-* 2>/dev/null | grep -v '\.d$' | head -1)
  if [ -x "$BSEP" ] && [ "$(CUDA_VISIBLE_DEVICES= "$BSEP" gpu_g16s_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock --exact --ignored --list 2>/dev/null | grep -c ': test$')" = 1 ] && CUDA_VISIBLE_DEVICES= "$BSEP" gpu_g16s_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock --exact --ignored --nocapture 2>&1 | grep -q 'IGNORADO: LASTRO_GPU_TESTES=1'; then ok "binario real g16s_separa_gpu: o filtro exato lista 1 teste de GPU e, sem LASTRO_GPU_TESTES, ele nao toca o device (IGNORADO)"; else ko "binario real g16s_separa_gpu: --list ou execucao sem GPU"; fi
fi
printf 'export G16S_SSH_ALVO=a\nexport G16S_RAIZ_REMOTA=/abs\nexport G16S_ENV_REMOTO=a/b.env\nexport G16S_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
# --- contrato produtor/consumidor: o teste Rust grava limites, valores e gap com round-trip ({:e}), nunca com precisao fixa ---
RS="$AQUI/../../rust/moe-rt/tests/g16s_integra.rs"
if [ -f "$RS" ] && ! grep -E '"(lim_cruzado_l2|lim_cruzado_abs|lim_dump_l2|lim_dump_abs|cruzado_l2_max|cruzado_abs_max|dump_l2_max|div_gap)"' "$RS" | grep -Eq '\{[^}]*:\.[0-9]'; then ok "g16s_integra.rs grava limites, valores de corretude e gap sem precisao fixa"; else ko "g16s_integra.rs usa precisao fixa em limite ou valor de corretude (ou o arquivo nao existe)"; fi
grep -q '"lim_cruzado_abs", format!("{:e}", lc.abs)' "$RS" && ok "g16s_integra.rs: lim_cruzado_abs em formato round-trip" || ko "g16s_integra.rs: lim_cruzado_abs fora do formato round-trip"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 g16s_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/g16s_integra-aaaa"; chmod +x "$T/deps1/g16s_integra-aaaa"; : > "$T/deps1/g16s_integra-aaaa.d"; : > "$T/deps1/g16s_integra-aaaa.rmeta"; chmod +x "$T/deps1/g16s_integra-aaaa.d" "$T/deps1/g16s_integra-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1 g16s_integra"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/g16s_integra-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/g16s_integra-aaaa" "$T/deps2/g16s_integra-aaaa"; cp "$T/deps1/g16s_integra-aaaa" "$T/deps2/g16s_integra-cccc"; chmod +x "$T/deps2"/g16s_integra-*
blk "acha_binario $T/deps2 g16s_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/g16s_integra-nx"; blk "acha_binario $T/deps0 g16s_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
# tabelas_ok: resumo e passos com dados e o numero esperado de pedidos (um logits_hash por pedido, coluna 5 = campo)
mk_tab() {  # $1 = prefixo, $2 = pedidos, $3 = densa, $4 = experts, $5 = agrupamento, $6 = "sem-<campo>" (omite o campo geral), $7 = fios, $8 = pedidos declarados, $9 = segmentos gravados, $10 = etapas gravadas
  printf 'a\tb\n1\t2\n' > "$1.passos.tsv"; printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$1.resumo.tsv"
  local i; for i in $(seq "$2"); do printf '%s\tp2\tref\t0\tlogits_hash\tabc\n' "$i" >> "$1.resumo.tsv"; done
  printf 'pedido\tcaso\tvia\tdescartado\ttipo\tseg\tns\n' > "$1.seg.tsv"; for i in $(seq "$2"); do local j; for j in $(seq 20); do printf '%s\tp2\tcom\t0\tgdn\ts3\t5\n' "$i" >> "$1.seg.tsv"; done; done
  printf 'request\tcase\tlane\tdiscarded\tstage\tgpu_ns\tgap_ns\tlaunches\n' > "$1.evt.tsv"; for i in $(seq "$2"); do local j; for j in $(seq 11); do printf '%s\tp2\tcom\t0\tsum\t5\t0\t1\n' "$i" >> "$1.evt.tsv"; done; done
  local par k w o
  for par in "chave_densa ${3-v2a}" "chave_experts ${4-v2a}" "chave_agrupamento ${5-grade}" "fios ${7-3}" "pedidos ${8-$2}" "segmentos_gravados ${9-20}" "stages_recorded ${10-11}" "vram_pico_processo 7516192768"; do
    k=${par% *}; [ "${6-}" = "sem-$k" ] || printf '0\tgeral\tgeral\t0\t%s\t%s\n' "$k" "${par#* }" >> "$1.resumo.tsv"
  done; }
mk_tab "$T/tab21" 34; blk "tabelas_ok $T/tab21 34"; [ $? = 0 ] && ok "tabelas_ok: 34 pedidos esperados e presentes" || ko "tabelas_ok 34"
blk "tabelas_ok $T/tab21 54 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: numero de pedidos diferente recusa" || ko "tabelas_ok n"
mk_tab "$T/tab23" 33; blk "tabelas_ok $T/tab23 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: 33 de 34 pedidos recusa" || ko "tabelas_ok 33"
mk_tab "$T/tabv" 34; : > "$T/tabv.passos.tsv"; blk "tabelas_ok $T/tabv 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela vazia recusa" || ko "tabelas_ok vazia"
mk_tab "$T/tabh" 34; printf 'a\n' > "$T/tabh.passos.tsv"; blk "tabelas_ok $T/tabh 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: passos so com o cabecalho recusa" || ko "tabelas_ok so cabecalho"
blk "tabelas_ok $T/nao-existe 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela ausente recusa" || ko "tabelas_ok ausente"
mk_tab "$T/tabd1" 34 v1; blk "tabelas_ok $T/tabd1 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_densa v1 recusa (o denso fica em v2a)" || ko "tabelas_ok chave_densa v1"
mk_tab "$T/tabds" 34; sed -i '/chave_densa/d' "$T/tabds.resumo.tsv"; blk "tabelas_ok $T/tabds 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem chave_densa recusa" || ko "tabelas_ok sem chave_densa"
mk_tab "$T/tabe1" 34 v2a v1; blk "tabelas_ok $T/tabe1 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_experts v1 recusa (os experts ficam em v2a)" || ko "tabelas_ok chave_experts v1"
mk_tab "$T/tabes" 34; sed -i '/chave_experts/d' "$T/tabes.resumo.tsv"; blk "tabelas_ok $T/tabes 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem chave_experts recusa" || ko "tabelas_ok sem chave_experts"
mk_tab "$T/tabdd" 34; printf '0\tgeral\tgeral\t0\tchave_densa\tv2a\n' >> "$T/tabdd.resumo.tsv"; blk "tabelas_ok $T/tabdd 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_densa duplicada recusa" || ko "tabelas_ok chave_densa dup"
mk_tab "$T/taba1" 34 v2a v2a ref; blk "tabelas_ok $T/taba1 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_agrupamento ref recusa (o agrupamento fica no padrao grade)" || ko "tabelas_ok chave_agrupamento ref"
mk_tab "$T/tabas" 34; sed -i '/chave_agrupamento/d' "$T/tabas.resumo.tsv"; blk "tabelas_ok $T/tabas 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem chave_agrupamento recusa" || ko "tabelas_ok sem chave_agrupamento"
mk_tab "$T/tabad" 34; printf '0\tgeral\tgeral\t0\tchave_agrupamento\tgrade\n' >> "$T/tabad.resumo.tsv"; blk "tabelas_ok $T/tabad 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_agrupamento duplicada recusa" || ko "tabelas_ok chave_agrupamento dup"
for k in fios pedidos segmentos_gravados stages_recorded; do mk_tab "$T/tabo-$k" 34 v2a v2a grade "sem-$k"; blk "tabelas_ok $T/tabo-$k 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem $k recusa" || ko "tabelas_ok sem $k"; done
mk_tab "$T/tabe19" 34 v2a v2a grade "" 3 34 20 10; blk "tabelas_ok $T/tabe19 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: stages_recorded 10 recusa (esperado 11)" || ko "tabelas_ok etapas 10"
mk_tab "$T/tabe12" 34 v2a v2a grade "" 3 34 20 12; blk "tabelas_ok $T/tabe12 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: stages_recorded 12 recusa (esperado 11)" || ko "tabelas_ok etapas 12"
mk_tab "$T/tabed" 34; printf '0\tgeral\tgeral\t0\tstages_recorded\t11\n' >> "$T/tabed.resumo.tsv"; blk "tabelas_ok $T/tabed 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: stages_recorded duplicado recusa" || ko "tabelas_ok etapas dup"
mk_tab "$T/tabev" 34; rm "$T/tabev.evt.tsv"; blk "tabelas_ok $T/tabev 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem a tabela de eventos recusa" || ko "tabelas_ok sem evt"
mk_tab "$T/tabew" 34; sed -i '$d' "$T/tabew.evt.tsv"; blk "tabelas_ok $T/tabew 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela de eventos com uma linha a menos recusa" || ko "tabelas_ok evt a menos"
mk_tab "$T/tabex" 34; printf '999\tp2\tcom\t0\tsum\t5\t0\t1\n' >> "$T/tabex.evt.tsv"; sed -i '2d' "$T/tabex.evt.tsv"; blk "tabelas_ok $T/tabex 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido 999 na tabela de eventos recusa" || ko "tabelas_ok evt 999"
mk_tab "$T/tabez" 34; : > "$T/tabez.evt.tsv"; blk "tabelas_ok $T/tabez 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela de eventos vazia recusa" || ko "tabelas_ok evt vazia"
mk_tab "$T/tabr1" 34 v2a v2a grade "" 3 33; blk "tabelas_ok $T/tabr1 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedidos declarados 33 recusa (esperados 34)" || ko "tabelas_ok pedidos 33"
mk_tab "$T/tabf1" 34 v2a v2a grade "" 4; blk "tabelas_ok $T/tabf1 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: fios 4 recusa (congelado em 3)" || ko "tabelas_ok fios 4"
mk_tab "$T/tabc1" 34 v2a v2a grade "" 3 34 19; blk "tabelas_ok $T/tabc1 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: segmentos_gravados 19 recusa (esperado 20)" || ko "tabelas_ok segmentos 19"
mk_tab "$T/tabvd" 34; printf '0\tgeral\tgeral\t0\tvram_pico_processo\t99\n' >> "$T/tabvd.resumo.tsv"; blk "tabelas_ok $T/tabvd 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: vram_pico_processo duplicado recusa" || ko "tabelas_ok vram dup"
mk_tab "$T/tabvs" 34 v2a v2a grade "sem-vram_pico_processo"; blk "tabelas_ok $T/tabvs 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem vram_pico_processo recusa" || ko "tabelas_ok sem vram"
mk_tab "$T/tabpx" 34; printf '999\tp2\tref\t0\t1\t1\t1\t1\n' >> "$T/tabpx.passos.tsv"; blk "tabelas_ok $T/tabpx 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido 999 nos passos recusa" || ko "tabelas_ok passos 999"
mk_tab "$T/tabp0" 34; printf '0\tp2\tref\t0\t1\t1\t1\t1\n' >> "$T/tabp0.passos.tsv"; blk "tabelas_ok $T/tabp0 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido 0 nos passos recusa" || ko "tabelas_ok passos 0"
mk_tab "$T/tabfd" 34; printf '0\tgeral\tgeral\t0\tfios\t3\n' >> "$T/tabfd.resumo.tsv"; blk "tabelas_ok $T/tabfd 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: fios duplicado recusa" || ko "tabelas_ok fios dup"
mk_tab "$T/tabgd" 34; printf '0\tgeral\tgeral\t0\tsegmentos_gravados\t20\n' >> "$T/tabgd.resumo.tsv"; blk "tabelas_ok $T/tabgd 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: segmentos_gravados duplicado recusa" || ko "tabelas_ok segmentos dup"
mk_tab "$T/tabsg" 34; rm "$T/tabsg.seg.tsv"; blk "tabelas_ok $T/tabsg 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem a tabela de segmentos recusa" || ko "tabelas_ok sem seg"
mk_tab "$T/tabsh" 34; sed -i '$d' "$T/tabsh.seg.tsv"; blk "tabelas_ok $T/tabsh 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela de segmentos com uma linha a menos recusa" || ko "tabelas_ok seg a menos"
mk_tab "$T/tabsx" 34; printf '999\tp2\tcom\t0\tgdn\ts3\t5\n' >> "$T/tabsx.seg.tsv"; sed -i '2d' "$T/tabsx.seg.tsv"; blk "tabelas_ok $T/tabsx 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido 999 na tabela de segmentos recusa" || ko "tabelas_ok seg 999"
mk_tab "$T/tabsv" 34; : > "$T/tabsv.seg.tsv"; blk "tabelas_ok $T/tabsv 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela de segmentos vazia recusa" || ko "tabelas_ok seg vazia"
# analisador (sem GPU): autoteste
[ "$(python3 -I -c 'import tempfile; print(tempfile.gettempdir())')" = "$T" ] && ok "TMPDIR do teste aponta para a pasta tja (nada vai para o /tmp do sistema)" || ko "TMPDIR do teste nao aponta para $T"
python3 -I "$AQUI/analisa-g16s.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-g16s.py autoteste" || ko "analisa-b autoteste: $(cat "$T/an.txt")"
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
  valida-ok) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; SEG_FINAL=OK; exit 0 ;;
  valida-cleanup) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; SEG_FINAL=OK; SONDA_PID=4242424; exit 0 ;;
  valida-sem-seguranca) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; exit 0 ;;
  valida-seguranca-falha) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; SEG_FINAL=FALHA; exit 0 ;;
  valida-sem-veredito) MODO=janela; SAIDA=\$SAIDAF; exit 0 ;;
  fim-de-etapa) SONDA_PID=4242424; derruba_ou_aborta; echo proxima-serie >> "\$OUTF" ;;
  exit-rc0) SONDA_PID=4242424; exit 0 ;;
  erro-anterior) SONDA_PID=4242424; exit 7 ;;
  sane-aborto) echo "caminho /home/x" >> "\$LOGF"; SONDA_PID=4242424; derruba_ou_aborta ;;
  sane-rc0) echo "caminho /home/x" >> "\$LOGF"; exit 0 ;;
  sane-rc7) echo "caminho /home/x" >> "\$LOGF"; exit 7 ;;
  fim-interrompida) exit 5 ;;
  espera-lastro) lanca_lastro 30 "\$T2/f2.sh"; espera_lastro || { registra "FALHA DE INFRAESTRUTURA espera (pids:\$PENDENTES arvore:\$LASTRO_ARVORE)"; exit 4; }; echo proxima-serie >> "\$OUTF" ;;
esac
EOS
printf '#!/usr/bin/env bash\nsleep %s &\nsleep 1.3\nexit 0\n' $((MB+11)) > "$T/f2.sh"; chmod +x "$T/f2.sh"
grep -qx "sleep $((MB+11)) &" "$T/f2.sh" && [ -x "$T/f2.sh" ] && ok "cena espera-lastro: f2.sh criado com o sleep de marcador $((MB+11))" || ko "cena espera-lastro: f2.sh ausente ou sem o sleep de marcador (MB=$MB)"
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
validade() {  # $1 = cena, $2 = rc esperado, $3 = MOCKFALHA, $4 = estado esperado em validade-g16s.txt
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" SD="$T/sd-$1" rc; mkdir -p "$SD"; : > "$LOGF"; : > "$OUTF"
  printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$SD/g16s.resumo.tsv"; printf 'pedido\n' > "$SD/g16s.passos.tsv"; printf 'pedido\n' > "$SD/g16s.seg.tsv"; printf 'pedido\n' > "$SD/g16s.evt.tsv"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T SAIDAF=$SD MOCKFALHA=$3 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  [ "$rc" = "$2" ] && grep -qx "estado=$4" "$SD/validade-g16s.txt" && grep -q "^resumo_sha256=" "$SD/validade-g16s.txt" && grep -q "^passos_sha256=" "$SD/validade-g16s.txt" && grep -q "^seg_sha256=" "$SD/validade-g16s.txt" && grep -q "^evt_sha256=" "$SD/validade-g16s.txt" && ok "validade final ($1): rc=$rc, estado=$4" || ko "validade ($1): rc=$rc $(cat "$SD/validade-g16s.txt" 2>/dev/null)"
}
validade valida-ok 0 0 VALIDA
validade valida-cleanup 4 1 INVALIDA
validade valida-sem-veredito 0 0 INVALIDA
validade valida-sem-seguranca 0 0 INVALIDA
validade valida-seguranca-falha 0 0 INVALIDA
grep -qx "seguranca=OK" "$T/sd-valida-ok/validade-g16s.txt" && grep -qx "seguranca=ausente" "$T/sd-valida-sem-seguranca/validade-g16s.txt" && grep -qx "seguranca=FALHA" "$T/sd-valida-seguranca-falha/validade-g16s.txt" && ok "validade: o campo seguranca registra OK, ausente e FALHA" || ko "validade: campo seguranca"
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-g16s.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-g16s.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-g16s.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-g16s.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" G16S_ENV="$T/b.env" G16S_SAIDA="$T/pf-exist" "$AQUI/janela-g16s.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" G16S_ENV="$T/b.env" G16S_SAIDA="$T/jn-exist" "$AQUI/janela-g16s.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-g16s.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-g16s.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && grep -q "o log ja existe" "$T/o2.txt" && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" G16S_ENV="$T/b.env" G16S_SAIDA="$T/jn-novo" "$AQUI/janela-g16s.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-g16s.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-g16s.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-g16s.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g16s.sh" 2>&1 | head -1 | grep -q "defina G16S_ENV" ) && ok "compila-b recusa sem G16S_ENV" || ko "compila sem env"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/A-FALSO"; mkdir -p "$PQ" "$R/qual-runs/AB-JUNTAS-20261118" "$R/qual-runs/G4D2-MODELO-GPU-20261115" "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115" "$R/rust/moe-rt/target/release/deps" "$E/dumps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-g16s.sh" "$PQ/janela-g16s.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"; printf 'a\tb\n' > "$R/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
  printf 'dump\n' > "$E/dumps/d.bin"; ( cd "$E/dumps" && sha256sum d.bin ) > "$R/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"
  ( cd "$R" && sha256sum qual-runs/A-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport G16S_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/dumps" "$E/cuda" > "$E/b.env"
  cat > "$E/bin/nvidia-smi" <<'EON'
#!/usr/bin/env bash
case "$*" in
  *name,compute_cap*) echo "NVIDIA GeForce RTX 5090, 12.0, 32607";;
  *power.limit*) echo "575.00 W";;
  *query-compute-apps*) [ -e "$E2E_RODANDO" ] && { [ -z "${E2E_SEM_I6:-}" ] || ! grep -q "$E2E_SEM_I6" "$E2E_RODANDO"; } && echo "123, /x/$(cat "$E2E_RODANDO")"; true;;
  *memory.used*) echo 400;;
esac
exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/g16s_integra-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste; escreve as tres tabelas e o veredito conforme E2E_REPROVA; E2E_PEDIDOS = numero de pedidos escritos (padrao 34)
# so existe o teste real gpu_g16s_integra: --list lista um com esse nome e zero com qualquer outro; rodar outro nome nao executa nada (como o libtest, rc 0 sem tabelas)
if [ "${*: -1}" = --list ] || [[ " $* " == *" --list "* ]]; then [ "$1" = gpu_g16s_integra ] && echo "gpu_g16s_integra: test"; echo; echo "tests"; exit 0; fi
[ "$1" = gpu_g16s_integra ] || { echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out"; exit 0; }
echo g16s_integra-fake > "$E2E_RODANDO"; sleep 2.2
p=$LASTRO_G16S_SAIDA; n=${E2E_PEDIDOS:-34}
printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$p.resumo.tsv"; for i in $(seq $n); do printf '%s\tp2\tref\t0\tlogits_hash\tabc\n' "$i" >> "$p.resumo.tsv"; done
printf '0\tgeral\tgeral\t0\tchave_densa\tv2a\n0\tgeral\tgeral\t0\tchave_experts\tv2a\n0\tgeral\tgeral\t0\tchave_agrupamento\tgrade\n0\tgeral\tgeral\t0\tfios\t3\n0\tgeral\tgeral\t0\tpedidos\t'"$n"'\n0\tgeral\tgeral\t0\tsegmentos_gravados\t20\n0\tgeral\tgeral\t0\tstages_recorded\t11\n0\tgeral\tgeral\t0\tvram_pico_processo\t7516192768\n' >> "$p.resumo.tsv"
printf 'pedido\tcaso\tvia\tdescartado\ttipo\tseg\tns\n' > "$p.seg.tsv"; for i in $(seq $n); do for j in $(seq 20); do printf '%s\tp2\tcom\t0\tgdn\ts3\t5\n' "$i" >> "$p.seg.tsv"; done; done
printf 'request\tcase\tlane\tdiscarded\tstage\tgpu_ns\tgap_ns\tlaunches\n' > "$p.evt.tsv"; for i in $(seq $n); do for j in $(seq 11); do printf '%s\tp2\tcom\t0\tsum\t5\t0\t1\n' "$i" >> "$p.evt.tsv"; done; done
printf 'pedido\tcaso\tvia\tdescartado\tpasso\tms\tid\tmargem\n1\tp2\tref\t0\t0\tn/d\t1\t1.0\n' > "$p.passos.tsv"
rm -f "$E2E_RODANDO"
if [ -n "${E2E_REPROVA:-}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/g16s_separa_gpu-fake" <<'EON'
#!/usr/bin/env bash
# binario falso do g16s_separa_gpu: --list lista E2E_SEP_LISTA (padrao 1) teste de GPU com o nome real; rodar escreve o relatorio do libtest conforme E2E_SEP_FALHA, E2E_SEP_IGN, E2E_SEP_NOLINHA, E2E_SEP_TIMEOUT, E2E_SEP_RC0
nome=gpu_g16s_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock
if [[ " $* " == *" --list "* ]]; then if [ "$1" = "$nome" ]; then n=${E2E_SEP_LISTA:-1}; else n=0; fi; for i in $(seq "$n"); do echo "$nome: test"; done; echo; echo "$n tests, 0 benchmarks"; exit 0; fi
[ "$#" = 5 ] && [ "$1 $2 $3 $4 $5" = "$nome --exact --ignored --nocapture --test-threads=1" ] || { echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out"; exit 0; }
echo g16s_separa_gpu-fake > "$E2E_RODANDO"; sleep 1; rm -f "$E2E_RODANDO"
[ -z "${E2E_SEP_TIMEOUT:-}" ] || sleep 30
echo "running 1 test"
if [ -n "${E2E_SEP_FALHA:-}" ]; then echo "test $nome ... FAILED"; echo "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 1 filtered out"; [ -n "${E2E_SEP_RC0:-}" ] && exit 0; exit 101; fi
if [ -n "${E2E_SEP_IGN:-}" ]; then echo "test $nome ... IGNORADO: LASTRO_GPU_TESTES=1 nao definida (o teste de GPU nao tocou o device)"; else
  [ -n "${E2E_SEP_NOLINHA:-}" ] && echo "test $nome ... ok" || echo "test $nome ... gpu(Sum) us: normal0 5.00 normal50 55.00 fila0 5.00 fila50 5.00"; fi
echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 1.0s"; exit "${E2E_SEP_RC:-0}"
EON
  cat > "$R/rust/moe-rt/target/release/deps/encadeia_gpu-fake" <<'EON'
#!/usr/bin/env bash
# binario falso do encadeia_gpu: --list lista E2E_SEG_LISTA (padrao 4) testes de GPU; rodar escreve o relatorio do libtest conforme E2E_SEG_FALHA, E2E_SEG_ZERO, E2E_SEG_IGN, E2E_SEG_RC0 (falha com rc 0)
if [[ " $* " == *" --list "* ]]; then if [ "$1" = gpu_encadeia_ ]; then n=${E2E_SEG_LISTA:-4}; else n=6; fi; for i in $(seq "$n"); do echo "gpu_teste_$i: test"; done; echo; echo "$n tests, 0 benchmarks"; exit 0; fi
[ "$#" = 4 ] && [ "$1 $2 $3 $4" = "gpu_encadeia_ --ignored --nocapture --test-threads=1" ] || { echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out"; exit 0; }
echo encadeia_gpu-fake > "$E2E_RODANDO"; sleep 2.2; rm -f "$E2E_RODANDO"
if [ -n "${E2E_SEG_ZERO:-}" ]; then echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 16 filtered out"; exit 0; fi
echo "running 4 tests"
if [ -n "${E2E_SEG_FALHA:-}" ]; then echo "test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured; 12 filtered out"; [ -n "${E2E_SEG_RC0:-}" ] && exit 0; exit 101; fi
[ -z "${E2E_SEG_IGN:-}" ] || echo "IGNORADO: sem GPU (o teste de GPU nao tocou o device)"
echo "test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out; finished in 2.2s"; exit "${E2E_SEG_RC:-0}"
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/g16s_integra-fake" "$R/rust/moe-rt/target/release/deps/encadeia_gpu-fake" "$R/rust/moe-rt/target/release/deps/g16s_separa_gpu-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/${JN:-janela-g16s.sh}" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/g16s_integra-fake" "$R/rust/moe-rt/target/release/deps/encadeia_gpu-fake" "$R/rust/moe-rt/target/release/deps/g16s_separa_gpu-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G16S_ENV="$E/b.env" G16S_SAIDA="$S" "$@" "$PQ/${JN:-janela-g16s.sh}" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-g16s.log"
  }
  janela_falsa a
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "G16S veredito: VALIDO" "$JLOG" && grep -q "I6 G16S: processo g16s_integra apareceu" "$JLOG" && ok "janela falsa: VALIDO, rc 0, I6 e tabelas conferidos" || ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"
  grep -q "G16S seguranca veredito: OK" "$JLOG" && grep -q "I6 seguranca: processo encadeia_gpu apareceu" "$JLOG" && [ "$(grep -n 'G16S seguranca veredito' "$JLOG" | head -1 | cut -d: -f1)" -lt "$(grep -n '== eventos CUDA por kernel do S3' "$JLOG" | head -1 | cut -d: -f1)" ] && ok "janela falsa: a etapa de seguranca roda e passa ANTES das medidas" || ko "janela falsa a: seguranca (log: $(grep -n 'seguranca\|== ' "$JLOG" 2>/dev/null | head))"
  grep -qx "seguranca=OK" "$E/saida-a/validade-g16s.txt" && ok "validade: seguranca=OK na janela valida" || ko "validade a: sem seguranca=OK"
  V="$E/saida-a/validade-g16s.txt"
  grep -qx "estado=VALIDA" "$V" && grep -qx "rc=0" "$V" && grep -qx "veredito=VALIDO" "$V" && grep -q "^resumo_sha256=$(sha256sum "$E/saida-a/g16s.resumo.tsv" | cut -d' ' -f1)$" "$V" && grep -q "^passos_sha256=$(sha256sum "$E/saida-a/g16s.passos.tsv" | cut -d' ' -f1)$" "$V" && grep -q "^seg_sha256=$(sha256sum "$E/saida-a/g16s.seg.tsv" | cut -d' ' -f1)$" "$V" && grep -q "^evt_sha256=$(sha256sum "$E/saida-a/g16s.evt.tsv" | cut -d' ' -f1)$" "$V" && tail -n 1 "$V" | grep -qx FIM-VALIDADE && ok "janela falsa: validade-g16s.txt VALIDA (rc 0, veredito VALIDO, hashes das quatro tabelas)" || ko "validade a: $(cat "$V" 2>/dev/null)"
  python3 -I "$AQUI/analisa-g16s.py" validade "$V" > "$T/val-real.txt" 2>&1 && grep -q "^validade ok estado=VALIDA veredito=VALIDO" "$T/val-real.txt" && ok "a validade escrita pelo roteiro REAL e lida pelo analisador REAL (mesmo formato do produtor)" || ko "validade do produtor real ilegivel para o analisador: $(cat "$T/val-real.txt")"
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  # regressao do P1 (parecer 272): o nome antigo do filtro lista zero e a janela recusa, sem rodar etapa nem produzir tabelas
  [ "$(grep -c '^TESTE_INTEGRA=gpu_g16s_integra$' "$AQUI/janela-g16s.sh")" = 1 ] && [ "$(grep -c 'gpu_g16s_integra_antigo' "$AQUI/janela-g16s.sh")" = 0 ] && ok "janela-g16s.sh usa o filtro gpu_g16s_integra (um nome errado nao aparece)" || ko "janela-g16s.sh: filtro do estagio de integracao"
  [ "$("$R/rust/moe-rt/target/release/deps/g16s_integra-fake" gpu_g16s_integra_antigo --exact --ignored --list | grep -c ': test$')" = 0 ] && [ "$("$R/rust/moe-rt/target/release/deps/g16s_integra-fake" gpu_g16s_integra --exact --ignored --list | grep -c ': test$')" = 1 ] && ok "binario falso: --list tem um teste com o nome real e zero com o antigo" || ko "binario falso --list"
  grep -q '^SEP_TEST=gpu_g16s_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock; SEP_TIMEOUT=${G16S_SEP_TIMEOUT:-90}; SEP_FILTERED=1 ' "$AQUI/janela-g16s.sh" && grep -q '^fn gpu_g16s_separates_host_wait_from_pure_gpu_and_queue_lane_has_no_deadlock() {$' "$AQUI/../../rust/moe-rt/tests/g16s_separa_gpu.rs" && ok "janela-g16s.sh: o filtro exato da separacao e o nome do teste Rust sao o mesmo" || ko "janela-g16s.sh: filtro da separacao diferente do teste Rust"
  grep -q '^  \[ "\$v" = OK \] && separation_check$' "$AQUI/janela-g16s.sh" && [ "$(grep -n 'separation_check$' "$AQUI/janela-g16s.sh" | head -1 | cut -d: -f1)" -lt "$(grep -n '^estagio_integra' "$AQUI/janela-g16s.sh" | head -1 | cut -d: -f1)" ] && ok "janela-g16s.sh: a separacao e chamada pela etapa de seguranca, antes da etapa dos pedidos" || ko "janela-g16s.sh: separacao fora da etapa de seguranca"
  sed 's/^TESTE_INTEGRA=gpu_g16s_integra$/TESTE_INTEGRA=gpu_g16s_integra_antigo/' "$AQUI/janela-g16s.sh" > "$PQ/janela-b-antigo.sh"; chmod +x "$PQ/janela-b-antigo.sh"
  JN=janela-b-antigo.sh janela_falsa nomeantigo
  [ "$(cat "$E/rc-$$.txt")" != 0 ] && grep -q "o filtro gpu_g16s_integra_antigo lista 0 testes" "$E/out-$$.txt" "$E/saida-nomeantigo/janela-g16s.log" 2>/dev/null && [ ! -e "$E/saida-nomeantigo/g16s.resumo.tsv" ] && ok "janela com o nome antigo: o filtro lista 0 testes e a janela recusa sem rodar o estagio" || ko "janela k (nome antigo): rc=$(cat "$E/rc-$$.txt") $(tail -n 4 "$E/out-$$.txt")"
  janela_falsa b E2E_REPROVA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G16S veredito: REPROVA" "$JLOG" && ok "janela falsa: REPROVA, rc 3" || ko "janela falsa b: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-b/validade-g16s.txt" && grep -qx "rc=3" "$E/saida-b/validade-g16s.txt" && grep -qx "veredito=REPROVA" "$E/saida-b/validade-g16s.txt" && ok "validade: REPROVA = INVALIDA com veredito=REPROVA" || ko "validade b: $(cat "$E/saida-b/validade-g16s.txt" 2>/dev/null)"
  janela_falsa c E2E_SEM_I6=g16s_integra
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "G16S veredito: SEM PROVA" "$JLOG" && ok "janela falsa: sem I6 (processo ausente da lista) = SEM PROVA" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-c/validade-g16s.txt" && ok "validade: I6 ausente = INVALIDA" || ko "validade c: $(cat "$E/saida-c/validade-g16s.txt" 2>/dev/null)"
  seg_cena() {  # $1 = pasta, $2 = texto esperado no log; demais = variaveis do binario falso: a seguranca tem de falhar, a janela ficar SEM PROVA (rc 3) e as medidas NAO rodar
    local nome=$1 txt=$2; shift 2; janela_falsa "$nome" "$@"
    [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G16S seguranca veredito: FALHA" "$JLOG" && grep -q "$txt" "$JLOG" && ! grep -q "== eventos CUDA por kernel do S3" "$JLOG" && [ ! -e "$E/saida-$nome/g16s.resumo.tsv" ] && grep -qx "estado=INVALIDA" "$E/saida-$nome/validade-g16s.txt" && grep -qx "veredito=SEM PROVA" "$E/saida-$nome/validade-g16s.txt" && grep -qx "seguranca=FALHA" "$E/saida-$nome/validade-g16s.txt" && ok "janela falsa ($nome): seguranca falhou = SEM PROVA, rc 3, sem medidas, validade INVALIDA com seguranca=FALHA" || ko "janela falsa ($nome) rc=$(cat "$E/rc-$$.txt"): $(tail -n 8 "$JLOG" 2>/dev/null)"
  }
  seg_cena sfalha "G16S seguranca: teste rc=101" E2E_SEG_FALHA=1
  seg_cena srcok "G16S seguranca: teste rc=0" E2E_SEG_FALHA=1 E2E_SEG_RC0=1
  seg_cena szero "G16S seguranca: teste rc=0" E2E_SEG_ZERO=1
  seg_cena srcruim "G16S seguranca: teste rc=101" E2E_SEG_RC=101
  seg_cena singora "G16S seguranca: teste rc=0" E2E_SEG_IGN=1
  seg_cena si6 "I6 seguranca: o processo do teste NAO apareceu" E2E_SEM_I6=encadeia_gpu
  grep -q "G16S separacao veredito: OK" "$E/saida-a/janela-g16s.log" && [ "$(grep -n 'G16S separacao veredito' "$E/saida-a/janela-g16s.log" | head -1 | cut -d: -f1)" -lt "$(grep -n '== eventos CUDA por kernel do S3' "$E/saida-a/janela-g16s.log" | head -1 | cut -d: -f1)" ] && grep -q "gpu(Sum) us:" "$E/saida-a/janela-g16s.log" && grep -q "binario g16s_separa_gpu sha256: $(sha256sum "$R/rust/moe-rt/target/release/deps/g16s_separa_gpu-fake" | cut -d' ' -f1)" "$E/saida-a/janela-g16s.log" && ok "janela falsa: o teste de separacao roda na etapa de seguranca, passa (1 passado, sem IGNORADO) e vem ANTES dos pedidos" || ko "janela falsa: separacao na janela valida"
  sep_scene() {  # $1 = pasta, $2 = texto esperado no log; demais = variaveis do binario falso de separacao: a separacao tem de falhar, a janela ficar SEM PROVA (rc 3), as medidas NAO rodar e a validade ficar INVALIDA com seguranca=FALHA
    local nome=$1 txt=$2; shift 2; janela_falsa "$nome" "$@"
    [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G16S separacao veredito: FALHA" "$JLOG" && grep -q "$txt" "$JLOG" && ! grep -q "== eventos CUDA por kernel do S3" "$JLOG" && [ ! -e "$E/saida-$nome/g16s.resumo.tsv" ] && grep -qx "estado=INVALIDA" "$E/saida-$nome/validade-g16s.txt" && grep -qx "veredito=SEM PROVA" "$E/saida-$nome/validade-g16s.txt" && grep -qx "seguranca=FALHA" "$E/saida-$nome/validade-g16s.txt" && ok "janela falsa ($nome): separacao falhou = SEM PROVA, rc 3, sem medidas, validade INVALIDA" || ko "janela falsa ($nome) rc=$(cat "$E/rc-$$.txt"): $(tail -n 8 "$JLOG" 2>/dev/null)"
  }
  sep_scene sepfalha "G16S separacao: teste rc=101" E2E_SEP_FALHA=1
  sep_scene seprcok "G16S separacao: teste rc=0" E2E_SEP_FALHA=1 E2E_SEP_RC0=1
  sep_scene seprcruim "G16S separacao: teste rc=101" E2E_SEP_RC=101
  sep_scene sepign "G16S separacao: teste rc=0" E2E_SEP_IGN=1
  sep_scene sepnolinha "o teste nao imprimiu as medidas" E2E_SEP_NOLINHA=1
  sep_scene septimeout "G16S separacao: teste rc=124" E2E_SEP_TIMEOUT=1 G16S_SEP_TIMEOUT=3
  janela_falsa septeto G16S_SEP_TIMEOUT=91
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "G16S_SEP_TIMEOUT invalido '91'" "$E/out-$$.txt" && [ ! -e "$E/saida-septeto/g16s.resumo.tsv" ] && ok "janela: G16S_SEP_TIMEOUT 91 (acima do teto de 90 s do CRITERIO) recusa" || ko "janela septeto 91 (rc=$(cat "$E/rc-$$.txt"))"
  for ruim in 301 0 091 abc 9x; do
    janela_falsa septetoruim G16S_SEP_TIMEOUT="$ruim"
    [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "G16S_SEP_TIMEOUT invalido '$ruim'" "$E/out-$$.txt" && [ ! -e "$E/saida-septetoruim/g16s.resumo.tsv" ] && ok "janela: G16S_SEP_TIMEOUT '$ruim' recusa" || ko "janela septeto '$ruim' (rc=$(cat "$E/rc-$$.txt"))"
    rm -rf "$E/saida-septetoruim"
  done
  janela_falsa septeto90 G16S_SEP_TIMEOUT=90
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "teto da etapa 90 s" "$JLOG" && grep -q "G16S separacao veredito: OK" "$JLOG" && ok "janela: G16S_SEP_TIMEOUT 90 (o teto) aceito" || ko "janela septeto 90 (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa seplista E2E_SEP_LISTA=0
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "lista 0 testes no binario g16s_separa_gpu (esperado exatamente 1)" "$E/saida-seplista/janela-g16s.log" && [ ! -e "$E/saida-seplista/g16s.resumo.tsv" ] && ok "janela: o filtro exato da separacao listando 0 testes recusa antes de qualquer etapa" || ko "janela seplista (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa slista E2E_SEG_LISTA=3
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "o binario encadeia_gpu lista 3 testes de GPU (esperado exatamente 4)" "$E/saida-slista/janela-g16s.log" && [ ! -e "$E/saida-slista/g16s.resumo.tsv" ] && ok "janela: o encadeia_gpu com 3 testes de GPU (esperados 4) recusa antes de qualquer etapa" || ko "janela slista (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa g E2E_PEDIDOS=33
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "nao tem os 34 pedidos" "$JLOG" && grep -q "G16S veredito: SEM PROVA" "$JLOG" && ok "janela falsa: so 33 de 34 pedidos = SEM PROVA" || ko "janela falsa g: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-g/validade-g16s.txt" && ok "validade: 33 pedidos = INVALIDA" || ko "validade g: $(cat "$E/saida-g/validade-g16s.txt" 2>/dev/null)"
  janela_falsa d G16S_TETO=70
  grep -q "teto 70 s" "$JLOG" && grep -q "G16S veredito" "$JLOG" && ok "janela falsa: teto menor e aceito" || ko "janela falsa d"
  printf "adulterado\n" >> "$E/dumps/d.bin"
  janela_falsa k
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "nao conferem com DUMP-AB.sha256" "$JLOG" && ok "janela: dump adulterado recusa (DUMP-AB.sha256)" || ko "janela dump adulterado (rc=$(cat "$E/rc-$$.txt"))"
  printf "dump\n" > "$E/dumps/d.bin"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-e"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g16s.sh" | cut -d' ' -f1; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G16S_ENV="$E/b.env" G16S_SAIDA="$S" "$PQ/janela-g16s.sh" janela > "$E/out-e.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-g16s.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa f
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-g16s: OK" || { echo "test-janela-g16s: $F falha(s)"; exit 1; }
