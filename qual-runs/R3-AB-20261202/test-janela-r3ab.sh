#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-r3ab.sh e do wrapper lanca-r3ab.sh (com ssh falso). Usa so arquivos novos numa pasta tja.XXXXXX dentro de <repositorio>/tmp (nunca em /tmp, que e RAM); no fim apaga so essa pasta, pelo nome literal do mktemp, a partir do pai.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PAI_T=$(cd "$AQUI/../.." && pwd)/tmp
mkdir -p "$PAI_T" || exit 2
T=$(mktemp -d -p "$PAI_T" tja.XXXXXX) || exit 2
TN=${T##*/}
export TMPDIR="$T"   # tudo que os subprocessos (autoteste do analisador, mktemp) criarem cai dentro de T, apagado no fim; nunca no /tmp (RAM)
limpa_T() { case "$TN" in tja.??????) if [ -d "$PAI_T/$TN" ]; then mata_orfaos; cd "$PAI_T" && find -- "$TN" -delete; fi ;; esac; }   # literal que o mktemp imprimiu (formato conferido), relativo ao pai; mata os filhos sinteticos VIVOS antes de apagar (um `sleep` vivo com o arquivo aberto seguraria o unlink de `find -delete`); find -delete, sem rm recursivo
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-r3ab.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-r3ab.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="at-$$-$RANDOM-$(date +%s%N)"; export ATEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "ATEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
}
mata_sintetico() {  # $1 = arquivo com um PID: so sinaliza um PID decimal positivo, vivo e cujo ambiente leva a marca DESTE teste (subprocesso sintetico); nunca um PID vazio, 0, nao decimal, desconhecido ou de outro processo
  local p; p=$(cat "$1" 2>/dev/null) || return 1
  [[ "$p" =~ ^[1-9][0-9]*$ ]] || return 1
  [ -d "/proc/$p" ] || return 1
  { tr '\0' '\n' < "/proc/$p/environ"; } 2>/dev/null | grep -qx "ATEST_MARK=$MARCA" || return 1
  kill -KILL "$p" 2>/dev/null
}
viva() { local st; st=$(cat "/proc/$1/stat" 2>/dev/null) || return 1; [ "$(printf '%s' "${st##*) }" | cut -c1)" != Z ]; }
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
printf '123, /x/r3_integra-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
blk "i6_lastro $T/sonda-com.txt"; [ $? = 0 ] && ok "I6 Lastro: processo apareceu" || ko "I6 lastro com"
blk "i6_lastro $T/sonda-sem.txt || exit 2"; [ $? = 2 ] && ok "I6 Lastro: processo ausente recusa" || ko "I6 lastro sem"
printf '123, /x/encadeia_gpu-abc\n' > "$T/sonda-seg.txt"
blk "i6_lastro $T/sonda-seg.txt encadeia_gpu"; [ $? = 0 ] && ok "I6 seguranca: processo encadeia_gpu apareceu" || ko "I6 seguranca com"
blk "i6_lastro $T/sonda-seg.txt || exit 2"; [ $? = 2 ] && ok "I6: o nome padrao e r3_integra (encadeia_gpu na lista nao vale)" || ko "I6 nome padrao"
blk "i6_lastro $T/sonda-sem.txt encadeia_gpu || exit 2"; [ $? = 2 ] && ok "I6 seguranca: processo ausente recusa" || ko "I6 seguranca sem"
vs() { printf '%s\n' "$1" > "$T/o.txt"; blk "veredito_seguranca $T/o.txt $2 $3 ${4:-21}"; cat "$T/saida.txt"; }
SOK=$'running 1 test\ntest a ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 21 filtered out; finished in 9.00s'
[ "$(vs "$SOK" 0 1)" = OK ] && ok "seguranca: 1 teste executado e passado, rc 0 = OK" || ko "seguranca ok"
[ "$(vs "$SOK" 101 1)" = FALHA ] && ok "seguranca: rc diferente de 0 = FALHA" || ko "seguranca rc"
[ "$(vs "${SOK/21 filtered out/0 filtered out}" 0 1)" = FALHA ] && ok "seguranca: filtered out diferente de 21 (filtro errado) = FALHA" || ko "seguranca filtrados"
[ "$(vs "$SOK" 0 2)" = FALHA ] && ok "seguranca: numero esperado diferente do executado = FALHA" || ko "seguranca n"
[ "$(vs $'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 21 filtered out' 0 0)" = FALHA ] && ok "seguranca: esperado 0 com zero testes executados = FALHA (zero testes nunca vale)" || ko "seguranca esperado 0"
[ "$(vs "$SOK" 0 x)" = FALHA ] && ok "seguranca: esperado nao numerico = FALHA" || ko "seguranca esperado x"
[ "$(vs $'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 21 filtered out' 0 1)" = FALHA ] && ok "seguranca: zero testes executados = FALHA" || ko "seguranca zero"
[ "$(vs $'running 1 test\ntest result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 21 filtered out' 0 1)" = FALHA ] && [ "$(vs $'running 2 tests\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 21 filtered out' 0 1)" = FALHA ] && ok "seguranca: teste ignorado = FALHA" || ko "seguranca ignorado"
[ "$(vs $'running 1 test\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 21 filtered out' 101 1)" = FALHA ] && ok "seguranca: teste que falhou = FALHA" || ko "seguranca falhou"
[ "$(vs "$SOK"$'\nIGNORADO: sem GPU' 0 1)" = FALHA ] && ok "seguranca: IGNORADO no texto (retorno silencioso) = FALHA" || ko "seguranca IGNORADO texto"
[ "$(vs "$SOK"$'\nVEREDITO: SEM PROVA (x)' 0 1)" = FALHA ] && ok "seguranca: SEM PROVA no texto = FALHA" || ko "seguranca sem prova texto"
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
# janela-r3ab.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-r3ab.sh" preflight 2>&1 | head -1 | grep -q "defina R3AB_ENV" ) && ok "janela-b recusa sem R3AB_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/b.env"
( env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/s1" R3AB_TETO=9999 "$AQUI/janela-r3ab.sh" preflight 2>&1 | grep -q "R3AB_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/s2" R3AB_TETO=1001 "$AQUI/janela-r3ab.sh" preflight 2>&1 | grep -q "R3AB_TETO invalido" ) && ok "teto 1001 (acima de 1000) recusa" || ko "teto 901"
( env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/s3" "$AQUI/janela-r3ab.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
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
    kill) timeout -k 3 100 bash "$T/h.sh" & pid=$!; espera_marca "$M"; sleep 1; kill -KILL -- -$pid 2>/dev/null; wait $pid 2>/dev/null; for k in $(seq 120); do sobrou "$M" || break; sleep 0.1; done ;;   # SO o KILL do grupo do roteiro: a etapa esta num grupo proprio (setsid) e o VIGIA dela (dentro do grupo) a encerra quando o roteiro morre; os sobreviventes sao conferidos ANTES de qualquer limpeza (limpa_marca so roda depois da conferencia)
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
cena "KILL direto no grupo do roteiro: o vigia da etapa encerra o teste e o descendente (sem limpeza previa do autoteste)" $((MB+2)) 300 "sleep $((MB+2)) & sleep $((MB+2))" kill "" 2>> "$T/err-cenas.txt"
cena "KILL direto no grupo do roteiro com descendente que IGNORA TERM: o vigia sobrevive ao proprio TERM (trap :) e escala para KILL (sobreviventes conferidos antes de qualquer limpeza)" $((MB+12)) 300 "( trap '' TERM; exec sleep $((MB+12)) ) & sleep $((MB+12))" kill "" 2>> "$T/err-cenas.txt"
# review 314: o vigia da etapa so sai com o grupo VAZIO. Um "pai" que nunca limpa (o roteiro morto entre o fim do comando e a limpeza) segura a etapa: o comando termina (rc 7) deixando um filho que IGNORA TERM; o vigia tem de preservar o rc, limpar o filho (TERM, 2 s, KILL) e so entao devolver; observado ANTES de qualquer limpeza de resgate do teste
VM=$((MB+13))
cat > "$T/vig-fake.sh" <<EOS
#!/usr/bin/env bash
( trap '' TERM; exec sleep $VM ) &
exit 7
EOS
cat > "$T/vig-h.sh" <<EOS
#!/usr/bin/env bash
source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
LASTRO_KILL_APOS=1
lanca_lastro 60 "$T/vig-fake.sh"
wait "\$LASTRO_PID"; echo "rc=\$?" > "$T/vig-rc.txt"
sleep 60
EOS
chmod +x "$T/vig-fake.sh" "$T/vig-h.sh"; rm -f "$T/vig-rc.txt"
bash "$T/vig-h.sh" & VIGH=$!
for k in $(seq 150); do [ -s "$T/vig-rc.txt" ] && break; sleep 0.1; done
sleep 0.3
if [ "$(cat "$T/vig-rc.txt" 2>/dev/null)" = "rc=7" ] && ! sobrou "$VM"; then ok "vigia da etapa: o comando termina (rc 7 preservado) deixando filho que ignora TERM; o vigia limpa o grupo (TERM, 2 s, KILL) antes de devolver, sem ajuda do pai"; else ko "vigia da etapa so sai com o grupo vazio: rc=$(cat "$T/vig-rc.txt" 2>/dev/null) sobrou=$(sobrou "$VM" && echo sim || echo nao)"; fi
kill -KILL "$VIGH" 2>/dev/null; wait "$VIGH" 2>/dev/null; limpa_marca "$VM"
# review 315: `limpa` that FAILS (the individual KILL is not delivered to a live member that ignores TERM) is an infrastructure error of the watchdog (rc 98, the remaining PIDs on its stderr), never the command's rc with a busy group. The failure is simulated by the test hook (LASTRO_R3AB_TESTE=1, LASTRO_VIGIA_KILL=false); observed BEFORE any rescue cleanup, synchronized by file (bounded wait, no fixed sleep). Branch 1: the command ends (rc 7) leaving the member.
VI=$((MB+14))
cat > "$T/vi-fake.sh" <<EOS
#!/usr/bin/env bash
( trap '' TERM; exec sleep $VI ) &
exit 7
EOS
cat > "$T/vi-h.sh" <<EOS
#!/usr/bin/env bash
source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
LASTRO_KILL_APOS=1 LASTRO_R3AB_TESTE=1 LASTRO_VIGIA_KILL=false lanca_lastro 60 "$T/vi-fake.sh"
wait "\$LASTRO_PID"; echo "rc=\$?" > "$T/vi-rc.txt"
sleep 60
EOS
chmod +x "$T/vi-fake.sh" "$T/vi-h.sh"; rm -f "$T/vi-rc.txt"
bash "$T/vi-h.sh" 2> "$T/vi-err.txt" & VIH=$!
for k in $(seq 300); do [ -s "$T/vi-rc.txt" ] && break; sleep 0.1; done
VIVO=$(pgrep -f "sleep $VI" | head -1)
if [ "$(cat "$T/vi-rc.txt" 2>/dev/null)" = "rc=98" ] && [ -n "$VIVO" ] && grep -q "VIGIA: erro de infraestrutura" "$T/vi-err.txt" && grep -E "pids:.*\b$VIVO\b" "$T/vi-err.txt" > /dev/null; then ok "vigia da etapa: a falha da limpeza (KILL nao entregue) e erro de infraestrutura (rc 98, nao o rc 7 do comando) com o pid que sobrou registrado"; else ko "vigia: falha da limpeza: rc=$(cat "$T/vi-rc.txt" 2>/dev/null) vivo=$VIVO err=$(cat "$T/vi-err.txt" 2>/dev/null | head -2)"; fi
kill -KILL "$VIH" 2>/dev/null; wait "$VIH" 2>/dev/null; limpa_marca "$VI"
# branch 2: the script dies while the command still runs; the stderr is the only trace left (the parent is gone)
VJ=$((MB+15))
cat > "$T/vj-fake.sh" <<EOS
#!/usr/bin/env bash
( trap '' TERM; exec sleep $VJ ) &
echo \$! > "$T/vj-filho"
sleep $VJ
EOS
cat > "$T/vj-h.sh" <<EOS
#!/usr/bin/env bash
source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
LASTRO_KILL_APOS=1 LASTRO_R3AB_TESTE=1 LASTRO_VIGIA_KILL=false lanca_lastro 60 "$T/vj-fake.sh"
for k in \$(seq 150); do [ -s "$T/vj-filho" ] && break; sleep 0.1; done
exit 0
EOS
chmod +x "$T/vj-fake.sh" "$T/vj-h.sh"; rm -f "$T/vj-filho"
bash "$T/vj-h.sh" 2> "$T/vj-err.txt"
for k in $(seq 300); do grep -q "VIGIA: erro de infraestrutura" "$T/vj-err.txt" 2>/dev/null && break; sleep 0.1; done
VJF=$(cat "$T/vj-filho" 2>/dev/null)
if [ -n "$VJF" ] && kill -0 "$VJF" 2>/dev/null && grep -E "pids:.*\b$VJF\b" "$T/vj-err.txt" > /dev/null; then ok "vigia da etapa (roteiro morto): a falha da limpeza tambem e erro de infraestrutura com o pid que sobrou registrado"; else ko "vigia (roteiro morto): falha da limpeza: filho=$VJF err=$(head -2 "$T/vj-err.txt" 2>/dev/null)"; fi
limpa_marca "$VJ"
# review 315: the test hook is honored ONLY with LASTRO_R3AB_TESTE=1: LASTRO_VIGIA_KILL=false alone is ignored (the real KILL is delivered, the command rc 7 is kept and the group is empty)
sed -e 's/LASTRO_R3AB_TESTE=1 //' -e 's#vi-rc.txt#vk-rc.txt#' "$T/vi-h.sh" > "$T/vk-h.sh"; chmod +x "$T/vk-h.sh"; rm -f "$T/vk-rc.txt"
bash "$T/vk-h.sh" 2> "$T/vk-err.txt" & VKH=$!
for k in $(seq 300); do [ -s "$T/vk-rc.txt" ] && break; sleep 0.1; done
if [ "$(cat "$T/vk-rc.txt" 2>/dev/null)" = "rc=7" ] && ! sobrou "$VI" && ! grep -q "erro de infraestrutura" "$T/vk-err.txt"; then ok "gancho de teste do vigia: LASTRO_VIGIA_KILL sem LASTRO_R3AB_TESTE=1 e ignorado (rc 7 do comando preservado, grupo vazio)"; else ko "gancho do vigia ativo sem LASTRO_R3AB_TESTE: rc=$(cat "$T/vk-rc.txt" 2>/dev/null) sobrou=$(sobrou "$VI" && echo sim || echo nao)"; fi
kill -KILL "$VKH" 2>/dev/null; wait "$VKH" 2>/dev/null; limpa_marca "$VI"
# review 315 (hook closed on both sides): the REAL roteiro refuses (rc 2, before any stage, nothing created) LASTRO_VIGIA_KILL without LASTRO_R3AB_TESTE=1 (orphan) and also with it (the hook is not valid in the real roteiro); the hook function itself is ignored when R3AB_ROTEIRO_REAL is set; the REAL launcher refuses either variable (rc 2, no ssh) outside --dry-run
for modo in "LASTRO_VIGIA_KILL=false:variavel orfa" "LASTRO_R3AB_TESTE=0 LASTRO_VIGIA_KILL=false:variavel orfa" "LASTRO_R3AB_TESTE=1 LASTRO_VIGIA_KILL=false:nao vale no roteiro real"; do
  vars=${modo%%:*}; msg=${modo#*:}; SO="$T/hook-$RANDOM-$$"
  env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$SO" $vars "$AQUI/janela-r3ab.sh" preflight > "$T/hk.txt" 2>&1; hkrc=$?
  if [ "$hkrc" = 2 ] && grep -q "RECUSADO: LASTRO_VIGIA_KILL" "$T/hk.txt" && grep -q "$msg" "$T/hk.txt" && [ ! -e "$SO" ]; then ok "janela real recusa rc 2 antes de qualquer etapa: $vars ($msg)"; else ko "janela real com $vars (rc=$hkrc, pasta criada? $([ -e "$SO" ] && echo sim || echo nao)): $(head -c 200 "$T/hk.txt")"; fi
done
sed -e 's/LASTRO_R3AB_TESTE=1 /R3AB_ROTEIRO_REAL=1 LASTRO_R3AB_TESTE=1 /' -e 's#vi-rc.txt#vr-rc.txt#' "$T/vi-h.sh" > "$T/vr-h.sh"; chmod +x "$T/vr-h.sh"; rm -f "$T/vr-rc.txt"
bash "$T/vr-h.sh" 2> "$T/vr-err.txt" & VRH=$!
for k in $(seq 300); do [ -s "$T/vr-rc.txt" ] && break; sleep 0.1; done
if [ "$(cat "$T/vr-rc.txt" 2>/dev/null)" = "rc=7" ] && ! sobrou "$VI" && ! grep -q "erro de infraestrutura" "$T/vr-err.txt"; then ok "gancho do vigia: com R3AB_ROTEIRO_REAL definida (roteiro real) o gancho e ignorado mesmo com LASTRO_R3AB_TESTE=1 (rc 7 preservado, grupo vazio)"; else ko "gancho do vigia valeu no roteiro real: rc=$(cat "$T/vr-rc.txt" 2>/dev/null) sobrou=$(sobrou "$VI" && echo sim || echo nao)"; fi
kill -KILL "$VRH" 2>/dev/null; wait "$VRH" 2>/dev/null; limpa_marca "$VI"
mkdir -p "$T/hkbin"; printf '#!/usr/bin/env bash\necho ssh-chamado >> "$LOG_FAKE"\nexit 99\n' > "$T/hkbin/ssh"; chmod +x "$T/hkbin/ssh"
for vars in "LASTRO_R3AB_TESTE=1" "LASTRO_VIGIA_KILL=false" "LASTRO_R3AB_TESTE=0"; do
  : > "$T/ssh-hk.log"
  env $vars R3AB_LOCAL_ENV="$T/nao-existe.env" PATH="$T/hkbin:$PATH" LOG_FAKE="$T/ssh-hk.log" "$AQUI/lanca-r3ab.sh" --so-preflight > "$T/hk2.txt" 2>&1; hk2=$?
  if [ "$hk2" = 2 ] && grep -q "RECUSADO: LASTRO_R3AB_TESTE e LASTRO_VIGIA_KILL" "$T/hk2.txt" && [ ! -s "$T/ssh-hk.log" ]; then ok "lancador real recusa rc 2, sem ssh, com $vars no ambiente"; else ko "lancador real com $vars (rc=$hk2, ssh chamado? $([ -s "$T/ssh-hk.log" ] && echo sim || echo nao)): $(head -c 200 "$T/hk2.txt")"; fi
done
# review 316: the hook variables exported ONLY by the local env file (loaded after the first guard): rc 2 with ZERO calls to the fake ssh; --dry-run keeps its exception
for ev in "LASTRO_R3AB_TESTE=1" "LASTRO_VIGIA_KILL=false"; do
  printf 'export R3AB_SSH_ALVO=alvo-ficticio\nexport R3AB_RAIZ_REMOTA=a\nexport R3AB_ENV_REMOTO=a/b.env\nexport R3AB_ENVELOPE_REMOTO=janela-gpu-strata.sh\nexport %s\n' "$ev" > "$T/hk-local.env"
  : > "$T/ssh-hk.log"
  env R3AB_LOCAL_ENV="$T/hk-local.env" PATH="$T/hkbin:$PATH" LOG_FAKE="$T/ssh-hk.log" "$AQUI/lanca-r3ab.sh" --so-preflight > "$T/hk4.txt" 2>&1; hk4=$?
  if [ "$hk4" = 2 ] && grep -q "o arquivo local de ambiente definiu LASTRO_R3AB_TESTE ou LASTRO_VIGIA_KILL" "$T/hk4.txt" && [ ! -s "$T/ssh-hk.log" ]; then ok "lancador real: gancho exportado so pelo env local ($ev) = rc 2 com 0 chamadas ao ssh"; else ko "lancador gancho no env local $ev (rc=$hk4, ssh chamado? $([ -s "$T/ssh-hk.log" ] && echo sim || echo nao)): $(head -c 200 "$T/hk4.txt")"; fi
done
: > "$T/ssh-hk.log"
env R3AB_LOCAL_ENV="$T/hk-local.env" PATH="$T/hkbin:$PATH" LOG_FAKE="$T/ssh-hk.log" "$AQUI/lanca-r3ab.sh" --dry-run > "$T/hk5.txt" 2>&1
grep -q "o arquivo local de ambiente definiu LASTRO_R3AB_TESTE" "$T/hk5.txt" && ko "--dry-run recusado pela guarda do env local" || ok "lancador: a guarda do env local tambem nao vale em --dry-run"
env LASTRO_VIGIA_KILL=false R3AB_LOCAL_ENV="$T/nao-existe.env" "$AQUI/lanca-r3ab.sh" --dry-run > "$T/hk3.txt" 2>&1
grep -q "RECUSADO: LASTRO_R3AB_TESTE e LASTRO_VIGIA_KILL" "$T/hk3.txt" && ko "--dry-run do lancador recusado pelo gancho (a recusa vale fora do --dry-run)" || ok "lancador: a recusa do gancho nao vale em --dry-run (segue para as demais conferencias)"
grep -q '^R3AB_ROTEIRO_REAL=1 ' "$AQUI/janela-r3ab.sh" && ! sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-r3ab.sh" | grep -q '^R3AB_ROTEIRO_REAL=' && ok "janela: o roteiro real marca R3AB_ROTEIRO_REAL fora do bloco de funcoes (o test-janela carrega so as funcoes)" || ko "janela: o roteiro real nao marca R3AB_ROTEIRO_REAL (ou a marca esta dentro do bloco de funcoes)"
# review 316: an enumeration ERROR (pgrep rc >= 2) is NOT an empty group (rc 1 with no output). A fake pgrep answers `-g` with rc 2 (the other uses pass through to the real one); with a live member that ignores TERM, BOTH authorities refuse to confirm the end: the watchdog exits rc 98 with the diagnostic, and espera_lastro returns 1 keeping the group id. The legitimate empty (fake rc 1) and the normal end keep the original rc.
REALPGREP=$(command -v pgrep)
mkdir -p "$T/pg2" "$T/pg1"
printf '#!/usr/bin/env bash\nif [ "$1" = -g ]; then exit 2; fi\nexec %s "$@"\n' "$REALPGREP" > "$T/pg2/pgrep"
printf '#!/usr/bin/env bash\nif [ "$1" = -g ]; then exit 1; fi\nexec %s "$@"\n' "$REALPGREP" > "$T/pg1/pgrep"
chmod +x "$T/pg2/pgrep" "$T/pg1/pgrep"
VP=$((MB+16))
cat > "$T/vp-fake.sh" <<EOS
#!/usr/bin/env bash
( trap '' TERM; exec sleep $VP ) &
echo \$! > "$T/vp-filho"
exit 0
EOS
cat > "$T/vp-h.sh" <<EOS
#!/usr/bin/env bash
source "$T/limpa.sh"; registra() { echo "\$*" >> "$T/vp-reg.txt"; }; recusa() { exit 2; }; source "$T/funcs.sh"
export PATH="$T/pg2:\$PATH"
LASTRO_KILL_APOS=1 lanca_lastro 60 "$T/vp-fake.sh"
wait "\$LASTRO_PID"; echo "rc=\$?" > "$T/vp-rc.txt"
sleep 60
EOS
chmod +x "$T/vp-fake.sh" "$T/vp-h.sh"; rm -f "$T/vp-rc.txt" "$T/vp-filho" "$T/vp-reg.txt"
bash "$T/vp-h.sh" 2> "$T/vp-err.txt" & VPH=$!
for k in $(seq 300); do [ -s "$T/vp-rc.txt" ] && break; sleep 0.1; done
VPF=$(cat "$T/vp-filho" 2>/dev/null)
if [ "$(cat "$T/vp-rc.txt" 2>/dev/null)" = "rc=98" ] && [ -n "$VPF" ] && kill -0 "$VPF" 2>/dev/null && grep -q "ENUMERACAO-FALHOU-pgrep-rc2" "$T/vp-err.txt"; then ok "vigia da etapa: erro de enumeracao (pgrep rc 2) com filho vivo NAO e grupo vazio: rc 98 com o diagnostico, o rc do comando (0) nao e devolvido"; else ko "vigia com pgrep rc 2: rc=$(cat "$T/vp-rc.txt" 2>/dev/null) filho=$VPF err=$(head -c 200 "$T/vp-err.txt")"; fi
kill -KILL "$VPH" 2>/dev/null; wait "$VPH" 2>/dev/null; kill -KILL "$VPF" 2>/dev/null; limpa_marca "$VP"
# parent authority: espera_lastro with a hand-made group (leader gone, a member that ignores TERM) and pgrep rc 2: refuses (rc 1), keeps the group id, registers the failure
rm -f "$T/vq-filho"
blk 'registra() { echo "REG: $*"; }; PATH="'"$T"'/pg2:$PATH"; ESPERA_TERM=1; LASTRO_ARVORE=; setsid bash -c "( trap \"\" TERM; exec sleep '"$((MB+17))"' ) & echo \$! > '"$T"'/vq-filho; exit 0" & LASTRO_PID=$!; LASTRO_PGID=$!; for i in $(seq 200); do [ -s '"$T"'/vq-filho ] && break; sleep 0.05; done; espera_lastro; echo "rc=$? pgid=$LASTRO_PGID"'
VQF=$(cat "$T/vq-filho" 2>/dev/null)
if grep -q "^rc=1 pgid=[1-9]" "$T/saida.txt" && grep -q "nao consegui enumerar o grupo" "$T/saida.txt" && [ -n "$VQF" ] && kill -0 "$VQF" 2>/dev/null; then ok "espera_lastro: erro de enumeracao (pgrep rc 2) com membro vivo recusa confirmar o termino (rc 1), registra a falha e conserva o id do grupo"; else ko "espera_lastro com pgrep rc 2: $(tr '\n' '|' < "$T/saida.txt" | head -c 300) filho=$VQF"; fi
kill -KILL "$VQF" 2>/dev/null; limpa_marca "$((MB+17))"
# legitimate empty group (pgrep rc 1, no output) and a normal end keep the original rc
blk 'registra() { echo "REG: $*"; }; PATH="'"$T"'/pg1:$PATH"; ESPERA_TERM=1; LASTRO_ARVORE=; lanca_lastro 30 bash -c "exit 7"; espera_lastro; echo "rc=$? lastro_rc=$LASTRO_RC"'
if grep -q "^rc=0 lastro_rc=7" "$T/saida.txt"; then ok "grupo vazio legitimo (pgrep rc 1 sem saida) e fim normal: o rc original do comando (7) e preservado e o termino confirmado"; else ko "grupo vazio legitimo: $(cat "$T/saida.txt" | head -c 300)"; fi
cena "teto externo (timeout do envelope): nada sobrevive" $((MB+3)) 300 "sleep $((MB+3)) & sleep $((MB+3))" teto "" 2>> "$T/err-cenas.txt"
cena "HUP no roteiro: nada sobrevive" $((MB+4)) 300 "sleep $((MB+4)) & sleep $((MB+4))" hup "" 2>> "$T/err-cenas.txt"
cena "timeout normal da etapa: rc 124 e nada sobrevive" $((MB+5)) 2 "sleep $((MB+5)) & sleep $((MB+5))" nada 124 2>> "$T/err-cenas.txt"
cena "conclusao com rc 0" $((MB+6)) 300 "exit 0" nada 0 2>> "$T/err-cenas.txt"
cena "descendente que sobra depois do fim do teste e morto" $((MB+7)) 300 "sleep $((MB+7)) & sleep 1.2; exit 0" nada 0 2>> "$T/err-cenas.txt"
# a descendente que abre a PROPRIA sessao sai do grupo da etapa: so a arvore de pids a alcanca (o grupo sozinho nao basta)
cena "descendente em sessao propria (fora do grupo da etapa) que sobra e morto pela arvore" $((MB+8)) 300 "setsid sleep $((MB+8)) & sleep 1.2; exit 0" nada 0 2>> "$T/err-cenas.txt"
# --- stage deadline (review 299/300): remaining <= 0 never starts the binary (timeout 0 would disable the ceiling); remaining 1 s kills with rc 124; the clock is read ONCE per decision ---
mk fake-deadline.sh 'touch "$DEADLINE_MARK"; sleep 5; exit 0'
deadline_case() {  # $1 = clock readings (space separated list, the last one repeats), $2 = DEADLINE_GLOBAL, $3 = action: etapa300 | lanca ; prints rc/deadline, clock reads and whether the binary started
  mkdir -p "$T/clk"; rm -f "$T/clk/n" "$T/deadline-mark"
  (
    export DEADLINE_MARK="$T/deadline-mark" CLK="$T/clk" LEIT="$1"
    source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
    now() { local n v; n=$(cat "$CLK/n" 2>/dev/null || echo 0); echo $((n+1)) > "$CLK/n"; set -- $LEIT; if [ "$((n+1))" -le "$#" ]; then eval "v=\${$((n+1))}"; else eval "v=\${$#}"; fi; echo "$v"; }
    UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"; LASTRO_KILL_APOS=1; SONDA_PID=; LASTRO_PID=; LASTRO_ARVORE=; LASTRO_RC=; ESPERA_TERM=1; MODO_TESTE=full; STRIDE=8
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
# safe environment: empty HOME and PATH without cargo (if the refusal is MISSING, compila has no cargo to run: it never compiles nor runs the real round)
mkdir -p "$T/home-prazo"
for t in 0 -1 abc 1.5 007x; do
  ( env -i PATH=/usr/bin:/bin HOME="$T/home-prazo" R3AB_ENV="$T/b.env" R3AB_TETO_COMPILA="$t" "$AQUI/compila-r3ab.sh" 2>&1 | grep -q "R3AB_TETO_COMPILA invalido" ) && ok "deadline: R3AB_TETO_COMPILA='$t' refused (timeout 0 would disable the ceiling)" || ko "deadline compila ceiling '$t'"
done
# the script: each of the 2 launches uses STAGE and treats the refusal as a SEM PROVA stage (no new measurements)
[ "$(grep -c 'lanca_lastro_teste STAGE ' "$AQUI/janela-r3ab.sh")" = 2 ] && [ "$(grep -c 'the binary was not started"' "$AQUI/janela-r3ab.sh")" = 2 ] && ! grep -q 'lanca_lastro_teste "\$(restante)"' "$AQUI/janela-r3ab.sh" && ok "deadline: the 2 launches use the STAGE helper and log SEM PROVA when the binary does not start" || ko "deadline: launches"
[ "$(grep -c 'RC=3; VEREDITO_FINAL="SEM PROVA"' "$AQUI/janela-r3ab.sh")" -ge 5 ] && ok "deadline: each refusal leaves RC=3 and a SEM PROVA verdict" || ko "deadline: refusal rc"
for t in 0 -1 abc 10000; do
  ( env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/kill-$t" LASTRO_KILL_APOS="$t" "$AQUI/janela-r3ab.sh" preflight 2>&1 | grep -q "RECUSADO: LASTRO_KILL_APOS invalid '$t'" ) && ok "deadline: LASTRO_KILL_APOS='$t' refused in the common configuration, citing the variable and the value" || ko "deadline kill config '$t'"
done
# --- pasta de dumps personalizada chega ao teste do Lastro; override herdado sai ---
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} GEMV=${LASTRO_GEMV-removido} GEMVE=${LASTRO_GEMV_EXPERT-removido} GRADE=${LASTRO_EXPERTS_GRADE-removido} RAS=${LASTRO_RASCUNHO-removido} CAC=${LASTRO_CACHE-removido} CACF=${LASTRO_CACHE_FIOS-removido} ENC=${LASTRO_ENCADEIA-removido} PSEG=${LASTRO_PERFIL_SEG-removido} PEVT=${LASTRO_EVENT_PROFILE-removido} PSTR=${LASTRO_EVENT_PROFILE_STRIDE-removido} S3F=${LASTRO_S3_FUSE-removido} ATC=${LASTRO_ATTN_CHAIN-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"; echo "S=${LASTRO_R3_SAIDA-ausente} G4ES=${LASTRO_G4E_SAIDA-removido} G6S=${LASTRO_G6_SAIDA-removido} ARGS=$*" > "$ENVF.2"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 LASTRO_G4E_SAIDA=/herdada LASTRO_GEMV=v2a LASTRO_GEMV_EXPERT=v2a LASTRO_EXPERTS_GRADE=grade LASTRO_RASCUNHO=fixo LASTRO_CACHE=paralelo LASTRO_CACHE_FIOS=5 LASTRO_ENCADEIA=on LASTRO_PERFIL_SEG=on LASTRO_EVENT_PROFILE=on LASTRO_EVENT_PROFILE_STRIDE=3 LASTRO_S3_FUSE=on LASTRO_ATTN_CHAIN=on LASTRO_G6_SAIDA=/herdada6 LASTRO_R3_SAIDA=/herdada9 HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_r3_integra "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido GEMV=removido GEMVE=removido GRADE=removido RAS=removido CAC=removido CACF=removido ENC=removido PSEG=removido PEVT=removido PSTR=removido S3F=removido ATC=removido ARG=gpu_r3_integra BASE=3145728" ] && ok "teste recebe a pasta de dumps conferida; G1_DUMP_P2, CTX, LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_CACHE, LASTRO_CACHE_FIOS, LASTRO_ENCADEIA, LASTRO_PERFIL_SEG e LASTRO_EVENT_PROFILE herdados removidos; LASTRO_EVENT_PROFILE_STRIDE herdada some, e LASTRO_S3_FUSE e LASTRO_ATTN_CHAIN herdadas tambem saem (o teste fixa as chaves por pedido)" || ko "ambiente do teste: $(cat "$T/env-visto.txt" 2>/dev/null)"
[ "$(cat "$T/env-visto.txt.2" 2>/dev/null)" = "S=$T/pref G4ES=removido G6S=removido ARGS=gpu_r3_integra --exact --ignored --nocapture --test-threads=1" ] && ok "teste recebe LASTRO_R3_SAIDA, --exact e --ignored; saidas herdadas removidas" || ko "saida/argumentos do teste: $(cat "$T/env-visto.txt.2" 2>/dev/null)"
(
  export ENVF="$T/env-til.txt"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" "~gpu_r3" "$T/pref-til"; espera_lastro
)
[ "$(sed -n 's/.* ARGS=//p' "$T/env-til.txt.2" 2>/dev/null)" = "gpu_r3 --ignored --nocapture --test-threads=1" ] && ok "filtro ~texto de lanca_lastro_teste: substring positiva, sem --exact" || ko "argumentos do filtro til: $(cat "$T/env-til.txt.2" 2>/dev/null)"
mkdir -p "$T/fcargo"; printf '#!/bin/sh\ncat "$FAKE_SAIDA"; exit ${FAKE_RC:-0}\n' > "$T/fcargo/cargo"; chmod +x "$T/fcargo/cargo"
sed -n '/^exige() {/,/^}/p' "$AQUI/compila-r3ab.sh" > "$T/exige.sh"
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
# analisador (sem GPU): autoteste
[ "$(python3 -I -c 'import tempfile; print(tempfile.gettempdir())')" = "$T" ] && ok "TMPDIR do teste aponta para a pasta tja (nada vai para o /tmp do sistema)" || ko "TMPDIR do teste nao aponta para $T"
python3 -I "$AQUI/analisa-r3ab.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-r3ab.py autoteste" || ko "analisa-b autoteste: $(cat "$T/an.txt")"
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
  valida-escrita-falha) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; SEG_FINAL=OK; VALIDADE=/dev/full; exit 0 ;;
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
validade() {  # $1 = cena, $2 = rc esperado, $3 = MOCKFALHA, $4 = estado esperado em validade-r3ab.txt
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" SD="$T/sd-$1" rc; mkdir -p "$SD"; : > "$LOGF"; : > "$OUTF"
  printf 'request\n' > "$SD/r3ab.requests.tsv"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T SAIDAF=$SD MOCKFALHA=$3 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  [ "$rc" = "$2" ] && grep -qx "estado=$4" "$SD/validade-r3ab.txt" && grep -q "^requests_sha256=" "$SD/validade-r3ab.txt" && ok "validade final ($1): rc=$rc, estado=$4" || ko "validade ($1): rc=$rc $(cat "$SD/validade-r3ab.txt" 2>/dev/null)"
}
validade valida-ok 0 0 VALIDA
# falha de ESCRITA da validade (disco cheio) = erro de infraestrutura (rc != 0), mesmo com tudo VALIDO e rc anterior 0
SDF="$T/sd-escrita"; mkdir -p "$SDF"; LOGW="$T/log-escrita.txt"; : > "$LOGW"; : > "$T/out-escrita.txt"
CENA=valida-escrita-falha LOGF="$LOGW" OUTF="$T/out-escrita.txt" T2="$T" SAIDAF="$SDF" MOCKFALHA=0 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rcw=$?
[ "$rcw" = 4 ] && grep -q "nao consegui gravar a validade completa" "$LOGW" && ok "validade: falha de escrita (/dev/full) = FALHA DE INFRAESTRUTURA, rc 4 (nao rc 0)" || ko "validade /dev/full: rc=$rcw $(cat "$LOGW")"
# a releitura da validade so ocorre para ARQUIVO REGULAR: `tail -n 1` em dispositivo infinito (/dev/zero, /dev/full) acumula a linha na memoria sem fim (estouro de 35 GB do r3ab10)
grep -q '&& \[ -f "\${VALIDADE:-\$SAIDA/validade-r3ab.txt}" \] && \[ "\$(tail -n 1 ' "$AQUI/janela-r3ab.sh" && ok "validade: releitura so de arquivo regular (guarda -f antes do tail)" || ko "validade: falta a guarda -f antes do tail -n 1"
validade valida-cleanup 4 1 INVALIDA
validade valida-sem-veredito 0 0 INVALIDA
validade valida-sem-seguranca 0 0 INVALIDA
validade valida-seguranca-falha 0 0 INVALIDA
grep -qx "seguranca=OK" "$T/sd-valida-ok/validade-r3ab.txt" && grep -qx "seguranca=ausente" "$T/sd-valida-sem-seguranca/validade-r3ab.txt" && grep -qx "seguranca=FALHA" "$T/sd-valida-seguranca-falha/validade-r3ab.txt" && ok "validade: o campo seguranca registra OK, ausente e FALHA" || ko "validade: campo seguranca"
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-r3ab.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-r3ab.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-r3ab.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-r3ab.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/pf-exist" "$AQUI/janela-r3ab.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/jn-exist" "$AQUI/janela-r3ab.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-r3ab.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-r3ab.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && grep -q "o log ja existe" "$T/o2.txt" && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/jn-novo" "$AQUI/janela-r3ab.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-r3ab.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-r3ab.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-r3ab.log" 2>/dev/null)"
# review 315: the window writes the run id it received (R3AB_EXECUCAO) in its validity (`execucao=ausente` without one); an invalid id is refused (rc 2) before anything is created
EXID=20261128-190000-0123456789abcdef
mkdir -p "$T/jn-id/bruto"; : > "$T/jn-id/.preflight-ok"; mkdir -p "$T/jn-sem-id/bruto"; : > "$T/jn-sem-id/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/jn-id" R3AB_EXECUCAO="$EXID" "$AQUI/janela-r3ab.sh" janela > /dev/null 2>&1
env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/jn-sem-id" "$AQUI/janela-r3ab.sh" janela > /dev/null 2>&1
env -i PATH="$PATH" HOME="$HOME" R3AB_ENV="$T/b.env" R3AB_SAIDA="$T/jn-id-ruim" R3AB_EXECUCAO="lixo" "$AQUI/janela-r3ab.sh" preflight > "$T/o4.txt" 2>&1; r4=$?
if grep -qx "execucao=$EXID" "$T/jn-id/validade-r3ab.txt" && grep -qx "execucao=ausente" "$T/jn-sem-id/validade-r3ab.txt" && [ "$r4" = 2 ] && grep -q "R3AB_EXECUCAO invalido" "$T/o4.txt" && [ ! -e "$T/jn-id-ruim" ]; then ok "janela: a validade leva o id da execucao recebido (execucao=ausente sem ele); id invalido recusa rc 2 antes de criar nada"; else ko "janela id da execucao: $(grep execucao "$T/jn-id/validade-r3ab.txt" "$T/jn-sem-id/validade-r3ab.txt" 2>&1 | head -2) rc=$r4"; fi
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-r3ab.sh" 2>&1 | head -1 | grep -q "defina R3AB_ENV" ) && ok "compila-b recusa sem R3AB_ENV" || ko "compila sem env"
# --- tabelas_ok: r3ab.requests.tsv com o cabecalho exato e EXATAMENTE N linhas de dados, pedidos 1..N em ordem, 8 colunas ---
mk_req() {  # $1 = prefixo, $2 = pedidos
  printf 'request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls\n' > "$1.requests.tsv"
  local i; for i in $(seq "$2"); do printf '%s\tp2\tA\t0\t64\t10.0\t0123456789abcdef\t0\n' "$i" >> "$1.requests.tsv"; done
}
mk_req "$T/rq34" 34; blk "tabelas_ok $T/rq34 34"; [ $? = 0 ] && ok "tabelas_ok: 34 pedidos esperados e presentes" || ko "tabelas_ok 34"
blk "tabelas_ok $T/rq34 33 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: numero de pedidos diferente do esperado recusa" || ko "tabelas_ok n"
mk_req "$T/rq33" 33; blk "tabelas_ok $T/rq33 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: 33 de 34 pedidos recusa" || ko "tabelas_ok 33"
mk_req "$T/rq35" 35; blk "tabelas_ok $T/rq35 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: 35 pedidos recusa" || ko "tabelas_ok 35"
blk "tabelas_ok $T/nao-existe 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela ausente recusa" || ko "tabelas_ok ausente"
mk_req "$T/rqv" 34; : > "$T/rqv.requests.tsv"; blk "tabelas_ok $T/rqv 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela vazia recusa" || ko "tabelas_ok vazia"
mk_req "$T/rqh" 34; sed -i '1s/.*/request\tcase\tarm/' "$T/rqh.requests.tsv"; blk "tabelas_ok $T/rqh 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: cabecalho diferente recusa" || ko "tabelas_ok cabecalho"
mk_req "$T/rqc" 34; sed -i '10s/\t0$//' "$T/rqc.requests.tsv"; blk "tabelas_ok $T/rqc 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: linha com 7 colunas recusa" || ko "tabelas_ok colunas"
mk_req "$T/rqo" 34; sed -i '10s/^9\t/99\t/' "$T/rqo.requests.tsv"; blk "tabelas_ok $T/rqo 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido fora de ordem recusa" || ko "tabelas_ok ordem"
mk_req "$T/rq0" 34; sed -i '2s/^1\t/0\t/' "$T/rq0.requests.tsv"; blk "tabelas_ok $T/rq0 34 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido 0 recusa" || ko "tabelas_ok pedido 0"
# --- wrapper com ssh falso: confere os comandos e que nenhum UUID aparece ---
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; exit 0'
printf 'export R3AB_SSH_ALVO=alvo-ficticio\nexport R3AB_RAIZ_REMOTA=a\nexport R3AB_ENV_REMOTO=a/b.env\nexport R3AB_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
TAR_FAKE="$T/pacote.tar" LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" R3AB_LOCAL_ENV="$T/local.env" "$AQUI/lanca-r3ab.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 1060 -- env R3AB_ENV=" "$T/ssh.log" && grep -q "janela-r3ab.sh preflight" "$T/ssh.log" && grep -q "compila-r3ab.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-r3ab --dry-run monta preflight e envelope com teto 1060, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
grep -q -- "tar -C .* -xmf -" "$T/ssh.log" && ok "lanca: a extracao remota preserva a data dos arquivos (-xmf)" || ko "lanca: extracao remota sem -xmf"
printf 'export R3AB_SSH_ALVO=a\nexport R3AB_RAIZ_REMOTA=/abs\nexport R3AB_ENV_REMOTO=a/b.env\nexport R3AB_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
R3AB_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-r3ab.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-r3ab recusa caminho remoto absoluto" || ko "lanca caminho"
R3AB_LOCAL_ENV="$T/local.env" "$AQUI/lanca-r3ab.sh" --nao-existe 2>&1 | grep -q "uso:" && ok "lanca-r3ab recusa opcao desconhecida" || ko "lanca opcao"
# pacote do lanca: cobre CADA entrada do CONGELADO (e leva o proprio manifesto), sem sobra
PASTA10=$(basename "$AQUI")
{ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA10/CONGELADO.sha256"; } | sort -u > "$T/manifesto.txt"
if [ -s "$T/pacote.tar" ]; then tar -tf "$T/pacote.tar" | grep -v '/$' | sort -u > "$T/membros.txt"; else : > "$T/membros.txt"; fi
comm -23 "$T/manifesto.txt" "$T/membros.txt" > "$T/faltam.txt"; comm -13 "$T/manifesto.txt" "$T/membros.txt" > "$T/sobram.txt"
[ -s "$T/manifesto.txt" ] && [ ! -s "$T/faltam.txt" ] && ok "pacote do lanca cobre TODAS as entradas do CONGELADO: $(wc -l < "$T/manifesto.txt") arquivos" || ko "pacote nao cobre o CONGELADO: $(head -3 "$T/faltam.txt" | tr '\n' ' ')"
[ ! -s "$T/sobram.txt" ] && ok "pacote do lanca nao leva nada fora do CONGELADO" || ko "pacote leva fora do CONGELADO: $(head -3 "$T/sobram.txt" | tr '\n' ' ')"
# estrutura (textos congelados do roteiro e dos scripts)
grep -qF 'TETO=${R3AB_TETO-1000}' "$AQUI/janela-r3ab.sh" && grep -q 'NPED=34' "$AQUI/janela-r3ab.sh" && grep -q 'npedidos=$NPED' "$AQUI/janela-r3ab.sh" && ok "janela-r3ab: teto padrao 1000 s e roteiro de 34 pedidos" || ko "janela-r3ab: teto ou npedidos"
grep -qF -- '--dry-run --teto $ENVELOPE_TETO --' "$AQUI/lanca-r3ab.sh" && grep -q '^JANELA_ARG=janela; ENVELOPE_TETO=1060;' "$AQUI/lanca-r3ab.sh" && ok "lanca-r3ab: o envelope recebe --teto 1060" || ko "lanca-r3ab: teto do envelope"
grep -q 'COMPROVANTE=$(gera_comprovante_preflight "$GROOT" "$GGUF_SHA"' "$AQUI/janela-r3ab.sh" && grep -q '3) recusa "o GGUF mudou durante a leitura do sha256' "$AQUI/janela-r3ab.sh" && ok "preflight: o sha do GGUF e conferido por confere_gguf_sha (identidade antes e depois da leitura)" || ko "janela-r3ab: preflight sem confere_gguf_sha"
l1=$(grep -n '^registra "ocupacao: 0 processo' "$AQUI/janela-r3ab.sh" | cut -d: -f1); l2=$(grep -n '^gguf_igual "$GROOT" "$ID_GGUF" || recusa' "$AQUI/janela-r3ab.sh" | cut -d: -f1); l3=$(grep -n '^estagio_seguranca$' "$AQUI/janela-r3ab.sh" | cut -d: -f1)
[ -n "$l1" ] && [ -n "$l2" ] && [ -n "$l3" ] && [ "$l1" -lt "$l2" ] && [ "$l2" -lt "$l3" ] && ok "janela-r3ab: a identidade do GGUF e conferida de novo depois da GPU livre e antes do primeiro teste de GPU" || ko "janela-r3ab: recheck da identidade do GGUF fora de ordem ($l1 $l2 $l3)"
grep -q '^N_SEG=1; TETO_SEG=300 ' "$AQUI/janela-r3ab.sh" && grep -q '^FILTRO_SEG=gpu_encadeia_r3_x_on_bit_a_bit; N_FILT_SEG=21 ' "$AQUI/janela-r3ab.sh" && ok "janela-r3ab: etapa de seguranca com 1 teste (filtro exato gpu_encadeia_r3_x_on_bit_a_bit, 21 filtrados) e teto de 300 s" || ko "janela-r3ab: N_SEG/FILTRO_SEG/TETO_SEG"
for k in LASTRO_ENCADEIA LASTRO_PERFIL_SEG LASTRO_EVENT_PROFILE LASTRO_S3_FUSE LASTRO_ATTN_CHAIN LASTRO_R3_SAIDA; do grep -q -- "-u $k " "$AQUI/janela-r3ab.sh" && ok "janela-r3ab: $k herdada sai do ambiente do teste" || ko "janela-r3ab nao remove $k do ambiente"; done
grep -qF 'python3 -I "$AQUI/analisa-r3ab.py" --envelope-rc "$rc" --run-id "$EXEC_ID" "$DEST" > "$DEST/analise.txt" 2>&1; arc=$?' "$AQUI/lanca-r3ab.sh" && grep -qxF 'exit $arc' "$AQUI/lanca-r3ab.sh" && ok "lanca-r3ab: roda o analisador depois da janela e sai com o rc do analisador" || ko "lanca-r3ab: analisador"
grep -q 'echo "requests_sha256=' "$AQUI/janela-r3ab.sh" && grep -q 'echo "origin_criterio_sha256=${ORIG_CRIT:-ausente}"; echo "origin_analisador_sha256=${ORIG_ANALYZER:-ausente}"' "$AQUI/janela-r3ab.sh" && ok "janela-r3ab: a validade leva requests_sha256 e a prova de origem do criterio e do analisador" || ko "janela-r3ab: validade"
grep -q '^  \[ "\$n" = 1 \] || { echo "FALHA: esperado exatamente um binario \$alvo-<hash>, achei \$n"; exit 3; }$' "$AQUI/compila-r3ab.sh" && grep -q 'LASTRO_EXIGE_TILEIRAS=1' "$AQUI/compila-r3ab.sh" && grep -q '^for alvo in r3_integra encadeia_gpu; do$' "$AQUI/compila-r3ab.sh" && ! grep -q 'r3ab_count_kernel' "$AQUI/compila-r3ab.sh" && grep -q 'cargo test --release --no-run --test r3_integra --test encadeia_gpu' "$AQUI/compila-r3ab.sh" && ok "compila-r3ab: exige o tileiras e um unico binario por alvo (r3_integra e encadeia_gpu, sem o cubin do kernel de contagem)" || ko "compila-r3ab: estrutura"
grep -qxF 'exige "testes do despacho" 7 7 "" --lib gemv_despacho' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes do rascunho (chave, contagem, copias)" 7 7 "" --lib rascunho_fixo::tests' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes da copia paralela (chave, fios, faixas, pool)" 10 10 "" --lib cache_copia' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes do encadeia (chave, pre-requisitos, esperas, Pendencia)" 22 22 "" --lib encadeia::tests' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes puros do encadeia_gpu" 22 10 "" --test encadeia_gpu' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes da chave LASTRO_ATTN_CHAIN, contadores de finitude e guardas de fonte da atencao encadeada" 10 10 "" --lib attn_chain::tests' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes do perfil por segmento (chave, contadores, guardas de fonte)" 10 10 "" --lib perfil_seg::tests' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes dos eventos por kernel (chave, amostragem, contadores, fila, guardas de fonte)" 30 30 "" --lib event_profile::tests' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes da chave LASTRO_S3_FUSE e guardas de fonte do caminho fundido" 7 7 "" --lib s3_fuse::tests' "$AQUI/compila-r3ab.sh" && grep -qxF 'exige "testes puros do r3_integra (roteiro, bracos, hash, e os do g4e incluidos por mod; 3 de GPU ignorados)" 16 13 "" --test r3_integra' "$AQUI/compila-r3ab.sh" && ok "compila-r3ab: as etapas (despacho 7, rascunho 7, agrupamento 13, moe_gpu 5, cache_copia 10, encadeia 22, perfil_seg 10, event_profile 30, encadeia_gpu 10 de 22, s3_fuse 7, r3_integra 13 de 16, attn_chain 10) exigem a contagem exata" || ko "compila-r3ab: etapas"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 r3_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/r3_integra-aaaa"; chmod +x "$T/deps1/r3_integra-aaaa"; : > "$T/deps1/r3_integra-aaaa.d"; : > "$T/deps1/r3_integra-aaaa.rmeta"; chmod +x "$T/deps1/r3_integra-aaaa.d" "$T/deps1/r3_integra-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1 r3_integra"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/r3_integra-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/r3_integra-aaaa" "$T/deps2/r3_integra-aaaa"; cp "$T/deps1/r3_integra-aaaa" "$T/deps2/r3_integra-cccc"; chmod +x "$T/deps2"/r3_integra-*
blk "acha_binario $T/deps2 r3_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/r3_integra-nx"; blk "acha_binario $T/deps0 r3_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
# --- revisao 311: pacote com rust/moe-monitor (dependencia local do Cargo), grupo exclusivo por etapa, comprovante do preflight com a identidade do GGUF, pretest ---
grep -q ' rust/moe-monitor/Cargo.toml$' "$AQUI/CONGELADO.sha256" && grep -q ' rust/moe-monitor/src/lib.rs$' "$AQUI/CONGELADO.sha256" && ! grep -q ' rust/moe-monitor/moe-monitor$' "$AQUI/CONGELADO.sha256" && ok "CONGELADO leva o manifesto e as fontes de rust/moe-monitor (e nao o binario solto)" || ko "CONGELADO sem rust/moe-monitor (manifesto e fontes) ou com o binario solto"
mkdir -p "$T/vazio" "$T/vazio2"
if [ -s "$T/pacote.tar" ]; then
  tar -xf "$T/pacote.tar" -C "$T/vazio"; tar -xf "$T/pacote.tar" -C "$T/vazio2" --exclude=rust/moe-monitor
  ( cd "$T/vazio/rust/moe-rt" && PATH="$HOME/.cargo/bin:$PATH" CARGO_TARGET_DIR="$T/cargo-meta" cargo metadata --offline --locked --filter-platform "$(rustc -vV | sed -n "s/^host: //p")" --format-version 1 > "$T/meta.json" 2> "$T/meta.err" ); rm_meta=$?
  [ "$rm_meta" = 0 ] && grep -q '"name":"moe-monitor"' "$T/meta.json" && ok "arvore remota VAZIA + o pacote: cargo metadata resolve moe-monitor (sem GPU)" || ko "cargo metadata na arvore so com o pacote (rc=$rm_meta): $(tail -n 3 "$T/meta.err" 2>/dev/null)"
  ( cd "$T/vazio2/rust/moe-rt" && PATH="$HOME/.cargo/bin:$PATH" cargo metadata --offline --locked --filter-platform "$(rustc -vV | sed -n "s/^host: //p")" --format-version 1 > /dev/null 2>&1 ) && ko "sem rust/moe-monitor o cargo metadata ainda resolve (a dependencia nao e exigida?)" || ok "sem rust/moe-monitor no pacote o cargo metadata falha (a dependencia e real)"
  printf '// alterado\n' >> "$T/vazio/rust/moe-monitor/src/lib.rs"
  ( cd "$T/vazio" && sha256sum -c --quiet "qual-runs/$(basename "$AQUI")/CONGELADO.sha256" ) > /dev/null 2>&1 && ko "alterar um arquivo transportado de rust/moe-monitor passou na conferencia do manifesto" || ok "alterar um arquivo transportado de rust/moe-monitor falha na conferencia do manifesto"
else
  ko "sem pacote para o teste de rust/moe-monitor"
fi
# grupo de processos exclusivo por etapa: o filho que cria e sai antes da primeira amostra e encerrado; o teimoso leva KILL; o rc do lider vale
GR="$T/grp"; mkdir -p "$GR"
blk 'ESPERA_TERM=1; lanca_lastro 30 bash -c "sleep 60 & echo \$! > '"$GR"'/filho; echo \$\$ \$(ps -o pgid= -p \$\$ | tr -d \" \") > '"$GR"'/lider; exit 7"; espera_lastro; echo "rc=$? lastro_rc=$LASTRO_RC pgid_script=$(ps -o pgid= -p $$ | tr -d " ")"'
GRL=$(cat "$GR/lider" 2>/dev/null); GRF=$(cat "$GR/filho" 2>/dev/null)
if [ -n "$GRF" ] && ! kill -0 "$GRF" 2>/dev/null && grep -q "rc=0 lastro_rc=7" "$T/saida.txt" && [ -n "${GRL#* }" ] && ! grep -q "pgid_script=${GRL#* }\$" "$T/saida.txt"; then ok "etapa em grupo exclusivo (o pgid do lider e outro que o do roteiro): o filho que cria e sai e encerrado e o rc do lider vale"; else ko "grupo da etapa (filho $GRF vivo? $(kill -0 "${GRF:-0}" 2>&1 | head -1); lider $GRL): $(cat "$T/saida.txt")"; fi
mata_sintetico "$GR/filho"
rm -f "$GR/filho2"
blk 'ESPERA_TERM=1; lanca_lastro 30 bash -c "( trap \"\" TERM; sleep 60 ) & echo \$! > '"$GR"'/filho2; exit 0"; espera_lastro; echo "rc=$?"'
GRF2=$(cat "$GR/filho2" 2>/dev/null)
if [ -n "$GRF2" ] && ! kill -0 "$GRF2" 2>/dev/null && grep -q "^rc=0" "$T/saida.txt"; then ok "etapa em grupo exclusivo: o filho que ignora TERM leva KILL e o termino do grupo e confirmado"; else ko "filho teimoso do grupo: $(cat "$T/saida.txt")"; fi
mata_sintetico "$GR/filho2"
# the member is observed ALIVE (file sync, no fixed sleep) before espera_lastro runs. review 314 (closure r3ab14): the stage watchdog now cleans the group by itself, so the stubborn-child test above no longer proves that espera_lastro/mata_grupo kill and confirm. Same check WITHOUT the watchdog: a group made by hand (leader exits at once, a TERM-ignoring member stays) and espera_lastro must kill it (KILL) and return 0
rm -f "$GR/filho3"
blk 'ESPERA_TERM=1; LASTRO_ARVORE=; setsid bash -c "( trap \"\" TERM; sleep 60 ) & echo \$! > '"$GR"'/filho3; exit 0" & LASTRO_PID=$!; LASTRO_PGID=$!; for i in $(seq 200); do [ -s $GR/filho3 ] && break; sleep 0.05; done; kill -0 "$(cat $GR/filho3)" 2>/dev/null || { echo "SEM-FILHO-VIVO"; exit 3; }; espera_lastro; echo "rc=$?"'
GRF3=$(cat "$GR/filho3" 2>/dev/null)
if [ -n "$GRF3" ] && ! kill -0 "$GRF3" 2>/dev/null && grep -q "^rc=0" "$T/saida.txt"; then ok "espera_lastro sem vigia: o membro do grupo que ignora TERM leva KILL e o termino e confirmado (rc 0)"; else ko "espera_lastro sem vigia, membro teimoso do grupo (filho $GRF3): $(cat "$T/saida.txt")"; fi
mata_sintetico "$GR/filho3"
blk 'mata_grupo 99999999 && echo vazio-ok; own=$(ps -o pgid= -p $$ | tr -d " "); mata_grupo "$own" || echo recusa-proprio'
[ "$(sed -n 1p "$T/saida.txt")" = vazio-ok ] && [ "$(sed -n 2p "$T/saida.txt")" = recusa-proprio ] && ok "mata_grupo: grupo inexistente = ok; o grupo do proprio roteiro nunca e morto (recusa)" || ko "mata_grupo: $(cat "$T/saida.txt")"
# comprovante do preflight (marcador_texto): formato, identidade do GGUF (caminho canonico, tamanho, data) e recusa de arquivo inexistente
GG="$T/gg"; mkdir -p "$GG"; printf 'modelo\n' > "$GG/m.gguf"; ln -s "$GG/m.gguf" "$GG/link.gguf"; printf 'outro!\n' > "$GG/n.gguf"
mt() { blk "marcador_texto c s i e $1 $2"; cat "$T/saida.txt"; }
M1=$(mt "$GG/m.gguf" sha); M2=$(mt "$GG/link.gguf" sha)
[ "$(printf '%s\n' "$M1" | sed -n '1p;2p;3p;4p;5p;8p' | tr '\n' ' ')" = "R3AB-PREFLIGHT v1 criterio_sha256=c script_sha256=s bin_integra_sha256=i bin_encadeia_sha256=e FIM-PREFLIGHT " ] && printf '%s\n' "$M1" | grep -Eqx 'gguf_identity_sha256=[0-9a-f]{64}' && printf '%s\n' "$M1" | grep -qx "gguf_sha256=sha" && ! printf '%s' "$M1" | grep -qF "$GG" && ok "marcador_texto: cabecalho, hashes, hash da identidade do GGUF, sha e marca final; NENHUM caminho em claro" || ko "marcador_texto: $M1"
[ "$M1" = "$M2" ] && ok "marcador_texto: o link simbolico e o arquivo dao o MESMO marcador (caminho canonico)" || ko "marcador_texto: o link difere do arquivo"
[ "$(mt "$GG/n.gguf" sha)" != "$M1" ] && ok "marcador_texto: outro arquivo (caminho, tamanho) = outro marcador" || ko "marcador_texto: outro arquivo igual"
cp "$GG/m.gguf" "$GG/m2.gguf"; touch -d '2020-01-01 00:00:00' "$GG/m2.gguf"; M3=$(mt "$GG/m2.gguf" sha); touch -d '2021-01-01 00:00:00' "$GG/m2.gguf"; M4=$(mt "$GG/m2.gguf" sha)
[ "$M3" != "$M4" ] && ok "marcador_texto: so a data de modificacao mudou = outro marcador" || ko "marcador_texto: a data nao entra no marcador"
M5=$(mt "$GG/m2.gguf" sha); sleep 0.05; chmod 640 "$GG/m2.gguf"; M6=$(mt "$GG/m2.gguf" sha)
[ "$M5" != "$M6" ] && ok "marcador_texto: so o ctime mudou (mtime igual) = outro marcador" || ko "marcador_texto: o ctime nao entra no marcador"
# substituicao no MESMO caminho, mesmo tamanho e MESMO mtime (restauracao/sincronizacao): o inode e o ctime mudam
cp "$GG/m.gguf" "$GG/rep.gguf"; touch -d '2020-06-01 00:00:00' "$GG/rep.gguf"; M7=$(mt "$GG/rep.gguf" sha)
printf 'MODELO\n' > "$GG/rep.novo"; touch -r "$GG/rep.gguf" "$GG/rep.novo"; mv "$GG/rep.novo" "$GG/rep.gguf"; M8=$(mt "$GG/rep.gguf" sha)
[ "$(stat -c '%s %.9Y' "$GG/rep.gguf")" = "7 $(date -d '2020-06-01 00:00:00' +%s).000000000" ] && [ "$M7" != "$M8" ] && ok "marcador_texto: arquivo trocado no mesmo caminho com mesmo tamanho e mtime preservado = outro marcador (inode e ctime)" || ko "marcador_texto: troca com mtime preservado nao detectada"
# confere_gguf_sha: o sha lido, com a identidade igual antes e depois da leitura
REALSHA=$(command -v sha256sum); SHAM=$("$REALSHA" "$GG/m.gguf" | cut -d' ' -f1)
mkdir -p "$T/shabin"; printf '#!/bin/sh\n[ -z "${STUB_MUDA:-}" ] || chmod 640 "$STUB_MUDA"\nexec %s "$@"\n' "$REALSHA" > "$T/shabin/sha256sum"; chmod +x "$T/shabin/sha256sum"
cgs() { blk "PATH='$T/shabin':\$PATH; ${2:-}confere_gguf_sha '$GG/m.gguf' $1"; echo "rc=$?" >> "$T/saida.txt"; cat "$T/saida.txt"; }
chmod 644 "$GG/m.gguf"
R0=$(cgs "$SHAM"); IDM=$(blk "gguf_id_sha '$GG/m.gguf'"; cat "$T/saida.txt"); [ "$R0" = "$SHAM $IDM"$'\n'"rc=0" ] && ok "confere_gguf_sha: sha certo e identidade estavel = rc 0 e o PAR (sha, hash da identidade verificada)" || ko "confere_gguf_sha rc 0: $R0 (identidade esperada $IDM)"
R2=$(cgs "$(printf '%064d' 1)"); [ "$R2" = "rc=2" ] && ok "confere_gguf_sha: sha diferente = rc 2" || ko "confere_gguf_sha rc 2: $R2"
R3=$(STUB_MUDA="$GG/m.gguf" cgs "$SHAM"); [ "$R3" = "rc=3" ] && ok "confere_gguf_sha: identidade trocada DURANTE o hash (mesmo com o sha certo) = rc 3" || ko "confere_gguf_sha rc 3: $R3"
chmod 644 "$GG/m.gguf"
blk "confere_gguf_sha '$GG/nao-existe.gguf' $SHAM"; [ $? = 1 ] && ok "confere_gguf_sha: arquivo inexistente = rc 1" || ko "confere_gguf_sha inexistente"
# gera_comprovante_preflight: o comprovante leva o par VERIFICADO; troca do arquivo entre a volta de confere_gguf_sha e a geracao = rc 4 e nenhum comprovante, mesmo que a nova identidade fique estavel (revisao 313, P2-3)
printf 'ggufB' > "$GG/b.gguf"; SHAB=$("$REALSHA" "$GG/b.gguf" | cut -d' ' -f1)
GCP="gera_comprovante_preflight '$GG/b.gguf' $SHAB c s i e; echo rc=\$?"
RP0=$(blk "$GCP"; cat "$T/saida.txt"); IDB=$(blk "gguf_id_sha '$GG/b.gguf'"; cat "$T/saida.txt")
printf '%s\n' "$RP0" | grep -qx "gguf_identity_sha256=$IDB" && printf '%s\n' "$RP0" | grep -qx "gguf_sha256=$SHAB" && printf '%s\n' "$RP0" | tail -n 1 | grep -qx "rc=0" && ok "gera_comprovante_preflight: arquivo estavel = comprovante com o par verificado, rc 0" || ko "gera_comprovante_preflight rc 0: $RP0"
SWAP='eval "$(declare -f confere_gguf_sha | sed "1s/confere_gguf_sha/confere_gguf_sha_real/")"; confere_gguf_sha() { confere_gguf_sha_real "$@"; local r=$?; cp "$1" "$1.novo"; printf x >> "$1.novo"; mv "$1.novo" "$1"; return $r; }; '
RP4=$(blk "$SWAP$GCP"; cat "$T/saida.txt"); [ "$RP4" = "rc=4" ] && ok "gera_comprovante_preflight: troca do arquivo na fronteira (nova identidade estavel depois) = rc 4 e NENHUM comprovante" || ko "gera_comprovante_preflight troca na fronteira: $RP4"
grep -q 'par=$(confere_gguf_sha "$1" "$2")' "$AQUI/janela-r3ab.sh" && grep -q 'm=$(marcador_texto "$3" "$4" "$5" "$6" "$1" "$h" "$id") || return 1' "$AQUI/janela-r3ab.sh" && grep -q 'gguf_igual "$1" "$id" || return 4' "$AQUI/janela-r3ab.sh" && grep -q 'COMPROVANTE=$(gera_comprovante_preflight "$GROOT" "$GGUF_SHA"' "$AQUI/janela-r3ab.sh" && ok "preflight: o comprovante vem de gera_comprovante_preflight (par verificado, sem consulta nova)" || ko "preflight: estrutura do par verificado ausente"
# nenhum kill com PID vazio, 0, nao decimal, negativo, varios, desconhecido ou de um processo SEM a marca do teste (captura dos argumentos do kill)
KC="$T/kill-cap.txt"; : > "$KC"; env -u ATEST_MARK sleep 25 & SEM_MARCA=$!
(
  kill() { echo "$*" >> "$KC"; }
  for v in "" 0 abc -1 "1 2" 99999999 "$SEM_MARCA" "007x" " "; do printf '%s\n' "$v" > "$GR/pid-x"; mata_sintetico "$GR/pid-x"; done
  mata_sintetico "$GR/arquivo-inexistente"
)
kill -TERM "$SEM_MARCA" 2>/dev/null; wait "$SEM_MARCA" 2>/dev/null
[ ! -s "$KC" ] && ok "mata_sintetico: PID vazio, 0, nao decimal, negativo, varios, desconhecido, sem marca e arquivo ausente nunca chegam ao kill" || ko "mata_sintetico sinalizou: $(cat "$KC")"
# o vigia da etapa e o teto do sondador (revisao 312): o sondador sai quando o roteiro morre e sai pelo proprio teto
cat > "$T/nvbin-nv.sh" <<'EOS'
#!/usr/bin/env bash
echo "1234, r3_integra"
EOS
mkdir -p "$T/nvbin"; cp "$T/nvbin-nv.sh" "$T/nvbin/nvidia-smi"; chmod +x "$T/nvbin/nvidia-smi"
cat > "$T/sonda-t.sh" <<EOS
#!/usr/bin/env bash
source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
export PATH="$T/nvbin:\$PATH"; UUID=x; TETO_MAX=1000
lanca_sonda "$T/sonda-t.out"; echo \$SONDA_PID > "$T/sonda-t.pid"
sleep 40
EOS
chmod +x "$T/sonda-t.sh"
rm -f "$T/sonda-t.pid"; bash "$T/sonda-t.sh" & ROTS=$!
for k in $(seq 50); do [ -s "$T/sonda-t.pid" ] && break; sleep 0.1; done
SP=$(cat "$T/sonda-t.pid" 2>/dev/null)
if [[ "$SP" =~ ^[1-9][0-9]*$ ]] && viva "$SP"; then
  sleep 1.5; kill -KILL "$ROTS" 2>/dev/null; wait "$ROTS" 2>/dev/null
  for k in $(seq 80); do viva "$SP" || break; sleep 0.1; done
  viva "$SP" && ko "o sondador sobreviveu a morte do roteiro" || ok "sondador: sai sozinho (no maximo em segundos) quando o roteiro morre por KILL"
else ko "sondador de teste nao subiu ($SP)"; fi
mata_orfaos
rm -f "$T/sonda-t.pid"; SONDA_TETO=3 bash "$T/sonda-t.sh" & ROTS=$!
for k in $(seq 50); do [ -s "$T/sonda-t.pid" ] && break; sleep 0.1; done
SP=$(cat "$T/sonda-t.pid" 2>/dev/null)
if [[ "$SP" =~ ^[1-9][0-9]*$ ]] && viva "$SP"; then
  for k in $(seq 100); do viva "$SP" || break; sleep 0.1; done
  if viva "$SP"; then ko "o sondador passou do seu teto de 3 s com o roteiro vivo"; elif viva "$ROTS"; then ok "sondador: sai pelo PROPRIO teto (3 s) mesmo com o roteiro vivo"; else ko "o roteiro de teste morreu antes"; fi
else ko "sondador de teste (teto) nao subiu ($SP)"; fi
kill -KILL "$ROTS" 2>/dev/null; wait "$ROTS" 2>/dev/null; mata_orfaos
# review 314: a consulta do nvidia-smi fica no grupo do sondador com `timeout --foreground -k 2` limitado ao saldo do teto: uma consulta TRAVADA que ignora TERM morre (KILL) logo apos o teto do sondador ou a morte do roteiro
QM=$((MB+14)); mkdir -p "$T/nvbin-trava"
cat > "$T/nvbin-trava/nvidia-smi" <<EOS
#!/usr/bin/env bash
exec python3 -I -c "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(1000)  # $QM"
EOS
chmod +x "$T/nvbin-trava/nvidia-smi"
cat > "$T/sonda-trava.sh" <<EOS
#!/usr/bin/env bash
source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
export PATH="$T/nvbin-trava:\$PATH"; UUID=x; TETO_MAX=1000
lanca_sonda "$T/sonda-trava.out"; echo \$SONDA_PID > "$T/sonda-trava.pid"
sleep 60
EOS
chmod +x "$T/sonda-trava.sh"
consulta_viva() { pgrep -f "time.sleep(1000)  # $QM" > /dev/null 2>&1; }
# (a) o teto do sondador (3 s) com o roteiro vivo: sondador e consulta terminam logo depois (TERM ignorado: KILL 2 s depois)
rm -f "$T/sonda-trava.pid"; SONDA_TETO=3 bash "$T/sonda-trava.sh" & ROTT=$!
for k in $(seq 50); do [ -s "$T/sonda-trava.pid" ] && break; sleep 0.1; done
SPT=$(cat "$T/sonda-trava.pid" 2>/dev/null)
sleep 9
if [[ "$SPT" =~ ^[1-9][0-9]*$ ]] && ! viva "$SPT" && ! consulta_viva && viva "$ROTT"; then ok "sondador com consulta travada que ignora TERM: depois do teto (3 s) o sondador e a consulta terminaram (KILL), com o roteiro ainda vivo"; else ko "sondador com consulta travada (teto): sondador vivo=$(viva "$SPT" && echo sim || echo nao) consulta viva=$(consulta_viva && echo sim || echo nao)"; fi
kill -KILL "$ROTT" 2>/dev/null; wait "$ROTT" 2>/dev/null; mata_orfaos; for pq in $(pgrep -f "time.sleep(1000)  # $QM"); do kill -KILL "$pq" 2>/dev/null; done
# (b) a morte do roteiro: a consulta em andamento (ate 10 s + 2 s de KILL) termina e o sondador sai
rm -f "$T/sonda-trava.pid"; bash "$T/sonda-trava.sh" & ROTT=$!
for k in $(seq 50); do [ -s "$T/sonda-trava.pid" ] && break; sleep 0.1; done
SPT=$(cat "$T/sonda-trava.pid" 2>/dev/null)
sleep 1.5; kill -KILL "$ROTT" 2>/dev/null; wait "$ROTT" 2>/dev/null
for k in $(seq 160); do viva "$SPT" || consulta_viva || break; sleep 0.1; done
sleep 0.5
if [[ "$SPT" =~ ^[1-9][0-9]*$ ]] && ! viva "$SPT" && ! consulta_viva; then ok "sondador com consulta travada que ignora TERM: depois da morte do roteiro o sondador e a consulta terminaram dentro da folga"; else ko "sondador com consulta travada (roteiro morto): sondador vivo=$(viva "$SPT" && echo sim || echo nao) consulta viva=$(consulta_viva && echo sim || echo nao)"; fi
mata_orfaos; for pq in $(pgrep -f "time.sleep(1000)  # $QM"); do kill -KILL "$pq" 2>/dev/null; done
blk 'marcador_texto c s i e /nao/existe/x.gguf sha || echo recusa'; [ "$(cat "$T/saida.txt")" = recusa ] && ok "marcador_texto: GGUF inexistente = recusa" || ko "marcador_texto inexistente"
# pretest_ok: a tabela do pretest
PT="$T/pt"; mkdir -p "$PT"
pt_tab() {  # $1 = nome, demais = as 3 linhas de dados (ou menos)
  local n=$1; shift
  printf 'request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls\n' > "$PT/$n.requests.tsv"; local l; for l in "$@"; do printf '%b\n' "$l" >> "$PT/$n.requests.tsv"; done
}
PR='1\tp2\tref\t1\t8\t10.0\taaaa\t0'; PB='2\tp2\tB\t1\t8\t9.7\taaaa\t720'
pt_ok() { blk 'NPED_PRETEST=2; PASSOS_PRETEST=8; CAMADAS_POR_PASSO=40; pretest_ok '"$PT/$1"; }
pt_tab bom "$PR" "$PB"; pt_ok bom; [ $? = 0 ] && ok "pretest_ok: 1 ref + 1 B do p2, 8 passos, 720 passos MoE residentes (multiplo de 40, ao menos 320) e o mesmo hash = valido" || ko "pretest_ok bom: $(cat "$T/saida.txt")"
pt_tab piso "$PR" "2\tp2\tB\t1\t8\t9.7\taaaa\t320"; pt_ok piso; [ $? = 0 ] && ok "pretest_ok: r3_calls igual ao piso (320) = valido" || ko "pretest_ok piso: $(cat "$T/saida.txt")"
pt_tab grande "$PR" "2\tp2\tB\t1\t8\t9.7\taaaa\t100000000000000000"; pt_ok grande; [ $? = 0 ] && ok "pretest_ok: r3_calls inteiro grande multiplo de 40 (100000000000000000) = valido (resto exato, sem ponto flutuante)" || ko "pretest_ok grande: $(cat "$T/saida.txt")"
bad=0
for v in "1\tp2\tref\t1\t8\t10.0\taaaa\t1|$PB" "1\tp4\tref\t1\t8\t10.0\taaaa\t0|$PB" "1\tp2\tA\t1\t8\t10.0\taaaa\t0|$PB" "1\tp2\tref\t1\t7\t10.0\taaaa\t0|$PB" "$PR|2\tp2\tB\t1\t8\t9.7\tbbbb\t720" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t719" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t280" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\tx" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t720abc" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t1e3" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t720.0" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t100000000000000001" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t0320" "$PR|2\tp2\tB\t1\t8\t9.7\taaaa\t-320" "1\tp2\tref\t1\t8.0\t10.0\taaaa\t0|$PB" "$PR|2\tp2\tB\t1\t08\t9.7\taaaa\t720" "$PR|2\tp2\tB\t1\t8e0\t9.7\taaaa\t720" "1.0\tp2\tref\t1\t8\t10.0\taaaa\t0|$PB" "1\tp2\tref\t1\t8\t10.0\taaaa\t0.0|$PB" "$PR|2\tp2\tA\t1\t8\t9.7\taaaa\t320" "$PR|2\tp4\tB\t1\t8\t9.7\taaaa\t320" "$PR|2\tp2\tB\t1\t7\t9.7\taaaa\t320" "$PR" "$PR|$PB|3\tp2\tB\t1\t8\t9.7\taaaa\t320"; do
  IFS='|' read -r -a linhas <<< "$v"; pt_tab ruim "${linhas[@]}"; pt_ok ruim; [ $? = 0 ] && { bad=1; echo "pretest_ok aceitou: $v"; }
done
[ $bad = 0 ] && ok "pretest_ok recusa: ref com passos MoE, outro prompt, braco trocado, passos errados, hash diferente, 719 (nao multiplo) e 280 (abaixo de 320) passos MoE, B com x / 720abc / 1e3 / 720.0 / 100000000000000001 (resto 1, inteiro grande) / 0320 / -320, passos 8.0 (ref) / 08 / 8e0 (B), pedido 1.0, ref com 0.0, linhas a menos e a mais" || ko "pretest_ok aceitou tabela ruim"
# lanca --pretest --dry-run: envelope de 660 s, janela de 600 s e o modo pretest
: > "$T/ssh2.log"
TAR_FAKE="$T/pacote2.tar" LOG_FAKE="$T/ssh2.log" PATH="$T/bin:$PATH" R3AB_LOCAL_ENV="$T/local.env" "$AQUI/lanca-r3ab.sh" --pretest --dry-run > "$T/lanca2.out" 2>&1; rcp=$?
if [ $rcp = 0 ] && grep -q -- "--dry-run --teto 660 -- env R3AB_ENV=" "$T/ssh2.log" && grep -q " R3AB_TETO=600 " "$T/ssh2.log" && grep -q "janela-r3ab.sh pretest" "$T/ssh2.log" && ! grep -q "janela-r3ab.sh janela" "$T/ssh2.log"; then ok "lanca-r3ab --pretest --dry-run: envelope de 660 s, R3AB_TETO=600 e o modo pretest (nao o da janela)"; else ko "lanca pretest dry-run (rc=$rcp)"; cat "$T/lanca2.out" "$T/ssh2.log" 2>/dev/null | head; fi
# --- lanca-r3ab.sh com ssh falso que devolve um resultado preparado: seguranca falhou = rc 4 sem analisador e sem DECISAO; B divergente = SEM PROVA rc 3; pretest com comprovante completo/truncado/sem tabela ---
mk bin/ssh3 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *R3AB_EXECUCAO=*) echo "$*" | sed -n "s/.*R3AB_EXECUCAO=\([^ ]*\).*/\1/p" | head -1 > "$LOG_FAKE.id";; esac; case "$*" in *"tar -cf -"*) d=$(mktemp -d); cp -a "$REMOTO_FAKE/." "$d"; for f in "$d"/validade*; do [ -f "$f" ] && sed -i "s/@EXEC@/$(cat "$LOG_FAKE.id" 2>/dev/null)/" "$f"; done; tar -C "$d" -cf - .; find "$d" -delete ;; *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; case "$*" in *"--teto"*) exit "${RC_ENVELOPE:-0}";; esac; exit 0'
mkdir -p "$T/bin3"; cp "$T/bin/ssh3" "$T/bin3/ssh"; chmod +x "$T/bin3/ssh"
CRIT_SHA=$(sha256sum "$AQUI/CRITERIO.md" | cut -d' ' -f1); AN_SHA=$(sha256sum "$AQUI/analisa-r3ab.py" | cut -d' ' -f1)
hdr_tab() { printf 'request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls\n'; }
mk_remoto() {  # $1 = pasta, $2 = cabecalho da validade, $3 = nome do arquivo de validade, $4.. = linhas do corpo; a tabela e a do pretest (1 ref + 1 B) ou so o cabecalho
  local d=$1 h=$2 vn=$3; shift 3; mkdir -p "$d"
  printf 'R3AB-PREFLIGHT v1\ncriterio_sha256=%s\nbin_integra_sha256=%s\nbin_encadeia_sha256=%s\nFIM-PREFLIGHT\n' "$CRIT_SHA" "$(printf '%064d' 5)" "$(printf '%064d' 6)" > "$d/.preflight-ok"
  printf 'log\n' > "$d/janela-r3ab.log"; printf 'log\n' > "$d/pretest-r3ab.log"
  { printf '%s\n' "$h"; for l in "$@"; do printf '%s\n' "$l"; done; } > "$d/$vn"
}
lanca3() {  # $1 = pasta remota preparada, $2 = rc do envelope, demais = opcoes do lanca; saida em $T/l3.out; apaga o resultado criado (nome impresso pelo proprio lanca)
  local rem=$1 rce=$2; shift 2; : > "$T/ssh3.log"
  TAR_FAKE="$T/pacote3.tar" LOG_FAKE="$T/ssh3.log" REMOTO_FAKE="$rem" RC_ENVELOPE="$rce" PATH="$T/bin3:$PATH" R3AB_LOCAL_ENV="$T/local.env" "$AQUI/lanca-r3ab.sh" "$@" > "$T/l3.out" 2>&1; L3RC=$?
  local dest; dest=$(sed -n 's/^resultado em: //p' "$T/l3.out"); L3DEST=$dest
  sleep 1.1   # o carimbo do lanca tem resolucao de 1 s
}
limpa_dest() { [ -n "$L3DEST" ] && [ -d "$L3DEST" ] && case "${L3DEST##*/}" in resultado-????????-??????|resultado-pretest-????????-??????) find "$L3DEST" -delete;; esac; }
S1="$T/rem-seg"; mk_remoto "$S1" "R3AB-VALIDADE v1" validade-r3ab.txt "estado=INVALIDA" "rc=3" "veredito=SEM PROVA" "seguranca=FALHA" "FIM-VALIDADE"
lanca3 "$S1" 3
if [ "$L3RC" = 4 ] && grep -q "STOPS THE UNIT (report to exec)" "$T/l3.out" && ! grep -q "DECISAO" "$T/l3.out" && [ ! -e "$L3DEST/analise.txt" ]; then ok "lanca: etapa de seguranca falhou = rc 4, 'STOPS THE UNIT', sem chamar o analisador e sem linha DECISAO"; else ko "lanca seguranca falhou (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
limpa_dest
S2="$T/rem-b"; mk_remoto "$S2" "R3AB-VALIDADE v1" validade-r3ab.txt "estado=INVALIDA" "rc=3" "veredito=REPROVA" "seguranca=OK" "bin_integra_sha256=$(printf '%064d' 5)" "bin_encadeia_sha256=$(printf '%064d' 6)" "origin_criterio_sha256=$CRIT_SHA" "origin_analisador_sha256=$AN_SHA" "execucao=@EXEC@" "FIM-VALIDADE"; hdr_tab > "$S2/r3ab.requests.tsv"
printf 'R3AB-PREFLIGHT v1\ncriterio_sha256=%s\nbin_integra_sha256=%064d\nbin_encadeia_sha256=%064d\nFIM-PREFLIGHT\n' "$CRIT_SHA" 5 6 > "$S2/.preflight-ok"   # review 315: a MISSING voucher now stops the unit before anything else, so this scene (a window that is INVALIDA/REPROVA) carries a voucher
lanca3 "$S2" 3
if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" "$L3DEST/analise.txt" && ! grep -q "STOPS THE UNIT" "$T/l3.out"; then ok "lanca: seguranca OK e janela INVALIDA/REPROVA (B diferente do ref e afins) = DECISAO SEM PROVA rc 3 (a unidade nao 'para')"; else ko "lanca B divergente (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
limpa_dest
# review 313: com o analisador rodado, o rc do lancador e o do analisador (timeout 124 ou rc 4 do envelope com seguranca OK = SEM PROVA rc 3); o rc original fica no texto e no lanca-rc.txt
for rce in 124 4; do
  lanca3 "$S2" $rce
  if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && grep -q "analyzer rc=3 window rc=$rce" "$T/l3.out" && grep -qx "analyzer rc=3 window rc=$rce" "$L3DEST/lanca-rc.txt" && ! grep -q "STOPS THE UNIT" "$T/l3.out"; then ok "lanca: envelope rc $rce com a seguranca OK = DECISAO SEM PROVA e rc 3 (rc original no texto e no lanca-rc.txt)"; else ko "lanca envelope rc $rce (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
# review 315: rc 3 of the envelope is AMBIGUOUS by design (the envelope exits 2/3 BEFORE the command; the window itself exits 3 when it is SEM PROVA): it is the window's relay only if the validity carries the run id the launcher generated and says rc=3; a validity of another run (stale) or without a run id stops the unit
lanca3 "$S2" 3
if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && ! grep -q "STOPS THE UNIT" "$T/l3.out" && grep -qx "analyzer rc=3 window rc=3" "$L3DEST/lanca-rc.txt"; then ok "lanca: envelope rc 3 com validade DESTA execucao (id gerado pelo lancador, rc=3) = relay da janela: DECISAO SEM PROVA rc 3"; else ko "lanca envelope rc 3 relay (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
limpa_dest
S2b="$T/rem-b-velha"; cp -a "$S2" "$S2b"; sed -i 's/^execucao=.*/execucao=20261101-000000-0123456789abcdef/' "$S2b/validade-r3ab.txt"
S2c="$T/rem-b-sem-id"; cp -a "$S2" "$S2c"; sed -i '/^execucao=/d' "$S2c/validade-r3ab.txt"
for SX in "$S2b" "$S2c"; do
  lanca3 "$SX" 3
  if [ "$L3RC" = 4 ] && grep -q "STOPS THE UNIT (report to exec): the validity is not from this run" "$T/l3.out" && ! grep -q "DECISAO" "$T/l3.out"; then ok "lanca: envelope rc 3 com validade de OUTRA execucao ou sem id (${SX##*/}) = STOPS THE UNIT rc 4 sem DECISAO (review 325: para pela execucao, nao pelo rc)"; else ko "lanca envelope rc 3 validade velha ${SX##*/} (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
# review 314: janela completa e coerente (tabela de ganho 3%, validade completa, seguranca OK, comprovante): rc 0 do envelope = ADOTAVEL; rc 124 ou 4 = SEM PROVA rc 3 antes da estatistica (rc original no texto)
S5="$T/rem-ganho3"; mkdir -p "$S5"; python3 -I "$AQUI/analisa-r3ab.py" fixture "$S5" 3 @EXEC@; printf 'log\n' > "$S5/janela-r3ab.log"
lanca3 "$S5" 0
if [ "$L3RC" = 0 ] && grep -q "DECISAO: ADOTAVEL" "$T/l3.out" && grep -qx "analyzer rc=0 window rc=0" "$L3DEST/lanca-rc.txt"; then ok "lanca: janela completa com ganho de 3% e envelope rc 0 = ADOTAVEL rc 0"; else ko "lanca ganho 3% rc 0 (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
limpa_dest
for rce in 124 4; do
  lanca3 "$S5" $rce
  if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && ! grep -q "ADOTAVEL" "$T/l3.out" && grep -q "the envelope ended with rc $rce" "$L3DEST/analise.txt" && grep -qx "analyzer rc=3 window rc=$rce" "$L3DEST/lanca-rc.txt"; then ok "lanca: janela completa com ganho de 3% e envelope rc $rce = DECISAO SEM PROVA rc 3 (nunca ADOTAVEL)"; else ko "lanca ganho 3% envelope rc $rce (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
# review 315: rc do envelope DEPOIS da janela valida (a restauracao do servico falhou, o comando rodou: 5 ou 6) = a decisao vale + linha ATENCAO (no texto e em lanca-rc.txt); 255 (ssh), 2, 3, 99 e qualquer outro desconhecido = STOPS THE UNIT rc 4 sem DECISAO; 130, 137, 143 = SEM PROVA
for rce in 5 6; do
  lanca3 "$S5" $rce
  if [ "$L3RC" = 0 ] && grep -q "DECISAO: ADOTAVEL" "$T/l3.out" && grep -qx "ATENCAO: envelope rc $rce (restauracao do servico), decisao mantida" "$T/l3.out" && [ "$(grep -c '^ATENCAO: envelope rc' "$T/l3.out")" = 1 ] && grep -qx "ATENCAO: envelope rc $rce (restauracao do servico), decisao mantida" "$L3DEST/lanca-rc.txt" && grep -qx "analyzer rc=0 window rc=$rce" "$L3DEST/lanca-rc.txt"; then ok "lanca: janela completa com ganho de 3% e envelope rc $rce (restauracao do servico) = ADOTAVEL rc 0 + ATENCAO (no texto e em lanca-rc.txt)"; else ko "lanca ganho 3% envelope rc $rce (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
# review 316: the restore alert also goes with a SEM PROVA decided later, once at the terminal and once in lanca-rc.txt, only when the validity says rc=0; a validity with the envelope's own rc (the window's failure, e.g. the 6 of the log sanitizing) never says "restauracao"
cp "$S5/r3ab.requests.tsv" "$T/tb316.txt"; rm -f "$S5/r3ab.requests.tsv"
for rce in 5 6; do
  lanca3 "$S5" $rce
  if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && [ "$(grep -c '^ATENCAO: envelope rc' "$T/l3.out")" = 1 ] && [ "$(grep -c '^ATENCAO: envelope rc' "$L3DEST/lanca-rc.txt")" = 1 ]; then ok "lanca: envelope rc $rce com validade rc 0 e tabela ausente = SEM PROVA rc 3 com UMA ATENCAO no terminal e UMA no resumo"; else ko "lanca ATENCAO com SEM PROVA, envelope rc $rce (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
cp "$T/tb316.txt" "$S5/r3ab.requests.tsv"
S2d="$T/rem-b-rc6"; cp -a "$S2" "$S2d"; sed -i 's/^rc=3$/rc=6/' "$S2d/validade-r3ab.txt"
lanca3 "$S2d" 6
if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && ! grep -q "ATENCAO" "$T/l3.out" && ! grep -q "restauracao" "$T/l3.out" && ! grep -q "ATENCAO" "$L3DEST/lanca-rc.txt"; then ok "lanca: envelope rc 6 com validade INVALIDA rc=6 (falha da propria janela, nao restauracao) = SEM PROVA rc 3 sem a linha de restauracao"; else ko "lanca envelope 6 com validade rc=6 (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
limpa_dest
for rce in 130 137 143; do
  lanca3 "$S5" $rce
  if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && ! grep -q "ADOTAVEL" "$T/l3.out" && grep -qx "analyzer rc=3 window rc=$rce" "$L3DEST/lanca-rc.txt"; then ok "lanca: envelope rc $rce (interrompido) com janela valida = DECISAO SEM PROVA rc 3"; else ko "lanca envelope rc $rce (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
for rce in 255 2 3 99; do
  lanca3 "$S5" $rce
  if [ "$L3RC" = 4 ] && grep -q "STOPS THE UNIT (report to exec): envelope rc $rce unexpected (check remote, collect again)" "$T/l3.out" && ! grep -q "DECISAO" "$T/l3.out" && grep -qx "analyzer rc=4 window rc=$rce" "$L3DEST/lanca-rc.txt"; then ok "lanca: envelope rc $rce (inesperado) com janela valida = STOPS THE UNIT rc 4 sem DECISAO"; else ko "lanca envelope rc $rce (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
# review 315: precedencia fixa depois de validade completa + seguranca OK: voucher AUSENTE (rc 4) > rc do envelope > tabela ilegivel (SEM PROVA) > estatistica
cp "$S5/.preflight-ok" "$T/vb315.txt"; cp "$S5/r3ab.requests.tsv" "$T/tb315.txt"
rm -f "$S5/r3ab.requests.tsv"; lanca3 "$S5" 0
if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && ! grep -q "STOPS THE UNIT" "$T/l3.out"; then ok "precedencia: so a tabela ausente = SEM PROVA rc 3"; else ko "so tabela ausente (rc=$L3RC): $(tail -n 3 "$T/l3.out")"; fi
limpa_dest
rm -f "$S5/.preflight-ok"
for rce in 0 124 255 6; do
  lanca3 "$S5" $rce
  if [ "$L3RC" = 4 ] && grep -q "preflight voucher missing" "$T/l3.out" && ! grep -q "DECISAO" "$T/l3.out"; then ok "precedencia: voucher e tabela ausentes, envelope rc $rce = STOPS THE UNIT rc 4 sem DECISAO"; else ko "ambos ausentes, envelope $rce (rc=$L3RC): $(tail -n 3 "$T/l3.out")"; fi
  limpa_dest
done
cp "$T/tb315.txt" "$S5/r3ab.requests.tsv"
for rce in 0 124; do
  lanca3 "$S5" $rce
  if [ "$L3RC" = 4 ] && grep -q "preflight voucher missing" "$T/l3.out" && ! grep -q "DECISAO" "$T/l3.out"; then ok "precedencia: so o voucher ausente, envelope rc $rce = STOPS THE UNIT rc 4 (prevalece sobre o timeout)"; else ko "so voucher ausente, envelope $rce (rc=$L3RC): $(tail -n 3 "$T/l3.out")"; fi
  limpa_dest
done
cp "$T/vb315.txt" "$S5/.preflight-ok"
# review 315: o marcador do voucher so vale como ULTIMA linha de conteudo (uma unica vez); no inicio do corpo, repetido ou seguido de campo = SEM PROVA rc 3
for modo in inicio repetido campo; do
  case $modo in
    inicio) { sed -n 1p "$T/vb315.txt"; echo FIM-PREFLIGHT; sed -n '2,$p' "$T/vb315.txt" | grep -v '^FIM-PREFLIGHT$'; } > "$S5/.preflight-ok";;
    repetido) { cat "$T/vb315.txt"; echo FIM-PREFLIGHT; } > "$S5/.preflight-ok";;
    campo) { cat "$T/vb315.txt"; echo "criterio_sha256=$CRIT_SHA"; } > "$S5/.preflight-ok";;
  esac
  lanca3 "$S5" 0
  python3 -I "$AQUI/analisa-r3ab.py" "$S5" > "$T/an-mao4.txt" 2>&1; arm4=$?
  if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && [ "$arm4" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/an-mao4.txt" && ! grep -q "STOPS THE UNIT" "$T/l3.out"; then ok "voucher com o marcador fora de posicao ($modo): DECISAO SEM PROVA rc 3, no lancador e no analisador a mao"; else ko "voucher marcador $modo (lanca rc=$L3RC: $(tail -n 2 "$T/l3.out"); mao rc=$arm4)"; fi
  limpa_dest
done
cp "$T/vb315.txt" "$S5/.preflight-ok"
# review 315: o modo fixture NUNCA sobrescreve um resultado: destino com qualquer um dos 3 arquivos e recusado antes da 1a escrita, com os 3 hashes preservados; destino novo funciona
FX="$T/fx315"; mkdir -p "$FX"; python3 -I "$AQUI/analisa-r3ab.py" fixture "$FX" 3
H1=$(cd "$FX" && sha256sum r3ab.requests.tsv validade-r3ab.txt .preflight-ok)
python3 -I "$AQUI/analisa-r3ab.py" fixture "$FX" 0 > "$T/fx.out" 2>&1; FXRC=$?
H2=$(cd "$FX" && sha256sum r3ab.requests.tsv validade-r3ab.txt .preflight-ok)
FY="$T/fx315b"; mkdir -p "$FY"; echo real > "$FY/validade-r3ab.txt"; python3 -I "$AQUI/analisa-r3ab.py" fixture "$FY" 3 > "$T/fx2.out" 2>&1; FYRC=$?
if [ "$FXRC" != 0 ] && [ "$H1" = "$H2" ] && [ "$FYRC" != 0 ] && [ "$(ls -A "$FY")" = "validade-r3ab.txt" ] && [ "$(cat "$FY/validade-r3ab.txt")" = real ] && [ "$(echo "$H1" | wc -l)" = 3 ]; then ok "fixture: destino com os 3 artefatos (ou com 1 so) e recusado sem tocar em nada; destino novo funciona"; else ko "fixture sobrescreveu ou nao criou (rc=$FXRC/$FYRC; hashes iguais? $([ "$H1" = "$H2" ] && echo sim || echo nao))"; fi
# voucher do preflight AUSENTE (erro de copia/infra) = STOPS THE UNIT rc 4, 'preflight voucher missing', sem DECISAO, igual no lancador e no analisador a mao; PRESENTE mas malformado, com hash de binario diferente ou sem fim = integridade = SEM PROVA rc 3
cp "$S5/.preflight-ok" "$T/voucher-bom.txt"
rm -f "$S5/.preflight-ok"; lanca3 "$S5" 0
python3 -I "$AQUI/analisa-r3ab.py" "$S5" > "$T/an-mao3.txt" 2>&1; arm3=$?
if [ "$L3RC" = 4 ] && grep -q "STOPS THE UNIT (report to exec): preflight voucher missing" "$T/l3.out" && ! grep -q "DECISAO" "$T/l3.out" && [ "$arm3" = 4 ] && grep -q "STOPS THE UNIT (report to exec): preflight voucher missing" "$T/an-mao3.txt" && ! grep -q DECISAO "$T/an-mao3.txt"; then ok "voucher do preflight AUSENTE: STOPS THE UNIT rc 4 'preflight voucher missing', sem decisao, no lancador e no analisador a mao"; else ko "voucher ausente (lanca rc=$L3RC: $(tail -n 2 "$T/l3.out"); mao rc=$arm3: $(head -c 150 "$T/an-mao3.txt"))"; fi
limpa_dest
for modo in malformado hash-divergente sem-fim; do
  case $modo in
    malformado) printf 'lixo\n' > "$S5/.preflight-ok";;
    hash-divergente) sed 's/^bin_integra_sha256=.*/bin_integra_sha256='"$(printf '%064d' 9)"'/' "$T/voucher-bom.txt" > "$S5/.preflight-ok";;
    sem-fim) grep -v '^FIM-PREFLIGHT$' "$T/voucher-bom.txt" > "$S5/.preflight-ok";;
  esac
  lanca3 "$S5" 0
  python3 -I "$AQUI/analisa-r3ab.py" "$S5" > "$T/an-mao3.txt" 2>&1; arm3=$?
  if [ "$L3RC" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/l3.out" && ! grep -q "STOPS THE UNIT" "$T/l3.out" && [ "$arm3" = 3 ] && grep -q "DECISAO: SEM PROVA" "$T/an-mao3.txt"; then ok "voucher do preflight PRESENTE e $modo: DECISAO SEM PROVA rc 3 (integridade, nao copia), no lancador e no analisador a mao"; else ko "voucher $modo (lanca rc=$L3RC: $(tail -n 2 "$T/l3.out"); mao rc=$arm3: $(head -c 150 "$T/an-mao3.txt"))"; fi
  limpa_dest
done
cp "$T/voucher-bom.txt" "$S5/.preflight-ok"
# o leitor da validade exige o marcador como ULTIMA linha: marcador no meio e linhas depois dele = STOPS THE UNIT rc 4 no lancador e no analisador a mao
for modo in meio depois; do
  SV="$T/rem-marcador-$modo"; mkdir -p "$SV"; python3 -I "$AQUI/analisa-r3ab.py" fixture "$SV" 3; printf 'log\n' > "$SV/janela-r3ab.log"
  case $modo in meio) { sed -n 1p "$SV/validade-r3ab.txt"; echo FIM-VALIDADE; sed -n '2,$p' "$SV/validade-r3ab.txt" | grep -v '^FIM-VALIDADE$'; } > "$SV/v.novo";; depois) { cat "$SV/validade-r3ab.txt"; echo "extra=1"; } > "$SV/v.novo";; esac
  mv "$SV/v.novo" "$SV/validade-r3ab.txt"
  python3 -I "$AQUI/analisa-r3ab.py" "$SV" > "$T/an-mao2.txt" 2>&1; arm2=$?
  lanca3 "$SV" 0
  if [ "$arm2" = 4 ] && grep -q "STOPS THE UNIT (report to exec): validity missing or incomplete" "$T/an-mao2.txt" && ! grep -q DECISAO "$T/an-mao2.txt" && [ "$L3RC" = 4 ] && grep -q "STOPS THE UNIT (report to exec): validity missing or incomplete" "$T/l3.out" && ! grep -q DECISAO "$T/l3.out"; then ok "marcador da validade ($modo): STOPS THE UNIT rc 4 sem decisao, no analisador a mao e no lancador"; else ko "marcador da validade ($modo): analisador rc=$arm2 ($(head -c 120 "$T/an-mao2.txt")), lanca rc=$L3RC ($(tail -n 2 "$T/l3.out"))"; fi
  limpa_dest
done
# validade ausente ou truncada: STOPS THE UNIT rc 4, motivo 'validity missing or incomplete', sem DECISAO, igual no analisador rodado a mao; separado de 'safety stage != OK'
S3="$T/rem-sem-validade"; mk_remoto "$S3" "R3AB-VALIDADE v1" validade-outra.txt "seguranca=OK" "FIM-VALIDADE"
S4="$T/rem-validade-truncada"; mk_remoto "$S4" "R3AB-VALIDADE v1" validade-r3ab.txt "estado=VALIDA" "rc=0" "seguranca=OK"
for SV in "$S3" "$S4"; do
  lanca3 "$SV" 0
  if [ "$L3RC" = 4 ] && grep -q "STOPS THE UNIT (report to exec): validity missing or incomplete" "$T/l3.out" && ! grep -q "safety stage != OK" "$T/l3.out" && ! grep -q "DECISAO" "$T/l3.out" && [ ! -e "$L3DEST/analise.txt" ]; then
    python3 -I "$AQUI/analisa-r3ab.py" "$L3DEST" > "$T/an-mao.txt" 2>&1; arm=$?
    [ "$arm" = 4 ] && grep -q "STOPS THE UNIT (report to exec): validity missing or incomplete" "$T/an-mao.txt" && ! grep -q "DECISAO" "$T/an-mao.txt" && ok "lanca e analisador a mao: validade ausente/truncada = STOPS THE UNIT rc 4, 'validity missing or incomplete', sem DECISAO (${SV##*/})" || ko "analisador a mao com validade ausente (rc=$arm): $(cat "$T/an-mao.txt")"
  else ko "lanca validade ausente/truncada ${SV##*/} (rc=$L3RC): $(tail -n 4 "$T/l3.out")"; fi
  limpa_dest
done
lanca3 "$S1" 3
grep -q "safety stage != OK" "$T/l3.out" && ! grep -q "validity missing" "$T/l3.out" && ok "lanca: a mensagem separa 'safety stage != OK' de 'validity missing or incomplete'" || ko "lanca mensagem seguranca: $(tail -n 3 "$T/l3.out")"
limpa_dest
# review 313: teto de memoria dos mutantes obrigatorio. systemd-run falso que falha = rodada recusada ANTES dos workers (rc 2, nenhuma pasta de mutante); MEMMAX=0 explicito = INATIVO e o controle de memoria recusado; com o teto ativo, a alocacao falsa rc 137 (com o texto do oraculo ja impresso) NAO conta como detectada
MBIN="$T/mbin"; mkdir -p "$MBIN/ok" "$MBIN/falha"
printf '#!/bin/sh\nexit 1\n' > "$MBIN/falha/systemd-run"
printf '#!/bin/sh\nwhile [ $# -gt 0 ]; do case "$1" in -p) shift 2;; -*) shift;; *) break;; esac; done\nexec "$@"\n' > "$MBIN/ok/systemd-run"
chmod +x "$MBIN/falha/systemd-run" "$MBIN/ok/systemd-run"
MUT_TMP="$(cd "$AQUI/../.." && pwd)/tmp/mut-r3ab"
mrun() { env "$@" "$AQUI/mutantes-r3ab.sh" > "$T/mut-teste.txt" 2>&1; MRC=$?; }
printf '#!/bin/sh\nexit 137\n' > "$MBIN/aloc137.sh"; printf '#!/bin/sh\nexit 0\n' > "$MBIN/aloc0.sh"; chmod +x "$MBIN/aloc137.sh" "$MBIN/aloc0.sh"   # a alocacao e SEMPRE falsa nestes testes (nunca 9 GB de verdade, nem num mutante que tire a recusa)
mrun PATH="$MBIN/falha:$PATH" R3AB_MUT_SO_CONTROLE=memoria R3AB_MUT_JOBS=1 R3AB_MUT_ALOC_FALSA="$MBIN/aloc0.sh"
[ "$MRC" = 2 ] && grep -q "teto de memoria por mutante: INATIVO" "$T/mut-teste.txt" && grep -q "RECUSADO: o teto de memoria" "$T/mut-teste.txt" && ! grep -q "^\(ok  \|FALHA\) mutante" "$T/mut-teste.txt" && [ ! -e "$MUT_TMP" ] && ok "mutantes: systemd-run falso que falha = rodada recusada (rc 2) antes de qualquer worker" || ko "mutantes com systemd-run que falha (rc=$MRC): $(cat "$T/mut-teste.txt")"
mrun PATH="$MBIN/ok:$PATH" R3AB_MUT_MEMMAX=0 R3AB_MUT_SO_CONTROLE=memoria R3AB_MUT_JOBS=1 R3AB_MUT_ALOC_FALSA="$MBIN/aloc0.sh"
[ "$MRC" = 2 ] && grep -q "teto de memoria por mutante: INATIVO (R3AB_MUT_MEMMAX=0 explicito" "$T/mut-teste.txt" && grep -q "o controle de memoria aloca 9 GB e nao roda sem teto" "$T/mut-teste.txt" && ! grep -q "^\(ok  \|FALHA\) mutante" "$T/mut-teste.txt" && ok "mutantes: MEMMAX=0 explicito = INATIVO impresso e o controle de memoria recusado" || ko "mutantes MEMMAX=0 + controle memoria (rc=$MRC): $(cat "$T/mut-teste.txt")"
mrun PATH="$MBIN/ok:$PATH" R3AB_MUT_MEMMAX=0 R3AB_MUT_SO_CONTROLE=texto R3AB_MUT_JOBS=1
[ "$MRC" = 1 ] && grep -q "teto de memoria por mutante: INATIVO (R3AB_MUT_MEMMAX=0 explicito" "$T/mut-teste.txt" && ok "mutantes: MEMMAX=0 explicito aceita os outros controles, dizendo INATIVO" || ko "mutantes MEMMAX=0 + controle texto (rc=$MRC): $(cat "$T/mut-teste.txt")"
mrun PATH="$MBIN/ok:$PATH" R3AB_MUT_SO_CONTROLE=memoria R3AB_MUT_JOBS=1 R3AB_MUT_ALOC_FALSA="$MBIN/aloc137.sh"
[ "$MRC" = 1 ] && head -n 1 "$T/mut-teste.txt" | grep -qx "teto de memoria por mutante: ATIVO 6G" && grep -q "controle-teto-de-memoria NAO detectado (morto pelo teto de tempo ou de memoria, rc=137)" "$T/mut-teste.txt" && ! grep -q "^ok " "$T/mut-teste.txt" && ok "mutantes: teto ATIVO 6G impresso; alocacao falsa rc 137 com o texto do oraculo ja impresso NAO conta como detectada" || ko "mutantes controle memoria rc 137 (rc=$MRC): $(cat "$T/mut-teste.txt")"
# a alocacao do controle de memoria e o ULTIMO comando do controle (o rc dela e o do mutante): logo depois do fim da alocacao vem so o fim do comando e o argumento do oraculo
LINHA_MEM=$(grep -F 'memoria) roda controle-teto-de-memoria' "$AQUI/mutantes-r3ab.sh" | head -n 1)
EXP_FIM='"; ${R3AB_MUT_ALOC_FALSA:-python3 -I -c "x = bytearray(9 * 1024**3); print(len(x))"}'"'"' '"'"'assert (T95'
case "$LINHA_MEM" in *"$EXP_FIM"*) ok "mutantes: a alocacao do controle de memoria e o ULTIMO comando do controle (nada entre o fim dela e o oraculo)";; *) ko "mutantes controle memoria: a alocacao nao e o ultimo comando: ${LINHA_MEM:0:120}";; esac
# pretest: comprovante completo, truncado em estado=VALIDA e sem tabela
pt_remoto() {  # $1 = pasta, $2 = modo (ok|truncado|sem-tabela|hash-errado|sem-fim|id-outro|sem-id|id-duplo)
  local d=$1 m=$2 tsv="$1/r3ab.requests.tsv" corpo
  mk_remoto "$d" "R3AB-PRETEST v1" validade-pretest-r3ab.txt "estado=VALIDA"
  { hdr_tab; printf '1\tp2\tref\t1\t8\t10.0\taaaa\t0\n2\tp2\tB\t1\t8\t9.7\taaaa\t720\n'; } > "$tsv"
  local h; h=$(sha256sum "$tsv" | cut -d' ' -f1); [ "$m" != hash-errado ] || h=$(printf '%064d' 9)
  case $m in
    truncado) ;;   # so a linha estado=VALIDA
    sem-id) { printf 'R3AB-PRETEST v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nseguranca=OK\nrequests_sha256=%s\n' "$h"; printf 'FIM-VALIDADE\n'; } > "$d/validade-pretest-r3ab.txt";;   # sem a linha execucao=
    id-outro) { printf 'R3AB-PRETEST v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nseguranca=OK\nrequests_sha256=%s\nexecucao=20261101-000000-0123456789abcdef\n' "$h"; printf 'FIM-VALIDADE\n'; } > "$d/validade-pretest-r3ab.txt";;   # id de OUTRA execucao (o @EXEC@ nao entra)
    id-duplo) { printf 'R3AB-PRETEST v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nseguranca=OK\nrequests_sha256=%s\nexecucao=20261101-000000-0123456789abcdef\nexecucao=@EXEC@\n' "$h"; printf 'FIM-VALIDADE\n'; } > "$d/validade-pretest-r3ab.txt";;   # duas linhas execucao= (a certa e a antiga)
    *) { printf 'R3AB-PRETEST v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nseguranca=OK\nrequests_sha256=%s\nexecucao=@EXEC@\n' "$h"; [ "$m" = sem-fim ] || printf 'FIM-VALIDADE\n'; } > "$d/validade-pretest-r3ab.txt";;
  esac
  [ "$m" != sem-tabela ] || { find "$tsv" -delete; }
}
for m in ok truncado sem-tabela hash-errado sem-fim id-outro sem-id id-duplo; do
  PR3="$T/rem-pt-$m"; pt_remoto "$PR3" "$m"; lanca3 "$PR3" 0 --pretest
  if [ $m = ok ]; then
    [ "$L3RC" = 0 ] && grep -q "PRETEST: VALIDO" "$T/l3.out" && ok "lanca --pretest: comprovante completo e tabela presente = PRETEST: VALIDO rc 0" || ko "lanca pretest completo (rc=$L3RC): $(tail -n 3 "$T/l3.out")"
  else
    [ "$L3RC" != 0 ] && grep -q "PRETEST: INVALIDO" "$T/l3.out" && ! grep -q "PRETEST: VALIDO" "$T/l3.out" && ok "lanca --pretest: comprovante $m = PRETEST: INVALIDO (rc $L3RC)" || ko "lanca pretest $m (rc=$L3RC): $(tail -n 3 "$T/l3.out")"
  fi
  limpa_dest
done
# o comprovante coletado e o pacote local nao levam caminho pessoal: um GGUF sintetico dentro de um home com nome de usuario
GU="$T/home-sintetico/fulano-da-silva/modelos"; mkdir -p "$GU"; printf 'modelo\n' > "$GU/m.gguf"
MU=$(blk "marcador_texto c s i e '$GU/m.gguf' sha"; cat "$T/saida.txt")
! printf '%s' "$MU" | grep -qE 'fulano|home-sintetico|/home/|/Users/' && printf '%s' "$MU" | grep -q '^gguf_identity_sha256=' && ok "comprovante do preflight: nenhum caminho (nem nome de usuario) em texto claro" || ko "comprovante com caminho pessoal: $MU"
PU="$T/rem-pessoal"; pt_remoto "$PU" ok; printf 'gguf_path=/home/fulano/m.gguf\n' >> "$PU/.preflight-ok"   # fora de *.log: o aviso do lanca olha TODOS os arquivos trazidos
lanca3 "$PU" 0 --pretest
grep -q "ATENCAO: o log trazido tem dado pessoal" "$T/l3.out" && ok "lanca: o caminho pessoal em QUALQUER arquivo trazido (nao so *.log) dispara o aviso" || ko "lanca nao avisou o caminho pessoal"
limpa_dest
mkdir -p "$T/pf"; cp "$T/rem-pt-ok/.preflight-ok" "$T/pf/"; ! grep -qE '/home/|/Users/|gguf_path' "$T/pf/.preflight-ok" && ok "comprovante usado pelo lanca: sem gguf_path" || ko "comprovante com gguf_path"
# --- janela de ponta a ponta com binarios e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/A-FALSO"; mkdir -p "$PQ" "$R/qual-runs/AB-JUNTAS-20261118" "$R/qual-runs/G4D2-MODELO-GPU-20261115" "$R/rust/moe-rt/target/release/deps" "$E/dumps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-r3ab.sh" "$PQ/janela-r3ab.sh"; cp "$AQUI/analisa-r3ab.py" "$PQ/analisa-r3ab.py"; cp "$AQUI/CRITERIO.md" "$PQ/CRITERIO.md"; printf 'a\tb\n' > "$R/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
  printf 'dump\n' > "$E/dumps/d.bin"; ( cd "$E/dumps" && sha256sum d.bin ) > "$R/qual-runs/AB-JUNTAS-20261118/DUMP-AB.sha256"
  ( cd "$R" && sha256sum qual-runs/A-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport R3AB_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/dumps" "$E/cuda" > "$E/b.env"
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
  cat > "$R/rust/moe-rt/target/release/deps/r3_integra-fake" <<'EON'
#!/usr/bin/env bash
# fake binary: writes the requests table of the frozen script (2 prompts x 17), A = 10.0 ms, B = 9.7 ms (gain 3%), equal hashes per prompt; E2E_REPROVA = verdict REPROVA; E2E_PEDIDOS = number of rows
if [[ " $* " == *" --list "* ]]; then [ "$1" = gpu_r3_integra ] && echo "gpu_r3_integra: test"; echo; echo "tests"; exit 0; fi
[ "$1" = gpu_r3_integra ] || { echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out"; exit 0; }
echo r3_integra-fake > "$E2E_RODANDO"; sleep 2.2
p=$LASTRO_R3_SAIDA; n=${E2E_PEDIDOS:-34}
printf 'request\tcase\tarm\tdiscarded\tsteps\tms_median\tout_hash\tr3_calls\n' > "$p.requests.tsv"
echo "pretest=${LASTRO_R3_PRETEST-unset}" > "$p.env.txt"
if [ "${LASTRO_R3_PRETEST:-}" = 1 ]; then   # pretest: 1 ref + 1 B of p2, 8 steps; E2E_PT_FUSE = resident MoE steps of B (multiple of 40, at least 320; the fake uses 720), E2E_PT_HASH = hash of B
  printf '1\tp2\tref\t1\t8\t10.000000\t0123456789abcdef\t0\n2\tp2\tB\t1\t8\t9.700000\t%s\t%s\n' "${E2E_PT_HASH:-0123456789abcdef}" "${E2E_PT_FUSE:-720}" >> "$p.requests.tsv"
  rm -f "$E2E_RODANDO"; echo "VEREDITO: PASSA (falso, pretest)"; exit 0
fi
arms=(ref A A B B A B B A A B B A A B B A); k=0
for c in p2 p4; do h=0123456789abcdef; [ $c = p4 ] && h=fedcba9876543210; for j in $(seq 0 16); do k=$((k+1)); [ $k -le $n ] || break 2; a=${arms[$j]}; d=1; [ $j -ge 5 ] && d=0; ms=10.0; fl=0; [ $a = B ] && { ms=9.7; fl=2960; }; printf '%s\t%s\t%s\t%s\t64\t%s\t%s\t%s\n' "$k" "$c" "$a" "$d" "$ms" "$h" "$fl" >> "$p.requests.tsv"; done; done
rm -f "$E2E_RODANDO"
if [ -n "${E2E_REPROVA:-}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/encadeia_gpu-fake" <<'EON'
#!/usr/bin/env bash
if [[ " $* " == *" --list "* ]]; then if [ "$1" = gpu_encadeia_r3_x_on_bit_a_bit ]; then n=${E2E_SEG_LISTA:-1}; else n=21; fi; for i in $(seq "$n"); do echo "gpu_teste_$i: test"; done; echo; echo "$n tests, 0 benchmarks"; exit 0; fi
[[ " $* " == *" --exact "* ]] || { echo "RECUSADO fake: chamada de seguranca sem --exact"; exit 9; }
[ "$#" = 5 ] && [ "$1 $2 $3 $4 $5" = "gpu_encadeia_r3_x_on_bit_a_bit --exact --ignored --nocapture --test-threads=1" ] || { echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 21 filtered out"; exit 0; }
echo encadeia_gpu-fake > "$E2E_RODANDO"; sleep 2.2; rm -f "$E2E_RODANDO"
if [ -n "${E2E_SEG_ZERO:-}" ]; then echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 16 filtered out"; exit 0; fi
echo "running 1 test"
if [ -n "${E2E_SEG_FALHA:-}" ]; then echo "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 21 filtered out"; exit 101; fi
echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 21 filtered out; finished in 2.2s"; exit "${E2E_SEG_RC:-0}"
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/r3_integra-fake" "$R/rust/moe-rt/target/release/deps/encadeia_gpu-fake"
  DEPS_F="$R/rust/moe-rt/target/release/deps"
  GSHA=$(sed -n 's/^GGUF_SHA=//p' "$AQUI/janela-r3ab.sh")
  mk_marcador() {  # $1 = pasta de saida: o comprovante do preflight escrito pela MESMA funcao do roteiro (criterio, roteiro, 2 binarios, identidade do GGUF e o sha que o preflight conferiu)
    ( source "$T/funcs.sh"; marcador_texto "$(sha256sum "$PQ/CRITERIO.md" | cut -d' ' -f1)" "$(sha256sum "$PQ/${JN:-janela-r3ab.sh}" | cut -d' ' -f1)" "$(sha256sum "$DEPS_F/r3_integra-fake" | cut -d' ' -f1)" "$(sha256sum "$DEPS_F/encadeia_gpu-fake" | cut -d' ' -f1)" "${GGUF_USADO:-$E/groot.gguf}" "$GSHA" ) > "$1/.preflight-ok"
  }
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    [ -n "${MARC_PRONTO:-}" ] || mk_marcador "$S"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" R3AB_ENV="$E/b.env" R3AB_SAIDA="$S" "$@" "$PQ/${JN:-janela-r3ab.sh}" "${MODO_J:-janela}" > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/${MODO_J:-janela}-r3ab.log"
  }
  janela_falsa a
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "R3AB veredito: VALIDO" "$JLOG" && grep -q "I6 R3AB: processo r3_integra apareceu" "$JLOG" && ok "janela falsa: VALIDO, rc 0, I6 e tabela conferidos" || ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"
  grep -q "R3AB seguranca veredito: OK" "$JLOG" && [ "$(grep -n 'R3AB seguranca veredito' "$JLOG" | head -1 | cut -d: -f1)" -lt "$(grep -n '== A/B do R3' "$JLOG" | head -1 | cut -d: -f1)" ] && ok "janela falsa: a etapa de seguranca roda e passa ANTES do A/B" || ko "janela falsa a: seguranca"
  V="$E/saida-a/validade-r3ab.txt"
  grep -qx "estado=VALIDA" "$V" && grep -qx "rc=0" "$V" && grep -qx "seguranca=OK" "$V" && grep -q "^requests_sha256=$(sha256sum "$E/saida-a/r3ab.requests.tsv" | cut -d' ' -f1)$" "$V" && grep -qx "origin_criterio_sha256=$(sha256sum "$PQ/CRITERIO.md" | cut -d' ' -f1)" "$V" && grep -qx "origin_analisador_sha256=$(sha256sum "$PQ/analisa-r3ab.py" | cut -d' ' -f1)" "$V" && head -n 1 "$V" | grep -qx "R3AB-VALIDADE v1" && tail -n 1 "$V" | grep -qx FIM-VALIDADE && ok "janela falsa: validade-r3ab.txt VALIDA (rc 0, seguranca OK, hash da tabela e prova de origem)" || ko "validade a: $(cat "$V" 2>/dev/null)"
  python3 -I "$PQ/analisa-r3ab.py" "$E/saida-a" > "$T/an-real.txt" 2>&1; ar=$?
  [ "$ar" = 0 ] && grep -q "^DECISAO: ADOTAVEL" "$T/an-real.txt" && ok "a validade e a tabela escritas pelo roteiro REAL sao lidas pelo analisador REAL (ganho de 3%: ADOTAVEL)" || ko "analisador real sobre a janela falsa (rc=$ar): $(cat "$T/an-real.txt")"
  cp -r "$E/saida-a" "$E/saida-a-alt"; printf '\n' >> "$E/saida-a-alt/r3ab.requests.tsv"
  python3 -I "$PQ/analisa-r3ab.py" "$E/saida-a-alt" > "$T/an-alt.txt" 2>&1; [ $? = 3 ] && grep -q "SEM PROVA" "$T/an-alt.txt" && ok "analisador: tabela alterada depois da janela = SEM PROVA" || ko "analisador com tabela alterada: $(cat "$T/an-alt.txt")"
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  janela_falsa b E2E_REPROVA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "R3AB veredito: REPROVA" "$E/saida-b/janela-r3ab.log" && grep -qx "estado=INVALIDA" "$E/saida-b/validade-r3ab.txt" && ok "janela falsa: REPROVA do teste = rc 3 e validade INVALIDA" || ko "janela falsa b (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa c E2E_PEDIDOS=33
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "as tabelas faltam ou nao tem os 34 pedidos" "$E/saida-c/janela-r3ab.log" && grep -qx "estado=INVALIDA" "$E/saida-c/validade-r3ab.txt" && ok "janela falsa: 33 pedidos = SEM PROVA e validade INVALIDA" || ko "janela falsa c (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa d E2E_SEG_FALHA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "R3AB seguranca veredito: FALHA" "$E/saida-d/janela-r3ab.log" && ! grep -q "== A/B do R3" "$E/saida-d/janela-r3ab.log" && grep -qx "estado=INVALIDA" "$E/saida-d/validade-r3ab.txt" && ok "janela falsa: a seguranca falhou: o A/B nem roda, validade INVALIDA" || ko "janela falsa d (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa e E2E_SEM_I6=r3_integra
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "I6 R3AB: o processo do teste NAO apareceu na lista da placa" "$E/saida-e/janela-r3ab.log" && grep -qx "estado=INVALIDA" "$E/saida-e/validade-r3ab.txt" && ok "janela falsa: processo ausente da lista da placa (I6) = SEM PROVA" || ko "janela falsa e (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa g E2E_SEG_LISTA=3
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "o binario encadeia_gpu lista 3 testes de GPU (esperado exatamente 1)" "$E/saida-g/janela-r3ab.log" && ok "janela falsa: o filtro da seguranca lista 3 em vez de 1 = recusa antes da GPU" || ko "janela falsa g (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa m E2E_SEG_RC=101
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "R3AB seguranca: teste rc=101" "$E/saida-m/janela-r3ab.log" && grep -q "R3AB seguranca veredito: FALHA" "$E/saida-m/janela-r3ab.log" && grep -qx "estado=INVALIDA" "$E/saida-m/validade-r3ab.txt" && ok "janela falsa: seguranca com saida boa e rc 101 = FALHA (o rc conta)" || ko "janela falsa m (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa n E2E_SEM_I6=encadeia_gpu
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "I6 seguranca: o processo do teste NAO apareceu" "$E/saida-n/janela-r3ab.log" && grep -q "R3AB seguranca veredito: FALHA" "$E/saida-n/janela-r3ab.log" && grep -qx "estado=INVALIDA" "$E/saida-n/validade-r3ab.txt" && ok "janela falsa: processo da seguranca ausente da lista da placa (I6) = FALHA" || ko "janela falsa n (rc=$(cat "$E/rc-$$.txt"))"
  printf 'adulterado\n' >> "$E/dumps/d.bin"
  janela_falsa k
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "nao conferem com DUMP-AB.sha256" "$JLOG" && ok "janela: dump adulterado recusa (DUMP-AB.sha256)" || ko "janela dump adulterado (rc=$(cat "$E/rc-$$.txt"))"
  printf 'dump\n' > "$E/dumps/d.bin"
  grep -qx "bin_integra_sha256=$(sha256sum "$DEPS_F/r3_integra-fake" | cut -d' ' -f1)" "$V" && grep -qx "bin_encadeia_sha256=$(sha256sum "$DEPS_F/encadeia_gpu-fake" | cut -d' ' -f1)" "$V" && grep -qx "origin_script_sha256=$(sha256sum "$PQ/janela-r3ab.sh" | cut -d' ' -f1)" "$V" && ok "validade: hashes dos dois binarios e do roteiro (prova de origem) conferem" || ko "validade sem hashes dos binarios ou da origem do roteiro: $(cat "$V")"
  MODO_J=pretest janela_falsa pt
  VP="$E/saida-pt/validade-pretest-r3ab.txt"
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "== PRETEST do A/B do R3" "$JLOG" && grep -q "R3AB veredito: VALIDO" "$JLOG" && head -n 1 "$VP" | grep -qx "R3AB-PRETEST v1" && grep -qx "estado=VALIDA" "$VP" && [ ! -e "$E/saida-pt/validade-r3ab.txt" ] && grep -qx "pretest=1" "$E/saida-pt/r3ab.env.txt" && [ "$(awk 'END {print NR}' "$E/saida-pt/r3ab.requests.tsv")" = 3 ] && ok "janela falsa PRETEST: seguranca + 1 ref + 1 B, validade do pretest VALIDA (cabecalho proprio, sem validade da janela), o harness recebeu LASTRO_R3_PRETEST=1" || ko "janela falsa pretest (rc=$(cat "$E/rc-$$.txt")): $(tail -n 6 "$JLOG")"
  python3 -I "$PQ/analisa-r3ab.py" "$E/saida-pt" > "$T/an-pt.txt" 2>&1; [ $? = 4 ] && grep -q "validity missing or incomplete" "$T/an-pt.txt" && ! grep -q "DECISAO" "$T/an-pt.txt" && ok "o analisador nao decide nada com a pasta do pretest (sem validade completa da janela: STOPS THE UNIT rc 4, sem DECISAO)" || ko "analisador sobre o pretest: $(cat "$T/an-pt.txt")"
    python3 -I "$PQ/analisa-r3ab.py" --envelope-rc 0 "$E/saida-pt" > "$T/an-pt-rc0.txt" 2>&1; armpt2=$?
  [ "$armpt2" = 2 ] && ! grep -q "DECISAO" "$T/an-pt-rc0.txt" && ok "analisador: --envelope-rc sem --run-id = uso (rc 2), sem linha DECISAO (review 326)" || ko "analisador --envelope-rc sem --run-id (rc=$armpt2): $(cat "$T/an-pt-rc0.txt")"
  python3 -I "$PQ/analisa-r3ab.py" --envelope-rc 0 --run-id 20261202-120000-0123456789abcdef "$E/saida-pt" > "$T/an-pt-run.txt" 2>&1; armpt3=$?
  [ "$armpt3" = 4 ] && grep -q "validity missing or incomplete\|not from this run" "$T/an-pt-run.txt" && ! grep -q "DECISAO" "$T/an-pt-run.txt" && ! grep -q "^REANALISE:" "$T/an-pt-run.txt" && ok "analisador com --envelope-rc e --run-id: rc 4 sem DECISAO e sem a linha REANALISE" || ko "analisador --envelope-rc --run-id no pretest (rc=$armpt3): $(cat "$T/an-pt-run.txt")"
  MODO_J=pretest janela_falsa pf E2E_PT_FUSE=719
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "R3AB pretest: a tabela do pretest nao e 1 ref + 1 B do p2" "$JLOG" && grep -qx "estado=INVALIDA" "$E/saida-pf/validade-pretest-r3ab.txt" && ok "janela falsa PRETEST: 719 passos MoE residentes no B (nao multiplo de 40) = rc 3 e validade INVALIDA" || ko "janela falsa pretest 719 (rc=$(cat "$E/rc-$$.txt"))"
  MODO_J=pretest janela_falsa ph E2E_PT_HASH=ffffffffffffffff
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "R3AB pretest: a tabela do pretest nao e 1 ref + 1 B do p2" "$JLOG" && ok "janela falsa PRETEST: hash do B diferente do ref = rc 3" || ko "janela falsa pretest hash (rc=$(cat "$E/rc-$$.txt"))"
  MODO_J=pretest janela_falsa pg E2E_SEG_RC=101
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "R3AB seguranca veredito: FALHA" "$JLOG" && ! grep -q "== PRETEST do A/B do R3" "$JLOG" && ok "janela falsa PRETEST: falha da etapa de seguranca para antes do pretest (rc 3)" || ko "janela falsa pretest seguranca (rc=$(cat "$E/rc-$$.txt"))"
  janela_falsa pi LASTRO_R3_PRETEST=1
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -qx "pretest=0" "$E/saida-pi/r3ab.env.txt" && [ "$(awk 'END {print NR}' "$E/saida-pi/r3ab.requests.tsv")" = 35 ] && ok "janela falsa: LASTRO_R3_PRETEST herdado NAO transforma a janela completa em pretest (o roteiro o remove e fixa 0)" || ko "janela falsa pretest herdado (rc=$(cat "$E/rc-$$.txt")): $(cat "$E/saida-pi/r3ab.env.txt" 2>/dev/null)"
  # identidade do GGUF: depois do preflight, trocar o caminho e, em teste separado, substituir o arquivo no mesmo caminho; os dois sao recusados ANTES da etapa de seguranca
  cp "$E/groot.gguf" "$E/groot2.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport R3AB_CUDA_HOME=%s\n' "$E/groot2.gguf" "$E/dumps" "$E/cuda" > "$E/b2.env"
  mkdir -p "$E/saida-gs/bruto"; mk_marcador "$E/saida-gs"
  MARC_PRONTO=1 janela_falsa gs R3AB_ENV="$E/b2.env"
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "o GGUF mudou desde o preflight" "$JLOG" && ! grep -q "== SEGURANCA" "$JLOG" && ok "janela: GROOT_GGUF trocado de caminho depois do preflight = recusa antes da seguranca" || ko "janela gguf caminho (rc=$(cat "$E/rc-$$.txt")): $(tail -n 3 "$JLOG")"
  mkdir -p "$E/saida-gr/bruto"; mk_marcador "$E/saida-gr"
  printf 'y\n' > "$E/groot.gguf"
  MARC_PRONTO=1 janela_falsa gr
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "o GGUF mudou desde o preflight" "$JLOG" && ! grep -q "== SEGURANCA" "$JLOG" && ok "janela: arquivo substituido no MESMO caminho (mesmo tamanho, outra data) depois do preflight = recusa antes da seguranca" || ko "janela gguf substituido (rc=$(cat "$E/rc-$$.txt")): $(tail -n 3 "$JLOG")"
  printf 'x\n' > "$E/groot.gguf"
  mkdir -p "$E/saida-gm/bruto"; mk_marcador "$E/saida-gm"
  printf 'z\n' > "$E/groot.novo"; touch -r "$E/groot.gguf" "$E/groot.novo"; mv "$E/groot.novo" "$E/groot.gguf"   # mesmo caminho, mesmo tamanho, MESMO mtime
  MARC_PRONTO=1 janela_falsa gm
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "o GGUF mudou desde o preflight" "$JLOG" && ! grep -q "== SEGURANCA" "$JLOG" && ok "janela: arquivo trocado no mesmo caminho com mtime PRESERVADO (inode e ctime mudam) = recusa antes da seguranca" || ko "janela gguf mtime preservado (rc=$(cat "$E/rc-$$.txt")): $(tail -n 3 "$JLOG")"
  printf 'x\n' > "$E/groot.gguf"
  S="$E/saida-h"; mkdir -p "$S/bruto"; mk_marcador "$S"; sed -i 's/^bin_encadeia_sha256=.*/bin_encadeia_sha256=0000/' "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" R3AB_ENV="$E/b.env" R3AB_SAIDA="$S" "$PQ/janela-r3ab.sh" janela > "$E/out-h.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-r3ab.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa i
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-r3ab: OK" || { echo "test-janela-r3ab: $F falha(s)"; exit 1; }
