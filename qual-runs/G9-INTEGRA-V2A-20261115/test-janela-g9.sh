#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-g9.sh e do wrapper lanca-g9.sh (com ssh falso). Usa so arquivos novos em mktemp -d; nao apaga nada.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g9.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g9.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="g9t-$$-$RANDOM-$(date +%s%N)"; export G9TEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "G9TEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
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
printf '123, /x/g9_integra-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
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
# janela-g9.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-g9.sh" preflight 2>&1 | head -1 | grep -q "defina G9_ENV" ) && ok "janela-g9 recusa sem G9_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/g9.env"
( env -i PATH="$PATH" HOME="$HOME" G9_ENV="$T/g9.env" G9_SAIDA="$T/s1" G9_TETO=9999 "$AQUI/janela-g9.sh" preflight 2>&1 | grep -q "G9_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" G9_ENV="$T/g9.env" G9_SAIDA="$T/s2" G9_TETO=301 "$AQUI/janela-g9.sh" preflight 2>&1 | grep -q "G9_TETO invalido" ) && ok "teto 301 (acima de 300) recusa" || ko "teto 301"
( env -i PATH="$PATH" HOME="$HOME" G9_ENV="$T/g9.env" G9_SAIDA="$T/s3" "$AQUI/janela-g9.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; timeout 3 cat > /dev/null; exit 0'
printf 'export G9_SSH_ALVO=alvo-ficticio\nexport G9_RAIZ_REMOTA=g9\nexport G9_ENV_REMOTO=g9/g9.env\nexport G9_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" G9_LOCAL_ENV="$T/local.env" "$AQUI/lanca-g9.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 420 -- env G9_ENV=" "$T/ssh.log" && grep -q "janela-g9.sh preflight" "$T/ssh.log" && grep -q "compila-g9.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-g9 --dry-run monta preflight e envelope com teto 420, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
printf 'export G9_SSH_ALVO=a\nexport G9_RAIZ_REMOTA=/abs\nexport G9_ENV_REMOTO=g9/g9.env\nexport G9_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
G9_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-g9.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-g9 recusa caminho remoto absoluto" || ko "lanca caminho"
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
# --- pasta de dumps personalizada chega ao teste do Lastro; override herdado sai ---
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} GEMV=${LASTRO_GEMV-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"; echo "S=${LASTRO_G9_SAIDA-ausente} G4ES=${LASTRO_G4E_SAIDA-removido} G6S=${LASTRO_G6_SAIDA-removido} ARGS=$*" > "$ENVF.2"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 LASTRO_G4E_SAIDA=/herdada LASTRO_GEMV=v2a LASTRO_G6_SAIDA=/herdada6 LASTRO_G9_SAIDA=/herdada9 HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_g9_integra "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido GEMV=removido ARG=gpu_g9_integra BASE=3145728" ] && ok "teste recebe a pasta de dumps conferida; G1_DUMP_P2, CTX e LASTRO_GEMV herdados removidos" || ko "ambiente do teste: $(cat "$T/env-visto.txt" 2>/dev/null)"
[ "$(cat "$T/env-visto.txt.2" 2>/dev/null)" = "S=$T/pref G4ES=removido G6S=removido ARGS=gpu_g9_integra --exact --ignored --nocapture --test-threads=1" ] && ok "teste recebe LASTRO_G9_SAIDA, --exact e --ignored; saidas herdadas removidas" || ko "saida/argumentos do teste: $(cat "$T/env-visto.txt.2" 2>/dev/null)"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g9.sh" 2>&1 | head -1 | grep -q "defina G9_ENV" ) && ok "compila-g9 recusa sem G9_ENV" || ko "compila sem env"
grep -q 'exit 4' "$AQUI/compila-g9.sh" && grep -q 'candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas' "$AQUI/compila-g9.sh" && grep -q 'LASTRO_EXIGE_TILEIRAS=1' "$AQUI/compila-g9.sh" && grep -q 'gemv_despacho' "$AQUI/compila-g9.sh" && ok "compila-g9 roda despacho, testes puros e cubin do v2a antes da janela (falha = rc 4)" || ko "compila-g9 sem os testes puros"
# --- roteiros antigos (G6 e G4e) nao herdam LASTRO_GEMV: executavel falso com a variavel no ambiente PAI (recebe ausencia) e sem ela (caminho normal) ---
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/../G6-PERFIL-LASTRO-20261115/janela-g6.sh" > "$T/funcs-g6.sh"
mk fake-gemv.sh 'echo "GEMV=${LASTRO_GEMV-ausente} GATE=$LASTRO_GPU_TESTES" > "$ENVF"'
for amb in v2a v1 ""; do
  rm -f "$T/env-gemv.txt"
  (
    export ENVF="$T/env-gemv.txt"; [ -n "$amb" ] && export LASTRO_GEMV="$amb"
    source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs-g6.sh"
    UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
    lanca_lastro_teste 10 "$T/fake-gemv.sh" gpu_g6_perfil_base "$T/pref"; espera_lastro
  )
  [ "$(cat "$T/env-gemv.txt" 2>/dev/null)" = "GEMV=ausente GATE=1" ] && ok "janela-g6: teste recebe LASTRO_GEMV ausente (ambiente pai: '${amb:-sem a variavel}')" || ko "janela-g6 LASTRO_GEMV (pai '$amb'): $(cat "$T/env-gemv.txt" 2>/dev/null)"
done
G4E="$AQUI/../G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh"
for amb in v2a ""; do
  r=$(env -i PATH="$PATH" ${amb:+LASTRO_GEMV=$amb} bash -c 'eval "$(grep -E "^unset .*LASTRO_DUMP_IR" "$1")"; echo "${LASTRO_GEMV-ausente}"' _ "$G4E")
  [ "$r" = ausente ] && ok "janela-g4e: a linha unset remove LASTRO_GEMV (ambiente pai: '${amb:-sem a variavel}')" || ko "janela-g4e LASTRO_GEMV (pai '$amb'): $r"
done
[ "$(grep -n -E '^unset .*LASTRO_GEMV' "$G4E" | head -1 | cut -d: -f1)" -lt "$(grep -n 'LASTRO_G4E_SAIDA="\$SAIDA_TSV"' "$G4E" | head -1 | cut -d: -f1)" ] && ok "janela-g4e: o unset vem antes de iniciar o teste" || ko "janela-g4e: unset depois do teste"
# --- cobertura: o pacote do lanca-g9 (tar) cobre CADA entrada do CONGELADO; arvore de destino nova e com versoes antigas dos roteiros; manifesto confere antes de compilar ---
RAIZ9=$(cd "$AQUI/../.." && pwd)
TARARGS=$(sed -n 's/.*tar -cf - \(.*\) ) |.*/\1/p' "$AQUI/lanca-g9.sh" | head -1)
PASTA9=$(basename "$AQUI")
cobre() {  # $1 = lista de caminhos do pacote; cada entrada do manifesto tem de ser igual a um deles ou estar dentro de um diretorio dele
  local e p ok n=0
  while read -r _ e; do
    ok=0; for p in $1; do case "$e" in "$p"|"$p"/*) ok=1;; esac; done
    [ $ok = 1 ] || { echo "nao coberto: $e"; n=$((n+1)); }
  done < "$AQUI/CONGELADO.sha256"
  [ $n = 0 ]
}
LISTA=$(eval "PASTA=$PASTA9; for a in $TARARGS; do printf '%s ' \"\$a\"; done" 2>/dev/null | sed 's/\$PASTA/'"$PASTA9"'/g')
[ -n "$LISTA" ] && cobre "$LISTA" > "$T/cob.txt" 2>&1 && ok "pacote do lanca-g9 cobre todas as entradas do CONGELADO" || ko "pacote do lanca-g9 nao cobre o CONGELADO: $(cat "$T/cob.txt" 2>/dev/null | head -3)"
transporta() {  # $1 = destino ($2 = "antigo": pre-popula os dois roteiros com versoes antigas) ; usa a lista REAL de lanca-g9.sh
  local D=$1; mkdir -p "$D"
  if [ "${2:-}" = antigo ]; then
    mkdir -p "$D/qual-runs/G4E-FECHAMENTO-GPU-20261115" "$D/qual-runs/G6-PERFIL-LASTRO-20261115"
    echo antigo > "$D/qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh"; echo antigo > "$D/qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh"
  fi
  ( cd "$RAIZ9" && tar -cf - $LISTA ) | tar -C "$D" -xmf - && ( cd "$D" && sha256sum -c --quiet "$D/qual-runs/$PASTA9/CONGELADO.sha256" ) > "$T/conf.txt" 2>&1
}
transporta "$T/dest-novo" && ok "arvore de destino nova: o manifesto confere (sha256sum -c) apos o transporte" || ko "destino novo: $(head -3 "$T/conf.txt")"
transporta "$T/dest-antigo" antigo && ok "destino com roteiros antigos: substituidos, manifesto confere" || ko "destino antigo: $(head -3 "$T/conf.txt")"
# --- contrato produtor/consumidor: o teste Rust grava limites, valores e gap com round-trip ({:e}), nunca com precisao fixa ---
RS="$AQUI/../../rust/moe-rt/tests/g9_integra.rs"
if [ -f "$RS" ] && ! grep -E '"(lim_cruzado_l2|lim_cruzado_abs|lim_dump_l2|lim_dump_abs|cruzado_l2_max|cruzado_abs_max|dump_l2_max|div_gap)"' "$RS" | grep -Eq '\{[^}]*:\.[0-9]'; then ok "g9_integra.rs grava limites, valores de corretude e gap sem precisao fixa"; else ko "g9_integra.rs usa precisao fixa em limite ou valor de corretude (ou o arquivo nao existe)"; fi
grep -q '"lim_cruzado_abs", format!("{:e}", lc.abs)' "$RS" && ok "g9_integra.rs: lim_cruzado_abs em formato round-trip" || ko "g9_integra.rs: lim_cruzado_abs fora do formato round-trip"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/g9_integra-aaaa"; chmod +x "$T/deps1/g9_integra-aaaa"; : > "$T/deps1/g9_integra-aaaa.d"; : > "$T/deps1/g9_integra-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/g9_integra-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/g9_integra-aaaa" "$T/deps2/g9_integra-aaaa"; cp "$T/deps1/g9_integra-aaaa" "$T/deps2/g9_integra-cccc"; chmod +x "$T/deps2"/g9_integra-*
blk "acha_binario $T/deps2 || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/g9_integra-nx"; blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
# tabelas_ok: resumo e passos com dados e o numero esperado de pedidos (um logits_prefill_hash por pedido, coluna 4 = campo)
mk_tab() { printf 'a\tb\n1\t2\n' > "$1.passos.tsv"; printf 'pedido\tchave\tdescartado\tcampo\tvalor\n' > "$1.resumo.tsv"
  local i; for i in $(seq "$2"); do printf '%s\tv1\t0\tlogits_prefill_hash\tabc\n' "$i" >> "$1.resumo.tsv"; done; }
mk_tab "$T/tab6" 6; blk "tabelas_ok $T/tab6 6"; [ $? = 0 ] && ok "tabelas_ok: 6 pedidos esperados e presentes" || ko "tabelas_ok 6"
blk "tabelas_ok $T/tab6 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: numero de pedidos diferente recusa" || ko "tabelas_ok n"
mk_tab "$T/tab5" 5; blk "tabelas_ok $T/tab5 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: 5 de 6 pedidos recusa" || ko "tabelas_ok 5"
mk_tab "$T/tabv" 6; : > "$T/tabv.passos.tsv"; blk "tabelas_ok $T/tabv 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela vazia recusa" || ko "tabelas_ok vazia"
blk "tabelas_ok $T/nao-existe 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela ausente recusa" || ko "tabelas_ok ausente"
# analisador (sem GPU): autoteste
python3 -I "$AQUI/analisa-g9.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-g9.py autoteste" || ko "analisa-g9 autoteste: $(cat "$T/an.txt")"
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
  valida-ok) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; exit 0 ;;
  valida-cleanup) MODO=janela; SAIDA=\$SAIDAF; VEREDITO_FINAL=VALIDO; SONDA_PID=4242424; exit 0 ;;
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
validade() {  # $1 = cena, $2 = rc esperado, $3 = MOCKFALHA, $4 = estado esperado em validade-g9.txt
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" SD="$T/sd-$1" rc; mkdir -p "$SD"; : > "$LOGF"; : > "$OUTF"
  printf 'pedido\tchave\tdescartado\tcampo\tvalor\n' > "$SD/g9.resumo.tsv"; printf 'pedido\n' > "$SD/g9.passos.tsv"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T SAIDAF=$SD MOCKFALHA=$3 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  [ "$rc" = "$2" ] && grep -qx "estado=$4" "$SD/validade-g9.txt" && grep -q "^resumo_sha256=" "$SD/validade-g9.txt" && grep -q "^passos_sha256=" "$SD/validade-g9.txt" && ok "validade final ($1): rc=$rc, estado=$4" || ko "validade ($1): rc=$rc $(cat "$SD/validade-g9.txt" 2>/dev/null)"
}
validade valida-ok 0 0 VALIDA
validade valida-cleanup 4 1 INVALIDA
validade valida-sem-veredito 0 0 INVALIDA
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-g9.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-g9.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-g9.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-g9.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" G9_ENV="$T/g9.env" G9_SAIDA="$T/pf-exist" "$AQUI/janela-g9.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" G9_ENV="$T/g9.env" G9_SAIDA="$T/jn-exist" "$AQUI/janela-g9.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-g9.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-g9.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" G9_ENV="$T/g9.env" G9_SAIDA="$T/jn-novo" "$AQUI/janela-g9.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-g9.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-g9.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-g9.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g9.sh" 2>&1 | head -1 | grep -q "defina G9_ENV" ) && ok "compila-g9 recusa sem G9_ENV" || ko "compila sem env"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/G9-FALSO"; mkdir -p "$PQ" "$R/qual-runs/G4D2-MODELO-GPU-20261115" "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115" "$R/rust/moe-rt/target/release/deps" "$E/dumps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-g9.sh" "$PQ/janela-g9.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"; printf 'a\tb\n' > "$R/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
  printf 'dump\n' > "$E/dumps/d.bin"; ( cd "$E/dumps" && sha256sum d.bin ) > "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115/DUMP.sha256"
  ( cd "$R" && sha256sum qual-runs/G9-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport G9_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/dumps" "$E/cuda" > "$E/g9.env"
  cat > "$E/bin/nvidia-smi" <<'EON'
#!/usr/bin/env bash
case "$*" in
  *name,compute_cap*) echo "NVIDIA GeForce RTX 5090, 12.0, 32607";;
  *power.limit*) echo "575.00 W";;
  *query-compute-apps*) [ -e "$E2E_RODANDO" ] && [ -z "${E2E_SEM_I6:-}" ] && echo "123, /x/g9_integra-fake"; true;;
  *memory.used*) echo 400;;
esac
exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/g9_integra-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste; escreve as duas tabelas e o veredito conforme E2E_REPROVA; E2E_PEDIDOS = numero de pedidos escritos (padrao 6)
: > "$E2E_RODANDO"; sleep 2.2
p=$LASTRO_G9_SAIDA; n=${E2E_PEDIDOS:-6}
printf 'pedido\tchave\tdescartado\tcampo\tvalor\n' > "$p.resumo.tsv"; for i in $(seq $n); do printf '%s\tv1\t0\tlogits_prefill_hash\tabc\n' "$i" >> "$p.resumo.tsv"; done
printf 'pedido\tchave\tdescartado\tpasso\tms\tid\tmargem\n1\tv1\t0\t0\tn/d\t1\t1.0\n' > "$p.passos.tsv"
rm -f "$E2E_RODANDO"
if [ -n "${E2E_REPROVA:-}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/g9_integra-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g9.sh" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/g9_integra-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G9_ENV="$E/g9.env" G9_SAIDA="$S" "$@" "$PQ/janela-g9.sh" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-g9.log"
  }
  janela_falsa a
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "G9 veredito: VALIDO" "$JLOG" && grep -q "I6 G9: processo g9_integra apareceu" "$JLOG" && ok "janela falsa: VALIDO, rc 0, I6 e tabelas conferidos" || ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"
  V="$E/saida-a/validade-g9.txt"
  grep -qx "estado=VALIDA" "$V" && grep -qx "rc=0" "$V" && grep -qx "veredito=VALIDO" "$V" && grep -q "^resumo_sha256=$(sha256sum "$E/saida-a/g9.resumo.tsv" | cut -d' ' -f1)$" "$V" && grep -q "^passos_sha256=$(sha256sum "$E/saida-a/g9.passos.tsv" | cut -d' ' -f1)$" "$V" && tail -n 1 "$V" | grep -qx FIM-VALIDADE && ok "janela falsa: validade-g9.txt VALIDA (rc 0, veredito VALIDO, hashes das duas tabelas)" || ko "validade a: $(cat "$V" 2>/dev/null)"
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  janela_falsa b E2E_REPROVA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G9 veredito: REPROVA" "$JLOG" && ok "janela falsa: REPROVA, rc 3" || ko "janela falsa b: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-b/validade-g9.txt" && grep -qx "rc=3" "$E/saida-b/validade-g9.txt" && grep -qx "veredito=REPROVA" "$E/saida-b/validade-g9.txt" && ok "validade: REPROVA = INVALIDA com veredito=REPROVA" || ko "validade b: $(cat "$E/saida-b/validade-g9.txt" 2>/dev/null)"
  janela_falsa c E2E_SEM_I6=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "G9 veredito: SEM PROVA" "$JLOG" && ok "janela falsa: sem I6 (processo ausente da lista) = SEM PROVA" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-c/validade-g9.txt" && ok "validade: I6 ausente = INVALIDA" || ko "validade c: $(cat "$E/saida-c/validade-g9.txt" 2>/dev/null)"
  janela_falsa g E2E_PEDIDOS=5
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "nao tem os 6 pedidos" "$JLOG" && grep -q "G9 veredito: SEM PROVA" "$JLOG" && ok "janela falsa: so 5 de 6 pedidos = SEM PROVA" || ko "janela falsa g: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-g/validade-g9.txt" && ok "validade: 5 pedidos = INVALIDA" || ko "validade g: $(cat "$E/saida-g/validade-g9.txt" 2>/dev/null)"
  janela_falsa d G9_TETO=70
  grep -q "teto unico 70 s" "$JLOG" && grep -q "G9 veredito" "$JLOG" && ok "janela falsa: teto unico menor e aceito" || ko "janela falsa d"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-e"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g9.sh" | cut -d' ' -f1; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G9_ENV="$E/g9.env" G9_SAIDA="$S" "$PQ/janela-g9.sh" janela > "$E/out-e.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-g9.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa f
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-g9: OK" || { echo "test-janela-g9: $F falha(s)"; exit 1; }
