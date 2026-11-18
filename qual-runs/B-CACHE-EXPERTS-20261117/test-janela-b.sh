#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-b.sh e do wrapper lanca-b.sh (com ssh falso). Usa so arquivos novos numa pasta tjb.XXXXXX dentro de <repositorio>/tmp (nunca em /tmp, que e RAM); no fim apaga so essa pasta, pelo nome literal do mktemp, a partir do pai.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PAI_T=$(cd "$AQUI/../.." && pwd)/tmp
mkdir -p "$PAI_T" || exit 2
T=$(mktemp -d -p "$PAI_T" tjb.XXXXXX) || exit 2
TN=${T##*/}
export TMPDIR="$T"   # tudo que os subprocessos (autoteste do analisador, mktemp) criarem cai dentro de T, apagado no fim; nunca no /tmp (RAM)
limpa_T() { case "$TN" in tjb.??????) [ -d "$PAI_T/$TN" ] && { cd "$PAI_T" && rm -rf "$TN"; } ;; esac; }   # literal que o mktemp imprimiu (formato conferido), relativo ao pai
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-b.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-b.sh" | sed '$d' > "$T/limpa.sh"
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
printf '123, /x/cache_integra-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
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
# janela-b.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-b.sh" preflight 2>&1 | head -1 | grep -q "defina B_ENV" ) && ok "janela-b recusa sem B_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/b.env"
( env -i PATH="$PATH" HOME="$HOME" B_ENV="$T/b.env" B_SAIDA="$T/s1" B_TETO=9999 "$AQUI/janela-b.sh" preflight 2>&1 | grep -q "B_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" B_ENV="$T/b.env" B_SAIDA="$T/s2" B_TETO=1501 "$AQUI/janela-b.sh" preflight 2>&1 | grep -q "B_TETO invalido" ) && ok "teto 1501 (acima de 1500) recusa" || ko "teto 901"
( env -i PATH="$PATH" HOME="$HOME" B_ENV="$T/b.env" B_SAIDA="$T/s3" "$AQUI/janela-b.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; exit 0'
printf 'export B_SSH_ALVO=alvo-ficticio\nexport B_RAIZ_REMOTA=a\nexport B_ENV_REMOTO=a/b.env\nexport B_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
TAR_FAKE="$T/pacote.tar" LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" B_LOCAL_ENV="$T/local.env" "$AQUI/lanca-b.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 1260 -- env B_ENV=" "$T/ssh.log" && grep -q "janela-b.sh preflight" "$T/ssh.log" && grep -q "compila-b.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-b --dry-run monta preflight e envelope com teto 780, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
printf 'export B_SSH_ALVO=a\nexport B_RAIZ_REMOTA=/abs\nexport B_ENV_REMOTO=a/b.env\nexport B_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
B_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-b.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-b recusa caminho remoto absoluto" || ko "lanca caminho"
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
# --- pasta de dumps personalizada chega ao teste do Lastro; override herdado sai ---
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} GEMV=${LASTRO_GEMV-removido} GEMVE=${LASTRO_GEMV_EXPERT-removido} GRADE=${LASTRO_EXPERTS_GRADE-removido} RAS=${LASTRO_RASCUNHO-removido} CAC=${LASTRO_CACHE-removido} CACF=${LASTRO_CACHE_FIOS-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"; echo "S=${LASTRO_B_SAIDA-ausente} G4ES=${LASTRO_G4E_SAIDA-removido} G6S=${LASTRO_G6_SAIDA-removido} ARGS=$*" > "$ENVF.2"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 LASTRO_G4E_SAIDA=/herdada LASTRO_GEMV=v2a LASTRO_GEMV_EXPERT=v2a LASTRO_EXPERTS_GRADE=grade LASTRO_RASCUNHO=fixo LASTRO_CACHE=paralelo LASTRO_CACHE_FIOS=5 LASTRO_G6_SAIDA=/herdada6 LASTRO_B_SAIDA=/herdada9 HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_b_integra "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido GEMV=removido GEMVE=removido GRADE=removido RAS=removido CAC=removido CACF=removido ARG=gpu_b_integra BASE=3145728" ] && ok "teste recebe a pasta de dumps conferida; G1_DUMP_P2, CTX, LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE, LASTRO_RASCUNHO, LASTRO_CACHE e LASTRO_CACHE_FIOS herdados removidos" || ko "ambiente do teste: $(cat "$T/env-visto.txt" 2>/dev/null)"
[ "$(cat "$T/env-visto.txt.2" 2>/dev/null)" = "S=$T/pref G4ES=removido G6S=removido ARGS=gpu_b_integra --exact --ignored --nocapture --test-threads=1" ] && ok "teste recebe LASTRO_B_SAIDA, --exact e --ignored; saidas herdadas removidas" || ko "saida/argumentos do teste: $(cat "$T/env-visto.txt.2" 2>/dev/null)"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-b.sh" 2>&1 | head -1 | grep -q "defina B_ENV" ) && ok "compila-b recusa sem B_ENV" || ko "compila sem env"
# --- o preflight do compila-b.sh: cada etapa exige o numero EXATO de testes (zero testes nunca passa) e a linha esperada; os filtros do cubin sao um unico #[test] real ---
TCD=$(sed -n 's/^TESTE_CUBIN_DENSO=//p' "$AQUI/compila-b.sh"); TCG=$(sed -n 's/^TESTE_CUBIN_GRADE=//p' "$AQUI/compila-b.sh")
MB8="$AQUI/../../rust/moe-rt/tests/microbench_g8.rs"; MB13="$AQUI/../../rust/moe-rt/tests/microbench_g13.rs"
[ -n "$TCD" ] && [ "$(grep -c "^fn $TCD()" "$MB8")" = 1 ] && [ "$(grep -B1 "^fn $TCD()" "$MB8" | grep -c '^#\[test\]')" = 1 ] && ok "compila-b: o TESTE_CUBIN_DENSO ($TCD) e exatamente um #[test] do microbench_g8" || ko "compila-b: TESTE_CUBIN_DENSO '$TCD' nao e um unico #[test] do microbench_g8"
[ -n "$TCG" ] && [ "$(grep -c "^fn $TCG()" "$MB13")" = 1 ] && [ "$(grep -B1 "^fn $TCG()" "$MB13" | grep -c '^#\[test\]')" = 1 ] && ok "compila-b: o TESTE_CUBIN_GRADE ($TCG) e exatamente um #[test] do microbench_g13" || ko "compila-b: TESTE_CUBIN_GRADE '$TCG' nao e um unico #[test] do microbench_g13"
grep -q '^exige "testes do despacho" 7 7 "" --lib gemv_despacho$' "$AQUI/compila-b.sh" && grep -q '^exige "testes do rascunho (chave, contagem, copias)" 7 7 "" --lib rascunho_fixo$' "$AQUI/compila-b.sh" && grep -q '^exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade$' "$AQUI/compila-b.sh" && grep -q '^exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests$' "$AQUI/compila-b.sh" && grep -q '^exige "testes da copia paralela (chave, fios, faixas, pool)" 10 10 "" --lib cache_copia$' "$AQUI/compila-b.sh" && grep -q '^exige "testes puros do cache_integra" 23 20 "" --test cache_integra$' "$AQUI/compila-b.sh" && grep -q '^exige "testes puros do cache_copia_gpu" 4 1 "" --test cache_copia_gpu$' "$AQUI/compila-b.sh" && grep -q 'cubin ok: 9 " --test microbench_g8 "$TESTE_CUBIN_DENSO" -- --exact --nocapture$' "$AQUI/compila-b.sh" && grep -q 'cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN_GRADE" -- --exact --nocapture$' "$AQUI/compila-b.sh" && ok "compila-b: as etapas (despacho 7, rascunho 7, agrupamento 13, moe_gpu 5, cache_copia 10, cache_integra 20, cache_copia_gpu 1, cubins) exigem a contagem exata" || ko "compila-b: etapas sem a contagem exata"
grep -q '^  \[ "\$n" = 1 \] || { echo "FALHA: esperado exatamente um binario \$alvo-<hash>, achei \$n"; exit 3; }$' "$AQUI/compila-b.sh" && grep -q '^for alvo in cache_integra cache_copia_gpu; do$' "$AQUI/compila-b.sh" && ok "compila-b: exige exatamente um binario de cache_integra e um de cache_copia_gpu" || ko "compila-b: sem a checagem de binario unico"
grep -q 'LASTRO_EXIGE_TILEIRAS=1' "$AQUI/compila-b.sh" && ok "compila-b exige o tileiras" || ko "compila-b sem LASTRO_EXIGE_TILEIRAS"
mkdir -p "$T/fcargo"; printf '#!/bin/sh\ncat "$FAKE_SAIDA"; exit ${FAKE_RC:-0}\n' > "$T/fcargo/cargo"; chmod +x "$T/fcargo/cargo"
sed -n '/^exige() {/,/^}/p' "$AQUI/compila-b.sh" > "$T/exige.sh"
exige_com() {  # $1 = saida falsa, $2 = rc falso, $3 = esperados (n np extra); devolve o rc de exige
  printf '%b' "$1" > "$T/fsaida.txt"
  ( EX="$T/exige.sh"; export FAKE_SAIDA="$T/fsaida.txt" FAKE_RC=$2 PATH="$T/fcargo:$PATH"; T=60; . "$EX"; eval "exige rot $3 --lib x" ) > /dev/null 2>&1
}
exige_com 'running 6 tests\ntest result: ok. 6 passed; 0 failed; 0 ignored\n' 0 '6 6 ""'; [ $? = 0 ] && ok "exige: 6 testes passando = ok" || ko "exige: caso bom"
exige_com 'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: ZERO testes com rc 0 e recusado (rc 4)" || ko "exige: zero testes passou"
exige_com 'running 5 tests\ntest result: ok. 5 passed; 0 failed\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: numero diferente de testes e recusado" || ko "exige: contagem"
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
    for f in qual-runs/$PASTA10/janela-b.sh qual-runs/$PASTA10/compila-b.sh rust/moe-rt/src/lib.rs; do mkdir -p "$D/$(dirname "$f")"; echo antigo > "$D/$f"; done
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
# compilacao real do pacote extraido em destino NOVO (sem GPU; target em ~/.cache; moe-monitor e dependencia de preparacao, ligada do repositorio local): B_SEM_COMPILACAO=1 pula (so os mutantes)
if [ "${B_SEM_COMPILACAO:-}" != 1 ]; then
  ln -s "$RAIZ10/rust/moe-monitor" "$T/dest-novo/rust/moe-monitor" 2>/dev/null
  ( cd "$T/dest-novo/rust/moe-rt" && export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/b-pacote" CUDA_VISIBLE_DEVICES= && cargo test --release --offline --lib --no-run && cargo test --release --offline --no-run --test cache_integra --test cache_copia_gpu --test microbench_g13 ) > "$T/cargo-pacote.txt" 2>&1 && ok "compilacao dos testes (lib e cache_integra) no destino extraido do pacote, sem GPU" || ko "compilacao do pacote em destino novo: $(grep -E '^error' "$T/cargo-pacote.txt" | head -3 | tr '\n' ';')"
else
  echo "pulado: compilacao do pacote (B_SEM_COMPILACAO=1)"
fi
# o binario REAL (so --list, sem GPU): o filtro da janela lista exatamente um teste; o nome antigo lista zero
if [ "${B_SEM_COMPILACAO:-}" != 1 ]; then
  BREAL=$(ls -t "${HOME:?}"/.cache/cargo-target/b-pacote/release/deps/cache_integra-* 2>/dev/null | grep -v '\.d$' | head -1)
  TJ=$(sed -n 's/^TESTE_INTEGRA=//p' "$AQUI/janela-b.sh")
  if [ -x "$BREAL" ] && [ -n "$TJ" ] && [ "$(CUDA_VISIBLE_DEVICES= "$BREAL" "$TJ" --exact --ignored --list 2>/dev/null | grep -c ': test$')" = 1 ] && [ "$(CUDA_VISIBLE_DEVICES= "$BREAL" gpu_cache_integra --exact --ignored --list 2>/dev/null | grep -c ': test$')" = 0 ]; then ok "binario real cache_integra: o filtro da janela ($TJ) lista exatamente 1 teste e o nome antigo lista 0"; else ko "binario real: --list do filtro da janela ($TJ)"; fi
  BREALU=$(ls -t "${HOME:?}"/.cache/cargo-target/b-pacote/release/deps/cache_copia_gpu-* 2>/dev/null | grep -v '\.d$' | head -1)
  if [ -x "$BREALU" ] && [ "$(CUDA_VISIBLE_DEVICES= "$BREALU" --ignored --list 2>/dev/null | grep -c ': test$')" = 3 ]; then ok "binario real cache_copia_gpu: a etapa de relato lista exatamente 3 testes de GPU (--ignored --list)"; else ko "binario real cache_copia_gpu: --ignored --list nao lista 3 testes"; fi
fi
printf 'export B_SSH_ALVO=a\nexport B_RAIZ_REMOTA=/abs\nexport B_ENV_REMOTO=a/b.env\nexport B_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
# --- contrato produtor/consumidor: o teste Rust grava limites, valores e gap com round-trip ({:e}), nunca com precisao fixa ---
RS="$AQUI/../../rust/moe-rt/tests/cache_integra.rs"
if [ -f "$RS" ] && ! grep -E '"(lim_cruzado_l2|lim_cruzado_abs|lim_dump_l2|lim_dump_abs|cruzado_l2_max|cruzado_abs_max|dump_l2_max|div_gap)"' "$RS" | grep -Eq '\{[^}]*:\.[0-9]'; then ok "cache_integra.rs grava limites, valores de corretude e gap sem precisao fixa"; else ko "cache_integra.rs usa precisao fixa em limite ou valor de corretude (ou o arquivo nao existe)"; fi
grep -q '"lim_cruzado_abs", format!("{:e}", lc.abs)' "$RS" && ok "cache_integra.rs: lim_cruzado_abs em formato round-trip" || ko "cache_integra.rs: lim_cruzado_abs fora do formato round-trip"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 cache_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/cache_integra-aaaa"; chmod +x "$T/deps1/cache_integra-aaaa"; : > "$T/deps1/cache_integra-aaaa.d"; : > "$T/deps1/cache_integra-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1 cache_integra"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/cache_integra-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/cache_integra-aaaa" "$T/deps2/cache_integra-aaaa"; cp "$T/deps1/cache_integra-aaaa" "$T/deps2/cache_integra-cccc"; chmod +x "$T/deps2"/cache_integra-*
blk "acha_binario $T/deps2 cache_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/cache_integra-nx"; blk "acha_binario $T/deps0 cache_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
blk "acha_binario $T/deps1 cache_copia_gpu || exit 2"; [ $? = 2 ] && ok "acha_binario: sem o binario do cache_copia_gpu recusa (cada alvo e procurado pelo proprio nome)" || ko "acha_binario cache_copia_gpu"
# tabelas_ok: resumo e passos com dados e o numero esperado de pedidos (um logits_hash por pedido, coluna 5 = campo)
mk_tab() {  # $1 = prefixo, $2 = pedidos, $3 = densa, $4 = experts, $5 = agrupamento, $6 = "sem-<campo>" (omite o campo geral), $7 = rascunho, $8 = fios, $9 = contagens
  printf 'a\tb\n1\t2\n' > "$1.passos.tsv"; printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$1.resumo.tsv"
  local i; for i in $(seq "$2"); do printf '%s\tp2\tref\t0\tlogits_hash\tabc\n' "$i" >> "$1.resumo.tsv"; done
  local par k c w
  for par in "chave_densa ${3-v2a}" "chave_experts ${4-v2a}" "chave_agrupamento ${5-grade}" "chave_rascunho ${7-ref}" "fios ${8-3}" "contagens ${9-6}" "vram_pico_processo 7516192768"; do
    k=${par% *}; [ "${6-}" = "sem-$k" ] || printf '0\tgeral\tgeral\t0\t%s\t%s\n' "$k" "${par#* }" >> "$1.resumo.tsv"
  done
  for c in p2 p4 p3; do for w in ref paralelo; do for f in pedir_ms_token cache_bytes_transferidos copia_bytes_ref copia_bytes_paralelo; do k="g1_${c}_${w}_$f"; [ "${6-}" = "sem-$k" ] || printf '0\tgeral\tgeral\t0\t%s\t1.5\n' "$k" >> "$1.resumo.tsv"; done; done; done; }
mk_tab "$T/tab6" 6; blk "tabelas_ok $T/tab6 6"; [ $? = 0 ] && ok "tabelas_ok: 6 pedidos esperados e presentes" || ko "tabelas_ok 6"
blk "tabelas_ok $T/tab6 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: numero de pedidos diferente recusa" || ko "tabelas_ok n"
mk_tab "$T/tab5" 5; blk "tabelas_ok $T/tab5 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: 5 de 6 pedidos recusa" || ko "tabelas_ok 5"
mk_tab "$T/tabv" 6; : > "$T/tabv.passos.tsv"; blk "tabelas_ok $T/tabv 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela vazia recusa" || ko "tabelas_ok vazia"
blk "tabelas_ok $T/nao-existe 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela ausente recusa" || ko "tabelas_ok ausente"
mk_tab "$T/tabd1" 6 v1; blk "tabelas_ok $T/tabd1 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_densa v1 recusa (o denso fica em v2a)" || ko "tabelas_ok chave_densa v1"
mk_tab "$T/tabds" 6; sed -i '/chave_densa/d' "$T/tabds.resumo.tsv"; blk "tabelas_ok $T/tabds 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem chave_densa recusa" || ko "tabelas_ok sem chave_densa"
mk_tab "$T/tabe1" 6 v2a v1; blk "tabelas_ok $T/tabe1 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_experts v1 recusa (os experts ficam em v2a)" || ko "tabelas_ok chave_experts v1"
mk_tab "$T/tabes" 6; sed -i '/chave_experts/d' "$T/tabes.resumo.tsv"; blk "tabelas_ok $T/tabes 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem chave_experts recusa" || ko "tabelas_ok sem chave_experts"
mk_tab "$T/tabdd" 6; printf '0\tgeral\tgeral\t0\tchave_densa\tv2a\n' >> "$T/tabdd.resumo.tsv"; blk "tabelas_ok $T/tabdd 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_densa duplicada recusa" || ko "tabelas_ok chave_densa dup"
mk_tab "$T/taba1" 6 v2a v2a ref; blk "tabelas_ok $T/taba1 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_agrupamento ref recusa (o agrupamento fica no padrao grade)" || ko "tabelas_ok chave_agrupamento ref"
mk_tab "$T/tabas" 6; sed -i '/chave_agrupamento/d' "$T/tabas.resumo.tsv"; blk "tabelas_ok $T/tabas 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem chave_agrupamento recusa" || ko "tabelas_ok sem chave_agrupamento"
mk_tab "$T/tabad" 6; printf '0\tgeral\tgeral\t0\tchave_agrupamento\tgrade\n' >> "$T/tabad.resumo.tsv"; blk "tabelas_ok $T/tabad 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_agrupamento duplicada recusa" || ko "tabelas_ok chave_agrupamento dup"
for k in g1_p2_ref_cache_bytes_transferidos g1_p4_paralelo_copia_bytes_ref g1_p3_paralelo_copia_bytes_paralelo g1_p3_ref_copia_bytes_ref fios contagens chave_rascunho g1_p2_ref_pedir_ms_token g1_p4_paralelo_pedir_ms_token g1_p3_ref_pedir_ms_token g1_p3_paralelo_pedir_ms_token; do mk_tab "$T/tabo-$k" 6 v2a v2a grade "sem-$k"; blk "tabelas_ok $T/tabo-$k 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem $k recusa" || ko "tabelas_ok sem $k"; done
mk_tab "$T/tabr1" 6 v2a v2a grade "" fixo; blk "tabelas_ok $T/tabr1 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave_rascunho fixo recusa (o rascunho fica em ref na unidade B)" || ko "tabelas_ok chave_rascunho fixo"
mk_tab "$T/tabf1" 6 v2a v2a grade "" ref 4; blk "tabelas_ok $T/tabf1 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: fios 4 recusa (congelado em 3)" || ko "tabelas_ok fios 4"
mk_tab "$T/tabc1" 6 v2a v2a grade "" ref 3 5; blk "tabelas_ok $T/tabc1 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: 5 contagens recusa (esperadas 6)" || ko "tabelas_ok contagens 5"
mk_tab "$T/tabvd" 6; printf '0\tgeral\tgeral\t0\tvram_pico_processo\t99\n' >> "$T/tabvd.resumo.tsv"; blk "tabelas_ok $T/tabvd 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: vram_pico_processo duplicado recusa" || ko "tabelas_ok vram dup"
mk_tab "$T/tabvs" 6 v2a v2a grade "sem-vram_pico_processo"; blk "tabelas_ok $T/tabvs 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem vram_pico_processo recusa" || ko "tabelas_ok sem vram"
mk_tab "$T/tabpx" 6; printf '999\tp2\tref\t0\t1\t1\t1\t1\n' >> "$T/tabpx.passos.tsv"; blk "tabelas_ok $T/tabpx 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido 999 nos passos recusa" || ko "tabelas_ok passos 999"
mk_tab "$T/tabp0" 6; printf '0\tp2\tref\t0\t1\t1\t1\t1\n' >> "$T/tabp0.passos.tsv"; blk "tabelas_ok $T/tabp0 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido 0 nos passos recusa" || ko "tabelas_ok passos 0"
mk_tab "$T/tabfd" 6; printf '0\tgeral\tgeral\t0\tfios\t3\n' >> "$T/tabfd.resumo.tsv"; blk "tabelas_ok $T/tabfd 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: fios duplicado recusa" || ko "tabelas_ok fios dup"
mk_tab "$T/tabgd" 6; printf '0\tgeral\tgeral\t0\tg1_p2_ref_pedir_ms_token\t1.5\n' >> "$T/tabgd.resumo.tsv"; blk "tabelas_ok $T/tabgd 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: contagem duplicada recusa" || ko "tabelas_ok contagem dup"
# unit_ok: a saida do cache_copia_gpu tem os 3 testes de GPU rodando e passando, sem IGNORADO
mk_unit() { printf '%b' "$2" > "$1"; }
mk_unit "$T/un-ok" 'running 3 tests\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-ok"; [ $? = 0 ] && ok "unit_ok: 3 testes passando passa" || ko "unit_ok completo"
mk_unit "$T/un-4" 'running 2 tests\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-4 || exit 2"; [ $? = 2 ] && ok "unit_ok: 2 testes recusa" || ko "unit_ok 4"
mk_unit "$T/un-f" 'running 3 tests\ntest result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-f || exit 2"; [ $? = 2 ] && ok "unit_ok: teste falho recusa" || ko "unit_ok falho"
mk_unit "$T/un-i" 'running 3 tests\nIGNORADO: LASTRO_GPU_TESTES=1 nao definida\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-i || exit 2"; [ $? = 2 ] && ok "unit_ok: IGNORADO em silencio recusa" || ko "unit_ok ignorado"
mk_unit "$T/un-n4" 'running 4 tests\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-n4 || exit 2"; [ $? = 2 ] && ok "unit_ok: running 4 com 3 passed recusa (a contagem anunciada e exata)" || ko "unit_ok running 4"
# o lancador da etapa de relato tambem tira LASTRO_CACHE e LASTRO_CACHE_FIOS herdados
sed -n '/^lanca_lastro_unit()/,/^}/p' "$AQUI/janela-b.sh" > "$T/unit-fn.txt"; grep -q -e '-u LASTRO_CACHE -u LASTRO_CACHE_FIOS' "$T/unit-fn.txt" && ok "lanca_lastro_unit remove LASTRO_CACHE e LASTRO_CACHE_FIOS herdados" || ko "lanca_lastro_unit sem o unset de LASTRO_CACHE*"
blk "unit_ok $T/nao-existe || exit 2"; [ $? = 2 ] && ok "unit_ok: saida ausente recusa" || ko "unit_ok ausente"
# analisador (sem GPU): autoteste
[ "$(python3 -I -c 'import tempfile; print(tempfile.gettempdir())')" = "$T" ] && ok "TMPDIR do teste aponta para a pasta tjb (nada vai para o /tmp do sistema)" || ko "TMPDIR do teste nao aponta para $T"
python3 -I "$AQUI/analisa-b.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-b.py autoteste" || ko "analisa-b autoteste: $(cat "$T/an.txt")"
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
validade() {  # $1 = cena, $2 = rc esperado, $3 = MOCKFALHA, $4 = estado esperado em validade-b.txt
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" SD="$T/sd-$1" rc; mkdir -p "$SD"; : > "$LOGF"; : > "$OUTF"
  printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$SD/b.resumo.tsv"; printf 'pedido\n' > "$SD/b.passos.tsv"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T SAIDAF=$SD MOCKFALHA=$3 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  [ "$rc" = "$2" ] && grep -qx "estado=$4" "$SD/validade-b.txt" && grep -q "^resumo_sha256=" "$SD/validade-b.txt" && grep -q "^passos_sha256=" "$SD/validade-b.txt" && ok "validade final ($1): rc=$rc, estado=$4" || ko "validade ($1): rc=$rc $(cat "$SD/validade-b.txt" 2>/dev/null)"
}
validade valida-ok 0 0 VALIDA
validade valida-cleanup 4 1 INVALIDA
validade valida-sem-veredito 0 0 INVALIDA
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-b.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-b.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-b.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-b.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" B_ENV="$T/b.env" B_SAIDA="$T/pf-exist" "$AQUI/janela-b.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" B_ENV="$T/b.env" B_SAIDA="$T/jn-exist" "$AQUI/janela-b.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-b.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-b.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" B_ENV="$T/b.env" B_SAIDA="$T/jn-novo" "$AQUI/janela-b.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-b.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-b.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-b.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-b.sh" 2>&1 | head -1 | grep -q "defina B_ENV" ) && ok "compila-b recusa sem B_ENV" || ko "compila sem env"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/A-FALSO"; mkdir -p "$PQ" "$R/qual-runs/G4D2-MODELO-GPU-20261115" "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115" "$R/rust/moe-rt/target/release/deps" "$E/dumps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-b.sh" "$PQ/janela-b.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"; printf 'a\tb\n' > "$R/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
  printf 'dump\n' > "$E/dumps/d.bin"; ( cd "$E/dumps" && sha256sum d.bin ) > "$PQ/DUMP-B.sha256"
  ( cd "$R" && sha256sum qual-runs/A-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport B_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/dumps" "$E/cuda" > "$E/b.env"
  cat > "$E/bin/nvidia-smi" <<'EON'
#!/usr/bin/env bash
case "$*" in
  *name,compute_cap*) echo "NVIDIA GeForce RTX 5090, 12.0, 32607";;
  *power.limit*) echo "575.00 W";;
  *query-compute-apps*) [ -e "$E2E_RODANDO" ] && [ -z "${E2E_SEM_I6:-}" ] && echo "123, /x/$(cat "$E2E_RODANDO")"; true;;
  *memory.used*) echo 400;;
esac
exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/cache_integra-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste; escreve as duas tabelas e o veredito conforme E2E_REPROVA; E2E_PEDIDOS = numero de pedidos escritos (padrao 21)
# so existe o teste real gpu_b_integra: --list lista um com esse nome e zero com qualquer outro; rodar outro nome nao executa nada (como o libtest, rc 0 sem tabelas)
if [ "${*: -1}" = --list ] || [[ " $* " == *" --list "* ]]; then [ "$1" = gpu_b_integra ] && echo "gpu_b_integra: test"; echo; echo "tests"; exit 0; fi
[ "$1" = gpu_b_integra ] || { echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out"; exit 0; }
echo cache_integra-fake > "$E2E_RODANDO"; sleep 2.2
p=$LASTRO_B_SAIDA; n=${E2E_PEDIDOS:-21}
printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$p.resumo.tsv"; for i in $(seq $n); do printf '%s\tp2\tref\t0\tlogits_hash\tabc\n' "$i" >> "$p.resumo.tsv"; done
printf '0\tgeral\tgeral\t0\tchave_densa\tv2a\n0\tgeral\tgeral\t0\tchave_experts\tv2a\n0\tgeral\tgeral\t0\tchave_agrupamento\tgrade\n0\tgeral\tgeral\t0\tchave_rascunho\tref\n0\tgeral\tgeral\t0\tfios\t3\n0\tgeral\tgeral\t0\tcontagens\t6\n0\tgeral\tgeral\t0\tvram_pico_processo\t7516192768\n' >> "$p.resumo.tsv"
for c in p2 p4 p3; do for w in ref paralelo; do for f in pedir_ms_token cache_bytes_transferidos copia_bytes_ref copia_bytes_paralelo; do printf '0\tgeral\tgeral\t0\tg1_%s_%s_%s\t1.5\n' "$c" "$w" "$f" >> "$p.resumo.tsv"; done; done; done
printf 'pedido\tcaso\tvia\tdescartado\tpasso\tms\tid\tmargem\n1\tp2\tref\t0\t0\tn/d\t1\t1.0\n' > "$p.passos.tsv"
rm -f "$E2E_RODANDO"
if [ -n "${E2E_REPROVA:-}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/cache_copia_gpu-fake" <<'EON'
#!/usr/bin/env bash
# cache_copia_gpu falso: imprime os 3 testes; E2E_UNIT_FALHA=1 = um falha (so relato); E2E_UNIT_IGNORADO=1 = IGNORADO em silencio
echo cache_copia_gpu-fake > "$E2E_RODANDO"; sleep 1.2
rm -f "$E2E_RODANDO"
echo "running 3 tests"
[ -z "${E2E_UNIT_IGNORADO:-}" ] || echo "IGNORADO: LASTRO_GPU_TESTES=1 nao definida"
if [ -n "${E2E_UNIT_FALHA:-}" ]; then echo "test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured"; exit 101; fi
echo "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured"; exit 0
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/cache_integra-fake" "$R/rust/moe-rt/target/release/deps/cache_copia_gpu-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/${JN:-janela-b.sh}" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/cache_integra-fake" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/cache_copia_gpu-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" B_ENV="$E/b.env" B_SAIDA="$S" "$@" "$PQ/${JN:-janela-b.sh}" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-b.log"
  }
  janela_falsa a
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "B veredito: VALIDO" "$JLOG" && grep -q "I6 B: processo cache_integra apareceu" "$JLOG" && ok "janela falsa: VALIDO, rc 0, I6 e tabelas conferidos" || ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"
  V="$E/saida-a/validade-b.txt"
  grep -qx "estado=VALIDA" "$V" && grep -qx "rc=0" "$V" && grep -qx "veredito=VALIDO" "$V" && grep -q "^resumo_sha256=$(sha256sum "$E/saida-a/b.resumo.tsv" | cut -d' ' -f1)$" "$V" && grep -q "^passos_sha256=$(sha256sum "$E/saida-a/b.passos.tsv" | cut -d' ' -f1)$" "$V" && tail -n 1 "$V" | grep -qx FIM-VALIDADE && ok "janela falsa: validade-b.txt VALIDA (rc 0, veredito VALIDO, hashes das duas tabelas)" || ko "validade a: $(cat "$V" 2>/dev/null)"
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  # regressao do P1 (parecer 272): o nome antigo do filtro lista zero e a janela recusa, sem rodar etapa nem produzir tabelas
  [ "$(grep -c '^TESTE_INTEGRA=gpu_b_integra$' "$AQUI/janela-b.sh")" = 1 ] && [ "$(grep -c 'gpu_cache_integra' "$AQUI/janela-b.sh")" = 0 ] && ok "janela-b.sh usa o filtro gpu_b_integra (o nome antigo nao aparece)" || ko "janela-b.sh: filtro do estagio de integracao"
  [ "$("$R/rust/moe-rt/target/release/deps/cache_integra-fake" gpu_cache_integra --exact --ignored --list | grep -c ': test$')" = 0 ] && [ "$("$R/rust/moe-rt/target/release/deps/cache_integra-fake" gpu_b_integra --exact --ignored --list | grep -c ': test$')" = 1 ] && ok "binario falso: --list tem um teste com o nome real e zero com o antigo" || ko "binario falso --list"
  sed 's/^TESTE_INTEGRA=gpu_b_integra$/TESTE_INTEGRA=gpu_cache_integra/' "$AQUI/janela-b.sh" > "$PQ/janela-b-antigo.sh"; chmod +x "$PQ/janela-b-antigo.sh"
  JN=janela-b-antigo.sh janela_falsa nomeantigo
  [ "$(cat "$E/rc-$$.txt")" != 0 ] && grep -q "o filtro gpu_cache_integra lista 0 testes" "$E/out-$$.txt" "$E/saida-nomeantigo/janela-b.log" 2>/dev/null && [ ! -e "$E/saida-nomeantigo/b.resumo.tsv" ] && ok "janela com o nome antigo: o filtro lista 0 testes e a janela recusa sem rodar o estagio" || ko "janela k (nome antigo): rc=$(cat "$E/rc-$$.txt") $(tail -n 4 "$E/out-$$.txt")"
  janela_falsa b E2E_REPROVA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "B veredito: REPROVA" "$JLOG" && ok "janela falsa: REPROVA, rc 3" || ko "janela falsa b: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-b/validade-b.txt" && grep -qx "rc=3" "$E/saida-b/validade-b.txt" && grep -qx "veredito=REPROVA" "$E/saida-b/validade-b.txt" && ok "validade: REPROVA = INVALIDA com veredito=REPROVA" || ko "validade b: $(cat "$E/saida-b/validade-b.txt" 2>/dev/null)"
  janela_falsa c E2E_SEM_I6=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "B veredito: SEM PROVA" "$JLOG" && ok "janela falsa: sem I6 (processo ausente da lista) = SEM PROVA" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-c/validade-b.txt" && ok "validade: I6 ausente = INVALIDA" || ko "validade c: $(cat "$E/saida-c/validade-b.txt" 2>/dev/null)"
  janela_falsa g E2E_PEDIDOS=20
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "nao tem os 21 pedidos" "$JLOG" && grep -q "B veredito: SEM PROVA" "$JLOG" && ok "janela falsa: so 20 de 21 pedidos = SEM PROVA" || ko "janela falsa g: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-g/validade-b.txt" && ok "validade: 20 pedidos = INVALIDA" || ko "validade g: $(cat "$E/saida-g/validade-b.txt" 2>/dev/null)"
  janela_falsa d B_TETO=70
  grep -q "teto unico 70 s" "$JLOG" && grep -q "B veredito" "$JLOG" && ok "janela falsa: teto unico menor e aceito" || ko "janela falsa d"
    grep -q "B unit veredito: VALIDO" "$JLOG" && grep -qx "unit=VALIDO" "$V" && ok "janela falsa: testes de GPU do cache_copia_gpu VALIDOS registrados na validade (unit=VALIDO)" || ko "janela falsa a: unit ($(grep -c . "$V") linhas na validade)"
  janela_falsa h E2E_UNIT_FALHA=1
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -qx "estado=VALIDA" "$E/saida-h/validade-b.txt" && grep -qx "veredito=VALIDO" "$E/saida-h/validade-b.txt" && grep -qx "unit=FALHOU" "$E/saida-h/validade-b.txt" && ok "janela falsa: falha do cache_copia_gpu e so relato (rc 0, estado=VALIDA, unit=FALHOU)" || ko "janela falsa h (rc=$(cat "$E/rc-$$.txt")): $(cat "$E/saida-h/validade-b.txt" 2>/dev/null)"
  janela_falsa i E2E_UNIT_IGNORADO=1
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -qx "estado=VALIDA" "$E/saida-i/validade-b.txt" && grep -qx "unit=FALHOU" "$E/saida-i/validade-b.txt" && ok "janela falsa: cache_copia_gpu com IGNORADO = unit=FALHOU, a etapa que decide segue VALIDA" || ko "janela falsa i (rc=$(cat "$E/rc-$$.txt")): $(cat "$E/saida-i/validade-b.txt" 2>/dev/null)"
  printf "adulterado\n" >> "$E/dumps/d.bin"
  janela_falsa k
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "nao conferem com DUMP-B.sha256" "$JLOG" && ok "janela: dump adulterado recusa (DUMP-B.sha256)" || ko "janela dump adulterado (rc=$(cat "$E/rc-$$.txt"))"
  printf "dump\n" > "$E/dumps/d.bin"
  janela_falsa j E2E_REPROVA=1
  grep -q "== B testes de GPU do cache_copia_gpu" "$E/saida-j/janela-b.log" && ok "janela falsa: o cache_copia_gpu roda mesmo depois de REPROVA da etapa que decide (so relato)" || ko "janela falsa j: cache_copia_gpu nao rodou"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-e"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-b.sh" | cut -d' ' -f1; echo 0000; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" B_ENV="$E/b.env" B_SAIDA="$S" "$PQ/janela-b.sh" janela > "$E/out-e.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-b.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa f
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-b: OK" || { echo "test-janela-b: $F falha(s)"; exit 1; }
