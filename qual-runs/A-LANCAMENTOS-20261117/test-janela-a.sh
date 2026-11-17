#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-a.sh e do wrapper lanca-a.sh (com ssh falso). Usa so arquivos novos em mktemp -d; nao apaga nada.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-a.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-a.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="at-$$-$RANDOM-$(date +%s%N)"; export ATEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "ATEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
}
mata_orfaos() { local p; for p in $(orfaos); do kill -KILL "$p" 2>/dev/null; done; sleep 0.3; }
trap mata_orfaos EXIT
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
printf '123, /x/rascunho_integra-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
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
# janela-a.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-a.sh" preflight 2>&1 | head -1 | grep -q "defina A_ENV" ) && ok "janela-a recusa sem A_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/a.env"
( env -i PATH="$PATH" HOME="$HOME" A_ENV="$T/a.env" A_SAIDA="$T/s1" A_TETO=9999 "$AQUI/janela-a.sh" preflight 2>&1 | grep -q "A_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" A_ENV="$T/a.env" A_SAIDA="$T/s2" A_TETO=901 "$AQUI/janela-a.sh" preflight 2>&1 | grep -q "A_TETO invalido" ) && ok "teto 901 (acima de 900) recusa" || ko "teto 901"
( env -i PATH="$PATH" HOME="$HOME" A_ENV="$T/a.env" A_SAIDA="$T/s3" "$AQUI/janela-a.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; exit 0'
printf 'export A_SSH_ALVO=alvo-ficticio\nexport A_RAIZ_REMOTA=a\nexport A_ENV_REMOTO=a/a.env\nexport A_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
TAR_FAKE="$T/pacote.tar" LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" A_LOCAL_ENV="$T/local.env" "$AQUI/lanca-a.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 780 -- env A_ENV=" "$T/ssh.log" && grep -q "janela-a.sh preflight" "$T/ssh.log" && grep -q "compila-a.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-a --dry-run monta preflight e envelope com teto 780, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
printf 'export A_SSH_ALVO=a\nexport A_RAIZ_REMOTA=/abs\nexport A_ENV_REMOTO=a/a.env\nexport A_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
A_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-a.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-a recusa caminho remoto absoluto" || ko "lanca caminho"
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
cena "TERM do envelope no grupo: teste e descendente nao sobrevivem" $((MB+1)) 300 "sleep $((MB+1)) & sleep $((MB+1))" term "" 2>> "$T/err-cenas.txt"
cena "KILL direto no grupo do envelope: teste e descendente nao sobrevivem" $((MB+2)) 300 "sleep $((MB+2)) & sleep $((MB+2))" kill "" 2>> "$T/err-cenas.txt"
cena "teto externo (timeout do envelope): nada sobrevive" $((MB+3)) 300 "sleep $((MB+3)) & sleep $((MB+3))" teto "" 2>> "$T/err-cenas.txt"
cena "HUP no roteiro: nada sobrevive" $((MB+4)) 300 "sleep $((MB+4)) & sleep $((MB+4))" hup "" 2>> "$T/err-cenas.txt"
cena "timeout normal da etapa: rc 124 e nada sobrevive" $((MB+5)) 2 "sleep $((MB+5)) & sleep $((MB+5))" nada 124 2>> "$T/err-cenas.txt"
cena "conclusao com rc 0" $((MB+6)) 300 "exit 0" nada 0 2>> "$T/err-cenas.txt"
cena "descendente que sobra depois do fim do teste e morto" $((MB+7)) 300 "sleep $((MB+7)) & sleep 1.2; exit 0" nada 0 2>> "$T/err-cenas.txt"
# --- pasta de dumps personalizada chega ao teste do Lastro; override herdado sai ---
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} GEMV=${LASTRO_GEMV-removido} GEMVE=${LASTRO_GEMV_EXPERT-removido} GRADE=${LASTRO_EXPERTS_GRADE-removido} RAS=${LASTRO_RASCUNHO-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"; echo "S=${LASTRO_A_SAIDA-ausente} G4ES=${LASTRO_G4E_SAIDA-removido} G6S=${LASTRO_G6_SAIDA-removido} ARGS=$*" > "$ENVF.2"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 LASTRO_G4E_SAIDA=/herdada LASTRO_GEMV=v2a LASTRO_GEMV_EXPERT=v2a LASTRO_EXPERTS_GRADE=grade LASTRO_RASCUNHO=fixo LASTRO_G6_SAIDA=/herdada6 LASTRO_A_SAIDA=/herdada9 HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_a_integra "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido GEMV=removido GEMVE=removido GRADE=removido RAS=removido ARG=gpu_a_integra BASE=3145728" ] && ok "teste recebe a pasta de dumps conferida; G1_DUMP_P2, CTX, LASTRO_GEMV, LASTRO_GEMV_EXPERT, LASTRO_EXPERTS_GRADE e LASTRO_RASCUNHO herdados removidos" || ko "ambiente do teste: $(cat "$T/env-visto.txt" 2>/dev/null)"
[ "$(cat "$T/env-visto.txt.2" 2>/dev/null)" = "S=$T/pref G4ES=removido G6S=removido ARGS=gpu_a_integra --exact --ignored --nocapture --test-threads=1" ] && ok "teste recebe LASTRO_A_SAIDA, --exact e --ignored; saidas herdadas removidas" || ko "saida/argumentos do teste: $(cat "$T/env-visto.txt.2" 2>/dev/null)"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-a.sh" 2>&1 | head -1 | grep -q "defina A_ENV" ) && ok "compila-a recusa sem A_ENV" || ko "compila sem env"
# --- o preflight do compila-a.sh: cada etapa exige o numero EXATO de testes (zero testes nunca passa) e a linha esperada; os filtros do cubin sao um unico #[test] real ---
TCD=$(sed -n 's/^TESTE_CUBIN_DENSO=//p' "$AQUI/compila-a.sh"); TCG=$(sed -n 's/^TESTE_CUBIN_GRADE=//p' "$AQUI/compila-a.sh")
MB8="$AQUI/../../rust/moe-rt/tests/microbench_g8.rs"; MB13="$AQUI/../../rust/moe-rt/tests/microbench_g13.rs"
[ -n "$TCD" ] && [ "$(grep -c "^fn $TCD()" "$MB8")" = 1 ] && [ "$(grep -B1 "^fn $TCD()" "$MB8" | grep -c '^#\[test\]')" = 1 ] && ok "compila-a: o TESTE_CUBIN_DENSO ($TCD) e exatamente um #[test] do microbench_g8" || ko "compila-a: TESTE_CUBIN_DENSO '$TCD' nao e um unico #[test] do microbench_g8"
[ -n "$TCG" ] && [ "$(grep -c "^fn $TCG()" "$MB13")" = 1 ] && [ "$(grep -B1 "^fn $TCG()" "$MB13" | grep -c '^#\[test\]')" = 1 ] && ok "compila-a: o TESTE_CUBIN_GRADE ($TCG) e exatamente um #[test] do microbench_g13" || ko "compila-a: TESTE_CUBIN_GRADE '$TCG' nao e um unico #[test] do microbench_g13"
grep -q '^exige "testes do despacho" 7 7 "" --lib gemv_despacho$' "$AQUI/compila-a.sh" && grep -q '^exige "testes do rascunho (chave, contagem, copias)" 7 7 "" --lib rascunho_fixo$' "$AQUI/compila-a.sh" && grep -q '^exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade$' "$AQUI/compila-a.sh" && grep -q '^exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests$' "$AQUI/compila-a.sh" && grep -q '^exige "testes puros do rascunho_integra" 20 17 "" --test rascunho_integra$' "$AQUI/compila-a.sh" && grep -q '^exige "testes puros do rascunho_gpu" 6 1 "" --test rascunho_gpu$' "$AQUI/compila-a.sh" && grep -q 'cubin ok: 9 " --test microbench_g8 "$TESTE_CUBIN_DENSO" -- --exact --nocapture$' "$AQUI/compila-a.sh" && grep -q 'cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN_GRADE" -- --exact --nocapture$' "$AQUI/compila-a.sh" && ok "compila-a: as etapas (despacho 7, rascunho 7, agrupamento 13, moe_gpu 5, rascunho_integra 17, rascunho_gpu 1, cubins) exigem a contagem exata" || ko "compila-a: etapas sem a contagem exata"
grep -q '^  \[ "\$n" = 1 \] || { echo "FALHA: esperado exatamente um binario \$alvo-<hash>, achei \$n"; exit 3; }$' "$AQUI/compila-a.sh" && grep -q '^for alvo in rascunho_integra rascunho_gpu; do$' "$AQUI/compila-a.sh" && ok "compila-a: exige exatamente um binario de rascunho_integra e um de rascunho_gpu" || ko "compila-a: sem a checagem de binario unico"
grep -q 'LASTRO_EXIGE_TILEIRAS=1' "$AQUI/compila-a.sh" && ok "compila-a exige o tileiras" || ko "compila-a sem LASTRO_EXIGE_TILEIRAS"
mkdir -p "$T/fcargo"; printf '#!/bin/sh\ncat "$FAKE_SAIDA"; exit ${FAKE_RC:-0}\n' > "$T/fcargo/cargo"; chmod +x "$T/fcargo/cargo"
sed -n '/^exige() {/,/^}/p' "$AQUI/compila-a.sh" > "$T/exige.sh"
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

# --- pacote do lanca-a (capturado pelo ssh falso): cobre CADA entrada do CONGELADO, sem sobra; arvore de destino nova e com versoes antigas; manifesto confere antes de compilar ---
RAIZ10=$(cd "$AQUI/../.." && pwd)
PASTA10=$(basename "$AQUI")
{ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA10/CONGELADO.sha256"; } | sort -u > "$T/manifesto.txt"
if [ -s "$T/pacote.tar" ]; then tar -tf "$T/pacote.tar" | grep -v '/$' | sort -u > "$T/membros.txt"; else : > "$T/membros.txt"; fi
comm -23 "$T/manifesto.txt" "$T/membros.txt" > "$T/faltam.txt"; comm -13 "$T/manifesto.txt" "$T/membros.txt" > "$T/sobram.txt"
[ -s "$T/manifesto.txt" ] && [ ! -s "$T/faltam.txt" ] && ok "pacote do lanca-a cobre TODAS as entradas do CONGELADO (e leva o proprio manifesto): $(wc -l < "$T/manifesto.txt") arquivos" || ko "pacote do lanca-a nao cobre o CONGELADO; faltam: $(head -3 "$T/faltam.txt" | tr '\n' ' ')"
[ ! -s "$T/sobram.txt" ] && ok "pacote do lanca-a nao leva nada fora do CONGELADO" || ko "pacote do lanca-a leva fora do CONGELADO: $(head -3 "$T/sobram.txt" | tr '\n' ' ')"
grep -Eq 'tar -C [^ ]+ -xmf -' "$T/ssh.log" && ok "lanca-a: a extracao remota usa tar -xmf (substitui versoes antigas, nao as preserva)" || ko "lanca: extracao remota sem -xmf: $(grep -c . "$T/ssh.log") linhas no ssh.log"
transporta() {  # $1 = destino; $2 = antigo: pre-popula versoes antigas de arquivos que o manifesto exige (o tar -xm substitui)
  local D=$1 f; mkdir -p "$D"
  if [ "${2:-}" = antigo ]; then
    for f in qual-runs/$PASTA10/janela-a.sh qual-runs/$PASTA10/compila-a.sh rust/moe-rt/src/lib.rs; do mkdir -p "$D/$(dirname "$f")"; echo antigo > "$D/$f"; done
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
# compilacao real do pacote extraido em destino NOVO (sem GPU; target em ~/.cache; moe-monitor e dependencia de preparacao, ligada do repositorio local): A_SEM_COMPILACAO=1 pula (so os mutantes)
if [ "${A_SEM_COMPILACAO:-}" != 1 ]; then
  ln -s "$RAIZ10/rust/moe-monitor" "$T/dest-novo/rust/moe-monitor" 2>/dev/null
  ( cd "$T/dest-novo/rust/moe-rt" && export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/a-pacote" CUDA_VISIBLE_DEVICES= && cargo test --release --offline --lib --no-run && cargo test --release --offline --no-run --test rascunho_integra --test microbench_g13 ) > "$T/cargo-pacote.txt" 2>&1 && ok "compilacao dos testes (lib e rascunho_integra) no destino extraido do pacote, sem GPU" || ko "compilacao do pacote em destino novo: $(grep -E '^error' "$T/cargo-pacote.txt" | head -3 | tr '\n' ';')"
else
  echo "pulado: compilacao do pacote (A_SEM_COMPILACAO=1)"
fi
# o binario REAL (so --list, sem GPU): o filtro da janela lista exatamente um teste; o nome antigo lista zero
if [ "${A_SEM_COMPILACAO:-}" != 1 ]; then
  BREAL=$(ls -t "${HOME:?}"/.cache/cargo-target/a-pacote/release/deps/rascunho_integra-* 2>/dev/null | grep -v '\.d$' | head -1)
  TJ=$(sed -n 's/^TESTE_INTEGRA=//p' "$AQUI/janela-a.sh")
  if [ -x "$BREAL" ] && [ -n "$TJ" ] && [ "$(CUDA_VISIBLE_DEVICES= "$BREAL" "$TJ" --exact --ignored --list 2>/dev/null | grep -c ': test$')" = 1 ] && [ "$(CUDA_VISIBLE_DEVICES= "$BREAL" gpu_rascunho_integra --exact --ignored --list 2>/dev/null | grep -c ': test$')" = 0 ]; then ok "binario real rascunho_integra: o filtro da janela ($TJ) lista exatamente 1 teste e o nome antigo lista 0"; else ko "binario real: --list do filtro da janela ($TJ)"; fi
fi
printf 'export A_SSH_ALVO=a\nexport A_RAIZ_REMOTA=/abs\nexport A_ENV_REMOTO=a/a.env\nexport A_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
# --- contrato produtor/consumidor: o teste Rust grava limites, valores e gap com round-trip ({:e}), nunca com precisao fixa ---
RS="$AQUI/../../rust/moe-rt/tests/rascunho_integra.rs"
if [ -f "$RS" ] && ! grep -E '"(lim_cruzado_l2|lim_cruzado_abs|lim_dump_l2|lim_dump_abs|cruzado_l2_max|cruzado_abs_max|dump_l2_max|div_gap)"' "$RS" | grep -Eq '\{[^}]*:\.[0-9]'; then ok "rascunho_integra.rs grava limites, valores de corretude e gap sem precisao fixa"; else ko "rascunho_integra.rs usa precisao fixa em limite ou valor de corretude (ou o arquivo nao existe)"; fi
grep -q '"lim_cruzado_abs", format!("{:e}", lc.abs)' "$RS" && ok "rascunho_integra.rs: lim_cruzado_abs em formato round-trip" || ko "rascunho_integra.rs: lim_cruzado_abs fora do formato round-trip"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 rascunho_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/rascunho_integra-aaaa"; chmod +x "$T/deps1/rascunho_integra-aaaa"; : > "$T/deps1/rascunho_integra-aaaa.d"; : > "$T/deps1/rascunho_integra-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1 rascunho_integra"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/rascunho_integra-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/rascunho_integra-aaaa" "$T/deps2/rascunho_integra-aaaa"; cp "$T/deps1/rascunho_integra-aaaa" "$T/deps2/rascunho_integra-cccc"; chmod +x "$T/deps2"/rascunho_integra-*
blk "acha_binario $T/deps2 rascunho_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/rascunho_integra-nx"; blk "acha_binario $T/deps0 rascunho_integra || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
blk "acha_binario $T/deps1 rascunho_gpu || exit 2"; [ $? = 2 ] && ok "acha_binario: sem o binario do rascunho_gpu recusa (cada alvo e procurado pelo proprio nome)" || ko "acha_binario rascunho_gpu"
# tabelas_ok: resumo e passos com dados e o numero esperado de pedidos (um logits_hash por pedido, coluna 5 = campo)
mk_tab() { printf 'a\tb\n1\t2\n' > "$1.passos.tsv"; printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$1.resumo.tsv"
  local i; for i in $(seq "$2"); do printf '%s\tp2\tref\t0\tlogits_hash\tabc\n' "$i" >> "$1.resumo.tsv"; done
  printf '0\tgeral\tgeral\t0\tchave_densa\t%s\n' "${3-v2a}" >> "$1.resumo.tsv"; printf '0\tgeral\tgeral\t0\tchave_experts\t%s\n' "${4-v2a}" >> "$1.resumo.tsv"
  printf '0\tgeral\tgeral\t0\tchave_agrupamento\t%s\n' "${5-grade}" >> "$1.resumo.tsv"
  local k; for k in ops_tokens ops_ref_kernel ops_ref_aloca ops_ref_sobe ops_ref_baixa ops_ref_sync ops_fixo_kernel ops_fixo_aloca ops_fixo_sobe ops_fixo_baixa ops_fixo_sync; do [ "${6-}" = "sem-$k" ] || printf '0\tgeral\tgeral\t0\t%s\t1\n' "$k" >> "$1.resumo.tsv"; done; }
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
for k in ops_tokens ops_ref_kernel ops_ref_aloca ops_fixo_aloca ops_fixo_sync; do mk_tab "$T/tabo-$k" 6 v2a v2a grade "sem-$k"; blk "tabelas_ok $T/tabo-$k 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem $k recusa" || ko "tabelas_ok sem $k"; done
mk_tab "$T/tabod" 6; printf '0\tgeral\tgeral\t0\tops_fixo_aloca\t0\n' >> "$T/tabod.resumo.tsv"; blk "tabelas_ok $T/tabod 6 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: ops_fixo_aloca duplicado recusa" || ko "tabelas_ok ops dup"
# unit_ok: a saida do rascunho_gpu tem os 5 testes de GPU rodando e passando, sem IGNORADO
mk_unit() { printf '%b' "$2" > "$1"; }
mk_unit "$T/un-ok" 'running 5 tests\ntest result: ok. 5 passed; 0 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-ok"; [ $? = 0 ] && ok "unit_ok: 5 testes passando passa" || ko "unit_ok completo"
mk_unit "$T/un-4" 'running 4 tests\ntest result: ok. 4 passed; 0 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-4 || exit 2"; [ $? = 2 ] && ok "unit_ok: 4 testes recusa" || ko "unit_ok 4"
mk_unit "$T/un-f" 'running 5 tests\ntest result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-f || exit 2"; [ $? = 2 ] && ok "unit_ok: teste falho recusa" || ko "unit_ok falho"
mk_unit "$T/un-i" 'running 5 tests\nIGNORADO: LASTRO_GPU_TESTES=1 nao definida\ntest result: ok. 5 passed; 0 failed; 0 ignored; 0 measured\n'; blk "unit_ok $T/un-i || exit 2"; [ $? = 2 ] && ok "unit_ok: IGNORADO em silencio recusa" || ko "unit_ok ignorado"
blk "unit_ok $T/nao-existe || exit 2"; [ $? = 2 ] && ok "unit_ok: saida ausente recusa" || ko "unit_ok ausente"
# analisador (sem GPU): autoteste
python3 -I "$AQUI/analisa-a.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-a.py autoteste" || ko "analisa-a autoteste: $(cat "$T/an.txt")"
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
validade() {  # $1 = cena, $2 = rc esperado, $3 = MOCKFALHA, $4 = estado esperado em validade-a.txt
  local LOGF="$T/log-$1.txt" OUTF="$T/out-$1.txt" SD="$T/sd-$1" rc; mkdir -p "$SD"; : > "$LOGF"; : > "$OUTF"
  printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$SD/a.resumo.tsv"; printf 'pedido\n' > "$SD/a.passos.tsv"
  CENA=$1 LOGF=$LOGF OUTF=$OUTF T2=$T SAIDAF=$SD MOCKFALHA=$3 bash "$T/hf.sh" 2>> "$T/err-cenas.txt"; rc=$?
  [ "$rc" = "$2" ] && grep -qx "estado=$4" "$SD/validade-a.txt" && grep -q "^resumo_sha256=" "$SD/validade-a.txt" && grep -q "^passos_sha256=" "$SD/validade-a.txt" && ok "validade final ($1): rc=$rc, estado=$4" || ko "validade ($1): rc=$rc $(cat "$SD/validade-a.txt" 2>/dev/null)"
}
validade valida-ok 0 0 VALIDA
validade valida-cleanup 4 1 INVALIDA
validade valida-sem-veredito 0 0 INVALIDA
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-a.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-a.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-a.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-a.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" A_ENV="$T/a.env" A_SAIDA="$T/pf-exist" "$AQUI/janela-a.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" A_ENV="$T/a.env" A_SAIDA="$T/jn-exist" "$AQUI/janela-a.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-a.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-a.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" A_ENV="$T/a.env" A_SAIDA="$T/jn-novo" "$AQUI/janela-a.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-a.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-a.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-a.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-a.sh" 2>&1 | head -1 | grep -q "defina A_ENV" ) && ok "compila-a recusa sem A_ENV" || ko "compila sem env"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/A-FALSO"; mkdir -p "$PQ" "$R/qual-runs/G4D2-MODELO-GPU-20261115" "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115" "$R/rust/moe-rt/target/release/deps" "$E/dumps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-a.sh" "$PQ/janela-a.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"; printf 'a\tb\n' > "$R/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
  printf 'dump\n' > "$E/dumps/d.bin"; ( cd "$E/dumps" && sha256sum d.bin ) > "$PQ/DUMP-A.sha256"
  ( cd "$R" && sha256sum qual-runs/A-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport A_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/dumps" "$E/cuda" > "$E/a.env"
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
  cat > "$R/rust/moe-rt/target/release/deps/rascunho_integra-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste; escreve as duas tabelas e o veredito conforme E2E_REPROVA; E2E_PEDIDOS = numero de pedidos escritos (padrao 21)
# so existe o teste real gpu_a_integra: --list lista um com esse nome e zero com qualquer outro; rodar outro nome nao executa nada (como o libtest, rc 0 sem tabelas)
if [ "${*: -1}" = --list ] || [[ " $* " == *" --list "* ]]; then [ "$1" = gpu_a_integra ] && echo "gpu_a_integra: test"; echo; echo "tests"; exit 0; fi
[ "$1" = gpu_a_integra ] || { echo "running 0 tests"; echo "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out"; exit 0; }
echo rascunho_integra-fake > "$E2E_RODANDO"; sleep 2.2
p=$LASTRO_A_SAIDA; n=${E2E_PEDIDOS:-21}
printf 'pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n' > "$p.resumo.tsv"; for i in $(seq $n); do printf '%s\tp2\tref\t0\tlogits_hash\tabc\n' "$i" >> "$p.resumo.tsv"; done
printf '0\tgeral\tgeral\t0\tchave_densa\tv2a\n0\tgeral\tgeral\t0\tchave_experts\tv2a\n0\tgeral\tgeral\t0\tchave_agrupamento\tgrade\n' >> "$p.resumo.tsv"
for k in ops_tokens ops_ref_kernel ops_ref_aloca ops_ref_sobe ops_ref_baixa ops_ref_sync ops_fixo_kernel ops_fixo_aloca ops_fixo_sobe ops_fixo_baixa ops_fixo_sync; do printf '0\tgeral\tgeral\t0\t%s\t1\n' "$k" >> "$p.resumo.tsv"; done
printf 'pedido\tcaso\tvia\tdescartado\tpasso\tms\tid\tmargem\n1\tp2\tref\t0\t0\tn/d\t1\t1.0\n' > "$p.passos.tsv"
rm -f "$E2E_RODANDO"
if [ -n "${E2E_REPROVA:-}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/rascunho_gpu-fake" <<'EON'
#!/usr/bin/env bash
# rascunho_gpu falso: imprime os 5 testes; E2E_UNIT_FALHA=1 = um falha (so relato); E2E_UNIT_IGNORADO=1 = IGNORADO em silencio
echo rascunho_gpu-fake > "$E2E_RODANDO"; sleep 1.2
rm -f "$E2E_RODANDO"
echo "running 5 tests"
[ -z "${E2E_UNIT_IGNORADO:-}" ] || echo "IGNORADO: LASTRO_GPU_TESTES=1 nao definida"
if [ -n "${E2E_UNIT_FALHA:-}" ]; then echo "test result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured"; exit 101; fi
echo "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured"; exit 0
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/rascunho_integra-fake" "$R/rust/moe-rt/target/release/deps/rascunho_gpu-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/${JN:-janela-a.sh}" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/rascunho_integra-fake" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/rascunho_gpu-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" A_ENV="$E/a.env" A_SAIDA="$S" "$@" "$PQ/${JN:-janela-a.sh}" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-a.log"
  }
  janela_falsa a
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "A veredito: VALIDO" "$JLOG" && grep -q "I6 A: processo rascunho_integra apareceu" "$JLOG" && ok "janela falsa: VALIDO, rc 0, I6 e tabelas conferidos" || ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"
  V="$E/saida-a/validade-a.txt"
  grep -qx "estado=VALIDA" "$V" && grep -qx "rc=0" "$V" && grep -qx "veredito=VALIDO" "$V" && grep -q "^resumo_sha256=$(sha256sum "$E/saida-a/a.resumo.tsv" | cut -d' ' -f1)$" "$V" && grep -q "^passos_sha256=$(sha256sum "$E/saida-a/a.passos.tsv" | cut -d' ' -f1)$" "$V" && tail -n 1 "$V" | grep -qx FIM-VALIDADE && ok "janela falsa: validade-a.txt VALIDA (rc 0, veredito VALIDO, hashes das duas tabelas)" || ko "validade a: $(cat "$V" 2>/dev/null)"
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  # regressao do P1 (parecer 272): o nome antigo do filtro lista zero e a janela recusa, sem rodar etapa nem produzir tabelas
  [ "$(grep -c '^TESTE_INTEGRA=gpu_a_integra$' "$AQUI/janela-a.sh")" = 1 ] && [ "$(grep -c 'gpu_rascunho_integra' "$AQUI/janela-a.sh")" = 0 ] && ok "janela-a.sh usa o filtro gpu_a_integra (o nome antigo nao aparece)" || ko "janela-a.sh: filtro do estagio de integracao"
  [ "$("$R/rust/moe-rt/target/release/deps/rascunho_integra-fake" gpu_rascunho_integra --exact --ignored --list | grep -c ': test$')" = 0 ] && [ "$("$R/rust/moe-rt/target/release/deps/rascunho_integra-fake" gpu_a_integra --exact --ignored --list | grep -c ': test$')" = 1 ] && ok "binario falso: --list tem um teste com o nome real e zero com o antigo" || ko "binario falso --list"
  sed 's/^TESTE_INTEGRA=gpu_a_integra$/TESTE_INTEGRA=gpu_rascunho_integra/' "$AQUI/janela-a.sh" > "$PQ/janela-a-antigo.sh"; chmod +x "$PQ/janela-a-antigo.sh"
  JN=janela-a-antigo.sh janela_falsa nomeantigo
  [ "$(cat "$E/rc-$$.txt")" != 0 ] && grep -q "o filtro gpu_rascunho_integra lista 0 testes" "$E/out-$$.txt" "$E/saida-nomeantigo/janela-a.log" 2>/dev/null && [ ! -e "$E/saida-nomeantigo/a.resumo.tsv" ] && ok "janela com o nome antigo: o filtro lista 0 testes e a janela recusa sem rodar o estagio" || ko "janela k (nome antigo): rc=$(cat "$E/rc-$$.txt") $(tail -n 4 "$E/out-$$.txt")"
  janela_falsa b E2E_REPROVA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "A veredito: REPROVA" "$JLOG" && ok "janela falsa: REPROVA, rc 3" || ko "janela falsa b: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-b/validade-a.txt" && grep -qx "rc=3" "$E/saida-b/validade-a.txt" && grep -qx "veredito=REPROVA" "$E/saida-b/validade-a.txt" && ok "validade: REPROVA = INVALIDA com veredito=REPROVA" || ko "validade b: $(cat "$E/saida-b/validade-a.txt" 2>/dev/null)"
  janela_falsa c E2E_SEM_I6=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "A veredito: SEM PROVA" "$JLOG" && ok "janela falsa: sem I6 (processo ausente da lista) = SEM PROVA" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-c/validade-a.txt" && ok "validade: I6 ausente = INVALIDA" || ko "validade c: $(cat "$E/saida-c/validade-a.txt" 2>/dev/null)"
  janela_falsa g E2E_PEDIDOS=20
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "nao tem os 21 pedidos" "$JLOG" && grep -q "A veredito: SEM PROVA" "$JLOG" && ok "janela falsa: so 20 de 21 pedidos = SEM PROVA" || ko "janela falsa g: $(tail -n 8 "$JLOG" 2>/dev/null)"
  grep -qx "estado=INVALIDA" "$E/saida-g/validade-a.txt" && ok "validade: 20 pedidos = INVALIDA" || ko "validade g: $(cat "$E/saida-g/validade-a.txt" 2>/dev/null)"
  janela_falsa d A_TETO=70
  grep -q "teto unico 70 s" "$JLOG" && grep -q "A veredito" "$JLOG" && ok "janela falsa: teto unico menor e aceito" || ko "janela falsa d"
    grep -q "A unit veredito: VALIDO" "$JLOG" && grep -qx "unit=VALIDO" "$V" && ok "janela falsa: testes de GPU do rascunho_gpu VALIDOS registrados na validade (unit=VALIDO)" || ko "janela falsa a: unit ($(grep -c . "$V") linhas na validade)"
  janela_falsa h E2E_UNIT_FALHA=1
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -qx "estado=VALIDA" "$E/saida-h/validade-a.txt" && grep -qx "veredito=VALIDO" "$E/saida-h/validade-a.txt" && grep -qx "unit=FALHOU" "$E/saida-h/validade-a.txt" && ok "janela falsa: falha do rascunho_gpu e so relato (rc 0, estado=VALIDA, unit=FALHOU)" || ko "janela falsa h (rc=$(cat "$E/rc-$$.txt")): $(cat "$E/saida-h/validade-a.txt" 2>/dev/null)"
  janela_falsa i E2E_UNIT_IGNORADO=1
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -qx "estado=VALIDA" "$E/saida-i/validade-a.txt" && grep -qx "unit=FALHOU" "$E/saida-i/validade-a.txt" && ok "janela falsa: rascunho_gpu com IGNORADO = unit=FALHOU, a etapa que decide segue VALIDA" || ko "janela falsa i (rc=$(cat "$E/rc-$$.txt")): $(cat "$E/saida-i/validade-a.txt" 2>/dev/null)"
  printf "adulterado\n" >> "$E/dumps/d.bin"
  janela_falsa k
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "nao conferem com DUMP-A.sha256" "$JLOG" && ok "janela: dump adulterado recusa (DUMP-A.sha256)" || ko "janela dump adulterado (rc=$(cat "$E/rc-$$.txt"))"
  printf "dump\n" > "$E/dumps/d.bin"
  janela_falsa j E2E_REPROVA=1
  grep -q "== A testes de GPU do rascunho_gpu" "$E/saida-j/janela-a.log" && ok "janela falsa: o rascunho_gpu roda mesmo depois de REPROVA da etapa que decide (so relato)" || ko "janela falsa j: rascunho_gpu nao rodou"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-e"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-a.sh" | cut -d' ' -f1; echo 0000; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" A_ENV="$E/a.env" A_SAIDA="$S" "$PQ/janela-a.sh" janela > "$E/out-e.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-a.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa f
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-a: OK" || { echo "test-janela-a: $F falha(s)"; exit 1; }
