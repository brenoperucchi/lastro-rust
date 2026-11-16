#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-g10.sh e do wrapper lanca-g10.sh (com ssh falso). Usa so arquivos novos em mktemp -d; nao apaga nada.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g10.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g10.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="g10t-$$-$RANDOM-$(date +%s%N)"; export G10TEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "G10TEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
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
printf '123, /x/perfil_g10-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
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
# janela-g10.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-g10.sh" preflight 2>&1 | head -1 | grep -q "defina G10_ENV" ) && ok "janela-g10 recusa sem G10_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/g10.env"
( env -i PATH="$PATH" HOME="$HOME" G10_ENV="$T/g10.env" G10_SAIDA="$T/s1" G10_TETO=9999 "$AQUI/janela-g10.sh" preflight 2>&1 | grep -q "G10_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" G10_ENV="$T/g10.env" G10_SAIDA="$T/s2" G10_PERFIS="zz" "$AQUI/janela-g10.sh" preflight 2>&1 | grep -q "perfil 'zz' invalido" ) && ok "perfil invalido recusa" || ko "perfil"
( env -i PATH="$PATH" HOME="$HOME" G10_ENV="$T/g10.env" G10_SAIDA="$T/s3" "$AQUI/janela-g10.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; exit 0'
printf 'export G10_SSH_ALVO=alvo-ficticio\nexport G10_RAIZ_REMOTA=g10\nexport G10_ENV_REMOTO=g10/g10.env\nexport G10_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
TAR_FAKE="$T/pacote.tar" LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" G10_LOCAL_ENV="$T/local.env" "$AQUI/lanca-g10.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 2300 -- env G10_ENV=" "$T/ssh.log" && grep -q "janela-g10.sh preflight" "$T/ssh.log" && grep -q "compila-g10.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-g10 --dry-run monta preflight e envelope com teto 2300, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
# --- harness Rust: a chave v2a e fixada DENTRO de executa_g10, antes de criar o modelo, e fica registrada no resumo (guarda de texto; o teste real so roda na GPU) ---
PG10="$AQUI/../../rust/moe-rt/tests/perfil_g10.rs"
ini=$(grep -n '^fn executa_g10' "$PG10" | head -1 | cut -d: -f1); fim=$(grep -n '^fn b_menos' "$PG10" | head -1 | cut -d: -f1)
pd=$(sed -n "${ini},${fim}p" "$PG10" | grep -n 'define_chave(Chave::V2a);' | head -1 | cut -d: -f1); pm=$(sed -n "${ini},${fim}p" "$PG10" | grep -n 'ModeloGpu::novo(' | head -1 | cut -d: -f1)
[ -n "$pd" ] && [ -n "$pm" ] && [ "$pd" -lt "$pm" ] && ok "perfil_g10.rs: define_chave(Chave::V2a) vem antes de ModeloGpu::novo dentro de executa_g10" || ko "perfil_g10.rs: define_chave(V2a) ausente ou depois de ModeloGpu::novo (executa_g10)"
sed -n "${ini},${fim}p" "$PG10" | grep -q '"gemv_chave"' && sed -n "${ini},${fim}p" "$PG10" | grep -q 'LASTRO_GEMV' && ok "perfil_g10.rs: registra gemv_chave e recusa LASTRO_GEMV definida" || ko "perfil_g10.rs: sem gemv_chave ou sem a recusa de LASTRO_GEMV"
# --- pacote do lanca-g10 (capturado pelo ssh falso): cobre CADA entrada do CONGELADO, sem sobra; arvore de destino nova e com versoes antigas; manifesto confere antes de compilar ---
RAIZ10=$(cd "$AQUI/../.." && pwd)
PASTA10=$(basename "$AQUI")
{ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA10/CONGELADO.sha256"; } | sort -u > "$T/manifesto.txt"
if [ -s "$T/pacote.tar" ]; then tar -tf "$T/pacote.tar" | grep -v '/$' | sort -u > "$T/membros.txt"; else : > "$T/membros.txt"; fi
comm -23 "$T/manifesto.txt" "$T/membros.txt" > "$T/faltam.txt"; comm -13 "$T/manifesto.txt" "$T/membros.txt" > "$T/sobram.txt"
[ -s "$T/manifesto.txt" ] && [ ! -s "$T/faltam.txt" ] && ok "pacote do lanca-g10 cobre TODAS as entradas do CONGELADO (e leva o proprio manifesto): $(wc -l < "$T/manifesto.txt") arquivos" || ko "pacote do lanca-g10 nao cobre o CONGELADO; faltam: $(head -3 "$T/faltam.txt" | tr '\n' ' ')"
[ ! -s "$T/sobram.txt" ] && ok "pacote do lanca-g10 nao leva nada fora do CONGELADO" || ko "pacote do lanca-g10 leva fora do CONGELADO: $(head -3 "$T/sobram.txt" | tr '\n' ' ')"
grep -Eq 'tar -C [^ ]+ -xmf -' "$T/ssh.log" && ok "lanca-g10: a extracao remota usa tar -xmf (substitui versoes antigas, nao as preserva)" || ko "lanca: extracao remota sem -xmf: $(grep -c . "$T/ssh.log") linhas no ssh.log"
transporta() {  # $1 = destino; $2 = antigo: pre-popula versoes antigas de arquivos que o manifesto exige (o tar -xm substitui)
  local D=$1 f; mkdir -p "$D"
  if [ "${2:-}" = antigo ]; then
    for f in qual-runs/$PASTA10/janela-g10.sh qual-runs/$PASTA10/compila-g10.sh rust/moe-rt/src/lib.rs; do mkdir -p "$D/$(dirname "$f")"; echo antigo > "$D/$f"; done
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
# compilacao real do pacote extraido em destino NOVO (sem GPU; target em ~/.cache; moe-monitor e dependencia de preparacao, ligada do repositorio local): G10_SEM_COMPILACAO=1 pula (so os mutantes)
if [ "${G10_SEM_COMPILACAO:-}" != 1 ]; then
  ln -s "$RAIZ10/rust/moe-monitor" "$T/dest-novo/rust/moe-monitor" 2>/dev/null
  ( cd "$T/dest-novo/rust/moe-rt" && export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/g10-pacote" CUDA_VISIBLE_DEVICES= && cargo test --release --offline --lib --no-run && cargo test --release --offline --no-run --test perfil_g10 ) > "$T/cargo-pacote.txt" 2>&1 && ok "compilacao dos testes (lib e perfil_g10) no destino extraido do pacote, sem GPU" || ko "compilacao do pacote em destino novo: $(grep -E '^error' "$T/cargo-pacote.txt" | head -3 | tr '\n' ';')"
else
  echo "pulado: compilacao do pacote (G10_SEM_COMPILACAO=1)"
fi
printf 'export G10_SSH_ALVO=a\nexport G10_RAIZ_REMOTA=/abs\nexport G10_ENV_REMOTO=g10/g10.env\nexport G10_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
G10_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-g10.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-g10 recusa caminho remoto absoluto" || ko "lanca caminho"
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
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} GEMV=${LASTRO_GEMV-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"; echo "S=${LASTRO_G10_SAIDA-ausente} G6S=${LASTRO_G6_SAIDA-removido} G9S=${LASTRO_G9_SAIDA-removido} G4ES=${LASTRO_G4E_SAIDA-removido} ARGS=$*" > "$ENVF.2"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 LASTRO_GEMV=v2a LASTRO_G6_SAIDA=/herdada6 LASTRO_G9_SAIDA=/herdada9 LASTRO_G4E_SAIDA=/herdada HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_g10_perfil_base "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido GEMV=removido ARG=gpu_g10_perfil_base BASE=3145728" ] && ok "Lastro recebe a pasta de dumps conferida; G1_DUMP_P2 e CTX herdados removidos; padrao ausente" || { ko "pasta de dumps do Lastro: $(cat "$T/env-visto.txt" 2>/dev/null)"; }
[ "$(cat "$T/env-visto.txt.2" 2>/dev/null)" = "S=$T/pref G6S=removido G9S=removido G4ES=removido ARGS=gpu_g10_perfil_base --exact --ignored --nocapture --test-threads=1" ] && ok "Lastro recebe LASTRO_G10_SAIDA, --exact e --ignored; LASTRO_G4E_SAIDA herdada removida" || ko "saida/argumentos do teste: $(cat "$T/env-visto.txt.2" 2>/dev/null)"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/perfil_g10-aaaa"; chmod +x "$T/deps1/perfil_g10-aaaa"; : > "$T/deps1/perfil_g10-aaaa.d"; : > "$T/deps1/perfil_g10-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/perfil_g10-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/perfil_g10-aaaa" "$T/deps2/perfil_g10-aaaa"; cp "$T/deps1/perfil_g10-aaaa" "$T/deps2/perfil_g10-cccc"; chmod +x "$T/deps2"/perfil_g10-*
blk "acha_binario $T/deps2 || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/perfil_g10-nx"; blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
# tabelas_ok: tres tabelas com dados e o numero esperado de pedidos
mk_tab() { printf 'a\tb\n1\t2\n' > "$1.fases.tsv"; printf 'a\tb\n1\t2\n' > "$1.lotes.tsv"; printf 'perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n' > "$1.resumo.tsv"
  local i; for i in $(seq "$2"); do printf 'p2\t%s\tparede\t0\tlogits_prefill_hash\tabc\n' "$i" >> "$1.resumo.tsv"; done
  printf 'p2\t0\tgeral\t0\tgemv_chave\t%s\n' "${3-v2a}" >> "$1.resumo.tsv"; }
mk_tab "$T/tab4" 4; blk "tabelas_ok $T/tab4 4"; [ $? = 0 ] && ok "tabelas_ok: 4 pedidos esperados e presentes" || ko "tabelas_ok 4"
blk "tabelas_ok $T/tab4 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: numero de pedidos diferente recusa" || ko "tabelas_ok n"
mk_tab "$T/tabv1" 4 v1; blk "tabelas_ok $T/tabv1 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave v1 no resumo recusa (a G10 mede v2a)" || ko "tabelas_ok v1"
mk_tab "$T/tabsem" 4 ""; sed -i '/gemv_chave/d' "$T/tabsem.resumo.tsv"; blk "tabelas_ok $T/tabsem 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem a chave no resumo recusa" || ko "tabelas_ok sem chave"
mk_tab "$T/tabdup" 4; printf 'p2\t0\tgeral\t0\tgemv_chave\tv2a\n' >> "$T/tabdup.resumo.tsv"; blk "tabelas_ok $T/tabdup 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: chave duplicada recusa" || ko "tabelas_ok dup"
mk_tab "$T/tab7" 7; : > "$T/tab7.lotes.tsv"; blk "tabelas_ok $T/tab7 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela vazia recusa" || ko "tabelas_ok vazia"
blk "tabelas_ok $T/nao-existe 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela ausente recusa" || ko "tabelas_ok ausente"
# analisador (sem GPU): autoteste
python3 -I "$AQUI/analisa-g10.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-g10.py autoteste" || ko "analisa-g10 autoteste: $(cat "$T/an.txt")"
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
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-g10.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-g10.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-g10.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-g10.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" G10_ENV="$T/g10.env" G10_SAIDA="$T/pf-exist" "$AQUI/janela-g10.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" G10_ENV="$T/g10.env" G10_SAIDA="$T/jn-exist" "$AQUI/janela-g10.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-g10.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-g10.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" G10_ENV="$T/g10.env" G10_SAIDA="$T/jn-novo" "$AQUI/janela-g10.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-g10.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-g10.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-g10.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
# --- compila-g10.sh recusa sem ambiente; lanca-g10 chama a compilacao antes do preflight ---
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g10.sh" 2>&1 | head -1 | grep -q "defina G10_ENV" ) && ok "compila-g10 recusa sem G10_ENV" || ko "compila sem env"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/G10-FALSO"; mkdir -p "$PQ" "$R/qual-runs/G4D2-MODELO-GPU-20261115" "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115" "$R/rust/moe-rt/target/release/deps" "$E/dumps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-g10.sh" "$PQ/janela-g10.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"; printf 'a\tb\n' > "$R/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
  printf 'dump\n' > "$E/dumps/d.bin"; ( cd "$E/dumps" && sha256sum d.bin ) > "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115/DUMP.sha256"
  ( cd "$R" && sha256sum qual-runs/G10-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport G10_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/dumps" "$E/cuda" > "$E/g10.env"
  cat > "$E/bin/nvidia-smi" <<'EON'
#!/usr/bin/env bash
case "$*" in
  *name,compute_cap*) echo "NVIDIA GeForce RTX 5090, 12.0, 32607";;
  *power.limit*) echo "575.00 W";;
  *query-compute-apps*) [ -e "$E2E_RODANDO" ] && [ -z "${E2E_SEM_I6:-}" ] && echo "123, /x/perfil_g10-fake"; true;;
  *memory.used*) echo 400;;
esac
exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/perfil_g10-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste; escreve as tres tabelas e o veredito conforme E2E_REPROVA_BASE
: > "$E2E_RODANDO"; sleep 2.2
case "$1" in gpu_g10_perfil_base) n=7;; gpu_g10_perfil_p3) n=4;; *) n=0;; esac
p=$LASTRO_G10_SAIDA
printf 'perfil\tpedido\n' > "$p.fases.tsv"; printf 'x\ty\n1\t2\n' >> "$p.fases.tsv"; printf 'perfil\tpedido\nx\t1\n' > "$p.lotes.tsv"
printf 'perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n' > "$p.resumo.tsv"; for i in $(seq $n); do printf 'p\t%s\tparede\t0\tlogits_prefill_hash\tabc\n' "$i" >> "$p.resumo.tsv"; done; printf 'p\t0\tgeral\t0\tgemv_chave\t%s\n' "${E2E_CHAVE:-v2a}" >> "$p.resumo.tsv"
rm -f "$E2E_RODANDO"
if [ "$1" = gpu_g10_perfil_base ] && [ -n "${E2E_REPROVA_BASE:-}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/perfil_g10-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g10.sh" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/perfil_g10-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G10_ENV="$E/g10.env" G10_SAIDA="$S" "$@" "$PQ/janela-g10.sh" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-g10.log"
  }
  janela_falsa a
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "G10-base veredito: VALIDO" "$JLOG" && grep -q "G10-p3 veredito: VALIDO" "$JLOG" && grep -q "I6 G10-base: processo perfil_g10 apareceu" "$JLOG" && ok "janela falsa: base e p3 VALIDOS, rc 0, I6 e tabelas conferidos" || { ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"; }
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  janela_falsa b E2E_REPROVA_BASE=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G10-base veredito: REPROVA" "$JLOG" && grep -q "G10-p3: SEM PROVA, nao executado" "$JLOG" && ok "janela falsa: base REPROVA, p3 nao executa, rc 3" || ko "janela falsa b: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa c E2E_SEM_I6=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "G10-base veredito: SEM PROVA" "$JLOG" && ok "janela falsa: sem I6 (processo ausente da lista) = SEM PROVA" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa d G10_TETO=70
  grep -q "teto unico 70 s" "$JLOG" && grep -q "G10-base veredito" "$JLOG" && ok "janela falsa: teto unico menor e aceito" || ko "janela falsa d"
  # validade-g10.txt: evidencia final da mesma execucao (estado, rc, veredito por perfil, hashes das tabelas)
  VA="$E/saida-a/validade-g10.txt"
  [ "$(sed -n 1p "$VA")" = "G10-VALIDADE v1" ] && grep -qx "estado=VALIDA" "$VA" && grep -qx "rc=0" "$VA" && grep -qx "chave=v2a" "$VA" && grep -qx "veredito_base=VALIDO" "$VA" && grep -qx "veredito_p3=VALIDO" "$VA" && [ "$(tail -n 1 "$VA")" = "FIM-VALIDADE" ] && ok "validade-g10: VALIDA, rc 0, chave v2a, os dois perfis VALIDO" || ko "validade a: $(cat "$VA" 2>/dev/null | head -8)"
  gh=0; for pf in base p3; do for tb in fases lotes resumo; do grep -qx "${pf}_${tb}_sha256=$(sha256sum "$E/saida-a/perfil-$pf.$tb.tsv" | cut -d' ' -f1)" "$VA" || gh=1; done; done
  [ $gh = 0 ] && ok "validade-g10: os seis hashes batem com as tabelas gravadas" || ko "validade a: hashes das tabelas"
  VB="$E/saida-b/validade-g10.txt"
  grep -qx "estado=INVALIDA" "$VB" && grep -qx "rc=3" "$VB" && grep -qx "veredito_base=REPROVA" "$VB" && grep -qx "veredito_p3=nao-executado" "$VB" && ok "validade-g10: base REPROVA e p3 nao executado = INVALIDA, rc 3" || ko "validade b: $(cat "$VB" 2>/dev/null | head -8)"
  VC="$E/saida-c/validade-g10.txt"
  grep -qx "estado=INVALIDA" "$VC" && grep -qx "veredito_base=SEM PROVA" "$VC" && ok "validade-g10: sem I6 = INVALIDA, veredito SEM PROVA" || ko "validade c: $(cat "$VC" 2>/dev/null | head -8)"
  janela_falsa g E2E_CHAVE=v1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G10-base veredito: SEM PROVA" "$JLOG" && grep -q "G10-p3: SEM PROVA, nao executado" "$JLOG" && grep -qx "estado=INVALIDA" "$E/saida-g/validade-g10.txt" && ok "janela falsa: tabela com chave v1 = SEM PROVA (a G10 exige v2a), INVALIDA" || ko "janela falsa g (chave v1): $(tail -n 6 "$JLOG" 2>/dev/null)"
  # validade pre-existente: a janela recusa e nao toca o arquivo
  mkdir -p "$E/saida-h/bruto"; : > "$E/saida-h/.preflight-ok"; printf 'validade de outra execucao\n' > "$E/saida-h/validade-g10.txt"; VH=$(sha256sum "$E/saida-h/validade-g10.txt" | cut -d' ' -f1)
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G10_ENV="$E/g10.env" G10_SAIDA="$E/saida-h" "$PQ/janela-g10.sh" janela > "$E/out-h.txt" 2>&1; rh=$?
  [ "$rh" = 2 ] && grep -q "validade-g10.txt ja existe" "$E/out-h.txt" && [ "$(sha256sum "$E/saida-h/validade-g10.txt" | cut -d' ' -f1)" = "$VH" ] && [ ! -e "$E/saida-h/janela-g10.log" ] && ok "validade pre-existente: rc 2, arquivo intacto, nenhum log novo" || ko "validade pre-existente rc=$rh: $(head -3 "$E/out-h.txt")"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-e"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g10.sh" | cut -d' ' -f1; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G10_ENV="$E/g10.env" G10_SAIDA="$S" "$PQ/janela-g10.sh" janela > "$E/out-e.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-g10.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa f
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-g10: OK" || { echo "test-janela-g10: $F falha(s)"; exit 1; }
