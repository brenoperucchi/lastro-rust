#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-g14.sh, do compila-g14.sh e do wrapper lanca-g14.sh (com ssh falso). Trabalha numa pasta de nome literal <repositorio>/tmp/tj-g14
# (recusa se ja existir; nada em /tmp) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ14=$(cd "$AQUI/../.." && pwd)
[ -d "$RAIZ14/tmp" ] || mkdir "$RAIZ14/tmp" || exit 2
[ ! -e "$RAIZ14/tmp/tj-g14" ] || { echo "RECUSADO: $RAIZ14/tmp/tj-g14 ja existe (remova a mao)"; exit 2; }
mkdir "$RAIZ14/tmp/tj-g14" || exit 2
T="$RAIZ14/tmp/tj-g14"
MB=$(( 10000 + ($$ % 3000) * 20 ))   # marcadores de sleep unicos por execucao (os mutantes rodam varias copias em paralelo)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g14.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g14.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="g14t-$$-$RANDOM-$(date +%s%N)"; export G14TEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "G14TEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
}
mata_orfaos() { local p; for p in $(orfaos); do kill -KILL "$p" 2>/dev/null; done; sleep 0.3; }
limpa_tmp() { cd "$RAIZ14/tmp" && rm -rf tj-g14; }
trap "mata_orfaos; limpa_tmp" EXIT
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
printf '123, /x/perfil_g14-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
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
# janela-g14.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-g14.sh" preflight 2>&1 | head -1 | grep -q "defina G14_ENV" ) && ok "janela-g14 recusa sem G14_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/g14.env"
( env -i PATH="$PATH" HOME="$HOME" G14_ENV="$T/g14.env" G14_SAIDA="$T/s1" G14_TETO=9999 "$AQUI/janela-g14.sh" preflight 2>&1 | grep -q "G14_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" G14_ENV="$T/g14.env" G14_SAIDA="$T/s2" G14_PERFIS="zz" "$AQUI/janela-g14.sh" preflight 2>&1 | grep -q "perfil 'zz' invalido" ) && ok "perfil invalido recusa" || ko "perfil"
( env -i PATH="$PATH" HOME="$HOME" G14_ENV="$T/g14.env" G14_SAIDA="$T/s3" "$AQUI/janela-g14.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; exit 0'
printf 'export G14_SSH_ALVO=alvo-ficticio\nexport G14_RAIZ_REMOTA=g14\nexport G14_ENV_REMOTO=g14/g14.env\nexport G14_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
TAR_FAKE="$T/pacote.tar" LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" G14_LOCAL_ENV="$T/local.env" "$AQUI/lanca-g14.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 2300 -- env G14_ENV=" "$T/ssh.log" && grep -q "janela-g14.sh preflight" "$T/ssh.log" && grep -q "compila-g14.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-g14 --dry-run monta preflight e envelope com teto 2300, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
# --- harness Rust: NENHUMA chave e fixada dentro de executa_g14, as tres variaveis sao recusadas ANTES de ler as chaves efetivas, que sao lidas antes de criar o modelo e registradas no resumo (guarda de texto; o teste real so roda na GPU) ---
PG14="$AQUI/../../rust/moe-rt/tests/perfil_g14.rs"
ini=$(grep -n '^fn executa_g14' "$PG14" | head -1 | cut -d: -f1); fim=$(grep -n '^fn b_menos' "$PG14" | head -1 | cut -d: -f1)
sed -n "${ini},${fim}p" "$PG14" > "$T/executa.rs"
! grep -q 'define_chave' "$T/executa.rs" && [ -s "$T/executa.rs" ] && ok "perfil_g14.rs: executa_g14 nao fixa nenhuma chave (sem define_chave*)" || ko "perfil_g14.rs: executa_g14 fixa chave (define_chave*) ou nao foi encontrada"
pr=$(grep -n '"LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE"' "$T/executa.rs" | head -1 | cut -d: -f1); pl=$(grep -n 'chave_grade_e_explicita()' "$T/executa.rs" | head -1 | cut -d: -f1); pm=$(grep -n 'ModeloGpu::novo(' "$T/executa.rs" | head -1 | cut -d: -f1)
[ -n "$pr" ] && [ -n "$pl" ] && [ -n "$pm" ] && [ "$pr" -lt "$pl" ] && [ "$pl" -lt "$pm" ] && ok "perfil_g14.rs: recusa as tres variaveis, depois le as chaves efetivas, depois cria o modelo" || ko "perfil_g14.rs: ordem recusa/leitura das chaves/ModeloGpu::novo"
for k in '"gemv_chave"' '"gemv_expert_chave"' '"experts_grade_chave"' '"experts_grade_explicita"' '"experts_chamadas_ref"' '"experts_chamadas_grade"' 'CHAVES-EFETIVAS'; do grep -q "$k" "$T/executa.rs" && ok "perfil_g14.rs: executa_g14 registra $k" || ko "perfil_g14.rs: executa_g14 nao registra $k"; done
# o roteiro NUNCA atribui as chaves (so as remove): nenhuma atribuicao LASTRO_GEMV=, LASTRO_GEMV_EXPERT= ou LASTRO_EXPERTS_GRADE= em janela-g14.sh, lanca-g14.sh ou compila-g14.sh fora de comentarios
! grep -v '^ *#' "$AQUI/janela-g14.sh" "$AQUI/lanca-g14.sh" | grep -Eq 'LASTRO_GEMV(_EXPERT)?=|LASTRO_EXPERTS_GRADE=' && grep -Eq -e '-u LASTRO_GEMV ' "$AQUI/janela-g14.sh" && grep -q -e '-u LASTRO_GEMV_EXPERT ' "$AQUI/janela-g14.sh" && grep -q -e '-u LASTRO_EXPERTS_GRADE ' "$AQUI/janela-g14.sh" && ok "roteiro: remove as tres chaves do ambiente do teste e nao atribui nenhuma" || ko "roteiro: atribui alguma chave ou nao remove as tres"
cmp -s "$AQUI/DUMP-G14.sha256" "$AQUI/../G13-EXPERTS-GRADE-20261116/DUMP-G13.sha256" && [ "$(wc -l < "$AQUI/DUMP-G14.sha256")" -ge 44 ] && ok "DUMP-G14.sha256 e identico ao DUMP-G13.sha256 (p1, p2, p3 e p4)" || ko "DUMP-G14.sha256 difere do DUMP-G13.sha256"
# --- pacote do lanca-g14 (capturado pelo ssh falso): cobre CADA entrada do CONGELADO, sem sobra; arvore de destino nova e com versoes antigas; manifesto confere antes de compilar ---
RAIZ10=$(cd "$AQUI/../.." && pwd)
PASTA10=$(basename "$AQUI")
{ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA10/CONGELADO.sha256"; } | sort -u > "$T/manifesto.txt"
if [ -s "$T/pacote.tar" ]; then tar -tf "$T/pacote.tar" | grep -v '/$' | sort -u > "$T/membros.txt"; else : > "$T/membros.txt"; fi
comm -23 "$T/manifesto.txt" "$T/membros.txt" > "$T/faltam.txt"; comm -13 "$T/manifesto.txt" "$T/membros.txt" > "$T/sobram.txt"
[ -s "$T/manifesto.txt" ] && [ ! -s "$T/faltam.txt" ] && ok "pacote do lanca-g14 cobre TODAS as entradas do CONGELADO (e leva o proprio manifesto): $(wc -l < "$T/manifesto.txt") arquivos" || ko "pacote do lanca-g14 nao cobre o CONGELADO; faltam: $(head -3 "$T/faltam.txt" | tr '\n' ' ')"
[ ! -s "$T/sobram.txt" ] && ok "pacote do lanca-g14 nao leva nada fora do CONGELADO" || ko "pacote do lanca-g14 leva fora do CONGELADO: $(head -3 "$T/sobram.txt" | tr '\n' ' ')"
grep -Eq 'tar -C [^ ]+ -xmf -' "$T/ssh.log" && ok "lanca-g14: a extracao remota usa tar -xmf (substitui versoes antigas, nao as preserva)" || ko "lanca: extracao remota sem -xmf: $(grep -c . "$T/ssh.log") linhas no ssh.log"
transporta() {  # $1 = destino; $2 = antigo: pre-popula versoes antigas de arquivos que o manifesto exige (o tar -xm substitui)
  local D=$1 f; mkdir -p "$D"
  if [ "${2:-}" = antigo ]; then
    for f in qual-runs/$PASTA10/janela-g14.sh qual-runs/$PASTA10/compila-g14.sh rust/moe-rt/src/lib.rs; do mkdir -p "$D/$(dirname "$f")"; echo antigo > "$D/$f"; done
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
# compilacao real do pacote extraido em destino NOVO (sem GPU; target em ~/.cache; moe-monitor e dependencia de preparacao, ligada do repositorio local): G14_SEM_COMPILACAO=1 pula (so os mutantes)
if [ "${G14_SEM_COMPILACAO:-}" != 1 ]; then
  ln -s "$RAIZ10/rust/moe-monitor" "$T/dest-novo/rust/moe-monitor" 2>/dev/null
  ( cd "$T/dest-novo/rust/moe-rt" && export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/g14-pacote" CUDA_VISIBLE_DEVICES= && cargo test --release --offline --lib --no-run && cargo test --release --offline --no-run --test perfil_g14 --test microbench_g13 --test microbench_g8 ) > "$T/cargo-pacote.txt" 2>&1 && ok "compilacao dos testes (lib, perfil_g14, microbench_g13 e microbench_g8) no destino extraido do pacote, sem GPU" || ko "compilacao do pacote em destino novo: $(grep -E '^error' "$T/cargo-pacote.txt" | head -3 | tr '\n' ';')"
else
  echo "pulado: compilacao do pacote (G14_SEM_COMPILACAO=1)"
fi
printf 'export G14_SSH_ALVO=a\nexport G14_RAIZ_REMOTA=/abs\nexport G14_ENV_REMOTO=g14/g14.env\nexport G14_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
G14_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-g14.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-g14 recusa caminho remoto absoluto" || ko "lanca caminho"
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
cena "conclusao com rc 0" $((MB+6)) 300 'exit 0' nada 0 2>> "$T/err-cenas.txt"
cena "descendente que sobra depois do fim do teste e morto" $((MB+7)) 300 "sleep $((MB+7)) & sleep 1.2; exit 0" nada 0 2>> "$T/err-cenas.txt"
# --- pasta de dumps personalizada chega ao teste do Lastro; override herdado sai ---
mk fake-env.sh 'echo "TD=${LASTRO_TESTES_DIR-ausente} G1P2=${G1_DUMP_P2-removido} CTX=${LASTRO_G4E_CTX-removido} GEMV=${LASTRO_GEMV-removido} GEMVE=${LASTRO_GEMV_EXPERT-removido} GRADE=${LASTRO_EXPERTS_GRADE-removido} ARG=$1 BASE=$LASTRO_G4E_BASE_BYTES" > "$ENVF"; echo "S=${LASTRO_G14_SAIDA-ausente} G6S=${LASTRO_G6_SAIDA-removido} G9S=${LASTRO_G9_SAIDA-removido} G4ES=${LASTRO_G4E_SAIDA-removido} ARGS=$*" > "$ENVF.2"'
mkdir -p "$T/dumps-custom" "$T/home-vazia"
(
  export ENVF="$T/env-visto.txt" G1_DUMP_P2=/herdado LASTRO_TESTES_DIR=/padrao-errado LASTRO_G4E_CTX=1 LASTRO_GEMV=v1 LASTRO_GEMV_EXPERT=v1 LASTRO_EXPERTS_GRADE=ref LASTRO_G6_SAIDA=/herdada6 LASTRO_G9_SAIDA=/herdada9 LASTRO_G4E_SAIDA=/herdada HOME="$T/home-vazia"
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g; CALIB=c; BASE_MIB=3; DUMPS="$T/dumps-custom"
  lanca_lastro_teste 10 "$T/fake-env.sh" gpu_g14_perfil_p2 "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "TD=$T/dumps-custom G1P2=removido CTX=removido GEMV=removido GEMVE=removido GRADE=removido ARG=gpu_g14_perfil_p2 BASE=3145728" ] && ok "Lastro recebe a pasta de dumps conferida; G1_DUMP_P2, CTX, LASTRO_GEMV, LASTRO_GEMV_EXPERT e LASTRO_EXPERTS_GRADE herdados (v1, v1, ref) REMOVIDOS: o teste ve os padroes; padrao de dumps ausente" || { ko "pasta de dumps do Lastro: $(cat "$T/env-visto.txt" 2>/dev/null)"; }
[ "$(cat "$T/env-visto.txt.2" 2>/dev/null)" = "S=$T/pref G6S=removido G9S=removido G4ES=removido ARGS=gpu_g14_perfil_p2 --exact --ignored --nocapture --test-threads=1" ] && ok "Lastro recebe LASTRO_G14_SAIDA, --exact e --ignored; LASTRO_G4E_SAIDA herdada removida" || ko "saida/argumentos do teste: $(cat "$T/env-visto.txt.2" 2>/dev/null)"
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/perfil_g14-aaaa"; chmod +x "$T/deps1/perfil_g14-aaaa"; : > "$T/deps1/perfil_g14-aaaa.d"; : > "$T/deps1/perfil_g14-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/perfil_g14-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/perfil_g14-aaaa" "$T/deps2/perfil_g14-aaaa"; cp "$T/deps1/perfil_g14-aaaa" "$T/deps2/perfil_g14-cccc"; chmod +x "$T/deps2"/perfil_g14-*
blk "acha_binario $T/deps2 || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/perfil_g14-nx"; blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
# tabelas_ok: tres tabelas com dados, o numero esperado de pedidos, as QUATRO chaves efetivas (uma linha cada: v2a, v2a, grade, false) e os contadores de caminho (grade em todo pedido, ref zero)
mk_tab() {  # $1 = prefixo, $2 = pedidos, $3 = gemv_chave, $4 = gemv_expert_chave, $5 = experts_grade_chave, $6 = experts_grade_explicita, $7 = chamadas ref por pedido
  printf 'a\tb\n1\t2\n' > "$1.fases.tsv"; printf 'a\tb\n1\t2\n' > "$1.lotes.tsv"; printf 'perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n' > "$1.resumo.tsv"
  local i; for i in $(seq "$2"); do printf 'p2\t%s\tparede\t0\tlogits_prefill_hash\tabc\np2\t%s\tparede\t0\texperts_chamadas_grade\t2760\np2\t%s\tparede\t0\texperts_chamadas_ref\t%s\n' "$i" "$i" "$i" "${7-0}" >> "$1.resumo.tsv"; done
  printf 'p2\t0\tgeral\t0\tgemv_chave\t%s\np2\t0\tgeral\t0\tgemv_expert_chave\t%s\np2\t0\tgeral\t0\texperts_grade_chave\t%s\np2\t0\tgeral\t0\texperts_grade_explicita\t%s\n' "${3-v2a}" "${4-v2a}" "${5-grade}" "${6-false}" >> "$1.resumo.tsv"; }
mk_tab "$T/tab4" 4; blk "tabelas_ok $T/tab4 4"; [ $? = 0 ] && ok "tabelas_ok: 4 pedidos esperados, chaves v2a/v2a/grade/false e contadores presentes" || ko "tabelas_ok 4"
blk "tabelas_ok $T/tab4 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: numero de pedidos diferente recusa" || ko "tabelas_ok n"
mk_tab "$T/tabn" 4; sed -i '0,/logits_prefill_hash/{/logits_prefill_hash/d}' "$T/tabn.resumo.tsv"; blk "tabelas_ok $T/tabn 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido sem logits_prefill_hash (contadores completos) recusa" || ko "tabelas_ok contar pedidos pelo hash"
blk "chaves_efetivas $T/tab4"; [ "$(cat "$T/saida.txt")" = "v2a/v2a/grade" ] && ok "chaves_efetivas: imprime denso/experts/agrupamento lidos da tabela" || ko "chaves_efetivas: $(cat "$T/saida.txt")"
for cfg in "v1 v2a grade false:denso v1" "v2a v1 grade false:experts v1" "v2a v2a ref false:agrupamento ref" "v2a v2a grade true:agrupamento explicito"; do
  read -r a b c d <<< "${cfg%%:*}"; mk_tab "$T/tabx" 4 "$a" "$b" "$c" "$d"; blk "tabelas_ok $T/tabx 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: ${cfg##*:} no resumo recusa (a G14 exige os padroes)" || ko "tabelas_ok ${cfg##*:}"
done
mk_tab "$T/tabref" 4 v2a v2a grade false 40; blk "tabelas_ok $T/tabref 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido com chamadas pelo ref recusa" || ko "tabelas_ok ref"
for k in gemv_chave gemv_expert_chave experts_grade_chave experts_grade_explicita; do
  mk_tab "$T/tabsem" 4; sed -i "/$k/d" "$T/tabsem.resumo.tsv"; blk "tabelas_ok $T/tabsem 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: sem a linha $k no resumo recusa" || ko "tabelas_ok sem $k"
  mk_tab "$T/tabdup" 4; grep "$k" "$T/tabdup.resumo.tsv" > "$T/tabdup.linha"; cat "$T/tabdup.linha" >> "$T/tabdup.resumo.tsv"; blk "tabelas_ok $T/tabdup 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: linha $k duplicada recusa" || ko "tabelas_ok dup $k"
done
mk_tab "$T/tabcont" 4; sed -i '0,/experts_chamadas_grade/{/experts_chamadas_grade/d}' "$T/tabcont.resumo.tsv"; blk "tabelas_ok $T/tabcont 4 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: pedido sem contador do grade recusa" || ko "tabelas_ok sem contador"
mk_tab "$T/tab7" 7; : > "$T/tab7.lotes.tsv"; blk "tabelas_ok $T/tab7 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela vazia recusa" || ko "tabelas_ok vazia"
blk "tabelas_ok $T/nao-existe 7 || exit 2"; [ $? = 2 ] && ok "tabelas_ok: tabela ausente recusa" || ko "tabelas_ok ausente"
# analisador (sem GPU): autoteste
python3 -I "$AQUI/analisa-g14.py" autoteste > "$T/an.txt" 2>&1 && ok "analisa-g14.py autoteste" || ko "analisa-g14 autoteste: $(cat "$T/an.txt")"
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
sane sane-aborto 4 1 "SANEAMENTO: FALHOU"
sane sane-rc0 6 0 "SANEAMENTO: FALHOU"
sane sane-rc7 7 0 "SANEAMENTO: FALHOU"
sane fim-interrompida 5 0 "FIM (interrompida) rc=5"
# --- log de outra execucao nunca e tocado; log criado por esta execucao recebe FIM/SANEAMENTO ---
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-g14.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-g14.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-g14.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-g14.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" G14_ENV="$T/g14.env" G14_SAIDA="$T/pf-exist" "$AQUI/janela-g14.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" G14_ENV="$T/g14.env" G14_SAIDA="$T/jn-exist" "$AQUI/janela-g14.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-g14.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-g14.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" G14_ENV="$T/g14.env" G14_SAIDA="$T/jn-novo" "$AQUI/janela-g14.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-g14.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-g14.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-g14.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
# --- compila-g14.sh recusa sem ambiente; lanca-g14 chama a compilacao antes do preflight ---
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g14.sh" 2>&1 | head -1 | grep -q "defina G14_ENV" ) && ok "compila-g14 recusa sem G14_ENV" || ko "compila sem env"
# --- o preflight do compila-g14.sh: cada etapa exige o numero EXATO de testes (zero testes nunca passa) e a linha esperada; os filtros dos cubins sao #[test] unicos e reais ---
TCD=$(sed -n 's/^TESTE_CUBIN_DENSO=//p' "$AQUI/compila-g14.sh"); TCG=$(sed -n 's/^TESTE_CUBIN_GRADE=//p' "$AQUI/compila-g14.sh")
MB8="$AQUI/../../rust/moe-rt/tests/microbench_g8.rs"; MB13="$AQUI/../../rust/moe-rt/tests/microbench_g13.rs"
[ -n "$TCD" ] && [ "$(grep -c "^fn $TCD()" "$MB8")" = 1 ] && [ "$(grep -B1 "^fn $TCD()" "$MB8" | grep -c '^#\[test\]')" = 1 ] && ok "compila-g14: o TESTE_CUBIN_DENSO ($TCD) e exatamente um #[test] do microbench_g8" || ko "compila-g14: TESTE_CUBIN_DENSO '$TCD' nao e um unico #[test] do microbench_g8"
[ -n "$TCG" ] && [ "$(grep -c "^fn $TCG()" "$MB13")" = 1 ] && [ "$(grep -B1 "^fn $TCG()" "$MB13" | grep -c '^#\[test\]')" = 1 ] && ok "compila-g14: o TESTE_CUBIN_GRADE ($TCG) e exatamente um #[test] do microbench_g13" || ko "compila-g14: TESTE_CUBIN_GRADE '$TCG' nao e um unico #[test] do microbench_g13"
grep -q '^exige "testes do despacho" 7 7 "" --lib gemv_despacho$' "$AQUI/compila-g14.sh" && grep -q '^exige "testes do agrupamento (chave, plano, tabela, contadores)" 12 12 "" --lib experts_grade$' "$AQUI/compila-g14.sh" && grep -q '^exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests$' "$AQUI/compila-g14.sh" && grep -q '^exige "testes puros do perfil_g14" 18 13 "" --test perfil_g14$' "$AQUI/compila-g14.sh" && grep -q 'cubin ok: 9 " --test microbench_g8 "$TESTE_CUBIN_DENSO" -- --exact --nocapture$' "$AQUI/compila-g14.sh" && grep -q 'cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN_GRADE" -- --exact --nocapture$' "$AQUI/compila-g14.sh" && ok "compila-g14: as etapas (despacho 7, agrupamento 12, moe_gpu 5, perfil_g14 18/13, cubin denso 9, cubin grade 4) exigem a contagem exata" || ko "compila-g14: etapas sem a contagem exata"
grep -q 'LASTRO_EXIGE_TILEIRAS=1' "$AQUI/compila-g14.sh" && ok "compila-g14 exige o tileiras" || ko "compila-g14 sem LASTRO_EXIGE_TILEIRAS"
mkdir -p "$T/fcargo"; printf '#!/bin/sh\ncat "$FAKE_SAIDA"; exit ${FAKE_RC:-0}\n' > "$T/fcargo/cargo"; chmod +x "$T/fcargo/cargo"
sed -n '/^exige() {/,/^}/p' "$AQUI/compila-g14.sh" > "$T/exige.sh"
exige_com() {  # $1 = saida falsa, $2 = rc falso, $3 = esperados (n np extra); devolve o rc de exige
  printf '%b' "$1" > "$T/fsaida.txt"
  ( EX="$T/exige.sh"; export FAKE_SAIDA="$T/fsaida.txt" FAKE_RC=$2 PATH="$T/fcargo:$PATH"; T=60; . "$EX"; eval "exige rot $3 --lib x" ) > /dev/null 2>&1
}
exige_com 'running 6 tests\ntest result: ok. 6 passed; 0 failed; 0 ignored\n' 0 '6 6 ""'; [ $? = 0 ] && ok "exige: 6 testes passando = ok" || ko "exige: caso bom"
exige_com 'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: ZERO testes com rc 0 e recusado (rc 4)" || ko "exige: zero testes passou"
exige_com 'running 5 tests\ntest result: ok. 5 passed; 0 failed\n' 0 '6 6 ""'; [ $? = 4 ] && ok "exige: numero diferente de testes e recusado" || ko "exige: contagem"
exige_com 'running 6 tests\ntest result: FAILED. 5 passed; 1 failed\n' 101 '6 6 ""'; [ $? = 4 ] && ok "exige: teste falho e recusado" || ko "exige: falha"
exige_com 'running 18 tests\ntest result: ok. 13 passed; 0 failed; 5 ignored\n' 0 '18 13 ""'; [ $? = 0 ] && ok "exige: 18 anunciados com 13 passando e 5 ignorados = ok" || ko "exige: 18/13"
exige_com 'running 1 test\ntest result: ok. 1 passed; 0 failed\n' 0 '1 1 "cubin ok:"'; [ $? = 4 ] && ok "exige: sem a linha cubin ok: e recusado" || ko "exige: sem cubin ok"
exige_com 'running 1 test\ncubin ok: 6 combinacoes\ntest result: ok. 1 passed; 0 failed\n' 0 '1 1 "cubin ok:"'; [ $? = 0 ] && ok "exige: com cubin ok: passa" || ko "exige: cubin ok"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede) ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/G14-FALSO"; mkdir -p "$PQ" "$R/qual-runs/G4D2-MODELO-GPU-20261115" "$R/qual-runs/G4E-FECHAMENTO-GPU-20261115" "$R/rust/moe-rt/target/release/deps" "$E/dumps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-g14.sh" "$PQ/janela-g14.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"; printf 'a\tb\n' > "$R/qual-runs/G4D2-MODELO-GPU-20261115/calib-g4d2-p1p2.tsv"
  printf 'dump\n' > "$E/dumps/d.bin"; ( cd "$E/dumps" && sha256sum d.bin ) > "$PQ/DUMP-G14.sha256"
  ( cd "$R" && sha256sum qual-runs/G14-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport LASTRO_TESTES_DIR=%s\nexport G14_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/dumps" "$E/cuda" > "$E/g14.env"
  cat > "$E/bin/nvidia-smi" <<'EON'
#!/usr/bin/env bash
case "$*" in
  *name,compute_cap*) echo "NVIDIA GeForce RTX 5090, 12.0, 32607";;
  *power.limit*) echo "575.00 W";;
  *query-compute-apps*) [ -e "$E2E_RODANDO" ] && [ -z "${E2E_SEM_I6:-}" ] && echo "123, /x/perfil_g14-fake"; true;;
  *memory.used*) echo 400;;
esac
exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/perfil_g14-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste; escreve as tres tabelas (chaves efetivas e contadores como o real) e o veredito conforme E2E_REPROVA_PERFIL (p2|p4|p3), E2E_CHAVE, E2E_REF, E2E_EXPL
: > "$E2E_RODANDO"; sleep 2.2
case "$1" in gpu_g14_perfil_p2) n=7; pf=p2;; gpu_g14_perfil_p4) n=7; pf=p4;; gpu_g14_perfil_p3) n=4; pf=p3;; *) n=0; pf=nada;; esac
echo "CHAVES-AMBIENTE: GEMV=${LASTRO_GEMV-ausente} GEMVE=${LASTRO_GEMV_EXPERT-ausente} GRADE=${LASTRO_EXPERTS_GRADE-ausente}"
p=$LASTRO_G14_SAIDA
printf 'perfil\tpedido\n' > "$p.fases.tsv"; printf 'x\ty\n1\t2\n' >> "$p.fases.tsv"; printf 'perfil\tpedido\nx\t1\n' > "$p.lotes.tsv"
printf 'perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n' > "$p.resumo.tsv"
for i in $(seq $n); do printf 'p\t%s\tparede\t0\tlogits_prefill_hash\tabc\np\t%s\tparede\t0\texperts_chamadas_grade\t2760\np\t%s\tparede\t0\texperts_chamadas_ref\t%s\n' "$i" "$i" "$i" "${E2E_REF:-0}" >> "$p.resumo.tsv"; done
printf 'p\t0\tgeral\t0\tgemv_chave\t%s\np\t0\tgeral\t0\tgemv_expert_chave\tv2a\np\t0\tgeral\t0\texperts_grade_chave\tgrade\np\t0\tgeral\t0\texperts_grade_explicita\t%s\n' "${E2E_CHAVE:-v2a}" "${E2E_EXPL:-false}" >> "$p.resumo.tsv"
rm -f "$E2E_RODANDO"
if [ "$pf" = "${E2E_REPROVA_PERFIL:-nenhum}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/perfil_g14-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g14.sh" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/perfil_g14-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G14_ENV="$E/g14.env" G14_SAIDA="$S" "$@" "$PQ/janela-g14.sh" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-g14.log"
  }
  janela_falsa a LASTRO_GEMV=v1 LASTRO_GEMV_EXPERT=v1 LASTRO_EXPERTS_GRADE=ref
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "G14-p2 veredito: VALIDO" "$JLOG" && grep -q "G14-p4 veredito: VALIDO" "$JLOG" && grep -q "G14-p3 veredito: VALIDO" "$JLOG" && grep -q "I6 G14-p2: processo perfil_g14 apareceu" "$JLOG" && ok "janela falsa: p2, p4 e p3 VALIDOS, rc 0, I6 e tabelas conferidos" || { ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"; }
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  grep -q 'CHAVES-AMBIENTE: GEMV=ausente GEMVE=ausente GRADE=ausente' "$E/saida-a/bruto/perfil-p2.out" && grep -q 'CHAVES-AMBIENTE: GEMV=ausente GEMVE=ausente GRADE=ausente' "$E/saida-a/bruto/perfil-p4.out" && grep -q 'CHAVES-AMBIENTE: GEMV=ausente GEMVE=ausente GRADE=ausente' "$E/saida-a/bruto/perfil-p3.out" && ok "janela falsa: com v1, v1 e ref no ambiente do roteiro, o teste dos TRES perfis ve as tres chaves ausentes (padroes)" || ko "janela falsa: o teste viu chave herdada: $(grep -h CHAVES-AMBIENTE "$E"/saida-a/bruto/perfil-*.out 2>/dev/null | head -3)"
  janela_falsa b E2E_REPROVA_PERFIL=p2
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G14-p2 veredito: REPROVA" "$JLOG" && grep -q "G14-p4: SEM PROVA, nao executado" "$JLOG" && grep -q "G14-p3: SEM PROVA, nao executado" "$JLOG" && ok "janela falsa: p2 REPROVA, p4 e p3 nao executam, rc 3" || ko "janela falsa b: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa c E2E_SEM_I6=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "G14-p2 veredito: SEM PROVA" "$JLOG" && ok "janela falsa: sem I6 (processo ausente da lista) = SEM PROVA" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa d G14_TETO=70
  grep -q "teto unico 70 s" "$JLOG" && grep -q "G14-p2 veredito" "$JLOG" && ok "janela falsa: teto unico menor e aceito" || ko "janela falsa d"
  # validade-g14.txt: evidencia final da mesma execucao (estado, rc, chaves efetivas lidas das tabelas, veredito por perfil, hashes das tabelas)
  VA="$E/saida-a/validade-g14.txt"
  [ "$(sed -n 1p "$VA")" = "G14-VALIDADE v1" ] && grep -qx "estado=VALIDA" "$VA" && grep -qx "rc=0" "$VA" && grep -qx "chaves_efetivas=v2a/v2a/grade" "$VA" && grep -qx "veredito_p2=VALIDO" "$VA" && grep -qx "veredito_p4=VALIDO" "$VA" && grep -qx "veredito_p3=VALIDO" "$VA" && [ "$(tail -n 1 "$VA")" = "FIM-VALIDADE" ] && ok "validade-g14: VALIDA, rc 0, chaves_efetivas v2a/v2a/grade, os tres perfis VALIDO" || ko "validade a: $(cat "$VA" 2>/dev/null | head -8)"
  gh=0; for pf in p2 p4 p3; do for tb in fases lotes resumo; do grep -qx "${pf}_${tb}_sha256=$(sha256sum "$E/saida-a/perfil-$pf.$tb.tsv" | cut -d' ' -f1)" "$VA" || gh=1; done; done
  [ $gh = 0 ] && ok "validade-g14: os nove hashes batem com as tabelas gravadas" || ko "validade a: hashes das tabelas"
  VB="$E/saida-b/validade-g14.txt"
  grep -qx "estado=INVALIDA" "$VB" && grep -qx "rc=3" "$VB" && grep -qx "veredito_p2=REPROVA" "$VB" && grep -qx "veredito_p4=nao-executado" "$VB" && grep -qx "veredito_p3=nao-executado" "$VB" && ok "validade-g14: p2 REPROVA e os outros nao executados = INVALIDA, rc 3" || ko "validade b: $(cat "$VB" 2>/dev/null | head -8)"
  VC="$E/saida-c/validade-g14.txt"
  grep -qx "estado=INVALIDA" "$VC" && grep -qx "veredito_p2=SEM PROVA" "$VC" && ok "validade-g14: sem I6 = INVALIDA, veredito SEM PROVA" || ko "validade c: $(cat "$VC" 2>/dev/null | head -8)"
  janela_falsa g E2E_CHAVE=v1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G14-p2 veredito: SEM PROVA" "$JLOG" && grep -q "G14-p4: SEM PROVA, nao executado" "$JLOG" && grep -qx "estado=INVALIDA" "$E/saida-g/validade-g14.txt" && grep -qx "chaves_efetivas=v1/v2a/grade" "$E/saida-g/validade-g14.txt" && ok "janela falsa: tabela com gemv v1 = SEM PROVA (a G14 exige os padroes), INVALIDA, chaves_efetivas lidas da tabela" || ko "janela falsa g (chave v1): $(tail -n 6 "$JLOG" 2>/dev/null)"
  janela_falsa i E2E_REF=40
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G14-p2 veredito: SEM PROVA" "$JLOG" && ok "janela falsa: pedido com chamadas pelo ref = SEM PROVA" || ko "janela falsa i: $(tail -n 6 "$JLOG" 2>/dev/null)"
  janela_falsa j E2E_EXPL=true
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G14-p2 veredito: SEM PROVA" "$JLOG" && ok "janela falsa: agrupamento explicito = SEM PROVA" || ko "janela falsa j: $(tail -n 6 "$JLOG" 2>/dev/null)"
  janela_falsa o E2E_REPROVA_PERFIL=p3
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G14-p3 veredito: REPROVA" "$JLOG" && grep -qx "veredito_p3=REPROVA" "$E/saida-o/validade-g14.txt" && grep -qx "estado=INVALIDA" "$E/saida-o/validade-g14.txt" && grep -qx "rc=3" "$E/saida-o/validade-g14.txt" && ok "janela falsa: p3 REPROVA (p2 e p4 validos) = INVALIDA, rc 3" || ko "janela falsa o: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa l E2E_REPROVA_PERFIL=p4
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G14-p2 veredito: VALIDO" "$JLOG" && grep -q "G14-p4 veredito: REPROVA" "$JLOG" && grep -q "G14-p3 veredito: VALIDO" "$JLOG" && grep -qx "veredito_p4=REPROVA" "$E/saida-l/validade-g14.txt" && grep -qx "estado=INVALIDA" "$E/saida-l/validade-g14.txt" && ok "janela falsa: p4 REPROVA nao impede o p3 (p2 valido), rc 3, INVALIDA" || ko "janela falsa l: $(tail -n 8 "$JLOG" 2>/dev/null)"
  # validade pre-existente: a janela recusa e nao toca o arquivo
  mkdir -p "$E/saida-h/bruto"; : > "$E/saida-h/.preflight-ok"; printf 'validade de outra execucao\n' > "$E/saida-h/validade-g14.txt"; VH=$(sha256sum "$E/saida-h/validade-g14.txt" | cut -d' ' -f1)
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G14_ENV="$E/g14.env" G14_SAIDA="$E/saida-h" "$PQ/janela-g14.sh" janela > "$E/out-h.txt" 2>&1; rh=$?
  [ "$rh" = 2 ] && grep -q "validade-g14.txt ja existe" "$E/out-h.txt" && [ "$(sha256sum "$E/saida-h/validade-g14.txt" | cut -d' ' -f1)" = "$VH" ] && [ ! -e "$E/saida-h/janela-g14.log" ] && ok "validade pre-existente: rc 2, arquivo intacto, nenhum log novo" || ko "validade pre-existente rc=$rh: $(head -3 "$E/out-h.txt")"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-e"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g14.sh" | cut -d' ' -f1; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G14_ENV="$E/g14.env" G14_SAIDA="$S" "$PQ/janela-g14.sh" janela > "$E/out-e.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-g14.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # dumps adulterados e DUMP-G14.sha256 ausente: a janela recusa
  printf 'adulterado\n' >> "$E/dumps/d.bin"; janela_falsa m
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "nao conferem com DUMP-G14.sha256" "$JLOG" && ok "janela: dump adulterado recusa (DUMP-G14.sha256)" || ko "janela dump adulterado (rc=$(cat "$E/rc-$$.txt")): $(tail -n 3 "$JLOG" 2>/dev/null)"
  printf 'dump\n' > "$E/dumps/d.bin"; mv "$PQ/DUMP-G14.sha256" "$PQ/DUMP-G14.sha256.fora"; janela_falsa n
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "DUMP-G14.sha256 ausente" "$JLOG" && ok "janela: sem DUMP-G14.sha256 recusa" || ko "janela sem DUMP (rc=$(cat "$E/rc-$$.txt")): $(tail -n 3 "$JLOG" 2>/dev/null)"
  mv "$PQ/DUMP-G14.sha256.fora" "$PQ/DUMP-G14.sha256"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa f
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-g14: OK" || { echo "test-janela-g14: $F falha(s)"; exit 1; }
