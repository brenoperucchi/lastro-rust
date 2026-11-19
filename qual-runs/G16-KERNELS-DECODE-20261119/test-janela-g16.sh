#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU, sem rede) dos blocos de janela-g16.sh, do compila-g16.sh e do wrapper lanca-g16.sh (com ssh falso). Trabalha numa pasta de nome literal <repositorio>/tmp/tj-g16
# (recusa se ja existir; nada em /tmp) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ14=$(cd "$AQUI/../.." && pwd)
[ -d "$RAIZ14/tmp" ] || mkdir "$RAIZ14/tmp" || exit 2
[ ! -e "$RAIZ14/tmp/tj-g16" ] || { echo "RECUSADO: $RAIZ14/tmp/tj-g16 ja existe (remova a mao)"; exit 2; }
mkdir "$RAIZ14/tmp/tj-g16" || exit 2
T="$RAIZ14/tmp/tj-g16"
MB=$(( 10000 + ($$ % 3000) * 20 ))   # marcadores de sleep unicos por execucao (os mutantes rodam varias copias em paralelo)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g16.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g16.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
MARCA="g16t-$$-$RANDOM-$(date +%s%N)"; export G16TEST_MARK="$MARCA"
orfaos() {  # PIDs vivos (exceto este shell) cujo ambiente tem a marca unica desta execucao: so processos criados por este teste
  local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" = "$$" ] && continue
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qx "G16TEST_MARK=$MARCA" && [ "$(cut -d' ' -f3 "$d/stat" 2>/dev/null)" != Z ] && echo "$p"; done
}
mata_orfaos() { local p; for p in $(orfaos); do kill -KILL "$p" 2>/dev/null; done; sleep 0.3; }
limpa_tmp() { cd "$RAIZ14/tmp" && find tj-g16 -delete; }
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
blk 'confere_placa "NVIDIA GeForce RTX 4090, 12.0, 32607" || exit 2'; [ $? = 2 ] && ok "outro nome de placa com capacidade 12.0 recusa" || ko "placa nome"
# GPU vazia
blk 'confere_vazia ""'; [ $? = 0 ] && ok "lista vazia = GPU vazia" || ko "vazia"
blk 'confere_vazia "123, /usr/bin/algo" || exit 2'; [ $? = 2 ] && ok "processo na lista = ocupada" || ko "ocupada"
# I6 do microbench (sondador) e veredito
printf '123, /x/microbench_g16-abc\n' > "$T/sonda-com.txt"; printf '\n' > "$T/sonda-sem.txt"
blk "i6_micro $T/sonda-com.txt"; [ $? = 0 ] && ok "I6: processo microbench_g16 apareceu" || ko "I6 com"
blk "i6_micro $T/sonda-sem.txt || exit 2"; [ $? = 2 ] && ok "I6: processo ausente recusa" || ko "I6 sem"
v() { printf '%s\n' "$1" > "$T/o.txt"; blk "veredito_micro $T/o.txt $2"; cat "$T/saida.txt"; }
[ "$(v 'VEREDITO: PASSA (medida valida)' 0)" = VALIDO ] && ok "veredito PASSA rc0 = VALIDO" || ko "veredito valido"
[ "$(v $'GRAFO-INDISPONIVEL: captura: x\nVEREDITO: PASSA (medida valida)' 0)" = VALIDO ] && ok "grafo indisponivel e resultado explicito, nao invalida o estagio" || ko "veredito grafo indisponivel"
[ "$(v 'VEREDITO: REPROVA (nao finito)' 101)" = REPROVA ] && ok "veredito REPROVA" || ko "veredito reprova"
[ "$(v 'VEREDITO: PASSA (x)' 124)" = "SEM PROVA" ] && ok "PASSA com rc de teto = SEM PROVA" || ko "veredito rc124"
[ "$(v 'IGNORADO: sem GPU' 0)" = "SEM PROVA" ] && ok "IGNORADO = SEM PROVA" || ko "veredito ignorado"
[ "$(v 'VEREDITO: SEM PROVA (x)' 101)" = "SEM PROVA" ] && ok "SEM PROVA do teste = SEM PROVA" || ko "veredito sem prova"
[ "$(v $'VEREDITO: PASSA (x)\nIGNORADO: sem GPU' 0)" = "SEM PROVA" ] && ok "PASSA com IGNORADO = SEM PROVA" || ko "veredito ignorado com PASSA"
[ "$(v $'VEREDITO: PASSA (x)\nVEREDITO: SEM PROVA (y)' 0)" = "SEM PROVA" ] && ok "PASSA com VEREDITO: SEM PROVA = SEM PROVA" || ko "veredito sem prova com PASSA"
# ambiente limpo: cada uma das sete variaveis de chave do motor reprova
blk 'ambiente_limpo'; [ $? = 0 ] && ok "ambiente sem chaves do motor = limpo" || ko "ambiente limpo"
for vv in LASTRO_GEMV LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE LASTRO_RASCUNHO LASTRO_CACHE LASTRO_CACHE_FIOS LASTRO_LANC; do
  blk "export $vv=x; ambiente_limpo || exit 2"; [ $? = 2 ] && ok "ambiente com $vv definida nao e limpo" || ko "ambiente limpo com $vv"
  blk "export $vv=; ambiente_limpo || exit 2"; [ $? = 2 ] && ok "ambiente com $vv VAZIA mas definida nao e limpo" || ko "ambiente limpo com $vv vazia"
done
# tabelas_micro: as duas tabelas com cabecalho e dados
printf 'a\nb\n' > "$T/est.tsv"; printf 'a\nb\n' > "$T/est.resumo.tsv"
blk "tabelas_micro $T/est"; [ $? = 0 ] && ok "tabelas_micro: duas tabelas com dados" || ko "tabelas_micro ok"
printf 'a\n' > "$T/est.resumo.tsv"; blk "tabelas_micro $T/est || exit 2"; [ $? = 2 ] && ok "tabelas_micro: resumo so com cabecalho recusa" || ko "tabelas_micro resumo curto"
: > "$T/est.tsv"; printf 'a\nb\n' > "$T/est.resumo.tsv"; blk "tabelas_micro $T/est || exit 2"; [ $? = 2 ] && ok "tabelas_micro: tsv vazio recusa" || ko "tabelas_micro tsv vazio"
blk "tabelas_micro $T/nao-existe || exit 2"; [ $? = 2 ] && ok "tabelas_micro: tabela ausente recusa" || ko "tabelas_micro ausente"
# calcula_estado: VALIDA so com rc 0, ambiente limpo e os quatro VALIDO
ce() { blk "calcula_estado $1"; cat "$T/saida.txt"; }
[ "$(ce '0 limpo VALIDO VALIDO VALIDO VALIDO')" = VALIDA ] && ok "estado: tudo valido = VALIDA" || ko "estado valida"
[ "$(ce '3 limpo VALIDO VALIDO VALIDO VALIDO')" = INVALIDA ] && ok "estado: rc 3 = INVALIDA" || ko "estado rc"
[ "$(ce '0 sujo VALIDO VALIDO VALIDO VALIDO')" = INVALIDA ] && ok "estado: ambiente nao limpo = INVALIDA" || ko "estado ambiente"
for i in 1 2 3 4; do a=(VALIDO VALIDO VALIDO VALIDO); a[$((i-1))]="SEM PROVA"; [ "$(ce "0 limpo ${a[0]// /_} ${a[1]// /_} ${a[2]// /_} ${a[3]// /_}")" = INVALIDA ] && ok "estado: veredito $i diferente de VALIDO = INVALIDA" || ko "estado veredito $i"; done
[ "$(ce '0 limpo VALIDO VALIDO VALIDO nao-rodou')" = INVALIDA ] && ok "estado: estagio nao rodou = INVALIDA" || ko "estado nao-rodou"
# escreve_validade: formato exato, hashes das tabelas, ausente quando falta, nunca sobrescreve
mkdir -p "$T/val"; for e in isolados gdn cauda token; do printf 'x %s\n' "$e" > "$T/val/$e.tsv"; printf 'r %s\n' "$e" > "$T/val/$e.resumo.tsv"; done; rm -f "$T/val/token.resumo.tsv"
blk "escreve_validade $T/val VALIDA 0 limpo VALIDO VALIDO VALIDO VALIDO"
VV="$T/val/validade-g16.txt"
[ "$(sed -n 1p "$VV")" = "G16-VALIDADE v1" ] && [ "$(tail -n 1 "$VV")" = "FIM-VALIDADE" ] && grep -qx "estado=VALIDA" "$VV" && grep -qx "rc=0" "$VV" && grep -qx "chaves_ambiente=limpo" "$VV" && grep -qx "veredito_gdn=VALIDO" "$VV" && grep -qx "gdn_tsv_sha256=$(sha256sum "$T/val/gdn.tsv" | cut -d' ' -f1)" "$VV" && grep -qx "token_resumo_sha256=ausente" "$VV" && [ "$(wc -l < "$VV")" = 17 ] && ok "validade: formato, 17 linhas, hashes das tabelas e 'ausente' quando falta" || ko "validade: $(cat "$VV")"
blk "set -C; escreve_validade $T/val VALIDA 0 limpo VALIDO VALIDO VALIDO VALIDO || exit 2"; [ $? = 2 ] && ok "validade: nao sobrescreve (noclobber)" || ko "validade sobrescreveu"
# saneamento
blk 'echo "GPU-aaaaaaaa-1111-2222-3333-444444444444 10.0.0.5 /home/fulano/x" | limpa'
[ "$(cat "$T/saida.txt")" = "GPU-<uuid> <ip> /<home>/x" ] && ok "limpa remove uuid, ip e home" || ko "limpa"
# janela-g16.sh: recusas sem ambiente
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/janela-g16.sh" preflight 2>&1 | head -1 | grep -q "defina G16_ENV" ) && ok "janela-g16 recusa sem G16_ENV" || ko "janela sem env"
printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=/nao\n' > "$T/g16.env"
( env -i PATH="$PATH" HOME="$HOME" G16_ENV="$T/g16.env" G16_SAIDA="$T/s1" G16_TETO=9999 "$AQUI/janela-g16.sh" preflight 2>&1 | grep -q "G16_TETO invalido" ) && ok "teto acima do maximo recusa" || ko "teto"
( env -i PATH="$PATH" HOME="$HOME" G16_ENV="$T/g16.env" G16_SAIDA="$T/s2" G16_ESTAGIOS="zz" "$AQUI/janela-g16.sh" preflight 2>&1 | grep -q "estagio 'zz' invalido" ) && ok "estagio invalido recusa" || ko "estagio"
( env -i PATH="$PATH" HOME="$HOME" G16_ENV="$T/g16.env" G16_SAIDA="$T/s3" "$AQUI/janela-g16.sh" janela 2>&1 | grep -q "sem preflight" ) && ok "janela sem preflight recusa" || ko "janela sem preflight"
for vv in LASTRO_GEMV LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE LASTRO_RASCUNHO LASTRO_CACHE LASTRO_CACHE_FIOS LASTRO_LANC; do
  ( env -i PATH="$PATH" HOME="$HOME" G16_ENV="$T/g16.env" G16_SAIDA="$T/s4-$vv" "$vv=x" "$AQUI/janela-g16.sh" preflight 2>&1 | grep -q "chave do motor" ) && ok "janela recusa com $vv no ambiente" || ko "janela com $vv"
done
# wrapper com ssh e tar falsos: confere os comandos e que nenhum UUID aparece
mkdir -p "$T/bin"; mk bin/ssh 'echo "SSH: $*" >> "$LOG_FAKE"; case "$*" in *"tar -C"*) cat > "$TAR_FAKE";; *) timeout 3 cat > /dev/null;; esac; exit 0'
printf 'export G16_SSH_ALVO=alvo-ficticio\nexport G16_RAIZ_REMOTA=g16\nexport G16_ENV_REMOTO=g16/g16.env\nexport G16_ENVELOPE_REMOTO=janela-gpu-strata.sh\n' > "$T/local.env"
TAR_FAKE="$T/pacote.tar" LOG_FAKE="$T/ssh.log" PATH="$T/bin:$PATH" G16_LOCAL_ENV="$T/local.env" "$AQUI/lanca-g16.sh" --dry-run > "$T/lanca.out" 2>&1; rc=$?
if [ $rc = 0 ] && grep -q -- "--dry-run --teto 1500 -- env G16_ENV=" "$T/ssh.log" && grep -q "janela-g16.sh preflight" "$T/ssh.log" && grep -q "compila-g16.sh" "$T/ssh.log" && ! grep -Eq 'GPU-[0-9a-f]{8}' "$T/ssh.log" "$T/lanca.out"; then ok "lanca-g16 --dry-run monta preflight e envelope com teto 1500, sem UUID"; else ko "lanca dry-run (rc=$rc)"; cat "$T/lanca.out" "$T/ssh.log" 2>/dev/null | head; fi
# --- harness Rust (guardas de texto; o teste real so roda na GPU): nenhuma chave de motor e fixada, o ambiente e recusado, a saida e por prefixo NOVO, o modo G tem resultado explicito quando a captura falha ---
MG="$AQUI/../../rust/moe-rt/tests/microbench_g16.rs"
! grep -v '^ *//' "$MG" | grep -q 'define_chave\|define_fios\|set_var\|remove_var' && ok "microbench_g16.rs: nao fixa nem altera nenhuma chave (sem define_chave*, define_fios, set_var, remove_var)" || ko "microbench_g16.rs: fixa ou altera chave/ambiente"
for k in LASTRO_GEMV LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE LASTRO_RASCUNHO LASTRO_CACHE LASTRO_CACHE_FIOS LASTRO_LANC; do grep -q "\"$k\"" "$MG" && ok "microbench_g16.rs: confere_ambiente recusa $k" || ko "microbench_g16.rs: sem recusa de $k"; done
grep -q 'GRAFO-INDISPONIVEL' "$MG" && grep -q '"grafo", "disponivel", 0' "$MG" && grep -q 'create_new(true)' "$MG" && ok "microbench_g16.rs: GRAFO-INDISPONIVEL explicito, grafo/disponivel no resumo, saida em arquivo NOVO" || ko "microbench_g16.rs: sem GRAFO-INDISPONIVEL, grafo/disponivel ou create_new"
grep -q 'catch_unwind(' "$MG" && grep -q 'unsafe { op.async_on' "$MG" && grep -q 'sc.record(op)' "$MG" && ok "microbench_g16.rs: captura (Scope::record) sob catch_unwind, async_on e sync_on nos modos a e b" || ko "microbench_g16.rs: modos de lancamento"
[ "$(grep -c 'falha_g = Some(' "$MG")" = 3 ] && [ "$(grep -c 'modos.retain(|&x| x != Modo::G)' "$MG")" = 2 ] && grep -q 'ordem_modos(rodada, &modos_todos)' "$MG" && ! grep -q 'executa(cena, m, 1).unwrap_or_else\|executa(cena, m, n).unwrap_or_else' "$MG" && ok "microbench_g16.rs: as tres fases de G (equivalencia, contadores, repeticoes) tratam falha de lancamento do replay sem derrubar B e A" || ko "microbench_g16.rs: tratamento de falha de G"
[ "$(grep -c '^#\[ignore' "$MG")" = 4 ] && grep -q 'LASTRO_GPU_TESTES' "$MG" && ok "microbench_g16.rs: quatro testes de GPU em #[ignore], gate LASTRO_GPU_TESTES" || ko "microbench_g16.rs: ignore/gate"
# --- pacote do lanca-g16 (capturado pelo ssh falso): cobre CADA entrada do CONGELADO, sem sobra; arvore de destino nova e com versoes antigas; manifesto confere antes de compilar ---
RAIZ10=$(cd "$AQUI/../.." && pwd)
PASTA10=$(basename "$AQUI")
{ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA10/CONGELADO.sha256"; } | sort -u > "$T/manifesto.txt"
if [ -s "$T/pacote.tar" ]; then tar -tf "$T/pacote.tar" | grep -v '/$' | sort -u > "$T/membros.txt"; else : > "$T/membros.txt"; fi
comm -23 "$T/manifesto.txt" "$T/membros.txt" > "$T/faltam.txt"; comm -13 "$T/manifesto.txt" "$T/membros.txt" > "$T/sobram.txt"
[ -s "$T/manifesto.txt" ] && [ ! -s "$T/faltam.txt" ] && ok "pacote do lanca-g16 cobre TODAS as entradas do CONGELADO (e leva o proprio manifesto): $(wc -l < "$T/manifesto.txt") arquivos" || ko "pacote do lanca-g16 nao cobre o CONGELADO; faltam: $(head -3 "$T/faltam.txt" | tr '\n' ' ')"
[ ! -s "$T/sobram.txt" ] && ok "pacote do lanca-g16 nao leva nada fora do CONGELADO" || ko "pacote do lanca-g16 leva fora do CONGELADO: $(head -3 "$T/sobram.txt" | tr '\n' ' ')"
grep -Eq 'tar -C [^ ]+ -xmf -' "$T/ssh.log" && ok "lanca-g16: a extracao remota usa tar -xmf (substitui versoes antigas, nao as preserva)" || ko "lanca: extracao remota sem -xmf: $(grep -c . "$T/ssh.log") linhas no ssh.log"
transporta() {  # $1 = destino; $2 = antigo: pre-popula versoes antigas de arquivos que o manifesto exige (o tar -xm substitui)
  local D=$1 f; mkdir -p "$D"
  if [ "${2:-}" = antigo ]; then
    for f in qual-runs/$PASTA10/janela-g16.sh qual-runs/$PASTA10/compila-g16.sh rust/moe-rt/src/lib.rs; do mkdir -p "$D/$(dirname "$f")"; echo antigo > "$D/$f"; done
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
# compilacao real do pacote extraido em destino NOVO (sem GPU; target em ~/.cache; moe-monitor e dependencia de preparacao, ligada do repositorio local): G16_SEM_COMPILACAO=1 pula (so os mutantes)
if [ "${G16_SEM_COMPILACAO:-}" != 1 ]; then
  ln -s "$RAIZ10/rust/moe-monitor" "$T/dest-novo/rust/moe-monitor" 2>/dev/null
  ( cd "$T/dest-novo/rust/moe-rt" && export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/g16-pacote" CUDA_VISIBLE_DEVICES= && cargo test --release --offline --lib --no-run && cargo test --release --offline --no-run --test microbench_g16 ) > "$T/cargo-pacote.txt" 2>&1 && ok "compilacao dos testes (lib e microbench_g16) no destino extraido do pacote, sem GPU" || ko "compilacao do pacote em destino novo: $(grep -E '^error' "$T/cargo-pacote.txt" | head -3 | tr '\n' ';')"
else
  echo "pulado: compilacao do pacote (G16_SEM_COMPILACAO=1)"
fi
printf 'export G16_SSH_ALVO=a\nexport G16_RAIZ_REMOTA=/abs\nexport G16_ENV_REMOTO=g16/g16.env\nexport G16_ENVELOPE_REMOTO=j\n' > "$T/ruim.env"
G16_LOCAL_ENV="$T/ruim.env" "$AQUI/lanca-g16.sh" --dry-run 2>&1 | grep -q "caminho relativo simples" && ok "lanca-g16 recusa caminho remoto absoluto" || ko "lanca caminho"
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
# --- o teste do microbench: as sete chaves de motor saem do ambiente (herdadas somem), saidas de outras unidades saem, o prefixo e o nome do teste chegam ---
mk fake-env.sh 'echo "GEMV=${LASTRO_GEMV-removido} GEMVE=${LASTRO_GEMV_EXPERT-removido} GRADE=${LASTRO_EXPERTS_GRADE-removido} RASC=${LASTRO_RASCUNHO-removido} CACHE=${LASTRO_CACHE-removido} FIOS=${LASTRO_CACHE_FIOS-removido} LANC=${LASTRO_LANC-removido} G15S=${LASTRO_G15_SAIDA-removido} G13M=${LASTRO_G13_MICRO_SAIDA-removido} GPU=${LASTRO_GPU_TESTES-ausente} OUT=${LASTRO_G16_MICRO_SAIDA-ausente} ARGS=$*" > "$ENVF"'
(
  export ENVF="$T/env-visto.txt" LASTRO_GEMV=v1 LASTRO_GEMV_EXPERT=v1 LASTRO_EXPERTS_GRADE=ref LASTRO_RASCUNHO=fixo LASTRO_CACHE=paralelo LASTRO_CACHE_FIOS=7 LASTRO_LANC=grafo LASTRO_G15_SAIDA=/herdada LASTRO_G13_MICRO_SAIDA=/herdada13
  source "$T/limpa.sh"; registra() { :; }; recusa() { exit 2; }; source "$T/funcs.sh"
  UUID=x; GROOT=g
  lanca_micro 10 "$T/fake-env.sh" gdn "$T/pref"; espera_lastro
)
[ "$(cat "$T/env-visto.txt" 2>/dev/null)" = "GEMV=removido GEMVE=removido GRADE=removido RASC=removido CACHE=removido FIOS=removido LANC=removido G15S=removido G13M=removido GPU=1 OUT=$T/pref ARGS=gpu_g16_gdn --exact --ignored --nocapture --test-threads=1" ] && ok "lanca_micro: as sete chaves herdadas somem, saidas de outras unidades somem, LASTRO_GPU_TESTES=1, prefixo e teste gpu_g16_gdn --exact --ignored" || ko "lanca_micro: $(cat "$T/env-visto.txt" 2>/dev/null)"
! grep -v '^ *#' "$AQUI/janela-g16.sh" "$AQUI/lanca-g16.sh" "$AQUI/compila-g16.sh" | grep -Eq 'LASTRO_(GEMV|GEMV_EXPERT|EXPERTS_GRADE|RASCUNHO|CACHE|CACHE_FIOS|LANC)=' && ok "roteiro: nenhuma atribuicao de chave do motor" || ko "roteiro: atribui chave do motor"
for vv in LASTRO_GEMV LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE LASTRO_RASCUNHO LASTRO_CACHE LASTRO_CACHE_FIOS LASTRO_LANC; do grep -q -e "-u $vv " "$AQUI/janela-g16.sh" && ok "roteiro: remove $vv do ambiente do teste" || ko "roteiro: nao remove $vv"; done
# acha_binario: exatamente um executavel sem extensao
mkdir -p "$T/deps0" "$T/deps1" "$T/deps2"
blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: nenhum binario recusa" || ko "acha_binario 0"
printf '#!/bin/sh\n' > "$T/deps1/microbench_g16-aaaa"; chmod +x "$T/deps1/microbench_g16-aaaa"; : > "$T/deps1/microbench_g16-aaaa.d"; : > "$T/deps1/microbench_g16-aaaa.rmeta"; chmod +x "$T/deps1/microbench_g16-aaaa.d" "$T/deps1/microbench_g16-aaaa.rmeta"; printf '#!/bin/sh\n' > "$T/deps1/fechamento_g4e-bbbb"; chmod +x "$T/deps1/fechamento_g4e-bbbb"
blk "acha_binario $T/deps1"; [ $? = 0 ] && [ "$(cat "$T/saida.txt")" = "$T/deps1/microbench_g16-aaaa" ] && ok "acha_binario: um executavel (ignora .d, .rmeta e outros testes)" || ko "acha_binario 1: $(cat "$T/saida.txt")"
cp "$T/deps1/microbench_g16-aaaa" "$T/deps2/microbench_g16-aaaa"; cp "$T/deps1/microbench_g16-aaaa" "$T/deps2/microbench_g16-cccc"; chmod +x "$T/deps2"/microbench_g16-*
blk "acha_binario $T/deps2 || exit 2"; [ $? = 2 ] && ok "acha_binario: dois binarios (ambiguo) recusa" || ko "acha_binario 2"
printf '#!/bin/sh\n' > "$T/deps0/microbench_g16-nx"; blk "acha_binario $T/deps0 || exit 2"; [ $? = 2 ] && ok "acha_binario: arquivo nao executavel nao conta" || ko "acha_binario nx"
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
mkdir -p "$T/pf-exist" "$T/jn-exist/bruto"; printf 'log de outra execucao\n' > "$T/pf-exist/preflight-g16.log"
printf 'log de outra execucao\n' > "$T/jn-exist/janela-g16.log"; : > "$T/jn-exist/.preflight-ok"
A1=$(sha256sum "$T/pf-exist/preflight-g16.log" | cut -d' ' -f1); A2=$(sha256sum "$T/jn-exist/janela-g16.log" | cut -d' ' -f1)
env -i PATH="$PATH" HOME="$HOME" G16_ENV="$T/g16.env" G16_SAIDA="$T/pf-exist" "$AQUI/janela-g16.sh" preflight > "$T/o1.txt" 2>&1; r1=$?
env -i PATH="$PATH" HOME="$HOME" G16_ENV="$T/g16.env" G16_SAIDA="$T/jn-exist" "$AQUI/janela-g16.sh" janela > "$T/o2.txt" 2>&1; r2=$?
B1=$(sha256sum "$T/pf-exist/preflight-g16.log" | cut -d' ' -f1); B2=$(sha256sum "$T/jn-exist/janela-g16.log" | cut -d' ' -f1)
[ "$r1" = 2 ] && [ "$A1" = "$B1" ] && ok "preflight com pasta/log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "preflight pre-existente rc=$r1 sha $A1 $B1"
[ "$r2" = 2 ] && [ "$A2" = "$B2" ] && grep -q "o log ja existe" "$T/o2.txt" && ok "janela com log pre-existente: rc 2 e log intacto (mesmo sha)" || ko "janela pre-existente rc=$r2 sha $A2 $B2"
mkdir -p "$T/jn-novo/bruto"; : > "$T/jn-novo/.preflight-ok"
env -i PATH="$PATH" HOME="$HOME" G16_ENV="$T/g16.env" G16_SAIDA="$T/jn-novo" "$AQUI/janela-g16.sh" janela > "$T/o3.txt" 2>&1; r3=$?
[ "$r3" = 2 ] && grep -q "RECUSADO" "$T/jn-novo/janela-g16.log" && grep -q "FIM (interrompida) rc=2" "$T/jn-novo/janela-g16.log" && ok "recusa DEPOIS de criar o log novo: RECUSADO e FIM (interrompida) no log desta execucao" || ko "log novo rc=$r3: $(cat "$T/jn-novo/janela-g16.log" 2>/dev/null)"
# processo que ignora TERM e KILL (alive falso para PID fixo): ATENCAO no log da janela e identificadores preservados
(
  source "$T/limpa.sh"; LOGP="$T/log-ignora.txt"; : > "$LOGP"; registra() { echo "$*" >> "$LOGP"; }; recusa() { exit 2; }; source "$T/funcs.sh"
  alive() { [ "$1" = 4242424 ]; }
  SONDA_PID=4242424; LASTRO_PID=; LASTRO_ARVORE=; ESPERA_TERM=1
  derruba; echo "rc=$?" >> "$LOGP"; echo "SONDA_PID=$SONDA_PID" >> "$LOGP"
)
grep -q "ATENCAO: processo do roteiro sobreviveu" "$T/log-ignora.txt" && grep -q "rc=1" "$T/log-ignora.txt" && grep -q "SONDA_PID=4242424" "$T/log-ignora.txt" && ok "processo que ignora TERM/KILL: ATENCAO no log, rc 1, identificador preservado" || ko "ignora TERM/KILL: $(cat "$T/log-ignora.txt")"
# --- compila-g16.sh recusa sem ambiente; as contagens e o filtro do cubin sao reais ---
( env -i PATH="$PATH" HOME="$HOME" "$AQUI/compila-g16.sh" 2>&1 | head -1 | grep -q "defina G16_ENV" ) && ok "compila-g16 recusa sem G16_ENV" || ko "compila sem env"
TCU=$(sed -n 's/^TESTE_CUBIN=//p' "$AQUI/compila-g16.sh"); MG16="$AQUI/../../rust/moe-rt/tests/microbench_g16.rs"
[ -n "$TCU" ] && [ "$(grep -c "^fn $TCU" "$MG16")" = 1 ] && [ "$(grep -B1 "^fn $TCU" "$MG16" | grep -c '^#\[test\]')" = 1 ] && ok "compila-g16: o TESTE_CUBIN ($TCU) e exatamente um #[test] do microbench_g16" || ko "compila-g16: TESTE_CUBIN '$TCU' nao e um unico #[test]"
grep -q '^exige "testes puros do microbench_g16" 14 10 "" --test microbench_g16$' "$AQUI/compila-g16.sh" && grep -q '^exige "os kernels do microbench ate o cubin sm_120" 1 1 "cubin ok: 4 " --test microbench_g16 "$TESTE_CUBIN" -- --exact --nocapture$' "$AQUI/compila-g16.sh" && ok "compila-g16: as duas etapas com as contagens exatas (14/10 e 1/1 com cubin ok: 4)" || ko "compila-g16: etapas"
NT=$(grep -c '^#\[test\]' "$MG16"); NI=$(grep -c '^#\[ignore' "$MG16"); [ "$NT" = 14 ] && [ "$NI" = 4 ] && ok "microbench_g16.rs tem 14 #[test] e 4 #[ignore] (14 anunciados, 10 passam)" || ko "microbench_g16.rs: $NT testes, $NI ignorados"
grep -q 'LASTRO_EXIGE_TILEIRAS=1' "$AQUI/compila-g16.sh" && ok "compila-g16 exige o tileiras" || ko "compila-g16 sem LASTRO_EXIGE_TILEIRAS"
mkdir -p "$T/fcargo"; printf '#!/bin/sh\ncat "$FAKE_SAIDA"; exit ${FAKE_RC:-0}\n' > "$T/fcargo/cargo"; chmod +x "$T/fcargo/cargo"
sed -n '/^exige() {/,/^}/p' "$AQUI/compila-g16.sh" > "$T/exige.sh"
exige_com() {  # $1 = saida falsa, $2 = rc falso, $3 = esperados (n np extra); devolve o rc de exige
  printf '%b' "$1" > "$T/fsaida.txt"
  ( EX="$T/exige.sh"; export FAKE_SAIDA="$T/fsaida.txt" FAKE_RC=$2 PATH="$T/fcargo:$PATH"; T=60; . "$EX"; eval "exige rot $3 --lib x" ) > /dev/null 2>&1
}
exige_com 'running 14 tests\ntest result: ok. 10 passed; 0 failed; 4 ignored\n' 0 '14 10 ""'; [ $? = 0 ] && ok "exige: 14 anunciados com 10 passando e 4 ignorados = ok" || ko "exige: 14/10"
exige_com 'running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out\n' 0 '14 10 ""'; [ $? = 4 ] && ok "exige: ZERO testes com rc 0 e recusado (rc 4)" || ko "exige: zero testes passou"
exige_com 'running 13 tests\ntest result: ok. 10 passed; 0 failed\n' 0 '14 10 ""'; [ $? = 4 ] && ok "exige: numero diferente de testes e recusado" || ko "exige: contagem"
exige_com 'running 14 tests\ntest result: ok. 0 passed; 0 failed\n' 0 '14 10 ""'; [ $? = 4 ] && ok "exige: 14 anunciados mas zero passando e recusado" || ko "exige: zero passando"
exige_com 'running 14 tests\ntest result: FAILED. 9 passed; 1 failed\n' 101 '14 10 ""'; [ $? = 4 ] && ok "exige: teste falho e recusado" || ko "exige: falha"
exige_com 'running 1 test\ntest result: ok. 1 passed; 0 failed\n' 0 '1 1 "cubin ok: 4 "'; [ $? = 4 ] && ok "exige: sem a linha cubin ok: 4 e recusado" || ko "exige: sem cubin ok"
exige_com 'running 1 test\ncubin ok: 4 kernels\ntest result: ok. 1 passed; 0 failed\n' 0 '1 1 "cubin ok: 4 "'; [ $? = 0 ] && ok "exige: com cubin ok: 4 passa" || ko "exige: cubin ok"
# --- janela de ponta a ponta com binario e nvidia-smi FALSOS, numa arvore falsa (sem GPU, sem rede); a validade escrita e aceita pelo LEITOR REAL do analisador ---
if [ "$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)" -ge $((24 * 1048576)) ]; then
  E="$T/e2e"; R="$E/raiz"; PQ="$R/qual-runs/G16-FALSO"; mkdir -p "$PQ" "$R/rust/moe-rt/target/release/deps" "$E/bin" "$E/cuda"
  cp "$AQUI/janela-g16.sh" "$PQ/janela-g16.sh"; printf 'criterio falso\n' > "$PQ/CRITERIO.md"
  ( cd "$R" && sha256sum qual-runs/G16-FALSO/CRITERIO.md > "$PQ/CONGELADO.sha256" )
  printf 'x\n' > "$E/groot.gguf"
  printf 'export LASTRO_GPU_UUID=GPU-00000000-0000-0000-0000-000000000000\nexport GROOT_GGUF=%s\nexport G16_CUDA_HOME=%s\n' "$E/groot.gguf" "$E/cuda" > "$E/g16.env"
  cat > "$E/bin/nvidia-smi" <<'EON'
#!/usr/bin/env bash
case "$*" in
  *name,compute_cap*) echo "NVIDIA GeForce RTX 5090, 12.0, 32607";;
  *power.limit*) echo "575.00 W";;
  *query-compute-apps*) [ -e "$E2E_RODANDO" ] && [ -z "${E2E_SEM_I6:-}" ] && echo "123, /x/microbench_g16-fake"; true;;
  *memory.used*) echo 400;;
esac
exit 0
EON
  cat > "$R/rust/moe-rt/target/release/deps/microbench_g16-fake" <<'EON'
#!/usr/bin/env bash
# binario falso: $1 = nome do teste (gpu_g16_<estagio>); escreve as duas tabelas e o veredito conforme E2E_REPROVA_ESTAGIO (isolados|gdn|cauda|token) e E2E_GRAFO_FALHA
: > "$E2E_RODANDO"; sleep 1.5
e=${1#gpu_g16_}
echo "AMB: GEMV=${LASTRO_GEMV-ausente} GEMVE=${LASTRO_GEMV_EXPERT-ausente} GRADE=${LASTRO_EXPERTS_GRADE-ausente} RASC=${LASTRO_RASCUNHO-ausente} CACHE=${LASTRO_CACHE-ausente} FIOS=${LASTRO_CACHE_FIOS-ausente} LANC=${LASTRO_LANC-ausente}"
p=$LASTRO_G16_MICRO_SAIDA
set -C
printf 'cenario\tmodo\n%s\tb\n' "$e" > "$p.tsv"; printf 'forma\tchave\tvalor\n_placa\testagio\t%s\n' "$e" > "$p.resumo.tsv"
rm -f "$E2E_RODANDO"
[ -n "${E2E_SEM_TABELA:-}" ] && : >| "$p.resumo.tsv"
[ -n "${E2E_GRAFO_FALHA:-}" ] && echo "GRAFO-INDISPONIVEL: captura: falso"
if [ "$e" = "${E2E_REPROVA_ESTAGIO:-nenhum}" ]; then echo "VEREDITO: REPROVA (falso)"; exit 101; fi
echo "VEREDITO: PASSA (falso)"; exit 0
EON
  chmod +x "$E/bin/nvidia-smi" "$R/rust/moe-rt/target/release/deps/microbench_g16-fake"
  janela_falsa() {  # $1 = nome da pasta de saida; demais = variaveis de ambiente extras. Cria o preflight "a mao" (o preflight real confere o sha do GGUF de 20 GB)
    local S="$E/saida-$1"; shift
    mkdir -p "$S/bruto"
    { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g16.sh" | cut -d' ' -f1; sha256sum "$R/rust/moe-rt/target/release/deps/microbench_g16-fake" | cut -d' ' -f1; } > "$S/.preflight-ok"
    env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G16_ENV="$E/g16.env" G16_SAIDA="$S" "$@" "$PQ/janela-g16.sh" janela > "$E/out-$$.txt" 2>&1; echo $? > "$E/rc-$$.txt"
    JLOG="$S/janela-g16.log"
  }
  leitor() {  # o LEITOR REAL de validade do analisador (mesmo formato que o produtor): imprime OK ou o erro
    python3 -I - "$AQUI/analisa-g16.py" "$1" <<'PY' 2>&1
import importlib.util, sys
sp = importlib.util.spec_from_file_location("a", sys.argv[1]); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
try:
    m.le_validade(sys.argv[2]); print("OK")
except m.ErroAnalise as e:
    print("ERRO:", e)
PY
  }
  janela_falsa a LASTRO_GEMV=v1 LASTRO_GEMV_EXPERT=v1 LASTRO_EXPERTS_GRADE=ref
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "chave do motor" "$E/out-$$.txt" && ok "janela falsa: ambiente com chaves do motor recusa (rc 2)" || ko "janela falsa a (rc=$(cat "$E/rc-$$.txt")): $(tail -n 3 "$E/out-$$.txt")"
  janela_falsa b
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && for e in isolados gdn cauda token; do grep -q "G16-$e veredito: VALIDO" "$JLOG" || false; done && grep -q "I6 G16-gdn: processo microbench_g16 apareceu" "$JLOG" && ok "janela falsa: isolados, gdn, cauda e token VALIDOS, rc 0, I6 e tabelas conferidos" || ko "janela falsa b (rc=$(cat "$E/rc-$$.txt")): $(tail -n 12 "$JLOG" 2>/dev/null)"
  [ "$(grep -n '^== G16-' "$JLOG" | sed 's/^[0-9]*:== G16-\([a-z0-9]*\) .*/\1/' | tr '\n' ' ')" = "isolados gdn cauda token " ] && ok "janela falsa: ordem dos estagios isolados, gdn, cauda, token" || ko "janela falsa: ordem dos estagios"
  ! grep -Eq 'GPU-[0-9a-fA-F]{8}|/home/' "$JLOG" && ok "janela falsa: log sem UUID nem home" || ko "janela falsa: log com dado pessoal"
  grep -q "AMB: GEMV=ausente GEMVE=ausente GRADE=ausente RASC=ausente CACHE=ausente FIOS=ausente LANC=ausente" "$E/saida-b/bruto/gdn.out" && ok "janela falsa: o teste ve as sete chaves ausentes" || ko "janela falsa: ambiente do teste"
  VB="$E/saida-b/validade-g16.txt"
  [ "$(sed -n 1p "$VB")" = "G16-VALIDADE v1" ] && grep -qx "estado=VALIDA" "$VB" && grep -qx "rc=0" "$VB" && grep -qx "chaves_ambiente=limpo" "$VB" && grep -qx "veredito_token=VALIDO" "$VB" && [ "$(tail -n 1 "$VB")" = "FIM-VALIDADE" ] && ok "validade-g16: VALIDA, rc 0, ambiente limpo, os quatro estagios VALIDO" || ko "validade b: $(head -10 "$VB" 2>/dev/null)"
  gh=0; for e in isolados gdn cauda token; do grep -qx "${e}_tsv_sha256=$(sha256sum "$E/saida-b/$e.tsv" | cut -d' ' -f1)" "$VB" && grep -qx "${e}_resumo_sha256=$(sha256sum "$E/saida-b/$e.resumo.tsv" | cut -d' ' -f1)" "$VB" || gh=1; done
  [ $gh = 0 ] && ok "validade-g16: os oito hashes batem com as tabelas gravadas" || ko "validade b: hashes das tabelas"
  [ "$(leitor "$E/saida-b")" = OK ] && ok "validade REAL aceita pelo leitor real do analisador (mesmas chaves, mesma ordem)" || ko "leitor do analisador rejeitou a validade real: $(leitor "$E/saida-b")"
  janela_falsa c E2E_REPROVA_ESTAGIO=gdn
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "G16-gdn veredito: REPROVA" "$JLOG" && grep -q "G16-token veredito: VALIDO" "$JLOG" && grep -qx "estado=INVALIDA" "$E/saida-c/validade-g16.txt" && grep -qx "veredito_gdn=REPROVA" "$E/saida-c/validade-g16.txt" && grep -qx "rc=3" "$E/saida-c/validade-g16.txt" && ok "janela falsa: gdn REPROVA (os outros estagios continuam) = INVALIDA, rc 3" || ko "janela falsa c: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa d E2E_SEM_I6=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "NAO apareceu na lista da placa" "$JLOG" && grep -q "G16-isolados veredito: SEM PROVA" "$JLOG" && grep -qx "estado=INVALIDA" "$E/saida-d/validade-g16.txt" && ok "janela falsa: sem I6 = SEM PROVA, INVALIDA" || ko "janela falsa d: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa e G16_ESTAGIOS="isolados gdn"
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -qx "veredito_cauda=nao-rodou" "$E/saida-e/validade-g16.txt" && grep -qx "estado=INVALIDA" "$E/saida-e/validade-g16.txt" && grep -qx "cauda_tsv_sha256=ausente" "$E/saida-e/validade-g16.txt" && ok "janela falsa: so dois estagios (rc 0) = INVALIDA, os outros nao-rodou e hash ausente" || ko "janela falsa e: $(cat "$E/saida-e/validade-g16.txt" 2>/dev/null | head -10)"
  janela_falsa f E2E_GRAFO_FALHA=1
  [ "$(cat "$E/rc-$$.txt")" = 0 ] && grep -q "GRAFO-INDISPONIVEL: captura: falso" "$JLOG" && grep -qx "estado=VALIDA" "$E/saida-f/validade-g16.txt" && ok "janela falsa: GRAFO-INDISPONIVEL e registrado no log e nao invalida a janela" || ko "janela falsa f: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa s E2E_SEM_TABELA=1
  [ "$(cat "$E/rc-$$.txt")" = 3 ] && grep -q "as duas tabelas faltam ou estao vazias" "$JLOG" && grep -q "G16-isolados veredito: SEM PROVA" "$JLOG" && grep -qx "estado=INVALIDA" "$E/saida-s/validade-g16.txt" && ok "janela falsa: tabela vazia = SEM PROVA, INVALIDA" || ko "janela falsa s: $(tail -n 8 "$JLOG" 2>/dev/null)"
  janela_falsa g G16_TETO=70
  grep -q "teto unico 70 s" "$JLOG" && grep -q "G16-isolados veredito" "$JLOG" && ok "janela falsa: teto unico menor e aceito" || ko "janela falsa g"
  janela_falsa t G16_TETO=1201
  grep -q "G16_TETO invalido" "$E/out-$$.txt" && ok "janela falsa: teto unico acima de 1200 recusa" || ko "janela falsa t: $(head -2 "$E/out-$$.txt")"
  # validade pre-existente: a janela recusa e nao toca o arquivo
  mkdir -p "$E/saida-h/bruto"; : > "$E/saida-h/.preflight-ok"; printf 'validade de outra execucao\n' > "$E/saida-h/validade-g16.txt"; VH=$(sha256sum "$E/saida-h/validade-g16.txt" | cut -d' ' -f1)
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G16_ENV="$E/g16.env" G16_SAIDA="$E/saida-h" "$PQ/janela-g16.sh" janela > "$E/out-h.txt" 2>&1; rh=$?
  [ "$rh" = 2 ] && grep -q "validade-g16.txt ja existe" "$E/out-h.txt" && [ "$(sha256sum "$E/saida-h/validade-g16.txt" | cut -d' ' -f1)" = "$VH" ] && [ ! -e "$E/saida-h/janela-g16.log" ] && ok "validade pre-existente: rc 2, arquivo intacto, nenhum log novo" || ko "validade pre-existente (rc=$rh)"
  # preflight de outro binario: o marcador nao confere
  S="$E/saida-m"; mkdir -p "$S/bruto"; { sha256sum "$PQ/CRITERIO.md" "$PQ/janela-g16.sh" | cut -d' ' -f1; echo 0000; } > "$S/.preflight-ok"
  env -i PATH="$E/bin:$PATH" HOME="$HOME" E2E_RODANDO="$E/rodando-$$" G16_ENV="$E/g16.env" G16_SAIDA="$S" "$PQ/janela-g16.sh" janela > "$E/out-m.txt" 2>&1; r=$?
  [ "$r" = 2 ] && grep -q "outro criterio, roteiro ou binario" "$S/janela-g16.log" && ok "janela: marcador de outro binario recusa" || ko "janela marcador binario (rc=$r)"
  # CONGELADO adulterado
  printf 'adulterado\n' >> "$PQ/CRITERIO.md"
  janela_falsa n
  [ "$(cat "$E/rc-$$.txt")" = 2 ] && grep -q "CONGELADO.sha256 nao confere" "$JLOG" && ok "janela: criterio adulterado recusa (CONGELADO)" || ko "janela congelado (rc=$(cat "$E/rc-$$.txt"))"
else
  echo "pulado: janela falsa de ponta a ponta (memoria disponivel < 24 GiB neste computador)"
fi
mata_orfaos; [ -z "$(orfaos)" ] && ok "nenhum processo sintetico deste teste sobrou" || ko "sobrou processo sintetico: $(orfaos)"
[ $F = 0 ] && echo "test-janela-g16: OK" || { echo "test-janela-g16: $F falha(s)"; exit 1; }
