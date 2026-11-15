#!/usr/bin/env bash
# Autoteste (em memoria, sem GPU) dos blocos confere_parse e confere_bin do janela-g4f.sh. Usa so arquivos novos em mktemp -d; nao apaga nada.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d)
sed -n '/^#FUNC-INICIO/,/^#FUNC-FIM/p' "$AQUI/janela-g4f.sh" > "$T/funcs.sh"
sed -n '/^limpa()/,/^registra()/p' "$AQUI/janela-g4f.sh" | sed '$d' > "$T/limpa.sh"
mk() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$T/$1"; chmod +x "$T/$1"; }
mk ok.sh 'echo "version: 1 (build 1)"; exit 0'
mk rc1_sem_invalid.sh 'echo "algo deu errado"; exit 1'
mk invalid.sh 'echo "error: invalid argument: --x"; exit 1'
mk dorme.sh 'sleep 5'
mk valor_invalido.sh 'echo "error: invalid value for -b"; exit 1'
FALHAS=0
roda() {  # $1 = nome, $2 = esperado (0 passa, 2 recusa), $3 = binario, $4... = blocos
  local n=$1 esp=$2 bin=$3 rc
  ( source "$T/limpa.sh"; registra() { :; }; recusa() { echo "RECUSADO: $*"; exit 2; }
    BIN=$bin; GROOT=/nao.gguf; COMUM=(-c 1); LASTRO_G4F_TIMEOUT_PARSE=1; source "$T/funcs.sh"; confere_parse S1 -b 1 ) > "$T/saida.txt" 2>&1; rc=$?
  if [ "$rc" = "$esp" ]; then echo "ok   $n (rc=$rc)"; else echo "FALHA $n: esperado $esp, veio $rc: $(cat "$T/saida.txt")"; FALHAS=$((FALHAS+1)); fi
}
roda "parse rc0 com version:" 0 "$T/ok.sh"
roda "parse rc0 sem version: (/usr/bin/true)" 2 /usr/bin/true
roda "parse rc1 sem invalid argument (/usr/bin/false)" 2 /usr/bin/false
roda "parse rc1 sem 'invalid argument' (texto qualquer)" 2 "$T/rc1_sem_invalid.sh"
roda "parse invalid argument" 2 "$T/invalid.sh"
roda "parse valor invalido de opcao" 2 "$T/valor_invalido.sh"
roda "parse timeout" 2 "$T/dorme.sh"
# guarda de caminhos
mkdir -p "$T/A/bin" "$T/B/bin"; mk A/bin/llama-server 'true'; mk B/bin/llama-server 'true'; ln -s "$T/A/bin/llama-server" "$T/alias-A"
bin_ok() {  # $1 = BIN, $2 = BUILD
  ( recusa() { exit 2; }; BIN=$1; BUILD=$2; source "$T/funcs.sh"; confere_bin ); }
bin_ok "$T/A/bin/llama-server" "$T/A"; [ $? = 0 ] && echo "ok   bin proprio" || { echo "FALHA bin proprio"; FALHAS=$((FALHAS+1)); }
bin_ok "$T/alias-A" "$T/A"; [ $? = 0 ] && echo "ok   alias do proprio" || { echo "FALHA alias"; FALHAS=$((FALHAS+1)); }
bin_ok "$T/B/bin/llama-server" "$T/A"; [ $? = 2 ] && echo "ok   build A com bin de B recusa" || { echo "FALHA bin de B"; FALHAS=$((FALHAS+1)); }
# prova I6 (PID na lista de processos de computacao + VRAM acima da base B), com nvidia-smi falso
i6() {  # $1 = lista falsa, $2 = vram, $3 = pid
  ( UUID=x; BASE_MIB=500; recusa() { exit 2; }; nvidia-smi() { printf '%s' "$1_LISTA"; }; vram() { echo "$VRAM"; }
    LISTA_=$1; nvidia-smi() { printf '%s\n' "$LISTA_"; }; VRAM=$2; source "$T/funcs.sh"; confere_i6 "$3" ); }
i6 $'111, /usr/bin/algo\n222, llama-server' 9000 222; [ $? = 0 ] && echo "ok   I6 PID presente e VRAM acima da base" || { echo "FALHA I6 presente"; FALHAS=$((FALHAS+1)); }
i6 $'111, /usr/bin/algo' 9000 222; [ $? != 0 ] && echo "ok   I6 PID ausente recusa" || { echo "FALHA I6 ausente"; FALHAS=$((FALHAS+1)); }
i6 $'' 9000 222; [ $? != 0 ] && echo "ok   I6 lista vazia recusa" || { echo "FALHA I6 vazia"; FALHAS=$((FALHAS+1)); }
i6 $'222, llama-server' 400 222; [ $? != 0 ] && echo "ok   I6 VRAM abaixo da base recusa" || { echo "FALHA I6 vram"; FALHAS=$((FALHAS+1)); }
i6 $'2222, llama-server' 9000 222; [ $? != 0 ] && echo "ok   I6 PID parecido (2222) nao conta" || { echo "FALHA I6 parecido"; FALHAS=$((FALHAS+1)); }
[ $FALHAS = 0 ] && echo "test-janela-g4f: OK" || { echo "test-janela-g4f: $FALHAS falha(s)"; exit 1; }
