#!/usr/bin/env bash
# Testa sem modelo e sem GPU que os roteiros do G-1 propagam o codigo de saida da ferramenta e recusam entradas ausentes.
set -u
AQUI=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d -p "${TMPDIR:-$HOME/.cache}" g1teste.XXXXXX) || exit 2
ok=0; falha=0
chk() { if [ "$2" = "$3" ]; then ok=$((ok+1)); else falha=$((falha+1)); echo "FALHOU: $1 (esperava $3, deu $2)"; fi; }
mkdir -p "$T/bin"; printf 'x' > "$T/p.txt"
for cod in 0 7; do
  printf '#!/usr/bin/env bash\nexit %s\n' "$cod" > "$T/bin/g1-dump"; chmod +x "$T/bin/g1-dump"
  LASTRO_REF_BUILD=$T GROOT_GGUF=/nada "$AQUI/g1-rodada2.sh" "$T/o$cod" "$T/p.txt" 1; chk "rodada2 devolve $cod" $? $cod
  [ "$(cat "$T/o$cod.rc")" = "rc=$cod" ]; chk "arquivo rc coerente ($cod)" $? 0
done
env -u LASTRO_REF_BUILD -u GROOT_GGUF "$AQUI/g1-rodada2.sh" "$T/x" "$T/p.txt" >/dev/null 2>&1; chk "recusa sem variaveis" $? 2
LASTRO_REF_BUILD=$T GROOT_GGUF=/nada "$AQUI/g1-rodada2.sh" "$T/x" "$T/vazio.txt" >/dev/null 2>&1; chk "recusa prompt ausente" $? 2
printf '#!/usr/bin/env bash\nexit 5\n' > "$T/bin/llama-tokenize"; chmod +x "$T/bin/llama-tokenize"
LASTRO_REF_BUILD=$T GROOT_GGUF=/nada "$AQUI/g1-rodada1.sh" "$T/r1" >/dev/null 2>&1; chk "rodada1 devolve falha da tokenizacao" $? 5
[ ! -e "$T/r1/completion.out" ]; chk "rodada1 nao segue depois da falha da tokenizacao" $? 0
# limpeza sem rm recursivo: apaga o que o proprio teste criou e a pasta (mktemp) vazia
find "$T" -mindepth 1 -delete 2>/dev/null; rmdir "$T" 2>/dev/null
echo "ok=$ok falha=$falha"; [ "$falha" -eq 0 ]
