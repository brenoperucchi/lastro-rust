#!/usr/bin/env bash
# G5: gera as fixtures de ids do `llama-tokenize` (referencia de CPU) para o corpus em corpus/*.txt.
# Uso: LLAMA=<pasta com llama-tokenize e as bibliotecas> GROOT_GGUF=<arquivo .gguf do Groot> ./gera-fixtures.sh [saida.tsv]
#      G5_HASH_MODELO=1 tambem calcula o sha256 do modelo (lento: le o arquivo inteiro).
# Variantes (todas com --no-escape: os bytes do arquivo entram sem processar "\n", "\\" etc.; o arquivo e lido verbatim):
#   padrao         = opcoes padrao do llama-tokenize: BOS so se o modelo pedir (add_bos_token do Groot e falso, entao nao entra) e
#                    tokens especiais ESCRITOS no texto sao reconhecidos (parse_special ligado)
#   sem-bos        = --no-bos. Convencao adotada: no Groot e identica a "padrao" (nao ha BOS a tirar); fica gravada para provar isso
#   sem-especiais  = --no-parse-special: tokens especiais escritos no texto viram texto comum (igual ao g1-dump e ao llama_tokenize
#                    da biblioteca com parse_special=false)
# Nao existe variante "com BOS" no llama-tokenize: ele so poe o BOS se o modelo pedir. O teste Rust cobre o BOS a parte.
set -u
AQUI=$(cd "$(dirname "$0")" && pwd)
: "${LLAMA:?defina LLAMA com a pasta que tem llama-tokenize}"
: "${GROOT_GGUF:?defina GROOT_GGUF}"
FERR="$LLAMA/llama-tokenize"
[ -x "$FERR" ] || { echo "sem executavel: $FERR" >&2; exit 2; }
[ -f "$GROOT_GGUF" ] || { echo "sem modelo: $GROOT_GGUF" >&2; exit 2; }
SAIDA=${1:-$AQUI/fixtures/ids-llamacpp.tsv}
TMP=$(mktemp "${TMPDIR:-/tmp}/g5-fixtures.XXXXXX") || exit 2
HASH_FERR=$(sha256sum "$FERR" | cut -d' ' -f1)
TAM_MODELO=$(stat -c %s "$GROOT_GGUF")
if [ "${G5_HASH_MODELO:-0}" = 1 ]; then HASH_MODELO=$(sha256sum "$GROOT_GGUF" | cut -d' ' -f1); else HASH_MODELO=nao-calculado; fi
{
  echo "# fixtures G5: ids do llama-tokenize; colunas: arquivo-do-corpus <TAB> variante <TAB> ids"
  echo "# llama-tokenize sha256 $HASH_FERR"
  echo "# modelo $(basename "$GROOT_GGUF") bytes $TAM_MODELO sha256 $HASH_MODELO"
  for f in "$AQUI"/corpus/*.txt; do
    n=$(basename "$f")
    for v in padrao sem-bos sem-especiais; do
      case $v in
        padrao) extra="" ;;
        sem-bos) extra="--no-bos" ;;
        sem-especiais) extra="--no-parse-special" ;;
      esac
      # shellcheck disable=SC2086
      ids=$(CUDA_VISIBLE_DEVICES= "$FERR" -m "$GROOT_GGUF" -f "$f" --no-escape --ids --log-disable $extra 2>/dev/null) || { echo "falhou: $n $v" >&2; rm -f "$TMP"; exit 3; }
      printf '%s\t%s\t%s\n' "$n" "$v" "$ids"
    done
  done
} >"$TMP" || { rm -f "$TMP"; exit 3; }
mv "$TMP" "$SAIDA" || { echo "falha ao instalar $SAIDA; fixture anterior preservada" >&2; rm -f "$TMP"; exit 3; }
echo "gravado: $SAIDA ($(grep -vc '^#' "$SAIDA") linhas)"
