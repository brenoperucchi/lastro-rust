#!/usr/bin/env bash
# Roda um autoteste (script ou comando) com TMPDIR fora do /tmp (RAM) e apaga, no fim, a pasta que criou.
# Uso: roda-autoteste.sh <comando> [args...]
# Base: $LASTRO_TMP_TESTES ou /home/brenoperucchi/.cache/lastro-rust/tmp-testes (cada execucao cria uma subpasta nova com mktemp -d -p).
# Limpeza: trap no EXIT sobre o nome literal que o mktemp devolveu (formato rodada.XXXXXX conferido, a partir da base); find -delete, sem rm recursivo.
set -u
[ "$#" -ge 1 ] || { echo "uso: $0 <comando> [args...]" >&2; exit 2; }
BASE="${LASTRO_TMP_TESTES:-/home/brenoperucchi/.cache/lastro-rust/tmp-testes}"
case "$BASE" in /tmp|/tmp/*|/dev/shm|/dev/shm/*) echo "recuso base em RAM: $BASE" >&2; exit 2;; /*) ;; *) echo "base precisa ser absoluta: $BASE" >&2; exit 2;; esac
mkdir -p -- "$BASE" || exit 2
RUN=$(mktemp -d -p "$BASE" rodada.XXXXXX) || exit 2
NOME=${RUN##*/}
limpa() { case "$NOME" in rodada.??????) [ -d "$BASE/$NOME" ] && { cd "$BASE" && find -- "$NOME" -delete; } ;; esac; }
trap limpa EXIT
trap 'exit 143' INT TERM HUP
export TMPDIR="$RUN"
"$@"
