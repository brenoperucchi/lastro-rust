#!/usr/bin/env bash
# G-1, rodada 1: tokenizacao e geracao greedy curta no llama.cpp em CPU. Sem GPU. Devolve o primeiro codigo != 0.
set -u
AQUI=$(dirname "$0"); source "$AQUI/g1-comum.sh"; exige LASTRO_REF_BUILD GROOT_GGUF
B="$LASTRO_REF_BUILD/bin"; M=$GROOT_GGUF
O=${1:?pasta de saida}; mkdir -p "$O" || exit 2
export CUDA_VISIBLE_DEVICES=
P=$(cat "$AQUI/prompts/p1-curto.txt")
"$B/llama-tokenize" -m "$M" -p "$P" --ids --no-bos 2>"$O/tokenize.err" >"$O/tokenize.out"; T=$?
echo "tokenize rc=$T" > "$O/rc.txt"
[ "$T" -eq 0 ] || exit "$T"
timeout 900 "$B/llama-completion" -m "$M" -ngl 0 -t 16 -c 512 -n 24 --temp 0 --seed 1 --no-warmup -no-cnv -p "$P" >"$O/completion.out" 2>"$O/completion.err"; C=$?
echo "completion rc=$C" >> "$O/rc.txt"
exit "$C"
