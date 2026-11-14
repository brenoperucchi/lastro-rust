#!/usr/bin/env bash
# G-1, rodada 2: dump completo por camada (prefill + N passos de decode greedy) no llama.cpp em CPU. Sem GPU.
# Uso: g1-rodada2.sh <pasta-de-saida> <arquivo-do-prompt> [passos]   (G1_RE troca o filtro de tensores). Devolve o codigo do g1-dump (124 = teto).
set -u
AQUI=$(dirname "$0"); source "$AQUI/g1-comum.sh"; exige LASTRO_REF_BUILD GROOT_GGUF
B="$LASTRO_REF_BUILD/bin"; M=$GROOT_GGUF
O=${1:?pasta}; PF=${2:?arquivo do prompt}; N=${3:-4}
[ -s "$PF" ] || { echo "prompt vazio ou ausente: $PF" >&2; exit 2; }
mkdir -p "$O" || exit 2
export CUDA_VISIBLE_DEVICES=
# nomes ancorados no numero da camada: nao pegam as copias " (reshaped)"
RE=${G1_RE:-'model.input_embed|attn_norm-[0-9]+|attn_output-[0-9]+|linear_attn_out-[0-9]+|conv_state_last-[0-9]+|attn_residual-[0-9]+|attn_post_norm-[0-9]+|ffn_moe_topk-[0-9]+|ffn_moe_weights-[0-9]+|ffn_moe_weights_norm-[0-9]+|ffn_shexp_gated-[0-9]+|ffn_out-[0-9]+|l_out-[0-9]+|new_state-[0-9]+|result_norm|result_output'}
timeout 1500 "$B/g1-dump" -m "$M" -p "$(cat "$PF")" -ngl 0 -t 16 -c 4096 -b 4096 -ub 4096 --g1-dir "$O" --g1-re "$RE" --g1-steps "$N" >"$O.out" 2>"$O.err"; R=$?
echo "rc=$R" > "$O.rc"
exit "$R"
