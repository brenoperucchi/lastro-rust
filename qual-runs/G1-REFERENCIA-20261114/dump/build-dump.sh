#!/usr/bin/env bash
# Compila g1-dump contra o build CPU de referencia (fonte do llama.cpp intocado). Sem CUDA.
set -eu
: "${LLAMA_SRC:?falta LLAMA_SRC}"; : "${LASTRO_REF_BUILD:?falta LASTRO_REF_BUILD}"
S=$LLAMA_SRC; B=$LASTRO_REF_BUILD/bin
g++ -std=c++17 -O1 "$(dirname "$0")/g1-dump.cpp" -o "$B/g1-dump" -I$S/common -I$S/include -I$S/ggml/include -I$S/src -I$S/vendor -L$B -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$B
