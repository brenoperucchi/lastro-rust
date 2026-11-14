#!/usr/bin/env bash
# Compila g1-dump (fonte do G-1, com --g1-forca opcional) contra o build CUDA da calibracao. So compila: nao executa o binario.
# Uso: LLAMA_SRC=.. LASTRO_REF_BUILD_CUDA=.. ./build-dump-cuda.sh
set -eu
: "${LLAMA_SRC:?falta LLAMA_SRC}"; : "${LASTRO_REF_BUILD_CUDA:?falta LASTRO_REF_BUILD_CUDA}"
S=$LLAMA_SRC; B=$LASTRO_REF_BUILD_CUDA/bin
AQUI=$(cd "$(dirname "$0")" && pwd)
g++ -std=c++17 -O1 "$AQUI/../G1-REFERENCIA-20261114/dump/g1-dump.cpp" -o "$B/g1-dump" -I$S/common -I$S/include -I$S/ggml/include -I$S/src -I$S/vendor -L$B -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$B
