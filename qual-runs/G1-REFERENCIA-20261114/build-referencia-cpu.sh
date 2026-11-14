#!/usr/bin/env bash
# Build de referencia SO CPU do llama.cpp, compilado na maquina de uso (GGML_NATIVE), sem CUDA. Fonte intocado.
# Uso: LLAMA_SRC=<fonte> LASTRO_REF_BUILD=<pasta do build> ./build-referencia-cpu.sh   (escreve build.status na pasta do build)
set -u
AQUI=$(dirname "$0"); source "$AQUI/g1-comum.sh"; exige LLAMA_SRC LASTRO_REF_BUILD
export CUDA_VISIBLE_DEVICES=
mkdir -p "$LASTRO_REF_BUILD" || exit 2
cmake -S "$LLAMA_SRC" -B "$LASTRO_REF_BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF > "$LASTRO_REF_BUILD/cmake.log" 2>&1 || { C=$?; echo "cmake rc=$C" > "$LASTRO_REF_BUILD/build.status"; exit "$C"; }
cmake --build "$LASTRO_REF_BUILD" -j 24 --target llama-completion llama-tokenize llama-eval-callback llama-perplexity llama-cli > "$LASTRO_REF_BUILD/make.log" 2>&1; C=$?
echo "make rc=$C" > "$LASTRO_REF_BUILD/build.status"
exit "$C"
