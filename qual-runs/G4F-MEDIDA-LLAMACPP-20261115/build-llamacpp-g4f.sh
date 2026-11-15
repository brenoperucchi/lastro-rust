#!/usr/bin/env bash
# G4f: build NOVO do llama-server no MESMO commit e com as MESMAS opcoes do build CUDA do G-1 (calibracao), em pasta nova. Compilar nao toca a GPU.
# Uso: LLAMA_SRC=.. LASTRO_REF_BUILD_CUDA=.. LASTRO_G4F_BUILD=.. CUDA_HOME=.. ./build-llamacpp-g4f.sh   (escreve build.status na pasta nova)
# Recusa se a pasta nova ja existir, se for o build do G-1, o build/ da arvore do llama.cpp ou ficar dentro dela.
set -u; set -C
for v in LLAMA_SRC LASTRO_REF_BUILD_CUDA LASTRO_G4F_BUILD CUDA_HOME; do [ -n "${!v:-}" ] || { echo "falta a variavel $v" >&2; exit 2; }; done
export CUDA_VISIBLE_DEVICES=
COMMIT_OK=0893ec98f5eafad36a43a72cd1c3723d72b0d03a
R() { realpath -m -- "$1"; }
SAIDA=$(R "$LASTRO_G4F_BUILD")
[ ! -e "$SAIDA" ] || { echo "a pasta $SAIDA ja existe: use pasta nova" >&2; exit 2; }
[ "$SAIDA" != "$(R "$LASTRO_REF_BUILD_CUDA")" ] || { echo "saida igual ao build CUDA do G-1: recusado" >&2; exit 2; }
case "$SAIDA/" in "$(R "$LLAMA_SRC")"/*|"$(R "$LASTRO_REF_BUILD_CUDA")"/*) echo "saida dentro da arvore do llama.cpp ou do build do G-1: recusado" >&2; exit 2;; esac
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "sem nvcc em CUDA_HOME/bin" >&2; exit 2; }
[ "$(git -C "$LLAMA_SRC" rev-parse HEAD)" = "$COMMIT_OK" ] || { echo "commit do llama.cpp diferente de $COMMIT_OK" >&2; exit 2; }
[ -z "$(git -C "$LLAMA_SRC" status --porcelain)" ] || { echo "arvore do llama.cpp com alteracoes" >&2; exit 2; }
mkdir -p "$SAIDA" || exit 2
# compiladores e flags: os mesmos do build do G-1, lidos do CMakeCache dele
c() { grep -m1 "^$1:" "$LASTRO_REF_BUILD_CUDA/CMakeCache.txt" | cut -d= -f2-; }
CC=$(c CMAKE_C_COMPILER); CXX=$(c CMAKE_CXX_COMPILER)
[ -n "$CC" ] && [ -n "$CXX" ] || { echo "nao li os compiladores do CMakeCache do G-1" >&2; exit 2; }
export CUDACXX=$CUDA_HOME/bin/nvcc
cmake -S "$LLAMA_SRC" -B "$SAIDA" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="$CUDACXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
  -DGGML_NATIVE=ON -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON -DLLAMA_CURL=OFF > "$SAIDA/cmake.log" 2>&1 || { C=$?; echo "cmake rc=$C" > "$SAIDA/build.status"; exit "$C"; }
cmake --build "$SAIDA" -j "${G4F_JOBS:-24}" --target llama-server > "$SAIDA/make.log" 2>&1; C=$?
echo "make rc=$C" > "$SAIDA/build.status"
exit "$C"
