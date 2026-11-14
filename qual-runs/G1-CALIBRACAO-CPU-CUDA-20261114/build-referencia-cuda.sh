#!/usr/bin/env bash
# Build CUDA (sm_86 so) do MESMO commit do llama.cpp, com o lado de CPU identico ao build de referencia so CPU do G-1
# (mesmos GGML_NATIVE/LLAMAFILE/CPU_REPACK, mesmo compilador C/C++). Compilar nao toca a GPU (CUDA_VISIBLE_DEVICES vazio).
# Uso: LLAMA_SRC=.. LASTRO_REF_BUILD=.. LASTRO_REF_BUILD_CUDA=.. CUDA_HOME=.. ./build-referencia-cuda.sh   (escreve build.status na pasta do build)
# Nao altera LASTRO_REF_BUILD nem a pasta build/ da arvore do llama.cpp: recusa se a pasta de saida for uma delas.
set -u
AQUI=$(cd "$(dirname "$0")" && pwd); source "$AQUI/../G1-REFERENCIA-20261114/g1-comum.sh"
exige LLAMA_SRC LASTRO_REF_BUILD LASTRO_REF_BUILD_CUDA CUDA_HOME
export CUDA_VISIBLE_DEVICES=
COMMIT_OK=0893ec98f5eafad36a43a72cd1c3723d72b0d03a
ARCH=${G1CAL_CUDA_ARCH:-86}
R() { realpath -m -- "$1"; }
SAIDA=$(R "$LASTRO_REF_BUILD_CUDA")
[ "$SAIDA" != "$(R "$LASTRO_REF_BUILD")" ] || { echo "saida igual ao build CPU de referencia: recusado" >&2; exit 2; }
[ "$SAIDA" != "$(R "$LLAMA_SRC/build")" ] || { echo "saida igual a build/ da arvore do llama.cpp: recusado" >&2; exit 2; }
case "$SAIDA/" in "$(R "$LASTRO_REF_BUILD")"/*|"$(R "$LLAMA_SRC")"/*) echo "saida dentro do build CPU ou da arvore do llama.cpp: recusado" >&2; exit 2;; esac
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "sem nvcc em CUDA_HOME/bin: build CUDA impossivel" >&2; exit 2; }
[ "$(git -C "$LLAMA_SRC" rev-parse HEAD)" = "$COMMIT_OK" ] || { echo "commit do llama.cpp diferente de $COMMIT_OK" >&2; exit 2; }
[ -z "$(git -C "$LLAMA_SRC" status --porcelain --untracked-files=no)" ] || { echo "arvore do llama.cpp suja" >&2; exit 2; }
CACHE=$LASTRO_REF_BUILD/CMakeCache.txt
[ -r "$CACHE" ] || { echo "sem CMakeCache.txt no build CPU de referencia" >&2; exit 2; }
v() { sed -n "s/^$1:[A-Z]*=//p" "$CACHE" | head -n 1; }
CC=$(v CMAKE_C_COMPILER); CXX=$(v CMAKE_CXX_COMPILER)
# lado de CPU identico: as opcoes que importam tem de ser as mesmas do build de referencia
[ "$(v GGML_NATIVE)" = ON ] && [ "$(v GGML_LLAMAFILE)" = ON ] && [ "$(v GGML_CPU_REPACK)" = ON ] && [ "$(v GGML_CUDA)" = OFF ] || { echo "build CPU de referencia nao tem NATIVE/LLAMAFILE/REPACK=ON e CUDA=OFF" >&2; exit 2; }
[ -z "$(v CMAKE_CXX_FLAGS)" ] && [ -z "$(v CMAKE_C_FLAGS)" ] || { echo "build CPU de referencia com flags extras" >&2; exit 2; }
mkdir -p "$SAIDA" || exit 2
{ echo "cc=$CC"; "$CC" --version | head -n 1; echo "cxx=$CXX"; "$CXX" --version | head -n 1; "$CUDA_HOME/bin/nvcc" --version | tail -n 2; echo "arch=$ARCH commit=$COMMIT_OK"; } > "$SAIDA/identidade-build.txt" 2>&1
export CUDACXX=$CUDA_HOME/bin/nvcc
# GCC mais novo que o suportado pelo nvcc: o compilador de host do nvcc continua sendo o mesmo; a flag so afeta os .cu
EXTRA=${G1CAL_CUDA_FLAGS:-}
cmake -S "$LLAMA_SRC" -B "$SAIDA" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_CUDA_COMPILER="$CUDACXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" ${EXTRA:+-DCMAKE_CUDA_FLAGS="$EXTRA"} \
  -DGGML_NATIVE=ON -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON -DLLAMA_CURL=OFF > "$SAIDA/cmake.log" 2>&1 || { C=$?; echo "cmake rc=$C" > "$SAIDA/build.status"; exit "$C"; }
cmake --build "$SAIDA" -j "${G1CAL_JOBS:-24}" --target llama-completion llama-tokenize llama-eval-callback llama-perplexity > "$SAIDA/make.log" 2>&1; C=$?
echo "make rc=$C" > "$SAIDA/build.status"
exit "$C"
