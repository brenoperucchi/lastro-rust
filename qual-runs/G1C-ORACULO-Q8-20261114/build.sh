#!/usr/bin/env bash
# Compila oraculo.cpp contra o build CPU de referencia do llama.cpp (fonte intocado). Sem CUDA.
# Variaveis: LLAMA_SRC (fonte) e LASTRO_REF_BUILD (saida do build-referencia-cpu.sh); ver ../G1-REFERENCIA-20261114/env-exemplo.sh.
# Uso: ./build.sh            compila e gera fixture-sintetica.bin, identidade.txt e SHA256SUMS
#      ./build.sh LINHA.bin N  tambem gera fixture-linha-groot.bin a partir de uma linha Q8_0 real (N elementos)
set -eu
: "${LLAMA_SRC:?falta LLAMA_SRC}"; : "${LASTRO_REF_BUILD:?falta LASTRO_REF_BUILD}"
S=$LLAMA_SRC; B=$LASTRO_REF_BUILD/bin; AQUI=$(cd "$(dirname "$0")" && pwd)
SAIDA=${G1C_SAIDA:-${TMPDIR:-.}}/g1c-oraculo   # binário fora do build de referência, que mantém a identidade do G-1
g++ -std=c++17 -O1 "$AQUI/oraculo.cpp" -o "$SAIDA" -I"$S/ggml/include" -L"$B" -lggml-cpu -lggml -lggml-base -Wl,-rpath,"$B"
CUDA_VISIBLE_DEVICES= "$SAIDA" "$AQUI/fixture-sintetica.bin"
if [ $# -ge 2 ]; then CUDA_VISIBLE_DEVICES= "$SAIDA" "$AQUI/fixture-linha-groot.bin" "$1" "$2"; fi
{ echo "llama.cpp commit: $(git -C "$S" rev-parse HEAD)"; echo "g++: $(g++ --version | head -1)"; } > "$AQUI/identidade.txt"
(cd "$AQUI" && sha256sum oraculo.cpp build.sh fixture-*.bin identidade.txt > SHA256SUMS)
echo "ok; veja $AQUI/SHA256SUMS"
