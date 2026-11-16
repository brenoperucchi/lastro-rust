#!/usr/bin/env bash
# Compila o teste microbench_g7 NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G7_ENV=<arquivo de ambiente> compila-g7.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G7_ENV:?defina G7_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G7_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G7_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G7_TETO_COMPILA:-1800}" cargo test --release --no-run --test microbench_g7 || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
n=0; for f in target/release/deps/microbench_g7-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  microbench_g7"; done
[ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario microbench_g7-<hash>, achei $n"; exit 3; }
