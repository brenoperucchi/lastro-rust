#!/usr/bin/env bash
# Compila o teste microbench_g11 NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G11_ENV=<arquivo de ambiente> compila-g11.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G11_ENV:?defina G11_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G11_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G11_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G11_TETO_COMPILA:-1800}" cargo test --release --no-run --test microbench_g11 || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
# Preflight de compilacao SEM GPU: o teste puro leva cada candidato ate o cubin sm_120 (exige o tileiras). Falha = NAO lance a janela.
# O filtro tem de casar com EXATAMENTE um teste (--exact) e a saida tem de trazer "running 1 test" e "cubin ok:": zero testes nunca passa (rc 4).
TESTE_CUBIN=candidatos_de_expert_compilam_ate_o_ir_e_ate_o_cubin_nas_tres_matrizes
OUT=$(CUDA_VISIBLE_DEVICES= LASTRO_EXIGE_TILEIRAS=1 timeout --foreground -k 10 "${G11_TETO_COMPILA:-1800}" cargo test --release --test microbench_g11 "$TESTE_CUBIN" -- --exact --nocapture 2>&1); RC=$?
printf '%s\n' "$OUT"
{ [ "$RC" = 0 ] && printf '%s\n' "$OUT" | grep -q '^running 1 test$' && printf '%s\n' "$OUT" | grep -q '^cubin ok:'; } || { echo "FALHA: o teste de compilacao dos candidatos ate o cubin falhou, nao rodou exatamente 1 teste ou nao imprimiu 'cubin ok:' (nao lance a janela)"; exit 4; }
n=0; for f in target/release/deps/microbench_g11-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  microbench_g11"; done
[ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario microbench_g11-<hash>, achei $n"; exit 3; }
