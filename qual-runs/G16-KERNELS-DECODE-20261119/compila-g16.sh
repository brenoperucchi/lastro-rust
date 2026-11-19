#!/usr/bin/env bash
# Compila o teste microbench_g16 NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G16_ENV=<arquivo de ambiente> compila-g16.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela; CARGO_TARGET_DIR, se definida, vale para o cargo e para a conferencia do binario). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G16_ENV:?defina G16_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G16_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G16_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G16_TETO_COMPILA:-1800}" cargo test --release --no-run --test microbench_g16 || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
# Preflight de compilacao, SEM GPU. A etapa tem de rodar EXATAMENTE o numero esperado de testes e passar todos (zero testes nunca passa): os testes puros do microbench_g16 (14 anunciados, 10 passam,
# os 4 de GPU sao #[ignore]) e, no mesmo teste, a compilacao dos kernels novos (norma, alpha/beta F32, router, porta) ate o CUBIN sm_120 (linha "cubin ok: 4 "; exige o tileiras). Falha = NAO lance a janela.
T=${G16_TETO_COMPILA:-1800}
TESTE_CUBIN=kernels_do_microbench_compilam_ate_o_ir_e_ate_o_cubin
exige() {  # $1 = rotulo, $2 = testes que "running" anuncia, $3 = testes que passam (o resto e #[ignore]), $4 = linha extra exigida (ou vazio), demais = argumentos do cargo test
  local rot=$1 n=$2 np=$3 extra=$4 out rc; shift 4
  out=$(CUDA_VISIBLE_DEVICES= LASTRO_EXIGE_TILEIRAS=1 timeout --foreground -k 10 "$T" cargo test --release "$@" 2>&1); rc=$?
  printf '%s\n' "$out"
  { [ "$rc" = 0 ] && printf '%s\n' "$out" | grep -q "^running $n tests\?\$" && printf '%s\n' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; } || { echo "FALHA: $rot (esperado: running $n, $np passando; nao lance a janela)"; exit 4; }
  [ -z "$extra" ] || printf '%s\n' "$out" | grep -q "^$extra" || { echo "FALHA: $rot sem a linha '$extra' (nao lance a janela)"; exit 4; }
}
exige "testes puros do microbench_g16" 14 10 "" --test microbench_g16
exige "os kernels do microbench ate o cubin sm_120" 1 1 "cubin ok: 4 " --test microbench_g16 "$TESTE_CUBIN" -- --exact --nocapture
n=0; for f in "${CARGO_TARGET_DIR:-target}"/release/deps/microbench_g16-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  microbench_g16"; done
[ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario microbench_g16-<hash>, achei $n"; exit 3; }
