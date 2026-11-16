#!/usr/bin/env bash
# Compila o teste g12_integra NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G12_ENV=<arquivo de ambiente> compila-g12.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G12_ENV:?defina G12_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G12_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G12_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G12_TETO_COMPILA:-1800}" cargo test --release --no-run --test g12_integra || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
# Preflight de compilacao e de regra, SEM GPU. Cada etapa tem de rodar EXATAMENTE o numero esperado de testes e passar todos (zero testes nunca passa):
# o despacho (regra de queda e chaves, 6 testes da biblioteca com o filtro gemv_despacho), os testes puros do g12_integra e o ea ate o CUBIN sm_120
# nas 3 matrizes de expert (microbench_g11, --exact, linha "cubin ok:"; exige o tileiras). Falha = NAO lance a janela.
T=${G12_TETO_COMPILA:-1800}
TESTE_CUBIN=candidatos_de_expert_compilam_ate_o_ir_e_ate_o_cubin_nas_tres_matrizes
exige() {  # $1 = rotulo, $2 = testes que "running" anuncia, $3 = testes que passam (o resto e #[ignore]), $4 = linha extra exigida (ou vazio), demais = argumentos do cargo test
  local rot=$1 n=$2 np=$3 extra=$4 out rc; shift 4
  out=$(CUDA_VISIBLE_DEVICES= LASTRO_EXIGE_TILEIRAS=1 timeout --foreground -k 10 "$T" cargo test --release "$@" 2>&1); rc=$?
  printf '%s\n' "$out"
  { [ "$rc" = 0 ] && printf '%s\n' "$out" | grep -q "^running $n tests\?\$" && printf '%s\n' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; } || { echo "FALHA: $rot (esperado: running $n, $np passando; nao lance a janela)"; exit 4; }
  [ -z "$extra" ] || printf '%s\n' "$out" | grep -q "^$extra" || { echo "FALHA: $rot sem a linha '$extra' (nao lance a janela)"; exit 4; }
}
exige "testes do despacho" 6 6 "" --lib gemv_despacho
exige "testes puros do g12_integra" 17 14 "" --test g12_integra
exige "o ea ate o cubin nas 3 matrizes de expert" 1 1 "cubin ok:" --test microbench_g11 "$TESTE_CUBIN" -- --exact --nocapture
n=0; for f in target/release/deps/g12_integra-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  g12_integra"; done
[ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario g12_integra-<hash>, achei $n"; exit 3; }
