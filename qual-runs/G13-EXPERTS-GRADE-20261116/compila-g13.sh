#!/usr/bin/env bash
# Compila o teste g13_integra NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G13_ENV=<arquivo de ambiente> compila-g13.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela; CARGO_TARGET_DIR, se definida, vale para o cargo e para a conferencia do binario). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G13_ENV:?defina G13_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G13_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G13_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G13_TETO_COMPILA:-1800}" cargo test --release --no-run --test g13_integra --test microbench_g13 || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
# Preflight de compilacao e de regra, SEM GPU. Cada etapa tem de rodar EXATAMENTE o numero esperado de testes e passar todos (zero testes nunca passa):
# o despacho (chaves e regra de queda, 7 testes da biblioteca com o filtro gemv_despacho), a chave e o plano do agrupamento (7 testes experts_grade), o moe_gpu (5 testes),
# os testes puros do g13_integra, os do microbench_g13 e os 4 kernels agrupados ate o CUBIN sm_120 (microbench_g13, --exact, linha "cubin ok: 4"; exige o tileiras).
# Falha = NAO lance a janela.
T=${G13_TETO_COMPILA:-1800}
TESTE_CUBIN=kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot
exige() {  # $1 = rotulo, $2 = testes que "running" anuncia, $3 = testes que passam (o resto e #[ignore]), $4 = linha extra exigida (ou vazio), demais = argumentos do cargo test
  local rot=$1 n=$2 np=$3 extra=$4 out rc; shift 4
  out=$(CUDA_VISIBLE_DEVICES= LASTRO_EXIGE_TILEIRAS=1 timeout --foreground -k 10 "$T" cargo test --release "$@" 2>&1); rc=$?
  printf '%s\n' "$out"
  { [ "$rc" = 0 ] && printf '%s\n' "$out" | grep -q "^running $n tests\?\$" && printf '%s\n' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; } || { echo "FALHA: $rot (esperado: running $n, $np passando; nao lance a janela)"; exit 4; }
  [ -z "$extra" ] || printf '%s\n' "$out" | grep -q "^$extra" || { echo "FALHA: $rot sem a linha '$extra' (nao lance a janela)"; exit 4; }
}
exige "testes do despacho" 7 7 "" --lib gemv_despacho
exige "testes do agrupamento (chave, plano, tabela)" 7 7 "" --lib experts_grade
exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests
exige "testes puros do g13_integra" 20 17 "" --test g13_integra
exige "testes puros do microbench_g13" 7 6 "" --test microbench_g13
exige "os 4 kernels agrupados ate o cubin sm_120" 1 1 "cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN" -- --exact --nocapture
for alvo in g13_integra microbench_g13; do
  n=0; for f in "${CARGO_TARGET_DIR:-target}"/release/deps/$alvo-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  $alvo"; done
  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario $alvo-<hash>, achei $n"; exit 3; }
done
