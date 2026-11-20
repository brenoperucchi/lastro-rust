#!/usr/bin/env bash
# Compila o teste g16p_integra (mais encadeia_gpu e os microbenchs do cubin) NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G16P_ENV=<arquivo de ambiente> compila-g16p.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela; CARGO_TARGET_DIR, se definida, vale para o cargo e para a conferencia do binario). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G16P_ENV:?defina G16P_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G16P_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G16P_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G16P_TETO_COMPILA:-1800}" cargo test --release --no-run --test g16p_integra --test encadeia_gpu --test microbench_g13 --test microbench_g8 || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
# Preflight de compilacao e de regra, SEM GPU. Cada etapa tem de rodar EXATAMENTE o numero esperado de testes e passar todos (zero testes nunca passa):
# o despacho (7), o rascunho fixo (7), o agrupamento (13), o moe_gpu (5), a copia paralela (10), a chave e o modelo de esperas do encadeia (20 testes da biblioteca: chave, esperas, Pendencia e guardas de estrutura nas fontes),
# os testes puros do encadeia_gpu (16 anunciados, 10 passam, 6 de GPU ignorados), os testes puros do g16p_integra (20 anunciados, 17 passam, 3 de GPU ignorados),
# o v2a denso ate o CUBIN sm_120 (microbench_g8, "cubin ok: 9") e os 4 kernels agrupados ate o CUBIN (microbench_g13, "cubin ok: 4"). Falha = NAO lance a janela.
T=${G16P_TETO_COMPILA:-1800}
TESTE_CUBIN_DENSO=candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas
TESTE_CUBIN_GRADE=kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot
exige() {  # $1 = rotulo, $2 = testes que "running" anuncia, $3 = testes que passam (o resto e #[ignore]), $4 = linha extra exigida (ou vazio), demais = argumentos do cargo test
  local rot=$1 n=$2 np=$3 extra=$4 out rc; shift 4
  out=$(CUDA_VISIBLE_DEVICES= LASTRO_EXIGE_TILEIRAS=1 timeout --foreground -k 10 "$T" cargo test --release "$@" 2>&1); rc=$?
  printf '%s\n' "$out"
  { [ "$rc" = 0 ] && printf '%s\n' "$out" | grep -q "^running $n tests\?\$" && printf '%s\n' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; } || { echo "FALHA: $rot (esperado: running $n, $np passando; nao lance a janela)"; exit 4; }
  [ -z "$extra" ] || printf '%s\n' "$out" | grep -q "^$extra" || { echo "FALHA: $rot sem a linha '$extra' (nao lance a janela)"; exit 4; }
}
exige "testes do despacho" 7 7 "" --lib gemv_despacho
exige "testes do rascunho (chave, contagem, copias)" 7 7 "" --lib rascunho_fixo::tests
exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade
exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests
exige "testes da copia paralela (chave, fios, faixas, pool)" 10 10 "" --lib cache_copia
exige "testes do encadeia (chave, pre-requisitos, esperas, Pendencia)" 22 22 "" --lib encadeia::tests
exige "testes do perfil por segmento (chave, contadores, guardas de fonte)" 10 10 "" --lib perfil_seg::tests
exige "testes puros do encadeia_gpu" 16 10 "" --test encadeia_gpu
exige "testes puros do g16p_integra" 20 17 "" --test g16p_integra
exige "o v2a denso ate o cubin sm_120" 1 1 "cubin ok: 9 " --test microbench_g8 "$TESTE_CUBIN_DENSO" -- --exact --nocapture
exige "os 4 kernels agrupados ate o cubin sm_120" 1 1 "cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN_GRADE" -- --exact --nocapture
for alvo in g16p_integra encadeia_gpu; do
  n=0; for f in "${CARGO_TARGET_DIR:-target}"/release/deps/$alvo-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  $alvo"; done
  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario $alvo-<hash>, achei $n"; exit 3; }
done
