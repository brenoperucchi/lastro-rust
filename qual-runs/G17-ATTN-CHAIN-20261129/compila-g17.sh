#!/usr/bin/env bash
# Compila o teste g17_integra (mais encadeia_gpu e o teste do cubin do kernel de contagem da atencao encadeada) NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G17_ENV=<arquivo de ambiente> compila-g17.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela; CARGO_TARGET_DIR, se definida, vale para o cargo e para a conferencia do binario). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G17_ENV:?defina G17_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G17_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G17_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
[[ "${G17_TETO_COMPILA:-1800}" =~ ^[1-9][0-9]{0,5}$ ]] || { echo "RECUSADO: G17_TETO_COMPILA invalido '${G17_TETO_COMPILA}' (inteiro positivo; 0 desligaria o timeout)"; exit 2; }
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G17_TETO_COMPILA:-1800}" cargo test --release --no-run --test g17_integra --test g17_count_kernel --test encadeia_gpu || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
# Preflight de compilacao e de regra, SEM GPU. Cada etapa tem de rodar EXATAMENTE o numero esperado de testes e passar todos (zero testes nunca passa); as contagens estao nos argumentos das linhas `exige` abaixo (a fonte unica: nenhum numero e repetido aqui).
# Inclui o kernel novo da atencao encadeada (contagem de nao finitos) ate o CUBIN sm_120 nas 3 formas do Groot (g17_count_kernel, "cubin ok: 3"). Falha = NAO lance a janela.
T=${G17_TETO_COMPILA:-1800}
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
exige "testes dos eventos por kernel (chave, amostragem, contadores, fila, guardas de fonte)" 30 30 "" --lib event_profile::tests
exige "testes puros do encadeia_gpu" 21 10 "" --test encadeia_gpu
exige "testes puros do g17_integra (roteiro, bracos, hash; 3 de GPU ignorados)" 16 13 "" --test g17_integra
exige "testes da chave LASTRO_S3_FUSE e guardas de fonte do caminho fundido" 7 7 "" --lib s3_fuse::tests
exige "testes da chave LASTRO_ATTN_CHAIN, contadores de finitude e guardas de fonte da atencao encadeada" 10 10 "" --lib attn_chain::tests
exige "o kernel de contagem de nao finitos ate o cubin sm_120 (IR com as comparacoes, os selects e a reducao)" 1 1 "cubin ok: 3 " --test g17_count_kernel -- --nocapture
for alvo in g17_integra encadeia_gpu; do
  n=0; for f in "${CARGO_TARGET_DIR:-target}"/release/deps/$alvo-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  $alvo"; done
  [ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario $alvo-<hash>, achei $n"; exit 3; }
done
