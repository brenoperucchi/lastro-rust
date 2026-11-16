#!/usr/bin/env bash
# Compila o teste perfil_g10 NO computador da 5090, SEM GPU (CUDA_VISIBLE_DEVICES vazio) e FORA do envelope (o Strata continua no ar). Uso: G10_ENV=<arquivo de ambiente> compila-g10.sh
# So le a copia do repositorio e escreve em rust/moe-rt/target (nada fora dela). Imprime o sha256 do binario gerado. Criterio: CRITERIO.md ao lado.
set -u; set -C
ENVF=${G10_ENV:?defina G10_ENV}
[ -f "$ENVF" ] && [ -r "$ENVF" ] || { echo "RECUSADO: G10_ENV nao e um arquivo legivel"; exit 2; }
# shellcheck disable=SC1090
source "$ENVF"
CUDA_HOME_=${G10_CUDA_HOME:-/usr/local/cuda}
export PATH="$HOME/.cargo/bin:$CUDA_HOME_/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere (a copia do repositorio nao e a congelada)"; exit 2; }
cd "$RAIZ/rust/moe-rt" || exit 2
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "${G10_TETO_COMPILA:-1800}" cargo test --release --no-run --test perfil_g10 || { echo "FALHA: a compilacao nao terminou bem"; exit 3; }
# Preflight de compilacao e de regra, SEM GPU: o despacho (regra de queda), os testes puros do perfil_g10 (inclui a chave v2a fixada) e a compilacao do v2a ate o CUBIN sm_120 nas 11 formas (exige o tileiras). Falha = NAO lance a janela.
T=${G10_TETO_COMPILA:-1800}
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "$T" cargo test --release --lib gemv_despacho || { echo "FALHA: testes do despacho (nao lance a janela)"; exit 4; }
CUDA_VISIBLE_DEVICES= timeout --foreground -k 10 "$T" cargo test --release --test perfil_g10 || { echo "FALHA: testes puros do perfil_g10 (nao lance a janela)"; exit 4; }
CUDA_VISIBLE_DEVICES= LASTRO_EXIGE_TILEIRAS=1 timeout --foreground -k 10 "$T" cargo test --release --test microbench_g8 candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas -- --nocapture || { echo "FALHA: o v2a nao compilou ate o cubin (nao lance a janela)"; exit 4; }
n=0; for f in target/release/deps/perfil_g10-*; do case ${f##*/} in *.*) continue;; esac; [ -f "$f" ] && [ -x "$f" ] || continue; n=$((n+1)); echo "binario: $(sha256sum "$f" | cut -d' ' -f1)  perfil_g10"; done
[ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario perfil_g10-<hash>, achei $n"; exit 3; }
