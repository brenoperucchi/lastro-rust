#!/usr/bin/env bash
# Prova por MUTANTES do codigo Rust da unidade A (sem GPU): cada sabotagem de rascunho_fixo.rs, experts_grade.rs ou moe_gpu.rs tem de fazer os testes da biblioteca FALHAREM (ou nao compilar).
# Trabalha numa copia em <repositorio>/tmp/mut-rust-a (nome literal; recusa se ja existir) com CARGO_TARGET_DIR em ~/.cache/cargo-target/lastro-rust-a-mut (nunca em /tmp), em serie. Remove a copia no fim.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
M="$RAIZ/tmp/mut-rust-a"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/lastro-rust-a-mut" CARGO_NET_OFFLINE=true CUDA_VISIBLE_DEVICES=
sub() {  # $1 arquivo, $2 antigo, $3 novo: o antigo tem de aparecer exatamente uma vez
  python3 -I - "$1" "$2" "$3" <<'PY'
import sys
f, a, b = sys.argv[1:]
s = open(f).read()
if s.count(a) != 1:
    print("alvo nao encontrado exatamente uma vez em", f, ":", a[:60]); sys.exit(3)
open(f, "w").write(s.replace(a, b, 1))
PY
}
LISTA=(
"chave-padrao-fixo|src/rascunho_fixo.rs|None => Ok(ChaveRascunho::Ref),|None => Ok(ChaveRascunho::Fixo),|--lib rascunho_fixo"
"subida-aceita-tamanho-errado|src/rascunho_fixo.rs|if destino != origem {|if false {|--lib rascunho_fixo"
"fixo-aloca-diferente-de-zero|src/rascunho_fixo.rs|Contagem { kernel, aloca: 0, sobe: c * comum_sobe|Contagem { kernel, aloca: 1, sobe: c * comum_sobe|--lib rascunho_fixo"
"ref-conta-uma-baixa-a-menos|src/rascunho_fixo.rs|let (comum_aloca, comum_sobe, comum_baixa) = (6, 5, 5);|let (comum_aloca, comum_sobe, comum_baixa) = (6, 5, 4);|--lib rascunho_fixo"
"tabela-sem-checar-destino|src/experts_grade.rs|if destino.len() != 3 * N_EXPERTS_GRADE {|if false {|--lib experts_grade"
"bytes-rascunho-sem-a-tabela|src/moe_gpu.rs|soma.checked_mul(4)?.checked_add(8 * 3 * ne)|soma.checked_mul(4)?.checked_add(0)|--lib moe_gpu::tests"
)
N=0; NOK=0; NF=0
# fase 1: todos os alvos existem exatamente uma vez (nada e criado)
for e in "${LISTA[@]}"; do
  IFS='|' read -r nome arq ant novo alvo <<< "$e"
  python3 -I - "$RAIZ/rust/moe-rt/$arq" "$ant" <<'PY' || { echo "FALHA alvo inexistente em $arq ($nome)"; exit 1; }
import sys
s = open(sys.argv[1]).read()
sys.exit(0 if s.count(sys.argv[2]) == 1 else 3)
PY
  N=$((N+1))
done
mkdir "$M" || exit 2
INICIO=$(date +%s)
for e in "${LISTA[@]}"; do
  IFS='|' read -r nome arq ant novo alvo <<< "$e"
  mkdir "$M/w" || exit 2
  ( cd "$RAIZ" && tar -cf - --exclude=rust/moe-rt/target --exclude=rust/moe-rt/tmp rust/moe-rt qual-runs/G1C-ORACULO-Q8-20261114 qual-runs/A2-LOTE-20261103/roda-cmp-lastro.sh ) | tar -C "$M/w" -xf - || { echo "FALHA copia"; exit 2; }
  ln -s "$RAIZ/rust/moe-monitor" "$M/w/rust/moe-monitor"
  if ! sub "$M/w/rust/moe-rt/$arq" "$ant" "$novo" > "$M/sub.txt" 2>&1; then echo "FALHA mutante $nome (preparo da copia falhou)"; NF=$((NF+1)); (cd "$M" && rm -rf w); continue; fi
  # shellcheck disable=SC2086
  out=$(cd "$M/w/rust/moe-rt" && timeout --foreground -k 10 1500 cargo test --release --offline $alvo 2>&1); rc=$?
  if [ "$rc" != 0 ]; then echo "ok   mutante $nome detectado (rc=$rc)"; NOK=$((NOK+1)); else echo "FALHA mutante $nome NAO detectado"; NF=$((NF+1)); fi
  (cd "$M" && rm -rf w)
done
(cd "$RAIZ/tmp" && rm -rf mut-rust-a)
echo "mutantes-rust-a: $NOK de $N detectados em $(( ($(date +%s) - INICIO) / 60 )) min"
if [ "$NF" = 0 ] && [ "$NOK" = "$N" ]; then echo "mutantes-rust-a: OK (todos detectados)"; else echo "mutantes-rust-a: $NF nao detectado(s)"; exit 1; fi
