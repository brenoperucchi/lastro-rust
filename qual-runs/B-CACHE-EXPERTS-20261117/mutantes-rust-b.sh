#!/usr/bin/env bash
# Prova por MUTANTES do codigo Rust da unidade B (sem GPU): cada sabotagem de cache_copia.rs (so ele: o caminho do cache_experts.rs exige GPU) tem de fazer os testes da biblioteca FALHAREM (ou nao compilar).
# Trabalha numa copia em <repositorio>/tmp/mut-rust-b (nome literal; recusa se ja existir) com CARGO_TARGET_DIR em ~/.cache/cargo-target/lastro-rust-b-mut (nunca em /tmp), em serie. Remove a copia no fim.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
M="$RAIZ/tmp/mut-rust-b"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
export CARGO_TARGET_DIR="${HOME:?}/.cache/cargo-target/lastro-rust-b-mut" CARGO_NET_OFFLINE=true CUDA_VISIBLE_DEVICES=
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
"chave-padrao-paralelo|src/cache_copia.rs|None => Ok(ChaveCache::Ref),|None => Ok(ChaveCache::Paralelo),|--lib cache_copia"
"chave-invalida-vira-ref|src/cache_copia.rs|outro => Err(format!(|_ => return Ok(ChaveCache::Ref), outro => Err(format!(|--lib cache_copia"
"fios-padrao-errado|src/cache_copia.rs|pub const FIOS_PADRAO: usize = 3;|pub const FIOS_PADRAO: usize = 4;|--lib cache_copia"
"fios-max-frouxo|src/cache_copia.rs|pub const FIOS_MAX: usize = 8;|pub const FIOS_MAX: usize = 64;|--lib cache_copia"
"faixa-sem-arredondar-64|src/cache_copia.rs|let por = n.div_ceil(fios).div_ceil(64) * 64;|let por = n.div_ceil(fios);|--lib cache_copia"
"faixa-nao-cobre-o-fim|src/cache_copia.rs|let fim = (ini + por).min(n);|let fim = (ini + por).min(n).saturating_sub(1);|--lib cache_copia"
"faixa-sem-limite-de-n|src/cache_copia.rs|let ini = (i * por).min(n);|let ini = i * por;|--lib cache_copia"
"copia-sem-faixa-do-chamador|src/cache_copia.rs|let (ini, fim) = faixa(n, self.fios, 0);|let (ini, fim) = (0usize, 0usize);|--lib cache_copia"
"copia-nao-espera-os-trabalhadores|src/cache_copia.rs|        while c.pend.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }|        |--lib cache_copia"
"limiar-baixo-demais|src/cache_copia.rs|pub const LIMIAR_PARALELO: usize = 256 * 1024;|pub const LIMIAR_PARALELO: usize = 1;|--lib cache_copia"
"copia-pequena-dividida|src/cache_copia.rs|if n < LIMIAR_PARALELO|if n < 1|--lib cache_copia"
"chave-paralelo-vira-ref|src/cache_copia.rs|\"paralelo\" => Ok(ChaveCache::Paralelo),|\"paralelo\" => Ok(ChaveCache::Ref),|--lib cache_copia"
"copia-sempre-diz-nao-dividido|src/cache_copia.rs|        true
    }
}

fn trabalhador|        false
    }
}

fn trabalhador|--lib cache_copia"
"trabalhador-sem-faixa|src/cache_copia.rs|        let (ini, fim) = faixa(len, fios, i);
        if fim > ini {|        let (ini, fim) = faixa(len, fios, i);
        if false {|--lib cache_copia"
"nome-da-chave-trocado|src/cache_copia.rs|ChaveCache::Ref => \"ref\",|ChaveCache::Ref => \"paralelo\",|--lib cache_copia"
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
  out=$(cd "$M/w/rust/moe-rt" && timeout --foreground -k 10 600 cargo test --release --offline $alvo 2>&1); rc=$?
  if [ "$rc" != 0 ]; then echo "ok   mutante $nome detectado (rc=$rc)"; NOK=$((NOK+1)); else echo "FALHA mutante $nome NAO detectado"; NF=$((NF+1)); fi
  (cd "$M" && rm -rf w)
done
(cd "$RAIZ/tmp" && rm -rf mut-rust-b)
echo "mutantes-rust-b: $NOK de $N detectados em $(( ($(date +%s) - INICIO) / 60 )) min"
if [ "$NF" = 0 ] && [ "$NOK" = "$N" ]; then echo "mutantes-rust-b: OK (todos detectados)"; else echo "mutantes-rust-b: $NF nao detectado(s)"; exit 1; fi
