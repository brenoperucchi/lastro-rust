#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g9.sh, compila-g9.sh ou analisa-g9.py tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g9 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g9"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
mkdir "$M" || exit 2
NFALHAS=0
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo
  python3 - "$1" "$2" "$3" <<'PY' || exit 3
import sys
f, a, b = sys.argv[1:]
s = open(f).read()
assert a in s, "texto antigo nao encontrado: " + a[:60]
open(f, "w").write(s.replace(a, b, 1))
PY
}
roda() {  # $1 = nome, $2 = arquivo a sabotar, $3 antigo, $4 novo, $5 = comando que deve FALHAR com saida contendo $6
  local d="$M/$1/qual-runs"; mkdir -p "$d" && cp -r "$AQUI" "$d/$PASTA" || exit 3
  mkdir -p "$M/$1/rust/moe-rt/tests" "$d/G6-PERFIL-LASTRO-20261115" "$d/G4E-FECHAMENTO-GPU-20261115" || exit 3
  cp "$RAIZ/rust/moe-rt/tests/g9_integra.rs" "$M/$1/rust/moe-rt/tests/" && cp "$RAIZ/qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh" "$d/G6-PERFIL-LASTRO-20261115/" && cp "$RAIZ/qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh" "$d/G4E-FECHAMENTO-GPU-20261115/" || exit 3
  sub "$d/$PASTA/$2" "$3" "$4"
  local out; out=$(cd "$d/$PASTA" && eval "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; NFALHAS=$((NFALHAS+1)); fi
}
J=./test-janela-g9.sh
A="python3 -I analisa-g9.py autoteste"
roda estado-sempre-invalida janela-g9.sh 'est=VALIDA' 'est=INVALIDA' "$J" "FALHA validade a"
roda reprova-vira-sem-prova janela-g9.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA janela falsa b"
roda i6-sempre-verdadeiro janela-g9.sh "i6_lastro() { grep -q 'g9_integra' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA janela falsa c"
roda tabelas-ok-sempre janela-g9.sh '  [ "$n" = "$esp" ]' '  true' "$J" "FALHA janela falsa g"
roda estado-sempre-valida janela-g9.sh 'local est=INVALIDA;' 'local est=VALIDA; true ||' "$J" "FALHA validade b"
roda rust-volta-a-precisao-fixa ../../rust/moe-rt/tests/g9_integra.rs '"lim_cruzado_abs", format!("{:e}", lc.abs)' '"lim_cruzado_abs", format!("{:.6e}", lc.abs)' "$J" "FALHA g9_integra.rs"
roda rust-gap-com-precisao-fixa ../../rust/moe-rt/tests/g9_integra.rs 'format!("{g:e}")' 'format!("{g:.6e}")' "$J" "FALHA g9_integra.rs"
roda g6-sem-unset-gemv ../G6-PERFIL-LASTRO-20261115/janela-g6.sh 'env -u LASTRO_GEMV ' 'env ' "$J" "FALHA janela-g6 LASTRO_GEMV"
roda g4e-sem-unset-gemv ../G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh ' LASTRO_DUMP_IR LASTRO_GEMV' ' LASTRO_DUMP_IR' "$J" "FALHA janela-g4e LASTRO_GEMV"
roda analisador-formato-6-casas analisa-g9.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if v is None or abs(v - ref) > 1e-6 * ref + 1e-15:' "$A" "AssertionError"
roda analisador-desvio-so-por-margem analisa-g9.py 'gap is not None and gap <= 2 * CRUZ_ABS' 'True' "$A" "AssertionError"
roda analisador-sufixo-comparado analisa-g9.py 'div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)' 'div = next((k for k, (a, b) in reversed(list(enumerate(zip(ids, ref_ids)))) if a != b), None)' "$A" "AssertionError"
roda analisador-v1-so-pela-bandeira analisa-g9.py ' or len(set(v1_ids)) != 1' '' "$A" "AssertionError"
roda lanca-sem-roteiro-g6 lanca-g9.sh ' qual-runs/G6-PERFIL-LASTRO-20261115/janela-g6.sh )' ' )' "$J" "FALHA pacote do lanca-g9"
roda lanca-sem-roteiro-g4e lanca-g9.sh ' qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh qual-runs/G6' ' qual-runs/G6' "$J" "FALHA pacote do lanca-g9"
roda lanca-sem-fontes lanca-g9.sh ' rust/moe-rt/src ' ' ' "$J" "FALHA pacote do lanca-g9"
roda compila-sem-cubin compila-g9.sh 'candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas' 'outro_teste' "$J" "FALHA compila-g9 sem os testes puros"
roda compila-sem-despacho compila-g9.sh 'cargo test --release --lib gemv_despacho' 'true' "$J" "FALHA compila-g9 sem os testes puros"
roda analisador-sem-corretude analisa-g9.py 'if not ok:' 'if False:' "$A" "AssertionError"
roda analisador-cruzado-frouxo analisa-g9.py 'l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS' 'False' "$A" "AssertionError"
roda analisador-empate-em-passo-forcado analisa-g9.py 'div >= FORCADOS and ' '' "$A" "AssertionError"
roda analisador-ganho-frouxo analisa-g9.py 'X_GANHO = 1.25' 'X_GANHO = 0.1' "$A" "AssertionError"
roda analisador-sem-dispersao analisa-g9.py 'if abs(ms[0] - ms[1]) / media > DISP:' 'if False:' "$A" "AssertionError"
roda analisador-sem-v1-reprodutivel analisa-g9.py 'if geral.get("v1_ids_iguais") != "true" or len(set(v1_ids)) != 1:' 'if False:' "$A" "AssertionError"
roda analisador-sem-vram analisa-g9.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" "AssertionError"
roda analisador-sem-limites-congelados analisa-g9.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if False:' "$A" "AssertionError"
roda analisador-sem-rc analisa-g9.py 'v["rc"] != "0" or ' '' "$A" "AssertionError"
roda analisador-sem-veredito analisa-g9.py ' or v["veredito"] != "VALIDO"' '' "$A" "AssertionError"
roda analisador-sem-hash analisa-g9.py 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' 'if False:' "$A" "AssertionError"
roda analisador-reprova-vira-sem-prova analisa-g9.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" "AssertionError"
roda analisador-mediana-nao-conferida analisa-g9.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if False:' "$A" "AssertionError"
cd "$RAIZ/tmp" && rm -rf mut-g9
if [ "$NFALHAS" = 0 ]; then echo "mutantes-g9: OK (todos detectados)"; else echo "mutantes-g9: $NFALHAS nao detectado(s)"; exit 1; fi
