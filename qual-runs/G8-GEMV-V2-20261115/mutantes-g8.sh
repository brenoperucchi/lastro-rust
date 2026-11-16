#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g8.sh ou analisa-g8.py tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g8 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g8"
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
  sub "$d/$PASTA/$2" "$3" "$4"
  local out; out=$(cd "$d/$PASTA" && eval "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; NFALHAS=$((NFALHAS+1)); fi
}
J=./test-janela-g8.sh
roda estado-sempre-invalida janela-g8.sh 'est=VALIDA' 'est=INVALIDA' "$J" "FALHA validade da janela valida"
roda reprova-vira-sem-prova janela-g8.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA janela falsa b"
roda i6-sempre-verdadeiro janela-g8.sh "i6_lastro() { grep -q 'microbench_g8' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA janela falsa c"
roda tabelas-ok-sempre janela-g8.sh '  [ "$n" = "$esp" ]' '  true' "$J" "FALHA janela falsa g"
roda estado-sempre-valida janela-g8.sh 'local est=INVALIDA;' 'local est=VALIDA; true ||' "$J" "FALHA validade b"
roda analisador-sem-reprovado analisa-g8.py 'if ruins:' 'if False:' "python3 -I analisa-g8.py autoteste" "AssertionError"
roda analisador-s3-frouxo analisa-g8.py 'G_LENTAS = 3.0' 'G_LENTAS = 0.1' "python3 -I analisa-g8.py autoteste" "AssertionError"
roda analisador-sem-rc analisa-g8.py 'v["rc"] != "0" or ' '' "python3 -I analisa-g8.py autoteste" "AssertionError"
roda analisador-sem-veredito analisa-g8.py ' or v["veredito"] != "VALIDO"' '' "python3 -I analisa-g8.py autoteste" "AssertionError"
roda analisador-sem-hash analisa-g8.py 'if v["resumo_sha256"] != sha_resumo:' 'if False:' "python3 -I analisa-g8.py autoteste" "AssertionError"
roda analisador-sem-empate analisa-g8.py 'len(empatados) > 1' 'False' "python3 -I analisa-g8.py autoteste" "AssertionError"
roda analisador-sem-guarda-pct analisa-g8.py '        if p is None:' '        if False:' "python3 -I analisa-g8.py autoteste" "AssertionError\|TypeError"
roda analisador-s2-0,95 analisa-g8.py 'ca[f] <= LAT_MAX * at[f] for f in FORMAS)' 'at[f] / ca[f] >= 0.95 for f in FORMAS)' "python3 -I analisa-g8.py autoteste" "AssertionError"
cd "$RAIZ/tmp" && rm -rf mut-g8
if [ "$NFALHAS" = 0 ]; then echo "mutantes-g8: OK (todos detectados)"; else echo "mutantes-g8: $NFALHAS nao detectado(s)"; exit 1; fi
