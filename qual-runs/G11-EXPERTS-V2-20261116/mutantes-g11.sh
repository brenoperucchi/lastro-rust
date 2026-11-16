#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g11.sh, lanca-g11.sh, analisa-g11.py ou compila-g11.sh tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g11 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-g11 so e testado com o manifesto coerente).
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g11"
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
roda() {  # $1 = nome, $2 = arquivo a sabotar (relativo a pasta da unidade), $3 antigo, $4 novo, $5 = comando que deve FALHAR com saida contendo $6
  local d="$M/$1"; mkdir -p "$d" || exit 3
  ( cd "$RAIZ" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | tar -cf - -T - ) | tar -C "$d" -xf - || exit 3
  sub "$d/qual-runs/$PASTA/$2" "$3" "$4"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || exit 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && eval "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; NFALHAS=$((NFALHAS+1)); fi
}
J="G11_SEM_COMPILACAO=1 ./test-janela-g11.sh"
JC=./test-janela-g11.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-g11.py autoteste"
# --- roteiro da janela e validade ---
roda estado-sempre-invalida janela-g11.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade"
roda estado-sempre-valida janela-g11.sh 'local est=INVALIDA;' 'local est=VALIDA; true ||' "$J" "FALHA validade"
roda validade-sem-hash-do-resumo janela-g11.sh '[ -f "$SAIDA/microbench-g11.resumo.tsv" ] && echo "resumo_sha256=' '[ -f "$SAIDA/microbench-g11.resumo.tsv" ] && echo "resumo_sha256X=' "$J" "FALHA validade"
roda validade-preexistente-nao-recusa janela-g11.sh '  [ ! -e "$SAIDA/validade-g11.txt" ] || { echo "RECUSADO: validade-g11.txt ja existe (uma execucao por pasta de saida)"; exit 2; }' '  true' "$J" "FALHA"
roda reprova-vira-sem-prova janela-g11.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA janela falsa b"
roda i6-sempre-verdadeiro janela-g11.sh "i6_lastro() { grep -q 'microbench_g11' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA janela falsa c"
roda tabelas-ok-sem-contar-formas janela-g11.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA tabelas_ok"
roda tabelas-ok-sem-cadeia janela-g11.sh '"$p.resumo.tsv")" = 1 ]' '"$p.resumo.tsv")" != "x" ]' "$J" "FALHA tabelas_ok"
roda janela-nao-remove-saida-g8 janela-g11.sh '-u LASTRO_G11_SAIDA -u LASTRO_G8_SAIDA -u LASTRO_G10_SAIDA ' '-u LASTRO_G11_SAIDA ' "$J" "FALHA"
# --- transporte derivado do CONGELADO (licao da rodada 253) ---
roda lanca-lista-sem-um-caminho lanca-g11.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g11.sh)' "$J" "FALHA pacote do lanca-g11 nao cobre"
roda lanca-lista-sem-as-fontes lanca-g11.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-g11 nao cobre"
roda lanca-lista-sem-o-microbench lanca-g11.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v microbench_g11.rs)' "$J" "FALHA pacote do lanca-g11 nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-g11.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-g11 nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-g11.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-g11 nao cobre"
roda lanca-extrai-sem-substituir lanca-g11.sh 'tar -C \$HOME/$G11_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$G11_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
# --- dependencias: retirar do manifesto (e do pacote derivado dele) um arquivo que o pacote compila tem de ser detectado ---
FILTRO='q8_gpu_expert_v2.rs' roda manifesto-sem-o-modulo-dos-experts janela-g11.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$JC" "FALHA"
# --- passo de cubin do compila-g11.sh (rodada 258) ---
roda compila-nome-do-teste-da-g8 compila-g11.sh 'TESTE_CUBIN=candidatos_de_expert_compilam_ate_o_ir_e_ate_o_cubin_nas_tres_matrizes' 'TESTE_CUBIN=candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas' "$J" "FALHA compila-g11: TESTE_CUBIN"
roda compila-sem-exact compila-g11.sh '"$TESTE_CUBIN" -- --exact --nocapture' '"$TESTE_CUBIN" -- --nocapture' "$J" "FALHA compila-g11: sem --exact"
roda compila-sem-exigir-1-teste compila-g11.sh "grep -q '^running 1 test\$'" "true" "$J" "FALHA compila-g11: sem a exigencia"
roda compila-sem-exigir-cubin-ok compila-g11.sh "grep -q '^cubin ok:'" "true" "$J" "FALHA compila-g11: sem a exigencia"
roda compila-sem-exigir-tileiras compila-g11.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-g11: sem a exigencia"
# --- analisador: cortes, regras e evidencia ---
roda analisador-corte-sucesso-066 analisa-g11.py 'R_SUCESSO = 0.65' 'R_SUCESSO = 0.66' "$A" "AssertionError"
roda analisador-corte-sucesso-064 analisa-g11.py 'R_SUCESSO = 0.65' 'R_SUCESSO = 0.64' "$A" "AssertionError"
roda analisador-corte-parcial-086 analisa-g11.py 'R_PARCIAL = 0.85' 'R_PARCIAL = 0.86' "$A" "AssertionError"
roda analisador-corte-parcial-084 analisa-g11.py 'R_PARCIAL = 0.85' 'R_PARCIAL = 0.84' "$A" "AssertionError"
roda analisador-sucesso-estrito analisa-g11.py 'if r_b <= R_SUCESSO:' 'if r_b < R_SUCESSO:' "$A" "AssertionError"
roda analisador-s2-106 analisa-g11.py 'LAT_MAX = 1.05' 'LAT_MAX = 1.06' "$A" "AssertionError"
roda analisador-s2-sem-cadeia-a analisa-g11.py 'if lentas or r_a > LAT_MAX:' 'if lentas:' "$A" "AssertionError"
roda analisador-s2-sem-matrizes analisa-g11.py 'if lentas or r_a > LAT_MAX:' 'if r_a > LAT_MAX:' "$A" "AssertionError"
roda analisador-empate-inclusivo analisa-g11.py 'res[c][1] < res[melhor][1] * (1 + EMPATE)' 'res[c][1] <= res[melhor][1] * (1 + EMPATE)' "$A" "AssertionError"
roda analisador-equivalencia-ausente-vira-reprovado analisa-g11.py '    if sem_eq:' '    if False:' "$A" "AssertionError"
roda analisador-equivalencia-ausente-vira-ok analisa-g11.py 'sem_eq = [f for f in FORMAS if eq[f] != "ok"]' 'sem_eq = [f for f in FORMAS if eq[f] == "nunca"]' "$A" "AssertionError"
roda analisador-reprova-explicita-vira-nao-decide analisa-g11.py '    if reprovadas:' '    if False:' "$A" "AssertionError"
roda analisador-empate-3 analisa-g11.py 'EMPATE = 0.02' 'EMPATE = 0.03' "$A" "AssertionError"
roda analisador-sem-empate analisa-g11.py 'len(empatados) > 1' 'False' "$A" "AssertionError"
roda analisador-dispersao-026 analisa-g11.py 'LIM_DISP = 0.25' 'LIM_DISP = 0.26' "$A" "AssertionError"
roda analisador-reps-8 analisa-g11.py 'REPS = 9' 'REPS = 8' "$A" "AssertionError"
roda analisador-melhor-e-o-mais-lento analisa-g11.py 'melhor = min(bons, key=lambda c: res[c][1])' 'melhor = max(bons, key=lambda c: res[c][1])' "$A" "AssertionError"
roda analisador-ordem-fixa-invertida analisa-g11.py 'CANDS = ["ea", "eb", "ec"]' 'CANDS = ["ec", "eb", "ea"]' "$A" "AssertionError"
roda analisador-sem-guarda-cadeia analisa-g11.py ' or g.get("cadeia_concluida") != "1"' '' "$A" "AssertionError"
roda analisador-sem-guarda-pico analisa-g11.py 'if not (FAIXA_PICO[0] <= ref / pico <= FAIXA_PICO[1]):' 'if False:' "$A" "AssertionError"
roda analisador-sem-guarda-atual analisa-g11.py 'if any(d.get(f, {}).get("atual_equivalencia") != "ok" for f in FORMAS):' 'if False:' "$A" "AssertionError"
roda analisador-cadeia-a-no-lugar-da-b analisa-g11.py 'r_b, r_a = cb / ab, ca_ / aa' 'r_b, r_a = ca_ / aa, ca_ / aa' "$A" "AssertionError"
roda analisador-sem-rc analisa-g11.py 'v["rc"] != "0" or ' '' "$A" "AssertionError"
roda analisador-sem-veredito analisa-g11.py ' or v["veredito"] != "VALIDO"' '' "$A" "AssertionError"
roda analisador-sem-hash analisa-g11.py 'if v["resumo_sha256"] != sha_resumo:' 'if False:' "$A" "AssertionError"
cd "$RAIZ/tmp" && rm -rf mut-g11
[ "$NFALHAS" = 0 ] && echo "mutantes-g11: OK (todos detectados)" || { echo "mutantes-g11: $NFALHAS mutante(s) NAO detectado(s)"; exit 1; }
