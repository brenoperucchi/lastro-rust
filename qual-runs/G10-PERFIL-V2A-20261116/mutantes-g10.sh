#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g10.sh, lanca-g10.sh, analisa-g10.py ou perfil_g10.rs tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g10 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-g10 so e testado com o manifesto coerente).
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g10"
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
J="G10_SEM_COMPILACAO=1 ./test-janela-g10.sh"
JC=./test-janela-g10.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-g10.py autoteste"
# --- roteiro da janela e validade ---
roda estado-sempre-invalida janela-g10.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade a"
roda estado-sempre-valida janela-g10.sh 'local est=INVALIDA t pf;' 'local est=VALIDA t pf;' "$J" "FALHA validade b"
roda validade-sem-chave janela-g10.sh 'echo "chave=v2a"; ' '' "$J" "FALHA validade a"
roda validade-sem-hashes janela-g10.sh 'echo "${pf}_${t}_sha256=$(sha256sum "$SAIDA/perfil-$pf.$t.tsv" | cut -d'"' '"' -f1)"' 'true' "$J" "FALHA validade a: hashes"
roda validade-p3-nao-executado-sem-rotulo janela-g10.sh 'LASTRO_P3="nao-executado"; RC=3; return; fi' 'RC=3; return; fi' "$J" "FALHA validade b"
roda validade-preexistente-nao-recusa janela-g10.sh '  [ ! -e "$SAIDA/validade-g10.txt" ] || { echo "RECUSADO: validade-g10.txt ja existe (uma execucao por pasta de saida)"; exit 2; }' '  true' "$J" "FALHA validade pre-existente"
roda reprova-vira-sem-prova janela-g10.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA veredito reprova"
roda i6-sempre-verdadeiro janela-g10.sh "i6_lastro() { grep -q 'perfil_g10' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA I6 lastro sem"
roda tabelas-ok-sem-contar-pedidos janela-g10.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA tabelas_ok n"
roda tabelas-ok-sem-chave-v2a janela-g10.sh '"$p.resumo.tsv")" = v2a ]' '"$p.resumo.tsv")" != "" ]' "$J" "FALHA tabelas_ok v1"
roda janela-herda-gemv janela-g10.sh 'env -u LASTRO_GEMV -u LASTRO_G6_SAIDA' 'env -u LASTRO_G6_SAIDA' "$J" "FALHA pasta de dumps do Lastro"
roda janela-nao-remove-saida-g6 janela-g10.sh '-u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA ' '' "$J" "FALHA saida/argumentos do teste"
# --- transporte derivado do CONGELADO (licao da rodada 253) ---
roda lanca-lista-sem-um-caminho lanca-g10.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g10.sh)' "$J" "FALHA pacote do lanca-g10 nao cobre"
roda lanca-lista-sem-as-fontes lanca-g10.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-g10 nao cobre"
roda lanca-lista-sem-a-calibracao lanca-g10.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v calib-g4d2)' "$J" "FALHA pacote do lanca-g10 nao cobre"
roda lanca-leva-arquivo-fora-do-manifesto lanca-g10.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; echo qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh; })' "mkdir -p ../G4E-FECHAMENTO-GPU-20261115 && echo x > ../G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh && $J" "FALHA pacote do lanca-g10 leva fora"
roda lanca-sem-o-proprio-manifesto lanca-g10.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-g10 nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-g10.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-g10 nao cobre"
roda lanca-extrai-sem-substituir lanca-g10.sh 'tar -C \$HOME/$G10_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$G10_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
# --- dependencias de include_str!/include_bytes! (rodada 256): retirar cada uma do manifesto (e do pacote derivado dele) tem de ser detectado ---
FILTRO='a1_sim_token_barreira' roda manifesto-sem-fixture-a1 janela-g10.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='a2_sim_passo_barreira' roda manifesto-sem-fixture-a2 janela-g10.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='fixture-linha-groot' roda manifesto-sem-fixture-linha-groot janela-g10.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='roda-cmp-lastro' roda manifesto-sem-roteiro-cmp janela-g10.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='a2_sim_passo_barreira' roda pacote-sem-fixture-nao-compila janela-g10.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$JC" "FALHA compilacao do pacote em destino novo"
# --- harness Rust (texto): a chave v2a fixada antes do modelo ---
roda rust-sem-define-chave ../../rust/moe-rt/tests/perfil_g10.rs '    define_chave(Chave::V2a);
    if chave()' '    if chave()' "$J" "FALHA perfil_g10.rs: define_chave(V2a) ausente"
roda rust-sem-registro-da-chave ../../rust/moe-rt/tests/perfil_g10.rs '("gemv_chave"' '("gemv_chaveX"' "$J" "FALHA perfil_g10.rs: sem gemv_chave"
# --- analisador: cortes, regras e evidencia ---
roda analisador-corte-copia-31 analisa-g10.py 'CORTE_COPIA = 0.30' 'CORTE_COPIA = 0.31' "$A" "AssertionError"
roda analisador-corte-lanc-31 analisa-g10.py 'CORTE_LANC = 0.30' 'CORTE_LANC = 0.31' "$A" "AssertionError"
roda analisador-corte-ker-41 analisa-g10.py 'CORTE_KER = 0.40' 'CORTE_KER = 0.41' "$A" "AssertionError"
roda analisador-corte-ker-39 analisa-g10.py 'CORTE_KER = 0.40' 'CORTE_KER = 0.39' "$A" "AssertionError"
roda analisador-r1-1-07 analisa-g10.py 'R1_MAX = 1.05' 'R1_MAX = 1.07' "$A" "AssertionError"
roda analisador-recomenda-ignora-r2 analisa-g10.py 'return "sem recomendacao (decomposicao incompleta)"' 'pass' "$A" "AssertionError"
roda analisador-recomenda-menor-parcela analisa-g10.py 'return max(ok)[1]' 'return min(ok)[1]' "$A" "AssertionError"
roda analisador-extremos-ignorados analisa-g10.py 'return a if a == b else' 'return a if True else' "$A" "AssertionError"
roda analisador-g3-so-estimativa analisa-g10.py 'if db.startswith("G3"):' 'if de.startswith("G3"):' "$A" "AssertionError"
roda analisador-passo-sem-dividir-por-token analisa-g10.py '"tok_ms": ge["token_ms"] / nt' '"tok_ms": ge["token_ms"]' "$A" "AssertionError"
roda analisador-validade-sem-hash analisa-g10.py 'if kv.get("%s_%s_sha256" % (perfil, t)) != sha_arquivo(cam):' 'if False:' "$A" "AssertionError"
roda analisador-validade-sem-veredito analisa-g10.py 'if kv.get("veredito_" + perfil) != "VALIDO":' 'if False:' "$A" "AssertionError"
roda analisador-validade-sem-chave analisa-g10.py 'if kv.get("chave") != "v2a":' 'if False:' "$A" "AssertionError"
roda analisador-referencia-g6-sem-hash analisa-g10.py 'if not os.path.isfile(cam) or sha_arquivo(cam) != h:' 'if not os.path.isfile(cam):' "$A" "AssertionError"
roda analisador-compara-sem-validar-perfil analisa-g10.py 'if not (ok and okb):' 'if False:' "$A" "Error"
roda analisador-ordem-g6-por-nome analisa-g10.py 'sorted(a["comp"], key=lambda k: -a["comp"][k])' 'sorted(a["comp"])' "$A" "AssertionError"
cd "$RAIZ/tmp" && rm -rf mut-g10
[ "$NFALHAS" = 0 ] && echo "mutantes-g10: OK (todos detectados)" || { echo "mutantes-g10: $NFALHAS mutante(s) NAO detectado(s)"; exit 1; }
