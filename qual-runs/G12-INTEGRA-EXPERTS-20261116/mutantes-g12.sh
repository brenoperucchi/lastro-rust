#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g12.sh, lanca-g12.sh, analisa-g12.py ou compila-g12.sh tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g12 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-g12 so e testado com o manifesto coerente).
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g12"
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
J="G12_SEM_COMPILACAO=1 ./test-janela-g12.sh"
JC=./test-janela-g12.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-g12.py autoteste"
roda estado-sempre-invalida janela-g12.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade a"
roda reprova-vira-sem-prova janela-g12.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA janela falsa b"
roda i6-sempre-verdadeiro janela-g12.sh "i6_lastro() { grep -q 'g12_integra' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA janela falsa c"
roda tabelas-ok-sempre janela-g12.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA"
roda estado-sempre-valida janela-g12.sh 'local est=INVALIDA;' 'local est=VALIDA; true ||' "$J" "FALHA validade b"
roda rust-volta-a-precisao-fixa ../../rust/moe-rt/tests/g12_integra.rs '"lim_cruzado_abs", format!("{:e}", lc.abs)' '"lim_cruzado_abs", format!("{:.6e}", lc.abs)' "$J" "FALHA g12_integra.rs"
roda rust-gap-com-precisao-fixa ../../rust/moe-rt/tests/g12_integra.rs 'format!("{g:e}")' 'format!("{g:.6e}")' "$J" "FALHA g12_integra.rs"
roda analisador-formato-6-casas analisa-g12.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if v is None or abs(v - ref) > 1e-6 * ref + 1e-15:' "$A" "AssertionError"
roda analisador-desvio-so-por-margem analisa-g12.py 'gap is not None and gap <= 2 * CRUZ_ABS' 'True' "$A" "AssertionError"
roda analisador-sufixo-comparado analisa-g12.py 'div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)' 'div = next((k for k, (a, b) in reversed(list(enumerate(zip(ids, ref_ids)))) if a != b), None)' "$A" "AssertionError"
roda analisador-v1-so-pela-bandeira analisa-g12.py ' or len(set(v1_ids)) != 1' '' "$A" "AssertionError"
roda compila-filtro-inexistente compila-g12.sh 'TESTE_CUBIN=candidatos_de_expert_compilam_ate_o_ir_e_ate_o_cubin_nas_tres_matrizes' 'TESTE_CUBIN=outro_teste' "$J" "FALHA compila-g12: TESTE_CUBIN"
roda compila-sem-exact compila-g12.sh '"$TESTE_CUBIN" -- --exact --nocapture' '"$TESTE_CUBIN" -- --nocapture' "$J" "FALHA compila-g12: etapas"
roda compila-sem-despacho compila-g12.sh 'exige "testes do despacho" 6 6 "" --lib gemv_despacho' 'true' "$J" "FALHA compila-g12: etapas"
roda compila-sem-checar-contagem compila-g12.sh '{ [ "$rc" = 0 ] && printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && printf '"'"'%s\n'"'"' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; }' '{ [ "$rc" = 0 ]; }' "$J" "FALHA exige:"
roda compila-sem-linha-cubin compila-g12.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" "FALHA exige:"
roda compila-sem-tileiras compila-g12.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-g12 sem LASTRO"
roda janela-sem-unset-expert janela-g12.sh '-u LASTRO_GEMV_EXPERT ' '' "$J" "FALHA"
roda janela-sem-chave-densa janela-g12.sh '"$(awk -F'"'"'\t'"'"' '"'"'NR>1 && $4=="chave_densa" {print $5}'"'"' "$p.resumo.tsv")" = v2a' 'true' "$J" "FALHA"
roda analisador-x-antigo analisa-g12.py 'X_GANHO = 1.18' 'X_GANHO = 1.25' "$A" "AssertionError"
roda analisador-sem-corretude analisa-g12.py 'if not ok:' 'if False:' "$A" "AssertionError"
roda analisador-cruzado-frouxo analisa-g12.py 'l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS' 'False' "$A" "AssertionError"
roda analisador-empate-em-passo-forcado analisa-g12.py 'div >= FORCADOS and ' '' "$A" "AssertionError"
roda analisador-ganho-frouxo analisa-g12.py 'X_GANHO = 1.18' 'X_GANHO = 0.1' "$A" "AssertionError"
roda analisador-sem-dispersao analisa-g12.py 'if abs(ms[0] - ms[1]) / media > DISP:' 'if False:' "$A" "AssertionError"
roda analisador-sem-v1-reprodutivel analisa-g12.py 'if geral.get("v1_ids_iguais") != "true" or len(set(v1_ids)) != 1:' 'if False:' "$A" "AssertionError"
roda analisador-sem-vram analisa-g12.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" "AssertionError"
roda analisador-sem-limites-congelados analisa-g12.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if False:' "$A" "AssertionError"
roda analisador-sem-rc analisa-g12.py 'v["rc"] != "0" or ' '' "$A" "AssertionError"
roda analisador-sem-veredito analisa-g12.py ' or v["veredito"] != "VALIDO"' '' "$A" "AssertionError"
roda analisador-sem-hash analisa-g12.py 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' 'if False:' "$A" "AssertionError"
roda analisador-reprova-vira-sem-prova analisa-g12.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" "AssertionError"
roda analisador-mediana-nao-conferida analisa-g12.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if False:' "$A" "AssertionError"
roda lanca-lista-sem-um-caminho lanca-g12.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g12.sh)' "$J" "FALHA pacote do lanca-g12 nao cobre"
roda lanca-lista-sem-as-fontes lanca-g12.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-g12 nao cobre"
roda lanca-lista-sem-o-teste lanca-g12.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v g12_integra.rs)' "$J" "FALHA pacote do lanca-g12 nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-g12.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-g12 nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-g12.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-g12 nao cobre"
roda lanca-extrai-sem-substituir lanca-g12.sh 'tar -C \$HOME/$G12_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$G12_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
roda analisador-sem-efeito-do-ea analisa-g12.py 'if not ((hi is not None and h1 is not None and hi != h1) or (l2 is not None and l2 > 0)):' 'if False:' "$A" "AssertionError"
roda analisador-efeito-so-no-primeiro-v2a analisa-g12.py '    for i, (c, _) in enumerate(ROTEIRO, start=1):
        if c != "v2a":
            continue
        hi, l2' '    for i, (c, _) in enumerate(ROTEIRO, start=1):
        if c != "v2a" or i != 2:
            continue
        hi, l2' "$A" "AssertionError"
roda analisador-cli-sem-oserror analisa-g12.py 'except (ValueError, OSError) as e:
        print("DECISAO: SEM PROVA (tabela ausente' 'except ValueError as e:
        print("DECISAO: SEM PROVA (tabela ausente' "$A" "Error"
roda analisador-cli-hash-fora-do-try analisa-g12.py '    try:
        hs = []
        for suf in (".resumo.tsv", ".passos.tsv"):
            with open(pref + suf, "rb") as f:
                hs.append(hashlib.sha256(f.read()).hexdigest())
        resumo' '    hs = []
    for suf in (".resumo.tsv", ".passos.tsv"):
        with open(pref + suf, "rb") as f:
            hs.append(hashlib.sha256(f.read()).hexdigest())
    try:
        resumo' "$A" "Error"
roda analisador-mediana-ausente-nao-decide analisa-g12.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if md is None or rm is None or md <= 0:' "$A" "AssertionError"
cd "$RAIZ/tmp" && rm -rf mut-g12
if [ "$NFALHAS" = 0 ]; then echo "mutantes-g12: OK (todos detectados)"; else echo "mutantes-g12: $NFALHAS nao detectado(s)"; exit 1; fi
