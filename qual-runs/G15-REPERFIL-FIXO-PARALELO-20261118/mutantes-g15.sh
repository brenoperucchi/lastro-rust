#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g15.sh, lanca-g15.sh, analisa-g15.py ou compila-g15.sh tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g15 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-g15 so e testado com o manifesto coerente).
# Revisao dos 23 mutantes nao detectados apos a rodada de 19/11 (1a rodada completa): 18 eram detectados de fato, mas o texto esperado apontava uma mensagem que o autoteste nao emite (cada um agora espera a mensagem da verificacao que o pega de verdade); os demais ganharam teste:
#   estado-ignora-controle (janela falsa u: so c2 roda, rc 0), estado-ignora-chaves-do-controle (janela falsa v: tabela do controle alterada depois dos vereditos), rust-sem-recusa-das-variaveis (guarda de texto da lista VARS_CHAVE),
#   analisador-celulas-sem-kernel-na-referencia, analisador-g3-sem-as-outras-operacoes e analisador-ops-sem-pedido-de-parede (novas asserts no autoteste do analisador). Nenhum mutante foi removido.
# Removidos por equivalencia (rodada 269): analisador-cobertura-sem-token, -sem-kernel-de-parede e -sem-eventos; celulas_ok (token unico com n do resumo, mesmas celulas de kernel nao vazias em parede e eventos, ker_n = n) cobre o mesmo caso e substituiu os laços antigos de presenca.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g15"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G15_MUT_JOBS:-8}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G15_MUT_SO_CONTROLE=texto|preparo|morte roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G15_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G15_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G15_MUT_FORCA_FALHA_SUB:-}" ] || return 3
  python3 -I - "$1" "$2" "$3" <<'PY' || return 3
import sys
f, a, b = sys.argv[1:]
try:
    s = open(f).read()
except OSError as e:
    print("alvo ilegivel:", f, e); sys.exit(3)
if a not in s:
    print("texto antigo nao encontrado em", f + ":", a[:60].replace("\n", " ")); sys.exit(3)
open(f, "w").write(s.replace(a, b, 1))
PY
}
FASE=confere   # fase 1: so confere que cada alvo de substituicao existe no arquivo congelado (nada e criado); fase 2: executa
NPLAN=0; ERROS_ALVO=0
roda_um() {  # $1 = nome, $2 = arquivo a sabotar (relativo a pasta da unidade), $3 antigo, $4 novo, $5 = comando que deve FALHAR com saida contendo $6; imprime UMA linha ok/FALHA; devolve 3 se o preparo da copia falhar
  local d="$M/$1"; mkdir -p "$d" || return 3
  ( cd "$RAIZ" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | tar -cf - -T - ) | tar -C "$d" -xf - || return 3
  sub "$d/qual-runs/$PASTA/$2" "$3" "$4" || return 3
  [ -z "${G15_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && eval "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
  case "$1" in ${G15_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. G15_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
  if [ "$FASE" = confere ]; then
    NPLAN=$((NPLAN+1)); echo "$1" >> "$PLANO_LISTA"
    python3 -I - "$AQUI/$2" "$3" <<'PY' || { echo "FALHA mutante $1 (preparo da copia falhou: alvo de substituicao inexistente em $2)"; ERROS_ALVO=$((ERROS_ALVO+1)); }
import sys
try:
    s = open(sys.argv[1]).read()
except OSError:
    sys.exit(3)
sys.exit(0 if sys.argv[2] in s else 3)
PY
    return 0
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  ( roda_um "$@" > "$M/res/$1.txt" 2>&1; rc=$?
    [ "$rc" = 0 ] || echo "FALHA mutante $1 (preparo da copia falhou, rc=$rc)" >> "$M/res/$1.txt"
    echo "$rc" > "$M/res/$1.rc" ) &
}
J="G15_SEM_COMPILACAO=1 ./test-janela-g15.sh"
JC=./test-janela-g15.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-g15.py autoteste"
lista() {
# --- roteiro da janela e validade ---
roda estado-sempre-invalida janela-g15.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade a"
roda validade-chaves-fixas janela-g15.sh 'echo "chaves_efetivas=$ch"' 'echo "chaves_efetivas=v2a/v2a/grade"' "$J" "FALHA janela falsa g"
roda validade-sem-chaves janela-g15.sh 'echo "chaves_efetivas=$ch"; ' '' "$J" "FALHA validade a"
roda validade-preexistente-nao-recusa janela-g15.sh '  [ ! -e "$SAIDA/validade-g15.txt" ] || { echo "RECUSADO: validade-g15.txt ja existe (uma execucao por pasta de saida)"; exit 2; }' '  true' "$J" "FALHA validade pre-existente"
roda p4-e-p3-sem-trava-do-p2 janela-g15.sh 'if [ "$P" != p2 ] && [ "$LASTRO_P2" != VALIDO ]; then' 'if false; then' "$J" "FALHA janela falsa b"
roda reprova-vira-sem-prova janela-g15.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA veredito reprova"
roda i6-sempre-verdadeiro janela-g15.sh "i6_lastro() { grep -q 'perfil_g15' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA I6 lastro sem"
roda tabelas-ok-sem-contar-pedidos janela-g15.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA tabelas_ok contar pedidos pelo hash"
roda tabelas-ok-sem-chave-experts janela-g15.sh ' gemv_expert_chave:v2a experts_grade_chave:grade' ' experts_grade_chave:grade' "$J" "FALHA tabelas_ok chave 5 (principal)"
roda tabelas-ok-sem-chave-agrupamento janela-g15.sh ' experts_grade_chave:grade experts_grade_explicita:false; do' ' experts_grade_explicita:false; do' "$J" "FALHA tabelas_ok chave 6 (principal)"
roda tabelas-ok-sem-explicita janela-g15.sh ' experts_grade_chave:grade experts_grade_explicita:false; do' ' experts_grade_chave:grade; do' "$J" "FALHA tabelas_ok chave 7 (principal)"
roda tabelas-ok-sem-comparar-valor janela-g15.sh '= "${k##*:}" ] || return 1' '!= "" ] || return 1' "$J" "FALHA tabelas_ok chave 1 (principal)"
roda janela-herda-gemv janela-g15.sh '-u LASTRO_GEMV -u LASTRO_GEMV_EXPERT' '-u LASTRO_GEMV_EXPERT' "$J" "FALHA roteiro: nao remove as seis variaveis de chave"
roda janela-herda-gemv-expert janela-g15.sh '-u LASTRO_GEMV_EXPERT ' '' "$J" "FALHA roteiro: nao remove as seis variaveis de chave"
roda janela-nao-remove-saida-g6 janela-g15.sh '-u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA ' '' "$J" "FALHA saida/argumentos do teste"
roda janela-sem-dump-g15 janela-g15.sh 'sha256sum -c --quiet "$DUMP_SHA"' 'true' "$J" "FALHA janela dump adulterado"
roda janela-sem-aviso-dump-ausente janela-g15.sh '[ -f "$DUMP_SHA" ] || recusa "DUMP-G15.sha256 ausente"' 'true' "$J" "FALHA janela sem DUMP"
roda janela-binario-nao-unico janela-g15.sh '[ "$n" = 1 ] || return 1' 'true' "$J" "FALHA acha_binario 2"
roda janela-placa-sem-memoria janela-g15.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" "FALHA placa mem"
roda janela-limpa-sem-home janela-g15.sh "-e 's#/home/[^/ ]+#/<home>#g' " '' "$J" "FALHA limpa"
roda janela-teto-sem-maximo janela-g15.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" "FALHA teto"
roda janela-nao-mata-descendente janela-g15.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" "FALHA descendente que sobra"
roda janela-saneamento-sem-rc janela-g15.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" "FALHA saneamento"
roda janela-sem-fim-interrompida janela-g15.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" "FALHA saneamento"
# --- compila-g15.sh ---
roda compila-filtro-denso-inexistente compila-g15.sh 'TESTE_CUBIN_DENSO=candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas' 'TESTE_CUBIN_DENSO=outro_teste' "$J" "FALHA compila-g15: TESTE_CUBIN_DENSO"
roda compila-filtro-grade-inexistente compila-g15.sh 'TESTE_CUBIN_GRADE=kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot' 'TESTE_CUBIN_GRADE=outro_teste' "$J" "FALHA compila-g15: TESTE_CUBIN_GRADE"
roda compila-sem-exact compila-g15.sh '"$TESTE_CUBIN_GRADE" -- --exact --nocapture' '"$TESTE_CUBIN_GRADE" -- --nocapture' "$J" "FALHA compila-g15: etapas"
roda compila-sem-despacho compila-g15.sh 'exige "testes do despacho" 7 7 "" --lib gemv_despacho' 'true' "$J" "FALHA compila-g15: etapas"
roda compila-sem-moe-gpu compila-g15.sh 'exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests' 'true' "$J" "FALHA compila-g15: etapas"
roda compila-sem-cubin-denso compila-g15.sh 'exige "o v2a denso ate o cubin sm_120" 1 1 "cubin ok: 9 " --test microbench_g8 "$TESTE_CUBIN_DENSO" -- --exact --nocapture' 'true' "$J" "FALHA compila-g15: etapas"
roda compila-sem-cubin-grade compila-g15.sh 'exige "os 4 kernels agrupados ate o cubin sm_120" 1 1 "cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN_GRADE" -- --exact --nocapture' 'true' "$J" "FALHA compila-g15: etapas"
roda compila-sem-checar-contagem compila-g15.sh '{ [ "$rc" = 0 ] && printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && printf '"'"'%s\n'"'"' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; }' '{ [ "$rc" = 0 ]; }' "$J" "FALHA exige:"
roda compila-sem-linha-cubin compila-g15.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" "FALHA exige:"
roda compila-sem-tileiras compila-g15.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-g15 sem LASTRO"
# --- transporte derivado do CONGELADO e dependencias de include_* ---
roda lanca-lista-sem-um-caminho lanca-g15.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g15.sh)' "$J" "FALHA pacote do lanca-g15 nao cobre"
roda lanca-lista-sem-as-fontes lanca-g15.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-g15 nao cobre"
roda lanca-lista-sem-o-teste lanca-g15.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v perfil_g15.rs)' "$J" "FALHA pacote do lanca-g15 nao cobre"
roda lanca-lista-sem-o-dump lanca-g15.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v DUMP-G15)' "$J" "FALHA pacote do lanca-g15 nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-g15.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-g15 nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-g15.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-g15 nao cobre"
roda lanca-leva-arquivo-fora-do-manifesto lanca-g15.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; echo qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh; })' "mkdir -p ../G4E-FECHAMENTO-GPU-20261115 && echo x > ../G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh && $J" "FALHA pacote do lanca-g15 leva fora"
roda lanca-extrai-sem-substituir lanca-g15.sh 'tar -C \$HOME/$G15_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$G15_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
FILTRO='a1_sim_token_barreira' roda manifesto-sem-fixture-a1 janela-g15.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='a2_sim_passo_barreira' roda manifesto-sem-fixture-a2 janela-g15.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='fixture-linha-groot' roda manifesto-sem-fixture-linha-groot janela-g15.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='roda-cmp-lastro' roda manifesto-sem-roteiro-cmp janela-g15.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='a2_sim_passo_barreira' roda pacote-sem-fixture-nao-compila janela-g15.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias: .*a2_sim_passo_barreira.json fora do manifesto"
roda dump-g15-diferente-do-g13 DUMP-G15.sha256 '1dbbe12972bf02769a518dff60d6aa4754248b1ebb5766109f3a38bb209b92f0  g1-p1/ids.txt' '0dbbe12972bf02769a518dff60d6aa4754248b1ebb5766109f3a38bb209b92f0  g1-p1/ids.txt' "$J" "FALHA DUMP-G15.sha256 difere"
# --- harness Rust (guardas de texto) ---
roda rust-fixa-chave ../../rust/moe-rt/tests/perfil_g15.rs '    let (k_denso, k_experts, k_grade) = (chave(), chave_expert(), chave_grade_e_explicita());' '    moe_rt::gemv_despacho::define_chave(Chave::V2a);
    let (k_denso, k_experts, k_grade) = (chave(), chave_expert(), chave_grade_e_explicita());' "$J" "FALHA perfil_g15.rs: executa_g15 fixa chave"
roda rust-le-chaves-depois-do-modelo ../../rust/moe-rt/tests/perfil_g15.rs '(chave(), chave_expert(), chave_grade_e_explicita());' '(chave(), chave_expert(), moe_rt::experts_grade::chave_grade().map(|c| (c, false)));' "$J" "FALHA perfil_g15.rs: ordem ambiente/leitura das chaves"
roda rust-sem-registro-do-denso ../../rust/moe-rt/tests/perfil_g15.rs '("gemv_chave", chave()' '("gemv_chaveX", chave()' "$J" "FALHA perfil_g15.rs: executa_g15 nao registra"
roda rust-sem-registro-dos-experts ../../rust/moe-rt/tests/perfil_g15.rs '("gemv_expert_chave"' '("gemv_expert_chaveX"' "$J" "FALHA perfil_g15.rs: executa_g15 nao registra"
roda rust-sem-registro-do-agrupamento ../../rust/moe-rt/tests/perfil_g15.rs '("experts_grade_chave"' '("experts_grade_chaveX"' "$J" "FALHA perfil_g15.rs: executa_g15 nao registra"
roda rust-sem-registro-da-explicita ../../rust/moe-rt/tests/perfil_g15.rs '("experts_grade_explicita"' '("experts_grade_explicitaX"' "$J" "FALHA perfil_g15.rs: executa_g15 nao registra"
roda rust-sem-registro-do-contador-ref ../../rust/moe-rt/tests/perfil_g15.rs '("experts_chamadas_ref", d_ref.to_string())' '("experts_chamadas_refX", d_ref.to_string())' "$J" "FALHA perfil_g15.rs: executa_g15 nao registra"
roda rust-sem-registro-do-contador-grade ../../rust/moe-rt/tests/perfil_g15.rs '("experts_chamadas_grade", d_grade.to_string())' '("experts_chamadas_gradeX", d_grade.to_string())' "$J" "FALHA perfil_g15.rs: executa_g15 nao registra"
# --- analisador: constantes, regra de ordem, validade, contadores ---
roda analisador-sem-confere-decode-passos analisa-g15.py 'if dec != DECODE_PASSOS or (perfil is not None' 'if False or (perfil is not None' "$A" "AssertionError"
roda analisador-sem-confere-tokens-do-prompt analisa-g15.py 'and n != TOKENS_PROMPT[perfil]):' 'and False):' "$A" "AssertionError"
roda analisador-sem-cobertura analisa-g15.py '    if not cok:' '    if False:' "$A" "AssertionError"
roda analisador-sem-contagem-de-medidas analisa-g15.py 'if len(vivos[modo]) != MEDIDAS[perfil]:' 'if False:' "$A" "AssertionError"
roda analisador-medidas-do-p3-duas analisa-g15.py 'MEDIDAS = {"p2": 2, "p4": 2, "p3": 1}' 'MEDIDAS = {"p2": 2, "p4": 2, "p3": 2}' "$A" "AssertionError"
roda analisador-tempo-sem-finito analisa-g15.py 'return x is not None and math.isfinite(x) and x > 0' 'return x is not None and x > 0' "$A" "AssertionError"
roda analisador-tempo-sem-positivo analisa-g15.py 'return x is not None and math.isfinite(x) and x > 0' 'return x is not None and math.isfinite(x)' "$A" "AssertionError"
roda analisador-tempo-ausente-passa analisa-g15.py 'return x is not None and math.isfinite(x) and x > 0' 'return x is None or (math.isfinite(x) and x > 0)' "$A" "AssertionError"
roda analisador-sem-tempos-obrigatorios analisa-g15.py '                if not positivo(num(d[p].get(ch))):' '                if False:' "$A" "AssertionError"
roda analisador-fases-sem-finito analisa-g15.py 'if x is None or not math.isfinite(x):' 'if x is None:' "$A" "AssertionError"
roda analisador-cobertura-so-decode analisa-g15.py 'FASES_OBRIG = ("prefill_resto", "decode")' 'FASES_OBRIG = ("decode",)' "$A" "AssertionError"
roda analisador-celulas-sem-kernel-na-referencia analisa-g15.py '        if not ref:' '        if False:' "$A" "AssertionError"
roda analisador-sem-celulas analisa-g15.py '    return celulas_ok(d, fases, vivos)' '    return True, "ok"' "$A" "AssertionError"
roda analisador-celulas-sem-comparar analisa-g15.py '            if cel != ref:' '            if False:' "$A" "AssertionError"
roda analisador-celulas-sem-contagem analisa-g15.py '            if cel != ref:' '            if set(cel) != set(ref):' "$A" "AssertionError"
roda analisador-celulas-so-parede analisa-g15.py '            if cel != ref:' '            if cel != ref and medidos[p] == "parede":' "$A" "AssertionError"
roda analisador-celulas-so-eventos analisa-g15.py '            if cel != ref:' '            if cel != ref and medidos[p] == "eventos":' "$A" "AssertionError"
roda analisador-celulas-sem-eventos-medidos analisa-g15.py 'medidos = {p: m for m in ("parede", "eventos") for p in vivos[m]}' 'medidos = {p: m for m in ("parede",) for p in vivos[m]}' "$A" "AssertionError"
roda analisador-celulas-ker-n-ignorado analisa-g15.py '                    if kn is None or kn != n:' '                    if False:' "$A" "AssertionError"
roda analisador-celulas-duplicada-aceita analisa-g15.py '        if c > 1:' '        if False:' "$A" "AssertionError"
roda analisador-token-n-nao-conferido analisa-g15.py 'if len(ns) != 1 or esperado is None or ns[0] != esperado:' 'if False:' "$A" "AssertionError"
roda analisador-token-prefill-sem-menos-1 analisa-g15.py '(num(d[p].get("prefill_tokens")) or 0) - 1' '(num(d[p].get("prefill_tokens")) or 0)' "$A" "AssertionError"
roda analisador-token-decode-fixo analisa-g15.py 'esperado = num(d[p].get("decode_passos")) if fase == "decode"' 'esperado = 10 if fase == "decode"' "$A" "AssertionError"
roda analisador-teto-min-1-25 analisa-g15.py 'TETO_MIN = 1.15' 'TETO_MIN = 1.25' "$A" "AssertionError"
roda analisador-margem-1-6 analisa-g15.py 'MARGEM = 1.5 ' 'MARGEM = 1.6 ' "$A" "AssertionError"
roda analisador-r1-1-07 analisa-g15.py 'R1_MAX = 1.05' 'R1_MAX = 1.07' "$A" "AssertionError"
roda analisador-r2-20 analisa-g15.py 'R2_MAX = 0.15' 'R2_MAX = 0.20' "$A" "AssertionError"
roda analisador-dispersao-15 analisa-g15.py 'DISP = 0.10' 'DISP = 0.15' "$A" "AssertionError"
roda analisador-camadas-39 analisa-g15.py 'CAMADAS = 40' 'CAMADAS = 39' "$A" "AssertionError"
roda analisador-realizavel-0-6 analisa-g15.py 'REALIZAVEL = 0.5 ' 'REALIZAVEL = 0.6 ' "$A" "AssertionError"
roda analisador-teto-sem-inverso analisa-g15.py 'return 1.0 / (1.0 - f) if f < 1.0 else float("inf")' 'return 1.0 / f if f > 0 else float("inf")' "$A" "AssertionError"
roda analisador-combina-sem-discordancia analisa-g15.py '    if v2[0] != v4[0]:' '    if False:' "$A" "AssertionError"
roda analisador-combina-sem-nao-decide analisa-g15.py '    if v2[0] == "NAO DECIDE" or v4[0] == "NAO DECIDE":' '    if False:' "$A" "AssertionError"
roda analisador-decisao-so-p2 analisa-g15.py 'dec = combina(d2, d4)' 'dec = d2' "$A" "AssertionError"
roda analisador-decisao-sem-sem-prova analisa-g15.py 'if d2[0] == "SEM PROVA" or d4[0] == "SEM PROVA":' 'if False:' "$A" "AssertionError"
roda analisador-r1-ignorado analisa-g15.py 'if c["r1"] is None or c["r1"] > R1_MAX + EPS:' 'if c["r1"] is None:' "$A" "AssertionError"
roda analisador-r2-ignorado analisa-g15.py 'if c[k]["r2_frac"] is None or c[k]["r2_frac"] > R2_MAX + EPS:' 'if c[k]["r2_frac"] is None:' "$A" "AssertionError"
roda analisador-dispersao-ignorada analisa-g15.py 'if c[k] is not None and c[k] > DISP + EPS:' 'if False:' "$A" "AssertionError"
roda analisador-g3-sem-as-outras-operacoes analisa-g15.py 'g1, g3, g4 = pedir, max(gpu - g2, 0.0), cpu' 'g1, g3, g4 = pedir, max(ker_par - g2, 0.0), cpu' "$A" "AssertionError"
roda analisador-passo-sem-dividir-por-token analisa-g15.py '"tok_ms": ge["token_ms"] / nt' '"tok_ms": ge["token_ms"]' "$A" "AssertionError"
roda analisador-lancamentos-sem-dividir analisa-g15.py 'o["kernel"] / nt, o["aloca"] / nt' 'o["kernel"], o["aloca"] / nt' "$A" "AssertionError"
roda analisador-tabela-sem-linhas-de-chave analisa-g15.py '    if ch is None:' '    if False:' "$A" "Error"
roda analisador-chave-duplicada-aceita analisa-g15.py 'if len(geral.get(k, [])) != 1:' 'if len(geral.get(k, [])) < 1:' "$A" "AssertionError"
roda analisador-pedidos-do-roteiro analisa-g15.py 'if len(d) != PEDIDOS[perfil]:' 'if False:' "$A" "AssertionError"
roda analisador-contador-nao-conferido analisa-g15.py 'return False, "caminho nao mostrou efeito: " + m' 'pass' "$A" "AssertionError"
roda analisador-leitura-aceita-linha-curta analisa-g15.py 'if None in r or any(v is None for v in r.values()):' 'if False:' "$A" "AssertionError"
roda analisador-leitura-aceita-coluna-extra analisa-g15.py 'if None in r or any(v is None for v in r.values()):' 'if any(v is None for v in r.values()):' "$A" "AssertionError"
roda analisador-leitura-aceita-coluna-ausente analisa-g15.py 'if None in r or any(v is None for v in r.values()):' 'if None in r:' "$A" "AssertionError"
roda analisador-sem-vigiar-tabela-ilegivel analisa-g15.py '    except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
        return False, "tabela ilegivel: %s" % e
    ch = chaves_da_tabela(pref)' '    except ZeroDivisionError as e:
        return False, "tabela ilegivel: %s" % e
    ch = chaves_da_tabela(pref)' "$A" "Error"
roda analisador-eventos-com-falha-viram-zero analisa-g15.py 'if not par or not eve or any(d[p].get("eventos_falhas", "0") != "0" for p in eve):' 'if not par or not eve:' "$A" "AssertionError"
roda estado-sempre-valida janela-g15.sh 'local est=INVALIDA estp=INVALIDA' 'local est=VALIDA estp=INVALIDA' "$J" "FALHA validade"
roda estado-principal-sempre-valido janela-g15.sh 'local est=INVALIDA estp=INVALIDA' 'local est=INVALIDA estp=VALIDA' "$J" "FALHA validade"
roda estado-ignora-controle janela-g15.sh ' && [ "${LASTRO_C2:-}" = VALIDO ] && [ "${LASTRO_C4:-}" = VALIDO ]' '' "$J" "FALHA janela falsa u"
roda estado-ignora-chaves-do-controle janela-g15.sh ' && [ "$chc" = ref/ref/3/v2a/v2a/grade ] && est=VALIDA' ' && est=VALIDA' "$J" "FALHA janela falsa v"
roda validade-sem-hashes janela-g15.sh 'echo "${pf}_${t}_sha256=$(sha256sum "$pre.$t.tsv" | cut -d'"' '"' -f1)"' 'true' "$J" "FALHA validade a: hashes"
roda validade-hashes-sem-controle janela-g15.sh 'for pf in p2 p4 p3 c2 c4; do case $pf in c*) pre=' 'for pf in p2 p4 p3; do case $pf in c*) pre=' "$J" "FALHA validade a: hashes"
roda validade-controle-le-prefixo-errado janela-g15.sh '[ -f "$SAIDA/controle-p${pf#c}.resumo.tsv" ] && { chc=' '[ -f "$SAIDA/controle-${pf#c}.resumo.tsv" ] && { chc=' "$J" "FALHA validade a"
roda validade-nao-executado-sem-rotulo janela-g15.sh 'poe_veredito "$P" "nao-executado"; RC=3; return; fi' 'RC=3; return; fi' "$J" "FALHA validade b"
roda janela-controle-sem-ref janela-g15.sh 'extra=(LASTRO_RASCUNHO=ref LASTRO_CACHE=ref)' 'extra=()' "$J" "FALHA roteiro: ref/ref fora do controle"
roda janela-controle-so-rascunho janela-g15.sh 'extra=(LASTRO_RASCUNHO=ref LASTRO_CACHE=ref)' 'extra=(LASTRO_RASCUNHO=ref)' "$J" "FALHA roteiro: ref/ref fora do controle"
roda janela-principal-recebe-ref janela-g15.sh '[ "${5:-principal}" = controle ] && extra=(' 'extra=(' "$J" "FALHA roteiro: ref/ref fora do controle"
roda janela-herda-rascunho janela-g15.sh ' -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS' ' -u LASTRO_CACHE -u LASTRO_CACHE_FIOS' "$J" "FALHA roteiro: nao remove as seis variaveis de chave"
roda janela-herda-cache janela-g15.sh ' -u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS' ' -u LASTRO_RASCUNHO -u LASTRO_CACHE_FIOS' "$J" "FALHA roteiro: nao remove as seis variaveis de chave"
roda janela-herda-fios janela-g15.sh ' -u LASTRO_CACHE -u LASTRO_CACHE_FIOS' ' -u LASTRO_CACHE' "$J" "FALHA roteiro: nao remove as seis variaveis de chave"
roda janela-herda-grade janela-g15.sh ' -u LASTRO_EXPERTS_GRADE -u LASTRO_RASCUNHO' ' -u LASTRO_RASCUNHO' "$J" "FALHA roteiro: nao remove as seis variaveis de chave"
roda janela-fixa-denso janela-g15.sh '    "${extra[@]}" CUDA_VISIBLE_DEVICES="$UUID"' '    "${extra[@]}" LASTRO_GEMV=v1 CUDA_VISIBLE_DEVICES="$UUID"' "$J" "FALHA roteiro: atribui alguma chave proibida"
roda janela-fixa-grade-ref janela-g15.sh '    "${extra[@]}" CUDA_VISIBLE_DEVICES="$UUID"' '    "${extra[@]}" LASTRO_EXPERTS_GRADE=ref CUDA_VISIBLE_DEVICES="$UUID"' "$J" "FALHA roteiro: atribui alguma chave proibida"
roda janela-fixa-fios janela-g15.sh '    "${extra[@]}" CUDA_VISIBLE_DEVICES="$UUID"' '    "${extra[@]}" LASTRO_CACHE_FIOS=7 CUDA_VISIBLE_DEVICES="$UUID"' "$J" "FALHA roteiro: atribui alguma chave proibida"
roda janela-trava-do-p2-so-no-p4 janela-g15.sh 'if [ "$P" != p2 ] && [ "$LASTRO_P2" != VALIDO ]; then' 'if [ "$P" = p4 ] && [ "$LASTRO_P2" != VALIDO ]; then' "$J" "FALHA janela falsa b"
roda tabelas-ok-sem-chave-densa janela-g15.sh ' gemv_chave:v2a gemv_expert_chave:v2a' ' gemv_expert_chave:v2a' "$J" "FALHA tabelas_ok"
roda tabelas-ok-sem-braco janela-g15.sh 'for k in braco:$br rascunho_chave:$rs' 'for k in rascunho_chave:$rs' "$J" "FALHA tabelas_ok"
roda tabelas-ok-sem-rascunho janela-g15.sh 'for k in braco:$br rascunho_chave:$rs cache_chave:$cp' 'for k in braco:$br cache_chave:$cp' "$J" "FALHA tabelas_ok"
roda tabelas-ok-sem-cache janela-g15.sh ' cache_chave:$cp cache_fios:3' ' cache_fios:3' "$J" "FALHA tabelas_ok"
roda tabelas-ok-sem-fios janela-g15.sh ' cache_fios:3 gemv_chave' ' gemv_chave' "$J" "FALHA tabelas_ok"
roda tabelas-ok-controle-como-principal janela-g15.sh '[ "$br" = controle ] && { rs=ref; cp=ref; }' 'true' "$J" "FALHA tabelas_ok"
roda tabelas-ok-contador-ref-ignorado janela-g15.sh 'for c in experts_chamadas_ref $zr $zc; do' 'for c in $zr $zc; do' "$J" "FALHA tabelas_ok"
roda tabelas-ok-caminho-do-braco-ignorado janela-g15.sh 'for c in experts_chamadas_ref $zr $zc; do' 'for c in experts_chamadas_ref; do' "$J" "FALHA tabelas_ok"
roda tabelas-ok-zero-do-braco-invertido janela-g15.sh '[ "$br" = controle ] || { zr=rascunho_chamadas_ref; zc=copia_pedacos_ref; }' '[ "$br" = controle ] && { zr=rascunho_chamadas_ref; zc=copia_pedacos_ref; }' "$J" "FALHA tabelas_ok"
roda compila-sem-agrupamento compila-g15.sh 'exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade' 'true' "$J" "FALHA compila-g15"
roda compila-contagem-agrupamento-errada compila-g15.sh 'tabela, contadores)" 13 13 ""' 'tabela, contadores)" 12 12 ""' "$J" "FALHA compila-g15"
roda compila-sem-rascunho-fixo compila-g15.sh 'exige "testes do rascunho fixo (chave, contadores, contagem de operacoes)" 7 7 "" --lib rascunho_fixo' 'true' "$J" "FALHA compila-g15"
roda compila-sem-cache-copia compila-g15.sh 'exige "testes da copia do cache (chave, fios, fatias, pool)" 10 10 "" --lib cache_copia' 'true' "$J" "FALHA compila-g15"
roda compila-sem-perfil compila-g15.sh 'exige "testes puros do perfil_g15" 24 17 "" --test perfil_g15' 'true' "$J" "FALHA compila-g15"
roda compila-contagem-perfil-errada compila-g15.sh 'exige "testes puros do perfil_g15" 24 17 ""' 'exige "testes puros do perfil_g15" 18 13 ""' "$J" "FALHA compila-g15"
roda lanca-teto-do-envelope lanca-g15.sh '--dry-run --teto 1500' '--dry-run --teto 780' "$J" "FALHA lanca dry-run"
roda rust-sem-recusa-das-variaveis ../../rust/moe-rt/tests/perfil_g15.rs 'const VARS_CHAVE: [&str; 6] = ["LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS", "LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE"];' 'const VARS_CHAVE: [&str; 5] = ["LASTRO_RASCUNHO", "LASTRO_CACHE", "LASTRO_CACHE_FIOS", "LASTRO_GEMV", "LASTRO_GEMV_EXPERT"];' "$J" "FALHA perfil_g15.rs: VARS_CHAVE sem as seis variaveis"
roda rust-sem-linha-chaves-efetivas ../../rust/moe-rt/tests/perfil_g15.rs '"CHAVES-EFETIVAS: braco=' '"CHAVES-X: braco=' "$J" "FALHA perfil_g15"
roda analisador-ordem-sem-margem analisa-g15.py 'if k != lider and cont[lider][0] < MARGEM * cont[k][1] - EPS:' 'if False:' "$A" "AssertionError"
roda analisador-ordem-margem-contra-a-baixa analisa-g15.py 'cont[lider][0] < MARGEM * cont[k][1] - EPS' 'cont[lider][0] < MARGEM * cont[k][0] - EPS' "$A" "AssertionError"
roda analisador-ordem-lider-sem-seco analisa-g15.py 'secos = sorted(k for k, v in cont.items() if v[0] >= F_MIN - EPS)' 'secos = sorted(cont)' "$A" "AssertionError"
roda analisador-ordem-piso-estrito analisa-g15.py 'cont = {k: v for k, v in f.items() if v[1] >= F_MIN - EPS}' 'cont = {k: v for k, v in f.items() if v[1] > F_MIN}' "$A" "AssertionError"
roda analisador-ordem-piso-so-baixa analisa-g15.py 'cont = {k: v for k, v in f.items() if v[1] >= F_MIN - EPS}' 'cont = {k: v for k, v in f.items() if v[0] >= F_MIN - EPS}' "$A" "AssertionError"
roda analisador-ordem-seco-estrito analisa-g15.py 'secos = sorted(k for k, v in cont.items() if v[0] >= F_MIN - EPS)' 'secos = sorted(k for k, v in cont.items() if v[0] > F_MIN)' "$A" "AssertionError"
roda analisador-ordem-lider-pelo-menor analisa-g15.py 'lider = max(secos, key=lambda k: (cont[k][0], k))' 'lider = min(secos, key=lambda k: (cont[k][0], k))' "$A" "AssertionError"
roda analisador-ordem-nenhum-vira-sem-ordem analisa-g15.py 'return "NENHUM", "nenhuma frente passa o piso' 'return "SEM ORDEM", "nenhuma frente passa o piso' "$A" "AssertionError"
roda analisador-ordem-sem-ordem-vira-lider analisa-g15.py 'return "SEM ORDEM", "as frentes %s so passam' 'return sorted(cont)[0], "as frentes %s so passam' "$A" "AssertionError"
roda analisador-validade-sem-hash analisa-g15.py 'if kv.get("%s_%s_sha256" % (ident, t)) != sha_arquivo(cam):' 'if False:' "$A" "AssertionError"
roda analisador-validade-sem-veredito analisa-g15.py 'if kv.get("veredito_" + ident) != "VALIDO":' 'if False:' "$A" "AssertionError"
roda analisador-validade-sem-chaves analisa-g15.py 'if chv != esp_ch:' 'if False:' "$A" "AssertionError"
roda analisador-validade-chaves-do-braco-trocado analisa-g15.py 'chv = kv.get("chaves_efetivas" if braco == "principal" else "chaves_controle")' 'chv = kv.get("chaves_efetivas")' "$A" "AssertionError"
roda analisador-tabela-sem-chaves analisa-g15.py 'if ch != (braco,) + CHAVES[braco]:' 'if False:' "$A" "AssertionError"
roda analisador-tabela-sem-braco analisa-g15.py 'if ch != (braco,) + CHAVES[braco]:' 'if ch[1:] != CHAVES[braco]:' "$A" "AssertionError"
roda analisador-contador-sem-ref analisa-g15.py 'if v["experts_chamadas_ref"] != 0 or v["experts_chamadas_grade"] != esp:' 'if v["experts_chamadas_grade"] != esp:' "$A" "AssertionError"
roda analisador-contador-sem-grade analisa-g15.py 'if v["experts_chamadas_ref"] != 0 or v["experts_chamadas_grade"] != esp:' 'if v["experts_chamadas_ref"] != 0:' "$A" "AssertionError"
roda analisador-esperado-sem-camadas analisa-g15.py 'esp = (n + dec) * CAMADAS' 'esp = n * CAMADAS' "$A" "AssertionError"
roda analisador-rascunho-sem-conferir analisa-g15.py 'if (v["rascunho_chamadas_ref"], v["rascunho_chamadas_fixo"]) != (er, ef):' 'if False:' "$A" "AssertionError"
roda analisador-rascunho-braco-invertido analisa-g15.py 'er, ef = (0, esp) if par else (esp, 0)' 'er, ef = (esp, 0) if par else (0, esp)' "$A" "AssertionError"
roda analisador-copia-sem-dividir analisa-g15.py ' and v["copia_divididos"] == v["copia_pedacos_paralelo"]' '' "$A" "AssertionError"
roda analisador-copia-sem-bytes-do-cache analisa-g15.py ' or byt != v["cache_bytes_transferidos"]' '' "$A" "AssertionError"
roda analisador-copia-sem-copia-nenhuma analisa-g15.py 'if not ok or cop <= 0 or' 'if not ok or' "$A" "AssertionError"
roda analisador-ops-sem-conferir analisa-g15.py 'if any(abs(got[o] - OPS_TOKEN[braco][o]) > 1e-9 for o in OPS_GPU):' 'if False:' "$A" "AssertionError"
roda analisador-ops-do-braco-trocado analisa-g15.py 'abs(got[o] - OPS_TOKEN[braco][o]) > 1e-9' 'abs(got[o] - OPS_TOKEN["principal"][o]) > 1e-9' "$A" "AssertionError"
roda analisador-ops-tolerancia-larga analisa-g15.py 'abs(got[o] - OPS_TOKEN[braco][o]) > 1e-9' 'abs(got[o] - OPS_TOKEN[braco][o]) > 5.0' "$A" "AssertionError"
roda analisador-ops-sem-pedido-de-parede analisa-g15.py 'return False, "sem pedido de parede"' 'return True, "ok"' "$A" "AssertionError"
roda analisador-validade-compara-7-chaves analisa-g15.py 'esp_ch = "/".join(CHAVES[braco][:6])' 'esp_ch = "/".join(CHAVES[braco])' "$A" "AssertionError"   # defeito real achado em 19/11 com os dados: a validade registra 6 chaves, nao 7
}

J_CTRL=1
lista_controle() {
  case "$G15_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g15.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g15.py 'TETO_MIN = 1.15' 'TETO_MIN = 1.25' "$A" "AssertionError" ;;
    *) echo "G15_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G15_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g15-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g15: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${G15_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-g15: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
mkdir "$M" || exit 2
mkdir "$M/res" || exit 2
INICIO=$(date +%s)
FASE=executa
chama_lista
wait
# contabilidade: exatamente um veredito (^ok ou ^FALHA) e um status de worker por mutante planejado; sem resultado ou sem status = FALHA
NOK=0; NF=0
while read -r nome; do
  v=$(grep -c -e '^ok   mutante ' -e '^FALHA mutante ' "$M/res/$nome.txt" 2>/dev/null); v=${v:-0}
  if [ ! -f "$M/res/$nome.rc" ]; then echo "FALHA mutante $nome (sem resultado: o worker terminou sem publicar o status)"; NF=$((NF+1)); continue; fi
  if [ "$v" != 1 ]; then echo "FALHA mutante $nome (sem resultado: $v linha(s) de veredito)"; NF=$((NF+1)); continue; fi
  l=$(grep -e '^ok   mutante ' -e '^FALHA mutante ' "$M/res/$nome.txt"); echo "$l"
  case "$l" in ok*) NOK=$((NOK+1));; *) NF=$((NF+1));; esac
done < "$PLANO_LISTA"
rm -f "$PLANO_LISTA"
[ "$((NOK + NF))" = "$NPLAN" ] || { echo "FALHA contabilidade: $NOK + $NF resultados para $NPLAN mutantes planejados"; NF=$((NF+1)); }
echo "mutantes-g15: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && find mut-g15 -delete
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g15: OK (todos detectados)"; else echo "mutantes-g15: $NF nao detectado(s) ou sem resultado"; exit 1; fi
