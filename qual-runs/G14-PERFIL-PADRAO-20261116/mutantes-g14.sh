#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g14.sh, lanca-g14.sh, analisa-g14.py ou compila-g14.sh tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g14 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-g14 so e testado com o manifesto coerente).
# Removidos por equivalencia (rodada 269): analisador-cobertura-sem-token, -sem-kernel-de-parede e -sem-eventos; celulas_ok (token unico com n do resumo, mesmas celulas de kernel nao vazias em parede e eventos, ker_n = n) cobre o mesmo caso e substituiu os laços antigos de presenca.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g14"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G14_MUT_JOBS:-8}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G14_MUT_SO_CONTROLE=texto|preparo|morte roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G14_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G14_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G14_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${G14_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && eval "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
  case "$1" in ${G14_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. G14_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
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
J="G14_SEM_COMPILACAO=1 ./test-janela-g14.sh"
JC=./test-janela-g14.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-g14.py autoteste"
lista() {
# --- roteiro da janela e validade ---
roda estado-sempre-invalida janela-g14.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade a"
roda estado-sempre-valida janela-g14.sh 'local est=INVALIDA t pf ch=ausente;' 'local est=VALIDA t pf ch=ausente;' "$J" "FALHA validade b"
roda validade-chaves-fixas janela-g14.sh 'echo "chaves_efetivas=$ch"' 'echo "chaves_efetivas=v2a/v2a/grade"' "$J" "FALHA janela falsa g"
roda validade-sem-chaves janela-g14.sh 'echo "chaves_efetivas=$ch"; ' '' "$J" "FALHA validade a"
roda validade-sem-hashes janela-g14.sh 'echo "${pf}_${t}_sha256=$(sha256sum "$SAIDA/perfil-$pf.$t.tsv" | cut -d'"' '"' -f1)"' 'true' "$J" "FALHA validade a: hashes"
roda validade-sem-hash-do-p4 janela-g14.sh 'for pf in p2 p4 p3; do for t in fases lotes resumo; do [ -f' 'for pf in p2 p3; do for t in fases lotes resumo; do [ -f' "$J" "FALHA validade a: hashes"
roda validade-preexistente-nao-recusa janela-g14.sh '  [ ! -e "$SAIDA/validade-g14.txt" ] || { echo "RECUSADO: validade-g14.txt ja existe (uma execucao por pasta de saida)"; exit 2; }' '  true' "$J" "FALHA validade pre-existente"
roda p4-e-p3-sem-trava-do-p2 janela-g14.sh 'if [ "$P" != p2 ] && [ "$LASTRO_P2" != VALIDO ]; then' 'if false; then' "$J" "FALHA janela falsa b"
roda validade-nao-executado-sem-rotulo janela-g14.sh '[ "$P" = p4 ] && LASTRO_P4="nao-executado"; [ "$P" = p3 ] && LASTRO_P3="nao-executado"; RC=3; return; fi' 'RC=3; return; fi' "$J" "FALHA validade b"
roda reprova-vira-sem-prova janela-g14.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA veredito reprova"
roda i6-sempre-verdadeiro janela-g14.sh "i6_lastro() { grep -q 'perfil_g14' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA I6 lastro sem"
roda tabelas-ok-sem-contar-pedidos janela-g14.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA tabelas_ok contar pedidos pelo hash"
roda tabelas-ok-sem-chave-densa janela-g14.sh 'for k in gemv_chave:v2a gemv_expert_chave:v2a' 'for k in gemv_expert_chave:v2a' "$J" "FALHA tabelas_ok denso v1"
roda tabelas-ok-sem-chave-experts janela-g14.sh ' gemv_expert_chave:v2a experts_grade_chave:grade' ' experts_grade_chave:grade' "$J" "FALHA tabelas_ok experts v1"
roda tabelas-ok-sem-chave-agrupamento janela-g14.sh ' experts_grade_chave:grade experts_grade_explicita:false; do' ' experts_grade_explicita:false; do' "$J" "FALHA tabelas_ok agrupamento ref"
roda tabelas-ok-sem-explicita janela-g14.sh ' experts_grade_chave:grade experts_grade_explicita:false; do' ' experts_grade_chave:grade; do' "$J" "FALHA tabelas_ok agrupamento explicito"
roda tabelas-ok-sem-comparar-valor janela-g14.sh '= "${k##*:}" ] || return 1' '!= "" ] || return 1' "$J" "FALHA tabelas_ok denso v1"
roda tabelas-ok-contador-ref-ignorado janela-g14.sh '$5=="experts_chamadas_ref" && $6!=0 {c++}' '$5=="experts_chamadas_ref" && $6!=0 && 0 {c++}' "$J" "FALHA tabelas_ok ref"
roda tabelas-ok-contador-grade-sem-igualdade janela-g14.sh '"$p.resumo.tsv")" = "$esp" ] && [ "$(awk' '"$p.resumo.tsv")" -ge 0 ] && [ "$(awk' "$J" "FALHA tabelas_ok sem contador"
roda janela-herda-gemv janela-g14.sh '-u LASTRO_GEMV -u LASTRO_GEMV_EXPERT' '-u LASTRO_GEMV_EXPERT' "$J" "FALHA pasta de dumps do Lastro"
roda janela-herda-gemv-expert janela-g14.sh '-u LASTRO_GEMV_EXPERT ' '' "$J" "FALHA pasta de dumps do Lastro"
roda janela-herda-grade janela-g14.sh '-u LASTRO_EXPERTS_GRADE -u LASTRO_G6_SAIDA' '-u LASTRO_G6_SAIDA' "$J" "FALHA pasta de dumps do Lastro"
roda janela-fixa-expert-v1 janela-g14.sh '    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1' '    LASTRO_GEMV_EXPERT=v1 CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1' "$J" "FALHA roteiro: atribui alguma chave"
roda janela-fixa-grade-ref janela-g14.sh '    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1' '    LASTRO_EXPERTS_GRADE=ref CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1' "$J" "FALHA pasta de dumps do Lastro"
roda janela-fixa-denso janela-g14.sh '    CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1' '    LASTRO_GEMV=v2a CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1' "$J" "FALHA roteiro: atribui alguma chave"
roda janela-nao-remove-saida-g6 janela-g14.sh '-u LASTRO_G6_SAIDA -u LASTRO_G9_SAIDA ' '' "$J" "FALHA saida/argumentos do teste"
roda janela-sem-dump-g14 janela-g14.sh 'sha256sum -c --quiet "$DUMP_SHA"' 'true' "$J" "FALHA janela dump adulterado"
roda janela-sem-aviso-dump-ausente janela-g14.sh '[ -f "$DUMP_SHA" ] || recusa "DUMP-G14.sha256 ausente"' 'true' "$J" "FALHA janela sem DUMP"
roda janela-binario-nao-unico janela-g14.sh '[ "$n" = 1 ] || return 1' 'true' "$J" "FALHA acha_binario 2"
roda janela-placa-sem-memoria janela-g14.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" "FALHA placa mem"
roda janela-limpa-sem-home janela-g14.sh "-e 's#/home/[^/ ]+#/<home>#g' " '' "$J" "FALHA limpa"
roda janela-teto-sem-maximo janela-g14.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" "FALHA teto"
roda janela-aceita-qualquer-perfil janela-g14.sh 'case $p in p2|p4|p3) ;; *)' 'case $p in *) ;; *)' "$J" "FALHA perfil"
roda janela-nao-mata-descendente janela-g14.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" "FALHA descendente que sobra"
roda janela-saneamento-sem-rc janela-g14.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" "FALHA saneamento"
roda janela-sem-fim-interrompida janela-g14.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" "FALHA saneamento"
# --- compila-g14.sh ---
roda compila-filtro-denso-inexistente compila-g14.sh 'TESTE_CUBIN_DENSO=candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas' 'TESTE_CUBIN_DENSO=outro_teste' "$J" "FALHA compila-g14: TESTE_CUBIN_DENSO"
roda compila-filtro-grade-inexistente compila-g14.sh 'TESTE_CUBIN_GRADE=kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot' 'TESTE_CUBIN_GRADE=outro_teste' "$J" "FALHA compila-g14: TESTE_CUBIN_GRADE"
roda compila-sem-exact compila-g14.sh '"$TESTE_CUBIN_GRADE" -- --exact --nocapture' '"$TESTE_CUBIN_GRADE" -- --nocapture' "$J" "FALHA compila-g14: etapas"
roda compila-sem-despacho compila-g14.sh 'exige "testes do despacho" 7 7 "" --lib gemv_despacho' 'true' "$J" "FALHA compila-g14: etapas"
roda compila-sem-agrupamento compila-g14.sh 'exige "testes do agrupamento (chave, plano, tabela, contadores)" 12 12 "" --lib experts_grade' 'true' "$J" "FALHA compila-g14: etapas"
roda compila-contagem-agrupamento-errada compila-g14.sh 'exige "testes do agrupamento (chave, plano, tabela, contadores)" 12 12' 'exige "testes do agrupamento (chave, plano, tabela, contadores)" 7 7' "$J" "FALHA compila-g14: etapas"
roda compila-sem-moe-gpu compila-g14.sh 'exige "testes do moe_gpu" 5 5 "" --lib moe_gpu::tests' 'true' "$J" "FALHA compila-g14: etapas"
roda compila-sem-perfil compila-g14.sh 'exige "testes puros do perfil_g14" 18 13 "" --test perfil_g14' 'true' "$J" "FALHA compila-g14: etapas"
roda compila-sem-cubin-denso compila-g14.sh 'exige "o v2a denso ate o cubin sm_120" 1 1 "cubin ok: 9 " --test microbench_g8 "$TESTE_CUBIN_DENSO" -- --exact --nocapture' 'true' "$J" "FALHA compila-g14: etapas"
roda compila-sem-cubin-grade compila-g14.sh 'exige "os 4 kernels agrupados ate o cubin sm_120" 1 1 "cubin ok: 4 " --test microbench_g13 "$TESTE_CUBIN_GRADE" -- --exact --nocapture' 'true' "$J" "FALHA compila-g14: etapas"
roda compila-sem-checar-contagem compila-g14.sh '{ [ "$rc" = 0 ] && printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && printf '"'"'%s\n'"'"' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; }' '{ [ "$rc" = 0 ]; }' "$J" "FALHA exige:"
roda compila-sem-linha-cubin compila-g14.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" "FALHA exige:"
roda compila-sem-tileiras compila-g14.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-g14 sem LASTRO"
# --- transporte derivado do CONGELADO e dependencias de include_* ---
roda lanca-lista-sem-um-caminho lanca-g14.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g14.sh)' "$J" "FALHA pacote do lanca-g14 nao cobre"
roda lanca-lista-sem-as-fontes lanca-g14.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-g14 nao cobre"
roda lanca-lista-sem-o-teste lanca-g14.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v perfil_g14.rs)' "$J" "FALHA pacote do lanca-g14 nao cobre"
roda lanca-lista-sem-o-dump lanca-g14.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v DUMP-G14)' "$J" "FALHA pacote do lanca-g14 nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-g14.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-g14 nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-g14.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-g14 nao cobre"
roda lanca-leva-arquivo-fora-do-manifesto lanca-g14.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; echo qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh; })' "mkdir -p ../G4E-FECHAMENTO-GPU-20261115 && echo x > ../G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh && $J" "FALHA pacote do lanca-g14 leva fora"
roda lanca-extrai-sem-substituir lanca-g14.sh 'tar -C \$HOME/$G14_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$G14_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
roda lanca-teto-do-envelope lanca-g14.sh '--dry-run --teto 2300' '--dry-run --teto 780' "$J" "FALHA lanca dry-run"
FILTRO='a1_sim_token_barreira' roda manifesto-sem-fixture-a1 janela-g14.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='a2_sim_passo_barreira' roda manifesto-sem-fixture-a2 janela-g14.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='fixture-linha-groot' roda manifesto-sem-fixture-linha-groot janela-g14.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='roda-cmp-lastro' roda manifesto-sem-roteiro-cmp janela-g14.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='a2_sim_passo_barreira' roda pacote-sem-fixture-nao-compila janela-g14.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$JC" "FALHA compilacao do pacote em destino novo"
roda dump-g14-diferente-do-g13 DUMP-G14.sha256 '1dbbe12972bf02769a518dff60d6aa4754248b1ebb5766109f3a38bb209b92f0  g1-p1/ids.txt' '0dbbe12972bf02769a518dff60d6aa4754248b1ebb5766109f3a38bb209b92f0  g1-p1/ids.txt' "$J" "FALHA DUMP-G14.sha256 difere"
# --- harness Rust (guardas de texto) ---
roda rust-fixa-chave ../../rust/moe-rt/tests/perfil_g14.rs '    let (k_denso, k_experts, k_grade) = (chave(), chave_expert(), chave_grade_e_explicita());' '    moe_rt::gemv_despacho::define_chave(Chave::V2a);
    let (k_denso, k_experts, k_grade) = (chave(), chave_expert(), chave_grade_e_explicita());' "$J" "FALHA perfil_g14.rs: executa_g14 fixa chave"
roda rust-sem-recusa-das-variaveis ../../rust/moe-rt/tests/perfil_g14.rs '    if ["LASTRO_GEMV", "LASTRO_GEMV_EXPERT", "LASTRO_EXPERTS_GRADE"].iter().any(' '    if ["LASTRO_GEMV", "LASTRO_GEMV_EXPERTX", "LASTRO_EXPERTS_GRADE"].iter().any(' "$J" "FALHA perfil_g14.rs: ordem recusa"
roda rust-le-chaves-depois-do-modelo ../../rust/moe-rt/tests/perfil_g14.rs '(chave(), chave_expert(), chave_grade_e_explicita());' '(chave(), chave_expert(), moe_rt::experts_grade::chave_grade().map(|c| (c, false)));' "$J" "FALHA perfil_g14.rs: ordem recusa"
roda rust-sem-registro-do-denso ../../rust/moe-rt/tests/perfil_g14.rs '("gemv_chave", chave()' '("gemv_chaveX", chave()' "$J" "FALHA perfil_g14.rs: executa_g14 nao registra"
roda rust-sem-registro-dos-experts ../../rust/moe-rt/tests/perfil_g14.rs '("gemv_expert_chave"' '("gemv_expert_chaveX"' "$J" "FALHA perfil_g14.rs: executa_g14 nao registra"
roda rust-sem-registro-do-agrupamento ../../rust/moe-rt/tests/perfil_g14.rs '("experts_grade_chave"' '("experts_grade_chaveX"' "$J" "FALHA perfil_g14.rs: executa_g14 nao registra"
roda rust-sem-registro-da-explicita ../../rust/moe-rt/tests/perfil_g14.rs '("experts_grade_explicita"' '("experts_grade_explicitaX"' "$J" "FALHA perfil_g14.rs: executa_g14 nao registra"
roda rust-sem-registro-do-contador-ref ../../rust/moe-rt/tests/perfil_g14.rs '("experts_chamadas_ref", d_ref.to_string())' '("experts_chamadas_refX", d_ref.to_string())' "$J" "FALHA perfil_g14.rs: executa_g14 nao registra"
roda rust-sem-registro-do-contador-grade ../../rust/moe-rt/tests/perfil_g14.rs '("experts_chamadas_grade", d_grade.to_string())' '("experts_chamadas_gradeX", d_grade.to_string())' "$J" "FALHA perfil_g14.rs: executa_g14 nao registra"
roda rust-sem-linha-chaves-efetivas ../../rust/moe-rt/tests/perfil_g14.rs 'println!("CHAVES-EFETIVAS:' 'println!("CHAVESX:' "$J" "FALHA perfil_g14.rs: executa_g14 nao registra"
# --- analisador: constantes, regra de ordem, validade, contadores ---
roda analisador-sem-confere-decode-passos analisa-g14.py 'if dec != DECODE_PASSOS or (perfil is not None' 'if False or (perfil is not None' "$A" "AssertionError"
roda analisador-sem-confere-tokens-do-prompt analisa-g14.py 'and n != TOKENS_PROMPT[perfil]):' 'and False):' "$A" "AssertionError"
roda analisador-sem-cobertura analisa-g14.py '    if not cok:' '    if False:' "$A" "AssertionError"
roda analisador-sem-contagem-de-medidas analisa-g14.py 'if len(vivos[modo]) != MEDIDAS[perfil]:' 'if False:' "$A" "AssertionError"
roda analisador-medidas-do-p3-duas analisa-g14.py 'MEDIDAS = {"p2": 2, "p4": 2, "p3": 1}' 'MEDIDAS = {"p2": 2, "p4": 2, "p3": 2}' "$A" "AssertionError"
roda analisador-tempo-sem-finito analisa-g14.py 'return x is not None and math.isfinite(x) and x > 0' 'return x is not None and x > 0' "$A" "AssertionError"
roda analisador-tempo-sem-positivo analisa-g14.py 'return x is not None and math.isfinite(x) and x > 0' 'return x is not None and math.isfinite(x)' "$A" "AssertionError"
roda analisador-tempo-ausente-passa analisa-g14.py 'return x is not None and math.isfinite(x) and x > 0' 'return x is None or (math.isfinite(x) and x > 0)' "$A" "AssertionError"
roda analisador-sem-tempos-obrigatorios analisa-g14.py '                if not positivo(num(d[p].get(ch))):' '                if False:' "$A" "AssertionError"
roda analisador-fases-sem-finito analisa-g14.py 'if x is None or not math.isfinite(x):' 'if x is None:' "$A" "AssertionError"
roda analisador-cobertura-so-decode analisa-g14.py 'FASES_OBRIG = ("prefill_resto", "decode")' 'FASES_OBRIG = ("decode",)' "$A" "AssertionError"
roda analisador-celulas-sem-kernel-na-referencia analisa-g14.py '        if not ref:' '        if False:' "$A" "AssertionError"
roda analisador-sem-celulas analisa-g14.py '    return celulas_ok(d, fases, vivos)' '    return True, "ok"' "$A" "AssertionError"
roda analisador-celulas-sem-comparar analisa-g14.py '            if cel != ref:' '            if False:' "$A" "AssertionError"
roda analisador-celulas-sem-contagem analisa-g14.py '            if cel != ref:' '            if set(cel) != set(ref):' "$A" "AssertionError"
roda analisador-celulas-so-parede analisa-g14.py '            if cel != ref:' '            if cel != ref and medidos[p] == "parede":' "$A" "AssertionError"
roda analisador-celulas-so-eventos analisa-g14.py '            if cel != ref:' '            if cel != ref and medidos[p] == "eventos":' "$A" "AssertionError"
roda analisador-celulas-sem-eventos-medidos analisa-g14.py 'medidos = {p: m for m in ("parede", "eventos") for p in vivos[m]}' 'medidos = {p: m for m in ("parede",) for p in vivos[m]}' "$A" "AssertionError"
roda analisador-celulas-ker-n-ignorado analisa-g14.py '                    if kn is None or kn != n:' '                    if False:' "$A" "AssertionError"
roda analisador-celulas-duplicada-aceita analisa-g14.py '        if c > 1:' '        if False:' "$A" "AssertionError"
roda analisador-token-n-nao-conferido analisa-g14.py 'if len(ns) != 1 or esperado is None or ns[0] != esperado:' 'if False:' "$A" "AssertionError"
roda analisador-token-prefill-sem-menos-1 analisa-g14.py '(num(d[p].get("prefill_tokens")) or 0) - 1' '(num(d[p].get("prefill_tokens")) or 0)' "$A" "AssertionError"
roda analisador-token-decode-fixo analisa-g14.py 'esperado = num(d[p].get("decode_passos")) if fase == "decode"' 'esperado = 10 if fase == "decode"' "$A" "AssertionError"
roda analisador-teto-min-1-25 analisa-g14.py 'TETO_MIN = 1.15' 'TETO_MIN = 1.25' "$A" "AssertionError"
roda analisador-margem-1-6 analisa-g14.py 'MARGEM = 1.5 ' 'MARGEM = 1.6 ' "$A" "AssertionError"
roda analisador-r1-1-07 analisa-g14.py 'R1_MAX = 1.05' 'R1_MAX = 1.07' "$A" "AssertionError"
roda analisador-r2-20 analisa-g14.py 'R2_MAX = 0.15' 'R2_MAX = 0.20' "$A" "AssertionError"
roda analisador-dispersao-15 analisa-g14.py 'DISP = 0.10' 'DISP = 0.15' "$A" "AssertionError"
roda analisador-camadas-39 analisa-g14.py 'CAMADAS = 40' 'CAMADAS = 39' "$A" "AssertionError"
roda analisador-realizavel-0-6 analisa-g14.py 'REALIZAVEL = 0.5 ' 'REALIZAVEL = 0.6 ' "$A" "AssertionError"
roda analisador-referencia-g13-20 analisa-g14.py 'REF_G13_MS = 18.74' 'REF_G13_MS = 20.0' "$A" "AssertionError"
roda analisador-ordem-sem-margem-de-a analisa-g14.py 'if sa == "passa" and fa_lo >= MARGEM * fb - EPS:' 'if sa == "passa":' "$A" "AssertionError"
roda analisador-ordem-b-contra-a-baixo analisa-g14.py 'if fb >= MARGEM * fa_hi - EPS:' 'if fb >= MARGEM * fa_lo - EPS:' "$A" "AssertionError"
roda analisador-piso-so-com-a-alta analisa-g14.py 'sa = "passa" if fa_lo >= F_MIN - EPS else ("so-estimado" if fa_hi >= F_MIN - EPS else "abaixo")' 'sa = "passa" if fa_hi >= F_MIN - EPS else "abaixo"' "$A" "AssertionError"
roda analisador-piso-estrito analisa-g14.py 'sa = "passa" if fa_lo >= F_MIN - EPS' 'sa = "passa" if fa_lo > F_MIN' "$A" "AssertionError"
roda analisador-piso-de-b-frouxo analisa-g14.py 'pb = fb >= F_MIN - EPS' 'pb = fb >= 0.05' "$A" "AssertionError"
roda analisador-piso-de-b-estrito analisa-g14.py 'pb = fb >= F_MIN - EPS' 'pb = fb > F_MIN' "$A" "AssertionError"
roda analisador-a-sozinho-vira-b analisa-g14.py 'return "A", "B abaixo do piso"' 'return "B", "B abaixo do piso"' "$A" "AssertionError"
roda analisador-so-estimado-vira-a analisa-g14.py 'return "SEM ORDEM", "A so passa o piso com G2 estimado e B esta abaixo dele"' 'return "A", "x"' "$A" "AssertionError"
roda analisador-nenhum-vira-sem-ordem analisa-g14.py 'return "NENHUM", "A e B abaixo do piso de %.2fx" % TETO_MIN' 'return "SEM ORDEM", "x"' "$A" "AssertionError"
roda analisador-teto-sem-inverso analisa-g14.py 'return 1.0 / (1.0 - f) if f < 1.0 else float("inf")' 'return 1.0 / f if f > 0 else float("inf")' "$A" "AssertionError"
roda analisador-combina-sem-discordancia analisa-g14.py '    if v2[0] != v4[0]:' '    if False:' "$A" "AssertionError"
roda analisador-combina-sem-nao-decide analisa-g14.py '    if v2[0] == "NAO DECIDE" or v4[0] == "NAO DECIDE":' '    if False:' "$A" "AssertionError"
roda analisador-decisao-so-p2 analisa-g14.py 'dec = combina(d2, d4)' 'dec = d2' "$A" "AssertionError"
roda analisador-decisao-sem-sem-prova analisa-g14.py 'if d2[0] == "SEM PROVA" or d4[0] == "SEM PROVA":' 'if False:' "$A" "AssertionError"
roda analisador-r1-ignorado analisa-g14.py 'if c["r1"] is None or c["r1"] > R1_MAX + EPS:' 'if c["r1"] is None:' "$A" "AssertionError"
roda analisador-r2-ignorado analisa-g14.py 'if c[k]["r2_frac"] is None or c[k]["r2_frac"] > R2_MAX + EPS:' 'if c[k]["r2_frac"] is None:' "$A" "AssertionError"
roda analisador-dispersao-ignorada analisa-g14.py 'if c[k] is not None and c[k] > DISP + EPS:' 'if False:' "$A" "AssertionError"
roda analisador-g3-sem-as-outras-operacoes analisa-g14.py 'g1, g3, g4 = pedir, max(gpu - g2, 0.0), cpu' 'g1, g3, g4 = pedir, max(ker_par - g2, 0.0), cpu' "$A" "AssertionError"
roda analisador-extremos-de-a-iguais analisa-g14.py 'return (c["gb"]["G3_lancamento_espera_copias_pequenas"] / t, c["ge"]["G3_lancamento_espera_copias_pequenas"] / t,' 'return (c["ge"]["G3_lancamento_espera_copias_pequenas"] / t, c["ge"]["G3_lancamento_espera_copias_pequenas"] / t,' "$A" "AssertionError"
roda analisador-passo-sem-dividir-por-token analisa-g14.py '"tok_ms": ge["token_ms"] / nt' '"tok_ms": ge["token_ms"]' "$A" "AssertionError"
roda analisador-lancamentos-sem-dividir analisa-g14.py 'o["kernel"] / nt, o["aloca"] / nt' 'o["kernel"], o["aloca"] / nt' "$A" "AssertionError"
roda analisador-validade-sem-hash analisa-g14.py 'if kv.get("%s_%s_sha256" % (perfil, t)) != sha_arquivo(cam):' 'if False:' "$A" "AssertionError"
roda analisador-validade-sem-veredito analisa-g14.py 'if kv.get("veredito_" + perfil) != "VALIDO":' 'if False:' "$A" "AssertionError"
roda analisador-validade-sem-chaves analisa-g14.py 'if kv.get("chaves_efetivas") != "/".join(CHAVES):' 'if False:' "$A" "AssertionError"
roda analisador-tabela-sem-chaves analisa-g14.py 'if ch != CHAVES + ("false",):' 'if False:' "$A" "AssertionError"
roda analisador-tabela-sem-linhas-de-chave analisa-g14.py '    if ch is None:' '    if False:' "$A" "Error"
roda analisador-chave-duplicada-aceita analisa-g14.py 'if len(geral.get(k, [])) != 1:' 'if len(geral.get(k, [])) < 1:' "$A" "AssertionError"
roda analisador-pedidos-do-roteiro analisa-g14.py 'if len(d) != PEDIDOS[perfil]:' 'if False:' "$A" "AssertionError"
roda analisador-contador-sem-ref analisa-g14.py 'if cr != 0 or cg != (n + dec) * CAMADAS:' 'if cg != (n + dec) * CAMADAS:' "$A" "AssertionError"
roda analisador-contador-sem-grade analisa-g14.py 'if cr != 0 or cg != (n + dec) * CAMADAS:' 'if cr != 0:' "$A" "AssertionError"
roda analisador-contador-nao-conferido analisa-g14.py 'return False, "caminho nao mostrou efeito: " + m' 'pass' "$A" "AssertionError"
roda analisador-esperado-sem-camadas analisa-g14.py 'cg != (n + dec) * CAMADAS' 'cg != n * CAMADAS' "$A" "AssertionError"
roda analisador-leitura-aceita-linha-curta analisa-g14.py 'if None in r or any(v is None for v in r.values()):' 'if False:' "$A" "AssertionError"
roda analisador-leitura-aceita-coluna-extra analisa-g14.py 'if None in r or any(v is None for v in r.values()):' 'if any(v is None for v in r.values()):' "$A" "AssertionError"
roda analisador-leitura-aceita-coluna-ausente analisa-g14.py 'if None in r or any(v is None for v in r.values()):' 'if None in r:' "$A" "AssertionError"
roda analisador-sem-vigiar-tabela-ilegivel analisa-g14.py '    except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
        return False, "tabela ilegivel: %s" % e
    ch = chaves_da_tabela(pref)' '    except ZeroDivisionError as e:
        return False, "tabela ilegivel: %s" % e
    ch = chaves_da_tabela(pref)' "$A" "Error"
roda analisador-eventos-com-falha-viram-zero analisa-g14.py 'if not par or not eve or any(d[p].get("eventos_falhas", "0") != "0" for p in eve):' 'if not par or not eve:' "$A" "AssertionError"
}

J_CTRL=1
lista_controle() {
  case "$G14_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g14.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g14.py 'TETO_MIN = 1.15' 'TETO_MIN = 1.25' "$A" "AssertionError" ;;
    *) echo "G14_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G14_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g14-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g14: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${G14_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-g14: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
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
echo "mutantes-g14: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && rm -rf mut-g14
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g14: OK (todos detectados)"; else echo "mutantes-g14: $NF nao detectado(s) ou sem resultado"; exit 1; fi
