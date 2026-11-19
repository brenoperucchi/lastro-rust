#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g16.sh, lanca-g16.sh, compila-g16.sh, analisa-g16.py ou do harness microbench_g16.rs tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g16 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU. TMPDIR dos autotestes = <copia>/tmp (nunca /tmp).
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere. Os mutantes de Rust compilam e rodam os testes puros (so no Debian, com CARGO_TARGET_DIR proprio fora de /tmp).
# Oraculos estreitos: cada mutante espera o TEXTO da verificacao que prova a causa (a mensagem do ok/ko ou da asserção), nao so um codigo de saida. G16_MUT_SO e um glob do nome (sem '|').
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g16"
CT=${G16_MUT_CARGO_TARGET:-${HOME:?}/.cache/cargo-target/g16-mut}   # alvo do cargo dos mutantes de Rust (fora de /tmp)
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G16_MUT_JOBS:-4}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G16_MUT_SO_CONTROLE=texto|preparo|morte roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G16_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G16_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G16_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${G16_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && export TMPDIR="$M/tmp" && timeout -k 10 "${G16_MUT_TETO:-1500}" bash -c "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
  case "$1" in ${G16_MUT_SO:-*}) ;; *) return 0 ;; esac   # filtro opcional (glob do nome, ex. G16_MUT_SO='analisador-*'): so os mutantes que casam entram no plano e rodam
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
J="G16_SEM_COMPILACAO=1 ./test-janela-g16.sh"
A="python3 -I analisa-g16.py autoteste"
RS="cd ../../rust/moe-rt && CARGO_TARGET_DIR=$CT CARGO_BUILD_JOBS=6 CUDA_VISIBLE_DEVICES= cargo test --release --offline --test microbench_g16"   # testes puros do harness (Rust), so no Debian
lista() {
# --- janela-g16.sh: blocos e recusas ---
roda placa-sem-memoria janela-g16.sh '[ "${1##*, }" -ge 30000 ]' 'true' "$J" "FALHA placa mem"
roda placa-sem-capacidade janela-g16.sh 'RTX 5090, 12\.0, [0-9]+$' 'RTX 5090, [0-9.]+, [0-9]+$' "$J" "FALHA placa cc"
roda placa-qualquer janela-g16.sh 'grep -Eq '"'"'RTX 5090, 12' 'grep -Eq '"'"'RTX [0-9]+, 12' "$J" "FALHA placa nome"
roda vazia-sempre-vazia janela-g16.sh "[ -z \"\$(printf '%s' \"\$1\" | tr -d '[:space:]')\" ]" 'true' "$J" "FALHA ocupada"
roda i6-sempre-verdadeiro janela-g16.sh "i6_micro() { grep -q 'microbench_g16' \"\$1\" 2>/dev/null; }" 'i6_micro() { true; }' "$J" "FALHA I6 sem"
roda veredito-reprova-vira-sem-prova janela-g16.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' '' "$J" "FALHA veredito reprova"
roda veredito-ignora-rc janela-g16.sh '[ "$2" = 0 ] && grep -q '"'"'^VEREDITO: PASSA'"'"'' 'grep -q '"'"'^VEREDITO: PASSA'"'"'' "$J" "FALHA veredito rc124"
roda veredito-sem-ignorado janela-g16.sh 'IGNORADO|^VEREDITO: SEM PROVA' '^VEREDITO: SEM PROVA' "$J" "FALHA veredito ignorado com PASSA"
roda veredito-sem-sem-prova janela-g16.sh 'IGNORADO|^VEREDITO: SEM PROVA' 'IGNORADO' "$J" "FALHA veredito sem prova com PASSA"
roda ambiente-vazia-passa janela-g16.sh '[ -z "${!v+x}" ] || return 1' '[ -z "${!v:-}" ] || return 1' "$J" "FALHA ambiente limpo com LASTRO_GEMV vazia"
roda ambiente-sem-lanc janela-g16.sh 'LASTRO_CACHE_FIOS LASTRO_LANC"' 'LASTRO_CACHE_FIOS"' "$J" "FALHA ambiente limpo com LASTRO_LANC"
roda ambiente-sem-gemv-expert janela-g16.sh 'LASTRO_GEMV LASTRO_GEMV_EXPERT LASTRO_EXPERTS_GRADE' 'LASTRO_GEMV LASTRO_EXPERTS_GRADE' "$J" "FALHA ambiente limpo com LASTRO_GEMV_EXPERT"
roda ambiente-nao-recusa janela-g16.sh 'ambiente_limpo || { echo "RECUSADO: uma variavel' 'true || { echo "RECUSADO: uma variavel' "$J" "FALHA janela com LASTRO_GEMV"
roda binario-nao-unico janela-g16.sh '[ "$n" = 1 ] || return 1' 'true' "$J" "FALHA acha_binario 2"
roda binario-nao-executavel janela-g16.sh '[ -f "$f" ] && [ -x "$f" ] || continue' '[ -f "$f" ] || continue' "$J" "FALHA acha_binario nx"
roda binario-aceita-extensao janela-g16.sh 'case ${f##*/} in *.*) continue;; esac' '' "$J" "FALHA acha_binario 1"
roda tabelas-aceita-so-cabecalho janela-g16.sh '[ "$(wc -l < "$1.$t")" -ge 2 ]' '[ "$(wc -l < "$1.$t")" -ge 1 ]' "$J" "FALHA tabelas_micro resumo curto"
roda estado-ignora-rc janela-g16.sh '[ "$1" = 0 ] && [ "$2" = limpo ]' '[ "$2" = limpo ]' "$J" "FALHA estado rc"
roda estado-ignora-ambiente janela-g16.sh '[ "$2" = limpo ] && [ "$3" = VALIDO ]' '[ "$3" = VALIDO ]' "$J" "FALHA estado ambiente"
roda estado-ignora-isolados janela-g16.sh '[ "$3" = VALIDO ] && [ "$4" = VALIDO ]' '[ "$4" = VALIDO ]' "$J" "FALHA estado veredito 1"
roda estado-ignora-gdn janela-g16.sh '[ "$4" = VALIDO ] && [ "$5" = VALIDO ]' '[ "$5" = VALIDO ]' "$J" "FALHA estado veredito 2"
roda estado-ignora-cauda janela-g16.sh '[ "$5" = VALIDO ] && [ "$6" = VALIDO ]' '[ "$6" = VALIDO ]' "$J" "FALHA estado veredito 3"
roda estado-ignora-token janela-g16.sh '[ "$5" = VALIDO ] && [ "$6" = VALIDO ] && echo VALIDA' '[ "$5" = VALIDO ] && echo VALIDA' "$J" "FALHA estado veredito 4"
roda estado-sempre-valida janela-g16.sh '"$(calcula_estado "$rc" limpo "$V_ISOLADOS" "$V_GDN" "$V_CAUDA" "$V_TOKEN")"' 'VALIDA' "$J" "FALHA janela falsa c"
roda validade-sem-chaves-ambiente janela-g16.sh '; echo "chaves_ambiente=$4"' '' "$J" "FALHA validade:"
roda validade-ordem-trocada janela-g16.sh 'for e in isolados gdn cauda token; do for t in tsv resumo; do' 'for e in isolados cauda gdn token; do for t in tsv resumo; do' "$J" "FALHA leitor do analisador"
roda validade-ausente-vazio janela-g16.sh 'else h=ausente; fi' 'else h=""; fi' "$J" "FALHA validade:"
roda validade-sobrescreve janela-g16.sh '> "$1/validade-g16.txt"' '>| "$1/validade-g16.txt"' "$J" "FALHA validade sobrescreveu"
roda validade-hash-do-tsv-errado janela-g16.sh 'if [ "$t" = tsv ]; then f="$1/$e.tsv"; else f="$1/$e.resumo.tsv"; fi' 'f="$1/$e.tsv"' "$J" "FALHA validade b: hashes"
roda validade-preexistente-nao-recusa janela-g16.sh '  [ ! -e "$SAIDA/validade-g16.txt" ] || { echo "RECUSADO: validade-g16.txt ja existe (uma execucao por pasta de saida)"; exit 2; }' '  true' "$J" "FALHA validade pre-existente"
roda fim-interrompida-nao-registra janela-g16.sh '[ -n "${FIM_REGISTRADO:-}" ] || registra "FIM (interrompida) rc=$rc"' 'true' "$J" "FALHA saneamento (fim-interrompida)"
roda saneamento-sem-rc janela-g16.sh '[ "$rc" -ne 0 ] || rc=6' 'true' "$J" "FALHA saneamento (sane-rc0)"
roda cleanup-sem-rc janela-g16.sh '(pids:$PENDENTES)"; [ "$rc" -ne 0 ] || rc=4; }' '(pids:$PENDENTES)"; }' "$J" "FALHA falha de cleanup (exit-rc0)"
roda limpa-sem-home janela-g16.sh "-e 's#/home/[^/ ]+#/<home>#g' " '' "$J" "FALHA limpa"
roda limpa-sem-uuid janela-g16.sh "-e 's/GPU-[0-9a-fA-F-]{8,}/GPU-<uuid>/g' " '' "$J" "FALHA limpa"
roda teto-sem-maximo janela-g16.sh '&& [ "$TETO" -le "$TETO_MAX" ]' '' "$J" "FALHA teto"
roda estagio-invalido-aceito janela-g16.sh 'case $p in isolados|gdn|cauda|token) ;; *)' 'case $p in isolados|gdn|cauda|token|zz) ;; *)' "$J" "FALHA estagio"
roda ordem-dos-estagios janela-g16.sh 'ESTAGIOS=${G16_ESTAGIOS:-isolados gdn cauda token}' 'ESTAGIOS=${G16_ESTAGIOS:-gdn isolados cauda token}' "$J" "FALHA janela falsa: ordem dos estagios"
roda marcador-nao-confere janela-g16.sh '= "$(cat "$SAIDA/.preflight-ok")" ] || recusa' '!= "" ] || recusa' "$J" "FALHA janela marcador binario"
roda log-preexistente-nao-recusa janela-g16.sh '  [ ! -e "$LOG" ] || { echo "RECUSADO: o log ja existe' '  true || { echo "RECUSADO: o log ja existe' "$J" "FALHA janela pre-existente"
roda congelado-nao-confere janela-g16.sh '>> "$LOG" 2>&1 || recusa "CONGELADO.sha256 nao confere' '>> "$LOG" 2>&1 || true "CONGELADO.sha256 nao confere' "$J" "FALHA janela congelado"
roda i6-nao-invalida janela-g16.sh '[ "$v" != VALIDO ] || v="SEM PROVA"; fi' 'true; fi' "$J" "FALHA janela falsa d"
roda tabelas-nao-conferidas janela-g16.sh 'if [ "$v" = VALIDO ] && ! tabelas_micro "$pref"; then' 'if false; then' "$J" "FALHA janela falsa s"
roda estagio-falho-nao-rc3 janela-g16.sh '  [ "$v" = VALIDO ] || RC=3' '  true' "$J" "FALHA janela falsa c"
roda lanca-micro-herda-gemv janela-g16.sh 'env -u LASTRO_GEMV -u LASTRO_GEMV_EXPERT' 'env -u LASTRO_GEMV_EXPERT' "$J" "FALHA roteiro: nao remove LASTRO_GEMV"
roda lanca-micro-herda-lanc janela-g16.sh '-u LASTRO_CACHE_FIOS -u LASTRO_LANC \' '-u LASTRO_CACHE_FIOS \' "$J" "FALHA roteiro: nao remove LASTRO_LANC"
roda lanca-micro-herda-saida-g15 janela-g16.sh '-u LASTRO_G15_SAIDA ' '' "$J" "FALHA lanca_micro:"
roda lanca-micro-sem-gate janela-g16.sh 'LASTRO_GPU_TESTES=1 GROOT_GGUF' 'GROOT_GGUF' "$J" "FALHA lanca_micro:"
roda lanca-micro-sem-exact janela-g16.sh '"gpu_g16_$3" --exact --ignored' '"gpu_g16_$3" --ignored' "$J" "FALHA lanca_micro:"
roda lanca-micro-prefixo-errado janela-g16.sh 'LASTRO_G16_MICRO_SAIDA="$4"' 'LASTRO_G16_SAIDA="$4"' "$J" "FALHA lanca_micro:"
roda lanca-micro-fixa-chave janela-g16.sh 'CUDA_VISIBLE_DEVICES="$UUID" LASTRO_GPU_TESTES=1' 'CUDA_VISIBLE_DEVICES="$UUID" LASTRO_RASCUNHO=fixo LASTRO_GPU_TESTES=1' "$J" "FALHA roteiro: atribui chave do motor"
roda nao-mata-descendente janela-g16.sh 'if ! mata_lista $LASTRO_ARVORE; then' 'if false; then' "$J" "FALHA descendente que sobra"
# --- compila-g16.sh ---
roda compila-contagem-errada compila-g16.sh 'exige "testes puros do microbench_g16" 14 10 ""' 'exige "testes puros do microbench_g16" 13 10 ""' "$J" "FALHA compila-g16: etapas"
roda compila-sem-puros compila-g16.sh 'exige "testes puros do microbench_g16" 14 10 "" --test microbench_g16' 'true' "$J" "FALHA compila-g16: etapas"
roda compila-sem-cubin compila-g16.sh 'exige "os kernels do microbench ate o cubin sm_120" 1 1 "cubin ok: 4 " --test microbench_g16 "$TESTE_CUBIN" -- --exact --nocapture' 'true' "$J" "FALHA compila-g16: etapas"
roda compila-cubin-linha-errada compila-g16.sh '"cubin ok: 4 " --test microbench_g16' '"cubin ok: 3 " --test microbench_g16' "$J" "FALHA compila-g16: etapas"
roda compila-filtro-inexistente compila-g16.sh 'TESTE_CUBIN=kernels_do_microbench_compilam_ate_o_ir_e_ate_o_cubin' 'TESTE_CUBIN=outro_teste' "$J" "FALHA compila-g16: TESTE_CUBIN"
roda compila-sem-exact compila-g16.sh '"$TESTE_CUBIN" -- --exact --nocapture' '"$TESTE_CUBIN" -- --nocapture' "$J" "FALHA compila-g16: etapas"
roda compila-sem-tileiras compila-g16.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-g16 sem LASTRO"
roda compila-sem-checar-contagem compila-g16.sh 'printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && ' '' "$J" "FALHA exige:"
roda compila-sem-linha-extra compila-g16.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" "FALHA exige:"
roda compila-aceita-zero-testes compila-g16.sh '"^test result: ok\. $np passed; 0 failed"' '"^test result: ok\. "' "$J" "FALHA exige: zero passando"
# --- transporte derivado do CONGELADO ---
roda lanca-lista-sem-um-caminho lanca-g16.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g16.sh)' "$J" "FALHA pacote do lanca-g16 nao cobre"
roda lanca-lista-sem-as-fontes lanca-g16.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-g16 nao cobre"
roda lanca-lista-sem-o-teste lanca-g16.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v microbench_g16.rs)' "$J" "FALHA pacote do lanca-g16 nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-g16.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-g16 nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-g16.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-g16 nao cobre"
roda lanca-leva-arquivo-fora-do-manifesto lanca-g16.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; echo qual-runs/G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh; })' "mkdir -p ../G4E-FECHAMENTO-GPU-20261115 && echo x > ../G4E-FECHAMENTO-GPU-20261115/janela-g4e.sh && $J" "FALHA pacote do lanca-g16 leva fora"
roda lanca-extrai-sem-substituir lanca-g16.sh 'tar -C \$HOME/$G16_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$G16_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
roda lanca-teto-do-envelope lanca-g16.sh '--dry-run --teto 1500' '--dry-run --teto 780' "$J" "FALHA lanca dry-run"
FILTRO='a1_sim_token_barreira' roda manifesto-sem-fixture-a1 janela-g16.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='a2_sim_passo_barreira' roda manifesto-sem-fixture-a2 janela-g16.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
FILTRO='roda-cmp-lastro' roda manifesto-sem-roteiro-cmp janela-g16.sh '#!/usr/bin/env bash' '#!/usr/bin/env bash' "$J" "FALHA dependencias"
roda lanca-caminho-absoluto lanca-g16.sh 'case "${!v}" in /*|*..*|*" "*|*"'"'"'"*)' 'case "${!v}" in *..*|*" "*|*"'"'"'"*)' "$J" "FALHA lanca caminho"
# --- harness Rust: guardas de texto ---
roda rust-fixa-chave ../../rust/moe-rt/tests/microbench_g16.rs 'fn confere_ambiente() {' 'fn confere_ambiente() {
    moe_rt::gemv_despacho::define_chave(moe_rt::gemv_despacho::Chave::V2a);' "$J" "FALHA microbench_g16.rs: fixa ou altera chave"
roda rust-sem-recusa-do-lanc ../../rust/moe-rt/tests/microbench_g16.rs '"LASTRO_CACHE_FIOS", "LASTRO_LANC"]' '"LASTRO_CACHE_FIOS"]' "$J" "FALHA microbench_g16.rs: sem recusa de LASTRO_LANC"
roda rust-sem-recusa-do-gemv-expert ../../rust/moe-rt/tests/microbench_g16.rs '"LASTRO_GEMV", "LASTRO_GEMV_EXPERT",' '"LASTRO_GEMV",' "$J" "FALHA microbench_g16.rs: sem recusa de LASTRO_GEMV_EXPERT"
roda rust-grafo-silencioso ../../rust/moe-rt/tests/microbench_g16.rs 'out.resumo("grafo", "disponivel", 0);' 'out.resumo("grafo", "disponivel", 2);' "$J" "FALHA microbench_g16.rs: sem GRAFO-INDISPONIVEL"
roda rust-saida-sobrescreve ../../rust/moe-rt/tests/microbench_g16.rs '.create_new(true)' '.create(true)' "$J" "FALHA microbench_g16.rs: sem GRAFO-INDISPONIVEL"
roda rust-sem-catch-unwind ../../rust/moe-rt/tests/microbench_g16.rs 'std::panic::catch_unwind(' 'std::panic::catch_unwindX(' "$J" "FALHA microbench_g16.rs: modos de lancamento"
roda rust-sem-ignore ../../rust/moe-rt/tests/microbench_g16.rs '#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_g16_token' '
fn gpu_g16_token' "$J" "FALHA microbench_g16.rs: ignore/gate"
roda rust-teste-a-menos ../../rust/moe-rt/tests/microbench_g16.rs '#[test]
fn formato_da_linha_tsv' 'fn formato_da_linha_tsv' "$J" "FALHA microbench_g16.rs: 13 testes"
roda rust-replay-eq-sem-falha-g ../../rust/moe-rt/tests/microbench_g16.rs 'falha_g = Some(format!("replay: {e}").replace(['"'"'\n'"'"', '"'"'\t'"'"'], " "));
                    modos.retain' 'falha_g = None;
                    modos.retain' "$J" "FALHA microbench_g16.rs: tratamento de falha de G"
roda rust-ordem-sem-modos-todos ../../rust/moe-rt/tests/microbench_g16.rs 'ordem_modos(rodada, &modos_todos)' 'ordem_modos(rodada, &modos)' "$J" "FALHA microbench_g16.rs: tratamento de falha de G"
# --- harness Rust: semantica dos testes puros (compila no Debian) ---
roda rust-kern-s3 ../../rust/moe-rt/tests/microbench_g16.rs 'pub const KERN_S3: usize = 11;' 'pub const KERN_S3: usize = 12;' "$RS" "constantes_do_groot_e_contagens_do_token ... FAILED"
roda rust-cop-gdn ../../rust/moe-rt/tests/microbench_g16.rs 'pub const COP_S1_GDN: usize = 5;' 'pub const COP_S1_GDN: usize = 4;' "$RS" "constantes_do_groot_e_contagens_do_token ... FAILED"
roda rust-atencao-camada ../../rust/moe-rt/tests/microbench_g16.rs '    i % 4 == 3
}' '    i % 4 == 2
}' "$RS" "constantes_do_groot_e_contagens_do_token ... FAILED"
roda rust-ordem-sem-rotacao ../../rust/moe-rt/tests/microbench_g16.rs 'modos[(i + rodada) % n]' 'modos[i]' "$RS" "ordem_dos_modos_e_entrelacada ... FAILED"
roda rust-dispersao-populacional ../../rust/moe-rt/tests/microbench_g16.rs '/ (n as f64 - 1.0)).sqrt() / m' '/ (n as f64)).sqrt() / m' "$RS" "comparador_bit_a_bit_e_estatisticas ... FAILED"
roda rust-comparador-sem-bits ../../rust/moe-rt/tests/microbench_g16.rs 'a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())' 'a.iter().zip(b).position(|(x, y)| x != y)' "$RS" "comparador_bit_a_bit_e_estatisticas ... FAILED"
roda rust-mediana-par ../../rust/moe-rt/tests/microbench_g16.rs '(s[n / 2 - 1] + s[n / 2]) / 2.0' 's[n / 2]' "$RS" "comparador_bit_a_bit_e_estatisticas ... FAILED"
roda rust-fator-l2 ../../rust/moe-rt/tests/microbench_g16.rs 'pub const FATOR_L2: usize = 4;' 'pub const FATOR_L2: usize = 2;' "$RS" "planos_de_conjuntos_e_de_slots ... FAILED"
roda rust-us-sem-dividir ../../rust/moe-rt/tests/microbench_g16.rs 'let us = tempo_ms * 1e3 / n_unid as f64;' 'let us = tempo_ms * 1e3;' "$RS" "formato_da_linha_tsv ... FAILED"
roda rust-bytes-experts ../../rust/moe-rt/tests/microbench_g16.rs 'Cena::Experts => N_EXPERTS_GRADE * 3 * q8(F_EXP, E),' 'Cena::Experts => N_EXPERTS_GRADE * 2 * q8(F_EXP, E),' "$RS" "bytes_por_unidade_dos_alvos ... FAILED"
# --- analisador: constantes, tabelas, regra de decisao ---
roda analisador-g-min analisa-g16.py 'G_MIN = 1.91 ' 'G_MIN = 1.95 ' "$A" "FALHA: constantes do criterio"
roda analisador-g-fracasso analisa-g16.py 'G_FRACASSO = 0.95' 'G_FRACASSO = 0.9' "$A" "FALHA: constantes do criterio"
roda analisador-margem analisa-g16.py 'MARGEM = 1.5
' 'MARGEM = 1.6
' "$A" "FALHA: constantes do criterio"
roda analisador-disp analisa-g16.py 'DISP = 0.05
' 'DISP = 0.06
' "$A" "FALHA: constantes do criterio"
roda analisador-h2-marginal analisa-g16.py 'H2_MARGINAL_MIN = 0.44' 'H2_MARGINAL_MIN = 0.40' "$A" "FALHA: constantes do criterio"
roda analisador-realizavel analisa-g16.py 'REALIZAVEL = 0.5
' 'REALIZAVEL = 0.6
' "$A" "FALHA: constantes do criterio"
roda analisador-reps analisa-g16.py 'REPS = 9
' 'REPS = 8
' "$A" "FALHA: constantes do criterio"
roda analisador-descarte analisa-g16.py 'DESCARTE = 1
' 'DESCARTE = 2
' "$A" "FALHA: constantes do criterio"
roda analisador-sms analisa-g16.py 'SMS = 170' 'SMS = 128' "$A" "FALHA: constantes do criterio"
roda analisador-passo-ref analisa-g16.py 'PASSO_REF_MS = 14.69' 'PASSO_REF_MS = 14.5' "$A" "FALHA: constantes do criterio"
roda analisador-camadas-gdn analisa-g16.py 'CAMADAS, CAMADAS_GDN, CAMADAS_ATN = 40, 30, 10' 'CAMADAS, CAMADAS_GDN, CAMADAS_ATN = 40, 31, 10' "$A" "FALHA: camadas e contagens do token"
roda analisador-cop-tab analisa-g16.py 'KERN_A1, COP_A1, COP_TAB = 11, 5, 2, 11, 12, 6, 1' 'KERN_A1, COP_A1, COP_TAB = 11, 5, 2, 11, 12, 6, 2' "$A" "FALHA: camadas e contagens do token"
roda analisador-kern-alfabeta analisa-g16.py 'KERN = {"alfabeta": 2,' 'KERN = {"alfabeta": 3,' "$A" "FALHA: tabela de kernels por cenario"
roda analisador-cop-experts analisa-g16.py '"experts": COP_TAB,' '"experts": 0,' "$A" "FALHA: tabela de copias por cenario"
roda analisador-n-unid-gdn analisa-g16.py '"gdn": 30, "cauda": 40, "token": 16}' '"gdn": 31, "cauda": 40, "token": 16}' "$A" "FALHA: tabela de unidades por cenario"
roda analisador-g-cont-replays analisa-g16.py '3 * CAMADAS_GDN + 2 * CAMADAS_ATN)}' '3 * CAMADAS_GDN + CAMADAS_ATN)}' "$A" "FALHA: contadores do modo G"
roda analisador-nos-s2 analisa-g16.py '"token": (KERN_S1_GDN, COP_S1_GDN, KERN_S2, KERN_S3)}' '"token": (KERN_S1_GDN, COP_S1_GDN, 3, KERN_S3)}' "$A" "FALHA: contadores do modo G"
roda analisador-g-cont-cauda analisa-g16.py '"cauda": (0, COP_TAB, 1)' '"cauda": (0, 0, 1)' "$A" "FALHA: contadores de gdn e cauda no modo G"
roda analisador-segs analisa-g16.py 'SEGS = {"gdn": 1, "cauda": 1, "token": 3}' 'SEGS = {"gdn": 1, "cauda": 1, "token": 2}' "$A" "FALHA: contadores de gdn e cauda no modo G"
roda analisador-sucesso-estrito analisa-g16.py 'if g >= G_MIN - EPS:' 'if g > G_MIN:' "$A" "FALHA: ganho exato de 1,91 ms e SUCESSO"
roda analisador-fracasso-inclusivo analisa-g16.py 'if g < G_FRACASSO - EPS:' 'if g <= G_FRACASSO:' "$A" "FALHA: 0,95 e MARGINAL"
roda analisador-disp-inclusiva analisa-g16.py 'disp > DISP + EPS' 'disp >= DISP' "$A" "FALHA: dispersao de 5% exata passa"
roda analisador-disp-so-a analisa-g16.py 'd1 = max(tok["b"][1], tok["a"][1])' 'd1 = tok["a"][1]' "$A" "FALHA: dispersao de B 5,01% = SEM PROVA"
roda analisador-disp-so-b analisa-g16.py 'd1 = max(tok["b"][1], tok["a"][1])' 'd1 = tok["b"][1]' "$A" "FALHA: dispersao de A 5,01% = SEM PROVA"
roda analisador-disp-g-ignorada analisa-g16.py 'd2 = max(tok["b"][1], tok["a"][1], tok["g"][1])' 'd2 = max(tok["b"][1], tok["a"][1])' "$A" "FALHA: dispersao so do G"
roda analisador-ganho-h1-invertido analisa-g16.py 'g1 = tb - ta' 'g1 = ta - tb' "$A" "FALHA: H2 vence na margem exata de 1,5x"
roda analisador-ganho-h2-sobre-a analisa-g16.py 'g2 = tb - tg' 'g2 = ta - tg' "$A" "FALHA: H2 vence na margem exata de 1,5x"
roda analisador-margem-sobre-b analisa-g16.py 'marg = ta - tg' 'marg = tb - tg' "$A" "FALHA: limiar G_MIN inclusivo e H2 sem margem"
roda analisador-margem-h2-inclusiva analisa-g16.py 'elif not (marg > H2_MARGINAL_MIN + EPS):' 'elif not (marg >= H2_MARGINAL_MIN):' "$A" "FALHA: margem 0,44 nao basta (estrito)"
roda analisador-h1-igual-ignorado analisa-g16.py '    if not igual["a"]:
        f["H1"]' '    if False:
        f["H1"]' "$A" "FALHA: saida de A diferente: REPROVA e sem decisao"
roda analisador-h2-igual-ignorado analisa-g16.py '        if not igual.get("g"):' '        if False:' "$A" "FALHA: saida de G diferente: H2 REPROVA"
roda analisador-h2-sem-grafo-quebra analisa-g16.py '    if not grafo_ok or "g" not in tok:' '    if False:' "$A" "KeyError"
roda analisador-h1-reprova-segue analisa-g16.py 'if f["H1"][0] in ("SEM PROVA", "REPROVA"):' 'if f["H1"][0] in ("SEM PROVA",):' "$A" "FALHA: saida de A diferente: REPROVA e sem decisao"
roda analisador-h4-sem-relato analisa-g16.py '(G_MIN, h4)' '(G_MIN, 0.0)' "$A" "FALHA: nenhuma contende: H4 (2,28)"
roda analisador-replay-pre-exige-g analisa-g16.py 'if usa_g and not falha_replay and "g" not in igual:' 'if usa_g and "g" not in igual:' "$A" "FALHA: falha de replay antes das repeticoes"
roda analisador-modo-fora-do-conjunto analisa-g16.py '            if x["modo"] not in (("b", "a", "g") if x["cenario"] in GRAFO_CENAS else ("b", "a")):' '            if False:' "$A" "t-modo-x: esperado SEM PROVA"
roda analisador-modo-g-em-isolados analisa-g16.py '(("b", "a", "g") if x["cenario"] in GRAFO_CENAS else ("b", "a"))' '("b", "a", "g")' "$A" "t-modo-g-em-isolados: esperado SEM PROVA"
roda analisador-marginal-contende analisa-g16.py 'if v[0] == "SUCESSO"}' 'if v[0] in ("SUCESSO", "MARGINAL")}' "$A" "FALHA: frente MARGINAL nao contende"
roda analisador-lider-menor analisa-g16.py 'lider = max(sorted(cont), key=lambda k: cont[k])' 'lider = min(sorted(cont), key=lambda k: cont[k])' "$A" "FALHA: H2 vence na margem exata de 1,5x"
roda analisador-margem-estrita analisa-g16.py 'cont[lider] >= MARGEM * cont[k] - EPS' 'cont[lider] > MARGEM * cont[k]' "$A" "FALHA: H2 vence na margem exata de 1,5x"
roda analisador-margem-contra-si analisa-g16.py 'all(lider == k or cont[lider]' 'all(cont[lider]' "$A" "FALHA: H2 vence na margem exata de 1,5x"
roda analisador-h4-contagens analisa-g16.py 'CAMADAS_GDN * iso["gdn_proj"]' 'CAMADAS * iso["gdn_proj"]' "$A" "FALHA: nenhuma contende: H4 (2,28)"
roda analisador-mediana-par analisa-g16.py 'else (s[n // 2 - 1] + s[n // 2]) / 2.0' 'else s[n // 2]' "$A" "FALHA: mediana"
roda analisador-dispersao-populacional analisa-g16.py '/ (n - 1))' '/ n)' "$A" "FALHA: dispersao amostral sobre a media"
# --- analisador: validade, resumo, tsv ---
roda analisador-validade-sem-conjunto-exato analisa-g16.py '    if ordem != CHAVES_VALIDADE:' '    if False:' "$A" "KeyError"
roda analisador-validade-estado analisa-g16.py '    if kv["estado"] != "VALIDA":' '    if False:' "$A" "v-estado"
roda analisador-validade-rc analisa-g16.py '    if kv["rc"] != "0":' '    if False:' "$A" "v-rc"
roda analisador-validade-chaves-ambiente analisa-g16.py '    if kv["chaves_ambiente"] != "limpo":' '    if False:' "$A" "v-chaves"
roda analisador-validade-veredito analisa-g16.py '        if kv["veredito_" + e] != "VALIDO":' '        if False:' "$A" "v-veredito"
roda analisador-validade-hash-tabela analisa-g16.py 'if kv["%s_%s_sha256" % (est, t)] != sha_arquivo(c):' 'if False:' "$A" "FALHA: tabela alterada depois da validade"
roda analisador-validade-hash-formato analisa-g16.py 'if not re.fullmatch(r"[0-9a-f]{64}"' 'if not re.fullmatch(r".*"' "$A" "FALHA: hash invalido"
roda analisador-validade-cabecalho analisa-g16.py ' or linhas[0] != "G16-VALIDADE v1"' '' "$A" "FALHA: cabecalho da validade"
roda analisador-validade-duplicada analisa-g16.py '        if k in kv:' '        if False:' "$A" "FALHA: chave repetida na validade"
roda analisador-placa analisa-g16.py '    if "RTX 5090" not in nome:' '    if False:' "$A" "r-placa"
roda analisador-sms-ignorado analisa-g16.py '    if inteiro(r, "_placa", "sms") != SMS:' '    if False:' "$A" "r-sms"
roda analisador-reps-ignorado analisa-g16.py '    if inteiro(r, "_placa", "reps") != REPS or inteiro(r, "_placa", "descarte") != DESCARTE:' '    if False:' "$A" "r-reps"
roda analisador-descarte-ignorado analisa-g16.py ' or inteiro(r, "_placa", "descarte") != DESCARTE:' ':' "$A" "r-descarte"
roda analisador-estagio-do-resumo analisa-g16.py '    if r.get(("_placa", "estagio")) != est:' '    if False:' "$A" "r-estagio"
roda analisador-estagio-concluido analisa-g16.py '    if inteiro(r, "_geral", "estagio_concluido") != 1:' '    if False:' "$A" "r-concluido"
roda analisador-conjuntos analisa-g16.py '    if not 8 <= n_conj <= 16:' '    if False:' "$A" "r-conj"
roda analisador-nos-ignorados analisa-g16.py 'if inteiro(r, "grafo", k) != NOS[est][i]:' 'if False:' "$A" "g-nos"
roda analisador-capturados-ignorados analisa-g16.py 'if inteiro(r, "grafo", "grafos_capturados") != SEGS[est] * n_conj:' 'if False:' "$A" "g-capturados"
roda analisador-grafo-disp-ignorado analisa-g16.py '        if disp not in (0, 1):' '        if False:' "$A" "g-disp"
roda analisador-grafo-sem-motivo analisa-g16.py '        elif not r.get(("grafo", "motivo")):' '        elif False:' "$A" "g-sem-motivo"
roda analisador-grafo-em-isolados analisa-g16.py '    elif ("grafo", "disponivel") in r:' '    elif False:' "$A" "g-no-isolados"
roda analisador-n-unid-ignorado analisa-g16.py '        if inteiro(r, cena, "n_unid") != n:' '        if False:' "$A" "r-nunid"
roda analisador-kern-esperado-ignorado analisa-g16.py '        if inteiro(r, cena, "kernels_por_unid_esperado") != KERN[cena] or inteiro(r, cena, "copias_por_unid_esperado") != COP[cena]:' '        if False:' "$A" "r-kern-esperado"
roda analisador-cop-esperado-ignorado analisa-g16.py ' or inteiro(r, cena, "copias_por_unid_esperado") != COP[cena]:' ':' "$A" "r-cop-esperado"
roda analisador-kernels-diretos analisa-g16.py '            if real(r, cena, "kernels_diretos_por_unid_" + m) != ek:' '            if False:' "$A" "c-kernels-b"
roda analisador-copias-diretas analisa-g16.py '            if real(r, cena, "copias_diretas_por_unid_" + m) != ec:' '            if False:' "$A" "c-copias-b"
roda analisador-replays analisa-g16.py '                if real(r, cena, "replays_por_unid_g") != er:' '                if False:' "$A" "c-replays"
roda analisador-contadores-g-do-b analisa-g16.py '                ek, ec, er = G_CONT[cena]' '                ek, ec, er = KERN[cena], COP[cena], G_CONT[cena][2]' "$A" "FALHA: fixture base"
roda analisador-observacao analisa-g16.py '        if inteiro(r, cena, "observacao_floats") < 1:' '        if False:' "$A" "r-observacao"
roda analisador-igual-incoerente analisa-g16.py 'if v not in (0, 1) or (v == 1) != (p == 0):' 'if v not in (0, 1):' "$A" "e-incoerente"
roda analisador-sem-igual-a analisa-g16.py '        if "a" not in igual:' '        if False:' "$A" "KeyError"
roda analisador-sem-igual-g analisa-g16.py '        if usa_g and not falha_replay and "g" not in igual:' '        if False:' "$A" "e-sem-igual-g"
roda analisador-isolado-diferente analisa-g16.py '        if est == "isolados" and not igual["a"]:' '        if False:' "$A" "e-iso"
roda analisador-reps-do-tsv analisa-g16.py '            if [x["rep"] for x in ls] != list(range(REPS + DESCARTE)):' '            if False:' "$A" "t-reps-faltando"
roda analisador-descartado analisa-g16.py '                if x["desc"] != (1 if x["rep"] < DESCARTE else 0):' '                if False:' "$A" "t-descartado"
roda analisador-n-do-tsv analisa-g16.py '                if x["n"] != n:' '                if False:' "$A" "t-n"
roda analisador-tempo-positivo analisa-g16.py '                if not positivo(x["tempo"]) or not positivo(x["us"]):' '                if False:' "$A" "t-tempo-nan"
roda analisador-positivo-aceita-zero analisa-g16.py 'return x is not None and math.isfinite(x) and x > 0' 'return x is not None and math.isfinite(x) and x >= 0' "$A" "t-tempo-zero"
roda analisador-us-do-tempo analisa-g16.py '                if not perto(x["us"], x["tempo"] * 1000.0 / n):' '                if False:' "$A" "t-us"
roda analisador-ordem-entrelacada analisa-g16.py '                if modos_ordem[(x["ordem"] + x["rep"]) % no] != m:' '                if False:' "$A" "t-ordem"
roda analisador-evento-b analisa-g16.py '                    if x["ev"] != "NA":' '                    if False:' "$A" "t-evento-b"
roda analisador-evento-a analisa-g16.py '                elif not positivo(num(x["ev"])):' '                elif False:' "$A" "t-evento-a"
roda analisador-reps-medidas analisa-g16.py '            if inteiro(r, cena, m + "_reps_medidas") != REPS:' '            if False:' "$A" "t-reps-medidas"
roda analisador-mediana-do-resumo analisa-g16.py '            if not perto(real(r, cena, m + "_us_unid_mediana"), med):' '            if False:' "$A" "t-mediana"
roda analisador-dispersao-do-resumo analisa-g16.py '            if abs(real(r, cena, m + "_dispersao") - dis) > 2e-4:' '            if False:' "$A" "t-dispersao"
roda analisador-minimo analisa-g16.py 'if not perto(real(r, cena, m + "_us_unid_min"), min(us)) or' 'if False or' "$A" "t-minimo"
roda analisador-maximo analisa-g16.py ' or not perto(real(r, cena, m + "_us_unid_max"), max(us)):' ':' "$A" "t-maximo"
roda analisador-g-sem-grafo analisa-g16.py '        if por_modo["g"] and "g" not in modos:' '        if False:' "$A" "t-g-sem-grafo"
roda analisador-cenario-alheio analisa-g16.py '            if x["cenario"] not in CENAS[est]:' '            if False:' "$A" "t-cenario-alheio"
roda analisador-tsv-colunas analisa-g16.py '        if len(c) != 9:' '        if False:' "$A" "t-colunas"
roda analisador-replay-nao-derruba-grafo analisa-g16.py '            dados["grafo"] = False' '            pass' "$A" "FALHA: falha de replay = grafo-indisponivel explicito"
roda analisador-grafo-any analisa-g16.py 'grafo_ok = all(dados[e]["grafo"] for e in ("gdn", "cauda", "token"))' 'grafo_ok = any(dados[e]["grafo"] for e in ("gdn", "cauda", "token"))' "$A" "FALHA: grafo indisponivel em UM estagio"
roda analisador-igual-gdn-ignorado analisa-g16.py '        if not c["igual"]["a"]:
            igual["a"] = False' '        if False:
            igual["a"] = False' "$A" "A diferente: sem decisao"
roda analisador-igual-g-gdn-ignorado analisa-g16.py '        if grafo_ok and not c["igual"].get("g"):' '        if False:' "$A" "FALHA: gdn G diferente: H2 REPROVA"
roda analisador-rc-sem-prova analisa-g16.py 'return 3 if ver == "SEM PROVA" else 0' 'return 0' "$A" "FALHA: decisao SEM PROVA = rc 3"
roda analisador-excecao-vira-decisao analisa-g16.py '        print("SEM PROVA: %s" % e)
        return 3' '        print("SEM PROVA: %s" % e)
        return 0' "$A" "FALHA: pasta inexistente = SEM PROVA"
roda analisador-excecao-inesperada analisa-g16.py '        print("SEM PROVA: erro inesperado na analise (%s: %s)" % (type(e).__name__, e))
        return 3' '        print("SEM PROVA: erro inesperado na analise (%s: %s)" % (type(e).__name__, e))
        return 0' "$A" "FALHA: excecao inesperada = SEM PROVA"
}

J_CTRL=1
lista_controle() {
  case "$G16_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g16.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g16.py 'G_MIN = 1.91 ' 'G_MIN = 1.95 ' "$A" "FALHA: constantes do criterio" ;;
    *) echo "G16_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G16_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g16-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g16: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
  exit 1
fi
if [ -n "${G16_MUT_SO_CONFERE:-}" ]; then rm -f "$PLANO_LISTA"; echo "mutantes-g16: $NPLAN alvo(s) de substituicao conferido(s) (nada foi executado)"; exit 0; fi   # gancho de teste: so a verificacao previa
mkdir "$M" || exit 2
mkdir "$M/res" || exit 2
mkdir "$M/tmp" || exit 2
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
echo "mutantes-g16: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && find mut-g16 -delete
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g16: OK (todos detectados)"; else echo "mutantes-g16: $NF nao detectado(s) ou sem resultado"; exit 1; fi
