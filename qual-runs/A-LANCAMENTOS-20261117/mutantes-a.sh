#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-a.sh, lanca-a.sh, analisa-a.py ou compila-a.sh tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-a (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-a so e testado com o manifesto coerente).
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-a"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${A_MUT_JOBS:-8}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): A_MUT_SO_CONTROLE=texto|preparo|morte|duplicado roda so um mutante de controle (duplicado = o mesmo nome duas vezes)
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (A_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   duplicado = nome repetido no plano: recusado na conferencia, antes de criar workers ("nome repetido no plano", rc 1)
#   morte   = o worker morre antes de publicar o resultado (A_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${A_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${A_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && eval "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
  if [ "$FASE" = confere ]; then
    if grep -qxF -- "$1" "$PLANO_LISTA"; then echo "FALHA mutante $1 (nome repetido no plano: o nome identifica a pasta e o resultado do worker)"; ERROS_ALVO=$((ERROS_ALVO+1)); return 0; fi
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
J="A_SEM_COMPILACAO=1 ./test-janela-a.sh"
JC=./test-janela-a.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-a.py autoteste"
lista() {
roda estado-sempre-invalida janela-a.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade a"
roda reprova-vira-sem-prova janela-a.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA janela falsa b"
roda i6-sempre-verdadeiro janela-a.sh "i6_lastro() { grep -q 'rascunho_integra' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA janela falsa c"
roda tabelas-ok-sempre janela-a.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA"
roda estado-sempre-valida janela-a.sh 'local est=INVALIDA;' 'local est=VALIDA; true ||' "$J" "FALHA validade b"
roda rust-volta-a-precisao-fixa ../../rust/moe-rt/tests/rascunho_integra.rs '"lim_cruzado_abs", format!("{:e}", lc.abs)' '"lim_cruzado_abs", format!("{:.6e}", lc.abs)' "$J" "FALHA rascunho_integra.rs"
roda rust-gap-com-precisao-fixa ../../rust/moe-rt/tests/rascunho_integra.rs 'format!("{g:e}")' 'format!("{g:.6e}")' "$J" "FALHA rascunho_integra.rs"
roda analisador-formato-6-casas analisa-a.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if v is None or abs(v - ref) > 1e-6 * ref + 1e-15:' "$A" "AssertionError"
roda analisador-desvio-so-por-margem analisa-a.py 'gap is not None and gap <= 2 * CRUZ_ABS' 'True' "$A" "AssertionError"
roda analisador-sufixo-comparado analisa-a.py 'div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)' 'div = next((k for k, (a, b) in reversed(list(enumerate(zip(ids, ref_ids)))) if a != b), None)' "$A" "AssertionError"
roda analisador-ref-so-pela-bandeira analisa-a.py '        if len(set(refs)) != 1:' '        if False:' "$A" "AssertionError"
roda compila-sem-despacho compila-a.sh 'exige "testes do despacho" 7 7 "" --lib gemv_despacho' 'true' "$J" "FALHA compila-a: etapas"
roda compila-sem-checar-contagem compila-a.sh '{ [ "$rc" = 0 ] && printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && printf '"'"'%s\n'"'"' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; }' '{ [ "$rc" = 0 ]; }' "$J" "FALHA exige:"
roda compila-sem-linha-cubin compila-a.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" "FALHA exige:"
roda compila-sem-tileiras compila-a.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-a sem LASTRO"
roda janela-sem-unset-expert janela-a.sh '-u LASTRO_GEMV_EXPERT ' '' "$J" "FALHA"
roda janela-sem-dump-a janela-a.sh 'sha256sum -c --quiet "$DUMP_SHA"' 'true' "$J" "FALHA"
roda analisador-sem-corretude analisa-a.py 'if not ok:' 'if False:' "$A" "AssertionError"
roda analisador-cruzado-frouxo analisa-a.py 'l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS' 'False' "$A" "AssertionError"
roda analisador-empate-em-passo-forcado analisa-a.py 'div >= FORCADOS and ' '' "$A" "AssertionError"
roda analisador-sem-dispersao analisa-a.py 'if abs(ms[0] - ms[1]) / media > DISP:' 'if False:' "$A" "AssertionError"
roda analisador-sem-ref-reprodutivel analisa-a.py 'if geral.get("ref_ids_iguais") != "true":' 'if False:' "$A" "AssertionError"
roda analisador-sem-vram analisa-a.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" "AssertionError"
roda analisador-sem-limites-congelados analisa-a.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if False:' "$A" "AssertionError"
roda analisador-sem-rc analisa-a.py 'v["rc"] != "0" or ' '' "$A" "AssertionError"
roda analisador-sem-veredito analisa-a.py ' or v["veredito"] != "VALIDO"' '' "$A" "AssertionError"
roda analisador-sem-hash analisa-a.py 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' 'if False:' "$A" "AssertionError"
roda analisador-reprova-vira-sem-prova analisa-a.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" "AssertionError"
roda analisador-mediana-nao-conferida analisa-a.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if False:' "$A" "AssertionError"
roda lanca-lista-sem-um-caminho lanca-a.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-a.sh)' "$J" "FALHA pacote do lanca-a nao cobre"
roda lanca-lista-sem-as-fontes lanca-a.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-a nao cobre"
roda lanca-lista-sem-o-teste lanca-a.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rascunho_integra.rs)' "$J" "FALHA pacote do lanca-a nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-a.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-a nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-a.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-a nao cobre"
roda lanca-extrai-sem-substituir lanca-a.sh 'tar -C \$HOME/$A_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$A_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
roda analisador-sem-contador-de-caminho analisa-a.py 'if alvo != esp or outro != 0:' 'if False:' "$A" "AssertionError"
roda analisador-contador-so-no-alvo analisa-a.py 'if alvo != esp or outro != 0:' 'if alvo != esp:' "$A" "AssertionError"
roda analisador-esperado-vem-do-dado analisa-a.py '        if e != esp:' '        if False:' "$A" "AssertionError"
roda analisador-sem-piso-por-prompt analisa-a.py 'if ganho >= X_GANHO and all(v >= X_PISO for v in por_caso.values()):' 'if ganho >= X_GANHO:' "$A" "AssertionError"
roda analisador-sem-guarda-de-prefill analisa-a.py 'if pre_peq < P_MIN or pre_p3 < P_MIN:' 'if False:' "$A" "AssertionError"
roda analisador-prefill-sem-p3 analisa-a.py 'if pre_peq < P_MIN or pre_p3 < P_MIN:' 'if pre_peq < P_MIN:' "$A" "AssertionError"
roda analisador-prefill-sem-pequenos analisa-a.py 'if pre_peq < P_MIN or pre_p3 < P_MIN:' 'if pre_p3 < P_MIN:' "$A" "AssertionError"
roda analisador-cli-sem-oserror analisa-a.py 'except OSError as e:
        print("DECISAO: SEM PROVA (tabela ausente' 'except ValueError as e:
        print("DECISAO: SEM PROVA (tabela ausente' "$A" "Error"
roda analisador-cli-hash-fora-do-try analisa-a.py '    try:
        hs = []
        for suf in (".resumo.tsv", ".passos.tsv"):
            with open(pref + suf, "rb") as f:
                hs.append(hashlib.sha256(f.read()).hexdigest())
    except OSError as e:' '    hs = []
    for suf in (".resumo.tsv", ".passos.tsv"):
        with open(pref + suf, "rb") as f:
            hs.append(hashlib.sha256(f.read()).hexdigest())
    try:
        pass
    except OSError as e:' "$A" "Error"
roda analisador-mediana-ausente-nao-decide analisa-a.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if md is None or rm is None or md <= 0:' "$A" "AssertionError"
roda analisador-linha-sem-validar analisa-a.py '    if not isinstance(r, dict) or list(r.keys()) != list(esperado) or any(not isinstance(v, str) for v in r.values()):' '    if False:' "$A" "Error"
roda analisador-linha-sem-checar-valores-ausentes analisa-a.py ' or any(not isinstance(v, str) for v in r.values())' '' "$A" "Error"
roda analisador-linha-sem-checar-colunas analisa-a.py 'list(r.keys()) != list(esperado) or ' '' "$A" "Error"
roda analisador-leitura-ignora-erro-na-validade analisa-a.py 'return (f"SEM PROVA (tabela ilegivel: {erro_leitura})", []) if erro_leitura else decide(resumo, passos)' 'return decide(resumo, passos)' "$A" "AssertionError"
roda analisador-cli-sem-passar-o-erro analisa-a.py 'relatorio(resumo, passos, val, hs[0], hs[1], erro)' 'relatorio(resumo, passos, val, hs[0], hs[1])' "$A" "AssertionError"
roda analisador-cli-leitura-antes-da-validade analisa-a.py '    except (ValueError, OSError, UnicodeDecodeError, csv.Error) as e:
        erro = str(e) or "tabela ilegivel"' '    except (ValueError, OSError, UnicodeDecodeError, csv.Error) as e:
        print("DECISAO: SEM PROVA (tabela ilegivel:", e, ")")
        return 0' "$A" "AssertionError"
roda compila-filtro-inexistente-grade compila-a.sh 'TESTE_CUBIN_GRADE=kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot' 'TESTE_CUBIN_GRADE=outro_teste' "$J" "FALHA compila-a: TESTE_CUBIN_GRADE"
roda compila-filtro-inexistente-denso compila-a.sh 'TESTE_CUBIN_DENSO=candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas' 'TESTE_CUBIN_DENSO=outro_teste' "$J" "FALHA compila-a: TESTE_CUBIN_DENSO"
roda compila-sem-exact compila-a.sh '"$TESTE_CUBIN_GRADE" -- --exact --nocapture' '"$TESTE_CUBIN_GRADE" -- --nocapture' "$J" "FALHA compila-a: etapas"
roda compila-sem-rascunho-fixo compila-a.sh 'exige "testes do rascunho (chave, contagem, copias)" 7 7 "" --lib rascunho_fixo' 'true' "$J" "FALHA compila-a: etapas"
roda compila-sem-agrupamento compila-a.sh 'exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade' 'true' "$J" "FALHA compila-a: etapas"
roda compila-contagem-errada-integra compila-a.sh 'exige "testes puros do rascunho_integra" 20 17 "" --test rascunho_integra' 'exige "testes puros do rascunho_integra" 20 20 "" --test rascunho_integra' "$J" "FALHA compila-a: etapas"
roda compila-sem-rascunho-gpu compila-a.sh 'exige "testes puros do rascunho_gpu" 6 1 "" --test rascunho_gpu' 'true' "$J" "FALHA compila-a: etapas"
roda compila-sem-binario-unico compila-a.sh '[ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario $alvo-<hash>, achei $n"; exit 3; }' 'true' "$J" "FALHA compila-a"
roda janela-sem-chave-densa janela-a.sh '"$p.resumo.tsv")" = v2a ] || return 1' '"$p.resumo.tsv")" = v2a ] || true' "$J" "FALHA"
roda janela-sem-unset-rascunho janela-a.sh '-u LASTRO_EXPERTS_GRADE -u LASTRO_RASCUNHO -u LASTRO_G6_SAIDA' '-u LASTRO_EXPERTS_GRADE -u LASTRO_G6_SAIDA' "$J" "FALHA"
roda janela-agrupamento-nao-conferido janela-a.sh '= "1:grade" ] || return 1' '= "1:grade" ] || true' "$J" "FALHA"
roda janela-sem-campos-de-ops janela-a.sh 'for k in ops_tokens ops_ref_kernel ops_ref_aloca' 'for k in ops_tokens_x ops_ref_kernel ops_ref_aloca' "$J" "FALHA"
roda janela-unit-altera-veredito janela-a.sh 'if [ "$v" = VALIDO ]; then UNIT_ESTADO=VALIDO; else UNIT_ESTADO=FALHOU; fi' 'if [ "$v" = VALIDO ]; then UNIT_ESTADO=VALIDO; else UNIT_ESTADO=FALHOU; RC=3; fi' "$J" "FALHA janela falsa h"
roda janela-unit-ignorado-passa janela-a.sh " && ! grep -q 'IGNORADO' \"\$1\"" '' "$J" "FALHA"
roda janela-unit-nao-roda janela-a.sh '
estagio_integra
estagio_unit
' '
estagio_integra
' "$J" "FALHA"
roda analisador-x-antigo analisa-a.py 'X_GANHO = 1.08 ' 'X_GANHO = 1.25 ' "$A" "AssertionError"
roda analisador-ganho-frouxo analisa-a.py 'X_GANHO = 1.08 ' 'X_GANHO = 0.1 ' "$A" "AssertionError"
roda analisador-piso-frouxo analisa-a.py 'X_PISO = 1.04 ' 'X_PISO = 0.1 ' "$A" "AssertionError"
roda analisador-ambiciosa-decide analisa-a.py 'if ganho >= X_GANHO and all(v >= X_PISO for v in por_caso.values()):' 'if ganho >= X_AMBICIOSA and all(v >= X_PISO for v in por_caso.values()):' "$A" "AssertionError"
roda analisador-sem-efeito-de-kernels analisa-a.py 'if kr != kf:   # REPROVA' 'if False:   # REPROVA' "$A" "AssertionError"
roda analisador-kernels-depois-do-caminho analisa-a.py '    kr, kf = int(num(geral["ops_ref_kernel"])), int(num(geral["ops_fixo_kernel"]))
    if kr != kf:   # REPROVA vem antes de qualquer SEM PROVA de caminho ou de efeito (CRITERIO §3)
        return f"REPROVA (contagem de operacoes: o numero de kernels por token mudou (ref {kr}, fixo {kf} em {OPS_TOKENS} passos): a unidade promete os mesmos kernels)", linhas
    erro = caminho_ok(pedidos)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
' '    erro = caminho_ok(pedidos)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    kr, kf = int(num(geral["ops_ref_kernel"])), int(num(geral["ops_fixo_kernel"]))
    if kr != kf:
        return f"REPROVA (contagem de operacoes: o numero de kernels por token mudou (ref {kr}, fixo {kf} em {OPS_TOKENS} passos): a unidade promete os mesmos kernels)", linhas
' "$A" "AssertionError"
roda analisador-sem-efeito-de-aloca analisa-a.py 'if fix["aloca"] > ALOCA_MAX_FRAC * ref["aloca"]:' 'if False:' "$A" "AssertionError"
roda analisador-sem-efeito-no-total analisa-a.py 'if tf > TOTAL_MAX_FRAC * tr:' 'if False:' "$A" "AssertionError"
roda analisador-ops-ignoradas analisa-a.py '    ef = ops_efeito(geral)
    if ef:' '    ef = None
    if ef:' "$A" "AssertionError"
roda analisador-sem-caminho-do-rascunho analisa-a.py '        if alvo != esp or outro != 0:' '        if False:' "$A" "AssertionError"
roda analisador-sem-caminho-dos-experts analisa-a.py '        if eg != esp or er != 0:' '        if False:' "$A" "AssertionError"
roda analisador-sem-chaves-fixas analisa-a.py '        if geral.get(k) != v:
            return f"{k} do teste diferente de {v}"' '        pass' "$A" "AssertionError"
roda analisador-sem-ops-tokens analisa-a.py '    if num(geral.get("ops_tokens")) != OPS_TOKENS:' '    if False:' "$A" "AssertionError"
roda analisador-ops-aceita-nan analisa-a.py 'if v is None or v < 0 or v != int(v) or (op == "kernel" and v == 0):' 'if False:' "$A" "Error"
roda analisador-num-aceita-nan analisa-a.py '    return v if v == v and v not in (float("inf"), float("-inf")) else None' '    return v' "$A" "Error"
}

J_CTRL=1
lista_controle() {
  case "$A_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-a.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-a.py 'X_GANHO = 1.08 ' 'X_GANHO = 1.25 ' "$A" "AssertionError" ;;   # alvo existente (constante vigente): o controle tem de chegar ao worker
    duplicado) roda controle-repetido analisa-a.py 'X_PISO = 1.04 ' 'X_PISO = 0.1 ' "$A" "AssertionError"; roda controle-repetido analisa-a.py 'X_PISO = 1.04 ' 'X_PISO = 0.1 ' "$A" "AssertionError" ;;
    *) echo "A_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${A_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-a-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-a: $ERROS_ALVO alvo(s) inexistente(s) ou nome(s) repetido(s) no plano (preparo da copia falhou); nada foi executado"
  exit 1
fi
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
echo "mutantes-a: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && rm -rf mut-a
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-a: OK (todos detectados)"; else echo "mutantes-a: $NF nao detectado(s) ou sem resultado"; exit 1; fi
