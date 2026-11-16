#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-g13.sh, lanca-g13.sh, analisa-g13.py ou compila-g13.sh tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-g13 (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-g13 so e testado com o manifesto coerente).
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-g13"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${G13_MUT_JOBS:-8}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): G13_MUT_SO_CONTROLE=texto|preparo|morte roda so um mutante de controle
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (G13_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   morte   = o worker morre antes de publicar o resultado (G13_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${G13_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${G13_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
  ( cd "$d" && sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256" | grep -v -e "${FILTRO:-^\$}" | while read -r f; do sha256sum "$f"; done > "qual-runs/$PASTA/CONGELADO.sha256" ) || return 3
  ln -s "$RAIZ/rust/moe-monitor" "$d/rust/moe-monitor" 2>/dev/null
  local out; out=$(cd "$d/qual-runs/$PASTA" && eval "$5" 2>&1)
  if printf '%s\n' "$out" | grep -q "$6"; then echo "ok   mutante $1 detectado ($6)"; else echo "FALHA mutante $1 NAO detectado"; fi
}
roda() {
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
J="G13_SEM_COMPILACAO=1 ./test-janela-g13.sh"
JC=./test-janela-g13.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-g13.py autoteste"
lista() {
roda estado-sempre-invalida janela-g13.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade a"
roda reprova-vira-sem-prova janela-g13.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA janela falsa b"
roda i6-sempre-verdadeiro janela-g13.sh "i6_lastro() { grep -q 'g13_integra' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA janela falsa c"
roda tabelas-ok-sempre janela-g13.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA"
roda estado-sempre-valida janela-g13.sh 'local est=INVALIDA;' 'local est=VALIDA; true ||' "$J" "FALHA validade b"
roda rust-volta-a-precisao-fixa ../../rust/moe-rt/tests/g13_integra.rs '"lim_cruzado_abs", format!("{:e}", lc.abs)' '"lim_cruzado_abs", format!("{:.6e}", lc.abs)' "$J" "FALHA g13_integra.rs"
roda rust-gap-com-precisao-fixa ../../rust/moe-rt/tests/g13_integra.rs 'format!("{g:e}")' 'format!("{g:.6e}")' "$J" "FALHA g13_integra.rs"
roda analisador-formato-6-casas analisa-g13.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if v is None or abs(v - ref) > 1e-6 * ref + 1e-15:' "$A" "AssertionError"
roda analisador-desvio-so-por-margem analisa-g13.py 'gap is not None and gap <= 2 * CRUZ_ABS' 'True' "$A" "AssertionError"
roda analisador-sufixo-comparado analisa-g13.py 'div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)' 'div = next((k for k, (a, b) in reversed(list(enumerate(zip(ids, ref_ids)))) if a != b), None)' "$A" "AssertionError"
roda analisador-ref-so-pela-bandeira analisa-g13.py '        if len(set(refs)) != 1:' '        if False:' "$A" "AssertionError"
roda compila-filtro-inexistente compila-g13.sh 'TESTE_CUBIN=kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot' 'TESTE_CUBIN=outro_teste' "$J" "FALHA compila-g13: TESTE_CUBIN"
roda compila-sem-exact compila-g13.sh '"$TESTE_CUBIN" -- --exact --nocapture' '"$TESTE_CUBIN" -- --nocapture' "$J" "FALHA compila-g13: etapas"
roda compila-sem-despacho compila-g13.sh 'exige "testes do despacho" 7 7 "" --lib gemv_despacho' 'true' "$J" "FALHA compila-g13: etapas"
roda compila-sem-agrupamento compila-g13.sh 'exige "testes do agrupamento (chave, plano, tabela)" 7 7 "" --lib experts_grade' 'true' "$J" "FALHA compila-g13: etapas"
roda compila-sem-microbench compila-g13.sh 'exige "testes puros do microbench_g13" 7 6 "" --test microbench_g13' 'true' "$J" "FALHA compila-g13: etapas"
roda compila-sem-checar-contagem compila-g13.sh '{ [ "$rc" = 0 ] && printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && printf '"'"'%s\n'"'"' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; }' '{ [ "$rc" = 0 ]; }' "$J" "FALHA exige:"
roda compila-sem-linha-cubin compila-g13.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" "FALHA exige:"
roda compila-sem-tileiras compila-g13.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-g13 sem LASTRO"
roda janela-sem-unset-expert janela-g13.sh '-u LASTRO_GEMV_EXPERT ' '' "$J" "FALHA"
roda janela-sem-chave-densa janela-g13.sh '"$p.resumo.tsv")" = v2a ] || return 1' '"$p.resumo.tsv")" = v2a ] || true' "$J" "FALHA"
roda janela-sem-unset-grade janela-g13.sh '-u LASTRO_EXPERTS_GRADE -u LASTRO_G6_SAIDA' '-u LASTRO_G6_SAIDA' "$J" "FALHA"
roda janela-micro-altera-veredito janela-g13.sh 'if [ "$v" = VALIDO ]; then MICRO_ESTADO=VALIDO; else MICRO_ESTADO=FALHOU; fi' 'if [ "$v" = VALIDO ]; then MICRO_ESTADO=VALIDO; else MICRO_ESTADO=FALHOU; RC=3; fi' "$J" "FALHA janela falsa h"
roda janela-micro-nao-roda janela-g13.sh '
estagio_integra
estagio_micro
' '
estagio_integra
' "$J" "FALHA"
roda janela-sem-dump-g13 janela-g13.sh 'sha256sum -c --quiet "$DUMP_SHA"' 'true' "$J" "FALHA"
roda analisador-x-antigo analisa-g13.py 'X_GANHO = 1.15' 'X_GANHO = 1.25' "$A" "AssertionError"
roda analisador-sem-corretude analisa-g13.py 'if not ok:' 'if False:' "$A" "AssertionError"
roda analisador-cruzado-frouxo analisa-g13.py 'l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS' 'False' "$A" "AssertionError"
roda analisador-empate-em-passo-forcado analisa-g13.py 'div >= FORCADOS and ' '' "$A" "AssertionError"
roda analisador-ganho-frouxo analisa-g13.py 'X_GANHO = 1.15' 'X_GANHO = 0.1' "$A" "AssertionError"
roda analisador-sem-dispersao analisa-g13.py 'if abs(ms[0] - ms[1]) / media > DISP:' 'if False:' "$A" "AssertionError"
roda analisador-sem-ref-reprodutivel analisa-g13.py 'if geral.get("ref_ids_iguais") != "true":' 'if False:' "$A" "AssertionError"
roda analisador-sem-vram analisa-g13.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" "AssertionError"
roda analisador-sem-limites-congelados analisa-g13.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if False:' "$A" "AssertionError"
roda analisador-sem-rc analisa-g13.py 'v["rc"] != "0" or ' '' "$A" "AssertionError"
roda analisador-sem-veredito analisa-g13.py ' or v["veredito"] != "VALIDO"' '' "$A" "AssertionError"
roda analisador-sem-hash analisa-g13.py 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' 'if False:' "$A" "AssertionError"
roda analisador-reprova-vira-sem-prova analisa-g13.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" "AssertionError"
roda analisador-mediana-nao-conferida analisa-g13.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if False:' "$A" "AssertionError"
roda lanca-lista-sem-um-caminho lanca-g13.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-g13.sh)' "$J" "FALHA pacote do lanca-g13 nao cobre"
roda lanca-lista-sem-as-fontes lanca-g13.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-g13 nao cobre"
roda lanca-lista-sem-o-teste lanca-g13.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v g13_integra.rs)' "$J" "FALHA pacote do lanca-g13 nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-g13.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-g13 nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-g13.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-g13 nao cobre"
roda lanca-extrai-sem-substituir lanca-g13.sh 'tar -C \$HOME/$G13_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$G13_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
roda analisador-sem-contador-de-caminho analisa-g13.py 'if alvo != esp or outro != 0:' 'if False:' "$A" "AssertionError"
roda analisador-contador-so-no-alvo analisa-g13.py 'if alvo != esp or outro != 0:' 'if alvo != esp:' "$A" "AssertionError"
roda analisador-esperado-vem-do-dado analisa-g13.py '        if e != esp:' '        if False:' "$A" "AssertionError"
roda analisador-sem-piso-por-prompt analisa-g13.py 'if ganho >= X_GANHO and all(v >= X_PISO for v in por_caso.values()):' 'if ganho >= X_GANHO:' "$A" "AssertionError"
roda analisador-sem-guarda-de-prefill analisa-g13.py 'if pre_peq < P_MIN or pre_p3 < P_MIN:' 'if False:' "$A" "AssertionError"
roda analisador-prefill-sem-p3 analisa-g13.py 'if pre_peq < P_MIN or pre_p3 < P_MIN:' 'if pre_peq < P_MIN:' "$A" "AssertionError"
roda analisador-prefill-sem-pequenos analisa-g13.py 'if pre_peq < P_MIN or pre_p3 < P_MIN:' 'if pre_p3 < P_MIN:' "$A" "AssertionError"
roda analisador-cli-sem-oserror analisa-g13.py 'except OSError as e:
        print("DECISAO: SEM PROVA (tabela ausente' 'except ValueError as e:
        print("DECISAO: SEM PROVA (tabela ausente' "$A" "Error"
roda analisador-cli-hash-fora-do-try analisa-g13.py '    try:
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
roda analisador-mediana-ausente-nao-decide analisa-g13.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if md is None or rm is None or md <= 0:' "$A" "AssertionError"
roda analisador-linha-sem-validar analisa-g13.py '    if not isinstance(r, dict) or list(r.keys()) != list(esperado) or any(not isinstance(v, str) for v in r.values()):' '    if False:' "$A" "Error"
roda analisador-linha-sem-checar-valores-ausentes analisa-g13.py ' or any(not isinstance(v, str) for v in r.values())' '' "$A" "Error"
roda analisador-linha-sem-checar-colunas analisa-g13.py 'list(r.keys()) != list(esperado) or ' '' "$A" "Error"
roda analisador-leitura-ignora-erro-na-validade analisa-g13.py 'return (f"SEM PROVA (tabela ilegivel: {erro_leitura})", []) if erro_leitura else decide(resumo, passos)' 'return decide(resumo, passos)' "$A" "AssertionError"
roda analisador-cli-sem-passar-o-erro analisa-g13.py 'relatorio(resumo, passos, val, hs[0], hs[1], erro)' 'relatorio(resumo, passos, val, hs[0], hs[1])' "$A" "AssertionError"
roda analisador-cli-leitura-antes-da-validade analisa-g13.py '    except (ValueError, OSError, UnicodeDecodeError, csv.Error) as e:
        erro = str(e) or "tabela ilegivel"' '    except (ValueError, OSError, UnicodeDecodeError, csv.Error) as e:
        print("DECISAO: SEM PROVA (tabela ilegivel:", e, ")")
        return 0' "$A" "AssertionError"
}

J_CTRL=1
lista_controle() {
  case "$G13_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-g13.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-g13.py 'X_GANHO = 1.15' 'X_GANHO = 1.25' "$A" "AssertionError" ;;
    *) echo "G13_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${G13_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-g13-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-g13: $ERROS_ALVO alvo(s) de substituicao inexistente(s) (preparo da copia falhou); nada foi executado"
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
echo "mutantes-g13: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && rm -rf mut-g13
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-g13: OK (todos detectados)"; else echo "mutantes-g13: $NF nao detectado(s) ou sem resultado"; exit 1; fi
