#!/usr/bin/env bash
# Prova por MUTANTES do analisador (sem GPU): cada sabotagem de analisa-ab.py (constante frouxa, regra removida, razao invertida, ordem das classes trocada, envoltorio de seguranca enfraquecido) tem de fazer o
# `autoteste` FALHAR (rc diferente de 0). Trabalha numa copia em <repositorio>/tmp/mut-ab (pasta de nome literal; recusa se ja existir), em serie, com TMPDIR dentro dela (nunca /tmp, que e RAM), e a apaga no fim
# com find -delete a partir do pai (nome literal, sem rm recursivo). Nao toca a GPU, o Strata nem a rede. Antes de qualquer mutante confere que cada texto antigo aparece EXATAMENTE uma vez no analisador.
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
M_NOME=mut-ab
M="$RAIZ/tmp/$M_NOME"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
A="$AQUI/analisa-ab.py"
LISTA=$(mktemp -p "$RAIZ/tmp" mut-ab-lista.XXXXXX) || exit 2
mut() { printf '%s\n' "$1" >> "$LISTA"; MUTS+=("$1|$2|$3"); }
MUTS=()
mut decode-sem-limite-do-ref '("decode ref/juntas", d_ref, DEC_REF_MIN), ' ''
mut decode-limite-frouxo 'DEC_REF_MIN = 1.217 ' 'DEC_REF_MIN = 1.0 '
mut decode-sem-vs-fixo '("decode fixo/juntas", d_fixo, SOZINHA_MIN), ' ''
mut decode-sem-vs-paralelo '("decode paralelo/juntas", d_par, SOZINHA_MIN)' '("decode ref/juntas", d_ref, DEC_REF_MIN)'
mut sem-piso-por-prompt 'regride += [f"decode {c} ref/juntas" for c in PEQUENOS if dprompt[c] < PISO_PROMPT]' 'pass'
mut piso-por-prompt-frouxo 'PISO_PROMPT = 1.04 ' 'PISO_PROMPT = 0.5 '
mut prefill-pequenos-sem-limite '("prefill p2+p4 ref/juntas", pp_ref, P_PEQ_REF_MIN), ' ''
mut prefill-pequenos-frouxo 'P_PEQ_REF_MIN = 1.164 ' 'P_PEQ_REF_MIN = 1.0 '
mut prefill-pequenos-sem-vs-fixo '("prefill p2+p4 fixo/juntas", pp_fixo, SOZINHA_MIN), ' ''
mut prefill-pequenos-sem-vs-paralelo '("prefill p2+p4 paralelo/juntas", pp_par, SOZINHA_MIN),' ''
mut prefill-p3-sem-limite '("prefill p3 ref/juntas", p3_ref, P_P3_REF_MIN), ' ''
mut prefill-p3-frouxo 'P_P3_REF_MIN = 1.250 ' 'P_P3_REF_MIN = 1.0 '
mut prefill-p3-sem-vs-paralelo '("prefill p3 paralelo/juntas", p3_par, SOZINHA_MIN)' '("prefill p3 ref/juntas", p3_ref, P_P3_REF_MIN)'
mut sozinha-frouxo 'SOZINHA_MIN = 0.95 ' 'SOZINHA_MIN = 0.5 '
mut dispersao-frouxa 'DISP = 0.05 ' 'DISP = 0.5 '
mut dispersao-prefill-com-p1 '("prefill", "prefill_resto_s", pre, caso in PEFILL_PEQ)' '("prefill", "prefill_resto_s", pre, True)'
mut razao-do-decode-invertida 'd_ref, d_fixo, d_par = dec["ref"] / dec["juntas"],' 'd_ref, d_fixo, d_par = dec["juntas"] / dec["ref"],'
mut razao-do-prefill-p3-invertida 'p3_ref, p3_par = p3["ref"] / p3["juntas"],' 'p3_ref, p3_par = p3["juntas"] / p3["ref"],'
mut corretude-cruzado-so-no-paralelo 'if d["_via"] == "ref":
                continue' 'if d["_via"] != "paralelo":
                continue'
mut corretude-gap-frouxo 'gap <= 2 * CRUZ_ABS)' 'gap <= 200 * CRUZ_ABS)'
mut corretude-forcado-aceito 'div >= FORCADOS and gap is not None' 'div >= 0 and gap is not None'
mut vram-sem-teto 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:'
mut ops-sem-verificacao-de-igualdade '    erro = ops_iguais(geral)
    if erro:' '    erro = None
    if erro:'
mut ops-kernels-livres '    if len(set(ks.values())) != 1:' '    if False:'
mut ops-paralelo-livre 'for a, b in (("paralelo", "ref"), ("juntas", "fixo")):' 'for a, b in (("juntas", "fixo"),):'
mut ops-juntas-livre 'for a, b in (("paralelo", "ref"), ("juntas", "fixo")):' 'for a, b in (("paralelo", "ref"),):'
mut contagens-de-cache-livres 'if outro and outro != ref:' 'if False:'
mut contagens-ref-campo-a-campo 'instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]' 'instavel = []'
mut contagens-ref-so-primeiro-campo 'instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]' 'instavel = [k for k in CAMPOS_IGUAIS[:1] if len(refs[k]) != 1]'
mut contagens-nao-decide-sem-continue '            continue
        for k in CAMPOS_IGUAIS:
            ref = refs[k]' '            pass
        for k in CAMPOS_IGUAIS:
            ref = refs[k]'
mut caminho-sem-divididos '        if div != (copias if par else 0):' '        if False:'
mut caminho-sem-rascunho '        if (rf, rx) != ((0, esp) if via in FIXO_BRACOS else (esp, 0)):' '        if False:'
mut caminho-sem-bytes-do-cache 'if copias == 0 or bytes_ != inteiro(d["cache_bytes_transferidos"]):' 'if False:'
mut caminho-sem-chamadas-esperadas '        if inteiro(d["chamadas_esperadas"]) != esp:' '        if False:'
mut caminho-sem-grade '        if inteiro(d["experts_chamadas_grade"]) != esp or inteiro(d["experts_chamadas_ref"]) != 0:' '        if False:'
mut caminho-sem-pedacos '        if (ped[pv], byt[pv], ped[po], byt[po]) != (copias, bytes_, 0, 0):' '        if False:'
mut caminho-braco-fixo-sem-rascunho-fixo 'FIXO_BRACOS = ("fixo", "juntas")' 'FIXO_BRACOS = ("fixo",)'
mut caminho-braco-paralelo-sem-juntas 'PAR_BRACOS = ("paralelo", "juntas")' 'PAR_BRACOS = ("paralelo",)'
mut efeito-aloca-frouxo 'ALOCA_MAX_FRAC = 0.02 ' 'ALOCA_MAX_FRAC = 0.9 '
mut efeito-total-frouxo 'TOTAL_MAX_FRAC = 0.85 ' 'TOTAL_MAX_FRAC = 1.5 '
# (o efeito do rascunho fixo em `juntas` e redundante com ops_iguais, que exige juntas = fixo nas cinco contagens: o mutante que o tira so de `juntas` e equivalente e nao entra)
mut nao-decide-ignorado '    if nao_decide:' '    if False:'
mut referencia-nao-reprodutivel-ignorada '        if len(set(refs)) != 1:' '        if False:'
mut estrutura-sem-ops-tokens '    if inteiro(geral.get("ops_tokens")) != OPS_TOKENS:' '    if False:'
mut estrutura-sem-chaves '        if geral.get(k) != v:
            return f"{k} do teste diferente de {v}"' '        if False:
            return f"{k} do teste diferente de {v}"'
mut estrutura-sem-limites-congelados '        if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' '        if v is None:'
mut estrutura-sem-fios '    if inteiro(geral.get("fios")) != FIOS:' '    if False:'
mut validade-sem-hash '    if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' '    if False:'
mut validade-contraditoria-aceita '        if v["rc"] != "0" or v["veredito"] != "VALIDO":' '        if False:'
mut envoltorio-fraco 'try:
        return decide_interno(resumo, passos)
    except Exception as e:' 'try:
        return decide_interno(resumo, passos)
    except ZeroDivisionError as e:'
mut cruzamento-so-l2 '            if l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS:' '            if l2 is None or ab is None or l2 > CRUZ_L2:'
# a lista inteira e conferida ANTES de criar qualquer pasta: texto antigo exatamente uma vez e nome unico
NPLAN=${#MUTS[@]}
[ "$(sort "$LISTA" | uniq -d | wc -l)" = 0 ] || { echo "FALHA: nome de mutante repetido no plano"; rm -f -- "$LISTA"; exit 1; }
ERROS=0
for m in "${MUTS[@]}"; do
  n=${m%%|*}; r=${m#*|}; a=${r%%|*}
  c=$(python3 -I - "$A" "$a" <<'PY'
import sys
print(open(sys.argv[1]).read().count(sys.argv[2]))
PY
)
  [ "$c" = 1 ] || { echo "FALHA mutante $n (o texto antigo aparece $c vez(es) em analisa-ab.py; esperado exatamente 1)"; ERROS=$((ERROS+1)); }
done
rm -f -- "$LISTA"
[ "$ERROS" = 0 ] || { echo "mutantes-ab: $ERROS alvo(s) invalido(s); nada foi executado"; exit 1; }
mkdir "$M" "$M/tmpdir" || exit 2
export TMPDIR="$M/tmpdir"   # o autoteste exige TMPDIR fora de /tmp e cria nele; tudo isto e apagado no fim
limpa_tudo() { cd "$RAIZ/tmp" && find -- "$M_NOME" -delete; }
# prepara a pasta de um mutante: analisa-ab.py (mutado ou nao) e o CRITERIO.md ao lado (o autoteste o le); devolve 3 se o preparo falhar
prepara() {  # $1 = nome, $2 = antigo (vazio = sem mudanca), $3 = novo
  local d="$M/$1"; mkdir "$d" || return 3
  cp "$AQUI/CRITERIO.md" "$d/CRITERIO.md" || return 3
  python3 -I - "$A" "$d/analisa-ab.py" "$2" "$3" <<'PY' || return 3
import sys
src, dst, a, b = sys.argv[1:]
s = open(src).read()
if a:
    assert s.count(a) == 1
    s = s.replace(a, b, 1)
open(dst, "w").write(s)
PY
}
executa() {  # $1 = nome; imprime a saida do autoteste da copia, define RC_AUTO
  local out; out=$(cd "$M/$1" && timeout --foreground -k 5 120 python3 -I analisa-ab.py autoteste 2>&1); RC_AUTO=$?; SAIDA_AUTO=$out
}
# oraculo estreito: detectado = rc != 0 E AssertionError na saida (o autoteste reprovou uma verificacao); o mutante do envoltorio so aceita o TypeError que o envoltorio devia ter capturado.
# FileNotFoundError, SyntaxError, NameError, timeout (rc 124) ou falha de preparo NAO contam como detecao.
detectado() {  # $1 = nome
  [ "$RC_AUTO" != 0 ] || return 1
  printf '%s\n' "$SAIDA_AUTO" | grep -q '^autoteste ok' && return 1
  if [ "$1" = envoltorio-fraco ]; then printf '%s\n' "$SAIDA_AUTO" | grep -q '^TypeError' || printf '%s\n' "$SAIDA_AUTO" | grep -q 'AssertionError'; else printf '%s\n' "$SAIDA_AUTO" | grep -q '^AssertionError'; fi
}
# 1) controle sem mudanca: tem de dar `autoteste ok` com rc 0 no mesmo ambiente (senao a suite aborta: nenhum resultado dos mutantes valeria)
prepara controle-sem-mudanca "" "" || { echo "FALHA: preparo do controle sem mudanca"; limpa_tudo; exit 1; }
executa controle-sem-mudanca
if [ "$RC_AUTO" = 0 ] && printf '%s\n' "$SAIDA_AUTO" | grep -q '^autoteste ok'; then echo "ok   controle sem mudanca: autoteste ok (rc 0) no ambiente dos mutantes"; else echo "FALHA: o controle sem mudanca nao passou (rc=$RC_AUTO): $(printf '%s\n' "$SAIDA_AUTO" | tail -3)"; limpa_tudo; exit 1; fi
# 2) autoverificacao do oraculo: um mutante SEM EFEITO (texto trocado por ele mesmo) tem de ser reportado NAO detectado; e uma copia SEM o CRITERIO.md (falha de infraestrutura) tambem
prepara sem-efeito 'DISP = 0.05 ' 'DISP = 0.05 ' || { echo "FALHA: preparo do mutante sem efeito"; limpa_tudo; exit 1; }
executa sem-efeito
if detectado sem-efeito; then echo "FALHA: o oraculo contou um mutante sem efeito como detectado"; limpa_tudo; exit 1; else echo "ok   autoverificacao: mutante sem efeito reportado NAO detectado"; fi
prepara sem-criterio "" "" && find -- "$M/sem-criterio/CRITERIO.md" -maxdepth 0 -delete
executa sem-criterio
if detectado sem-criterio; then echo "FALHA: o oraculo contou FileNotFoundError (sem CRITERIO.md) como detectado"; limpa_tudo; exit 1; else echo "ok   autoverificacao: falta de infraestrutura (sem CRITERIO.md) NAO conta como detectado"; fi
# 3) os mutantes
INICIO=$(date +%s); NOK=0; NF=0
for m in "${MUTS[@]}"; do
  n=${m%%|*}; r=${m#*|}; a=${r%%|*}; b=${r#*|}
  prepara "$n" "$a" "$b" || { echo "FALHA mutante $n (preparo da copia falhou)"; NF=$((NF+1)); continue; }
  executa "$n"
  if detectado "$n"; then echo "ok   mutante $n detectado (rc=$RC_AUTO)"; NOK=$((NOK+1)); else echo "FALHA mutante $n NAO detectado (rc=$RC_AUTO): $(printf '%s\n' "$SAIDA_AUTO" | tail -1)"; NF=$((NF+1)); fi
done
echo "mutantes-ab: $NOK de $NPLAN detectados em $(( $(date +%s) - INICIO )) s"
limpa_tudo
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-ab: OK (todos detectados)"; else echo "mutantes-ab: $NF nao detectado(s) ou com falha"; exit 1; fi
