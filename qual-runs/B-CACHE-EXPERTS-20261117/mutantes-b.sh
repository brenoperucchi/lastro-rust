#!/usr/bin/env bash
# Prova por MUTANTES (sem GPU): cada sabotagem de janela-b.sh, lanca-b.sh, analisa-b.py ou compila-b.sh tem de fazer o autoteste correspondente FALHAR na verificacao certa.
# Trabalha numa copia em <repositorio>/tmp/mut-b (pasta de nome literal; recusa se ja existir) e a remove no fim (nome literal, dentro de tmp). Nao toca a GPU.
# A copia leva TODAS as entradas do CONGELADO e o manifesto da copia e refeito DEPOIS da sabotagem: so o que foi sabotado difere (o pacote do lanca-b so e testado com o manifesto coerente).
set -u
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
M="$RAIZ/tmp/mut-b"
[ -d "$RAIZ/tmp" ] || mkdir "$RAIZ/tmp" || exit 2
[ ! -e "$M" ] || { echo "RECUSADO: $M ja existe (remova a mao)"; exit 2; }
JOBS=${B_MUT_JOBS:-8}   # copias em paralelo (cada mutante tem a propria pasta e o test-janela usa marcadores unicos por processo)
# Controles do proprio script (ganchos de teste, nao rodam na execucao normal): B_MUT_SO_CONTROLE=texto|preparo|morte|duplicado roda so um mutante de controle (duplicado = o mesmo nome duas vezes)
#   texto   = texto antigo inexistente: a verificacao previa recusa tudo com "preparo da copia falhou" (rc 1)
#   preparo = o preparo da copia falha dentro do worker (B_MUT_FORCA_FALHA_SUB): "preparo da copia falhou" (rc 1)
#   duplicado = nome repetido no plano: recusado na conferencia, antes de criar workers ("nome repetido no plano", rc 1)
#   morte   = o worker morre antes de publicar o resultado (B_MUT_FORCA_MORTE): "sem resultado" (rc 1)
sub() {  # $1 = arquivo (na copia), $2 = texto antigo, $3 = novo; devolve 3 (sem encerrar o worker) se nao aplicar
  [ -z "${B_MUT_FORCA_FALHA_SUB:-}" ] || return 3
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
  [ -z "${B_MUT_FORCA_MORTE:-}" ] || kill -KILL "$BASHPID"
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
J="B_SEM_COMPILACAO=1 ./test-janela-b.sh"
JC=./test-janela-b.sh   # com a compilacao real do pacote extraido (pesado: so nos mutantes de dependencia)
A="python3 -I analisa-b.py autoteste"
lista() {
roda estado-sempre-invalida janela-b.sh '&& est=VALIDA' '&& est=INVALIDA' "$J" "FALHA validade a"
roda reprova-vira-sem-prova janela-b.sh 'if grep -q '"'"'^VEREDITO: REPROVA'"'"' "$1"; then echo REPROVA; return; fi' 'if grep -q "^VEREDITO: REPROVA" "$1"; then echo "SEM PROVA"; return; fi' "$J" "FALHA janela falsa b"
roda i6-sempre-verdadeiro janela-b.sh "i6_lastro() { grep -q 'cache_integra' \"\$1\" 2>/dev/null; }" 'i6_lastro() { true; }' "$J" "FALHA janela falsa c"
roda tabelas-ok-sempre janela-b.sh '[ "$n" = "$esp" ] || return 1' 'true' "$J" "FALHA"
roda estado-sempre-valida janela-b.sh 'local est=INVALIDA;' 'local est=VALIDA; true ||' "$J" "FALHA validade b"
roda rust-volta-a-precisao-fixa ../../rust/moe-rt/tests/cache_integra.rs '"lim_cruzado_abs", format!("{:e}", lc.abs)' '"lim_cruzado_abs", format!("{:.6e}", lc.abs)' "$J" "FALHA cache_integra.rs"
roda rust-gap-com-precisao-fixa ../../rust/moe-rt/tests/cache_integra.rs 'format!("{g:e}")' 'format!("{g:.6e}")' "$J" "FALHA cache_integra.rs"
roda analisador-formato-6-casas analisa-b.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if v is None or abs(v - ref) > 1e-6 * ref + 1e-15:' "$A" "AssertionError"
roda analisador-desvio-so-por-margem analisa-b.py 'gap is not None and gap <= 2 * CRUZ_ABS' 'True' "$A" "AssertionError"
roda analisador-sufixo-comparado analisa-b.py 'div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)' 'div = next((k for k, (a, b) in reversed(list(enumerate(zip(ids, ref_ids)))) if a != b), None)' "$A" "AssertionError"
roda analisador-ref-so-pela-bandeira analisa-b.py '        if len(set(refs)) != 1:' '        if False:' "$A" "AssertionError"
roda compila-sem-despacho compila-b.sh 'exige "testes do despacho" 7 7 "" --lib gemv_despacho' 'true' "$J" "FALHA compila-b: etapas"
roda compila-sem-checar-contagem compila-b.sh '{ [ "$rc" = 0 ] && printf '"'"'%s\n'"'"' "$out" | grep -q "^running $n tests\?\$" && printf '"'"'%s\n'"'"' "$out" | grep -q "^test result: ok\. $np passed; 0 failed"; }' '{ [ "$rc" = 0 ]; }' "$J" "FALHA exige:"
roda compila-sem-linha-cubin compila-b.sh '[ -z "$extra" ] || printf' 'true || printf' "$J" "FALHA exige:"
roda compila-sem-tileiras compila-b.sh 'LASTRO_EXIGE_TILEIRAS=1 timeout' 'timeout' "$J" "FALHA compila-b sem LASTRO"
roda janela-sem-unset-expert janela-b.sh '-u LASTRO_GEMV_EXPERT ' '' "$J" "FALHA"
roda janela-sem-dump-a janela-b.sh 'sha256sum -c --quiet "$DUMP_SHA"' 'true' "$J" "FALHA"
roda analisador-sem-corretude analisa-b.py 'if not ok:' 'if False:' "$A" "AssertionError"
roda analisador-cruzado-frouxo analisa-b.py 'l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS' 'False' "$A" "AssertionError"
roda analisador-empate-em-passo-forcado analisa-b.py 'div >= FORCADOS and ' '' "$A" "AssertionError"
roda analisador-sem-dispersao analisa-b.py 'if abs(ms[0] - ms[1]) / media > DISP:' 'if False:' "$A" "AssertionError"
roda analisador-sem-ref-reprodutivel analisa-b.py 'if geral.get("ref_ids_iguais") != "true":' 'if False:' "$A" "AssertionError"
roda analisador-sem-vram analisa-b.py 'if float(geral["vram_pico_processo"]) > TETO_NOMINAL:' 'if False:' "$A" "AssertionError"
roda analisador-sem-limites-congelados analisa-b.py 'if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:' 'if False:' "$A" "AssertionError"
roda analisador-sem-rc analisa-b.py 'v["rc"] != "0" or ' '' "$A" "AssertionError"
roda analisador-sem-veredito analisa-b.py ' or v["veredito"] != "VALIDO"' '' "$A" "AssertionError"
roda analisador-sem-hash analisa-b.py 'if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:' 'if False:' "$A" "AssertionError"
roda analisador-reprova-vira-sem-prova analisa-b.py 'if v["veredito"] == "REPROVA":' 'if False:' "$A" "AssertionError"
roda analisador-mediana-nao-conferida analisa-b.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if False:' "$A" "Error"
roda lanca-lista-sem-um-caminho lanca-b.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v janela-b.sh)' "$J" "FALHA pacote do lanca-b nao cobre"
roda lanca-lista-sem-as-fontes lanca-b.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v rust/moe-rt/src/)' "$J" "FALHA pacote do lanca-b nao cobre"
roda lanca-lista-sem-o-teste lanca-b.sh '"qual-runs/$PASTA/CONGELADO.sha256"; })' '"qual-runs/$PASTA/CONGELADO.sha256"; } | grep -v cache_integra.rs)' "$J" "FALHA pacote do lanca-b nao cobre"
roda lanca-sem-o-proprio-manifesto lanca-b.sh '; echo "qual-runs/$PASTA/CONGELADO.sha256"; })' '; })' "$J" "FALHA pacote do lanca-b nao cobre"
roda lanca-lista-fixa-sem-manifesto lanca-b.sh '( cd "$RAIZ" && printf '"'"'%s\n'"'"' "$LISTA" | tar -cf - -T - )' '( cd "$RAIZ" && tar -cf - "qual-runs/$PASTA" rust/moe-rt/src )' "$J" "FALHA pacote do lanca-b nao cobre"
roda lanca-extrai-sem-substituir lanca-b.sh 'tar -C \$HOME/$B_RAIZ_REMOTA/lastro-rust -xmf -' 'tar -C \$HOME/$B_RAIZ_REMOTA/lastro-rust -xmkf -' "$J" "FALHA lanca: extracao remota"
roda analisador-cli-sem-oserror analisa-b.py 'except OSError as e:
        print("DECISAO: SEM PROVA (tabela ausente' 'except ValueError as e:
        print("DECISAO: SEM PROVA (tabela ausente' "$A" "Error"
roda analisador-cli-hash-fora-do-try analisa-b.py '    try:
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
roda analisador-mediana-ausente-nao-decide analisa-b.py 'if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:' 'if md is None or rm is None or md <= 0:' "$A" "AssertionError"
roda analisador-linha-sem-validar analisa-b.py '    if not isinstance(r, dict) or list(r.keys()) != list(esperado) or any(not isinstance(v, str) for v in r.values()):' '    if False:' "$A" "Error"
roda analisador-linha-sem-checar-valores-ausentes analisa-b.py ' or any(not isinstance(v, str) for v in r.values())' '' "$A" "Error"
roda analisador-linha-sem-checar-colunas analisa-b.py 'list(r.keys()) != list(esperado) or ' '' "$A" "Error"
roda analisador-leitura-ignora-erro-na-validade analisa-b.py 'return (f"SEM PROVA (tabela ilegivel: {erro_leitura})", []) if erro_leitura else decide(resumo, passos)' 'return decide(resumo, passos)' "$A" "AssertionError"
roda analisador-cli-sem-passar-o-erro analisa-b.py 'relatorio(resumo, passos, val, hs[0], hs[1], erro)' 'relatorio(resumo, passos, val, hs[0], hs[1])' "$A" "AssertionError"
roda analisador-cli-leitura-antes-da-validade analisa-b.py '    except (ValueError, OSError, UnicodeDecodeError, csv.Error) as e:
        erro = str(e) or "tabela ilegivel"' '    except (ValueError, OSError, UnicodeDecodeError, csv.Error) as e:
        print("DECISAO: SEM PROVA (tabela ilegivel:", e, ")")
        return 0' "$A" "AssertionError"
roda compila-filtro-inexistente-grade compila-b.sh 'TESTE_CUBIN_GRADE=kernels_agrupados_compilam_ate_o_ir_e_ate_o_cubin_nas_formas_do_groot' 'TESTE_CUBIN_GRADE=outro_teste' "$J" "FALHA compila-b: TESTE_CUBIN_GRADE"
roda compila-filtro-inexistente-denso compila-b.sh 'TESTE_CUBIN_DENSO=candidatos_compilam_ate_o_ir_e_ate_o_cubin_nas_onze_formas' 'TESTE_CUBIN_DENSO=outro_teste' "$J" "FALHA compila-b: TESTE_CUBIN_DENSO"
roda compila-sem-exact compila-b.sh '"$TESTE_CUBIN_GRADE" -- --exact --nocapture' '"$TESTE_CUBIN_GRADE" -- --nocapture' "$J" "FALHA compila-b: etapas"
roda compila-sem-rascunho-fixo compila-b.sh 'exige "testes do rascunho (chave, contagem, copias)" 7 7 "" --lib rascunho_fixo' 'true' "$J" "FALHA compila-b: etapas"
roda compila-sem-agrupamento compila-b.sh 'exige "testes do agrupamento (chave, plano, tabela, contadores)" 13 13 "" --lib experts_grade' 'true' "$J" "FALHA compila-b: etapas"
roda compila-sem-binario-unico compila-b.sh '[ "$n" = 1 ] || { echo "FALHA: esperado exatamente um binario $alvo-<hash>, achei $n"; exit 3; }' 'true' "$J" "FALHA compila-b"
roda janela-unit-altera-veredito janela-b.sh 'if [ "$v" = VALIDO ]; then UNIT_ESTADO=VALIDO; else UNIT_ESTADO=FALHOU; fi' 'if [ "$v" = VALIDO ]; then UNIT_ESTADO=VALIDO; else UNIT_ESTADO=FALHOU; RC=3; fi' "$J" "FALHA janela falsa h"
roda janela-unit-ignorado-passa janela-b.sh " && ! grep -q 'IGNORADO' \"\$1\"" '' "$J" "FALHA"
roda janela-unit-nao-roda janela-b.sh '
estagio_integra
estagio_unit
' '
estagio_integra
' "$J" "FALHA"
roda analisador-num-aceita-nan analisa-b.py '    return v if v == v and v not in (float("inf"), float("-inf")) else None' '    return v' "$A" "Error"
roda analisador-sem-contador-de-caminho analisa-b.py '        if (ped[via], byt[via], ped[outra], byt[outra]) != (copias, bytes_, 0, 0):' '        if False:' "$A" "AssertionError"
roda analisador-contador-so-no-alvo analisa-b.py '        if (ped[via], byt[via], ped[outra], byt[outra]) != (copias, bytes_, 0, 0):' '        if (ped[via], byt[via]) != (copias, bytes_):' "$A" "AssertionError"
roda analisador-ref-discordante-reprova analisa-b.py '            if len(ref) != 1:' '            if False:' "$A" "AssertionError"
roda analisador-ref-discordante-ignorado analisa-b.py '    if nao_decide:' '    if False:' "$A" "AssertionError"
roda analisador-nao-decide-antes-do-caminho analisa-b.py '    erro = caminho_ok(pedidos, geral)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    if nao_decide:' '    if nao_decide:
        return f"NAO DECIDE ({nao_decide})", linhas
    erro = caminho_ok(pedidos, geral)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    if False:' "$A" "AssertionError"
roda analisador-sem-bytes-da-contagem analisa-b.py '            if (byt_via, byt_outra) != (c["dispositivo_bytes_copiados"], 0):' '            if False:' "$A" "AssertionError"
roda analisador-bytes-da-contagem-so-na-via analisa-b.py '            if (byt_via, byt_outra) != (c["dispositivo_bytes_copiados"], 0):' '            if byt_via != c["dispositivo_bytes_copiados"]:' "$A" "AssertionError"
roda analisador-sem-bytes-do-cache-na-contagem analisa-b.py '            if c["dispositivo_bytes_copiados"] != c["cache_bytes_transferidos"]:' '            if False:' "$A" "AssertionError"
roda janela-sem-bytes-da-contagem janela-b.sh 'for f in pedir_ms_token cache_bytes_transferidos copia_bytes_ref copia_bytes_paralelo; do' 'for f in pedir_ms_token; do' "$J" "FALHA"
roda analisador-ms-negativo-aceito analisa-b.py ' or any(m < 0 for m in ms) else statistics.median(ms)' ' else statistics.median(ms)' "$A" "AssertionError"
roda analisador-margem-negativa-aceita analisa-b.py 'if any(m is None or m < 0 for (p, _, _, m, _, _, _) in pl):' 'if any(m is None for (p, _, _, m, _, _, _) in pl):' "$A" "AssertionError"
roda analisador-pico-nao-inteiro-aceito analisa-b.py 'inteiro(geral.get("vram_pico_processo"))' 'num(geral.get("vram_pico_processo"))' "$A" "AssertionError"
roda analisador-campo-geral-repetido-aceito analisa-b.py '            if r["campo"] in geral:
                raise ValueError(f"campo geral' '            if False:
                raise ValueError(f"campo geral' "$A" "AssertionError"
roda analisador-pedido-extra-nos-passos-aceito analisa-b.py '    if set(ps) != set(range(1, len(ROTEIRO) + 1)):' '    if False:' "$A" "AssertionError"
roda janela-pico-vram-nao-unico janela-b.sh '$5=="vram_pico_processo" {c++} END {print c+0}'"'"' "$p.resumo.tsv")" = 1 ] || return 1' '$5=="vram_pico_processo" {c++} END {print c+0}'"'"' "$p.resumo.tsv")" = 1 ] || true' "$J" "FALHA"
roda janela-passos-com-pedido-extra janela-b.sh '$1 > e) {c++} END {print c+0}'"'"' "$p.passos.tsv")" = 0 ] || return 1' '$1 > e) {c++} END {print c+0}'"'"' "$p.passos.tsv")" = 0 ] || true' "$J" "FALHA"
roda analisador-falhas-nao-inteiro-aceita analisa-b.py '        if inteiro(d["falhas"]) is None:' '        if num(d["falhas"]) is None or num(d["falhas"]) < 0:' "$A" "AssertionError"
roda analisador-div-passo-sem-dominio analisa-b.py '        if d["div_passo"] != "-" and inteiro(d["div_passo"]) is None:' '        if False:' "$A" "AssertionError"
roda analisador-div-gap-sem-dominio analisa-b.py '        if d["div_gap"] != "-" and finito0(d["div_gap"]) is None:' '        if False:' "$A" "AssertionError"
roda analisador-igual-ref-sem-dominio analisa-b.py '        if d["igual_ref_bit_a_bit"] not in ("true", "false", "-"):' '        if False:' "$A" "AssertionError"
roda analisador-ms-passo-0-sem-dominio analisa-b.py '        if len(p0) != 1 or (p0[0] != "n/d" and finito0(p0[0]) is None):' '        if False:' "$A" "AssertionError"
roda analisador-inteiro-aceita-decimal analisa-b.py '    return int(x) if isinstance(x, str) and re.fullmatch(r"[0-9]+", x) else None' '    return int(num(x)) if num(x) is not None and num(x) >= 0 and num(x) == int(num(x)) else None' "$A" "AssertionError"
roda analisador-cruzado-sem-dominio analisa-b.py '            if finito0(d[k]) is None:' '            if False:' "$A" "AssertionError"
roda analisador-prefill-parede-nao-positivo analisa-b.py ' or c["prefill_parede_s"] <= 0:' ':' "$A" "AssertionError"
roda analisador-sem-envoltorio-decide analisa-b.py '        return decide_interno(resumo, passos)
    except Exception as e:' '        return decide_interno(resumo, passos)
    except ZeroDivisionError as e:' "$A" "Error"
roda analisador-sem-envoltorio-decide-com-validade analisa-b.py '        return decide_com_validade_interno(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura)
    except Exception as e:' '        return decide_com_validade_interno(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura)
    except ZeroDivisionError as e:' "$A" "Error"
roda analisador-cli-sem-envoltorio analisa-b.py '    except Exception as e:
        print("DECISAO: SEM PROVA (erro interno do analisador:"' '    except ZeroDivisionError as e:
        print("DECISAO: SEM PROVA (erro interno do analisador:"' "$A" "Error"
roda analisador-igual-ref-nao-obrigatorio analisa-b.py '"div_gap", "igual_ref_bit_a_bit") + CAMPOS_INTEIROS' '"div_gap") + CAMPOS_INTEIROS' "$A" "Error"
roda analisador-ref-ids-iguais-nao-estrutural analisa-b.py '    if geral.get("ref_ids_iguais") not in ("true", "false"):' '    if False:' "$A" "Error"
roda analisador-cli-validade-so-oserror analisa-b.py '    except (OSError, UnicodeDecodeError):
        val = None' '    except OSError:
        val = None' "$A" "Error"
roda analisador-cli-sem-envoltorio-de-entrada analisa-b.py '        return executa_interno(pref)
    except Exception as e:' '        return executa_interno(pref)
    except ZeroDivisionError as e:' "$A" "Error"
roda janela-sem-export-tmpdir test-janela-b.sh 'export TMPDIR="$T"   # tudo' ': # tudo' "$J" "FALHA"
roda analisador-tmp-no-tmp-do-sistema analisa-b.py 'tempfile.TemporaryDirectory(dir=dir_tmp) as td:
        assert os.path.realpath(td).startswith(os.path.realpath(dir_tmp) + os.sep), td   # nunca no /tmp do sistema
        def cli(pref):' 'tempfile.TemporaryDirectory() as td:
        assert os.path.realpath(td).startswith(os.path.realpath(dir_tmp) + os.sep), td   # nunca no /tmp do sistema
        def cli(pref):' "$A" "AssertionError"
roda analisador-sem-divididos analisa-b.py '        if div != (copias if via == "paralelo" else 0):' '        if False:' "$A" "AssertionError"
roda analisador-sem-contagens-iguais analisa-b.py '            if a[k] != b[k]:
                return f"contagem de {caso}' '            if False:
                return f"contagem de {caso}' "$A" "AssertionError"
roda analisador-sem-igualdade-entre-pedidos analisa-b.py '            if par != ref:' '            if False:' "$A" "AssertionError"
roda analisador-igualdade-depois-do-caminho analisa-b.py '    erro, nao_decide = contagens_iguais(pedidos, geral)
    if erro:' '    erro, nao_decide = None, None
    if erro:' "$A" "AssertionError"
roda analisador-sem-piso-prefill analisa-b.py '("prefill p2+p4", p_peq, P_PISO), ("prefill p3", p_p3, P_PISO), ("decode", dec_ganho, DEC_MIN)' '("decode", dec_ganho, DEC_MIN),' "$A" "AssertionError"
roda analisador-piso-sem-p3 analisa-b.py '("prefill p3", p_p3, P_PISO), ' '' "$A" "AssertionError"
roda analisador-piso-sem-decode analisa-b.py ', ("decode", dec_ganho, DEC_MIN)' '' "$A" "AssertionError"
roda analisador-sucesso-sem-p3 analisa-b.py 'if p_peq >= P_META and p_p3 >= P_META and not g1_acima:' 'if p_peq >= P_META and not g1_acima:' "$A" "AssertionError"
roda analisador-sucesso-sem-pequenos analisa-b.py 'if p_peq >= P_META and p_p3 >= P_META and not g1_acima:' 'if p_p3 >= P_META and not g1_acima:' "$A" "AssertionError"
roda analisador-sucesso-sem-g1 analisa-b.py 'if p_peq >= P_META and p_p3 >= P_META and not g1_acima:' 'if p_peq >= P_META and p_p3 >= P_META:' "$A" "AssertionError"
roda analisador-g1-so-no-p2 analisa-b.py 'g1_acima = [c for c in CASOS_CONT if g1[c] > G1_RAZAO_MAX]' 'g1_acima = [c for c in ("p2",) if g1[c] > G1_RAZAO_MAX]' "$A" "AssertionError"
roda analisador-meta-g1-frouxa analisa-b.py 'G1_RAZAO_MAX = 0.75 ' 'G1_RAZAO_MAX = 0.99 ' "$A" "AssertionError"
roda analisador-meta-prefill-frouxa analisa-b.py 'P_META = 1.10 ' 'P_META = 1.01 ' "$A" "AssertionError"
roda analisador-piso-prefill-frouxo analisa-b.py 'P_PISO = 0.95 ' 'P_PISO = 0.50 ' "$A" "AssertionError"
roda analisador-g1-invertido analisa-b.py 'g1[caso] = b["pedir_ms_token"] / a["pedir_ms_token"]' 'g1[caso] = a["pedir_ms_token"] / b["pedir_ms_token"]' "$A" "AssertionError"
roda analisador-prefill-invertido analisa-b.py 'p_p3 = p3["ref"] / p3["paralelo"]' 'p_p3 = p3["paralelo"] / p3["ref"]' "$A" "AssertionError"
roda analisador-empate-so-um analisa-b.py 'rot = "EMPATE" if max(p_peq, p_p3) <= EMPATE_MAX else "ABAIXO DA META"' 'rot = "EMPATE" if min(p_peq, p_p3) <= EMPATE_MAX else "ABAIXO DA META"' "$A" "AssertionError"
roda analisador-sem-chaves-fixas analisa-b.py 'CHAVES_FIXAS = (("chave_densa", "v2a"), ("chave_experts", "v2a"), ("chave_agrupamento", "grade"), ("chave_rascunho", "ref"))' 'CHAVES_FIXAS = ()' "$A" "AssertionError"
roda analisador-sem-fios analisa-b.py 'FIOS = 3 ' 'FIOS = 0 ' "$A" "AssertionError"
roda analisador-rascunho-fixo-aceito analisa-b.py '        if inteiro(d["rascunho_chamadas_fixo"]) != 0:' '        if False:' "$A" "AssertionError"
roda analisador-sem-grade-nos-experts analisa-b.py '        if inteiro(d["experts_chamadas_grade"]) != esp or inteiro(d["experts_chamadas_ref"]) != 0:' '        if False:' "$A" "AssertionError"
roda analisador-sem-bytes-do-cache analisa-b.py 'if copias == 0 or bytes_ != inteiro(d["cache_bytes_transferidos"]):' 'if False:' "$A" "AssertionError"
roda analisador-sem-chamadas-esperadas analisa-b.py '        if inteiro(d["chamadas_esperadas"]) != esp:' '        if False:' "$A" "AssertionError"
roda analisador-sem-caminho-das-contagens analisa-b.py '            if (ped_via, ped_outra) != (c["dispositivo_copias"], 0):' '            if False:' "$A" "AssertionError"
roda analisador-sem-divididos-das-contagens analisa-b.py '            if c["copia_divididos"] != (c["dispositivo_copias"] if via == "paralelo" else 0):' '            if False:' "$A" "AssertionError"
roda compila-contagem-errada-integra compila-b.sh 'exige "testes puros do cache_integra" 22 19 "" --test cache_integra' 'exige "testes puros do cache_integra" 22 22 "" --test cache_integra' "$J" "FALHA compila-b: etapas"
roda compila-sem-cache-copia compila-b.sh 'exige "testes da copia paralela (chave, fios, faixas, pool)" 10 10 "" --lib cache_copia' 'true' "$J" "FALHA compila-b: etapas"
roda compila-sem-copia-gpu compila-b.sh 'exige "testes puros do cache_copia_gpu" 4 1 "" --test cache_copia_gpu' 'true' "$J" "FALHA compila-b: etapas"
roda janela-sem-chave-densa janela-b.sh 'for k in chave_densa:v2a chave_experts:v2a' 'for k in chave_experts:v2a' "$J" "FALHA"
roda janela-sem-chave-rascunho janela-b.sh ' chave_rascunho:ref fios:3' ' fios:3' "$J" "FALHA"
roda janela-sem-fios janela-b.sh ' fios:3 contagens:6' ' contagens:6' "$J" "FALHA"
roda janela-sem-contagens janela-b.sh ' contagens:6; do' '; do' "$J" "FALHA"
roda janela-sem-agrupamento janela-b.sh ' chave_agrupamento:grade' '' "$J" "FALHA"
roda janela-sem-unset-cache janela-b.sh '-u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_G6_SAIDA' '-u LASTRO_RASCUNHO -u LASTRO_G6_SAIDA' "$J" "FALHA"
roda janela-sem-unset-cache-no-teste janela-b.sh '-u LASTRO_RASCUNHO -u LASTRO_CACHE -u LASTRO_CACHE_FIOS -u LASTRO_DUMP_IR' '-u LASTRO_RASCUNHO -u LASTRO_DUMP_IR' "$J" "FALHA"
roda janela-sem-contagens-g1 janela-b.sh 'for c in p2 p4 p3; do for w in ref paralelo; do
    local f;' 'for c in p2 p4; do for w in ref paralelo; do
    local f;' "$J" "FALHA"
roda janela-unit-conta-errado janela-b.sh "grep -q '^running 3 tests\$' \"\$1\"" "grep -q '^running' \"\$1\"" "$J" "FALHA"
}

J_CTRL=1
lista_controle() {
  case "$B_MUT_SO_CONTROLE" in
    texto) roda controle-texto analisa-b.py 'TEXTO QUE NAO EXISTE EM LUGAR NENHUM' 'x' "$A" "AssertionError" ;;
    preparo|morte) roda controle-valido analisa-b.py 'P_META = 1.10 ' 'P_META = 1.25 ' "$A" "AssertionError" ;;   # alvo existente (constante vigente): o controle tem de chegar ao worker
    duplicado) roda controle-repetido analisa-b.py 'P_PISO = 0.95 ' 'P_PISO = 0.1 ' "$A" "AssertionError"; roda controle-repetido analisa-b.py 'P_PISO = 0.95 ' 'P_PISO = 0.1 ' "$A" "AssertionError" ;;
    *) echo "B_MUT_SO_CONTROLE invalido"; exit 2 ;;
  esac
}
chama_lista() { if [ -n "${B_MUT_SO_CONTROLE:-}" ]; then lista_controle; else lista; fi; }
PLANO_LISTA=$(mktemp -p "$RAIZ/tmp" mut-b-plano.XXXXXX) || exit 2
chama_lista
if [ "$ERROS_ALVO" != 0 ]; then
  rm -f "$PLANO_LISTA"
  echo "mutantes-b: $ERROS_ALVO alvo(s) inexistente(s) ou nome(s) repetido(s) no plano (preparo da copia falhou); nada foi executado"
  exit 1
fi
mkdir "$M" || exit 2
mkdir "$M/res" || exit 2
mkdir "$M/tmpdir" || exit 2
export TMPDIR="$M/tmpdir"   # qualquer mktemp dos workers cai na pasta de mutantes (apagada no fim), nunca no /tmp (RAM)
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
echo "mutantes-b: $NOK de $NPLAN detectados em $(( ($(date +%s) - INICIO) / 60 )) min $(( ($(date +%s) - INICIO) % 60 )) s ($JOBS em paralelo)"
cd "$RAIZ/tmp" && rm -rf mut-b
if [ "$NF" = 0 ] && [ "$NOK" = "$NPLAN" ]; then echo "mutantes-b: OK (todos detectados)"; else echo "mutantes-b: $NF nao detectado(s) ou sem resultado"; exit 1; fi
