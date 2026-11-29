#!/usr/bin/env bash
# Lanca a janela do A/B da FUSAO do S3 (LASTRO_S3_FUSE off x on, LASTRO_ENCADEIA=on) no computador da 5090, a partir DESTE computador. Uso:
#   lanca-g16f.sh [--so-preflight | --dry-run | --pretest]   (as opcoes combinam: --pretest --dry-run; sem opcao: preflight + janela dentro do envelope + traz o resultado)
#   --pretest: 1 ref + 1 B do p2 com 8 passos (pelo envelope, depois da etapa de seguranca), SO validade: rc 0, sem rc 139, hash do B igual ao do ref, 40 camadas fundidas por passo no B. NUNCA e dado de decisao (CRITERIO.md 6, errata):
#   uma falha dele PARA a unidade e e reportada ao exec; nao roda o analisador e nao decide nada.
# Variaveis (arquivo LOCAL fora do git; padrao ~/.config/lastro/g16f-local.env, ou G16F_LOCAL_ENV; modelo em g16f-local.env.exemplo):
#   G16F_SSH_ALVO        alias/nome que o ssh resolve (o nome real nunca entra no repositorio)
#   G16F_RAIZ_REMOTA     pasta do preparo, relativa a home remota (a mesma da G5: contem lastro-rust/)
#   G16F_ENV_REMOTO      arquivo de ambiente remoto com LASTRO_GPU_UUID e GROOT_GGUF (g16f.env.exemplo), relativo a home remota
#   G16F_ENVELOPE_REMOTO envelope do Strata (janela-gpu-strata.sh), relativo a home remota
# Passos: (1) confere CONGELADO.sha256 localmente; (2) copia SO o que o CONGELADO.sha256 lista (lista de transporte derivada dele; inclui a pasta da unidade, fontes e testes do moe-rt, fixtures e dependencias de include_*; compila-g16f.sh compila la, sem GPU) para a copia do repositorio no computador da 5090 (tar por ssh, sobrescreve so
# arquivos dessa pasta, nao apaga nada); (3) preflight SEM GPU; (4) so se OK, o envelope do Strata roda janela-g16f.sh janela (teto 1060 s: 1000 do roteiro, o maximo aceito, mais folga);
# (5) traz o log saneado e as tabelas para resultado-<carimbo>/ (pasta nova; os logs brutos ficam la). INICIO e FIM sao impressos para o aviso ao coordenador;
# conferir depois que o Strata voltou (active, saude). Nunca repete sozinho: uma execucao por carimbo.
set -u; set -C
#LANCA-FUNC-INICIO
pretest_valido() {  # $1 = pasta do resultado: o comprovante do pretest tem de estar COMPLETO (cabecalho, estado, rc, seguranca, veredito, marcador final, hash igual ao da tabela coletada e a tabela presente com 1 ref + 1 B); qualquer falta = invalido
  local v="$1/validade-pretest-g16f.txt" t="$1/g16f.requests.tsv" kv
  [ -f "$v" ] && [ -f "$t" ] || return 1
  [ "$(sed -n 1p "$v")" = "G16F-PRETEST v1" ] || return 1
  [ "$(tail -n 1 "$v")" = "FIM-VALIDADE" ] || return 1
  for kv in estado=VALIDA rc=0 seguranca=OK veredito=VALIDO; do [ "$(grep -cx "$kv" "$v")" = 1 ] || return 1; done
  [ "$(grep -c '^requests_sha256=' "$v")" = 1 ] && [ "$(grep -cx "requests_sha256=$(sha256sum "$t" | cut -d' ' -f1)" "$v")" = 1 ] || return 1
  [ "$(awk 'END {print NR}' "$t")" = 3 ] || return 1
}
validade_completa() {  # $1 = pasta do resultado da janela completa: a validade existe, tem o cabecalho e o marcador final (ausente/truncada = a unidade PARA e vai ao exec; mesma classe do analisador rodado a mao)
  local v="$1/validade-g16f.txt"
  [ -f "$v" ] && [ "$(sed -n 1p "$v")" = "G16F-VALIDADE v1" ] && [ "$(tail -n 1 "$v")" = "FIM-VALIDADE" ]
}
seguranca_ok() {  # $1 = pasta do resultado da janela completa: a validade esta completa E traz seguranca=OK; senao a unidade PARA e vai ao exec (nao e decisao)
  validade_completa "$1" && [ "$(grep -cx 'seguranca=OK' "$1/validade-g16f.txt")" = 1 ]
}
#LANCA-FUNC-FIM
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
LOCAL_ENV=${G16F_LOCAL_ENV:-$HOME/.config/lastro/g16f-local.env}
[ -r "$LOCAL_ENV" ] || [ -n "${G16F_LOCAL_ENV:-}" ] || LOCAL_ENV=$HOME/.config/lastro/b-local.env   # sem g16f-local.env, reaproveita o b-local.env (mesmo computador, mesmo envelope)
MODO=janela
JANELA_ARG=janela; ENVELOPE_TETO=1060; PREFIXO_RESULT=resultado; TETO_JANELA=
while [ $# -gt 0 ]; do case "$1" in --so-preflight) MODO=preflight;; --dry-run) MODO=dry;; --pretest) JANELA_ARG=pretest; ENVELOPE_TETO=660; TETO_JANELA=600; PREFIXO_RESULT=resultado-pretest;; *) echo "uso: lanca-g16f.sh [--so-preflight | --dry-run | --pretest]" >&2; exit 2;; esac; shift; done
[ "$MODO" = dry ] || [ -z "${LASTRO_G16F_TESTE+x}${LASTRO_VIGIA_KILL+x}" ] || { echo "RECUSADO: LASTRO_G16F_TESTE e LASTRO_VIGIA_KILL sao ganchos de teste do vigia e nao podem estar definidas no ambiente do lancador real (rc 2; o ssh nao e o controle, este e)" >&2; exit 2; }
[ -r "$LOCAL_ENV" ] || { echo "RECUSADO: arquivo local de ambiente ilegivel (G16F_LOCAL_ENV, modelo em g16f-local.env.exemplo)" >&2; exit 2; }
# shellcheck disable=SC1090
source "$LOCAL_ENV"
[ "$MODO" = dry ] || [ -z "${LASTRO_G16F_TESTE+x}${LASTRO_VIGIA_KILL+x}" ] || { echo "RECUSADO: o arquivo local de ambiente definiu LASTRO_G16F_TESTE ou LASTRO_VIGIA_KILL (ganchos de teste do vigia; rc 2 antes do primeiro ssh, fora do --dry-run)" >&2; exit 2; }   # review 316: the same guard AGAIN after the local env file is loaded (it can export them)
# o b-local.env da unidade B define B_SSH_ALVO etc.: vale como padrao dos G16F_*
for v in SSH_ALVO RAIZ_REMOTA ENV_REMOTO ENVELOPE_REMOTO; do eval ": \"\${G16F_$v:=\${B_$v:-}}\""; done
for v in G16F_SSH_ALVO G16F_RAIZ_REMOTA G16F_ENV_REMOTO G16F_ENVELOPE_REMOTO; do [ -n "${!v:-}" ] || { echo "RECUSADO: falta $v no arquivo local" >&2; exit 2; }; done
for v in G16F_RAIZ_REMOTA G16F_ENV_REMOTO G16F_ENVELOPE_REMOTO; do case "${!v}" in /*|*..*|*" "*|*"'"*) echo "RECUSADO: $v deve ser caminho relativo simples a home remota" >&2; exit 2;; esac; done
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere localmente" >&2; exit 2; }
CARIMBO=$(date +%Y%m%d-%H%M%S)
EXEC_ID="$CARIMBO-$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')"   # review 315: the run id (stamp + 64 random bits): handed to the window (written in its validity) and to the analyzer, the proof that a validity is of THIS run (rc 3 of the envelope is ambiguous by design)
SAIDA_REMOTA="$G16F_RAIZ_REMOTA/saida/g16f-$CARIMBO"
REM_ROT="\$HOME/$G16F_RAIZ_REMOTA/lastro-rust/qual-runs/$PASTA/janela-g16f.sh"
REM_ENV="G16F_ENV=\$HOME/$G16F_ENV_REMOTO G16F_SAIDA=\$HOME/$SAIDA_REMOTA G16F_EXECUCAO=$EXEC_ID${TETO_JANELA:+ G16F_TETO=$TETO_JANELA}"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "$G16F_SSH_ALVO")
echo "copiando $PASTA para o computador da 5090 (sem apagar nada)"
# a lista de transporte e DERIVADA do CONGELADO.sha256 (cada entrada do manifesto vai no pacote, mais o proprio manifesto, que o compila-g16f.sh e a janela conferem la): nada de lista paralela a manter
LISTA=$({ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA/CONGELADO.sha256"; })
[ "$(printf '%s\n' "$LISTA" | wc -l)" -ge 20 ] || { echo "RECUSADO: lista de transporte derivada do CONGELADO.sha256 curta demais" >&2; exit 2; }
( cd "$RAIZ" && printf '%s\n' "$LISTA" | tar -cf - -T - ) | "${SSH[@]}" "mkdir -p \$HOME/$G16F_RAIZ_REMOTA/lastro-rust \$HOME/$G16F_RAIZ_REMOTA/saida && tar -C \$HOME/$G16F_RAIZ_REMOTA/lastro-rust -xmf -" || { echo "falha ao copiar" >&2; exit 1; }
echo "compilando g16f_integra e rodando os testes puros (sem GPU) no computador da 5090 (sem GPU, fora do envelope; o Strata continua no ar)"
[ "$MODO" != dry ] || echo "(dry-run: a compilacao remota tambem roda, e so o envelope usa --dry-run)"
"${SSH[@]}" "env G16F_ENV=\$HOME/$G16F_ENV_REMOTO \$HOME/$G16F_RAIZ_REMOTA/lastro-rust/qual-runs/$PASTA/compila-g16f.sh"; rc=$?
echo "compilacao rc=$rc"
[ $rc = 0 ] || exit $rc
echo "preflight (sem GPU)"
"${SSH[@]}" "env $REM_ENV $REM_ROT preflight"; rc=$?
echo "preflight rc=$rc"
[ $rc = 0 ] || exit $rc
[ "$MODO" != preflight ] || exit 0
if [ "$MODO" = dry ]; then
  "${SSH[@]}" "\$HOME/$G16F_ENVELOPE_REMOTO --dry-run --teto $ENVELOPE_TETO -- env $REM_ENV $REM_ROT $JANELA_ARG"; exit $?
fi
echo "INICIO $(date +%T) (avisar o coordenador; o Strata sera parado pelo envelope)"
"${SSH[@]}" "\$HOME/$G16F_ENVELOPE_REMOTO --teto $ENVELOPE_TETO -- env $REM_ENV $REM_ROT $JANELA_ARG"; rc=$?
echo "FIM $(date +%T) rc=$rc (avisar o coordenador; ele confere que o Strata voltou: active e saude)"
DEST="$AQUI/$PREFIXO_RESULT-$CARIMBO"
mkdir "$DEST" || exit 1
# .preflight-ok e o comprovante do preflight (escrito ANTES da janela): o analisador o le junto com a validade (so hashes: a identidade do GGUF entra como hash, nunca o caminho)
"${SSH[@]}" "cd \$HOME/$SAIDA_REMOTA && tar -cf - .preflight-ok preflight-g16f.log janela-g16f.log pretest-g16f.log g16f.requests.tsv validade-g16f.txt validade-pretest-g16f.txt 2>/dev/null" | tar -C "$DEST" -xf - || echo "aviso: nao consegui trazer tudo (ver a pasta remota de saida)" >&2
# todos os arquivos trazidos, inclusive o comprovante (que nao leva o caminho do GGUF, so o hash da identidade)
if grep -Eqs 'GPU-[0-9a-fA-F]{8}|[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|/home/|/Users/' "$DEST"/* "$DEST"/.preflight-ok; then echo "ATENCAO: o log trazido tem dado pessoal (UUID, IP ou caminho de home); NAO publicar nem commitar, revisar a mao" >&2; fi
echo "resultado em: $DEST"
if [ "$JANELA_ARG" = pretest ]; then   # the pretest decides NOTHING: no analyzer; the verdict is only whether the fused path ran valid (rc of the window + validade-pretest-g16f.txt)
  if [ $rc = 0 ] && pretest_valido "$DEST"; then echo "PRETEST: VALIDO (so validade; nada disto e dado de decisao)"; else echo "PRETEST: INVALIDO (rc=$rc): PARE a unidade e reporte ao exec; nao e NENHUM nem SEM PROVA de decisao"; [ $rc != 0 ] || rc=3; fi
  exit $rc
fi
if ! validade_completa "$DEST"; then   # review 313: a missing/truncated validity is the same class as a safety failure, here and in the hand-run analyzer
  echo "STOPS THE UNIT (report to exec): validity missing or incomplete (window rc=$rc): a janela nao deixou a validade completa (cabecalho e marcador final); nenhum pedido do A/B vale; o analisador NAO foi chamado; isto nao e SEM PROVA de decisao"
  echo "window rc=$rc; STOPS THE UNIT: validity missing or incomplete" > "$DEST/lanca-rc.txt"
  exit 4
fi
if ! seguranca_ok "$DEST"; then   # the safety stage failed or did not finish: an infrastructure/implementation failure that STOPS the unit (CRITERIO.md 6); no A/B request counts, the analyzer is NOT called, there is no `DECISAO:` line
  echo "STOPS THE UNIT (report to exec): safety stage != OK (window rc=$rc): a etapa de seguranca da janela falhou ou nao concluiu; nenhum pedido do A/B vale; o analisador NAO foi chamado; isto nao e SEM PROVA de decisao"
  echo "window rc=$rc; STOPS THE UNIT: safety stage != OK" > "$DEST/lanca-rc.txt"
  exit 4
fi
# review 315, one text: the envelope rc reaches the analyzer, which classifies it AFTER a complete validity with the safety OK: 0 goes on; 5 or 6 (the service restore failed after the command ran, rc 0) keep the decision and print `ATENCAO: envelope rc N (restauracao do servico), decisao mantida`; 4, 124, 130, 137, 143 are `DECISAO: SEM PROVA` (rc 3) before any statistics; any other rc (255 of the ssh, 2, 3, unknown) STOPS THE UNIT (rc 4, no DECISAO: envelope rc N unexpected, check remote, collect again); a MISSING voucher stops the unit before all of that, an unreadable table is SEM PROVA after it
python3 -I "$AQUI/analisa-g16f.py" --envelope-rc "$rc" --run-id "$EXEC_ID" "$DEST" > "$DEST/analise.txt" 2>&1; arc=$?
tail -6 "$DEST/analise.txt" | grep -v '^ATENCAO: envelope rc '   # the attention line is printed ONCE, below (the tail could cut it)
ATENCAO=$(grep -m1 '^ATENCAO: envelope rc ' "$DEST/analise.txt")   # review 315: repeated here and in lanca-rc.txt
[ -z "$ATENCAO" ] || echo "$ATENCAO"
# the launcher exits with the ANALYZER's rc whenever it ran (0 = a decision, 3 = SEM PROVA, 4 = the unit stops); the original window/envelope rc stays in the text and in lanca-rc.txt (classification: the comment above)
echo "analyzer rc=$arc window rc=$rc (0 = a decision was reached; 3 = SEM PROVA; 4 = the unit stops)"
echo "analyzer rc=$arc window rc=$rc" > "$DEST/lanca-rc.txt"
[ -z "$ATENCAO" ] || echo "$ATENCAO" >> "$DEST/lanca-rc.txt"
exit $arc
