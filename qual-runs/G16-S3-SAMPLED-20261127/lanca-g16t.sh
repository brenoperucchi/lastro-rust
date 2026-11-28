#!/usr/bin/env bash
# Lanca a janela dos eventos CUDA por kernel do S3 (LASTRO_EVENT_PROFILE, vias ref, sem, com e fila, com LASTRO_ENCADEIA=on) no computador da 5090, a partir DESTE computador. Uso:
#   lanca-g16t.sh [--so-preflight | --dry-run | --pretest]      (as opcoes combinam: --pretest --dry-run; sem opcao: preflight + janela dentro do envelope + traz o resultado; --pretest: o PRE-TESTE de overhead (p2, 10 passos, vias ref, sem e com, 7 pedidos, envelope de 460 s) e o veredito GO ou NO-GO do analisador; a janela inteira so roda depois de um GO, como segunda execucao com novo carimbo)
# Variaveis (arquivo LOCAL fora do git; padrao ~/.config/lastro/g16t-local.env, ou G16T_LOCAL_ENV; modelo em g16t-local.env.exemplo):
#   G16T_SSH_ALVO        alias/nome que o ssh resolve (o nome real nunca entra no repositorio)
#   G16T_RAIZ_REMOTA     pasta do preparo, relativa a home remota (a mesma da G5: contem lastro-rust/)
#   G16T_ENV_REMOTO      arquivo de ambiente remoto com LASTRO_GPU_UUID e GROOT_GGUF (g16t.env.exemplo), relativo a home remota
#   G16T_ENVELOPE_REMOTO envelope do Strata (janela-gpu-strata.sh), relativo a home remota
# Passos: (1) confere CONGELADO.sha256 localmente; (2) copia SO o que o CONGELADO.sha256 lista (lista de transporte derivada dele; inclui a pasta da unidade, fontes e testes do moe-rt, fixtures e dependencias de include_*; compila-g16t.sh compila la, sem GPU) para a copia do repositorio no computador da 5090 (tar por ssh, sobrescreve so
# arquivos dessa pasta, nao apaga nada); (3) preflight SEM GPU; (4) so se OK, o envelope do Strata roda janela-g16t.sh janela (teto 1060 s: 1000 do roteiro, o maximo aceito, mais folga);
# (5) traz o log saneado e as tabelas para resultado-<carimbo>/ (pasta nova; os logs brutos ficam la). INICIO e FIM sao impressos para o aviso ao coordenador;
# conferir depois que o Strata voltou (active, saude). Nunca repete sozinho: uma execucao por carimbo.
set -u; set -C
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
LOCAL_ENV=${G16T_LOCAL_ENV:-$HOME/.config/lastro/g16t-local.env}
[ -r "$LOCAL_ENV" ] || [ -n "${G16T_LOCAL_ENV:-}" ] || LOCAL_ENV=$HOME/.config/lastro/b-local.env   # sem g16t-local.env, reaproveita o b-local.env (mesmo computador, mesmo envelope)
MODO=janela
JANELA_ARG=janela; ENVELOPE_TETO=1060; PREFIXO_RESULT=resultado
GO_RECORD=
while [ $# -gt 0 ]; do case "$1" in --so-preflight) MODO=preflight;; --dry-run) MODO=dry;; --pretest) JANELA_ARG=pretest; ENVELOPE_TETO=460; PREFIXO_RESULT=resultado-pretest;; --go-record) shift; GO_RECORD=${1:-};; *) echo "uso: lanca-g16t.sh [--so-preflight | --dry-run | --pretest | --go-record <pasta-do-pretest ou go-g16t.txt>]" >&2; exit 2;; esac; shift; done
[ -r "$LOCAL_ENV" ] || { echo "RECUSADO: arquivo local de ambiente ilegivel (G16T_LOCAL_ENV, modelo em g16t-local.env.exemplo)" >&2; exit 2; }
# shellcheck disable=SC1090
source "$LOCAL_ENV"
# o b-local.env da unidade B define B_SSH_ALVO etc.: vale como padrao dos G16T_*
for v in SSH_ALVO RAIZ_REMOTA ENV_REMOTO ENVELOPE_REMOTO; do eval ": \"\${G16T_$v:=\${B_$v:-}}\""; done
for v in G16T_SSH_ALVO G16T_RAIZ_REMOTA G16T_ENV_REMOTO G16T_ENVELOPE_REMOTO; do [ -n "${!v:-}" ] || { echo "RECUSADO: falta $v no arquivo local" >&2; exit 2; }; done
for v in G16T_RAIZ_REMOTA G16T_ENV_REMOTO G16T_ENVELOPE_REMOTO; do case "${!v}" in /*|*..*|*" "*|*"'"*) echo "RECUSADO: $v deve ser caminho relativo simples a home remota" >&2; exit 2;; esac; done
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere localmente" >&2; exit 2; }
# a janela COMPLETA so sai com o registro de GO de um pre-teste desta versao congelada (CRITERIO.md 6A): ausente, NO-GO, ilegivel ou de outra versao recusa AQUI, antes de copiar, compilar ou chamar o envelope
GO_FILE=
if [ "$JANELA_ARG" = janela ] && [ "$MODO" != preflight ]; then
  [ -n "$GO_RECORD" ] || { echo "RECUSADO: a janela completa exige --go-record <pasta-do-pretest ou go-g16t.txt> (rode antes lanca-g16t.sh --pretest)" >&2; exit 2; }
  if [ -d "$GO_RECORD" ]; then GO_FILE="$GO_RECORD/go-g16t.txt"; else GO_FILE=$GO_RECORD; fi
  python3 -I "$AQUI/analisa-g16t.py" go-check "$GO_RECORD" --require-tables || { echo "RECUSADO: o registro de GO do pre-teste nao vale para esta versao (go-check)" >&2; exit 2; }
fi
CARIMBO=$(date +%Y%m%d-%H%M%S)
SAIDA_REMOTA="$G16T_RAIZ_REMOTA/saida/g16t-$CARIMBO"
REM_ROT="\$HOME/$G16T_RAIZ_REMOTA/lastro-rust/qual-runs/$PASTA/janela-g16t.sh"
REM_ENV="G16T_ENV=\$HOME/$G16T_ENV_REMOTO G16T_SAIDA=\$HOME/$SAIDA_REMOTA"
[ -z "$GO_FILE" ] || REM_ENV="$REM_ENV G16T_GO_RECORD=\$HOME/$SAIDA_REMOTA/go-g16t.txt"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "$G16T_SSH_ALVO")
echo "copiando $PASTA para o computador da 5090 (sem apagar nada)"
# a lista de transporte e DERIVADA do CONGELADO.sha256 (cada entrada do manifesto vai no pacote, mais o proprio manifesto, que o compila-g16t.sh e a janela conferem la): nada de lista paralela a manter
LISTA=$({ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA/CONGELADO.sha256"; })
[ "$(printf '%s\n' "$LISTA" | wc -l)" -ge 20 ] || { echo "RECUSADO: lista de transporte derivada do CONGELADO.sha256 curta demais" >&2; exit 2; }
( cd "$RAIZ" && printf '%s\n' "$LISTA" | tar -cf - -T - ) | "${SSH[@]}" "mkdir -p \$HOME/$G16T_RAIZ_REMOTA/lastro-rust \$HOME/$G16T_RAIZ_REMOTA/saida && tar -C \$HOME/$G16T_RAIZ_REMOTA/lastro-rust -xmf -" || { echo "falha ao copiar" >&2; exit 1; }
echo "compilando g16t_integra e rodando os testes puros (sem GPU) no computador da 5090 (sem GPU, fora do envelope; o Strata continua no ar)"
[ "$MODO" != dry ] || echo "(dry-run: a compilacao remota tambem roda, e so o envelope usa --dry-run)"
"${SSH[@]}" "env G16T_ENV=\$HOME/$G16T_ENV_REMOTO \$HOME/$G16T_RAIZ_REMOTA/lastro-rust/qual-runs/$PASTA/compila-g16t.sh"; rc=$?
echo "compilacao rc=$rc"
[ $rc = 0 ] || exit $rc
echo "preflight (sem GPU)"
"${SSH[@]}" "env $REM_ENV $REM_ROT preflight"; rc=$?
echo "preflight rc=$rc"
[ $rc = 0 ] || exit $rc
[ "$MODO" != preflight ] || exit 0
if [ -n "$GO_FILE" ]; then   # o registro vai para a pasta de saida (nova) criada pelo preflight; o roteiro da janela o confere de novo contra os binarios
  "${SSH[@]}" "cat > \$HOME/$SAIDA_REMOTA/go-g16t.txt" < "$GO_FILE" || { echo "falha ao copiar o registro de GO" >&2; exit 1; }
  # os tres hashes de binario do registro contra os do preflight remoto (.preflight-ok, linhas 3 a 5), AINDA com o Strata no ar e ANTES do envelope (revisao 306); o roteiro confere de novo dentro do envelope
  REM_BINS=$("${SSH[@]}" "sed -n 3,5p \$HOME/$SAIDA_REMOTA/.preflight-ok") || { echo "RECUSADO: could not read the binary hashes of the remote preflight; the envelope was NOT called, Strata is untouched" >&2; exit 2; }
  REC_BINS=$(for k in integra encadeia separa; do sed -n "s/^bin_${k}_sha256=//p" "$GO_FILE"; done)
  [ -n "$REC_BINS" ] && [ "$REM_BINS" = "$REC_BINS" ] || { echo "RECUSADO: the binaries of the remote preflight differ from the GO record (g16t_integra, encadeia_gpu, g16t_separa_gpu); the envelope was NOT called, Strata is untouched" >&2; exit 2; }
fi
if [ "$MODO" = dry ]; then
  "${SSH[@]}" "\$HOME/$G16T_ENVELOPE_REMOTO --dry-run --teto $ENVELOPE_TETO -- env $REM_ENV $REM_ROT $JANELA_ARG"; exit $?
fi
echo "INICIO $(date +%T) (avisar o coordenador; o Strata sera parado pelo envelope)"
"${SSH[@]}" "\$HOME/$G16T_ENVELOPE_REMOTO --teto $ENVELOPE_TETO -- env $REM_ENV $REM_ROT $JANELA_ARG"; rc=$?
echo "FIM $(date +%T) rc=$rc (avisar o coordenador; ele confere que o Strata voltou: active e saude)"
DEST="$AQUI/$PREFIXO_RESULT-$CARIMBO"
mkdir "$DEST" || exit 1
"${SSH[@]}" "cd \$HOME/$SAIDA_REMOTA && tar -cf - preflight-g16t.log janela-g16t.log g16t.resumo.tsv g16t.passos.tsv g16t.seg.tsv g16t.evt.tsv validade-g16t.txt 2>/dev/null" | tar -C "$DEST" -xf - || echo "aviso: nao consegui trazer tudo (ver a pasta remota de saida)" >&2
if grep -Eqs 'GPU-[0-9a-fA-F]{8}|[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|/home/|/Users/' "$DEST"/*.log; then echo "ATENCAO: o log trazido tem dado pessoal (UUID, IP ou caminho de home); NAO publicar nem commitar, revisar a mao" >&2; fi
echo "resultado em: $DEST"
if [ "$JANELA_ARG" = pretest ]; then   # o veredito do pre-teste: GO (grava go-g16t.txt na pasta) ou NO-GO; o rc do analisador vale: NO-GO sai com rc != 0
  python3 "$AQUI/analisa-g16t.py" "$DEST/g16t" > "$DEST/analise-pretest.txt" 2>&1; arc=$?
  tail -3 "$DEST/analise-pretest.txt"
  [ $rc != 0 ] || rc=$arc
  echo "pretest analyzer rc=$arc (go-g16t.txt only on GO)"
fi
exit $rc
