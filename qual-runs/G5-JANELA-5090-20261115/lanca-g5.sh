#!/usr/bin/env bash
# Lanca a janela G5 no computador da 5090, a partir DESTE computador. Uso:
#   lanca-g5.sh [--so-preflight | --dry-run]      (sem opcao: preflight + janela dentro do envelope + traz o resultado)
# Variaveis (arquivo LOCAL fora do git; padrao ~/.config/lastro/g5-local.env, ou G5_LOCAL_ENV; modelo em g5-local.env.exemplo):
#   G5_SSH_ALVO        alias/nome que o ssh resolve (o nome real nunca entra no repositorio)
#   G5_RAIZ_REMOTA     pasta do preparo, relativa a home remota (contem lastro-rust/, llama.cpp/, llama-build-g4f-sm120/)
#   G5_ENV_REMOTO      arquivo de ambiente remoto com LASTRO_GPU_UUID e GROOT_GGUF (g5.env.exemplo), relativo a home remota
#   G5_ENVELOPE_REMOTO envelope do Strata (janela-gpu-strata.sh), relativo a home remota
# Passos: (1) confere CONGELADO.sha256 localmente; (2) copia a pasta da unidade para a copia do repositorio no computador da 5090 (tar por ssh, sobrescreve so
# arquivos dessa pasta, nao apaga nada); (3) preflight SEM GPU; (4) so se OK, o envelope do Strata roda janela-g5.sh janela (teto 2400 s: 2100 do roteiro mais 300 de folga);
# (5) traz o log saneado e as tabelas para resultado-<carimbo>/ (pasta nova; os logs brutos ficam la). INICIO e FIM sao impressos para o aviso ao coordenador;
# conferir depois que o Strata voltou (active, saude). Nunca repete sozinho: uma execucao por carimbo.
set -u; set -C
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
LOCAL_ENV=${G5_LOCAL_ENV:-$HOME/.config/lastro/g5-local.env}
MODO=janela
case "${1:-}" in --so-preflight) MODO=preflight;; --dry-run) MODO=dry;; "") ;; *) echo "uso: lanca-g5.sh [--so-preflight | --dry-run]" >&2; exit 2;; esac
[ -r "$LOCAL_ENV" ] || { echo "RECUSADO: arquivo local de ambiente ilegivel (G5_LOCAL_ENV, modelo em g5-local.env.exemplo)" >&2; exit 2; }
# shellcheck disable=SC1090
source "$LOCAL_ENV"
for v in G5_SSH_ALVO G5_RAIZ_REMOTA G5_ENV_REMOTO G5_ENVELOPE_REMOTO; do [ -n "${!v:-}" ] || { echo "RECUSADO: falta $v no arquivo local" >&2; exit 2; }; done
for v in G5_RAIZ_REMOTA G5_ENV_REMOTO G5_ENVELOPE_REMOTO; do case "${!v}" in /*|*..*|*" "*|*"'"*) echo "RECUSADO: $v deve ser caminho relativo simples a home remota" >&2; exit 2;; esac; done
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere localmente" >&2; exit 2; }
CARIMBO=$(date +%Y%m%d-%H%M%S)
SAIDA_REMOTA="$G5_RAIZ_REMOTA/saida/g5-$CARIMBO"
REM_ROT="\$HOME/$G5_RAIZ_REMOTA/lastro-rust/qual-runs/$PASTA/janela-g5.sh"
REM_ENV="G5_ENV=\$HOME/$G5_ENV_REMOTO G5_SAIDA=\$HOME/$SAIDA_REMOTA"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "$G5_SSH_ALVO")
echo "copiando $PASTA para o computador da 5090 (sem apagar nada)"
( cd "$RAIZ/qual-runs" && tar -cf - "$PASTA" ) | "${SSH[@]}" "mkdir -p \$HOME/$G5_RAIZ_REMOTA/lastro-rust/qual-runs \$HOME/$G5_RAIZ_REMOTA/saida && tar -C \$HOME/$G5_RAIZ_REMOTA/lastro-rust/qual-runs -xf -" || { echo "falha ao copiar" >&2; exit 1; }
echo "preflight (sem GPU)"
"${SSH[@]}" "env $REM_ENV $REM_ROT preflight"; rc=$?
echo "preflight rc=$rc"
[ $rc = 0 ] || exit $rc
[ "$MODO" != preflight ] || exit 0
if [ "$MODO" = dry ]; then
  "${SSH[@]}" "\$HOME/$G5_ENVELOPE_REMOTO --dry-run --teto 2400 -- env $REM_ENV $REM_ROT janela"; exit $?
fi
echo "INICIO $(date +%T) (avisar o coordenador; o Strata sera parado pelo envelope)"
"${SSH[@]}" "\$HOME/$G5_ENVELOPE_REMOTO --teto 2400 -- env $REM_ENV $REM_ROT janela"; rc=$?
echo "FIM $(date +%T) rc=$rc (avisar o coordenador; ele confere que o Strata voltou: active e saude)"
DEST="$AQUI/resultado-$CARIMBO"
mkdir "$DEST" || exit 1
"${SSH[@]}" "cd \$HOME/$SAIDA_REMOTA && tar -cf - preflight-g5.log janela-g5.log *.tsv 2>/dev/null" | tar -C "$DEST" -xf - || echo "aviso: nao consegui trazer tudo (ver a pasta remota de saida)" >&2
if grep -Eqs 'GPU-[0-9a-fA-F]{8}|[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|/home/|/Users/' "$DEST"/*.log; then echo "ATENCAO: o log trazido tem dado pessoal (UUID, IP ou caminho de home); NAO publicar nem commitar, revisar a mao" >&2; fi
echo "resultado em: $DEST"
exit $rc
