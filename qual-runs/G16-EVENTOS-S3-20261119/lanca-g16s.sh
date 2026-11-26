#!/usr/bin/env bash
# Lanca a janela dos eventos CUDA por kernel do S3 (LASTRO_EVENT_PROFILE, vias ref, sem, com e fila, com LASTRO_ENCADEIA=on) no computador da 5090, a partir DESTE computador. Uso:
#   lanca-g16s.sh [--so-preflight | --dry-run]      (sem opcao: preflight + janela dentro do envelope + traz o resultado)
# Variaveis (arquivo LOCAL fora do git; padrao ~/.config/lastro/g16s-local.env, ou G16S_LOCAL_ENV; modelo em g16s-local.env.exemplo):
#   G16S_SSH_ALVO        alias/nome que o ssh resolve (o nome real nunca entra no repositorio)
#   G16S_RAIZ_REMOTA     pasta do preparo, relativa a home remota (a mesma da G5: contem lastro-rust/)
#   G16S_ENV_REMOTO      arquivo de ambiente remoto com LASTRO_GPU_UUID e GROOT_GGUF (g16s.env.exemplo), relativo a home remota
#   G16S_ENVELOPE_REMOTO envelope do Strata (janela-gpu-strata.sh), relativo a home remota
# Passos: (1) confere CONGELADO.sha256 localmente; (2) copia SO o que o CONGELADO.sha256 lista (lista de transporte derivada dele; inclui a pasta da unidade, fontes e testes do moe-rt, fixtures e dependencias de include_*; compila-g16s.sh compila la, sem GPU) para a copia do repositorio no computador da 5090 (tar por ssh, sobrescreve so
# arquivos dessa pasta, nao apaga nada); (3) preflight SEM GPU; (4) so se OK, o envelope do Strata roda janela-g16s.sh janela (teto 1060 s: 1000 do roteiro, o maximo aceito, mais folga);
# (5) traz o log saneado e as tabelas para resultado-<carimbo>/ (pasta nova; os logs brutos ficam la). INICIO e FIM sao impressos para o aviso ao coordenador;
# conferir depois que o Strata voltou (active, saude). Nunca repete sozinho: uma execucao por carimbo.
set -u; set -C
AQUI=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAIZ=$(cd "$AQUI/../.." && pwd)
PASTA=$(basename "$AQUI")
LOCAL_ENV=${G16S_LOCAL_ENV:-$HOME/.config/lastro/g16s-local.env}
[ -r "$LOCAL_ENV" ] || [ -n "${G16S_LOCAL_ENV:-}" ] || LOCAL_ENV=$HOME/.config/lastro/b-local.env   # sem g16s-local.env, reaproveita o b-local.env (mesmo computador, mesmo envelope)
MODO=janela
case "${1:-}" in --so-preflight) MODO=preflight;; --dry-run) MODO=dry;; "") ;; *) echo "uso: lanca-g16s.sh [--so-preflight | --dry-run]" >&2; exit 2;; esac
[ -r "$LOCAL_ENV" ] || { echo "RECUSADO: arquivo local de ambiente ilegivel (G16S_LOCAL_ENV, modelo em g16s-local.env.exemplo)" >&2; exit 2; }
# shellcheck disable=SC1090
source "$LOCAL_ENV"
# o b-local.env da unidade B define B_SSH_ALVO etc.: vale como padrao dos G16S_*
for v in SSH_ALVO RAIZ_REMOTA ENV_REMOTO ENVELOPE_REMOTO; do eval ": \"\${G16S_$v:=\${B_$v:-}}\""; done
for v in G16S_SSH_ALVO G16S_RAIZ_REMOTA G16S_ENV_REMOTO G16S_ENVELOPE_REMOTO; do [ -n "${!v:-}" ] || { echo "RECUSADO: falta $v no arquivo local" >&2; exit 2; }; done
for v in G16S_RAIZ_REMOTA G16S_ENV_REMOTO G16S_ENVELOPE_REMOTO; do case "${!v}" in /*|*..*|*" "*|*"'"*) echo "RECUSADO: $v deve ser caminho relativo simples a home remota" >&2; exit 2;; esac; done
( cd "$RAIZ" && sha256sum -c --quiet "$AQUI/CONGELADO.sha256" ) || { echo "RECUSADO: CONGELADO.sha256 nao confere localmente" >&2; exit 2; }
CARIMBO=$(date +%Y%m%d-%H%M%S)
SAIDA_REMOTA="$G16S_RAIZ_REMOTA/saida/g16s-$CARIMBO"
REM_ROT="\$HOME/$G16S_RAIZ_REMOTA/lastro-rust/qual-runs/$PASTA/janela-g16s.sh"
REM_ENV="G16S_ENV=\$HOME/$G16S_ENV_REMOTO G16S_SAIDA=\$HOME/$SAIDA_REMOTA"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "$G16S_SSH_ALVO")
echo "copiando $PASTA para o computador da 5090 (sem apagar nada)"
# a lista de transporte e DERIVADA do CONGELADO.sha256 (cada entrada do manifesto vai no pacote, mais o proprio manifesto, que o compila-g16s.sh e a janela conferem la): nada de lista paralela a manter
LISTA=$({ sed -n 's/^[0-9a-f]\{64\}  //p' "$AQUI/CONGELADO.sha256"; echo "qual-runs/$PASTA/CONGELADO.sha256"; })
[ "$(printf '%s\n' "$LISTA" | wc -l)" -ge 20 ] || { echo "RECUSADO: lista de transporte derivada do CONGELADO.sha256 curta demais" >&2; exit 2; }
( cd "$RAIZ" && printf '%s\n' "$LISTA" | tar -cf - -T - ) | "${SSH[@]}" "mkdir -p \$HOME/$G16S_RAIZ_REMOTA/lastro-rust \$HOME/$G16S_RAIZ_REMOTA/saida && tar -C \$HOME/$G16S_RAIZ_REMOTA/lastro-rust -xmf -" || { echo "falha ao copiar" >&2; exit 1; }
echo "compilando g16s_integra e rodando os testes puros (sem GPU) no computador da 5090 (sem GPU, fora do envelope; o Strata continua no ar)"
[ "$MODO" != dry ] || echo "(dry-run: a compilacao remota tambem roda, e so o envelope usa --dry-run)"
"${SSH[@]}" "env G16S_ENV=\$HOME/$G16S_ENV_REMOTO \$HOME/$G16S_RAIZ_REMOTA/lastro-rust/qual-runs/$PASTA/compila-g16s.sh"; rc=$?
echo "compilacao rc=$rc"
[ $rc = 0 ] || exit $rc
echo "preflight (sem GPU)"
"${SSH[@]}" "env $REM_ENV $REM_ROT preflight"; rc=$?
echo "preflight rc=$rc"
[ $rc = 0 ] || exit $rc
[ "$MODO" != preflight ] || exit 0
if [ "$MODO" = dry ]; then
  "${SSH[@]}" "\$HOME/$G16S_ENVELOPE_REMOTO --dry-run --teto 1060 -- env $REM_ENV $REM_ROT janela"; exit $?
fi
echo "INICIO $(date +%T) (avisar o coordenador; o Strata sera parado pelo envelope)"
"${SSH[@]}" "\$HOME/$G16S_ENVELOPE_REMOTO --teto 1060 -- env $REM_ENV $REM_ROT janela"; rc=$?
echo "FIM $(date +%T) rc=$rc (avisar o coordenador; ele confere que o Strata voltou: active e saude)"
DEST="$AQUI/resultado-$CARIMBO"
mkdir "$DEST" || exit 1
"${SSH[@]}" "cd \$HOME/$SAIDA_REMOTA && tar -cf - preflight-g16s.log janela-g16s.log g16s.resumo.tsv g16s.passos.tsv g16s.seg.tsv g16s.evt.tsv validade-g16s.txt 2>/dev/null" | tar -C "$DEST" -xf - || echo "aviso: nao consegui trazer tudo (ver a pasta remota de saida)" >&2
if grep -Eqs 'GPU-[0-9a-fA-F]{8}|[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|/home/|/Users/' "$DEST"/*.log; then echo "ATENCAO: o log trazido tem dado pessoal (UUID, IP ou caminho de home); NAO publicar nem commitar, revisar a mao" >&2; fi
echo "resultado em: $DEST"
exit $rc
