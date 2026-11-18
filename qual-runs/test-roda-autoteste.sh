#!/usr/bin/env bash
# Prova: o wrapper usa base fora do /tmp, entrega TMPDIR dentro dela, apaga o que criou (sucesso, falha e TERM) e nao deixa pasta nova, inclusive numa suite antiga que vazava.
set -u
D=$(cd "$(dirname "$0")" && pwd -P)
W="$D/roda-autoteste.sh"
PAI=$(mktemp -d -p /home/brenoperucchi/.cache tbase.XXXXXX) || exit 2
PN=${PAI##*/}
export LASTRO_TMP_TESTES="$PAI/base"
N=0; F=0
ok(){ N=$((N+1)); echo "ok $*"; }; ko(){ N=$((N+1)); F=$((F+1)); echo "FALHA $*"; }
conta(){ find "$PAI/base" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l; }
fim(){ case "$PN" in tbase.??????) cd /home/brenoperucchi/.cache && find -- "$PN" -delete;; esac; }
trap fim EXIT
SAI=$("$W" bash -c 'python3 -I -c "import tempfile;print(tempfile.gettempdir())"; d=$(mktemp -d); echo x > "$d/a"; echo "$d"'); rc=$?
[ $rc = 0 ] && ok "rc 0" || ko "rc $rc"
case "$SAI" in *"$PAI/base/rodada."*) ok "TMPDIR e mktemp caem na base fora do /tmp";; *) ko "TMPDIR fora da base: $SAI";; esac
[ "$(conta)" = 0 ] && ok "nada sobra apos sucesso" || ko "sobrou $(conta)"
"$W" bash -c 'mktemp -d >/dev/null; exit 7'; rc=$?
[ $rc = 7 ] && ok "propaga rc 7" || ko "rc $rc"
[ "$(conta)" = 0 ] && ok "nada sobra apos falha" || ko "sobrou $(conta)"
"$W" bash -c 'mktemp -d >/dev/null; sleep 30' & P=$!
for i in $(seq 1 50); do [ "$(conta)" != 0 ] && break; sleep 0.1; done
kill -TERM $P; wait $P 2>/dev/null
[ "$(conta)" = 0 ] && ok "nada sobra apos TERM" || ko "sobrou $(conta) apos TERM"
LASTRO_TMP_TESTES=/tmp/x "$W" true 2>/dev/null; [ $? = 2 ] && ok "recusa base em /tmp" || ko "aceitou /tmp"
LASTRO_TMP_TESTES=relativo "$W" true 2>/dev/null; [ $? = 2 ] && ok "recusa base relativa" || ko "aceitou relativa"
"$W" 2>/dev/null; [ $? = 2 ] && ok "sem comando recusa" || ko "sem comando"
A=$(ls /tmp | wc -l)
"$W" bash "$D/G8-GEMV-V2-20261115/test-janela-g8.sh" >/dev/null 2>&1; rc=$?
B=$(ls /tmp | wc -l)
[ "$B" -le "$A" ] && ok "suite do G8 sob o wrapper: /tmp nao cresceu ($A -> $B), rc $rc" || ko "/tmp cresceu $A -> $B"
[ "$(conta)" = 0 ] && ok "nada sobra na base apos a suite" || ko "base com $(conta)"
echo "total $N, falhas $F"; [ $F = 0 ]
