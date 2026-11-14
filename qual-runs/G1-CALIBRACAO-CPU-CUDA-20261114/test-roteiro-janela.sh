#!/usr/bin/env bash
# Testa o roda-calibracao-janela.sh SEM GPU e SEM tocar no voxtype real: nvidia-smi, systemctl e g1-dump sao falsos (G1CAL_TESTE=1).
# O g1-dump falso copia (hardlinks) o dump CPU de referencia e, fora do -ngl 0, perturba uma camada para dar ruido conhecido.
# Uso (variaveis do env-exemplo.sh): GROOT_GGUF (so o tamanho e lido), G1_SAIDA (com g1-p1 e g1-p2), LASTRO_REF_BUILD_CUDA (so binarios, leitura); TMPDIR numa pasta do mesmo disco de G1_SAIDA.
set -u
AQUI=$(cd "$(dirname "$0")" && pwd)
source "$AQUI/../G1-REFERENCIA-20261114/g1-comum.sh"; exige GROOT_GGUF G1_SAIDA LASTRO_REF_BUILD_CUDA TMPDIR
T=$(mktemp -d -p "$TMPDIR" g1cal-teste.XXXXXX) || exit 2
ok=0; falha=0
chk() { if [ "$2" = "$3" ]; then ok=$((ok+1)); else falha=$((falha+1)); echo "FALHOU: $1 (esperava $3, deu $2)"; fi; }
tem() { grep -q -- "$2" "$1" 2> /dev/null; echo $?; }   # 0 = contem
UUID=GPU-00000000-0000-0000-0000-000000000000
mkdir -p "$T/bin" "$T/fake"
cat > "$T/bin/nvidia-smi" <<'E'
#!/usr/bin/env bash
F=${FAKE:?}; a="$*"
case "$a" in
  *" -L"*|"-L") echo "GPU 0: NVIDIA GeForce RTX 3080 Ti (UUID: GPU-00000000-0000-0000-0000-000000000000)";;
  *power.limit*) cat "$F/power" 2>/dev/null || echo "370.00 W";;
  *query-compute-apps*) cat "$F/apps" 2>/dev/null;;
  *memory.used*timestamp*|*timestamp*) echo "timestamp, memory.used [MiB], utilization.gpu [%], power.draw [W]"; echo "t, 570 MiB, 0 %, 30 W"; sleep 30;;
  *--query-gpu=memory.used*) cat "$F/mem" 2>/dev/null || echo 10;;
  *pmon*) echo "# gpu pid type sm mem"; sleep 30;;
  *) echo "NVIDIA GeForce RTX 3080 Ti, 595.0, 12288 MiB";;
esac
E
cat > "$T/bin/systemctl" <<'E'
#!/usr/bin/env bash
F=${FAKE:?}; echo "$*" >> "$F/calls"
case "$*" in
  *is-active*) s=$(cat "$F/vox"); echo "$s"; [ "$s" = active ];;
  *stop*) [ -e "$F/stop_falha" ] && exit 1; echo inactive > "$F/vox";;
  *start*) [ -e "$F/start_falha" ] && exit 1; [ -e "$F/start_fica" ] || echo active > "$F/vox";;
esac
E
cat > "$T/bin/g1-dump" <<'E'
#!/usr/bin/env bash
F=${FAKE:?}; REFS=${G1_SAIDA:?}
while [ $# -gt 0 ]; do case $1 in --g1-dir) D=$2; shift;; -ngl) NGL=$2; shift;; --g1-forca) FORCA=$2; shift;; esac; shift; done
N=$(basename "$D"); echo "$N ngl=$NGL forca=${FORCA:-}" >> "$F/dump_calls"; echo "$N vox=$(cat "$F/vox")" >> "$F/dump_estado"
[ -e "$F/dump_hang" ] && sleep 30
[ -e "$F/dump_rc_$N" ] && exit "$(cat "$F/dump_rc_$N")"
case $N in *p2*) P=g1-p2;; *) P=g1-p1;; esac
mkdir -p "$D" && cp -al "$REFS/$P/." "$D/" || exit 1
python3 -I - "$D" "$NGL" "$N" "$F" <<'P'
import sys,os,numpy as np
d,ngl,n,F=sys.argv[1:5]
def troca(nome,fn):
    p=os.path.join(d,nome+'.raw'); a=np.frombuffer(open(p,'rb').read(),'<f4').copy(); fn(a); t=p+'.tmp'; open(t,'wb').write(a.tobytes()); os.replace(t,p)   # nunca escreve no arquivo com hardlink
if int(ngl)>0:
    troca('s0-l_out-35',lambda a:a.__setitem__(3,a[3]+np.float32(1e-3)))
    if n.endswith('-rep') and os.path.exists(F+'/naodet'): troca('s1-l_out-31',lambda a:a.__setitem__(0,a[0]+np.float32(1e-4)))
if int(ngl)==0 and os.path.exists(F+'/gate_dif'): troca('s0-l_out-5',lambda a:a.__setitem__(0,a[0]+np.float32(1e-6)))
if int(ngl)>0 and os.path.exists(F+'/dump_nan'): troca('s1-l_out-33',lambda a:a.__setitem__(2,np.nan))
if int(ngl)>0 and os.path.exists(F+'/cpu_dif'): troca('s0-l_out-3',lambda a:a.__setitem__(0,a[0]+np.float32(1e-6)))
P
E
chmod +x "$T/bin/"*
# env comum de uma janela de teste; cada caso usa pastas proprias
novo() { # nome -> prepara $T/<nome>/{fake,logs,saida,lock}
  mkdir -p "$T/$1/fake"; echo "${2:-active}" > "$T/$1/fake/vox"; : > "$T/$1/fake/calls"
}
roda() { # nome [args do roteiro...]  (variaveis extras via env do chamador)
  local n=$1; shift
  FAKE="$T/$n/fake" G1CAL_TESTE=1 NVIDIA_SMI="$T/bin/nvidia-smi" SYSTEMCTL="$T/bin/systemctl" G1CAL_DUMP_BIN="$T/bin/g1-dump" \
  G1CAL_SAIDA="$T/$n/saida" G1CAL_LOGS="$T/$n/logs" G1CAL_LOCK="$T/$n/lock" "$ROTEIRO" "$@" > "$T/$n/stdout" 2>&1
}
ROTEIRO=$AQUI/roda-calibracao-janela.sh

# 1. seco: tudo confere, nao para o voxtype, nao chama o dumper, nao cria logs nem dumps
novo seco; roda seco --seco; chk "seco rc" $? 0
chk "seco nao chamou stop/start" "$(grep -c -E 'stop|start' "$T/seco/fake/calls")" 0
[ ! -e "$T/seco/fake/dump_calls" ]; chk "seco nao chamou o dumper" $? 0
[ ! -e "$T/seco/logs" ]; chk "seco nao criou logs" $? 0
chk "seco imprime o plano" "$(tem "$T/seco/stdout" 'ngl16-p2')" 0
# 2. recusas antes de tocar
novo pot; echo "300.00 W" > "$T/pot/fake/power"; roda pot --seco; chk "potencia errada recusa" $? 2; chk "potencia: mensagem" "$(tem "$T/pot/stdout" 'power.limit')" 0
novo ocup; echo "1234, /usr/bin/chrome" > "$T/ocup/fake/apps"; roda ocup --seco; chk "GPU ocupada recusa" $? 2; chk "ocupada: mensagem" "$(tem "$T/ocup/stdout" 'alem do voxtype')" 0
novo vox1; echo "658566, /usr/bin/voxtype" > "$T/vox1/fake/apps"; roda vox1 --seco; chk "so o voxtype na GPU passa" $? 0
novo semaval; FAKE="$T/semaval/fake" G1CAL_SAIDA="$T/semaval/s" G1CAL_LOGS="$T/semaval/l" G1CAL_LOCK="$T/semaval/k" "$ROTEIRO" > "$T/semaval/stdout" 2>&1; chk "sem G1CAL_AUTORIZADO recusa" $? 2
novo falso; NVIDIA_SMI=x FAKE="$T/falso/fake" G1CAL_AUTORIZADO=1 G1CAL_SAIDA="$T/falso/s" G1CAL_LOGS="$T/falso/l" G1CAL_LOCK="$T/falso/k" "$ROTEIRO" --seco > "$T/falso/stdout" 2>&1; chk "binario falso fora de teste recusa" $? 2
# CRITERIO.sha256: uma copia da pasta com o criterio alterado
mkdir -p "$T/arv/G1-CALIBRACAO-CPU-CUDA-20261114"; ln -s "$AQUI/../G1-REFERENCIA-20261114" "$T/arv/G1-REFERENCIA-20261114"
cp "$AQUI/"*.sh "$AQUI/"*.py "$AQUI/"*.txt "$AQUI/CRITERIO.sha256" "$AQUI/BINARIOS-CUDA.sha256" "$T/arv/G1-CALIBRACAO-CPU-CUDA-20261114/" 2> /dev/null
echo "alterado depois do congelamento" >> "$T/arv/G1-CALIBRACAO-CPU-CUDA-20261114/criterio.txt"
novo crit; ROTEIRO=$T/arv/G1-CALIBRACAO-CPU-CUDA-20261114/roda-calibracao-janela.sh roda crit --seco; chk "criterio alterado recusa" $? 2; chk "criterio: mensagem" "$(tem "$T/crit/stdout" 'CRITERIO.sha256 nao confere')" 0
ROTEIRO=$AQUI/roda-calibracao-janela.sh
# lock ocupado
novo lock; ( exec 201>> "$T/lock/lock"; flock -n 201 && sleep 6 ) & sleep 1; roda lock --seco; chk "lock ocupado recusa" $? 2; wait
# 3. janela completa (falsa), voxtype ativo: para, roda, religa; ruido conhecido; determinismo
novo cheia; roda cheia; chk "janela completa rc" $? 0
chk "voxtype inactive em TODA chamada do dumper" "$(grep -c 'vox=inactive' "$T/cheia/fake/dump_estado")" 4
chk "voxtype religado ao fim" "$(cat "$T/cheia/fake/vox")" active
chk "ordem: stop antes do primeiro dumper e start depois" "$(grep -E 'stop|start' "$T/cheia/fake/calls" | tr '\n' ' ')" "--user stop voxtype --user start voxtype "
chk "4 execucoes obrigatorias" "$(wc -l < "$T/cheia/fake/dump_calls")" 4
chk "p2 so no ngl16" "$(grep -c 'ngl16-p2 ngl=16' "$T/cheia/fake/dump_calls")" 1
chk "forca so fora do portao" "$(grep -c 'forca=.*ids.txt' "$T/cheia/fake/dump_calls")" 3
chk "resumo da janela" "$(tem "$T/cheia/logs/RESULTADO-janela.txt" 'janela: COMPLETA')" 0
chk "analise gravada" "$(ls "$T/cheia/logs/analise" | tr '\n' ' ')" "RESULTADO.md resultado.tsv "
chk "ruido > 0 na camada 35" "$(tem "$T/cheia/logs/analise/RESULTADO.md" '| 35 | 0.00')" 0
chk "determinismo identico" "$(tem "$T/cheia/logs/analise/RESULTADO.md" 'IDENTICO bit a bit')" 0
chk "dumps fora do git na pasta pedida" "$(ls "$T/cheia/saida" | tr '\n' ' ')" "g1cal-ngl0-p1 g1cal-ngl16-p1 g1cal-ngl16-p1-rep g1cal-ngl16-p2 "
chk "referencia nao foi alterada (hardlink)" "$(cd "$G1_SAIDA/g1-p1" && LC_ALL=C find . -type f ! -name ids.txt -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)" "$(awk '$1=="p1"{print $2}' "$AQUI/../G1-REFERENCIA-20261114/resultados/digests.txt")"
# nova rodada na mesma pasta de logs: recusa (sem repeticao)
roda cheia; chk "reuso da pasta de logs recusa" $? 2
# com extra
novo extra; roda extra --com-extra; chk "com extra rc" $? 0; chk "extra executou 5" "$(wc -l < "$T/extra/fake/dump_calls")" 5
# nao deterministico entra no ruido oficial
novo naodet; : > "$T/naodet/fake/naodet"; roda naodet; chk "nao determinismo ainda completa (rc 0)" $? 0; chk "determinismo diferente registrado" "$(tem "$T/naodet/logs/analise/RESULTADO.md" 'DIFERENTE em')" 0
chk "oficial inclui a repeticao" "$(tem "$T/naodet/logs/analise/RESULTADO.md" 'Ruido oficial (maximo sobre): ngl16-p1, ngl16-p2, ngl16-p1-rep')" 0
# voxtype ja parado: continua parado, sem start
novo vparado inactive; roda vparado; chk "voxtype parado: rc" $? 0; chk "voxtype parado: nao chamou stop/start" "$(grep -c -E 'stop|start' "$T/vparado/fake/calls")" 0; chk "voxtype continua inactive" "$(cat "$T/vparado/fake/vox")" inactive
# 4. falhas
novo gate; : > "$T/gate/fake/gate_dif"; roda gate; chk "portao diferente: REPROVA 3" $? 3; chk "portao: so 1 execucao (nada depois)" "$(wc -l < "$T/gate/fake/dump_calls")" 1; chk "portao: voxtype religado" "$(cat "$T/gate/fake/vox")" active; chk "portao: mensagem" "$(tem "$T/gate/logs/RESULTADO-janela.txt" 'portao: -ngl 0 diferente')" 0
novo tmo; : > "$T/tmo/fake/dump_hang"; G1CAL_TETO_RUN=2 roda tmo; chk "tempo estourado: REPROVA 3" $? 3; chk "tempo: 1 execucao" "$(wc -l < "$T/tmo/fake/dump_calls")" 1; chk "tempo: voxtype religado" "$(cat "$T/tmo/fake/vox")" active
novo rc7; echo 7 > "$T/rc7/fake/dump_rc_g1cal-ngl16-p1"; roda rc7; chk "dumper falha: SEM PROVA 4" $? 4; chk "rc7: parou apos a falha (2 execucoes)" "$(wc -l < "$T/rc7/fake/dump_calls")" 2
novo nan; : > "$T/nan/fake/dump_nan"; roda nan; chk "NaN: REPROVA 3" $? 3; chk "NaN: nomeia o tensor" "$(tem "$T/nan/stdout" 's1-l_out-33')" 0
novo cpudif; : > "$T/cpudif/fake/cpu_dif"; roda cpudif; chk "CPU diferente: REPROVA 3" $? 3; chk "CPU diferente: mensagem" "$(tem "$T/cpudif/stdout" 'CPU-NAO-IDENTICO')" 0
novo stopf; : > "$T/stopf/fake/stop_falha"; roda stopf; chk "stop falha: recusa 2" $? 2; [ ! -e "$T/stopf/fake/dump_calls" ]; chk "stop falha: dumper nunca chamado" $? 0
novo startf; : > "$T/startf/fake/start_falha"; roda startf; chk "start falha: codigo 5" $? 5
novo fica; : > "$T/fica/fake/start_fica"; roda fica; chk "voxtype nao ativa apos start: codigo 5" $? 5
novo ocup2; echo "999, /usr/bin/outro" > "$T/ocup2/fake/apps"; roda ocup2; chk "GPU ocupada na janela real: recusa 2" $? 2; [ ! -e "$T/ocup2/fake/dump_calls" ] && [ "$(cat "$T/ocup2/fake/vox")" = active ]; chk "ocupada: nada tocado" $? 0
novo teto; G1CAL_TETO_JANELA=1 roda teto; chk "teto da janela esgotado: sem execucao => SEM PROVA 4" $? 4
# o RE do roteiro e o da rodada 2 do G-1
RE1=$(grep -o "RE='[^']*'" "$AQUI/roda-calibracao-janela.sh" | head -n 1 | cut -d"'" -f2); RE2=$(grep -o "G1_RE:-'[^']*'" "$AQUI/../G1-REFERENCIA-20261114/g1-rodada2.sh" | cut -d"'" -f2)
chk "RE igual ao da rodada 2 do G-1" "$([ -n "$RE1" ] && [ "$RE1" = "$RE2" ] && echo sim)" sim
# limpeza sem rm recursivo: apaga so o que o teste criou (hardlinks e a propria arvore) dentro da pasta mktemp
case $T in "$TMPDIR"/g1cal-teste.*) find "$T" -mindepth 1 -delete 2> /dev/null; find "$T" -mindepth 1 -delete 2> /dev/null; rmdir "$T" 2> /dev/null;; esac
echo "ok=$ok falha=$falha"; [ "$falha" -eq 0 ]
