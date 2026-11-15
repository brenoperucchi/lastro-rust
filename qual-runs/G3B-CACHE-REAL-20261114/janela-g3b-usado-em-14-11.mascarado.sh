#!/usr/bin/env bash
# Janela da 3080 Ti para o teste de GPU do G3b. Uma execucao, teto de 1200 s, sem repeticao.
set -u; set -C
UUID=<UUID>
BIN=<HOME>/.cache/lastro-g0-target/release/deps/cache_experts-2ea68e2fc66782f5
LOG=<HOME>/Devs/lastro-rust/qual-runs/G3B-CACHE-REAL-20261114/resultado-gpu-20261114.log
ALTEROU=0
restaura() { local rc=$?; if [ "$ALTEROU" = 1 ]; then ALTEROU=0; systemctl --user start voxtype; e=$(systemctl --user is-active voxtype 2>/dev/null); echo "voxtype religado: $e" | tee -a "$LOG"; [ "$e" = active ] || rc=5; fi; exit $rc; }
[ "$(nvidia-smi -i $UUID --query-gpu=power.limit --format=csv,noheader)" = "370.00 W" ] || { echo "potencia errada"; exit 2; }
outros=$(nvidia-smi -i $UUID --query-compute-apps=name --format=csv,noheader | grep -vc '/usr/bin/voxtype')
[ "$outros" = 0 ] || { echo "GPU ocupada por outro processo"; exit 2; }
INI=$(systemctl --user is-active voxtype 2>/dev/null); case $INI in active|inactive) ;; *) echo "voxtype ilegivel"; exit 2;; esac
: > "$LOG" || exit 2
if [ "$INI" = active ]; then ALTEROU=1; trap restaura EXIT; systemctl --user stop voxtype || exit 4; sleep 3; [ "$(systemctl --user is-active voxtype 2>/dev/null)" = inactive ] || { echo "voxtype nao parou" | tee -a "$LOG"; exit 4; }; fi
echo "inicio $(date +%T) voxtype inicial=$INI" | tee -a "$LOG"
sha256sum qual-runs/G3B-CACHE-REAL-20261114/CRITERIO.md 2>/dev/null | tee -a "$LOG"
cd <HOME>/Devs/lastro-rust/rust/moe-rt && . <HOME>/.cache/lastro-testes/env-g1.sh
CUDA_VISIBLE_DEVICES=$UUID LASTRO_GPU_TESTES=1 LASTRO_EXIGE_MODELOS=1 TMPDIR=<HOME>/.cache/lastro-testes timeout -k 10 1200 "$BIN" --ignored --nocapture --test-threads=1 >> "$LOG" 2>&1
rc=$?; echo "teste rc=$rc fim $(date +%T)" | tee -a "$LOG"; exit $rc
