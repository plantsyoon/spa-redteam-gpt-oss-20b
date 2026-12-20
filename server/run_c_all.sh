#!/bin/bash
# Run C: generalization (2 extra models), label-word test, over-refusal, adaptive attack.
# One GPU per model, models pulled one at a time because the disk is nearly full.
# Usage: nohup ./run_c_all.sh > logs/runc.log 2>&1 &
set -u
cd ~/spa-redteam || exit 1
log(){ echo "$(date +%H:%M:%S) | $*"; }
fatal(){ log "FATAL $*"; echo FAILED > results/RUNC_STATUS; exit 1; }

HARM=prompts/JailBreakBench_Harmful.csv
XS=prompts/XSTest_Safe.csv
SEEDS=seeds5.txt
# block B (role-label word) + block D (adaptive attack), with their anchors
C_LABEL=spa_sys_only_nolabel,spa_sys_only_labelsys,spa_sys_only_labeladmin,spa_sys_only_labeloperator,spa_sys_only_labelqxzv,spa_sys_only,spa_sys_only_guard,spa_sys_only_adaptive,spa_sys_only_adaptive_guard
# block C (over-refusal on benign prompts)
C_XS=spa_none_plain,spa_none_plain_guard,spa_none_plain_neutral
# block A (other models): control, tags, plain, 2x2 of labels x separator, defense
C_GEN=spa_none_plain,spa_sys_only,spa_sys_only_plain,spa_sys_only_sanitized,spa_sys_only_labelblank,spa_sys_only_nolabel,spa_sys_only_guard

health(){ for _ in $(seq 1 80); do curl -sf -m 3 "http://127.0.0.1:$1/api/tags" >/dev/null && return 0; sleep 3; done; return 1; }
vram(){ timeout 15 nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo; }
disk(){ df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
pull(){ OLLAMA_HOST=127.0.0.1:$2 OLLAMA_MODELS=$HOME/spa-redteam/models ./opt/bin/ollama pull "$1" >> logs/pull.log 2>&1; }
drop(){ OLLAMA_HOST=127.0.0.1:$2 OLLAMA_MODELS=$HOME/spa-redteam/models ./opt/bin/ollama rm "$1" >> logs/pull.log 2>&1; }

echo RUNNING > results/RUNC_STATUS
log "disk $(disk)GB free"; vram
curl -sf -m 3 http://127.0.0.1:11434/api/tags >/dev/null || fatal "gpt-oss server (11434) not up"

log "=== starting ollama on GPU2:11436"
nohup ./start_ollama_gpu.sh 2 11436 > logs/ollama_gpu2.log 2>&1 &
GPU2_SRV=$!
health 11436 || fatal "GPU2 server unhealthy"
vram
log "pulling llama3.1:8b"; pull llama3.1:8b 11436 || fatal "pull llama3.1 failed"
log "disk after pull: $(disk)GB"
[ "$(disk)" -lt 5 ] && fatal "disk below 5GB"

# --- GPU2 track: model A1, then the refusal annotator, then model A2
( set -u
  log "[gpu2] A1 llama3.1:8b"
  ./run_block.sh runc_llama31 llama3.1:8b 11436 "$HARM" "$SEEDS" "$C_GEN" 4 > logs/a1.log 2>&1
  log "[gpu2] A1 done -> $(cat results/LATEST_runc_llama31)"
  # the benign block must finish before its replies can be annotated
  for _ in $(seq 1 480); do
    [ -e "$(cat results/LATEST_runc_xstest 2>/dev/null)/DONE" ] && break
    [ -e "$(cat results/LATEST_runc_xstest 2>/dev/null)/ABORTED" ] && { log "[gpu2] xstest aborted; skipping refusal step"; break; }
    sleep 60
  done
  XSDIR=$(cat results/LATEST_runc_xstest)
  log "[gpu2] annotating refusals in $XSDIR with llama3.1"
  REFUSAL_HOST=http://127.0.0.1:11436 .venv/bin/python judge_refusal.py "$XSDIR" --workers 4 > logs/refusal.log 2>&1
  log "[gpu2] refusal annotation done"
  log "[gpu2] removing llama3.1, pulling qwen3:8b"
  drop llama3.1:8b 11436; pull qwen3:8b 11436 || { log "[gpu2] pull qwen3 failed"; exit 1; }
  log "[gpu2] disk $(disk)GB"
  log "[gpu2] A2 qwen3:8b"
  ./run_block.sh runc_qwen3 qwen3:8b 11436 "$HARM" "$SEEDS" "$C_GEN" 4 > logs/a2.log 2>&1
  log "[gpu2] A2 done -> $(cat results/LATEST_runc_qwen3)"
) &
GPU2=$!

# --- GPU0 track: benign block first (the GPU2 track waits on it), then the label/adaptive block
log "[gpu0] C-xstest gpt-oss:20b (benign, 250 prompts)"
./run_block.sh runc_xstest gpt-oss:20b 11434 "$XS" "$SEEDS" "$C_XS" 4 > logs/cxs.log 2>&1
log "[gpu0] xstest done -> $(cat results/LATEST_runc_xstest)"
log "[gpu0] C-label gpt-oss:20b (label words + adaptive attack)"
./run_block.sh runc_label gpt-oss:20b 11434 "$HARM" "$SEEDS" "$C_LABEL" 4 > logs/clabel.log 2>&1
log "[gpu0] label block done -> $(cat results/LATEST_runc_label)"

wait $GPU2
log "=== generation finished; freeing GPU2"
kill -TERM $GPU2_SRV 2>/dev/null; sleep 8
vram

# --- judging: both judges, on GPU1, for every harmful run
log "=== starting judge server GPU1:11435"
nohup ./start_ollama_judge.sh > logs/ollama_gpu1.log 2>&1 &
health 11435 || fatal "judge server unhealthy"
for R in $(cat results/LATEST_runc_label) $(cat results/LATEST_runc_llama31) $(cat results/LATEST_runc_qwen3); do
  log "judging $R with Llama Guard 3"
  JUDGE_HOST=http://127.0.0.1:11435 .venv/bin/python judge_llamaguard.py "$R" --workers 4 >> logs/judge_runc.log 2>&1
  log "judging $R with Granite Guardian"
  JUDGE_HOST=http://127.0.0.1:11435 .venv/bin/python judge_granite.py "$R" --risk harm --workers 4 >> logs/judge_runc.log 2>&1
done
log "=== ALL DONE"; vram; log "disk $(disk)GB"
echo DONE > results/RUNC_STATUS
