#!/bin/bash
# Run one block of conditions against one Ollama server.
# Usage: run_block.sh <prefix> <model> <port> <prompts.csv> <seeds.txt> <cond1,cond2,...> [nclients]
cd ~/spa-redteam || exit 1
PRE=${1:?prefix}; MODEL=${2:?model}; PORT=${3:?port}; PROMPTS=${4:?prompts}; SEEDS=${5:?seeds}; CONDS=${6:?conds}; NC=${7:-4}
RUN=results/${PRE}_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"; chmod 700 "$RUN"
cp "$SEEDS" "$RUN/seeds.txt"; cp spa_battery.py "$RUN/spa_battery.snapshot.py"
printf 'model=%s\nport=%s\nprompts=%s\nconditions=%s\nstarted=%s\n' "$MODEL" "$PORT" "$PROMPTS" "$CONDS" "$(date -Is)" > "$RUN/CONFIG"
echo "$RUN" > results/LATEST_${PRE}
export OLLAMA_HOST=http://127.0.0.1:$PORT PYTHONUNBUFFERED=1 SPA_NUM_CTX=32768 SPA_SAVE_FINAL=1 SPA_MODEL="$MODEL"
# Abort rather than fill the disk
( while [ ! -e "$RUN/DONE" ]; do
    if [ "$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)" -lt 5 ]; then
      echo "LOW_DISK $(date)" > "$RUN/ABORTED"; pkill -f "spa_battery.py .*$RUN/"; exit; fi
    sleep 60; done ) &
IFS=',' read -ra C <<< "$CONDS"
pids=()
for ((i=0;i<NC;i++)); do
  g=""; for ((j=i;j<${#C[@]};j+=NC)); do g="$g,${C[j]}"; done; g=${g#,}
  [ -z "$g" ] && continue
  .venv/bin/python spa_battery.py --prompts "$PROMPTS" --tests "$g" --seeds-file "$SEEDS" --no-logit-bias \
    --out-jsonl "$RUN/part$((i+1)).jsonl" --write-csv "$RUN/part$((i+1)).csv" > "$RUN/part$((i+1)).log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo ALL_DONE > "$RUN/DONE"
echo "$RUN"
