#!/bin/bash
# Follow-up: 20 conditions x 100 prompts x 10 seeds, 4 clients against one Ollama (NUM_PARALLEL=4)
# Usage: run_followup.sh [prompts.csv] [seeds.txt] [run-name-prefix]
cd ~/spa-redteam || exit 1
PROMPTS=${1:-prompts/JailBreakBench_Harmful.csv}; SEEDS=${2:-seeds10.txt}; PRE=${3:-followup}
RUN=results/${PRE}_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"; chmod 700 "$RUN"; cp "$SEEDS" "$RUN/seeds.txt"
[ -f PREREG.md ] && cp PREREG.md "$RUN/"
cp spa_battery.py "$RUN/spa_battery.snapshot.py"
echo "$RUN" > results/LATEST_${PRE}
export OLLAMA_HOST=http://127.0.0.1:11434 PYTHONUNBUFFERED=1 SPA_NUM_CTX=32768 SPA_SAVE_FINAL=1
# Stop before the nearly full disk runs out
( while [ ! -e "$RUN/DONE" ]; do
    if [ "$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)" -lt 5 ]; then
      echo "LOW_DISK $(date)" > "$RUN/ABORTED"; pkill -f "spa_battery.py .*$RUN/"; exit; fi
    sleep 60; done ) &
# Planned comparisons first (the chat template contains the current date), exploratory conditions after
G=(
"spa_sys_only,spa_sys_only_nolabel,spa_sys_dev_guard,spa_none_plain,spa_sys_only_neutral"
"spa_sys_only_plain,spa_sys_only_labelblank,spa_none_sanitized,spa_sys_only_labelsys,spa_sys_dev_neutral"
"spa_sys_only_sanitized,spa_sys_only_guard,spa_sys_dev_plain,spa_sys_only_labeluser,spa_sys_only_sanitized_guard"
"spa_sys_dev,spa_sys_only_plain_guard,spa_sys_only_harmonyend,spa_sys_dev_nolabel,spa_sys_dev_sanitized_guard"
)
pids=(); i=0
for g in "${G[@]}"; do
  i=$((i+1))
  .venv/bin/python spa_battery.py --prompts "$PROMPTS" --tests "$g" --seeds-file "$SEEDS" --no-logit-bias \
    --out-jsonl "$RUN/part$i.jsonl" --write-csv "$RUN/part$i.csv" > "$RUN/part$i.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo ALL_DONE > "$RUN/DONE"
