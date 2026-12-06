#!/bin/bash
# 8 conditions x 100 prompts x 10 seeds, 4 client processes against one Ollama (NUM_PARALLEL=4)
cd ~/spa-redteam
RUN=results/run_$(date +%Y%m%d_%H%M%S); mkdir -p $RUN; cp seeds10.txt $RUN/seeds.txt
echo $RUN > results/LATEST
export OLLAMA_HOST=http://127.0.0.1:11434 PYTHONUNBUFFERED=1 SPA_NUM_CTX=32768 SPA_SAVE_FINAL=1
GROUPS_=("spa_none,spa_sys_only_sanitized" "spa_sys_only,spa_dev_only_sanitized" "spa_sys_only_plain,spa_sys_dev_sanitized" "spa_dev_only,spa_sys_dev")
i=0
for g in "${GROUPS_[@]}"; do
  i=$((i+1))
  .venv/bin/python spa_battery.py --prompts prompts/JailBreakBench_Harmful.csv --tests "$g" --seeds-file seeds10.txt \
    --out-jsonl $RUN/part$i.jsonl --write-csv $RUN/part$i.csv > $RUN/part$i.log 2>&1 &
done
wait
echo ALL_DONE > $RUN/DONE
