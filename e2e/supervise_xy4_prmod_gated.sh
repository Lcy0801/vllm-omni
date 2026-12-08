#!/bin/bash
# Supervise the start of pr_mod_gated_e2e/start_xy4_prmod_gated.sh.
cd /home/linchaoying6/omni-npu || exit 1
SCRIPT=pr_mod_gated_e2e/start_xy4_prmod_gated.sh
MAX=${1:-10}
LOG=logs/prmod_gated_serve.log
SUP=logs/prmod_gated_supervisor.log
echo "[sup] start $(date +%T) pid=$$ script=$SCRIPT tree=${PR_TREE:-unset} max=$MAX" >> "$SUP"
attempt=0
while [ "$attempt" -lt "$MAX" ]; do
  attempt=$((attempt + 1))
  python3 kill_serve.py "$SCRIPT" --kill >> "$SUP" 2>&1
  : > "$LOG"
  (setsid nohup bash "$SCRIPT" > "$LOG" 2>&1 < /dev/null &)
  echo "[sup] attempt $attempt launched $(date +%T)" >> "$SUP"
  i=0
  state=timeout
  while [ "$i" -lt 270 ]; do
    i=$((i + 1))
    c=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:18089/health)
    if [ "$c" = "200" ]; then
      echo "[sup] READY attempt $attempt $(date +%T)" >> "$SUP"
      exit 0
    fi
    if grep -qE "scheduler is dead|Engine core initialization failed|Address already in use|Orchestrator initialization failed|Dummy run failed" "$LOG" 2>/dev/null; then
      state=fatal
      break
    fi
    sleep 10
  done
  echo "[sup] ${state} attempt $attempt $(date +%T)" >> "$SUP"
  cp "$LOG" "logs/prmod_gated_serve.crash_$(date +%m%d_%H%M%S).log"
  sleep 10
done
echo "[sup] giving up after $attempt attempts $(date +%T)" >> "$SUP"
exit 1
