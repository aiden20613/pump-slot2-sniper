#!/bin/bash
# Follow-up queue (Aiden's call): C retrains stay at 2 seeds (11, 22); B gets seeds 33 and 44. The leak gate uses Bsh only
# (Csh dropped to save ~1 h). Kills the queued Csh job when it starts; starts B:33 / B:44 whenever fewer than 2 wf.py run.
cd /root/aiden-bot/research/nonsol-exits
PY=/root/skadoosh-pump/.venv/bin/python
RULES=tp30_sl20_300,tp50_sl30_300,tp100_sl60_120,tp100_sl60_300,$($PY -c "import json; print(','.join(json.load(open('retrain3.json'))['retrain3']))")
Q="33 44"
while true; do
  for p in $(ps -eo pid,args | grep "wf.py tp30_sl20_30 Csh" | grep -v grep | awk '{print $1}'); do kill $p; echo "killed Csh $p $(date -u)"; sleep 10; done
  n=$(ps -eo args | grep -c '^/root/skadoosh-pump/.venv/bin/python wf.py')
  if [ "$n" -lt 2 ] && [ -n "$Q" ]; then
    s=${Q%% *}; Q=$(echo $Q | sed "s/^$s *//")
    echo "start B $s $(date -u)"
    (NTHREADS=2 /usr/bin/time -f "%e s wall, peak RSS %M KB" $PY wf.py $RULES B $s > logs/wf_B_$s.log 2>&1; echo "B $s done $(date -u)") &
    sleep 60
  fi
  if [ -z "$Q" ] && [ "$(ps -eo args | grep -c '^/root/skadoosh-pump/.venv/bin/python wf.py')" -eq 0 ]; then break; fi
  sleep 20
done
wait
echo done > retrain_B3344.done
