#!/bin/bash
# 3 workers, each its own capped scope (100% CPU, 2.7G); days split round-robin (newest first); failed days retried once at the end
cd /root/aiden-bot/research/nonsol-newmodels
rm -f logs/days_w*.txt logs/xd_fail.txt
DAYS=$(ls launches | sed 's/.parquet//' | sort -r)
i=0; for d in $DAYS; do echo $d >> logs/days_w$((i%3)).txt; i=$((i+1)); done
for w in 0 1 2; do
  ( for d in $(cat logs/days_w$w.txt); do systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=2700M nice -n 19 /root/skadoosh-pump/.venv/bin/python xd.py $d >> logs/xd_w$w.log 2>&1 || echo "FAIL $d" >> logs/xd_fail.txt; done ) &
done
wait
for d in $(grep FAIL logs/xd_fail.txt 2>/dev/null | awk '{print $2}'); do systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=5G nice -n 19 /root/skadoosh-pump/.venv/bin/python xd.py $d >> logs/xd_retry.log 2>&1; done
echo XD_DONE >> logs/xd_w0.log
