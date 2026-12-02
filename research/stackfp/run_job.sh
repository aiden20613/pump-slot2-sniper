#!/bin/bash
# usage: run_job.sh CPU MEM NT MODEL ID [MODEL ID ...]  -> one capped scope per (MODEL ID) job, run in parallel; waits for all
cd /root/aiden-bot/research/stackfp
CPU=$1; MEM=$2; NT=$3; shift 3
while [ $# -ge 2 ]; do
  systemd-run --scope --quiet -p CPUQuota=$CPU -p MemoryMax=$MEM nice -n 19 env NT=$NT OMP_NUM_THREADS=$NT \
    /root/skadoosh-pump/.venv/bin/python wf.py $1 $2 >> logs/wf_$1_$2.log 2>&1 &
  shift 2
done
wait
echo all done
