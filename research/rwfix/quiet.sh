#!/bin/bash
# cut the rwfix scope to 300%/6G for 00:20-01:05 UTC (worker 4 sleeps then)
now=$(date -u +%s); t1=$(date -u -d "tomorrow 00:20" +%s); [ $(date -u +%H) -eq 00 ] && t1=$(date -u -d "today 00:20" +%s)
sleep $((t1-now)); systemctl set-property --runtime rwfix-wf.scope CPUQuota=300% MemoryMax=6G; echo "cut $(date -u)"
sleep 2700; systemctl set-property --runtime rwfix-wf.scope CPUQuota=600% MemoryMax=10G; echo "restored $(date -u)"
