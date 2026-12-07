#!/bin/bash
# cut the facgate scope to 300%/6G for 00:40-01:05 UTC (workers 3-4 already pause 00:20-01:05)
now=$(date -u +%s); t1=$(date -u -d "tomorrow 00:40" +%s); [ $(date -u +%H) -eq 00 ] && t1=$(date -u -d "today 00:40" +%s)
sleep $((t1-now)); systemctl set-property --runtime facgate-wf2.scope CPUQuota=300% MemoryMax=6G; echo "cut $(date -u)"
sleep 1500; systemctl set-property --runtime facgate-wf2.scope CPUQuota=600% MemoryMax=10G; echo "restored $(date -u)"
