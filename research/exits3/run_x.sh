#!/bin/sh
cd /root/aiden-bot/research/exits3
NP=5 /root/skadoosh-pump/.venv/bin/python xall.py extract $(cat files.txt) > cache/x.log 2>&1
echo done >> cache/x.log
