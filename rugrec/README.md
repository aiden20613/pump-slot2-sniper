# aiden-rugrec: log-only recorder of launch data that can't be fetched later

Research only (rug study step 1, `research/rugstudy/report.md` section 4, "record live"). **No trading, no wallet, no
transactions, no change to aiden-live / aiden-paper / pump-feed.** It records the data that can't be fetched later: metadata
JSON and image, links as they were at launch, creator funding and token moves in the first seconds.

```
pm2 start /root/aiden-bot/ecosystem.config.js --only aiden-rugrec && pm2 save     start
pm2 stop aiden-rugrec                                                             stop (pm2 delete aiden-rugrec && pm2 save: remove)
tail -f /root/aiden-bot/logs/aiden-rugrec.log                                     log + STATUS line every 10 min
.venv-rugrec/bin/python rugrec/recorder.py --replay <relay-HH.ndjson.gz>          offline parse check (no HTTP/RPC)
.venv-rugrec/bin/python rugrec/check.py [DAY] [SINCE_EPOCH]                       per-key peak rate, availability by 0.35/2/5 s, samples
```

Runs as `systemd-run --scope -p CPUQuota=50% -p MemoryMax=1G nice -n 19 .venv-rugrec/bin/python rugrec/recorder.py`
(venv `/root/aiden-bot/.venv-rugrec`: Python 3.12 + Pillow for the dHash).

## Feed source, and why reading it is safe

It reads `/root/pump-feed/data/feed.sock` as one more client, like the ~26 bots already on it. From pump-feed's README and
`src/relay.rs` / `src/main.rs`: every line goes to every connected client (`Clients::broadcast`), and a slow client is never
waited for. Its unsent bytes go to a per-client backlog, and it is cut off at 512 MB. A client is written first only if its
command line has a `live` word. This one has no such word (pump-feed logs it as "bot connected", not "live bot"), so it sits at
the end of the list and adds no delay to the live bots. The reader thread does only regex work on each line (~50 lines/s, lag
p50 ~0.3 ms), so no backlog builds up. Nothing in pump-feed is configured, restarted or written to.

## What it records (`/root/aiden-bot/data-rugrec/<UTC day>/*.jsonl`, append-only, day dirs gzipped after 00:05 UTC)

| file | when | rows |
|---|---|---|
| `creates.jsonl` | every launch, at its CreateEvent | mint, name, symbol, uri, creator, user (fee payer), bonding_curve, slot, ts, recv_us, sig |
| `slot1.jsonl` | every launch, at the first feed line of slot create+2 (fallback 2.5 s) | real SOL in the curve after slot +1 (`rsr1_sol`), trades/buys/buyers in slots 0-1, dev buy, `busy` (>= 8 SOL) |
| `meta.jsonl` | every launch, right at create (busy is known only ~0.35-0.8 s later) | JSON fields (description, twitter, telegram, website, image URL, keys), image sha256 + 64-bit dHash + size/type/dims, every fetch's host, `t_req_s` (s after pump-feed received the create), latency, error. A JSON that fails (404/403: upload not there yet) is fetched once more at +2.5 s (`attempt` 2) |
| `images.jsonl` | busy launches whose image is < 50 KB | image bytes (base64) + sha256. Larger images: hashes only |
| `funding.jsonl` | busy launches, at the slot-1 decision | creator trace (getSignaturesForAddress limit 20 + up to 3 getTransaction of the newest prior txs until a SOL inflow >= 0.01 SOL): funder, amount, s before create, how found (system transfer / balance delta), creator's last-tx age and prior count. If the creator has no history and the fee payer differs (launch tools), the payer is traced too. Funder vs an in-memory 24-h index of creators (warmed from this recorder's own files at start): earlier launches / busy launches by the funder, creators it funded before. Retries at +4 s / +15 s while nothing is visible yet at `confirmed` (`attempt`, `final`) |
| `moves.jsonl` | busy launches, rounds at slot ~2 (one retry 0.8 s later if the mint shows no sigs yet), +5 s, +30 s | `kind: round`: getSignaturesForAddress(mint, 1000) counts (new / failed / curve = seen on the feed / non-curve, truncated). `kind: tx`: getTransaction of non-curve successful sigs, oldest first: SPL transfers (src/dst owner, accounts, authority, amount), ATA creations (wallet, payer), closes, burns, SOL transfers, programs, per-owner token deltas, slot_rel. Cap 10 RPC calls per coin for moves |

Every RPC/HTTP row carries `t_req_s` (seconds after pump-feed received the create) and `lat_ms`. That shows what is
available by 0.35 s / 2 s / 5 s.

## RPC budget and safety

- Keys: `secrets/helius_free2.key` and `helius_free3.key` only (read inside the process, never printed, masked in errors).
  The viewer's key is left for the viewer and backfills. Never the bot's `.env` key or pump-feed's.
- At most 3 req/s per key (`RUGREC_RATE`). Per-key 429 back-off of 2, 4 … 64 s, reset on success.
- Bounded queues: the RPC queue holds 60 jobs and the HTTP queue 200. A full queue or a job > 15 s stale is dropped and logged
  (`DROP …`, counted in STATUS).
  Metadata HTTP is plain gateway traffic (≤ 6 req/s overall; pinata, then filebase for IPFS CIDs). ipfs.io answers 403 here.
- Disk warning in the log above 2 GB (`RUGREC_DISK_WARN`).

STATUS line (every 10 min): launches, busy, metadata OK % (image OK %), funding OK % (funder found %), moves rounds OK %, tx
rows (transfers / ATAs / closes), RPC calls/min per key, 429s, errors, drops, feed lag, queues, CPU %, RSS, disk.

## Caveats

- `getSignaturesForAddress` is `confirmed` at best: at slot 2 a fresh mint often shows nothing yet (hence the 0.8-s retry),
  and a creator funded seconds before the create may show no history yet (hence the funding retries).
- A busy mint has > 1000 sigs by +5 / +30 s (mostly failed snipes), so those rounds see only the newest 1000 (`truncated`).
  With the 10-call cap only part of the non-curve txs are fetched; the sig list is kept (`noncurve`, first 300 per round as [sig, slot_rel]; their tx contents can be backfilled later, the
  live value is when they were visible). Curve txs flagged `curve_xf` go first. Most non-curve txs are bots' ATA creations.
- The funder is the biggest inflow among the newest 3 prior txs. An older funding behind several outflows is missed
  (`creator_trace.txs` shows what was checked).
- The busy definition uses the last TradeEvent of slots 0-1 seen on the feed before slot +2 (processed commitment).
