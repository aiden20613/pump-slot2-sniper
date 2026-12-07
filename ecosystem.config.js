// pm2 apps for aiden-paper (PAPER ONLY: no keys, no wallet, no transactions) and aiden-live (the live trader, DRY RUN
// unless armed: see LIVE_README.md; all its settings are in /root/aiden-bot/.env).
//
//   pm2 start /root/aiden-bot/ecosystem.config.js --only aiden-paper    the bot (state.bin v2 + catch-up from the frames, then live)
//   pm2 start /root/aiden-bot/ecosystem.config.js --only aiden-export   daily learner (learner/daily.sh) at 18:40 server time
//                                                                        (CST) = 00:40 UTC, just after pump-feed's UTC day is
//                                                                        complete; pm2 also runs it once right away
//   pm2 start /root/aiden-bot/ecosystem.config.js --only aiden-f1       nightly F1 model for aiden-live (learner/f1_daily.sh) at
//                                                                        18:42 server time, after aiden-export (it waits for it)
//   pm2 start /root/aiden-bot/ecosystem.config.js --only aiden-fac      nightly factory detector (learner/fac_daily.sh) at 18:52
//   pm2 start /root/aiden-bot/ecosystem.config.js --only aiden-rugrec   log-only launch recorder (rugrec/README.md)
//   pm2 logs aiden-paper | pm2 stop aiden-paper aiden-export | pm2 delete aiden-paper aiden-export
// Under daylight saving (CDT) 18:40 is 23:40 UTC: daily.py then waits until 00:40 UTC by itself.
const ROOT = "/root/aiden-bot";

module.exports = {
  apps: [
    {
      name: "aiden-paper",
      cwd: ROOT,
      script: `${ROOT}/target/release/aiden-paper`,
      args: [],
      interpreter: "none",
      autorestart: true,
      restart_delay: 5000,
      kill_timeout: 3000,
      max_memory_restart: "1G",
      out_file: `${ROOT}/logs/aiden-paper.log`,
      error_file: `${ROOT}/logs/aiden-paper.err.log`,
      time: true,
    },
    {
      // Replays pump-feed's recordings (resume from yesterday's state), trains base / template / shape / copy on days < LAST,
      // cutoffs from LAST, writes models-next/ and installs it into models/ (the bot hot-reloads meta.json).
      // Capped like every heavy job on this VPS: 4 cores, 8 GB, nice 19.
      name: "aiden-export",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=400%", "-p", "MemoryMax=8G", "/usr/bin/nice", "-n", "19",
             "/bin/bash", `${ROOT}/learner/daily.sh`],
      interpreter: "none",
      cron_restart: "40 18 * * *",
      autorestart: false,
      env: { OMP_NUM_THREADS: "4" },
      out_file: `${ROOT}/logs/aiden-export.log`,
      error_file: `${ROOT}/logs/aiden-export.err.log`,
      time: true,
    },
    {
      // F1 for aiden-live (LIVE_MODEL=f1): waits for aiden-export's LAST (models/meta.json last_day, launch table, no
      // daily.py running), trains F1 (fp + 16 fast rug-memory inputs) on days < LAST, cutoff q98 of LAST, installs
      // models-live/f1.txt + f1.json (aiden-live hot-reloads them). Reads pipeline/ and models/ only. Same caps as aiden-export.
      name: "aiden-f1",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=400%", "-p", "MemoryMax=8G", "/usr/bin/nice", "-n", "19",
             "/bin/bash", `${ROOT}/learner/f1_daily.sh`],
      interpreter: "none",
      cron_restart: "42 18 * * *",
      autorestart: false,
      env: { OMP_NUM_THREADS: "4" },
      out_file: `${ROOT}/logs/aiden-f1.log`,
      error_file: `${ROOT}/logs/aiden-f1.err.log`,
      time: true,
    },
    {
      // Nightly rug-factory model (learner/rug_daily.sh) for aiden-live RUG_MODEL=1: after aiden-f1, same caps.
      name: "aiden-rug",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=400%", "-p", "MemoryMax=8G", "/usr/bin/nice", "-n", "19",
             "/bin/bash", `${ROOT}/learner/rug_daily.sh`],
      interpreter: "none",
      cron_restart: "47 18 * * *",
      autorestart: false,
      env: { OMP_NUM_THREADS: "4" },
      out_file: `${ROOT}/logs/aiden-rug.log`,
      error_file: `${ROOT}/logs/aiden-rug.err.log`,
      time: true,
    },
    {
      // Nightly factory detector (learner/fac_daily.sh) for aiden-live FAC_MODEL=1 (and its fac_p shadow log): after aiden-f1
      // and aiden-rug, same caps. Incremental relay extraction into pipeline-fac/cache (~6 min, peak ~4.8 GB).
      name: "aiden-fac",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=400%", "-p", "MemoryMax=8G", "/usr/bin/nice", "-n", "19",
             "/bin/bash", `${ROOT}/learner/fac_daily.sh`],
      interpreter: "none",
      cron_restart: "52 18 * * *",
      autorestart: false,
      env: { OMP_NUM_THREADS: "4" },
      out_file: `${ROOT}/logs/aiden-fac.log`,
      error_file: `${ROOT}/logs/aiden-fac.err.log`,
      time: true,
    },
    {
      // Nightly F1FIX model (learner/f1fix_daily.sh) for aiden-live F1FIX_MODEL: after aiden-fac (it waits for the factory
      // model of LAST, whose cache it reads). ~2-3 min, peak ~4.7 GB.
      name: "aiden-f1fix",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=400%", "-p", "MemoryMax=8G", "/usr/bin/nice", "-n", "19",
             "/bin/bash", `${ROOT}/learner/f1fix_daily.sh`],
      interpreter: "none",
      cron_restart: "58 18 * * *",
      autorestart: false,
      env: { OMP_NUM_THREADS: "1" },
      out_file: `${ROOT}/logs/aiden-f1fix.log`,
      error_file: `${ROOT}/logs/aiden-f1fix.log`,
      merge_logs: true,
      time: true,
    },
    {
      // The LIVE trader (aiden-live, src/live/): same engine and decisions as aiden-paper. ALL its configuration is in
      // /root/aiden-bot/.env (root-owned, mode 600; see .env.example and LIVE_README.md). Ships in DRY RUN (LIVE_SEND=0
      // in .env): every transaction is built, signed and simulated, never sent. pm2 passes no settings to it.
      // The nightly aiden-export never restarts it (it hot-reloads models/meta.json).
      name: "aiden-live",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=100%", "-p", "MemoryMax=1G", "/usr/bin/nice", "-n", "5",
             `${ROOT}/target-live/release/aiden-live`],
      interpreter: "none",
      autorestart: true,
      restart_delay: 10000,
      kill_timeout: 5000,
      out_file: `${ROOT}/logs/aiden-live.log`,
      error_file: `${ROOT}/logs/aiden-live.err.log`,
      time: true,
    },
    {
      // The SECOND live trader (aiden-live-fp, research/live/FPLIVE_DEPLOY.md): the same aiden-live binary built in
      // target-fplive/, run with /root/aiden-bot/.env.fp (root, 600): the paper fp model alone (fp score >= models/meta.json
      // q98 cut, the paper's weather pause, flat 0.05 SOL, +30/-20/120 s, max 5 open), its OWN wallet
      // (secrets/live-fp-wallet.json), data-live-fp/, livectl-fp.sh. PREPARED, NOT STARTED: `pm2 start ecosystem.config.js
      // --only aiden-live-fp` only when Aiden says so (it starts in DRY RUN; real buys need LIVE_SEND=1 + his phrase).
      name: "aiden-live-fp",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=100%", "-p", "MemoryMax=1G", "/usr/bin/nice", "-n", "5",
             `${ROOT}/target-fplive/release/aiden-live`, "--env", `${ROOT}/.env.fp`],
      interpreter: "none",
      autorestart: true,
      restart_delay: 10000,
      kill_timeout: 5000,
      out_file: `${ROOT}/logs/aiden-live-fp.log`,
      error_file: `${ROOT}/logs/aiden-live-fp.err.log`,
      time: true,
    },
    {
      // The whale-ride live trader (aiden-live-whale, research/live/WHALE_DEPLOY.md): the aiden-live binary built in
      // target-whale/, run with /root/aiden-bot/.env.whale (root, 600): LIVE_MODEL=whale = backtest 'dev N1 M60' (buy when an
      // earlier launch with the same creator buy got a >= 15 SOL non-creator buy in the last 60 min), flat 0.03 SOL,
      // +30/-20/120 s, max 5 open, the V1F wallet (secrets/live-wallet.json): NEVER send from both aiden-live and this one.
      // data-live-whale/, livectl-whale.sh. PREPARED, NOT STARTED: `pm2 start ecosystem.config.js --only aiden-live-whale`
      // only at the deploy (it starts in DRY RUN; real buys need LIVE_SEND=1 in .env.whale + Aiden's phrase).
      name: "aiden-live-whale",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=100%", "-p", "MemoryMax=1G", "/usr/bin/nice", "-n", "5",
             `${ROOT}/target-whale/release/aiden-live`, "--env", `${ROOT}/.env.whale`],
      interpreter: "none",
      autorestart: true,
      restart_delay: 10000,
      kill_timeout: 5000,
      out_file: `${ROOT}/logs/aiden-live-whale.log`,
      error_file: `${ROOT}/logs/aiden-live-whale.err.log`,
      time: true,
    },
    {
      // The wallet-link sidecar of aiden-live-whale's WHALE_LINK=1 ('c2', research/live/WHALEC2_DEPLOY.md): reads the relay
      // recordings with target-whalec2's whale-replay, fetches whale histories with the FREE Helius keys only
      // (secrets/helius_free2+3, aiden-viewer2/helius.key; never the bots' key), writes data-whale-links/links.bin every
      // minute. No wallet, no trading. PREPARED, NOT STARTED: `pm2 start ecosystem.config.js --only aiden-whale-links`.
      name: "aiden-whale-links",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=200%", "-p", "MemoryMax=2G", "/usr/bin/nice", "-n", "10",
             "/root/skadoosh-pump/.venv/bin/python", `${ROOT}/tools/whale_links.py`, "run"],
      interpreter: "none",
      env: { WL_DIR: `${ROOT}/data-whale-links`, WL_BIN: `${ROOT}/target-whalec2/release/aiden-live` },
      autorestart: true,
      restart_delay: 10000,
      kill_timeout: 5000,
      out_file: `${ROOT}/logs/aiden-whale-links.log`,
      error_file: `${ROOT}/logs/aiden-whale-links.log`,
      time: true,
    },
    {
      // LOG-ONLY research recorder (rugrec/recorder.py, see rugrec/README.md): metadata + image hashes of every launch, creator
      // funding and early token moves of busy launches, via the FREE Helius keys secrets/helius_free2+3 only. No trading, no
      // wallet. Reads pump-feed's socket as one more ordinary (non-live, written-last) client. Small caps: half a core, 1 GB.
      name: "aiden-rugrec",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=50%", "-p", "MemoryMax=1G", "/usr/bin/nice", "-n", "19",
             `${ROOT}/.venv-rugrec/bin/python`, `${ROOT}/rugrec/recorder.py`],
      interpreter: "none",
      autorestart: true,
      restart_delay: 10000,
      kill_timeout: 3000,
      out_file: `${ROOT}/logs/aiden-rugrec.log`,
      error_file: `${ROOT}/logs/aiden-rugrec.log`,
      time: true,
    },
  ],
};
