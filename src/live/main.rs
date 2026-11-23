//! aiden-live: the live trader on aiden-paper's engine and decisions. DRY RUN unless armed (see LIVE_README.md).
//!
//!   aiden-live                 run (engine warm state + catch-up from the recordings, then pump-feed's socket)
//!   aiden-live keygen          create the wallet (secrets/live-wallet.json, mode 600); prints the public key only
//!   aiden-live pubkey          print the wallet's public key (checks the key file's mode and pubkey)
//!   aiden-live fingerprint     print the session phrase and the settings fingerprint (the SESSION file's two lines)
//!   aiden-live config          print the effective configuration from .env (secrets as set/unset)
//!   aiden-live jup-sim MINT    the Jupiter sale of ALL the wallet's MINT: quote, swap, checks, sign, simulateTransaction
//!                              (sigVerify on). NEVER sends. Prints the simulation and the timings.
//!     [--amount RAW]           sell this many raw units instead of the wallet's balance
//!     [--as HOLDER]            also the same for another wallet holding MINT (unsigned, sigVerify off): the full swap
//!   aiden-live rugmem-replay --out FILE [--min N] FRAMES...
//!                              the rug memory alone over recorded relay-*.ndjson.gz files (no .env, no wallet, no RPC):
//!                              writes every exit-rule trigger ("exit", with "rug") and every in-scope launch's rug
//!                              memory check at its decision ("dec") as JSON lines (the check against the backtest)
//!
//! ALL configuration comes from /root/aiden-bot/.env (root-owned, mode 600; see .env.example): `--env FILE` names
//! another file (tests); `--no-catchup` skips the catch-up from the recordings.
//! The paper bot (aiden-paper, src/main.rs) is untouched: this binary only shares its engine modules.

#[path = "../engine.rs"]
mod engine;
#[path = "../events.rs"]
mod events;
#[path = "../feed.rs"]
mod feed;
#[path = "../gf.rs"]
mod gf;
#[path = "../line.rs"]
mod line;
#[path = "../model.rs"]
mod model;
#[path = "../out.rs"]
mod out;
#[path = "../snap.rs"]
mod snap;
#[path = "../state.rs"]
mod state;
#[path = "../textnorm.rs"]
mod textnorm;

mod cfg;
mod ev;
mod fold_table;
mod jup;
mod pump;
mod rpc;
mod rugmem;
mod sol;
mod trader;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use engine::{Engine, ModelSet, NM};
use rustc_hash::FxHashSet;
use trader::{ToWriter, Trader};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

struct Args {
    cmd: String,
    env: PathBuf,
    catchup: bool,
    mint: Option<String>,
    amount: Option<u64>,
    shadow: Option<String>,
    out: Option<String>,
    rug_min: u64,
    files: Vec<String>,
}

fn args() -> Args {
    let mut a = Args { cmd: "run".into(), env: PathBuf::from(cfg::ENV_FILE), catchup: true, mint: None, amount: None, shadow: None,
                      out: None, rug_min: 10, files: Vec::new() };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let s = v[i].as_str();
        let mut val = || {
            i += 1;
            v.get(i).cloned().unwrap_or_else(|| panic!("{s} needs a value"))
        };
        match s {
            "--env" => a.env = PathBuf::from(val()),
            "--no-catchup" => a.catchup = false,
            "--amount" => a.amount = Some(val().parse().expect("--amount: raw token units")),
            "--as" => a.shadow = Some(val()),
            "--out" => a.out = Some(val()),
            "--min" => a.rug_min = val().parse().expect("--min: whole minutes"),
            "rugmem-replay" => a.cmd = s.to_string(),
            "keygen" | "pubkey" | "fingerprint" | "config" | "run" => a.cmd = s.to_string(),
            "jup-sim" => {
                a.cmd = s.to_string();
                a.mint = Some(val());
            }
            "-h" | "--help" => {
                eprintln!("see src/live/main.rs header / LIVE_README.md");
                std::process::exit(0);
            }
            other if a.cmd == "rugmem-replay" => a.files.push(other.to_string()),
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    a
}

fn rss_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines().find(|l| l.starts_with(field)).and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
    }).unwrap_or(0)
}

/// models/meta.json's per-model `cutoff_q99` (the top-1% rule) and its day; NaN where absent (never buys).
fn read_theta(dir: &str) -> f64 {
    let v: serde_json::Value = std::fs::read_to_string(format!("{dir}/meta.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    v["weather_theta"].as_f64().unwrap_or(f64::NAN)
}

fn read_q99(dir: &str) -> ([f64; NM], String) {
    let mut q = [f64::NAN; NM];
    let v: serde_json::Value = std::fs::read_to_string(format!("{dir}/meta.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    for (i, n) in engine::MODEL_NAMES.iter().enumerate() {
        if let Some(x) = v["models"][n]["cutoff_q99"].as_f64() {
            q[i] = x;
        }
    }
    (q, v["last_day"].as_str().unwrap_or("").to_string())
}

fn meta_mtime(dir: &str) -> Option<SystemTime> {
    std::fs::metadata(format!("{dir}/meta.json")).and_then(|m| m.modified()).ok()
}

/// Reads a gzipped ndjson file line by line (a file still being written ends where its data ends).
fn each_line(path: &str, mut f: impl FnMut(&[u8]) -> bool) -> anyhow::Result<u64> {
    let file = std::fs::File::open(path)?;
    let gz = flate2::read::MultiGzDecoder::new(std::io::BufReader::with_capacity(1 << 20, file));
    let mut rd = std::io::BufReader::with_capacity(4 << 20, gz);
    let mut buf = Vec::with_capacity(1 << 16);
    let mut n = 0;
    loop {
        buf.clear();
        match rd.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => {
                if buf.last() != Some(&b'\n') {
                    break;
                }
                n += 1;
                if !f(&buf[..buf.len() - 1]) {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    Ok(n)
}

fn relay_files(frames: &str, from_ts: i64) -> Vec<String> {
    let mut days: Vec<String> = std::fs::read_dir(frames).map(|r| r.filter_map(|d| d.ok()?.file_name().into_string().ok()).collect()).unwrap_or_default();
    days.sort();
    let (y, m, dd) = civil(from_ts.div_euclid(86400));
    let first = format!("{y:04}-{m:02}-{dd:02}");
    let mut out = vec![];
    for d in days.into_iter().filter(|d| d.len() == 10 && *d >= first) {
        let mut fs: Vec<String> = std::fs::read_dir(format!("{frames}/{d}")).map(|r| r.filter_map(|x| x.ok()?.file_name().into_string().ok()).collect()).unwrap_or_default();
        fs.retain(|f| f.starts_with("relay-") && f.ends_with(".ndjson.gz") && f.len() == "relay-00.ndjson.gz".len());
        fs.sort();
        out.extend(fs.into_iter().map(|f| format!("{frames}/{d}/{f}")));
    }
    out
}

fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn fx(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in b {
        h ^= *x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn write_atomic(path: &Path, v: &serde_json::Value) {
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, v.to_string()).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

fn writer(p: cfg::Paths, rx: crossbeam_channel::Receiver<ToWriter>) {
    let open = |n: &Path| {
        if let Some(d) = n.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        std::fs::OpenOptions::new().create(true).append(true).open(n).ok()
    };
    let (mut trades, mut sims, mut decisions, mut alerts, mut control) =
        (open(&p.trades), open(&p.sims), open(&p.decisions), open(&p.alerts), open(&p.control_log));
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::create_dir_all(&p.control);
        let _ = std::fs::set_permissions(&p.control, std::fs::Permissions::from_mode(0o700));
    }
    while let Ok(m) = rx.recv() {
        let (f, v) = match m {
            ToWriter::State(v) => {
                write_atomic(&p.state, &v);
                continue;
            }
            ToWriter::Positions(v) => {
                write_atomic(&p.positions, &v);
                continue;
            }
            ToWriter::Trade(v) => (trades.as_mut(), v),
            ToWriter::Sim(v) => (sims.as_mut(), v),
            ToWriter::Decision(v) => (decisions.as_mut(), v),
            ToWriter::Alert(v) => (alerts.as_mut(), v),
            ToWriter::Control(v) => (control.as_mut(), v),
        };
        if let Some(f) = f {
            let _ = writeln!(f, "{v}");
        }
    }
}

fn run(a: &Args) -> anyhow::Result<()> {
    let c = cfg::load(&a.env)?;
    eprintln!("aiden-live configuration ({}; secrets shown only as set/unset):\n{}", a.env.display(), cfg::describe(&c));
    let cfg::Config { settings, opts: mut opts, paths, helius } = c;
    let key = sol::load_wallet(&paths.key, &paths.pubkey_expected)?;
    let wallet = sol::pubkey_of(&key);
    let (rpc_url, sender_url) = cfg::urls(&opts, &helius);
    cfg::check_tips(&settings, &opts)?;
    if helius.is_none() && opts.rpc_url.is_empty() {
        // the public RPC: keep well under its limits (the dry run doesn't need a fresh blockhash: simulations replace it)
        opts.blockhash_every_ms = opts.blockhash_every_ms.max(5_000);
        opts.balance_every_ms = opts.balance_every_ms.max(10_000);
        opts.status_every_ms = opts.status_every_ms.max(1_000);
    }
    let models = paths.models.clone();
    std::fs::create_dir_all(&paths.data)?;
    eprintln!("aiden-live: wallet {} ; model {} rule {} size {} SOL; LIVE_SEND={} ; RPC {} ; Sender {} ; settings fingerprint {}",
              sol::b58(&wallet), settings.model, settings.rule, settings.size_sol, opts.live_send as u8,
              cfg::redact(&rpc_url, &helius), cfg::redact(&sender_url, &helius), settings.fingerprint());
    let (rpc_tx, rpc_rx) = crossbeam_channel::unbounded();
    let (rpc_back_tx, rpc_back) = crossbeam_channel::unbounded();
    {
        let (u, k, o) = (rpc_url.clone(), helius.clone(), opts.clone());
        std::thread::Builder::new().name("rpc".into()).spawn(move || rpc::rpc_thread(u, k, o, wallet, rpc_rx, rpc_back_tx))?;
    }
    let (send_back_tx, send_back) = crossbeam_channel::unbounded();
    let send = if opts.live_send {
        let (tx, rx) = crossbeam_channel::unbounded();
        for n in 0..2 {
            let (u, k, rx, b) = (sender_url.clone(), helius.clone(), rx.clone(), send_back_tx.clone());
            std::thread::Builder::new().name(format!("sender{n}")).spawn(move || rpc::sender_thread(u, k, rx, b))?;
        }
        eprintln!("LIVE_SEND=1: sender threads started (sending still needs a session file, no KILL, a funded wallet, the Helius key)");
        Some(tx)
    } else {
        eprintln!("DRY RUN: no sender thread exists; every transaction is built, signed and simulated, never sent");
        None
    };
    drop(send_back_tx);
    // the Jupiter worker (sales of coins whose curve completed while held); sends only with LIVE_SEND=1
    let (jup_tx, jup_rx) = crossbeam_channel::unbounded();
    let (jup_back_tx, jup_back) = crossbeam_channel::unbounded();
    {
        let rps = if helius.is_some() { opts.rpc_max_rps.max(10.0) } else { opts.rpc_max_rps };
        let j = jup::Jup::new(&opts.jup_api, &rpc_url, helius.clone(), rps, key.clone());
        let may_send = opts.live_send;
        std::thread::Builder::new().name("jupiter".into()).spawn(move || jup::jupiter_thread(j, may_send, jup_rx, jup_back_tx))?;
    }
    let (wtx, wrx) = crossbeam_channel::unbounded();
    {
        let p = paths.clone();
        std::thread::Builder::new().name("writer".into()).spawn(move || writer(p, wrx))?;
    }
    let out = trader::Out { rpc: rpc_tx, send, writer: wtx, jup: jup_tx };

    // the engine, as aiden-paper starts it
    let t = Instant::now();
    let mut e = Engine::new();
    let ms = ModelSet::load(&models)?;
    let (q99, day) = read_q99(&models);
    eprintln!("models from {models} (last day {}): {} cutoff {:.6}, cutoff_q99 {:.6}", ms.last_day, settings.model,
              ms.cut[settings.model_index().unwrap()], q99[settings.model_index().unwrap()]);
    e.models = Some(Arc::new(ms));
    let (end_ts, ver) = state::load_any(&format!("{models}/state.bin"), &mut e)?;
    eprintln!("warm state v{ver} to {end_ts} ({:.1}s, RSS {} MB)", t.elapsed().as_secs_f64(), rss_kb("VmRSS:") / 1024);
    let (socket, frames, engine_status) = (paths.socket.clone(), paths.frames.clone(), paths.engine_status.clone());
    let mut tr = Trader::new(settings, opts, key, paths, helius.is_some(), q99, day);
    tr.log(format!("aiden-live started: wallet {} ; {}", tr.wallet_b58, match tr.armed(&out) {
        Ok(()) => "ARMED (live sending)".to_string(),
        Err(w) => format!("DRY RUN ({})", w.join("; ")),
    }));
    tr.meta_theta = read_theta(&models);
    tr.recover(&out);

    // model hot-reload (the nightly aiden-export installs new models; this process is never restarted for it)
    let (mtx, mrx) = crossbeam_channel::bounded::<(Arc<ModelSet>, [f64; NM], String)>(2);
    {
        let mdir = models.clone();
        let mut seen = meta_mtime(&mdir);
        std::thread::Builder::new().name("model-watch".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(2));
            let m = meta_mtime(&mdir);
            if m != seen {
                std::thread::sleep(Duration::from_millis(500));
                match ModelSet::load(&mdir) {
                    Ok(ms) => {
                        seen = m;
                        let (q, d) = read_q99(&mdir);
                        if mtx.send((Arc::new(ms), q, d)).is_err() {
                            return;
                        }
                    }
                    Err(err) => eprintln!("model reload failed (keeping the current models): {err:#}"),
                }
            }
        })?;
    }

    let (etx, erx) = crossbeam_channel::unbounded::<out::Out>();
    let mut feed = feed::Feed::new(&socket);
    feed.connect();
    let connected_at = Instant::now();
    let mut evs: Vec<ev::Ev> = Vec::with_capacity(16);
    let mut dedupe: FxHashSet<(u64, bool)> = FxHashSet::default();
    let mut dedupe_until_us = 0u64;
    let wall_us = engine::now_us();
    if a.catchup {
        e.catchup = true;
        let t = Instant::now();
        let mut progress: rustc_hash::FxHashMap<String, u64> = Default::default();
        let mut complete: FxHashSet<String> = FxHashSet::default();
        let mut prev_last = String::new();
        let mut last_recv = 0u64;
        let mut tail: std::collections::VecDeque<(u64, u64, bool)> = std::collections::VecDeque::new();
        let rug_from_us = (tr.settings.rug_memory_min.max(10) * 60 + 180) * 1_000_000;
        loop {
            let files = relay_files(&frames, end_ts);
            let Some(last) = files.last().cloned() else { break };
            if last == prev_last {
                break;
            }
            let todo: Vec<String> = files.iter().filter(|f| !complete.contains(*f)).cloned().collect();
            for f in &todo {
                let is_last = *f == last;
                if is_last && connected_at.elapsed() < Duration::from_secs(3) {
                    std::thread::sleep(Duration::from_secs(3) - connected_at.elapsed());
                }
                let skip = progress.get(f).copied().unwrap_or(0);
                let mut k = 0u64;
                each_line(f, |l| {
                    k += 1;
                    if k <= skip {
                        return true;
                    }
                    if let Some(h) = line::parse(l) {
                        if h.recv_us < (end_ts as u64) * 1_000_000 {
                            return true;
                        }
                        last_recv = last_recv.max(h.recv_us);
                        tail.push_back((h.recv_us, fx(h.sig), h.kind == line::Kind::FullTx));
                        while tail.front().is_some_and(|x| x.0 + 60_000_000 < last_recv) {
                            tail.pop_front();
                        }
                        // the trader's own view of the launches still in flight (the last 15 minutes); the rug
                        // memory's from its window + 3 min (results of launches up to 130 s old)
                        let in_tr = h.recv_us + 900_000_000 >= wall_us;
                        if in_tr || h.recv_us + rug_from_us >= wall_us {
                            evs.clear();
                            let slot = ev::read(l, &wallet, &mut evs);
                            tr.rug_line(&evs, slot, false);
                            if !in_tr {
                                evs.clear();
                            }
                            if let Some(slot) = slot.filter(|_| in_tr) {
                                tr.max_slot = tr.max_slot.max(slot);
                            }
                            for x in evs.drain(..) {
                                if let ev::Ev::Trade(t) = &x {
                                    if t.user == wallet {
                                        continue; // a recorded own trade: the restart reconcile covers it
                                    }
                                }
                                tr.on_ev(x, &out);
                            }
                        }
                    }
                    e.on_line(l, Instant::now());
                    true
                })?;
                progress.insert(f.clone(), k);
                if !is_last {
                    complete.insert(f.clone());
                }
            }
            prev_last = last;
        }
        dedupe = tail.iter().map(|x| (x.1, x.2)).collect();
        dedupe_until_us = last_recv + 10_000_000;
        eprintln!("catch-up from {end_ts}: {} lines in {:.1}s, {} decisions, up to recv {last_recv}; RSS {} MB",
                  e.stats.lines, t.elapsed().as_secs_f64(), e.stats.decisions, rss_kb("VmRSS:") / 1024);
        e.catchup = false;
    }
    e.live = true;
    e.out = Some(etx);
    tr.log(format!("live on {socket}"));
    let mut next_state = Instant::now();
    let mut next_touch = Instant::now();
    let mut skipped = 0u64;
    loop {
        let dd = &mut dedupe;
        feed.poll(|l| {
            let read_at = Instant::now();
            let Some(h) = line::parse(l) else { return };
            if !dd.is_empty() {
                if h.recv_us <= dedupe_until_us {
                    if dd.contains(&(fx(h.sig), h.kind == line::Kind::FullTx)) {
                        skipped += 1;
                        return;
                    }
                } else {
                    dd.clear();
                    eprintln!("caught up with the socket ({skipped} lines already replayed skipped)");
                }
            }
            // the line's events, our read: creates first (a launch may be decided on its own create's line)
            evs.clear();
            let _ = ev::read(l, &wallet, &mut evs);
            for x in evs.iter() {
                if let ev::Ev::Create(c) = x {
                    tr.on_create(c);
                }
            }
            e.on_line(l, read_at);
            tr.clock = e.clock;
            while let Ok(m) = erx.try_recv() {
                if let out::Out::Decision(d) = m {
                    tr.on_decision(&d, read_at, &out);
                }
            }
            // the rug memory: after this line's decisions (its trades can't count for them: visible 2 s after the exit)
            tr.rug_line(&evs, Some(h.slot), true);
            for x in evs.drain(..) {
                if !matches!(x, ev::Ev::Create(_)) {
                    tr.on_ev(x, &out);
                }
            }
            tr.on_slot(h.slot, &out);
        });
        if let Ok((ms, q, d)) = mrx.try_recv() {
            tr.log(format!("models reloaded: last day {} ; {} cutoff_q99 {:.6}", ms.last_day, tr.settings.model, q[tr.settings.model_index().unwrap()]));
            e.set_models(ms);
            tr.set_q99(q, d);
            tr.meta_theta = read_theta(&models);
        }
        while let Ok(m) = rpc_back.try_recv() {
            tr.on_rpc(m, &out);
        }
        while let Ok(m) = send_back.try_recv() {
            tr.on_send(m, &out);
        }
        while let Ok(m) = jup_back.try_recv() {
            tr.on_jup(m, &out);
        }
        tr.tick(&out);
        let now = Instant::now();
        if now >= next_touch {
            if let Some(m) = &e.models {
                std::hint::black_box(m.touch());
            }
            next_touch = now + Duration::from_secs(1);
        }
        if now >= next_state {
            for v in [&mut e.stats.proc_us, &mut e.stats.lat_us, &mut e.stats.since_create_ms, &mut e.stats.spec_us] {
                if v.len() > 20_000 {
                    v.drain(..v.len() - 10_000);
                }
            }
            let _ = std::fs::write(&engine_status, serde_json::json!({
                "now_us": engine::now_us(), "connected": feed.connected, "reconnects": feed.reconnects, "lines": e.stats.lines,
                "decisions": e.stats.decisions, "tracked_now": e.pending(), "chain_clock": e.clock, "max_slot": e.max_slot,
                "rss_mb": rss_kb("VmRSS:") / 1024, "peak_rss_mb": rss_kb("VmHWM:") / 1024,
            }).to_string());
            next_state = now + Duration::from_secs(10);
        }
    }
}

/// `aiden-live jup-sim MINT`: the Jupiter sale path for ALL of the wallet's MINT, simulated only (never sent).
fn jup_sim(a: &Args) -> anyhow::Result<()> {
    let mint = a.mint.clone().unwrap_or_default();
    let c = cfg::load(&a.env)?;
    let key = sol::load_wallet(&c.paths.key, &c.paths.pubkey_expected)?;
    let (rpc_url, _) = cfg::urls(&c.opts, &c.helius);
    println!("RPC {} ; Jupiter {} ; wallet {}", cfg::redact(&rpc_url, &c.helius), c.opts.jup_api, sol::b58(&sol::pubkey_of(&key)));
    let mut j = jup::Jup::new(&c.opts.jup_api, &rpc_url, c.helius.clone(), 10.0, key);
    let t = Instant::now();
    j.warm();
    println!("connections warmed in {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    let held = j.token_balance(&mint).map_err(|e| anyhow::anyhow!(e))?;
    println!("wallet holds {held} raw tokens of {mint}");
    let amount = a.amount.unwrap_or(held);
    anyhow::ensure!(amount > 0, "nothing to sell (give --amount)");
    let shadow = a.shadow.as_deref().map(|s| events::from_b58(s).ok_or_else(|| anyhow::anyhow!("--as: bad address"))).transpose()?;
    let mut runs: Vec<(Option<[u8; 32]>, u64)> = vec![(None, c.opts.jup_slippage_bps), (None, 10_000)];
    if let Some(h) = shadow {
        runs.push((Some(h), c.opts.jup_slippage_bps));
    }
    for (n, (who, slip)) in runs.into_iter().enumerate() {
        let mut tm = jup::Timing::default();
        let trigger = Instant::now();
        println!("== run {} : {} sells {amount} at {slip} bps", n + 1, who.map_or("OUR wallet (signed, sigVerify on)".to_string(), |h| format!("stand-in holder {} (unsigned, sigVerify off)", sol::b58(&h))));
        match j.prepare_for(who, &mint, amount, slip, c.opts.jup_priority_lamports, trigger, &mut tm) {
            Ok(p) => {
                println!("run {} at {slip} bps: route {} ; quote {:.9} SOL, min {:.9} SOL ; priority fee {} lamports ; tx {} bytes, signature {}",
                         n + 1, p.route, p.quoted_out as f64 / 1e9, p.min_out as f64 / 1e9, p.priority, p.bytes.len(), p.signature);
                println!("  checks: fee payer = {}, programs / transfers / priority OK (else REJECTED above)", if who.is_some() { "the stand-in" } else { "our wallet" });
                if who.is_none() {
                    // our signature over the message, verified locally (ed25519)
                    let pr = jup::parse(&p.bytes).map_err(|e| anyhow::anyhow!(e))?;
                    let sig: [u8; 64] = p.bytes[pr.msg_at - 64..pr.msg_at].try_into()?;
                    use ed25519_dalek::Verifier;
                    let ok = ed25519_dalek::VerifyingKey::from_bytes(&pr.keys[0])?.verify(&p.bytes[pr.msg_at..], &ed25519_dalek::Signature::from_bytes(&sig)).is_ok();
                    println!("  local ed25519 verify of our signature over the {} message bytes (0x{:02x}...): {}", p.bytes.len() - pr.msg_at, p.bytes[pr.msg_at],
                             if ok { "VALID" } else { "INVALID" });
                }
                println!("  simulation (sigVerify {}): err {} ; {} CU ; fee payer's SOL change {:?} lamports ; balance check: {}",
                         if who.is_some() { "off" } else { "on" }, p.sim_err.as_ref().map_or("none".to_string(), |e| e.to_string()), p.units.unwrap_or(0), p.sim_delta,
                         match jup::Jup::delta_ok(&p) { Ok(()) => "OK".to_string(), Err(e) => e });
                if p.sim_err.is_some() {
                    for l in p.sim_logs.iter().rev().take(8).rev() {
                        println!("    {l}");
                    }
                }
                println!("  timing: {}", tm.line());
            }
            Err(e) => println!("run {} at {slip} bps: {e} ; timing: {}", n + 1, tm.line()),
        }
    }
    println!("NOT SENT (jup-sim never sends)");
    Ok(())
}

/// `aiden-live rugmem-replay`: the rug memory over recorded frames, as aiden-live runs it (same reader, same order:
/// a launch's check happens on the first line of slot >= its create slot + 2, before that line's events).
fn rug_replay(a: &Args) -> anyhow::Result<()> {
    use serde_json::json;
    let path = a.out.clone().ok_or_else(|| anyhow::anyhow!("--out FILE"))?;
    let mut o = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let window = a.rug_min as i64 * 60;
    let mut m = rugmem::RugMem::default();
    m.record_exits = true;
    let mut due: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u64, events::Key)>> = Default::default();
    let mut pend: rustc_hash::FxHashMap<events::Key, (i64, String, String, String, String)> = Default::default();
    let mut evs: Vec<ev::Ev> = Vec::with_capacity(16);
    let (mut n, mut seq, mut lines) = (0u64, 0u64, 0u64);
    let wallet = [0u8; 32];
    for f in &a.files {
        each_line(f, |l| {
            let Some(h) = line::parse(l) else { return true };
            lines += 1;
            while due.peek().is_some_and(|x| x.0.0 <= h.slot) {
                let std::cmp::Reverse((_, _, mint)) = due.pop().unwrap();
                let Some((t0, name, symbol, k_nm, k_sy)) = pend.remove(&mint) else { continue };
                let hit = m.check_keys(&k_nm, &k_sy, t0 + 1, window);
                let _ = writeln!(o, "{}", json!({"type": "dec", "mint": events::b58(&mint), "t0": t0, "name": name, "symbol": symbol,
                    "k_nm": k_nm, "k_sy": k_sy, "dec_slot": h.slot, "blocked": hit.is_some(),
                    "by": hit.map(|r| events::b58(&r.mint)), "by_name": hit.map(|r| r.name.clone()),
                    "ago_s": hit.map(|r| (t0 + 1) as f64 - (r.vis - 2.0))}));
            }
            evs.clear();
            let _ = ev::read(l, &wallet, &mut evs);
            for x in &evs {
                if let ev::Ev::Create(c) = x {
                    if c.in_scope && !pend.contains_key(&c.mint) {
                        seq += 1;
                        due.push(std::cmp::Reverse((c.slot + 2, seq, c.mint)));
                        pend.insert(c.mint, (c.ts, c.name.clone(), c.symbol.clone(), rugmem::fold(&c.name), rugmem::fold(&c.symbol)));
                    }
                }
                m.on_ev(x);
            }
            m.advance(h.slot, window);
            m.new.clear();
            for x in m.exits.drain(..) {
                n += 1;
                let _ = writeln!(o, "{}", json!({"type": "exit", "mint": events::b58(&x.mint), "t0": x.t0, "secs": x.secs, "ret": x.ret,
                    "why": x.why, "hole": x.hole, "rug": x.ret < rugmem::RUG_RET, "vis": x.t0 as f64 + 2.0 + x.secs,
                    "found_slot": m.max_slot, "found_clock": m.clock}));
            }
            true
        })?;
        eprintln!("{f}: {lines} lines so far, {n} exits, {} rugs, {} late trades", m.rugs_total, m.late_trades);
    }
    o.flush()?;
    Ok(())
}

fn main() {
    let a = args();
    let r: anyhow::Result<()> = match a.cmd.as_str() {
        // the wallet: secrets/live-wallet.json (mode 600, dir 700) + secrets/live-wallet.pubkey; prints the pubkey only
        "keygen" => sol::keygen(Path::new("/root/aiden-bot/secrets/live-wallet.json"), Path::new("/root/aiden-bot/secrets/live-wallet.pubkey"))
            .map(|pk| println!("{pk}")),
        "pubkey" => cfg::load(&a.env).and_then(|c| sol::load_wallet(&c.paths.key, &c.paths.pubkey_expected))
            .map(|k| println!("{}", sol::b58(&sol::pubkey_of(&k)))),
        "fingerprint" => cfg::load(&a.env).map(|c| {
            println!("{}\n{}", cfg::phrase(&c.paths.pubkey_expected), c.settings.fingerprint());
        }),
        "config" => cfg::load(&a.env).map(|c| println!("{}", cfg::describe(&c))),
        "jup-sim" => jup_sim(&a),
        "rugmem-replay" => rug_replay(&a),
        _ => run(&a),
    };
    if let Err(err) = r {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}
