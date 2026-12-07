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
//!     [--fast]                 also the 16 F1 fast inputs of every launch at its decision ("fast" in "dec")
//!   aiden-live f1-replay --out FILE --state STATE.bin --models DIR --f1-dir DIR FRAMES...
//!                              LIVE_MODEL=f1 over recorded frames as aiden-live runs it (no .env, wallet or RPC): the
//!                              engine from STATE (+ DIR's models), lines before the state's end feed only the rug
//!                              tracker (as the start-up history), then per line: the engine's decisions, each scored
//!                              by F1 on its 81 inputs + the tracker's 16 fast inputs, then the tracker. One JSON line per
//!                              decision (inputs, fast inputs, F1 score, cutoff): the parity check vs learner/f1_daily.py
//!     [--rug-dir DIR]          + the rug model's P(rug) and 59 inputs per F1 pick ("rug")
//!                              Every row also has the engine's fp score / cutoff (fp_score, fp_cut) and fp_pick (the fp
//!                              stack's rule, STACK_FP: fp score >= fp cut; the risk gate / max open are not modelled)
//!     [--fac-dir DIR]          + the factory detector's P and 61 inputs per F1 pick ("fac": fac.txt/json + fac_state.bin
//!                              of DIR; the history before the state's end comes from the state, lines before the
//!                              engine state's end feed its index as the start-up history)
//!     [--f1fix-dir DIR]        (needs --fac-dir) + the F1FIX score, cutoffs, its 18 new and 61 factory inputs on EVERY
//!                              decision ("f1fix": f1fix.txt/json of DIR), as F1FIX_MODEL=1 computes them
//!     [--f1fix-cut X]          (with --f1fix-dir) the F1FIX buy line as F1FIX_FIXED_CUT=X runs it (0 / absent: the model's
//!                              q98 cutoff): "f1fix" also gets line, fixed, pick (s >= line) and mult (the SIZE_TIER_MULT
//!                              of s - line at the default edges / mults), computed by the trader's own cfg functions
//!   aiden-live fp-replay --env FILE --out FILE --state STATE.bin --models DIR FRAMES...
//!                              a paper model traded alone (LIVE_MODEL=fp etc., the settings of --env FILE) over recorded
//!                              frames: the engine from STATE + DIR's models, lines before the state's end skipped, then
//!                              per decision the trader's buy rule (cfg::Settings::rule_pick: score >= cut, weather pause)
//!                              beside the engine's own paper flags (buy / buy_raw / paused = aiden-paper's decisions.jsonl).
//!                              The risk gate (max open, balance, too late) is not modelled. No wallet, no RPC.
//!   aiden-live whale-replay --out FILE [--models DIR] FRAMES...
//!                              LIVE_MODEL=whale over recorded frames as aiden-live runs it (no .env, wallet or RPC): a
//!                              FRESH engine (no warm state, as the whale bot runs) from the first file, per line: creates
//!                              -> the whale index, the engine, its decisions -> the whale rule (one "dec" JSON line each:
//!                              mint, t0, trig_slot, dev_sol, dev4, buy + the triggering launch / whale), then the line's
//!                              trades (a "whale" line per new first whale). The parity check vs research/whale/analyze.py
//!                              --links FILE (WHALE_LINK, research/live/WHALEC2_DEPLOY.md): + the c2 verdict per rule signal
//!                              from a link file, time-indexed (edges / unions used only before each launch's t0). Every
//!                              "dec" line carries the participants (creator + slot 0-1 buyers), every buy its trigger
//!                              whales; "whale" lines cover every decided launch (keyed: false = a 0-key launch). The
//!                              sidecar tools/whale_links.py ingests this output.
//!                              --min-prior-buys K (WHALE_MIN_PRIOR_BUYS, trusted whale) + --whale-history FILE (seed
//!                              history, read-only): "buy" = the trusted signal; rule signals add rule_buy, trusted,
//!                              w_count (best trigger whale's whale buys at t0), w_count_user. research/live/whalek.
//!   aiden-live keygen --key-file F   a new wallet at F (+ F.pubkey) instead of secrets/live-wallet.json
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
mod f1;
mod f1fix;
mod fac_ties;
mod facmodel;
mod fold_table;
mod jup;
mod links;
mod pump;
mod rpc;
mod rugmem;
mod rugmodel;
mod sol;
mod trader;
mod whale;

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
    fast: bool,
    state: Option<String>,
    models: Option<String>,
    f1_dir: Option<String>,
    rug_dir: Option<String>,
    fac_dir: Option<String>,
    f1fix_dir: Option<String>,
    f1fix_cut: f64,
    /// whale-replay: WHALE_LINK verdicts from this link file (time-indexed: edges / unions used only before each t0)
    links: Option<String>,
    /// whale-replay: WHALE_MIN_PRIOR_BUYS (trusted whale; 1 = the plain rule)
    min_prior_buys: u32,
    /// whale-replay: seed whale history (whale_events.jsonl or replay outputs' "whale" rows; read-only)
    whale_history: Option<String>,
    /// keygen: write the new wallet here (+ .pubkey) instead of secrets/live-wallet.json
    key_file: Option<String>,
    /// fp-replay: --env was given (its settings are replayed)
    env_given: bool,
    files: Vec<String>,
}

fn args() -> Args {
    let mut a = Args { cmd: "run".into(), env: PathBuf::from(cfg::ENV_FILE), catchup: true, mint: None, amount: None, shadow: None,
                      out: None, rug_min: 10, fast: false, state: None, models: None, f1_dir: None, rug_dir: None, fac_dir: None, f1fix_dir: None, f1fix_cut: 0.0, links: None, min_prior_buys: 1, whale_history: None, key_file: None, env_given: false, files: Vec::new() };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let s = v[i].as_str();
        let mut val = || {
            i += 1;
            v.get(i).cloned().unwrap_or_else(|| panic!("{s} needs a value"))
        };
        match s {
            "--env" => {
                a.env = PathBuf::from(val());
                a.env_given = true;
            }
            "--key-file" => a.key_file = Some(val()),
            "--no-catchup" => a.catchup = false,
            "--amount" => a.amount = Some(val().parse().expect("--amount: raw token units")),
            "--as" => a.shadow = Some(val()),
            "--out" => a.out = Some(val()),
            "--min" => a.rug_min = val().parse().expect("--min: whole minutes"),
            "--fast" => a.fast = true,
            "--state" => a.state = Some(val()),
            "--models" => a.models = Some(val()),
            "--f1-dir" => a.f1_dir = Some(val()),
            "--rug-dir" => a.rug_dir = Some(val()),
            "--fac-dir" => a.fac_dir = Some(val()),
            "--f1fix-dir" => a.f1fix_dir = Some(val()),
            "--links" => a.links = Some(val()),
            "--min-prior-buys" => a.min_prior_buys = val().parse().expect("--min-prior-buys: a whole number >= 1"),
            "--whale-history" => a.whale_history = Some(val()),
            "--f1fix-cut" => a.f1fix_cut = val().parse().expect("--f1fix-cut: a number (0 = the model's q98 cutoff)"),
            "rugmem-replay" | "f1-replay" | "fp-replay" | "whale-replay" => a.cmd = s.to_string(),
            "keygen" | "pubkey" | "fingerprint" | "config" | "run" => a.cmd = s.to_string(),
            "jup-sim" => {
                a.cmd = s.to_string();
                a.mint = Some(val());
            }
            "-h" | "--help" => {
                eprintln!("see src/live/main.rs header / LIVE_README.md");
                std::process::exit(0);
            }
            other if a.cmd == "rugmem-replay" || a.cmd == "f1-replay" || a.cmd == "fp-replay" || a.cmd == "whale-replay" => a.files.push(other.to_string()),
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
    eprintln!("aiden-live: wallet {} ; model {} rule {} size {}; LIVE_SEND={} ; RPC {} ; Sender {} ; settings fingerprint {}",
              sol::b58(&wallet), settings.model, settings.rule, settings.size_text(), opts.live_send as u8,
              cfg::redact(&rpc_url, &helius), cfg::redact(&sender_url, &helius), settings.fingerprint());
    if settings.model == "f1" {
        eprintln!("aiden-live: fp stack (STACK_FP): {}", settings.stack_text());
        eprintln!("aiden-live: F1FIX (F1FIX_MODEL={}) buy line: {}", settings.f1fix_model as u8, settings.f1fix_line_text(None));
    }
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
    eprintln!("models from {models} (last day {}): {} cutoff {:.6}, cutoff_q99 {:.6}", ms.last_day, engine::MODEL_NAMES[settings.model_index().unwrap()],
              ms.cut[settings.model_index().unwrap()], q99[settings.model_index().unwrap()]);
    let q98 = ms.cut;
    e.models = Some(Arc::new(ms));
    // LIVE_MODEL=whale: no warm state (the rule needs only each launch's own decision slot and creator buy, which a fresh
    // engine computes exactly for launches created after its start): the catch-up starts WHALE_MEMORY_MIN + the whale window
    // + 5 min ago, so the whale index knows every launch / whale the rule can look back to
    let whale_mode = settings.model == "whale";
    let end_ts = if whale_mode {
        let back = settings.whale_memory_min as i64 * 60 + settings.whale_window_s as i64 + 300;
        let t = (engine::now_us() / 1_000_000) as i64 - back;
        eprintln!("LIVE_MODEL=whale: fresh engine (no warm state), catch-up from {t} ({back} s ago)");
        t
    } else {
        let (end_ts, ver) = state::load_any(&format!("{models}/state.bin"), &mut e)?;
        eprintln!("warm state v{ver} to {end_ts} ({:.1}s, RSS {} MB)", t.elapsed().as_secs_f64(), rss_kb("VmRSS:") / 1024);
        end_ts
    };
    let (socket, frames, engine_status) = (paths.socket.clone(), paths.frames.clone(), paths.engine_status.clone());
    let f1_dir = paths.f1_models.clone();
    let whale_rule = settings.whale_rule();
    let mut tr = Trader::new(settings, opts, key, paths, helius.is_some(), q99, day);
    tr.q98 = q98;
    if whale_mode {
        let mut wm = whale::WhaleMem::new(whale_rule);
        // the trusted-whale history (WHALE_MIN_PRIOR_BUYS): loaded + deduped, then appended as whales are seen (also in
        // the catch-up below, whose re-seen whales are duplicates); a file that can't be opened stops the start when the
        // filter is on (K > 1), else it is an alert and the history stays in memory only
        let f = tr.paths.whale_events.clone();
        match whale::WhaleHist::open(&f) {
            Ok((h, st)) => {
                wm.hist = h;
                let age = if st.newest_ets > 0 { format!("{:.0} min ago", (trader::now() - st.newest_ets as f64) / 60.0) } else { "none".into() };
                tr.log(format!("whale history {}: {} events ({} duplicates, {} unreadable lines dropped), {} whale wallets, newest {age}; \
                                WHALE_MIN_PRIOR_BUYS={}", f.display(), st.events, st.dupes, st.bad, st.wallets, whale_rule.min_prior_buys));
                if whale_rule.min_prior_buys > 1 && (st.newest_ets == 0 || trader::now() - st.newest_ets as f64 > 3600.0) {
                    tr.log(format!("ALERT: WHALE_MIN_PRIOR_BUYS={} but the whale history's newest event is {age}: the catch-up covers only \
                                    the last ~68 min, so whale counts miss the gap (fewer trusted whales = fewer buys until it fills); \
                                    rerun research/live/whalek/seed.py before a start", whale_rule.min_prior_buys));
                }
            }
            Err(err) if whale_rule.min_prior_buys > 1 => {
                anyhow::bail!("WHALE_MIN_PRIOR_BUYS={}: the whale history {} can't be opened: {err:#}", whale_rule.min_prior_buys, f.display())
            }
            Err(err) => tr.log(format!("ALERT: whale history {} can't be opened ({err:#}): kept in memory only", f.display())),
        }
        tr.whale = Some(wm);
        tr.log(format!("LIVE_MODEL=whale: {:?}", whale_rule));
    }
    // WHALE_LINK=1: the sidecar's link file, loaded now and hot-reloaded on change (parsed + its unions applied to now
    // in this thread, never on the hot path); no file = no buys (link_block) + alert
    let (lktx, lkrx) = crossbeam_channel::bounded::<links::LinkIndex>(2);
    if tr.settings.whale_link {
        let f = tr.paths.whale_links.clone();
        let build = |f: &Path| -> anyhow::Result<links::LinkIndex> {
            let mut ix = links::LinkIndex::new(&links::load(f)?);
            ix.advance(trader::now() as i64);
            Ok(ix)
        };
        let mut seen = links::mtime(&f);
        match build(&f) {
            Ok(ix) => tr.set_links(ix),
            Err(err) => tr.log(format!("WHALE_LINK=1: no usable link file {} ({err:#}): no buys until the sidecar writes one", f.display())),
        }
        std::thread::Builder::new().name("links-watch".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(5));
            let m = links::mtime(&f);
            if m.is_some() && m != seen {
                std::thread::sleep(Duration::from_millis(300));
                match build(&f) {
                    Ok(ix) => {
                        seen = m;
                        if lktx.send(ix).is_err() {
                            return;
                        }
                    }
                    Err(err) => eprintln!("whale link file reload failed (keeping the current one, retrying): {err:#}"),
                }
            }
        })?;
    } else {
        drop(lktx);
    }
    if tr.is_f1() {
        // LIVE_MODEL=f1: the rug tracker also keeps the fast inputs' 6 h history; the model from F1_MODELS_DIR
        tr.rug.fast = Some(Default::default());
        match f1::F1::load(&f1_dir) {
            Ok(m) => tr.set_f1(m),
            Err(err) => tr.log(format!("ALERT: LIVE_MODEL=f1 but the F1 model in {f1_dir} is not loaded: {err:#} (no buys until it is)")),
        }
        // the rug model (RUG_MODEL): its launch index always (rug_p logging), the 'new wallet' history, the model
        tr.rug.keep_results = true;
        let hist = match rugmodel::load_seen(&f1_dir) {
            Ok(h) => h,
            Err(err) => {
                tr.log(format!("rug model: no wallet history ({err:#}): every wallet before the feed window counts as new"));
                Default::default()
            }
        };
        tr.rugidx = Some(rugmodel::RugIdx::with_history(hist));
        match rugmodel::RugModel::load(&f1_dir) {
            Ok(m) => tr.set_rug(m),
            Err(err) => tr.log(format!("{}rug model in {f1_dir} not loaded: {err:#}{}", if tr.settings.rug_model { "ALERT: " } else { "" },
                                       if tr.settings.rug_model { " (RUG_MODEL=1: no buys until it is)" } else { "" })),
        }
        // the factory detector (FAC_MODEL): its index always (fac_p logging), the model + history state
        tr.facidx = Some(facmodel::FacIdx::default());
        match facmodel::FacModel::load(&f1_dir) {
            Ok((m, st)) => tr.set_fac(m, st),
            Err(err) => tr.log(format!("{}factory model in {f1_dir} not loaded: {err:#}{}", if tr.settings.fac_model { "ALERT: " } else { "" },
                                       if tr.settings.fac_model { " (FAC_MODEL=1: no buys until it is)" } else { "" })),
        }
        // F1FIX (F1FIX_MODEL): uses the factory index above; logged only while off
        match f1fix::F1fix::load(&f1_dir) {
            Ok(m) => tr.set_f1fix(m),
            Err(err) => tr.log(format!("{}F1FIX model in {f1_dir} not loaded: {err:#}{}", if tr.settings.f1fix_model { "ALERT: " } else { "" },
                                       if tr.settings.f1fix_model { " (F1FIX_MODEL=1: no buys until it is)" } else { "" })),
        }
    }
    tr.log(format!("aiden-live started: wallet {} ; {}", tr.wallet_b58, match tr.armed(&out) {
        Ok(()) => "ARMED (live sending)".to_string(),
        Err(w) => format!("DRY RUN ({})", w.join("; ")),
    }));
    tr.meta_theta = read_theta(&models);
    tr.recover(&out);

    // rug model hot-reload (rug.txt then rug.json; applied between feed lines)
    let (rgtx, rgrx) = crossbeam_channel::bounded::<rugmodel::RugModel>(2);
    if tr.is_f1() {
        let dir = f1_dir.clone();
        let mut seen = rugmodel::RugModel::mtime(&dir);
        std::thread::Builder::new().name("rug-watch".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(30));
            let m = rugmodel::RugModel::mtime(&dir);
            if m.is_some() && m != seen {
                match rugmodel::RugModel::load(&dir) {
                    Ok(x) => {
                        seen = m;
                        if rgtx.send(x).is_err() {
                            return;
                        }
                    }
                    Err(err) => eprintln!("rug model reload failed (keeping the current one, retrying): {err:#}"),
                }
            }
        })?;
    } else {
        drop(rgtx);
    }
    // factory model hot-reload (fac_state.bin, fac.txt, then fac.json; sha-checked; applied between feed lines)
    let (fctx, fcrx) = crossbeam_channel::bounded::<(facmodel::FacModel, facmodel::FacState)>(1);
    if tr.is_f1() {
        let dir = f1_dir.clone();
        let mut seen = facmodel::FacModel::mtime(&dir);
        std::thread::Builder::new().name("fac-watch".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(30));
            let m = facmodel::FacModel::mtime(&dir);
            if m.is_some() && m != seen {
                match facmodel::FacModel::load(&dir) {
                    Ok(x) => {
                        seen = m;
                        if fctx.send(x).is_err() {
                            return;
                        }
                    }
                    Err(err) => eprintln!("factory model reload failed (keeping the current one, retrying): {err:#}"),
                }
            }
        })?;
    } else {
        drop(fctx);
    }
    // F1FIX hot-reload (f1fix.txt then f1fix.json, sha-checked; applied between feed lines)
    let (fxtx, fxrx) = crossbeam_channel::bounded::<f1fix::F1fix>(2);
    if tr.is_f1() {
        let dir = f1_dir.clone();
        let mut seen = f1fix::F1fix::mtime(&dir);
        std::thread::Builder::new().name("f1fix-watch".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(5));
            let m = f1fix::F1fix::mtime(&dir);
            if m.is_some() && m != seen {
                std::thread::sleep(Duration::from_millis(500));
                match f1fix::F1fix::load(&dir) {
                    Ok(x) => {
                        seen = m;
                        if fxtx.send(x).is_err() {
                            return;
                        }
                    }
                    Err(err) => eprintln!("F1FIX reload failed (keeping the current model, retrying): {err:#}"),
                }
            }
        })?;
    } else {
        drop(fxtx);
    }
    // F1 hot-reload (the nightly aiden-f1 installs f1.txt then f1.json; applied between feed lines)
    let (f1tx, f1rx) = crossbeam_channel::bounded::<f1::F1>(2);
    if tr.is_f1() {
        let dir = f1_dir.clone();
        let mut seen = f1::F1::mtime(&dir);
        std::thread::Builder::new().name("f1-watch".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(2));
            let m = f1::F1::mtime(&dir);
            if m != seen {
                std::thread::sleep(Duration::from_millis(500));
                match f1::F1::load(&dir) {
                    Ok(x) => {
                        seen = m;
                        if f1tx.send(x).is_err() {
                            return;
                        }
                    }
                    Err(err) => eprintln!("F1 reload failed (keeping the current model, retrying): {err:#}"),
                }
            }
        })?;
    } else {
        drop(f1tx);
    }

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
    let dev_i = engine::FEATURES.iter().position(|x| *x == "dev_sol").unwrap();
    let mut evs: Vec<ev::Ev> = Vec::with_capacity(16);
    let mut dedupe: FxHashSet<(u64, bool)> = FxHashSet::default();
    let mut dedupe_until_us = 0u64;
    let wall_us = engine::now_us();
    let mut wevs: Vec<ev::Ev> = Vec::with_capacity(16);
    if a.catchup {
        // whale: the catch-up's decisions feed the whale index (never the trader: no buys on old launches)
        e.catchup = !whale_mode;
        if whale_mode {
            e.out = Some(etx.clone());
        }
        let t = Instant::now();
        let mut progress: rustc_hash::FxHashMap<String, u64> = Default::default();
        let mut complete: FxHashSet<String> = FxHashSet::default();
        let mut prev_last = String::new();
        let mut last_recv = 0u64;
        let mut tail: std::collections::VecDeque<(u64, u64, bool)> = std::collections::VecDeque::new();
        // the rug tracker's history: the rug memory's window + 3 min; with F1 its fast inputs' 6 h (+ 15 min)
        let rug_from_us = if tr.is_f1() { (6 * 3600 + 900) * 1_000_000 } else { (tr.settings.rug_memory_min.max(10) * 60 + 180) * 1_000_000 };
        let (from_us, end_us) = (wall_us.saturating_sub(rug_from_us), end_ts as u64 * 1_000_000);
        // the factory index: from its history state's end (counted live from there) and its 6 h windows, at most 30 h
        let fac_from_us = if tr.facidx.is_some() {
            let until = tr.facm.as_ref().map(|m| m.state_until);
            facmodel::FacIdx::warm_from(until, (wall_us / 1_000_000) as i64).max(0) as u64 * 1_000_000
        } else {
            u64::MAX
        };
        if tr.rug.fast.is_some() && from_us.min(fac_from_us) < end_us {
            // the history before the warm state's end (the engine doesn't need it): the trackers only
            let t = Instant::now();
            let w = tr.settings.rug_memory_min as i64 * 60;
            let n = tracker_history(&frames, from_us, end_us, &wallet, &mut tr.rug, w, tr.rugidx.as_mut(), tr.facidx.as_mut(), fac_from_us)?;
            eprintln!("F1 fast inputs: {n} feed lines before the state's end read for the trackers' history ({:.1}s); factory index from {} ({} launches)",
                      t.elapsed().as_secs_f64(), fac_from_us / 1_000_000, tr.facidx.as_ref().map_or(0, |x| x.launches));
        }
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
                        let need_rug = in_tr || h.recv_us + rug_from_us >= wall_us;
                        if need_rug || h.recv_us >= fac_from_us {
                            evs.clear();
                            let slot = ev::read(l, &wallet, &mut evs);
                            if need_rug {
                                tr.rug_line(&evs, slot, false, h.kind == line::Kind::Logs);
                            }
                            if h.recv_us >= fac_from_us {
                                tr.fac_line(l, &h, &evs);
                            }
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
                    if whale_mode {
                        wevs.clear();
                        let _ = ev::read(l, &wallet, &mut wevs);
                        tr.whale_creates(&wevs);
                        e.on_line(l, Instant::now());
                        while let Ok(m) = erx.try_recv() {
                            if let (out::Out::Decision(d), Some(w)) = (m, tr.whale.as_mut()) {
                                w.decide(&d.mint, d.t0, d.trig_slot, d.feats[dev_i]);
                            }
                        }
                        tr.whale_trades(&wevs, false);
                    } else {
                        e.on_line(l, Instant::now());
                    }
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
        if let Some(w) = tr.whale.as_ref() {
            let (n, c) = w.sizes();
            let msg = format!("whale index after the catch-up: {n} launches indexed, {} decided, {} whales, {} buy signals ({} trusted; not traded); \
                               whale history {} events, {} duplicates skipped", w.decided, w.whales, w.hits, w.trusted_hits, w.hist.events, w.hist.dupes);
            let _ = c;
            tr.log(msg);
        }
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
            tr.whale_creates(&evs);
            e.on_line(l, read_at);
            tr.clock = e.clock;
            while let Ok(m) = erx.try_recv() {
                if let out::Out::Decision(d) = m {
                    tr.on_decision(&d, read_at, &out);
                }
            }
            // the rug memory: after this line's decisions (its trades can't count for them: visible 2 s after the exit)
            tr.rug_line(&evs, Some(h.slot), true, h.kind == line::Kind::Logs);
            tr.fac_line(l, &h, &evs);
            tr.whale_trades(&evs, true);
            for x in evs.drain(..) {
                if !matches!(x, ev::Ev::Create(_)) {
                    tr.on_ev(x, &out);
                }
            }
            tr.on_slot(h.slot, &out);
        });
        if let Ok(m) = f1rx.try_recv() {
            tr.set_f1(m);
        }
        if let Ok(ix) = lkrx.try_recv() {
            tr.set_links(ix);
        }
        if let Ok(m) = fxrx.try_recv() {
            tr.set_f1fix(m);
        }
        if let Ok(m) = rgrx.try_recv() {
            tr.set_rug(m);
        }
        if let Ok((m, st)) = fcrx.try_recv() {
            tr.set_fac(m, st);
        }
        if let Ok((ms, q, d)) = mrx.try_recv() {
            tr.log(format!("models reloaded: last day {} ; {} cutoff_q99 {:.6}", ms.last_day, engine::MODEL_NAMES[tr.settings.model_index().unwrap()], q[tr.settings.model_index().unwrap()]));
            tr.q98 = ms.cut;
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
            tr.link_watch(&out);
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
    if a.fast {
        m.fast = Some(Default::default());
    }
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
                let fast = m.fast_inputs(&mint, t0, &name, &symbol).map(|f| f.to_vec());
                let _ = writeln!(o, "{}", json!({"type": "dec", "mint": events::b58(&mint), "t0": t0, "name": name, "symbol": symbol,
                    "k_nm": k_nm, "k_sy": k_sy, "dec_slot": h.slot, "blocked": hit.is_some(),
                    "by": hit.map(|r| events::b58(&r.mint)), "by_name": hit.map(|r| r.name.clone()),
                    "ago_s": hit.map(|r| (t0 + 1) as f64 - (r.vis - 2.0)), "fast": fast}));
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

/// Feeds the rug tracker the recorded lines with recv time in [from_us, end_us) from the relay files of the days
/// before end_us's day (start-up history before the warm state's end; the engine doesn't see them). Returns lines fed.
#[allow(clippy::too_many_arguments)]
fn tracker_history(frames: &str, rug_from_us: u64, end_us: u64, wallet: &[u8; 32], rug: &mut rugmem::RugMem, window_s: i64,
                   mut idx: Option<&mut rugmodel::RugIdx>, mut fac: Option<&mut facmodel::FacIdx>, fac_from_us: u64) -> anyhow::Result<u64> {
    let from_us = rug_from_us.min(if fac.is_some() { fac_from_us } else { u64::MAX });
    let from_s = (from_us / 1_000_000) as i64;
    let day = |ts: i64| {
        let (y, m, d) = civil(ts.div_euclid(86400));
        format!("{y:04}-{m:02}-{d:02}")
    };
    let (from_day, end_day) = (day(from_s), day((end_us / 1_000_000) as i64));
    let from_hour = (from_s.rem_euclid(86400) / 3600) as u32;
    let mut evs: Vec<ev::Ev> = Vec::with_capacity(16);
    let mut n = 0u64;
    for f in relay_files(frames, from_s) {
        let p = Path::new(&f);
        let d = p.parent().and_then(|x| x.file_name()).and_then(|x| x.to_str()).unwrap_or("").to_string();
        let hh: u32 = p.file_name().and_then(|x| x.to_str()).and_then(|x| x.get(6..8)).and_then(|x| x.parse().ok()).unwrap_or(0);
        if d >= end_day || (d == from_day && hh + 1 < from_hour) {
            continue;
        }
        each_line(&f, |l| {
            if let Some(h) = line::parse(l) {
                if h.recv_us >= from_us && h.recv_us < end_us {
                    n += 1;
                    evs.clear();
                    let slot = ev::read(l, wallet, &mut evs);
                    if h.recv_us >= fac_from_us {
                        if let Some(fx) = fac.as_deref_mut() {
                            fx.on_line(l, &h, &evs);
                        }
                    }
                    if h.recv_us < rug_from_us {
                        return true;
                    }
                    for x in &evs {
                        rug.on_ev(x);
                    }
                    if let Some(ix) = idx.as_deref_mut() {
                        ix.on_line(&evs, h.kind == line::Kind::Logs);
                    }
                    if let Some(s) = slot {
                        rug.advance(s, window_s);
                    }
                    rug.new.clear();
                    for x in rug.results.drain(..) {
                        if let Some(ix) = idx.as_deref_mut() {
                            ix.on_result(&x.mint, x.t0, x.secs, x.ret, x.why);
                        }
                    }
                }
            }
            true
        })?;
    }
    Ok(n)
}

/// `aiden-live f1-replay`: LIVE_MODEL=f1 over recorded frames in aiden-live's order (see the header).
fn f1_replay(a: &Args) -> anyhow::Result<()> {
    use serde_json::json;
    let path = a.out.clone().ok_or_else(|| anyhow::anyhow!("--out FILE"))?;
    let state = a.state.clone().ok_or_else(|| anyhow::anyhow!("--state STATE.bin"))?;
    let models = a.models.clone().ok_or_else(|| anyhow::anyhow!("--models DIR"))?;
    let f1_dir = a.f1_dir.clone().ok_or_else(|| anyhow::anyhow!("--f1-dir DIR"))?;
    let mut o = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let m = f1::F1::load(&f1_dir)?;
    eprintln!("F1 from {f1_dir}: model day {}, {} inputs, cutoff {:.6}", m.model_day, m.n_features, m.cutoff);
    let mut e = Engine::new();
    e.models = Some(Arc::new(ModelSet::load(&models)?));
    let (end_ts, ver) = state::load_any(&state, &mut e)?;
    let end_us = end_ts as u64 * 1_000_000;
    eprintln!("engine state v{ver} to {end_ts}");
    let (etx, erx) = crossbeam_channel::unbounded::<out::Out>();
    e.live = true;
    e.out = Some(etx);
    let mut rug = rugmem::RugMem::default();
    rug.fast = Some(Default::default());
    // --rug-dir: the rug model (rug.txt/json + rug_seen.bin) on every F1 pick, as aiden-live computes it
    let rugm = match &a.rug_dir {
        Some(d) => {
            let m = rugmodel::RugModel::load(d)?;
            eprintln!("rug model from {d}: model day {}, {} inputs", m.model_day, m.n_features);
            rug.keep_results = true;
            Some((m, rugmodel::RugIdx::with_history(rugmodel::load_seen(d)?)))
        }
        None => None,
    };
    let mut rugm = rugm;
    // --fac-dir: the factory detector (fac.txt/json + fac_state.bin) on every F1 pick, as aiden-live computes it
    let mut facm = match &a.fac_dir {
        Some(d) => {
            let (m, st) = facmodel::FacModel::load(d)?;
            eprintln!("factory model from {d}: model day {}, {} inputs, history until {}", m.model_day, m.n_features, st.until);
            let mut ix = facmodel::FacIdx::default();
            ix.set_state(st, &m.programs);
            if let Ok(p) = std::env::var("FAC_DEBUG_REVEALS") {
                ix.debug = Some(std::io::BufWriter::new(std::fs::File::create(p)?));
            }
            Some((m, ix))
        }
        None => None,
    };
    // --f1fix-dir (needs --fac-dir: its index): the F1FIX score + its 18 new inputs on EVERY decision (as F1FIX_MODEL=1 runs)
    // --f1fix-cut: the buy line / tier as the trader computes them (cfg::Settings, rule q98, default tier edges, size 1 = the multiplier)
    anyhow::ensure!(a.f1fix_cut.is_finite() && (0.0..=0.5).contains(&a.f1fix_cut), "--f1fix-cut: 0 or a line in (0, 0.5]");
    let fix_set = cfg::Settings { model: "f1".into(), rule: "q98".into(), f1fix_model: true, f1fix_fixed_cut: a.f1fix_cut,
                                  size_mode: "tiers".into(), size_sol: 1.0, ..Default::default() };
    let fixm = match &a.f1fix_dir {
        Some(d) => {
            anyhow::ensure!(facm.is_some(), "--f1fix-dir needs --fac-dir (the factory index computes its inputs)");
            let m = f1fix::F1fix::load(d)?;
            eprintln!("F1FIX from {d}: model day {}, {} inputs, cutoff {:.6}, buy line {}", m.model_day, m.n_features, m.cutoff,
                      fix_set.f1fix_line_text(Some(m.cutoff)));
            Some(m)
        }
        None => None,
    };
    let dev_i = engine::FEATURES.iter().position(|x| *x == "dev_sol").unwrap();
    let mut fac_us: Vec<u64> = Vec::new();
    let mut names: rustc_hash::FxHashMap<events::Key, (String, String, events::Key)> = Default::default();
    let mut evs: Vec<ev::Ev> = Vec::with_capacity(16);
    let wallet = [0u8; 32];
    let (mut pre, mut lines, mut n) = (0u64, 0u64, 0u64);
    let fi = rugmem::fold;
    for f in &a.files {
        each_line(f, |l| {
            let Some(h) = line::parse(l) else { return true };
            evs.clear();
            let slot = ev::read(l, &wallet, &mut evs);
            if h.recv_us < end_us {
                // the start-up history: the trackers only
                pre += 1;
                if let Some((_, fx)) = facm.as_mut() {
                    fx.on_line(l, &h, &evs);
                }
                for x in &evs {
                    rug.on_ev(x);
                }
                if let Some((_, ix)) = rugm.as_mut() {
                    ix.on_line(&evs, h.kind == line::Kind::Logs);
                }
                if let Some(s) = slot {
                    rug.advance(s, 600);
                }
                rug.new.clear();
                for x in rug.results.drain(..) {
                    if let Some((_, ix)) = rugm.as_mut() {
                        ix.on_result(&x.mint, x.t0, x.secs, x.ret, x.why);
                    }
                }
                return true;
            }
            lines += 1;
            // as run(): creates first (the trader's coins), the engine, its decisions, then the tracker
            for x in evs.iter() {
                if let ev::Ev::Create(c) = x {
                    if c.in_scope {
                        names.entry(c.mint).or_insert_with(|| (c.name.clone(), c.symbol.clone(), c.creator));
                    }
                }
            }
            e.on_line(l, Instant::now());
            while let Ok(x) = erx.try_recv() {
                if let out::Out::Decision(d) = x {
                    let (name, symbol, creator) = names.get(&d.mint).cloned().unwrap_or_default();
                    let fast = rug.fast_inputs(&d.mint, d.t0, &name, &symbol).unwrap();
                    let s = m.score(&d.feats, &fast);
                    n += 1;
                    let mut rj = serde_json::Value::Null;
                    let mut fj = serde_json::Value::Null;
                    let mut xj = serde_json::Value::Null;
                    if let Some((_, fx)) = facm.as_mut() {
                        fx.set_dev(&d.mint, d.t0, d.feats[dev_i]);
                    }
                    if let (Some(xm), Some((_, fx))) = (fixm.as_ref(), facm.as_mut()) {
                        let inp = fx.inputs(&d.mint, d.t0, &name, &symbol, &creator, d.feats[dev_i]);
                        let nw = fx.new_inputs(&d.mint, d.t0, d.feats[dev_i]);
                        let sx = xm.score(&d.feats, &fast, &nw, &inp);
                        let nn = |v: &[f64]| v.iter().map(|x| if x.is_finite() { json!(x) } else { serde_json::Value::Null }).collect::<Vec<_>>();
                        let (line, fixed) = fix_set.f1fix_line(xm.cut(&fix_set.rule));
                        let pick = sx.is_finite() && sx >= line;
                        xj = json!({"s": sx, "cut": xm.cutoff, "cut_q99": xm.cutoff_q99, "model_day": xm.model_day, "new": nn(&nw), "fac": nn(&inp),
                                    "line": line, "fixed": fixed, "pick": pick, "mult": if pick { json!(fix_set.size_for(sx, line)) } else { serde_json::Value::Null }});
                    }
                    if let Some((fm, fx)) = facm.as_mut() {
                        if s >= m.cutoff {
                            let tq = Instant::now();
                            let inp = fx.inputs(&d.mint, d.t0, &name, &symbol, &creator, d.feats[dev_i]);
                            let p = fm.p(&d.feats, &fast, s, s - m.cutoff, &inp);
                            fac_us.push(tq.elapsed().as_micros() as u64);
                            fj = json!({"p": p, "model_day": fm.model_day, "inputs": inp.iter().map(|x| if x.is_finite() { json!(x) } else { serde_json::Value::Null }).collect::<Vec<_>>()});
                        }
                    }
                    if let Some((rm, ix)) = rugm.as_mut() {
                        ix.set_dev(&d.mint, d.t0, d.feats[dev_i]);
                        if s >= m.cutoff {
                            rug.settle(d.t0);
                            for x in rug.results.drain(..) {
                                ix.on_result(&x.mint, x.t0, x.secs, x.ret, x.why);
                            }
                            let fm = rug.fast.as_ref();
                            let gap = |ts: i64| fm.is_some_and(|f| f.gap(ts));
                            let inp = ix.inputs(&d.mint, d.t0, &name, &symbol, &creator, d.feats[dev_i], &gap);
                            let p = rm.p(&d.feats, &fast, s, s - m.cutoff, &inp);
                            rj = json!({"p": p, "inputs": inp.to_vec()});
                        }
                    }
                    // the fp stack (STACK_FP): fp agrees with this F1 pick? (the trader's own rule; risk gate / max open not modelled)
                    let fpi = engine::MODEL_NAMES.iter().position(|x| *x == "fp").unwrap();
                    let fp_pick = cfg::Settings::stack_fp_pick(d.scores[fpi], d.cut[fpi]).is_ok();
                    let _ = writeln!(o, "{}", json!({"rug": rj, "fac": fj, "f1fix": xj, "fp_cut": d.cut[fpi], "fp_pick": fp_pick, "mint": events::b58(&d.mint), "t0": d.t0, "c_slot": d.c_slot, "trig_slot": d.trig_slot,
                        "immediate": d.immediate, "k_nm": fi(&name), "k_sy": fi(&symbol), "fast": fast.to_vec(), "feats": d.feats.to_vec(),
                        "score": s, "cut": m.cutoff, "cut_q99": m.cutoff_q99, "model_day": m.model_day,
                        "fp_score": d.scores[engine::MODEL_NAMES.iter().position(|x| *x == "fp").unwrap()]}));
                }
            }
            for x in &evs {
                rug.on_ev(x);
            }
            if let Some((_, ix)) = rugm.as_mut() {
                ix.on_line(&evs, h.kind == line::Kind::Logs);
            }
            if let Some((_, fx)) = facm.as_mut() {
                fx.on_line(l, &h, &evs);
            }
            rug.advance(h.slot, 600);
            rug.new.clear();
            for x in rug.results.drain(..) {
                if let Some((_, ix)) = rugm.as_mut() {
                    ix.on_result(&x.mint, x.t0, x.secs, x.ret, x.why);
                }
            }
            true
        })?;
        eprintln!("{f}: {pre} history lines, {lines} lines, {n} decisions, {} rugs, fast: {} launches ({} re-created)", rug.rugs_total,
                  rug.fast.as_ref().map_or(0, |x| x.creates), rug.fast.as_ref().map_or(0, |x| x.recreates));
    }
    o.flush()?;
    if !fac_us.is_empty() {
        fac_us.sort_unstable();
        eprintln!("factory P per F1 pick (inputs + model): p50 {} us, p90 {} us, max {} us over {} picks", fac_us[fac_us.len() / 2],
                  fac_us[fac_us.len() * 9 / 10], fac_us[fac_us.len() - 1], fac_us.len());
    }
    Ok(())
}

/// `aiden-live fp-replay`: a paper model traded alone (LIVE_MODEL=fp ...) over recorded frames (see the header).
fn fp_replay(a: &Args) -> anyhow::Result<()> {
    use serde_json::json;
    anyhow::ensure!(a.env_given, "fp-replay needs --env FILE (the settings to replay, e.g. /root/aiden-bot/.env.fp)");
    let c = cfg::load(&a.env)?;
    let st = c.settings;
    anyhow::ensure!(st.model != "f1", "fp-replay replays a paper model traded alone: LIVE_MODEL={} (use f1-replay for f1)", st.model);
    let path = a.out.clone().ok_or_else(|| anyhow::anyhow!("--out FILE"))?;
    let state = a.state.clone().ok_or_else(|| anyhow::anyhow!("--state STATE.bin"))?;
    let models = a.models.clone().ok_or_else(|| anyhow::anyhow!("--models DIR"))?;
    let mi = st.model_index().unwrap();
    let mut o = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let ms = ModelSet::load(&models)?;
    let (q99, _) = read_q99(&models);
    let day = ms.last_day.clone();
    eprintln!("fp-replay: settings {} (fingerprint {}), model {} rule {} size {}, weather pause {} theta {}; models {models} last day {day}: cut {:.6} q99 {:.6}",
              a.env.display(), st.fingerprint(), st.model, st.rule, st.size_text(), st.weather_pause as u8,
              st.theta_override().map_or(format!("meta.json {}", read_theta(&models)), |t| format!("WEATHER_THETA {t}")), ms.cut[mi], q99[mi]);
    let mut e = Engine::new();
    e.models = Some(Arc::new(ms));
    let (end_ts, ver) = state::load_any(&state, &mut e)?;
    let end_us = end_ts as u64 * 1_000_000;
    eprintln!("engine state v{ver} to {end_ts}");
    let (etx, erx) = crossbeam_channel::unbounded::<out::Out>();
    e.live = true;
    e.out = Some(etx);
    let (mut pre, mut lines, mut n, mut want_n, mut diff) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for f in &a.files {
        each_line(f, |l| {
            let Some(h) = line::parse(l) else { return true };
            if h.recv_us < end_us {
                pre += 1;
                return true;
            }
            lines += 1;
            e.on_line(l, Instant::now());
            while let Ok(x) = erx.try_recv() {
                if let out::Out::Decision(d) = x {
                    n += 1;
                    // as Trader::on_decision for a model other than f1
                    let score = d.scores[mi];
                    let cut = if st.rule == "q99" { q99[mi] } else { d.cut[mi] };
                    let (raw, paused) = st.rule_pick(score, cut, d.wx);
                    let want = raw && !paused;
                    want_n += want as u64;
                    diff += (want != d.buy[mi] || raw != d.buy_raw[mi]) as u64;
                    let nf = |x: f64| if x.is_finite() { json!(x) } else { serde_json::Value::Null };
                    let _ = writeln!(o, "{}", json!({"mint": events::b58(&d.mint), "t0": d.t0, "c_slot": d.c_slot, "trig_slot": d.trig_slot,
                        "model_day": day, "score": nf(score), "cut": nf(cut), "crash30": nf(d.wx.0), "wx_n": d.wx.1,
                        "engine_paused": d.wx.2, "raw": raw, "paused": paused, "want": want,
                        "size_sol": if want { json!(st.size_for(score, cut)) } else { serde_json::Value::Null },
                        "paper_buy": d.buy[mi], "paper_buy_raw": d.buy_raw[mi]}));
                }
            }
            true
        })?;
        eprintln!("{f}: {pre} lines before the state's end, {lines} lines, {n} decisions, {want_n} buys, {diff} differ from the engine's paper flags");
    }
    o.flush()?;
    Ok(())
}

/// `aiden-live whale-replay`: LIVE_MODEL=whale over recorded frames in aiden-live's order (see the header).
fn whale_replay(a: &Args) -> anyhow::Result<()> {
    use serde_json::json;
    let path = a.out.clone().ok_or_else(|| anyhow::anyhow!("--out FILE"))?;
    let mut o = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let mut e = Engine::new();
    if let Some(m) = &a.models {
        e.models = Some(Arc::new(ModelSet::load(m)?));
    }
    let (etx, erx) = crossbeam_channel::unbounded::<out::Out>();
    e.live = true;
    e.out = Some(etx);
    let mut w = whale::WhaleMem::new(whale::Rule { min_prior_buys: a.min_prior_buys.max(1), ..whale::Rule::default() });
    if let Some(f) = &a.whale_history {
        let (h, st) = whale::WhaleHist::load(Path::new(f))?;
        eprintln!("whale history {f}: {st:?}");
        w.hist = h;
    }
    let mut lix = match &a.links {
        Some(f) => {
            let lf = links::load(Path::new(f))?;
            eprintln!("link file {f}: built_at {}, {} whales, {} edges", lf.built_at, lf.whales.len(), lf.edges.len());
            Some(links::LinkIndex::new(&lf))
        }
        None => None,
    };
    let dev_i = engine::FEATURES.iter().position(|x| *x == "dev_sol").unwrap();
    let mut evs: Vec<ev::Ev> = Vec::with_capacity(16);
    let wallet = [0u8; 32];
    let (mut lines, mut n, mut buys, mut c2n) = (0u64, 0u64, 0u64, 0u64);
    for f in &a.files {
        each_line(f, |l| {
            let Some(_h) = line::parse(l) else { return true };
            lines += 1;
            evs.clear();
            let _ = ev::read(l, &wallet, &mut evs);
            for x in &evs {
                match x {
                    ev::Ev::Create(c) => w.on_create_at(&c.mint, &c.creator, c.ts, c.slot),
                    ev::Ev::Trade(t) => w.on_early_trade(&t.mint, t.slot, t.is_buy, &t.user),
                    _ => {}
                }
            }
            e.on_line(l, Instant::now());
            while let Ok(x) = erx.try_recv() {
                if let out::Out::Decision(d) = x {
                    n += 1;
                    let dev = d.feats[dev_i];
                    let dd = w.decide_full(&d.mint, d.t0, d.trig_slot, dev);
                    // buy = the signal to trade (trusted-checked with --min-prior-buys > 1); by / w_* = the rule's trigger
                    let (k, hit) = (dd.key, dd.rule_hit.clone());
                    buys += dd.hit.is_some() as u64;
                    let mut v = json!({"type": "dec", "mint": events::b58(&d.mint), "t0": d.t0, "c_slot": d.c_slot, "trig_slot": d.trig_slot,
                        "dev_sol": if dev.is_finite() { json!(dev) } else { serde_json::Value::Null }, "dev4": k, "buy": dd.hit.is_some(),
                        "by": hit.as_ref().map(|h| events::b58(&h.by)), "by_t0": hit.as_ref().map(|h| h.by_t0), "w_ets": hit.as_ref().map(|h| h.whale.ets),
                        "w_sol": hit.as_ref().map(|h| h.whale.sol as f64 / 1e9), "w_user": hit.as_ref().map(|h| events::b58(&h.whale.user)),
                        "prev": hit.as_ref().map(|h| h.prev)});
                    // participants (creator first) for the link sidecar; trigger whales + the c2 verdict with --links
                    v["parts"] = json!(dd.parts.iter().map(events::b58).collect::<Vec<_>>());
                    if let Some(t) = &dd.trust {
                        v["rule_buy"] = json!(true);
                        v["trusted"] = json!(t.ok);
                        v["w_count"] = json!(t.count);
                        v["w_count_user"] = json!(events::b58(&t.user));
                    }
                    if let Some(h) = &hit {
                        v["trig"] = json!(h.trig.iter().map(events::b58).collect::<Vec<_>>());
                        if let Some(ix) = lix.as_mut() {
                            let t = Instant::now();
                            let r = ix.check(d.t0, &dd.parts, &h.trig);
                            c2n += r.ok as u64;
                            v["c2"] = json!(r.ok);
                            v["linked"] = json!(r.linked);
                            v["link"] = json!({"wallet": r.wallet.map(|x| events::b58(&x)), "via": r.via.map(|x| events::b58(&x)),
                                               "trig": r.trig.map(|x| events::b58(&x)), "cluster": r.cluster.map(|x| events::b58(&x)),
                                               "us": t.elapsed().as_secs_f64() * 1e6});
                        }
                    }
                    let _ = writeln!(o, "{v}");
                }
            }
            for x in &evs {
                if let ev::Ev::Trade(t) = x {
                    if let Some((wh, keyed)) = w.on_trade_any(&t.mint, t.slot, t.ts, t.is_buy, t.sol, &t.user) {
                        let _ = writeln!(o, "{}", json!({"type": "whale", "mint": events::b58(&t.mint), "ets": wh.ets, "slot": wh.slot,
                            "sol": wh.sol as f64 / 1e9, "user": events::b58(&wh.user), "keyed": keyed}));
                    }
                }
            }
            true
        })?;
        let (ix, cr) = w.sizes();
        eprintln!("{f}: {lines} lines, {n} decisions, {} whales ({} on any launch), {buys} buy signals, {c2n} c2; index {ix} launches, {cr} creates waiting; RSS {} MB",
                  w.whales, w.whales_all, rss_kb("VmRSS:") / 1024);
    }
    o.flush()?;
    Ok(())
}

fn main() {
    let a = args();
    let r: anyhow::Result<()> = match a.cmd.as_str() {
        // the wallet: secrets/live-wallet.json (mode 600, dir 700) + secrets/live-wallet.pubkey; prints the pubkey only
        // `--key-file F`: another wallet (F + F with extension .pubkey, e.g. secrets/live-fp-wallet.json for aiden-live-fp)
        "keygen" => match &a.key_file {
            None => sol::keygen(Path::new("/root/aiden-bot/secrets/live-wallet.json"), Path::new("/root/aiden-bot/secrets/live-wallet.pubkey")),
            Some(f) => sol::keygen(Path::new(f), &Path::new(f).with_extension("pubkey")),
        }
        .map(|pk| println!("{pk}")),
        "pubkey" => cfg::load(&a.env).and_then(|c| sol::load_wallet(&c.paths.key, &c.paths.pubkey_expected))
            .map(|k| println!("{}", sol::b58(&sol::pubkey_of(&k)))),
        "fingerprint" => cfg::load(&a.env).map(|c| {
            println!("{}\n{}", cfg::phrase(&c.paths.pubkey_expected), c.settings.fingerprint());
        }),
        "config" => cfg::load(&a.env).map(|c| println!("{}", cfg::describe(&c))),
        "jup-sim" => jup_sim(&a),
        "rugmem-replay" => rug_replay(&a),
        "f1-replay" => f1_replay(&a),
        "fp-replay" => fp_replay(&a),
        "whale-replay" => whale_replay(&a),
        _ => run(&a),
    };
    if let Err(err) = r {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}
