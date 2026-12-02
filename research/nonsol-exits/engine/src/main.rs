//! aiden-paper: a PAPER-ONLY pump.fun launch bot. No keys, no wallet, no transactions.
//!
//!   aiden-paper                                   live: warm state + catch-up from the recordings, then the socket
//!   aiden-paper --replay FILE.ndjson.gz ...       deterministic replay of recorded relay files (tests, parity)
//!
//! Options: --models DIR (models/), --out DIR (data/), --socket PATH, --frames DIR, --exclude-wallets JSON,
//!          --stop-after-us N (replay: stop at the first line received after N), --no-catchup,
//!          --state FILE (state to start from; default MODELS/state.bin; v1 or v2),
//!          --cold (empty history), --no-models (no scores, no buys),
//!          --research (write OUT/launches.jsonl.gz: one row per launch, its 60 inputs + weather + outcome; with
//!            --research-full also all_creates / early_buyers / paths) instead of decisions/outcomes/trades,
//!          --save-state DAY=PATH (replay, repeatable): write the complete state (v2) as of the end of UTC day DAY,
//!            i.e. right before the first relay file of a later day (or at the end of the file list).

mod engine;
mod events;
mod feed;
mod gf;
mod line;
mod model;
mod out;
mod snap;
mod state;
mod textnorm;

use engine::{Engine, ModelSet, now_us};
use out::Out;
use rustc_hash::FxHashSet;
use std::io::BufRead;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

struct Args {
    replay: Vec<String>,
    models: String,
    out: String,
    socket: String,
    frames: String,
    exclude: Option<String>,
    stop_after_us: u64,
    catchup: bool,
    /// research build: start from an empty history (no state.bin)
    cold: bool,
    /// research build: no models (scores null, no buys)
    no_models: bool,
    /// research build: write the research dataset files instead of decisions/outcomes/trades
    research: bool,
    research_full: bool,
    /// research: sol (default) | nonsol | all (see Engine::scope)
    scope: u8,
    state: Option<String>,
    save_states: Vec<(String, String)>,
    /// nonsol-exits research: non-SOL per-trade paths (csv.gz)
    paths: Option<String>,
}

fn args() -> Args {
    let mut a = Args {
        replay: vec![], models: "models".into(), out: "data".into(), socket: feed::SOCKET.into(),
        frames: "/root/pump-feed/data/frames".into(), exclude: None, stop_after_us: u64::MAX, catchup: true,
        cold: false, no_models: false, research: false, research_full: false, scope: 0, state: None, save_states: vec![], paths: None,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let mut in_replay = false;
    while i < v.len() {
        let s = v[i].as_str();
        let mut val = || {
            i += 1;
            v.get(i).cloned().unwrap_or_else(|| panic!("{s} needs a value"))
        };
        match s {
            "--replay" => in_replay = true,
            "--models" => a.models = val(),
            "--out" => a.out = val(),
            "--socket" => a.socket = val(),
            "--frames" => a.frames = val(),
            "--exclude-wallets" => a.exclude = Some(val()),
            "--stop-after-us" => a.stop_after_us = val().parse().expect("--stop-after-us"),
            "--no-catchup" => a.catchup = false,
            "--cold" => a.cold = true,
            "--no-models" => a.no_models = true,
            "--research" => a.research = true,
            "--research-full" => {
                a.research = true;
                a.research_full = true;
            }
            "--state" => a.state = Some(val()),
            "--scope" => {
                a.scope = match val().as_str() {
                    "sol" => 0,
                    "nonsol" => 1,
                    "all" => 2,
                    o => panic!("--scope sol|nonsol|all, not {o}"),
                }
            }
            "--paths" => a.paths = Some(val()),
            "--save-state" => {
                let v = val();
                let (d, p) = v.split_once('=').expect("--save-state DAY=PATH");
                a.save_states.push((d.to_string(), p.to_string()));
            }
            "-h" | "--help" => {
                eprintln!("see src/main.rs header / README.md");
                std::process::exit(0);
            }
            f if in_replay && !f.starts_with("--") => a.replay.push(f.to_string()),
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    a
}

fn shape_cut(ms: &ModelSet) -> String {
    let mut s = if ms.shape.is_some() { format!("{:.6}", ms.cut[2]) } else { "- (no shape model in meta.json)".into() };
    s += &if ms.copy.is_some() { format!(" copy {:.6}", ms.cut[3]) } else { " copy - (no copy model in meta.json)".into() };
    s += &if !ms.ens.is_empty() { format!(" ens {:.6} ({} boosters, busy gate)", ms.cut[4], ms.ens.len()) } else { " ens - (no ens model in meta.json)".into() };
    s += &if ms.fp.is_some() { format!(" fp {:.6}", ms.cut[5]) } else { " fp - (no fp model in meta.json)".into() };
    s += &format!(", weather_theta {}", ms.theta);
    s
}

fn rss_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines().find(|l| l.starts_with(field)).and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
    }).unwrap_or(0)
}

fn pct(v: &[f32], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s: Vec<f32> = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * q).round() as usize] as f64
}

fn load_engine(a: &Args) -> anyhow::Result<(Engine, i64)> {
    let t = Instant::now();
    let mut e = Engine::new();
    e.research = a.research;
    e.scope = a.scope;
    if let Some(p) = &a.paths {
        let mut w = flate2::write::GzEncoder::new(std::io::BufWriter::new(std::fs::File::create(p)?), flate2::Compression::new(3));
        use std::io::Write;
        w.write_all(b"mint,t0,c_slot,k,rel,rts,vsr,vtr,fee,is_buy,sol,tokens,late,ret_eng,why_eng,gap\n")?;
        e.paths = Some(crate::engine::PathDump { w, tails: Default::default(), q: Default::default(), n_launch: 0, n_rows: 0, n_late: 0, n_drop: 0 });
        eprintln!("paths: non-SOL trade paths to {p} (up to t0 + {} s)", crate::engine::PATH_S);
    }
    if a.scope != 0 {
        eprintln!("scope {}: every non-Mayhem launch (any quote mint), shared history; non-SOL amounts on the SOL-equivalent scale",
                  ["sol", "nonsol", "all"][a.scope as usize]);
    }
    if a.no_models {
        eprintln!("no models (--no-models): scores null, no buys");
    } else {
        let ms = ModelSet::load(&a.models)?;
        eprintln!("models from {} (last day {}, exported {}): cutoffs base {:.6} template {:.6} shape {}", a.models, ms.last_day,
                  ms.exported_at, ms.cut[0], ms.cut[1], shape_cut(&ms));
        e.models = Some(Arc::new(ms));
    }
    let (end_ts, ver) = if a.cold {
        eprintln!("cold start (--cold): empty history, no state.bin");
        (0, 0)
    } else {
        let p = a.state.clone().unwrap_or_else(|| format!("{}/state.bin", a.models));
        state::load_any(&p, &mut e)?
    };
    eprintln!("warm state v{ver} to {end_ts}: {} creators, {} names, {} wallets, shape windows: {} wallets seen, {} with results, \
               copy keys {}, theme words {}, weather {}, fp groups k_ix/k_full/k_lay {}/{}/{}, launches in flight {} ({:.1}s, RSS {} MB)", e.hist.cr.len(), e.hist.nm.len(),
              e.hist.w.len(), e.hist.wseen.len(), e.hist.wres.len(), e.hist.cp_seen.len(), e.hist.th_seen.len(), e.hist.wx.len(),
              e.hist.gf.seen[0].len(), e.hist.gf.seen[1].len(), e.hist.gf.seen[2].len(),
              e.pending(), t.elapsed().as_secs_f64(), rss_kb("VmRSS:") / 1024);
    if e.hist.gf_missing {
        eprintln!("WARNING: the state has no fp section (written before the fp model): fp group windows start empty");
    }
    if let Some(p) = &a.exclude {
        let list: Vec<String> = serde_json::from_str(&std::fs::read_to_string(p)?)?;
        e.exclude = list.iter().filter_map(|s| events::from_b58(s)).collect();
        eprintln!("excluding {} wallets' trades (parity with skadoosh facts)", e.exclude.len());
    }
    Ok((e, end_ts))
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
                    break; // a partial last line
                }
                n += 1;
                if !f(&buf[..buf.len() - 1]) {
                    break;
                }
            }
            Err(_) => break, // truncated gzip (being written)
        }
    }
    Ok(n)
}

fn state_json(e: &Engine, feed: Option<&feed::Feed>, started: SystemTime, mode: &str) -> String {
    let s = &e.stats;
    let m = e.models.as_ref();
    serde_json::json!({
        "mode": mode,
        "now_us": now_us(),
        "started": started.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "connected": feed.map(|f| f.connected),
        "reconnects": feed.map(|f| f.reconnects),
        "lines": s.lines, "events": s.events,
        "launches_in_scope": s.creates_in_scope, "out_of_scope": s.creates_out_of_scope,
        "tracked_now": e.pending(), "decisions": s.decisions, "decided_immediately": s.decided_immediately,
        "finalized": s.finalized, "gap_launches": s.gap_launches, "holes": s.holes,
        "late_slot01_trades": s.late01_trades, "orphans_used": s.orphans_used,
        "buys": per_model(&s.buys),
        "closed": per_model(&s.closed),
        "net_sol": per_model(&s.net_sol),
        "weather": {
            "theta": m.map(|m| if m.theta.is_finite() { serde_json::json!(m.theta) } else { serde_json::Value::Null }),
            "crash30": if s.last_wx.0.is_finite() { serde_json::json!(s.last_wx.0) } else { serde_json::Value::Null },
            "n": s.last_wx.1,
            "paused_now": m.is_some_and(|m| s.last_wx.0 >= m.theta),
            "paused_decisions": s.paused_decisions,
            "paused_buys": per_model(&s.paused_buys),
            "paused_closed": per_model(&s.paused_closed),
            "paused_net_sol": per_model(&s.paused_net_sol),
        },
        "fp": {"decisions_without_create_tx": s.fx_missing_at_dec, "keys_moved_after_decision": {"k_ix": s.gf_key_moved[0], "k_full": s.gf_key_moved[1], "k_lay": s.gf_key_moved[2]}},
        "decision_us_since_recv": {"p50": pct(&s.lat_us, 0.5), "p99": pct(&s.lat_us, 0.99), "n": s.lat_us.len()},
        "decision_proc_us": {"p50": pct(&s.proc_us, 0.5), "p99": pct(&s.proc_us, 0.99)},
        "speculative_compute_us": {"p50": pct(&s.spec_us, 0.5), "p99": pct(&s.spec_us, 0.99)}, "decisions_computed_at_trigger": s.spec_miss, "decisions_patched_at_trigger": s.spec_patched,
        "decision_ms_since_create": {"p50": pct(&s.since_create_ms, 0.5), "p99": pct(&s.since_create_ms, 0.99)},
        "model_day": m.map(|m| m.last_day.clone()), "model_exported": m.map(|m| m.exported_at.clone()),
        "cutoff": m.map(|m| per_model(&m.cut)),
        "chain_clock": e.clock, "max_slot": e.max_slot,
        "rss_mb": rss_kb("VmRSS:") / 1024, "peak_rss_mb": rss_kb("VmHWM:") / 1024,
    }).to_string()
}

/// {"base": .., ..., "fp": ..} of per-model values (serde_json writes NaN / infinite as null).
fn per_model<T: Copy + Into<serde_json::Value>>(v: &[T; engine::NM]) -> serde_json::Value {
    serde_json::Value::Object(engine::MODEL_NAMES.iter().zip(v.iter()).map(|(n, x)| (n.to_string(), (*x).into())).collect())
}

fn trim_samples(e: &mut Engine) {
    for v in [&mut e.stats.proc_us, &mut e.stats.lat_us, &mut e.stats.since_create_ms, &mut e.stats.spec_us] {
        if v.len() > 20_000 {
            v.drain(..v.len() - 10_000);
        }
    }
}

fn replay(a: &Args) -> anyhow::Result<()> {
    let (mut e, _) = load_engine(a)?;
    let (tx, rx) = crossbeam_channel::unbounded();
    let dir = a.out.clone();
    let (research, full) = (a.research, a.research_full);
    let w = std::thread::spawn(move || if research { out::run_research(rx, dir, full) } else { out::run(rx, dir) });
    e.out = Some(tx.clone());
    let t = Instant::now();
    let mut bytes = 0u64;
    let stop = a.stop_after_us;
    let mut saves = a.save_states.clone();
    let mut last_day = String::new();
    let mut stopped = false;
    let file_day = |f: &str| std::path::Path::new(f).parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).unwrap_or("").to_string();
    let save_due = |e: &Engine, saves: &mut Vec<(String, String)>, upto: &dyn Fn(&str) -> bool| -> anyhow::Result<()> {
        for (d, p) in saves.iter().filter(|(d, _)| upto(d)) {
            let end = day_start(d)? + 86400;
            let n = snap::save(e, p, end)?;
            eprintln!("state v2 as of the end of {d} (end_ts {end}, clock {}, {} launches in flight): {p} ({} bytes)", e.clock, e.pending(), n);
        }
        saves.retain(|(d, _)| !upto(d));
        Ok(())
    };
    for f in &a.replay {
        let fd = file_day(f);
        if !last_day.is_empty() && fd > last_day {
            save_due(&e, &mut saves, &|d: &str| d < fd.as_str())?;
        }
        last_day = last_day.max(fd.clone());
        let ft = Instant::now();
        let mut done = false;
        let n = each_line(f, |l| {
            bytes += l.len() as u64 + 1;
            if stop != u64::MAX {
                if let Some(h) = line::parse(l) {
                    if h.recv_us > stop {
                        done = true;
                        return false;
                    }
                }
            }
            e.on_line(l, Instant::now());
            true
        })?;
        if a.research {
            eprintln!("{f}: {n} lines in {:.1}s, {} decisions so far, tracked {}; creates in scope {} out {}, finalized {} (gap {}), holes {}, RSS {} MB",
                      ft.elapsed().as_secs_f64(), e.stats.decisions, e.pending(), e.stats.creates_in_scope, e.stats.creates_out_of_scope,
                      e.stats.finalized, e.stats.gap_launches, e.stats.holes, rss_kb("VmRSS:") / 1024);
        } else {
            eprintln!("{f}: {n} lines in {:.1}s, {} decisions so far, tracked {}", ft.elapsed().as_secs_f64(), e.stats.decisions, e.pending());
        }
        trim_samples(&mut e);
        if done {
            stopped = true;
            break;
        }
    }
    if !stopped {
        let ld = last_day.clone();
        save_due(&e, &mut saves, &|d: &str| d <= ld.as_str())?;
    }
    if !saves.is_empty() {
        anyhow::bail!("states not saved (their day was not fully replayed): {saves:?}");
    }
    if e.paths.is_some() {
        e.flush_paths(true);
        let pd = e.paths.take().unwrap();
        eprintln!("paths: {} launches, {} rows ({} late = arrived after the 150 s finalize; {} late trades with ts - t0 <= 150 left out)", pd.n_launch, pd.n_rows, pd.n_late, pd.n_drop);
        pd.w.finish()?;
    }
    let el = t.elapsed().as_secs_f64();
    let s = &e.stats;
    eprintln!("replay: {} lines ({:.0} MB) in {el:.1}s = {:.0} lines/s; launches {} in scope ({} out), {} decisions ({} immediate), \
               {} finalized ({} gap), buys base {} template {} shape {} copy {} ens {} fp {} (weather-paused decisions {}, paused buys {:?}), late slot-0/1 trades {}, orphans used {}, holes {}, key moves {}, no quote mint {}; \
               fp: decisions without the create tx {}, group keys moved after the decision (k_ix, k_full, k_lay) {:?}",
              s.lines, bytes as f64 / 1e6, s.lines as f64 / el, s.creates_in_scope, s.creates_out_of_scope, s.decisions,
              s.decided_immediately, s.finalized, s.gap_launches, s.buys[0], s.buys[1], s.buys[2], s.buys[3], s.buys[4], s.buys[5], s.paused_decisions, s.paused_buys, s.late01_trades, s.orphans_used, s.holes,
              s.key_moved, s.creates_no_quote, s.fx_missing_at_dec, s.gf_key_moved);
    if a.scope != 0 {
        eprintln!("nonsol: {} non-SOL launches, {} of their trades converted ({} by the k fallback, {} off k by > 1e-6)",
                  s.q_launches, s.q_trades, s.q_fallback, s.q_kdev);
    }
    eprintln!("decision processing µs (line read -> decided, last {} decisions): p50 {:.1} p90 {:.1} p99 {:.1} max {:.1}",
              s.proc_us.len(), pct(&s.proc_us, 0.5), pct(&s.proc_us, 0.9), pct(&s.proc_us, 0.99), pct(&s.proc_us, 1.0));
    eprintln!("speculative features+scores (when a slot-0/1 trade arrives, off the decision path): p50 {:.1} p99 {:.1} µs; \
               decisions that had to update at the trigger: {} ({} by patching counts + rescoring)", pct(&s.spec_us, 0.5),
              pct(&s.spec_us, 0.99), s.spec_miss, s.spec_patched);
    eprintln!("net SOL at 0.1: base {:+.3} ({} trades), template {:+.3} ({} trades), shape {:+.3} ({} trades), copy {:+.3} ({} trades), ens {:+.3} ({} trades), fp {:+.3} ({} trades); \
               paused buys would have made {:?} SOL; peak RSS {} MB",
              s.net_sol[0], s.closed[0], s.net_sol[1], s.closed[1], s.net_sol[2], s.closed[2], s.net_sol[3], s.closed[3], s.net_sol[4], s.closed[4], s.net_sol[5], s.closed[5],
              s.paused_net_sol, rss_kb("VmHWM:") / 1024);
    let _ = tx.send(Out::State(state_json(&e, None, SystemTime::now(), "replay")));
    let _ = tx.send(Out::Stop);
    drop(tx);
    e.out = None;
    let _ = w.join();
    Ok(())
}

/// Relay files from `from_ts`'s UTC day on, in time order.
fn relay_files(frames: &str, from_ts: i64) -> Vec<String> {
    let mut days: Vec<String> = std::fs::read_dir(frames).map(|r| r.filter_map(|d| d.ok()?.file_name().into_string().ok()).collect()).unwrap_or_default();
    days.sort();
    let first = {
        let d = from_ts.div_euclid(86400);
        // civil date from days since epoch
        let (y, m, dd) = civil(d);
        format!("{y:04}-{m:02}-{dd:02}")
    };
    let mut out = vec![];
    for d in days.into_iter().filter(|d| d.len() == 10 && *d >= first) {
        let mut fs: Vec<String> = std::fs::read_dir(format!("{frames}/{d}")).map(|r| r.filter_map(|x| x.ok()?.file_name().into_string().ok()).collect()).unwrap_or_default();
        fs.retain(|f| f.starts_with("relay-") && f.ends_with(".ndjson.gz") && f.len() == "relay-00.ndjson.gz".len());
        fs.sort();
        out.extend(fs.into_iter().map(|f| format!("{frames}/{d}/{f}")));
    }
    out
}

/// Unix seconds of a UTC day's start ("YYYY-MM-DD").
fn day_start(d: &str) -> anyhow::Result<i64> {
    let p: Vec<i64> = d.split('-').map(|x| x.parse::<i64>()).collect::<Result<_, _>>()?;
    anyhow::ensure!(p.len() == 3, "bad day {d}");
    let (y, m, dd) = (p[0] - (p[1] <= 2) as i64, p[1], p[2]);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + dd - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Ok((era * 146097 + doe - 719468) * 86400)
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

fn meta_mtime(dir: &str) -> Option<SystemTime> {
    std::fs::metadata(format!("{dir}/meta.json")).and_then(|m| m.modified()).ok()
}

fn live(a: &Args) -> anyhow::Result<()> {
    let started = SystemTime::now();
    let (mut e, end_ts) = load_engine(a)?;
    let (tx, rx) = crossbeam_channel::unbounded();
    let dir = a.out.clone();
    std::thread::Builder::new().name("writer".into()).spawn(move || out::run(rx, dir))?;
    // model hot-reload: a background thread watches meta.json, parses, and hands over a ready ModelSet
    let (mtx, mrx) = crossbeam_channel::bounded::<Arc<ModelSet>>(2);
    {
        let mdir = a.models.clone();
        let mut seen = meta_mtime(&mdir);
        std::thread::Builder::new().name("model-watch".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(2));
            let m = meta_mtime(&mdir);
            if m != seen {
                std::thread::sleep(Duration::from_millis(500)); // let the exporter finish its renames
                match ModelSet::load(&mdir) {
                    Ok(ms) => {
                        seen = m;
                        eprintln!("models reloaded: last day {}, cutoffs base {:.6} template {:.6} shape {}", ms.last_day, ms.cut[0], ms.cut[1], shape_cut(&ms));
                        if mtx.send(Arc::new(ms)).is_err() {
                            return;
                        }
                    }
                    Err(err) => eprintln!("model reload failed (keeping the current models): {err:#}"),
                }
            }
        })?;
    }
    let mut feed = feed::Feed::new(&a.socket);
    feed.connect(); // connect first: pump-feed keeps what we don't read yet while we catch up
    let connected_at = Instant::now();
    // catch-up from the recordings: same code path, no output
    let mut dedupe: FxHashSet<(u64, bool)> = FxHashSet::default();
    let mut dedupe_until_us = 0u64;
    if a.catchup {
        e.catchup = true;
        let t = Instant::now();
        let mut progress: rustc_hash::FxHashMap<String, u64> = Default::default();
        let mut complete: FxHashSet<String> = FxHashSet::default();
        let mut prev_last = String::new();
        let mut last_recv = 0u64;
        let mut tail: std::collections::VecDeque<(u64, u64, bool)> = std::collections::VecDeque::new();
        loop {
            let files = relay_files(&a.frames, end_ts);
            let Some(last) = files.last().cloned() else { break };
            if last == prev_last {
                break; // no new hour since the last pass: the socket covers the rest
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
        let s = &e.stats;
        eprintln!("catch-up from {end_ts}: {} lines in {:.1}s, {} decisions, buys base {} template {} shape {} copy {} ens {} fp {}, up to recv {}; RSS {} MB",
                  s.lines, t.elapsed().as_secs_f64(), s.decisions, s.buys[0], s.buys[1], s.buys[2], s.buys[3], s.buys[4], s.buys[5], last_recv, rss_kb("VmRSS:") / 1024);
        e.catchup = false;
    }
    e.live = true;
    e.out = Some(tx.clone());
    eprintln!("live on {}", a.socket);
    let mut next_state = Instant::now();
    let mut next_touch = Instant::now();
    let mut skipped = 0u64;
    loop {
        let dd = &mut dedupe;
        feed.poll(|l| {
            let read_at = Instant::now();
            if !dd.is_empty() {
                if let Some(h) = line::parse(l) {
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
            }
            e.on_line(l, read_at);
        });
        if let Ok(ms) = mrx.try_recv() {
            e.set_models(ms);
        }
        let now = Instant::now();
        if now >= next_touch {
            if let Some(m) = &e.models {
                std::hint::black_box(m.touch());
            }
            next_touch = now + Duration::from_secs(1);
        }
        if now >= next_state {
            let _ = tx.send(Out::State(state_json(&e, Some(&feed), started, "live")));
            trim_samples(&mut e);
            next_state = now + Duration::from_secs(10);
        }
    }
}

fn fx(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in b {
        h ^= *x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let a = args();
    let r = if a.replay.is_empty() { live(&a) } else { replay(&a) };
    if let Err(err) = r {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}
