//! Output, off the hot thread: records go through a channel to a writer thread that formats and appends them
//! (data/decisions.jsonl, trades.jsonl, outcomes.jsonl, state.json). The hot thread never formats or touches a file.

use crate::engine::{FEATURES, MODEL_NAMES, NM};
use crate::events::{Key, b58};
use crossbeam_channel::Receiver;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

pub struct DecisionRec {
    pub mint: Key,
    pub t0: i64,
    pub c_slot: u64,
    pub trig_slot: u64,
    pub create_recv_us: u64,
    pub trig_recv_us: u64,
    pub now_us: u64,
    pub proc_us: f32,
    pub immediate: bool,
    pub feats: [f64; crate::engine::NF],
    pub scores: [f64; NM],
    pub cut: [f64; NM],
    pub buy: [bool; NM],
    pub buy_raw: [bool; NM],
    /// weather: (crash30, n, paused)
    pub wx: (f64, u32, bool),
    pub model_day: String,
}

pub struct TradeRec {
    pub model: &'static str,
    pub mint: Key,
    pub t0: i64,
    pub score: f64,
    pub cutoff: f64,
    pub entry: (f64, f64, f64),
    pub hole: bool,
    pub exit: (f64, f64, f64),
    pub why: u8,
    pub secs: f64,
    pub ret: f64,
    pub net_sol: f64,
    pub decided_recv_us: u64,
    pub gap: bool,
    /// weather at the decision (crash30, n): written in paused.jsonl only
    pub wx: (f64, u32),
}

pub struct OutcomeRec {
    pub mint: Key,
    pub t0: i64,
    pub ret: f64,
    pub gap: bool,
    pub why: u8,
    pub secs: f64,
    pub n_trades: u32,
    pub late01: u32,
}

/// Research mode (--research): every create seen (all quotes, Mayhem too).
pub struct CreateRec {
    pub mint: Key,
    pub ts: i64,
    pub slot: u64,
    pub recv_us: u64,
    pub name: String,
    pub symbol: String,
    pub uri: String,
    pub creator: Key,
    pub quote_mint: Option<Key>,
    pub mayhem: bool,
    pub in_scope: bool,
    pub vsr: Option<u64>,
    pub vtr: Option<u64>,
    pub rtr: Option<u64>,
    pub supply: Option<u64>,
}

/// Research mode: one early buyer of a launch (not the creator, buying in slots 0-1; complete data at finalize).
pub struct BuyerRec {
    pub user: Key,
    pub order: u32,
    pub first_rel: u32,
    pub n_buys: u32,
    pub lamports: u64,
    pub sell_lamports_150: u64,
    pub at_decision: bool,
}

/// Research mode: one slot of a launch's market path (execution order, trades with ts <= t0 + 150 s).
pub struct SlotRec {
    pub rel: u32,
    pub ts_rel: i64,
    pub n: u32,
    pub open_vsr: i64,
    pub open_vtr: i64,
    pub vsr: i64,
    pub vtr: i64,
    pub fee_bps: f64,
    pub hi_vsr: i64,
    pub hi_vtr: i64,
    pub lo_vsr: i64,
    pub lo_vtr: i64,
    pub hi_first: bool,
    pub buy_lamports: u64,
    pub sell_lamports: u64,
    pub creator_buy_lamports: u64,
    pub creator_sell_lamports: u64,
    pub eb_sell_lamports: u64,
}

/// Research mode: one in-scope launch at finalize (decision inputs + outcome + early buyers + path).
pub struct ResearchRec {
    pub mint: Key,
    pub t0: i64,
    pub c_slot: u64,
    pub trig_slot: u64,
    pub immediate: bool,
    pub create_recv_us: u64,
    pub name: String,
    pub symbol: String,
    pub uri: String,
    pub creator: Key,
    pub feats: [f64; crate::engine::NF],
    pub wx: (f64, u32),
    pub ret: f64,
    pub why: u8,
    pub secs: f64,
    pub gap: bool,
    pub hole: bool,
    pub entry: (f64, f64, f64),
    pub exit: (f64, f64, f64),
    pub n_trades: u32,
    pub late01: u32,
    pub creator_sell_lamports: u64,
    pub buyers: Vec<BuyerRec>,
    pub path: Vec<SlotRec>,
    /// the operator fingerprint / layout fields at finalize (complete data, as the research read them)
    pub fp: Option<Box<FpRec>>,
    /// --scope nonsol/all: (quote mint, initial virtual quote reserves) of a non-SOL launch; None for SOL launches
    pub quote: Option<(Key, u64)>,
}

/// Research mode: a launch's fingerprint fields at finalize (fp_extract.py's names where they exist).
pub struct FpRec {
    pub has_tx: bool,
    pub tx_at_decision: bool,
    pub k_ix: String,
    pub cu_price: Option<u64>,
    pub tip: Option<u64>,
    pub n_tip: Option<u32>,
    pub alt: Option<bool>,
    pub n_signers: Option<u32>,
    pub payer_not_creator: bool,
    pub payer_buy: f64,
    pub bw5: u32,
    pub mtx_max: u32,
    /// "round(x, 2) * 100 | min(bw5, 12) | min(mtx_max, 6)"
    pub k_lay: String,
    /// per key kind (k_ix, k_full, k_lay): final key != the key at the decision
    pub key_moved: [bool; 3],
    /// k_lay at the decision, and the group-window generation at the decision / at finalize (which launches' group
    /// info was known when: the parity check's explanation of live-vs-research differences)
    pub k_lay_dec: String,
    pub gn_dec: u64,
    pub gn_fin: u64,
}

pub enum Out {
    Create(Box<CreateRec>),
    Research(Box<ResearchRec>),
    Decision(Box<DecisionRec>),
    Trade(Box<TradeRec>),
    /// a buy the weather pause skipped, with its hypothetical result (data/paused.jsonl)
    Paused(Box<TradeRec>),
    Outcome(Box<OutcomeRec>),
    State(String),
    Stop,
}

const WHY: [&str; 3] = ["take profit", "stop loss", "time limit"];

fn num(s: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(s, "{v}");
    } else {
        s.push_str("null");
    }
}

fn open(dir: &str, name: &str) -> BufWriter<File> {
    let f = OpenOptions::new().create(true).append(true).open(format!("{dir}/{name}")).expect("open output");
    BufWriter::with_capacity(1 << 20, f)
}

fn jstr(s: &mut String, v: &str) {
    s.push_str(&serde_json::to_string(v).unwrap_or_else(|_| "\"\"".into()));
}

fn gz(dir: &str, name: &str) -> flate2::write::GzEncoder<BufWriter<File>> {
    let f = File::create(format!("{dir}/{name}")).expect("open research output");
    flate2::write::GzEncoder::new(BufWriter::with_capacity(1 << 20, f), flate2::Compression::new(3))
}

/// Research writer (--research): launches.jsonl.gz, all_creates.jsonl.gz, early_buyers.csv.gz, paths.csv.gz.
/// `full`: also all_creates / early_buyers / paths (--research-full); else launches.jsonl.gz only (the daily job).
pub fn run_research(rx: Receiver<Out>, dir: String, full: bool) {
    std::fs::create_dir_all(&dir).ok();
    let mut lau = gz(&dir, "launches.jsonl.gz");
    let (cname, ename, pname) = if full {
        ("all_creates.jsonl.gz", "early_buyers.csv.gz", "paths.csv.gz")
    } else {
        // not wanted: written to /dev/null
        ("/dev/null", "/dev/null", "/dev/null")
    };
    let gzp = |n: &str| if n == "/dev/null" {
        flate2::write::GzEncoder::new(BufWriter::new(File::create("/dev/null").expect("/dev/null")), flate2::Compression::new(0))
    } else {
        gz(&dir, n)
    };
    let mut cre = gzp(cname);
    let mut eb = gzp(ename);
    let mut pa = gzp(pname);
    let _ = eb.write_all(b"mint,ts,order,wallet,first_rel,n_buys,sol,sell_sol_150,at_decision\n");
    let _ = pa.write_all(b"mint,ts,rel,ts_rel,n,open_vsr,open_vtr,vsr,vtr,fee_bps,hi_vsr,hi_vtr,lo_vsr,lo_vtr,hi_first,buy_sol,sell_sol,creator_buy_sol,creator_sell_sol,eb_sell_sol\n");
    let mut s = String::with_capacity(1 << 16);
    let opt = |s: &mut String, v: Option<u64>| match v {
        Some(x) => { let _ = write!(s, "{x}"); }
        None => s.push_str("null"),
    };
    loop {
        match rx.recv() {
            Ok(Out::Create(_)) if !full => {}
            Ok(Out::Create(c)) => {
                s.clear();
                let _ = write!(s, "{{\"mint\":\"{}\",\"ts\":{},\"slot\":{},\"recv_us\":{},\"name\":", b58(&c.mint), c.ts, c.slot, c.recv_us);
                jstr(&mut s, &c.name);
                s.push_str(",\"symbol\":");
                jstr(&mut s, &c.symbol);
                s.push_str(",\"uri\":");
                jstr(&mut s, &c.uri);
                let _ = write!(s, ",\"creator\":\"{}\",\"quote_mint\":", b58(&c.creator));
                match &c.quote_mint {
                    Some(q) => { let _ = write!(s, "\"{}\"", b58(q)); }
                    None => s.push_str("null"),
                }
                let _ = write!(s, ",\"mayhem\":{},\"in_scope\":{},\"virtual_quote_reserves\":", c.mayhem, c.in_scope);
                opt(&mut s, c.vsr);
                s.push_str(",\"virtual_token_reserves\":");
                opt(&mut s, c.vtr);
                s.push_str(",\"real_token_reserves\":");
                opt(&mut s, c.rtr);
                s.push_str(",\"token_supply\":");
                opt(&mut s, c.supply);
                s.push_str("}\n");
                let _ = cre.write_all(s.as_bytes());
            }
            Ok(Out::Research(r)) => {
                let m = b58(&r.mint);
                s.clear();
                let _ = write!(s, "{{\"mint\":\"{m}\",\"ts\":{},\"slot\":{},\"trig_slot\":{},\"immediate\":{},\"create_recv_us\":{},\"name\":",
                    r.t0, r.c_slot, r.trig_slot, r.immediate, r.create_recv_us);
                jstr(&mut s, &r.name);
                s.push_str(",\"symbol\":");
                jstr(&mut s, &r.symbol);
                s.push_str(",\"uri\":");
                jstr(&mut s, &r.uri);
                let _ = write!(s, ",\"creator\":\"{}\"", b58(&r.creator));
                for (i, n) in FEATURES.iter().enumerate() {
                    let _ = write!(s, ",\"{n}\":");
                    num(&mut s, r.feats[i]);
                }
                s.push_str(",\"crash30\":");
                num(&mut s, r.wx.0);
                let _ = write!(s, ",\"wx_n\":{}", r.wx.1);
                s.push_str(",\"ret\":");
                num(&mut s, r.ret);
                if let Some(fp) = &r.fp {
                    let o32 = |s: &mut String, v: Option<u32>| match v {
                        Some(x) => { let _ = write!(s, "{x}"); }
                        None => s.push_str("null"),
                    };
                    let _ = write!(s, ",\"fp_has_tx\":{},\"fp_tx_at_decision\":{},\"k_ix\":", fp.has_tx, fp.tx_at_decision);
                    jstr(&mut s, &fp.k_ix);
                    s.push_str(",\"fp_cu_price\":");
                    opt(&mut s, fp.cu_price);
                    s.push_str(",\"fp_tip\":");
                    opt(&mut s, fp.tip);
                    s.push_str(",\"fp_n_tip\":");
                    o32(&mut s, fp.n_tip);
                    s.push_str(",\"fp_alt\":");
                    o32(&mut s, fp.alt.map(|a| a as u32));
                    s.push_str(",\"fp_n_signers\":");
                    o32(&mut s, fp.n_signers);
                    let _ = write!(s, ",\"payer_not_creator\":{},\"payer_buy\":", fp.payer_not_creator as u8);
                    num(&mut s, fp.payer_buy);
                    let _ = write!(s, ",\"bw5\":{},\"mtx_max\":{},\"k_lay\":\"{}\",\"gf_moved_ix\":{},\"gf_moved_full\":{},\"gf_moved_lay\":{},\"k_lay_dec\":\"{}\",\"gf_gen_dec\":{},\"gf_gen_fin\":{}",
                        fp.bw5, fp.mtx_max, fp.k_lay, fp.key_moved[0], fp.key_moved[1], fp.key_moved[2], fp.k_lay_dec, fp.gn_dec, fp.gn_fin);
                }
                let _ = write!(s, ",\"why\":\"{}\",\"secs\":{},\"gap\":{},\"crash\":{},\"hole\":{},\"entry_vsr\":{},\"entry_vtr\":{},\"entry_fee_bps\":{},\"exit_vsr\":{},\"exit_vtr\":{},\"exit_fee_bps\":{},\"n_trades\":{},\"late01\":{},\"creator_sell_sol_120\":{},\"n_early_buyers_final\":{},\"n_path_slots\":{}}}\n",
                    WHY[r.why as usize], r.secs, r.gap, r.ret < -0.4, r.hole, r.entry.0, r.entry.1, r.entry.2, r.exit.0, r.exit.1, r.exit.2,
                    r.n_trades, r.late01, r.creator_sell_lamports as f64 / 1e9, r.buyers.len(), r.path.len());
                if let Some((q, vq0)) = r.quote {
                    // non-SOL rows only (SOL rows stay byte-identical): replace the closing brace
                    s.pop();
                    s.pop();
                    let _ = write!(s, ",\"quote_mint\":\"{}\",\"init_vqr\":{vq0}}}\n", b58(&q));
                }
                let _ = lau.write_all(s.as_bytes());
                if !full {
                    continue;
                }
                s.clear();
                for b in &r.buyers {
                    let _ = writeln!(s, "{m},{},{},{},{},{},{},{},{}", r.t0, b.order, b58(&b.user), b.first_rel, b.n_buys,
                        b.lamports as f64 / 1e9, b.sell_lamports_150 as f64 / 1e9, b.at_decision as u8);
                }
                let _ = eb.write_all(s.as_bytes());
                s.clear();
                for p in &r.path {
                    let _ = writeln!(s, "{m},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}", r.t0, p.rel, p.ts_rel, p.n, p.open_vsr, p.open_vtr,
                        p.vsr, p.vtr, p.fee_bps, p.hi_vsr, p.hi_vtr, p.lo_vsr, p.lo_vtr, p.hi_first as u8, p.buy_lamports as f64 / 1e9,
                        p.sell_lamports as f64 / 1e9, p.creator_buy_lamports as f64 / 1e9, p.creator_sell_lamports as f64 / 1e9,
                        p.eb_sell_lamports as f64 / 1e9);
                }
                let _ = pa.write_all(s.as_bytes());
            }
            Ok(Out::State(js)) => {
                let _ = std::fs::write(format!("{dir}/state.json"), js);
            }
            Ok(Out::Stop) | Err(_) => break,
            Ok(_) => {}
        }
    }
    for w in [lau, cre, eb, pa] {
        if let Ok(mut b) = w.finish() {
            let _ = b.flush();
        }
    }
}

/// One trades.jsonl line (paused: a paused.jsonl line, the same fields plus "paused" and the weather).
fn trade_line(s: &mut String, t: &TradeRec, paused: bool) {
    s.clear();
    let _ = write!(s, "{{\"model\":\"{}\",\"mint\":\"{}\",\"ts\":{},\"decided_recv_us\":{},\"score\":", t.model, b58(&t.mint), t.t0, t.decided_recv_us);
    num(s, t.score);
    s.push_str(",\"cutoff\":");
    num(s, t.cutoff);
    let _ = write!(s, ",\"entry\":{{\"vsr\":{},\"vtr\":{},\"fee_bps\":{},\"hole\":{}}},\"exit\":{{\"vsr\":{},\"vtr\":{},\"fee_bps\":{}}},\"why\":\"{}\",\"secs\":{},\"ret\":",
        t.entry.0, t.entry.1, t.entry.2, t.hole, t.exit.0, t.exit.1, t.exit.2, WHY[t.why as usize], t.secs);
    num(s, t.ret);
    s.push_str(",\"net_sol\":");
    num(s, t.net_sol);
    if paused {
        let _ = write!(s, ",\"size_sol\":0.1,\"gap\":{},\"paused\":true,\"weather\":{{\"crash30\":", t.gap);
        num(s, t.wx.0);
        let _ = writeln!(s, ",\"n\":{}}}}}", t.wx.1);
    } else {
        let _ = writeln!(s, ",\"size_sol\":0.1,\"gap\":{}}}", t.gap);
    }
}

pub fn run(rx: Receiver<Out>, dir: String) {
    std::fs::create_dir_all(&dir).ok();
    let mut dec = open(&dir, "decisions.jsonl");
    let mut trd = open(&dir, "trades.jsonl");
    let mut psd = open(&dir, "paused.jsonl");
    let mut outc = open(&dir, "outcomes.jsonl");
    let mut s = String::with_capacity(4096);
    let mut last_flush = Instant::now();
    loop {
        let msg = rx.recv_timeout(Duration::from_millis(500));
        match msg {
            Ok(Out::Decision(d)) => {
                s.clear();
                let _ = write!(s, "{{\"mint\":\"{}\",\"ts\":{},\"slot\":{},\"trig_slot\":{},\"create_recv_us\":{},\"trig_recv_us\":{},\"decided_us\":{},\"proc_us\":{:.1},\"lat_us\":{},\"immediate\":{},\"model_day\":\"{}\",\"score\":{{",
                    b58(&d.mint), d.t0, d.c_slot, d.trig_slot, d.create_recv_us, d.trig_recv_us, d.now_us, d.proc_us,
                    d.now_us as i64 - d.trig_recv_us as i64, d.immediate, d.model_day);
                for (i, m) in MODEL_NAMES.iter().enumerate() {
                    let _ = write!(s, "{}\"{m}\":", if i > 0 { "," } else { "" });
                    num(&mut s, d.scores[i]);
                }
                s.push_str("},\"cutoff\":{");
                for (i, m) in MODEL_NAMES.iter().enumerate() {
                    let _ = write!(s, "{}\"{m}\":", if i > 0 { "," } else { "" });
                    num(&mut s, d.cut[i]);
                }
                s.push_str("},\"buy\":{");
                for (i, m) in MODEL_NAMES.iter().enumerate() {
                    let _ = write!(s, "{}\"{m}\":{}", if i > 0 { "," } else { "" }, d.buy[i]);
                }
                s.push_str("},\"buy_raw\":{");
                for (i, m) in MODEL_NAMES.iter().enumerate() {
                    let _ = write!(s, "{}\"{m}\":{}", if i > 0 { "," } else { "" }, d.buy_raw[i]);
                }
                s.push_str("},\"weather\":{\"crash30\":");
                num(&mut s, d.wx.0);
                let _ = write!(s, ",\"n\":{},\"paused\":{}", d.wx.1, d.wx.2);
                s.push_str("},\"f\":{");
                for (i, n) in FEATURES.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "\"{n}\":");
                    num(&mut s, d.feats[i]);
                }
                s.push_str("}}\n");
                let _ = dec.write_all(s.as_bytes());
            }
            Ok(Out::Trade(t)) => {
                trade_line(&mut s, &t, false);
                let _ = trd.write_all(s.as_bytes());
                let _ = trd.flush();
            }
            Ok(Out::Paused(t)) => {
                trade_line(&mut s, &t, true);
                let _ = psd.write_all(s.as_bytes());
                let _ = psd.flush();
            }
            Ok(Out::Outcome(o)) => {
                s.clear();
                let _ = write!(s, "{{\"mint\":\"{}\",\"ts\":{},\"ret\":", b58(&o.mint), o.t0);
                num(&mut s, o.ret);
                let _ = writeln!(s, ",\"gap\":{},\"why\":\"{}\",\"secs\":{},\"trades\":{},\"late01\":{}}}", o.gap, WHY[o.why as usize], o.secs, o.n_trades, o.late01);
                let _ = outc.write_all(s.as_bytes());
            }
            Ok(Out::State(js)) => {
                let tmp = format!("{dir}/state.json.tmp");
                if std::fs::write(&tmp, js).is_ok() {
                    let _ = std::fs::rename(&tmp, format!("{dir}/state.json"));
                }
            }
            Ok(Out::Stop) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                let _ = dec.flush();
                let _ = trd.flush();
                let _ = outc.flush();
                return;
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Ok(Out::Create(_)) | Ok(Out::Research(_)) => {}
        }
        if last_flush.elapsed() > Duration::from_secs(1) {
            let _ = dec.flush();
            let _ = trd.flush();
            let _ = outc.flush();
            last_flush = Instant::now();
        }
    }
}
