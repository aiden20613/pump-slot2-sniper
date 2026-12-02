//! The bot's brain: per-launch state from the events, the history the features need (creator, name, wallet, template
//! windows), the decision at the end of slot 1, and each launch's outcome (skadoosh facts' `tp30_sl20_2m` from the end
//! of slot 2), which feeds the history 150 s after the launch and closes the paper trades.
//!
//! Every rule follows the research code (scratch/fwd_dataset.py, fwd_template.py, clf_shape.py; skadoosh facts.py,
//! backtest.py).

use crate::events::{Create, Event, Fingerprint, FpTx, Key, Trade};
use crate::model::Model;
use crate::out::{BuyerRec, CreateRec, DecisionRec, FpRec, OutcomeRec, Out, ResearchRec, SlotRec, TradeRec};
use crate::textnorm::{name_key, py_isupper, py_len, py_lower, py_strip};
use crossbeam_channel::Sender;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

pub const INITIAL_VSR: u64 = 30_000_000_000;
pub const INITIAL_VTR: u64 = 1_073_000_000_000_000;
const DEFAULT_FEE: f64 = 125.0;
const REVEAL_S: i64 = 150;
const HORIZON_S: i64 = 120;
const GAP_S: i64 = 60;
const HOLE_LAMPORTS: f64 = 0.05 * 1e9;
const TP: f64 = 1.3;
const SL: f64 = 0.8;
const SIZE: f64 = 0.1;
const TX: f64 = 0.0003;
/// Extra seconds kept at the front of the sliding windows: launches are handled in arrival order, which can be a few
/// seconds out of timestamp order; every count still filters on its exact window.
pub(crate) const MARGIN: i64 = 600;

pub const NF: usize = 81;
/// The inputs before the fingerprint group-form ones (the copy model's 60): the part state.bin v2 stores in place.
pub const NF0: usize = 60;
/// Index of the first group-form input (3 keys x 7).
pub const GF0: usize = 60;
/// Models scored per launch: base, template, shape, copy (shape + the 11 copy/theme inputs), ens (copy's 60 inputs,
/// the mean of several boosters trained on busy launches only; non-busy launches get no score) and fp (copy's 60 +
/// the 21 operator-fingerprint group-form inputs).
pub const NM: usize = 6;
pub const MODEL_NAMES: [&str; NM] = ["base", "template", "shape", "copy", "ens", "fp"];
/// Index of the ens model.
pub const ENS: usize = 4;
/// Index of the fp model.
pub const FPM: usize = 5;
/// Index of the first copy/theme input in FEATURES.
pub const CP0: usize = 49;
/// Weather: the crash share of launches revealed in the last 30 min (needs >= WX_MIN of them).
const WX_WIN: i64 = 1800;
const WX_MIN: usize = 20;
/// Copy / theme stop words (pf_tests.py STOP).
const STOP: [&str; 22] = ["the", "and", "for", "coin", "token", "you", "your", "with", "this", "that", "are", "not", "but",
    "just", "its", "his", "her", "our", "new", "pump", "fun", "sol"];
const STOP2: [&str; 3] = ["meme", "inu", "official"];
pub const FEATURES: [&str; NF] = [
    "hour", "full_tx", "cu_price", "tip_lamports", "alt", "s_trades", "s_rsr_sol", "dev_sol", "s_buy_sol", "s_sell_sol",
    "creator_sold_by_s1", "n_buyers01", "n_buyers0", "max_buy", "name_len", "sym_upper", "cr_prev", "cr_prev_ret",
    "cr_gap_min", "nm_prev", "nm_prev_ret", "w_known", "w_mean", "w_max", "w_min", "w_pos", "w_hist_n", "tpl_n_1h",
    "tpl_n_6h", "tpl_ret_6h", "tpl_crash_6h", "tpl_sold_6h", "tpl_ret_1h", "name_others_1h", "name_ret_6h",
    "name_n_6h", "shp_n_1h", "shp_n_6h", "shp_ret_6h", "shp_crash_6h", "shp_ret_1h", "csh_n_1h", "csh_ret_6h",
    "csh_crash_6h", "rw_max_1h", "rw_max_6h", "rw_n3_1h", "rw_ret_6h", "rw_crash_6h",
    "cp_n_15m", "cp_n_1h", "cp_first_age_m", "cp_best_1h", "cp_ret_1h", "cp_crash_1h", "th_n_1h", "th_trend",
    "th_good_1h", "th_ret_1h", "th_crash_1h",
    "k_ix_n6h", "k_ix_n1h", "k_ix_ret6h", "k_ix_crash6h", "k_ix_fast6h", "k_ix_ret1h", "k_ix_known6h",
    "k_full_n6h", "k_full_n1h", "k_full_ret6h", "k_full_crash6h", "k_full_fast6h", "k_full_ret1h", "k_full_known6h",
    "k_lay_n6h", "k_lay_n1h", "k_lay_ret6h", "k_lay_crash6h", "k_lay_fast6h", "k_lay_ret1h", "k_lay_known6h",
];

// ------------------------------------------------------------------------------------------------ history
#[derive(Clone, Copy, Default)]
pub struct CrStat {
    pub n: u32,
    pub sum: f64,
    pub cnt: u32,
    pub last: i64,
}
#[derive(Clone, Copy, Default)]
pub struct NmStat {
    pub n: u32,
    pub sum: f64,
    pub cnt: u32,
}
#[derive(Clone, Copy, Default)]
pub struct WStat {
    pub sum: f64,
    pub cnt: u32,
}
#[derive(Clone, Copy)]
pub struct Res {
    pub rt: i64,
    pub r: f64,
    pub crash: bool,
    pub sold: bool,
}
pub struct BaseRev {
    pub creator: Key,
    pub nm: u64,
    pub r2: f64,
    pub buyers: Vec<Key>,
}
/// A revealed result in the shape / coarse-shape / wallet windows (clf_shape.py: (reveal ts, ret, crash)).
#[derive(Clone, Copy)]
pub struct SRes {
    pub rt: i64,
    pub r: f64,
    pub crash: bool,
}
pub struct ShpRev {
    pub k1: (i32, i32),
    pub k2: (i32, i32),
    pub r1: f64,
    pub crash: bool,
    pub buyers: Vec<Key>,
}
pub struct TplRev {
    pub k: (i32, i32),
    pub nm: Option<u64>,
    pub r1: f64,
    pub crash: bool,
    pub sold: bool,
}
/// A launch's outcome, applied to the history at `rt` (= its timestamp + 150 s).
pub struct Reveal {
    pub rt: i64,
    pub base: Option<BaseRev>,
    pub tpl: Option<TplRev>,
    pub shp: Option<ShpRev>,
    pub cp: Option<CpRev>,
}
/// Copy / theme / weather part of a reveal (pf_tests.py: (reveal ts, name key, words, clip(ret, -1, 1))).
pub struct CpRev {
    pub k: Option<u64>,
    pub words: Vec<u64>,
    pub r1: f64,
}
pub(crate) struct Ready(pub(crate) Reveal, pub(crate) u64);
impl PartialEq for Ready {
    fn eq(&self, o: &Self) -> bool {
        self.0.rt == o.0.rt && self.1 == o.1
    }
}
impl Eq for Ready {}
impl PartialOrd for Ready {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ready {
    fn cmp(&self, o: &Self) -> Ordering {
        (o.0.rt, o.1).cmp(&(self.0.rt, self.1)) // min-heap
    }
}

/// An applied reveal, kept a while so a launch handled a little after later reveals were applied can take them out.
pub(crate) struct Applied {
    pub(crate) rt: i64,
    pub(crate) creator: Key,
    pub(crate) nm: u64,
    pub(crate) r2: f64,
    pub(crate) buyers: Vec<Key>,
}

#[derive(Default)]
pub struct History {
    pub cr: FxHashMap<Key, CrStat>,
    pub nm: FxHashMap<u64, NmStat>,
    pub w: FxHashMap<Key, WStat>,
    pub seen: FxHashMap<(i32, i32), VecDeque<i64>>,
    pub res: FxHashMap<(i32, i32), VecDeque<Res>>,
    pub nseen: FxHashMap<u64, VecDeque<(i64, Key)>>,
    pub nres: FxHashMap<u64, VecDeque<(i64, f64)>>,
    pub(crate) ready: BinaryHeap<Ready>,
    pub(crate) ring: VecDeque<Applied>,
    pub(crate) seq: u64,
    pub seen_pushes: u64,
    /// (push number, template key, shape key, coarse shape key, launch ts) of the latest decided launches
    pub recent_keys: VecDeque<(u64, (i32, i32), (i32, i32), (i32, i32), i64)>,
    pub applied: u64,
    // shape (clf_shape.py): launch timestamps and revealed results per shape / coarse shape key
    pub shp_seen: FxHashMap<(i32, i32), VecDeque<i64>>,
    pub shp_res: FxHashMap<(i32, i32), VecDeque<SRes>>,
    pub csh_seen: FxHashMap<(i32, i32), VecDeque<i64>>,
    pub csh_res: FxHashMap<(i32, i32), VecDeque<SRes>>,
    /// early-buyer wallet -> timestamps of the launches it was an early buyer in (6 h)
    pub wseen: FxHashMap<Key, VecDeque<i64>>,
    /// early-buyer wallet -> revealed results of those launches (6 h)
    pub wres: FxHashMap<Key, VecDeque<SRes>>,
    /// wallet -> push number of its latest presence push (speculation freshness)
    pub(crate) wlast: FxHashMap<Key, u64>,
    pub(crate) sweep_at: i64,
    buf6: Vec<f64>,
    buf1: Vec<f64>,
    // copy / theme (pf_tests.py). Every deque is kept sorted (ties in arrival order).
    /// name key (lowercase, [a-z0-9] only) -> launch timestamps (24 h)
    pub cp_seen: FxHashMap<u64, VecDeque<i64>>,
    /// name key -> (reveal ts, clip(ret, -1, 1)) (1 h)
    pub cp_res: FxHashMap<u64, VecDeque<(i64, f64)>>,
    /// word -> launch timestamps (24 h)
    pub th_seen: FxHashMap<u64, VecDeque<i64>>,
    /// word -> (reveal ts, clip(ret)) (1 h)
    pub th_res: FxHashMap<u64, VecDeque<(i64, f64)>>,
    /// weather: (reveal ts, crash) of every non-gap launch (30 min)
    pub wx: VecDeque<(i64, bool)>,
    pub(crate) cp_sweep_at: i64,
    /// operator-fingerprint group windows (fp model; state.bin extension section)
    pub gf: crate::gf::Gf,
    pub(crate) gf_buf: Vec<f64>,
    /// loaded from a state without the fp extension section (group windows start empty)
    pub gf_missing: bool,
}

impl History {
    fn push_seen(&mut self, k: (i32, i32), ks: (i32, i32), kc: (i32, i32), wal: &[Key], t: i64) {
        self.seen.entry(k).or_default().push_back(t);
        self.shp_seen.entry(ks).or_default().push_back(t);
        self.csh_seen.entry(kc).or_default().push_back(t);
        self.seen_pushes += 1;
        for w in wal {
            self.wseen.entry(*w).or_default().push_back(t);
            self.wlast.insert(*w, self.seen_pushes);
        }
        self.recent_keys.push_back((self.seen_pushes, k, ks, kc, t));
        if self.recent_keys.len() > 256 {
            self.recent_keys.pop_front();
        }
    }

    pub fn push_ready(&mut self, r: Reveal) {
        self.seq += 1;
        self.ready.push(Ready(r, self.seq));
    }

    /// Every outcome revealed by `t` (python: `while pending and pending[0][0] <= t`).
    fn apply(&mut self, t: i64) {
        while self.ready.peek().is_some_and(|r| r.0.rt <= t) {
            let Ready(rv, _) = self.ready.pop().unwrap();
            self.applied += 1;
            if let Some(b) = rv.base {
                let c = self.cr.entry(b.creator).or_insert(CrStat { last: i64::MIN, ..Default::default() });
                c.sum += b.r2;
                c.cnt += 1;
                let n = self.nm.entry(b.nm).or_default();
                n.sum += b.r2;
                n.cnt += 1;
                for u in &b.buyers {
                    let w = self.w.entry(*u).or_default();
                    w.sum += b.r2;
                    w.cnt += 1;
                }
                self.ring.push_back(Applied { rt: rv.rt, creator: b.creator, nm: b.nm, r2: b.r2, buyers: b.buyers });
            }
            if let Some(tp) = rv.tpl {
                self.res.entry(tp.k).or_default().push_back(Res { rt: rv.rt, r: tp.r1, crash: tp.crash, sold: tp.sold });
                if let Some(n) = tp.nm {
                    self.nres.entry(n).or_default().push_back((rv.rt, tp.r1));
                }
            }
            if let Some(sp) = rv.shp {
                let x = SRes { rt: rv.rt, r: sp.r1, crash: sp.crash };
                self.shp_res.entry(sp.k1).or_default().push_back(x);
                self.csh_res.entry(sp.k2).or_default().push_back(x);
                for u in &sp.buyers {
                    self.wres.entry(*u).or_default().push_back(x);
                }
            }
            if let Some(c) = rv.cp {
                if let Some(k) = c.k {
                    ins_sorted_by(self.cp_res.entry(k).or_default(), (rv.rt, c.r1), |x| x.0);
                }
                for w in &c.words {
                    ins_sorted_by(self.th_res.entry(*w).or_default(), (rv.rt, c.r1), |x| x.0);
                }
                ins_sorted_by(&mut self.wx, (rv.rt, c.r1 < -0.4), |x| x.0);
            }
        }
        self.gf.sweep(t);
        if t >= self.cp_sweep_at {
            self.cp_sweep(t);
            self.cp_sweep_at = t + 600;
        }
        if t >= self.sweep_at {
            self.sweep(t);
            self.sweep_at = t + 600;
        }
        while self.ring.front().is_some_and(|a| a.rt < t - MARGIN) {
            self.ring.pop_front();
        }
    }
}

impl History {
    /// Every 10 min: drops what can no longer count from the per-wallet and shape windows (their keys are many).
    fn sweep(&mut self, t: i64) {
        let lo = t - 21600 - MARGIN;
        self.wseen.retain(|_, q| {
            while q.front().is_some_and(|x| *x <= lo) {
                q.pop_front();
            }
            !q.is_empty()
        });
        let ws = &self.wseen;
        self.wlast.retain(|k, _| ws.contains_key(k));
        let keep = |q: &mut VecDeque<SRes>| {
            while q.front().is_some_and(|x| x.rt <= lo) {
                q.pop_front();
            }
            !q.is_empty()
        };
        self.wres.retain(|_, q| keep(q));
        self.shp_res.retain(|_, q| keep(q));
        self.csh_res.retain(|_, q| keep(q));
        for m in [&mut self.shp_seen, &mut self.csh_seen] {
            m.retain(|_, q| {
                while q.front().is_some_and(|x| *x <= lo) {
                    q.pop_front();
                }
                !q.is_empty()
            });
        }
    }

    /// Removes one launch's timestamp from a presence window (its key / buyers changed, or it fell in a hole).
    fn unsee<K: std::hash::Hash + Eq>(m: &mut FxHashMap<K, VecDeque<i64>>, k: &K, t0: i64) {
        if let Some(q) = m.get_mut(k) {
            if let Some(p) = q.iter().rposition(|x| *x == t0) {
                q.remove(p);
            }
        }
    }
}

/// Inserts `v` keeping `q` sorted by `key` (after equal keys: arrival order for ties). Entries arrive almost in order,
/// so the scan from the back is short.
fn ins_sorted_by<T, F: Fn(&T) -> i64>(q: &mut VecDeque<T>, v: T, key: F) {
    let k = key(&v);
    let mut i = q.len();
    while i > 0 && key(&q[i - 1]) > k {
        i -= 1;
    }
    q.insert(i, v);
}

/// Copy key and theme words of a name (pf_tests.py): key = lowercase name with non-[a-z0-9] removed (None if empty);
/// words = distinct [a-z0-9]{3,} runs of the lowercase name minus the stop list, sorted.
pub fn cp_key_words(name: &str) -> (Option<u64>, Vec<u64>) {
    let low = py_lower(name);
    let mut key = String::new();
    let mut words: Vec<String> = Vec::new();
    let mut run = String::new();
    let flush = |run: &mut String, words: &mut Vec<String>| {
        if run.len() >= 3 && !STOP.contains(&run.as_str()) && !STOP2.contains(&run.as_str()) && !words.contains(run) {
            words.push(run.clone());
        }
        run.clear();
    };
    for c in low.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            key.push(c);
            run.push(c);
        } else {
            flush(&mut run, &mut words);
        }
    }
    flush(&mut run, &mut words);
    words.sort();
    (if key.is_empty() { None } else { Some(name_key(&key)) }, words.iter().map(|w| name_key(w)).collect())
}

impl History {
    /// Drops what can no longer count from the copy / theme / weather windows (every 10 min).
    fn cp_sweep(&mut self, t: i64) {
        let lo = t - 86400 - MARGIN;
        for m in [&mut self.cp_seen, &mut self.th_seen] {
            m.retain(|_, q| {
                while q.front().is_some_and(|x| *x <= lo) {
                    q.pop_front();
                }
                !q.is_empty()
            });
        }
        let lo1 = t - 3600 - MARGIN;
        for m in [&mut self.cp_res, &mut self.th_res] {
            m.retain(|_, q| {
                while q.front().is_some_and(|x| x.0 <= lo1) {
                    q.pop_front();
                }
                !q.is_empty()
            });
        }
        while self.wx.front().is_some_and(|x| x.0 <= t - WX_WIN - MARGIN) {
            self.wx.pop_front();
        }
    }

    /// The 11 copy/theme inputs at `t` (pf_tests.py), from launches seen before this one and results revealed by `t`.
    fn cp_feats(&mut self, k: Option<u64>, words: &[u64], t: i64) -> [f64; 11] {
        let mut f = [f64::NAN; 11];
        // count of x in (lo, t] of a sorted deque
        fn cnt(q: &VecDeque<i64>, lo: i64, hi: i64) -> (usize, usize) {
            let a = q.partition_point(|x| *x <= lo);
            let b = q.partition_point(|x| *x <= hi);
            (a, b)
        }
        fn res(q: &VecDeque<(i64, f64)>, t: i64) -> (usize, usize) {
            (q.partition_point(|x| x.0 <= t - 3600), q.partition_point(|x| x.0 <= t))
        }
        if let Some(k) = k {
            let (n15, n1, first) = match self.cp_seen.get(&k) {
                Some(q) => {
                    let (a24, b) = cnt(q, t - 86400, t);
                    let a1 = q.partition_point(|x| *x <= t - 3600);
                    let a15 = q.partition_point(|x| *x <= t - 900);
                    (b.saturating_sub(a15), b.saturating_sub(a1), if b > a24 { (t - q[a24]) as f64 / 60.0 } else { 0.0 })
                }
                None => (0, 0, 0.0),
            };
            f[0] = n15 as f64;
            f[1] = n1 as f64;
            f[2] = first;
            if let Some(q) = self.cp_res.get(&k) {
                let (a, b) = res(q, t);
                if b > a {
                    let rs: Vec<f64> = q.range(a..b).map(|x| x.1).collect();
                    f[3] = rs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    if rs.len() >= 2 {
                        f[4] = np_sum(&rs) / rs.len() as f64;
                        f[5] = rs.iter().filter(|x| **x < -0.4).count() as f64 / rs.len() as f64;
                    }
                }
            }
        }
        let (mut best_n, mut trend, mut good, mut wret, mut wcr, mut top_n) = (0usize, f64::NAN, f64::NAN, f64::NAN, f64::NAN, -1i64);
        for w in words {
            let (n1, n24) = match self.th_seen.get(w) {
                Some(q) => {
                    let (a24, b) = cnt(q, t - 86400, t);
                    let a1 = q.partition_point(|x| *x <= t - 3600);
                    (b.saturating_sub(a1), b.saturating_sub(a24))
                }
                None => (0, 0),
            };
            if n1 > best_n {
                best_n = n1;
                trend = n1 as f64 / (n24 as f64 / 24.0).max(0.5);
            }
            if let Some(q) = self.th_res.get(w) {
                let (a, b) = res(q, t);
                if b - a.min(b) >= 5 {
                    let rs: Vec<f64> = q.range(a..b).map(|x| x.1).collect();
                    let n = rs.len() as f64;
                    let g = rs.iter().filter(|x| **x > 0.25).count() as f64 / n;
                    let m = np_sum(&rs) / n;
                    good = if good.is_nan() { g } else { good.max(g) };
                    wret = if wret.is_nan() { m } else { wret.max(m) };
                    if n1 as i64 > top_n {
                        top_n = n1 as i64;
                        wcr = rs.iter().filter(|x| **x < -0.4).count() as f64 / n;
                    }
                }
            }
        }
        f[6] = best_n as f64;
        f[7] = trend;
        f[8] = good;
        f[9] = wret;
        f[10] = wcr;
        f
    }

    /// Presence of a launch in the copy / theme windows (after its inputs were computed).
    fn cp_see(&mut self, k: Option<u64>, words: &[u64], t: i64) {
        if let Some(k) = k {
            ins_sorted_by(self.cp_seen.entry(k).or_default(), t, |x| *x);
        }
        for w in words {
            ins_sorted_by(self.th_seen.entry(*w).or_default(), t, |x| *x);
        }
    }

    /// Weather at `t`: (crash share of the launches revealed in (t - 30 min, t], their count); NaN under 20.
    fn weather(&self, t: i64) -> (f64, u32) {
        let a = self.wx.partition_point(|x| x.0 <= t - WX_WIN);
        let b = self.wx.partition_point(|x| x.0 <= t);
        let n = b.saturating_sub(a);
        if n < WX_MIN {
            return (f64::NAN, n as u32);
        }
        let c = self.wx.range(a..b).filter(|x| x.1).count();
        (c as f64 / n as f64, n as u32)
    }
}

/// (n 1 h, n 6 h, ret 6 h (>= 5), crash 6 h (>= 5), ret 1 h (>= 3)) of a shape window at `t` (clf_shape.py Win.counts).
fn win_counts(seen: &mut FxHashMap<(i32, i32), VecDeque<i64>>, res: &mut FxHashMap<(i32, i32), VecDeque<SRes>>,
              b6: &mut Vec<f64>, b1: &mut Vec<f64>, k: (i32, i32), t: i64) -> [f64; 5] {
    let mut o = [0.0, 0.0, f64::NAN, f64::NAN, f64::NAN];
    if let Some(q) = seen.get_mut(&k) {
        while q.front().is_some_and(|x| *x <= t - 21600 - MARGIN) {
            q.pop_front();
        }
        let (mut n1, mut n6) = (0u32, 0u32);
        for &x in q.iter() {
            if x > t - 21600 && x <= t {
                n6 += 1;
                if x > t - 3600 {
                    n1 += 1;
                }
            }
        }
        o[0] = n1 as f64;
        o[1] = n6 as f64;
    }
    if let Some(qr) = res.get_mut(&k) {
        while qr.front().is_some_and(|x| x.rt <= t - 21600 - MARGIN) {
            qr.pop_front();
        }
        // one pass; the crash share is a count / n (exact whatever the order)
        b6.clear();
        b1.clear();
        let mut crash = 0u32;
        for x in qr.iter() {
            if x.rt > t - 21600 && x.rt <= t {
                b6.push(x.r);
                crash += x.crash as u32;
                if x.rt > t - 3600 {
                    b1.push(x.r);
                }
            }
        }
        if b6.len() >= 5 {
            o[2] = np_sum(b6) / b6.len() as f64;
            o[3] = crash as f64 / b6.len() as f64;
        }
        if b1.len() >= 3 {
            o[4] = np_sum(b1) / b1.len() as f64;
        }
    }
    o
}

/// Repeat wallets (clf_shape.py): [rw_max_1h, rw_max_6h, rw_n3_1h, rw_ret_6h, rw_crash_6h] for early buyers `wal` (in
/// order: the first wallet at the max 6 h count is the "most repeated") at `t`. Read-only (the sweep prunes).
fn rw_feats(h: &History, wal: &[Key], t: i64) -> [f64; 5] {
    let (mut best_w, mut best6, mut best1, mut n3) = (None, 0u32, 0u32, 0u32);
    for w in wal {
        let (mut c1, mut c6) = (0u32, 0u32);
        if let Some(q) = h.wseen.get(w) {
            for &x in q.iter() {
                if x > t - 21600 && x <= t {
                    c6 += 1;
                    if x > t - 3600 {
                        c1 += 1;
                    }
                }
            }
        }
        if c6 > best6 {
            best6 = c6;
            best_w = Some(w);
        }
        best1 = best1.max(c1);
        n3 += (c1 >= 3) as u32;
    }
    let mut o = [best1 as f64, best6 as f64, n3 as f64, f64::NAN, f64::NAN];
    if let Some(qr) = best_w.and_then(|w| h.wres.get(w)) {
        let (m, n) = mean(qr.iter().filter(|x| x.rt > t - 21600 && x.rt <= t).map(|x| x.r));
        if n >= 3 {
            o[3] = m;
            o[4] = qr.iter().filter(|x| x.rt > t - 21600 && x.rt <= t && x.crash).count() as f64 / n as f64;
        }
    }
    o
}

/// Brings a speculative result up to date after other launches were decided (pushed into the windows) without
/// recomputing it: their pushes are in `recent_keys`, so the window counts move by exactly those with a timestamp not
/// after this launch's (what `compute` would count); the repeat-wallet inputs are recomputed when a pushed launch
/// shares an early buyer; then the three models score again. Returns false when it can't (the caller computes).
fn patch(h: &mut History, sp: &mut Spec, la: &Launch, models: Option<&ModelSet>, model_gen: u64) -> bool {
    if sp.version != la.version || sp.model_gen != model_gen
        || !h.recent_keys.front().is_some_and(|f| f.0 <= sp.seen_pushes + 1) {
        return false;
    }
    let t0 = la.t0;
    let f = &mut sp.feats;
    let mut moved = 0u128; // bit per feature changed
    for &(n, k, ks, kc, t) in h.recent_keys.iter() {
        if n <= sp.seen_pushes || t > t0 || t <= t0 - 21600 {
            continue;
        }
        let in1 = t > t0 - 3600;
        if k == sp.key {
            f[28] += 1.0;
            moved |= 1u128 << 28;
            if in1 {
                f[27] += 1.0;
                moved |= 1u128 << 27;
            }
        }
        if ks == sp.shp_key {
            f[37] += 1.0;
            moved |= 1u128 << 37;
            if in1 {
                f[36] += 1.0;
                moved |= 1u128 << 36;
            }
        }
        if kc == sp.csh_key && in1 {
            f[41] += 1.0;
            moved |= 1u128 << 41;
        }
    }
    if sp.wal.iter().any(|w| h.wlast.get(w).is_some_and(|&n| n > sp.seen_pushes)) {
        let rw = rw_feats(h, &sp.wal, t0);
        for j in 0..5 {
            if f[44 + j].to_bits() != rw[j].to_bits() {
                f[44 + j] = rw[j];
                moved |= 1u128 << (44 + j);
            }
        }
    }
    // the fingerprint group-form inputs, when a same-key launch was pushed / moved / revealed since
    moved |= gf_patch(h, &mut sp.feats, &mut sp.gf_keys, &mut sp.gf_gen, la);
    let f = &mut sp.feats;
    // only the models whose inputs moved score again (base uses none of these inputs)
    if let Some(m) = models {
        for i in 0..NM {
            if m.uses[i] & moved != 0 {
                sp.scores[i] = m.score_one(i, f);
            }
        }
    }
    sp.seen_pushes = h.seen_pushes;
    true
}

/// Brings a speculative result's 21 fingerprint group-form inputs up to date when a same-key launch was pushed /
/// moved / revealed since they were computed (they only feed the fp model). Returns the bits of the inputs changed.
fn gf_patch(h: &mut History, f: &mut [f64; NF], keys: &mut [u64; 3], gn: &mut u64, la: &Launch) -> u128 {
    let mut moved = 0u128;
    if *gn == 0 {
        // marked: the keys themselves may have changed (a create transaction arriving without a version bump)
        let lay = crate::gf::layout(&la.trades, &la.lt, &la.creator, la.recv_us, la.fptx.as_deref());
        *keys = crate::gf::keys(la.fptx.as_deref(), f[7], &lay);
    }
    if *gn != 0 && !h.gf.fresh(keys, *gn, la.t0, la.c_slot, la.seq) {
        // only presence moved (launches of the same group decided since): adjust the counts
        let mut g: [f64; crate::gf::NG] = f[GF0..GF0 + crate::gf::NG].try_into().unwrap();
        if let Some(ch) = h.gf.patch_counts(keys, *gn, la.t0, la.c_slot, la.seq, &mut g) {
            if ch {
                for j in 0..crate::gf::NG {
                    if f[GF0 + j].to_bits() != g[j].to_bits() {
                        f[GF0 + j] = g[j];
                        moved |= 1u128 << (GF0 + j);
                    }
                }
            }
            *gn = h.gf.gn;
            return moved;
        }
    }
    if *gn == 0 || !h.gf.fresh(keys, *gn, la.t0, la.c_slot, la.seq) {
        let mut buf = std::mem::take(&mut h.gf_buf);
        let g = h.gf.feats(keys, la.t0, la.c_slot, la.seq, &mut buf);
        h.gf_buf = buf;
        for j in 0..crate::gf::NG {
            if f[GF0 + j].to_bits() != g[j].to_bits() {
                f[GF0 + j] = g[j];
                moved |= 1u128 << (GF0 + j);
            }
        }
    }
    *gn = h.gf.gn;
    moved
}

/// When a speculative result holds for every other input (`fresh`) but the group windows changed: patches the 21
/// group-form inputs and re-scores the models using them (fp). The other inputs are left exactly as they are (the
/// other models' decisions stay those of the 5-model engine).
fn gf_refresh(h: &mut History, sp: &mut Spec, la: &Launch, models: Option<&ModelSet>) {
    let moved = gf_patch(h, &mut sp.feats, &mut sp.gf_keys, &mut sp.gf_gen, la);
    if moved != 0 {
        if let Some(m) = models {
            for i in 0..NM {
                if m.uses[i] & moved != 0 {
                    sp.scores[i] = m.score_one(i, &sp.feats);
                }
            }
        }
    }
}

/// numpy's sum of a float64 array (pairwise, 8 accumulators: `np.mean` on a list), so means match to the bit.
pub(crate) fn np_sum(v: &[f64]) -> f64 {
    fn pw(a: &[f64]) -> f64 {
        let n = a.len();
        if n < 8 {
            let mut s = 0.0;
            for x in a {
                s += *x;
            }
            s
        } else if n <= 128 {
            let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
            let mut i = 8;
            while i + 8 <= n {
                for j in 0..8 {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                s += a[i];
                i += 1;
            }
            s
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            pw(&a[..n2]) + pw(&a[n2..])
        }
    }
    pw(v)
}

/// `np.mean(list)` to the bit (numpy's pairwise sum, then / n); NaN when empty.
fn mean(v: impl Iterator<Item = f64>) -> (f64, usize) {
    let buf: Vec<f64> = v.collect();
    let n = buf.len();
    (if n > 0 { np_sum(&buf) / n as f64 } else { f64::NAN }, n)
}

// ------------------------------------------------------------------------------------------------ launches
#[derive(Clone, Copy)]
pub struct Tr {
    pub rel: u32,
    pub ts: i64,
    pub recv_ms: i64,
    pub seq: u64,
    pub is_buy: bool,
    pub own: bool,
    pub by_creator: bool,
    pub sol: u64,
    pub tokens: u64,
    pub vsr: u64,
    pub vtr: u64,
    pub fee: f64,
    pub user: Key,
}

pub struct Launch {
    pub mint: Key,
    pub c_slot: u64,
    pub t0: i64,
    pub creator: Key,
    pub name: String,
    pub symbol: String,
    pub uri: String,
    pub recv_us: u64,
    pub seq: u64,
    pub fp: Option<Fingerprint>,
    pub trades: Vec<Tr>,
    pub(crate) keys: FxHashSet<(u64, u64, u64)>,
    pub(crate) nm_base: u64,
    pub(crate) base_hist: [f64; 5],
    pub(crate) name_tpl: [f64; 3],
    pub(crate) nm_tpl: Option<u64>,
    /// copy key and theme words (pf_tests.py)
    pub(crate) cpk: Option<u64>,
    pub(crate) words: Vec<u64>,
    /// the 11 copy/theme inputs, fixed at the create (they depend on the name and the history only)
    pub(crate) cp: [f64; 11],
    /// weather at the launch timestamp: (crash30, launches revealed in the last 30 min)
    pub(crate) wx: (f64, u32),
    pub decided: Option<Box<Decided>>,
    pub(crate) spec: Option<Box<Spec>>,
    /// bumped whenever the launch's decision inputs change (a slot-0/1 trade, the fingerprint)
    pub(crate) version: u64,
    pub(crate) late01: u32,
    pub(crate) catchup: bool,
    /// the create transaction's operator fingerprint (research fp_extract.py), once its full transaction arrived
    pub fptx: Option<Box<FpTx>>,
    /// per trade (same index as `trades`): (signature hash, receive time µs, seen in a logs line) for the layout fields
    pub lt: Vec<(u64, u64, bool)>,
    /// (transient) a trade's logs flag was just set
    pub(crate) lay_dirty: bool,
}

pub struct Spec {
    pub feats: [f64; NF],
    pub scores: [f64; NM],
    pub key: (i32, i32),
    pub shp_key: (i32, i32),
    pub csh_key: (i32, i32),
    /// early buyers (slot 0-1, not the creator), in execution order of their first buy
    pub wal: Vec<Key>,
    pub(crate) version: u64,
    pub(crate) model_gen: u64,
    pub(crate) seen_pushes: u64,
    /// fingerprint group keys (k_ix, k_full, k_lay) and the group-window generation the inputs were computed at
    pub gf_keys: [u64; 3],
    pub(crate) gf_gen: u64,
}

pub struct Decided {
    pub feats: [f64; NF],
    pub scores: [f64; NM],
    /// real buys (after the weather pause)
    pub buy: [bool; NM],
    /// what would have been bought without the weather pause
    pub buy_raw: [bool; NM],
    /// (crash30, n, paused)
    pub wx: (f64, u32, bool),
    pub cut: [f64; NM],
    pub tpl_key: (i32, i32),
    pub shp_key: (i32, i32),
    pub csh_key: (i32, i32),
    pub wal: Vec<Key>,
    pub decided_recv_us: u64,
    pub trig_slot: u64,
    pub immediate: bool,
    /// the group keys the launch was pushed with, and whether its create transaction had arrived by the decision
    pub gf_keys: [u64; 3],
    pub fx_at_dec: bool,
    /// research output: the k_lay key string at the decision and the group-window generation it was pushed at
    pub lay_dec: String,
    pub gn_dec: u64,
}

// ------------------------------------------------------------------------------------------------ models
pub struct ModelSet {
    pub base: Model,
    pub tpl: Model,
    /// None with an older export (meta.json with only base + template): its score is NaN and it never buys
    pub shape: Option<Model>,
    /// None with an export before the copy model: its score is NaN and it never buys
    pub copy: Option<Model>,
    /// ens: its boosters (empty with an export before the ens model: score NaN, never buys). Score = the mean of their
    /// predictions (summed in order, then / n: numpy's `np.mean(axis=0)` over the stacked predictions).
    pub ens: Vec<Model>,
    /// None with an export before the fp model: its score is NaN and it never buys
    pub fp: Option<Model>,
    /// ens busy gate: (index of s_buy_sol, index of dev_sol, min): scored only when s_buy_sol + dev_sol >= min
    busy: (usize, usize, f64),
    idx: [Vec<usize>; NM],
    /// per model: bit i set when it uses feature i (which models a patch must score again)
    uses: [u128; NM],
    pub cut: [f64; NM],
    /// weather pause: no buy when crash30 >= theta (meta.json `weather_theta`; absent = no pause)
    pub theta: f64,
    pub last_day: String,
    pub exported_at: String,
}

impl ModelSet {
    pub fn load(dir: &str) -> anyhow::Result<ModelSet> {
        use anyhow::Context;
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/meta.json"))?)?;
        let load = |name: &str| -> anyhow::Result<(Model, Vec<usize>, f64)> {
            let m = &meta["models"][name];
            let file = m["file"].as_str().context("model file")?;
            let model = Model::parse(&std::fs::read_to_string(format!("{dir}/{file}"))?)?;
            let names: Vec<String> = m["features"].as_array().context("features")?.iter()
                .map(|v| v.as_str().unwrap_or("").to_string()).collect();
            if names != model.feature_names {
                anyhow::bail!("{name}: meta features differ from the model's");
            }
            let idx = names.iter().map(|n| FEATURES.iter().position(|f| f == n).with_context(|| format!("unknown feature {n}")))
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok((model, idx, m["cutoff"].as_f64().context("cutoff")?))
        };
        let opt = |name: &str| -> anyhow::Result<(Option<Model>, Vec<usize>, f64)> {
            if meta["models"][name].is_object() {
                let (m, i, c) = load(name)?;
                Ok((Some(m), i, c))
            } else {
                Ok((None, vec![], f64::NAN))
            }
        };
        let (base, idx_base, cb) = load("base")?;
        let (tpl, idx_tpl, ct) = load("template")?;
        let (shape, idx_shape, cs) = opt("shape")?;
        let (copy, idx_copy, cc) = opt("copy")?;
        let (fp, idx_fp, cf) = opt("fp")?;
        // ens (optional): {"files": [...], "features": [...], "cutoff": .., "busy_min": 0.5}
        let pos = |n: &str| FEATURES.iter().position(|f| *f == n).unwrap();
        let (mut ens, mut idx_ens, mut ce, mut busy_min) = (vec![], vec![], f64::NAN, 0.5);
        let me = &meta["models"]["ens"];
        if me.is_object() {
            let names: Vec<String> = me["features"].as_array().context("ens features")?.iter()
                .map(|v| v.as_str().unwrap_or("").to_string()).collect();
            idx_ens = names.iter().map(|n| FEATURES.iter().position(|f| f == n).with_context(|| format!("unknown feature {n}")))
                .collect::<anyhow::Result<Vec<_>>>()?;
            for f in me["files"].as_array().context("ens files")? {
                let file = f.as_str().context("ens file")?;
                let model = Model::parse(&std::fs::read_to_string(format!("{dir}/{file}"))?).with_context(|| format!("ens {file}"))?;
                if names != model.feature_names {
                    anyhow::bail!("ens {file}: meta features differ from the model's");
                }
                ens.push(model);
            }
            if ens.is_empty() {
                anyhow::bail!("ens: no files");
            }
            ce = me["cutoff"].as_f64().context("ens cutoff")?;
            busy_min = me["busy_min"].as_f64().unwrap_or(0.5);
        }
        let mask = |v: &Vec<usize>| v.iter().fold(0u128, |a, &i| a | (1u128 << i));
        // ens also depends on its busy gate's inputs
        let uses_ens = if ens.is_empty() { 0 } else { mask(&idx_ens) | (1u128 << pos("s_buy_sol")) | (1u128 << pos("dev_sol")) };
        let uses = [mask(&idx_base), mask(&idx_tpl), mask(&idx_shape), mask(&idx_copy), uses_ens, mask(&idx_fp)];
        Ok(ModelSet {
            base, tpl, shape, copy, ens, fp, busy: (pos("s_buy_sol"), pos("dev_sol"), busy_min),
            idx: [idx_base, idx_tpl, idx_shape, idx_copy, idx_ens, idx_fp], uses, cut: [cb, ct, cs, cc, ce, cf],
            theta: meta["weather_theta"].as_f64().unwrap_or(f64::INFINITY),
            last_day: meta["last_day"].as_str().unwrap_or("").to_string(),
            exported_at: meta["exported_at"].as_str().unwrap_or("").to_string(),
        })
    }

    #[inline]
    pub fn score(&self, f: &[f64; NF]) -> [f64; NM] {
        [self.score_one(0, f), self.score_one(1, f), self.score_one(2, f), self.score_one(3, f), self.score_one(4, f),
         self.score_one(5, f)]
    }

    /// Whether the ens busy gate lets this launch be scored: s_buy_sol + dev_sol >= busy_min (NaN: no).
    #[inline]
    pub fn busy(&self, f: &[f64; NF]) -> bool {
        f[self.busy.0] + f[self.busy.1] >= self.busy.2
    }

    /// One model's score (0 base, 1 template, 2 shape, 3 copy, 4 ens, 5 fp).
    #[inline]
    pub fn score_one(&self, i: usize, f: &[f64; NF]) -> f64 {
        if i == ENS {
            if self.ens.is_empty() || !self.busy(f) {
                return f64::NAN;
            }
            let idx = &self.idx[i];
            let mut x = [0.0f64; NF];
            for (j, &k) in idx.iter().enumerate() {
                x[j] = f[k];
            }
            let x = &x[..idx.len()];
            let mut s = self.ens[0].predict(x);
            for m in &self.ens[1..] {
                s += m.predict(x);
            }
            return s / self.ens.len() as f64;
        }
        let m = match i {
            0 => &self.base,
            1 => &self.tpl,
            2 => match &self.shape {
                Some(m) => m,
                None => return f64::NAN,
            },
            3 => match &self.copy {
                Some(m) => m,
                None => return f64::NAN,
            },
            FPM => match &self.fp {
                Some(m) => m,
                None => return f64::NAN,
            },
            _ => return f64::NAN,
        };
        let idx = &self.idx[i];
        let mut x = [0.0f64; NF];
        for (j, &k) in idx.iter().enumerate() {
            x[j] = f[k];
        }
        m.predict(&x[..idx.len()])
    }

    pub fn touch(&self) -> f64 {
        self.base.touch() + self.tpl.touch() + self.shape.as_ref().map_or(0.0, |m| m.touch())
            + self.copy.as_ref().map_or(0.0, |m| m.touch()) + self.ens.iter().map(|m| m.touch()).sum::<f64>()
            + self.fp.as_ref().map_or(0.0, |m| m.touch())
    }
}

// ------------------------------------------------------------------------------------------------ stats
#[derive(Default)]
pub struct Stats {
    pub lines: u64,
    pub events: u64,
    pub creates_in_scope: u64,
    /// --scope nonsol/all: non-SOL launches processed, their trades with the event's quote fields, trades priced by
    /// the k = vq0 * vtr0 fallback (no quote fields), trades whose quote reserves are off k by > 1e-6
    pub q_launches: u64,
    pub q_trades: u64,
    pub q_fallback: u64,
    pub q_kdev: u64,
    pub creates_out_of_scope: u64,
    pub creates_no_quote: u64,
    pub decisions: u64,
    pub decided_immediately: u64,
    pub buys: [u64; NM],
    pub closed: [u64; NM],
    pub net_sol: [f64; NM],
    /// buys the weather pause skipped, and what they would have made (closed ones)
    pub paused_buys: [u64; NM],
    pub paused_closed: [u64; NM],
    pub paused_net_sol: [f64; NM],
    /// decisions taken while the weather pause was on
    pub paused_decisions: u64,
    /// the latest decision's weather (crash30, n)
    pub last_wx: (f64, u32),
    pub finalized: u64,
    pub gap_launches: u64,
    pub late01_trades: u64,
    pub key_moved: u64,
    pub orphans_used: u64,
    pub holes: u64,
    pub full_tx: u64,
    /// fp: decisions without the create transaction (k_ix '?'), and launches whose group keys changed after the
    /// decision (per key kind: k_ix, k_full, k_lay)
    pub fx_missing_at_dec: u64,
    pub gf_key_moved: [u64; 3],
    /// per decision: µs from reading the triggering line to the decision (processing), and since its recv_us
    pub proc_us: Vec<f32>,
    /// speculative feature + score computations (off the decision path)
    pub spec_us: Vec<f32>,
    pub spec_miss: u64,
    /// of the decisions that had to update at the trigger: those done by patching the window counts + rescoring
    pub spec_patched: u64,
    pub lat_us: Vec<f32>,
    pub since_create_ms: Vec<f32>,
}

pub(crate) struct Orphan {
    pub(crate) t: Trade,
    pub(crate) slot: u64,
    pub(crate) recv_ms: i64,
    pub(crate) sig: u64,
    pub(crate) seq: u64,
    /// (state.bin: in the extension section)
    pub(crate) recv_us: u64,
}

// ------------------------------------------------------------------------------------------------ engine
pub struct Engine {
    pub hist: History,
    pub launches: FxHashMap<Key, Launch>,
    pub(crate) decide_q: BinaryHeap<Reverse<(u64, u64, Key)>>,
    pub(crate) final_q: BinaryHeap<Reverse<(i64, u64, Key)>>,
    pub(crate) orphans: FxHashMap<Key, Vec<Orphan>>,
    pub(crate) orphan_q: VecDeque<(i64, Key)>,
    pub max_slot: u64,
    pub clock: i64,
    pub(crate) last_trade_ts: i64,
    pub(crate) holes: VecDeque<(i64, i64)>,
    pub(crate) seq: u64,
    pub models: Option<Arc<ModelSet>>,
    pub out: Option<Sender<Out>>,
    pub exclude: FxHashSet<Key>,
    pub stats: Stats,
    pub catchup: bool,
    pub live: bool,
    evbuf: Vec<Event>,
    touched: Vec<Key>,
    /// launches whose fp group-form inputs only may have moved (see `speculate`)
    gf_touched: Vec<Key>,
    pub(crate) model_gen: u64,
    /// AIDEN_NO_PATCH=1: always recompute stale speculative results (checks that patching is exact)
    no_patch: bool,
    /// --research: write the research records (all creates, launches with outcome, early buyers, paths) instead of
    /// decisions/outcomes/trades. Feature and outcome logic is unchanged.
    pub research: bool,
    /// --scope (research): 0 = sol (the bot's scope, default; byte-identical to the live engine), 1 = nonsol (every
    /// non-Mayhem launch is processed so the history is shared; only non-SOL launches are written), 2 = all (every
    /// non-Mayhem launch processed and written)
    pub scope: u8,
    /// non-SOL launches in flight: mint -> (quote mint, initial virtual quote reserves)
    qinfo: FxHashMap<Key, (Key, u64)>,
    pub(crate) create_seen: FxHashSet<Key>,
    pub(crate) create_q: VecDeque<(i64, Key)>,
    /// nonsol-exits research: per-trade path dump of every finalized launch (SOL and non-SOL) (execution order, SOL-eq scale) up to t0 + PATH_S
    pub paths: Option<PathDump>,
}

/// nonsol-exits research only: after a non-SOL launch is finalized (t0 + 150 s, unchanged), its trades are kept in a
/// side table (nothing else in the engine reads it) and later trades of the same mint are added the add_trade way
/// (same dedupe key, same SOL-eq conversion), flagged `late`; at t0 + PATH_S + 30 the whole list is put in exec_order and
/// written: one CSV row per trade with ts - t0 <= PATH_S.
pub const PATH_S: i64 = 610;
pub struct Tail {
    pub t0: i64,
    pub c_slot: u64,
    pub vq0: u64,
    pub creator: Key,
    pub trades: Vec<Tr>,
    pub late: Vec<bool>,
    pub keys: FxHashSet<(u64, u64, u64)>,
    pub ret: f64,
    pub why: u8,
    pub secs: f64,
    pub gap: bool,
}
pub struct PathDump {
    pub w: flate2::write::GzEncoder<std::io::BufWriter<std::fs::File>>,
    pub tails: FxHashMap<Key, Tail>,
    pub q: BinaryHeap<Reverse<(i64, u64, Key)>>,
    pub n_launch: u64,
    pub n_rows: u64,
    pub n_late: u64,
    pub n_drop: u64,
}

/// Per line: when it was read (for the decision latency).
pub struct LineCtx {
    pub read_at: Instant,
    pub recv_us: u64,
    pub slot: u64,
}

fn sig_hash(sig: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in sig {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn now_us() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
}

impl Engine {
    pub fn new() -> Engine {
        Engine {
            hist: History::default(),
            launches: FxHashMap::default(),
            decide_q: BinaryHeap::new(),
            final_q: BinaryHeap::new(),
            orphans: FxHashMap::default(),
            orphan_q: VecDeque::new(),
            max_slot: 0,
            clock: i64::MIN,
            last_trade_ts: i64::MIN,
            holes: VecDeque::new(),
            seq: 0,
            models: None,
            out: None,
            exclude: FxHashSet::default(),
            stats: Stats::default(),
            catchup: false,
            live: false,
            evbuf: Vec::with_capacity(16),
            touched: Vec::with_capacity(8),
            gf_touched: Vec::with_capacity(8),
            model_gen: 0,
            no_patch: std::env::var("AIDEN_NO_PATCH").is_ok_and(|v| v == "1"),
            research: false,
            scope: 0,
            qinfo: FxHashMap::default(),
            create_seen: FxHashSet::default(),
            create_q: VecDeque::new(),
            paths: None,
        }
    }

    /// One pump-feed line. Decisions due at this line's slot come first, before its own events are even decoded.
    pub fn on_line(&mut self, bytes: &[u8], read_at: Instant) {
        let Some(l) = crate::line::parse(bytes) else { return };
        self.stats.lines += 1;
        let ctx = LineCtx { read_at, recv_us: l.recv_us, slot: l.slot };
        if l.slot > self.max_slot {
            self.max_slot = l.slot;
        }
        while self.decide_q.peek().is_some_and(|Reverse((due, _, _))| *due <= l.slot) {
            let Reverse((_, _, mint)) = self.decide_q.pop().unwrap();
            self.decide(&mint, &ctx, false);
        }
        if !self.touched.is_empty() || !self.gf_touched.is_empty() {
            self.speculate();
        }
        let mut evs = std::mem::take(&mut self.evbuf);
        evs.clear();
        let mut fp = None;
        let mut fpx: Option<FpTx> = None;
        match l.kind {
            crate::line::Kind::Logs => {
                let mut rd = crate::events::LogReader::new();
                crate::line::for_each_log(l.raw, |s| rd.line(s, &mut evs));
            }
            crate::line::Kind::FullTx => {
                if let Some((f, x)) = crate::events::read_full_tx(l.raw, &mut evs) {
                    fp = Some(f);
                    fpx = x;
                }
            }
            crate::line::Kind::Other => {}
        }
        if !evs.is_empty() {
            let sig = sig_hash(l.sig);
            if let Some(x) = fpx.as_mut() {
                x.sig = sig;
            }
            for e in evs.drain(..) {
                self.stats.events += 1;
                match e {
                    Event::Create(c) => self.on_create(&c, &l, fp, fpx.as_ref(), &ctx),
                    Event::Trade(t) => self.on_trade(t, l.slot, l.recv_ms, l.recv_us, sig, l.kind == crate::line::Kind::Logs),
                    Event::Complete => {}
                }
            }
        }
        self.evbuf = evs;
        if !self.touched.is_empty() || !self.gf_touched.is_empty() {
            self.speculate();
        }
        self.finalize_due();
    }

    fn finalize_due(&mut self) {
        while self.final_q.peek().is_some_and(|Reverse((due, _, _))| *due <= self.clock) {
            let Reverse((_, _, mint)) = self.final_q.pop().unwrap();
            self.finalize(&mint);
        }
        if self.paths.is_some() {
            self.flush_paths(false);
        }
    }

    /// nonsol-exits: write the due (all = every remaining) non-SOL paths.
    pub fn flush_paths(&mut self, all: bool) {
        use std::io::Write;
        let clock = self.clock;
        let Some(pd) = self.paths.as_mut() else { return };
        while pd.q.peek().is_some_and(|Reverse((due, _, _))| all || *due <= clock) {
            let Reverse((_, _, mint)) = pd.q.pop().unwrap();
            let Some(tl) = pd.tails.remove(&mint) else { continue };
            // late trades the 150 s finalize could not see but that belong to its window (ts - t0 <= 150) are left out,
            // so the first 150 s are exactly the engine's (same set, same execution order); counted in n_drop
            let mut idx: Vec<usize> = (0..tl.trades.len()).filter(|&i| !(tl.late[i] && tl.trades[i].ts - tl.t0 <= REVEAL_S)).collect();
            pd.n_drop += (tl.trades.len() - idx.len()) as u64;
            exec_order(&tl.trades, &mut idx);
            let m = bs58::encode(&mint).into_string();
            let mut s = String::with_capacity(4096);
            pd.n_launch += 1;
            for (k, &i) in idx.iter().enumerate() {
                let t = &tl.trades[i];
                let rts = t.ts - tl.t0;
                if rts > PATH_S {
                    continue;
                }
                pd.n_rows += 1;
                pd.n_late += tl.late[i] as u64;
                use std::fmt::Write as _;
                let _ = writeln!(s, "{m},{},{},{k},{},{rts},{},{},{},{},{},{},{},{},{},{}", tl.t0, tl.c_slot, t.rel, t.vsr, t.vtr, t.fee,
                                 t.is_buy as u8, t.sol, t.tokens, tl.late[i] as u8, tl.ret, tl.why, tl.gap as u8);
            }
            if idx.is_empty() {
                use std::fmt::Write as _;
                let _ = writeln!(s, "{m},{},{},-1,0,0,0,0,0,0,0,0,0,{},{},{}", tl.t0, tl.c_slot, tl.ret, tl.why, tl.gap as u8);
            }
            let _ = pd.w.write_all(s.as_bytes());
        }
    }

    fn on_create(&mut self, c: &Create, l: &crate::line::Line, fp: Option<Fingerprint>, fpx: Option<&FpTx>, ctx: &LineCtx) {
        if self.research {
            if self.create_seen.insert(c.mint) {
                self.create_q.push_back((c.timestamp, c.mint));
                if let Some(out) = &self.out {
                    let _ = out.send(Out::Create(Box::new(CreateRec {
                        mint: c.mint, ts: c.timestamp, slot: l.slot, recv_us: l.recv_us, name: c.name.clone(),
                        symbol: c.symbol.clone(), uri: c.uri.clone(), creator: c.creator, quote_mint: c.quote_mint,
                        mayhem: c.mayhem, in_scope: c.in_scope(), vsr: c.vsr, vtr: c.vtr, rtr: c.rtr, supply: c.supply,
                    })));
                }
            }
            while self.create_q.front().is_some_and(|x| x.0 < c.timestamp - 3600) {
                let (_, m) = self.create_q.pop_front().unwrap();
                self.create_seen.remove(&m);
            }
        }
        if c.quote_mint.is_none() {
            self.stats.creates_no_quote += 1;
        }
        let nonsol = !c.in_scope();
        if nonsol && (self.scope == 0 || c.mayhem) {
            self.stats.creates_out_of_scope += 1;
            return;
        }
        if let Some(la) = self.launches.get_mut(&c.mint) {
            // the research takes the first full transaction of the mint (after the decision too: the final keys)
            let new_fx = la.fptx.is_none() && fpx.is_some();
            if new_fx {
                la.fptx = fpx.map(|x| Box::new(x.clone()));
            }
            if la.fp.is_none() && fp.is_some() {
                la.fp = fp;
                la.version += 1;
                self.stats.full_tx += 1;
                self.touched.push(c.mint);
            } else if new_fx {
                // (not reached in practice: the fingerprint and the transaction come together) its fp keys changed:
                // recompute its fp inputs at the decision without disturbing the others
                if let Some(s) = la.spec.as_mut() {
                    s.gf_gen = 0;
                }
                if la.decided.is_none() && !self.gf_touched.contains(&c.mint) {
                    self.gf_touched.push(c.mint);
                }
            }
            return;
        }
        self.stats.creates_in_scope += 1;
        let qi = if nonsol {
            // the SOL-equivalent scale: x_eq = x * 30 SOL / this launch's initial virtual quote reserves
            let vq0 = c.vqr.filter(|v| *v > 0).or(c.vsr).unwrap_or(0);
            if vq0 == 0 {
                self.stats.creates_out_of_scope += 1;
                self.stats.creates_in_scope -= 1;
                return;
            }
            self.stats.q_launches += 1;
            let q = (c.quote_mint.unwrap_or([0u8; 32]), vq0);
            self.qinfo.insert(c.mint, q);
            Some(q)
        } else {
            None
        };
        if fp.is_some() {
            self.stats.full_tx += 1;
        }
        let t = c.timestamp;
        if t > self.clock {
            self.clock = t;
        }
        self.finalize_due();
        let h = &mut self.hist;
        h.apply(t);
        // base history, as of t (python's loop: counts before this launch, outcomes revealed by t)
        let nm_base_s = py_lower(&c.name);
        let nm_base = name_key(&nm_base_s);
        let cs = h.cr.get(&c.creator).copied().unwrap_or(CrStat { last: i64::MIN, ..Default::default() });
        let ns = h.nm.get(&nm_base).copied().unwrap_or_default();
        let (mut csum, mut ccnt, mut nsum, mut ncnt) = (cs.sum, cs.cnt as i64, ns.sum, ns.cnt as i64);
        for a in h.ring.iter().rev() {
            if a.rt <= t {
                break;
            }
            if a.creator == c.creator {
                csum -= a.r2;
                ccnt -= 1;
            }
            if a.nm == nm_base {
                nsum -= a.r2;
                ncnt -= 1;
            }
        }
        let base_hist = [
            cs.n as f64,
            if ccnt > 0 { csum / ccnt as f64 } else { f64::NAN },
            if cs.last != i64::MIN { (t - cs.last) as f64 / 60.0 } else { f64::NAN },
            ns.n as f64,
            if ncnt > 0 { nsum / ncnt as f64 } else { f64::NAN },
        ];
        let ce = h.cr.entry(c.creator).or_insert(CrStat { last: i64::MIN, ..Default::default() });
        ce.n += 1;
        ce.last = t;
        h.nm.entry(nm_base).or_default().n += 1;
        // template: the same name (lower, stripped) by other creators in the last hour, and its revealed returns (6 h)
        let nt = py_strip(&nm_base_s);
        let (nm_tpl, name_tpl) = if nt.is_empty() {
            (None, [0.0, f64::NAN, 0.0])
        } else {
            let k = name_key(nt);
            let q = h.nseen.entry(k).or_default();
            while q.front().is_some_and(|x| x.0 <= t - 3600 - MARGIN) {
                q.pop_front();
            }
            let others = q.iter().filter(|x| x.0 > t - 3600 && x.0 <= t && x.1 != c.creator).count();
            q.push_back((t, c.creator));
            let (m, n) = match h.nres.get_mut(&k) {
                Some(qr) => {
                    while qr.front().is_some_and(|x| x.0 <= t - 21600 - MARGIN) {
                        qr.pop_front();
                    }
                    mean(qr.iter().filter(|x| x.0 > t - 21600 && x.0 <= t).map(|x| x.1))
                }
                None => (f64::NAN, 0),
            };
            (Some(k), [others as f64, m, n as f64])
        };
        // copy / theme inputs and the weather at t (pf_tests.py): from the history only, so fixed from now on
        let (cpk, words) = cp_key_words(&c.name);
        let cp = h.cp_feats(cpk, &words, t);
        h.cp_see(cpk, &words, t);
        let wx = h.weather(t);
        self.seq += 1;
        let mut la = Launch {
            mint: c.mint, c_slot: l.slot, t0: t, creator: c.creator, name: c.name.clone(), symbol: c.symbol.clone(),
            uri: if self.research { c.uri.clone() } else { String::new() }, recv_us: l.recv_us, seq: self.seq, fp, trades: Vec::with_capacity(32), keys: FxHashSet::default(), nm_base,
            base_hist, name_tpl, nm_tpl, cpk, words, cp, wx, decided: None, spec: None, version: 1, late01: 0, catchup: self.catchup,
            fptx: fpx.map(|x| Box::new(x.clone())), lt: Vec::with_capacity(32), lay_dirty: false,
        };
        if let Some(os) = self.orphans.remove(&c.mint) {
            for o in os {
                self.stats.orphans_used += 1;
                let tq = match qi {
                    Some(q) => to_eq(&o.t, q.1, &mut self.stats),
                    None => o.t,
                };
                add_trade(&mut la, &tq, o.slot, o.recv_ms, o.recv_us, o.sig, true, o.seq, &self.exclude);
            }
        }
        let due = l.slot + 2;
        self.final_q.push(Reverse((t + REVEAL_S, self.seq, c.mint)));
        self.launches.insert(c.mint, la);
        self.touched.push(c.mint);
        if self.max_slot >= due {
            self.stats.decided_immediately += 1;
            self.decide(&c.mint, ctx, true);
        } else {
            self.decide_q.push(Reverse((due, self.seq, c.mint)));
        }
    }

    fn on_trade(&mut self, t: Trade, slot: u64, recv_ms: i64, recv_us: u64, sig: u64, from_logs: bool) {
        if self.last_trade_ts != i64::MIN && t.timestamp - self.last_trade_ts >= GAP_S {
            self.holes.push_back((self.last_trade_ts, t.timestamp));
            self.stats.holes += 1;
        }
        if t.timestamp > self.last_trade_ts {
            self.last_trade_ts = t.timestamp;
        }
        if t.timestamp > self.clock {
            self.clock = t.timestamp;
        }
        self.seq += 1;
        let t = match self.qinfo.get(&t.mint) {
            Some(q) => to_eq(&t, q.1, &mut self.stats),
            None => t,
        };
        match self.launches.get_mut(&t.mint) {
            Some(la) => {
                let added = add_trade(la, &t, slot, recv_ms, recv_us, sig, from_logs, self.seq, &self.exclude);
                if la.lay_dirty {
                    // the logs copy of a create-tx trade first seen in the full transaction: the layout (payer_buy)
                    // may change, the other inputs not: only the fp keys / inputs are recomputed
                    la.lay_dirty = false;
                    if la.decided.is_none() {
                        if let Some(s) = la.spec.as_mut() {
                            s.gf_gen = 0;
                        }
                        if !self.gf_touched.contains(&t.mint) {
                            self.gf_touched.push(t.mint);
                        }
                    }
                }
                if added && slot <= la.c_slot + 1 {
                    if la.decided.is_some() {
                        la.late01 += 1;
                        self.stats.late01_trades += 1;
                    } else {
                        la.version += 1;
                        if !self.touched.contains(&t.mint) {
                            self.touched.push(t.mint);
                        }
                    }
                }
            }
            None => {
                if let Some(pd) = self.paths.as_mut() {
                    if let Some(tl) = pd.tails.get_mut(&t.mint) {
                        let mut dummy = Stats::default();
                        let te = if tl.vq0 > 0 { to_eq(&t, tl.vq0, &mut dummy) } else { t };
                        if slot >= tl.c_slot && tl.keys.insert((sig, te.rsr, te.rtr)) {
                            tl.trades.push(Tr {
                                rel: (slot - tl.c_slot).min(u32::MAX as u64) as u32, ts: te.timestamp, recv_ms, seq: self.seq,
                                is_buy: te.is_buy, own: false, by_creator: te.user == tl.creator, sol: te.sol, tokens: te.tokens,
                                vsr: te.vsr, vtr: te.vtr,
                                fee: te.fee_bps.map_or(95.0, |v| v as f64) + te.creator_fee_bps.map_or(30.0, |v| v as f64),
                                user: te.user,
                            });
                            tl.late.push(true);
                        }
                    }
                }
                // a trade before its launch's create (no order is promised across lines): kept a few seconds
                self.orphans.entry(t.mint).or_default().push(Orphan { t, slot, recv_ms, sig, seq: self.seq, recv_us });
                self.orphan_q.push_back((t.timestamp, t.mint));
                while self.orphan_q.front().is_some_and(|x| x.0 < self.clock - 5) {
                    let (ts, m) = self.orphan_q.pop_front().unwrap();
                    if let Some(v) = self.orphans.get_mut(&m) {
                        v.retain(|o| o.t.timestamp > ts);
                        if v.is_empty() {
                            self.orphans.remove(&m);
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------------------------- decision
    fn decide(&mut self, mint: &Key, ctx: &LineCtx, immediate: bool) {
        let Some(la) = self.launches.get_mut(mint) else { return };
        if la.decided.is_some() {
            return;
        }
        let fresh = la.spec.as_ref().is_some_and(|s| fresh(&self.hist, s, la, self.model_gen));
        if !fresh {
            self.stats.spec_miss += 1;
            let mut sp = la.spec.take();
            if !self.no_patch && sp.as_mut().is_some_and(|sp| patch(&mut self.hist, sp, la, self.models.as_deref(), self.model_gen)) {
                self.stats.spec_patched += 1;
                la.spec = sp;
            } else {
                la.spec = Some(Box::new(compute(&mut self.hist, la, self.models.as_deref(), self.model_gen)));
            }
        } else {
            let mut sp = la.spec.take().unwrap(); gf_refresh(&mut self.hist, &mut sp, la, self.models.as_deref()); la.spec = Some(sp);
        }
        let sp = la.spec.as_mut().unwrap();
        let (f, scores, k, ks, kc, t) = (sp.feats, sp.scores, sp.key, sp.shp_key, sp.csh_key, la.t0);
        let (gk, c_slot, lseq, fx_at_dec) = (sp.gf_keys, la.c_slot, la.seq, la.fptx.is_some());
        let lay_dec = if self.research {
            let lay = crate::gf::layout(&la.trades, &la.lt, &la.creator, la.recv_us, la.fptx.as_deref());
            std::mem::take(&mut crate::gf::key_strings(la.fptx.as_deref(), f[7], &lay)[2])
        } else {
            String::new()
        };
        let gn_dec = self.hist.gf.gn;
        let wal = std::mem::take(&mut sp.wal);
        let cut = self.models.as_ref().map_or([f64::NAN; NM], |m| m.cut);
        let theta = self.models.as_ref().map_or(f64::INFINITY, |m| m.theta);
        let buy_raw: [bool; NM] = std::array::from_fn(|i| scores[i] >= cut[i]);
        // weather pause (all models): the crash share of the launches revealed in the last 30 min (NaN under 20)
        let paused = la.wx.0 >= theta;
        let wx = (la.wx.0, la.wx.1, paused);
        let buy_flags = buy_raw.map(|b| b && !paused);
        let proc_us = ctx.read_at.elapsed().as_nanos() as f32 / 1000.0;
        let now = now_us();
        self.stats.decisions += 1;
        self.stats.fx_missing_at_dec += !fx_at_dec as u64;
        self.stats.paused_decisions += paused as u64;
        self.stats.last_wx = la.wx;
        for i in 0..NM {
            if buy_flags[i] {
                self.stats.buys[i] += 1;
            }
            if buy_raw[i] && !buy_flags[i] {
                self.stats.paused_buys[i] += 1;
            }
        }
        if !self.catchup {
            self.stats.proc_us.push(proc_us);
            if self.live {
                self.stats.lat_us.push(now.saturating_sub(ctx.recv_us) as f32);
            }
            self.stats.since_create_ms.push(ctx.recv_us.saturating_sub(la.recv_us) as f32 / 1000.0);
        }
        if let (Some(out), false, false) = (&self.out, la.catchup, self.research) {
            let _ = out.send(Out::Decision(Box::new(DecisionRec {
                mint: la.mint, t0: t, c_slot: la.c_slot, trig_slot: ctx.slot, create_recv_us: la.recv_us,
                trig_recv_us: ctx.recv_us, now_us: now, proc_us, immediate, feats: f, scores, cut, buy: buy_flags, buy_raw, wx,
                model_day: self.models.as_ref().map(|m| m.last_day.clone()).unwrap_or_default(),
            })));
        }
        // after the decision: this launch now counts in the windows of later ones
        self.hist.push_seen(k, ks, kc, &wal, t);
        self.hist.gf.see(&gk, t, c_slot, lseq);
        // undecided launches this one now counts for (same template / shape / coarse shape key, a shared early
        // buyer, or a fingerprint group key): re-speculate them after this line's decisions (off their decision path)
        for (m, o) in self.launches.iter() {
            if o.decided.is_some() || o.t0 < t {
                continue;
            }
            let Some(s) = o.spec.as_ref() else { continue };
            let hit = (o.t0 > t && (s.key == k || s.shp_key == ks || s.csh_key == kc))
                || (!wal.is_empty() && s.wal.iter().any(|w| wal.contains(w)));
            if hit && !self.touched.contains(m) {
                self.touched.push(*m);
            } else if !hit && (o.t0, o.c_slot, o.seq) > (t, c_slot, lseq) && (0..3).any(|j| s.gf_keys[j] == gk[j])
                && !self.gf_touched.contains(m) {
                self.gf_touched.push(*m);
            }
        }
        if let Some(la) = self.launches.get_mut(mint) {
            la.decided = Some(Box::new(Decided {
                feats: f, scores, buy: buy_flags, buy_raw, wx, cut, tpl_key: k, shp_key: ks, csh_key: kc, wal,
                decided_recv_us: ctx.recv_us, trig_slot: ctx.slot, immediate, gf_keys: gk, fx_at_dec, lay_dec, gn_dec,
            }));
        }
    }

    /// Recomputes the speculative features + scores of launches whose slot-0/1 data changed on this line.
    fn speculate(&mut self) {
        // launches only the group windows moved for: their fp inputs only (never their other inputs: those keep the
        // 5-model engine's refresh rules, so the other models' decisions are unchanged)
        let gtouched = std::mem::take(&mut self.gf_touched);
        for m in &gtouched {
            let Some(la) = self.launches.get_mut(m) else { continue };
            if la.decided.is_some() || !la.spec.as_ref().is_some_and(|s| fresh(&self.hist, s, la, self.model_gen)) {
                continue;
            }
            let t0 = Instant::now();
            let mut sp = la.spec.take().unwrap(); gf_refresh(&mut self.hist, &mut sp, la, self.models.as_deref()); la.spec = Some(sp);
            if !self.catchup {
                self.stats.spec_us.push(t0.elapsed().as_nanos() as f32 / 1000.0);
            }
        }
        self.gf_touched = gtouched;
        self.gf_touched.clear();
        let touched = std::mem::take(&mut self.touched);
        for m in &touched {
            let Some(la) = self.launches.get_mut(m) else { continue };
            if la.decided.is_some() {
                continue;
            }
            if la.spec.as_ref().is_some_and(|s| fresh(&self.hist, s, la, self.model_gen)) {
                let mut sp = la.spec.take().unwrap(); gf_refresh(&mut self.hist, &mut sp, la, self.models.as_deref()); la.spec = Some(sp);
                continue;
            }
            let t0 = Instant::now();
            let mut sp = la.spec.take();
            if !self.no_patch && sp.as_mut().is_some_and(|sp| patch(&mut self.hist, sp, la, self.models.as_deref(), self.model_gen)) {
                la.spec = sp;
            } else {
                la.spec = Some(Box::new(compute(&mut self.hist, la, self.models.as_deref(), self.model_gen)));
            }
            if !self.catchup {
                self.stats.spec_us.push(t0.elapsed().as_nanos() as f32 / 1000.0);
            }
        }
        self.touched = touched;
        self.touched.clear();
    }

    pub fn set_models(&mut self, m: Arc<ModelSet>) {
        self.models = Some(m);
        self.model_gen += 1;
    }

    // -------------------------------------------------------------------------------------------- outcome
    fn finalize(&mut self, mint: &Key) {
        let Some(la) = self.launches.get(mint) else { return };
        if la.decided.is_none() {
            let ctx = LineCtx { read_at: Instant::now(), recv_us: 0, slot: self.max_slot };
            self.decide(mint, &ctx, true);
        }
        let la = self.launches.remove(mint).unwrap();
        let quote = self.qinfo.remove(mint);
        let d = la.decided.as_ref().unwrap();
        let mut idx: Vec<usize> = (0..la.trades.len()).collect();
        exec_order(&la.trades, &mut idx);
        let v = without_own(&la.trades, &idx);
        let o = outcome(&la.trades, &v, la.t0);
        // The history learns from the complete first slots (as the facts do), late arrivals included: early buyers and
        // the template key are recomputed, and the launch's template-count entry moved if its key changed.
        let (mut dev, mut buy) = (0u64, 0u64);
        let mut buyers: Vec<Key> = Vec::new();
        for x in v.iter().take_while(|x| la.trades[x.i].rel <= 1) {
            let t = &la.trades[x.i];
            if t.is_buy {
                if t.by_creator {
                    dev += t.sol;
                } else {
                    buy += t.sol;
                    if !buyers.contains(&t.user) {
                        buyers.push(t.user);
                    }
                }
            }
        }
        let key = tpl_key(dev as f64 / 1e9, buy as f64 / 1e9);
        let ks = shp_key(buy as f64 / 1e9, buyers.len());
        let kc = csh_key(buy as f64 / 1e9, buyers.len());
        if ks != d.shp_key {
            History::unsee(&mut self.hist.shp_seen, &d.shp_key, la.t0);
            self.hist.shp_seen.entry(ks).or_default().push_back(la.t0);
        }
        if kc != d.csh_key {
            History::unsee(&mut self.hist.csh_seen, &d.csh_key, la.t0);
            self.hist.csh_seen.entry(kc).or_default().push_back(la.t0);
        }
        for w in &d.wal {
            if !buyers.contains(w) {
                History::unsee(&mut self.hist.wseen, w, la.t0);
            }
        }
        for w in &buyers {
            if !d.wal.contains(w) {
                self.hist.wseen.entry(*w).or_default().push_back(la.t0);
            }
        }
        if key != d.tpl_key {
            if let Some(q) = self.hist.seen.get_mut(&d.tpl_key) {
                if let Some(p) = q.iter().rposition(|x| *x == la.t0) {
                    q.remove(p);
                }
            }
            self.hist.seen.entry(key).or_default().push_back(la.t0);
            self.stats.key_moved += 1;
        }
        while self.holes.front().is_some_and(|x| x.1 < self.clock - 7200) {
            self.holes.pop_front();
        }
        let gap = self.holes.iter().any(|&(a, b)| la.t0 <= b && la.t0 + HORIZON_S >= a);
        self.stats.finalized += 1;
        if let Some(pd) = self.paths.as_mut() {
            pd.q.push(Reverse((la.t0 + PATH_S + 30, la.seq, la.mint)));
            pd.tails.insert(la.mint, Tail {
                t0: la.t0, c_slot: la.c_slot, vq0: quote.map_or(0, |q| q.1), creator: la.creator, trades: la.trades.clone(),
                late: vec![false; la.trades.len()], keys: la.keys.clone(), ret: o.ret, why: o.why, secs: o.secs, gap,
            });
        }
        // fingerprint group keys from the complete slots 0-1 and the create transaction (the research's, which reads
        // the whole recording), dev_sol as decided (the launch table's): presence moved if they changed, the result
        // filed under them (gap launches keep their presence and reveal nothing, as in fp_tail.py)
        let lay = crate::gf::layout(&la.trades, &la.lt, &la.creator, la.recv_us, la.fptx.as_deref());
        let gk = crate::gf::keys(la.fptx.as_deref(), d.feats[7], &lay);
        let gn_fin = self.hist.gf.gn;
        let mut key_moved = [false; 3];
        for j in 0..3 {
            key_moved[j] = gk[j] != d.gf_keys[j];
            self.stats.gf_key_moved[j] += key_moved[j] as u64;
        }
        self.hist.gf.moved(&d.gf_keys, &gk, la.t0, la.c_slot, la.seq);
        if !gap {
            let fd = o.why == 1 && o.secs <= 5.0;
            self.hist.gf.reveal(&gk, la.t0 + REVEAL_S, la.c_slot, la.seq, o.ret.clamp(-1.0, 1.0), fd);
        }
        if gap {
            // the research drops launches in a recording hole from its dataset: they leave the template counts too
            self.stats.gap_launches += 1;
            if let Some(q) = self.hist.seen.get_mut(&key) {
                if let Some(p) = q.iter().rposition(|x| *x == la.t0) {
                    q.remove(p);
                }
            }
            if let Some(n) = la.nm_tpl {
                if let Some(q) = self.hist.nseen.get_mut(&n) {
                    if let Some(p) = q.iter().rposition(|x| x.0 == la.t0 && x.1 == la.creator) {
                        q.remove(p);
                    }
                }
            }
            History::unsee(&mut self.hist.shp_seen, &ks, la.t0);
            History::unsee(&mut self.hist.csh_seen, &kc, la.t0);
            for w in &buyers {
                History::unsee(&mut self.hist.wseen, w, la.t0);
            }
        } else {
            let r2 = o.ret.clamp(-1.0, 2.0);
            let r1 = o.ret.clamp(-1.0, 1.0);
            let shp = ShpRev { k1: ks, k2: kc, r1, crash: r1 < -0.4, buyers: buyers.clone() };
            self.hist.push_ready(Reveal {
                rt: la.t0 + REVEAL_S,
                base: Some(BaseRev { creator: la.creator, nm: la.nm_base, r2, buyers }),
                tpl: Some(TplRev { k: key, nm: la.nm_tpl, r1, crash: r1 < -0.4, sold: o.creator_sell > 0 }),
                shp: Some(shp),
                cp: Some(CpRev { k: la.cpk, words: la.words.clone(), r1 }),
            });
        }
        for i in 0..NM {
            if d.buy[i] {
                self.stats.closed[i] += 1;
                self.stats.net_sol[i] += o.ret * SIZE;
            }
            if d.buy_raw[i] && !d.buy[i] {
                self.stats.paused_closed[i] += 1;
                self.stats.paused_net_sol[i] += o.ret * SIZE;
            }
        }
        if let (Some(out), true, false) = (&self.out, self.research, self.scope == 1 && quote.is_none()) {
            let mut rec = research_rec(&la, d, &v, &o, gap);
            rec.quote = quote;
            rec.fp = Some(Box::new(FpRec {
                has_tx: la.fptx.is_some(), tx_at_decision: d.fx_at_dec, k_ix: la.fptx.as_ref().map_or("?".into(), |x| x.k_ix.clone()),
                cu_price: la.fptx.as_ref().map(|x| x.cu_price), tip: la.fptx.as_ref().map(|x| x.tip),
                n_tip: la.fptx.as_ref().map(|x| x.n_tip), alt: la.fptx.as_ref().map(|x| x.alt), n_signers: la.fptx.as_ref().map(|x| x.n_signers),
                payer_not_creator: lay.pnc, payer_buy: lay.payer_buy, bw5: lay.bw5, mtx_max: lay.mtx_max,
                k_lay: crate::gf::key_strings(la.fptx.as_deref(), d.feats[7], &lay)[2].clone(), key_moved,
                k_lay_dec: d.lay_dec.clone(), gn_dec: d.gn_dec, gn_fin,
            }));
            let _ = out.send(Out::Research(rec));
        }
        if let (Some(out), false, false) = (&self.out, la.catchup, self.research) {
            let _ = out.send(Out::Outcome(Box::new(OutcomeRec {
                mint: la.mint, t0: la.t0, ret: o.ret, gap, why: o.why, secs: o.secs, n_trades: v.len() as u32,
                late01: la.late01,
            })));
            for (i, model) in MODEL_NAMES.iter().enumerate() {
                if d.buy_raw[i] {
                    let rec = Box::new(TradeRec {
                        model, mint: la.mint, t0: la.t0, score: d.scores[i], cutoff: d.cut[i], entry: o.entry,
                        hole: o.hole, exit: o.exit, why: o.why, secs: o.secs, ret: o.ret, net_sol: o.ret * SIZE,
                        decided_recv_us: d.decided_recv_us, gap, wx: (d.wx.0, d.wx.1),
                    });
                    // real buys go to trades.jsonl; buys the weather pause skipped to paused.jsonl (hypothetical)
                    let _ = out.send(if d.buy[i] { Out::Trade(rec) } else { Out::Paused(rec) });
                }
            }
        }
    }

    pub fn pending(&self) -> usize {
        self.launches.len()
    }
}

/// The launch's features and both scores from what has arrived so far (no side effects on the history but window
/// pruning). Run speculatively whenever a slot-0/1 trade or the fingerprint arrives, so the decision itself is a lookup.
fn compute(h: &mut History, la: &Launch, models: Option<&ModelSet>, model_gen: u64) -> Spec {
    let t = la.t0;
    let mut f = [f64::NAN; NF];
        f[0] = (t.rem_euclid(86400) / 3600) as f64;
        match la.fp {
            Some(fp) => {
                f[1] = 1.0;
                f[2] = fp.cu_price.map_or(f64::NAN, |v| v as f64);
                f[3] = fp.tip_lamports as f64;
                f[4] = if fp.alt { 1.0 } else { 0.0 };
            }
            None => f[1] = 0.0,
        }
        // slots 0..1 in execution order, our wallets' trades taken out (parity mode only)
        let mut idx: Vec<usize> = (0..la.trades.len()).filter(|&i| la.trades[i].rel <= 1).collect();
        exec_order(&la.trades, &mut idx);
        let v = without_own(&la.trades, &idx);
        let (mut dev, mut buy, mut sell) = (0u64, 0u64, 0u64);
        let mut creator_sold = false;
        let mut buyers: Vec<(Key, u32, u64)> = Vec::new(); // user, first slot, SOL bought
        for x in &v {
            let tr = &la.trades[x.i];
            if tr.is_buy {
                if tr.by_creator {
                    dev += tr.sol;
                } else {
                    buy += tr.sol;
                    match buyers.iter_mut().find(|b| b.0 == tr.user) {
                        Some(b) => {
                            b.1 = b.1.min(tr.rel);
                            b.2 += tr.sol;
                        }
                        None => buyers.push((tr.user, tr.rel, tr.sol)),
                    }
                }
            } else {
                sell += tr.sol;
                if tr.by_creator && tr.ts - t <= HORIZON_S {
                    creator_sold = true;
                }
            }
        }
        f[5] = v.len() as f64;
        f[6] = v.last().map_or(0.0, |x| (x.vsr - INITIAL_VSR as i64) as f64 / 1e9);
        f[7] = dev as f64 / 1e9;
        f[8] = buy as f64 / 1e9;
        f[9] = sell as f64 / 1e9;
        f[10] = if creator_sold { 1.0 } else { 0.0 };
        f[11] = buyers.len() as f64;
        f[12] = buyers.iter().filter(|b| b.1 == 0).count() as f64;
        f[13] = buyers.iter().map(|b| b.2).max().map_or(0.0, |m| m as f64 / 1e9);
        f[14] = py_len(&la.name) as f64;
        f[15] = if py_isupper(&la.symbol) { 1.0 } else { 0.0 };
        f[16..21].copy_from_slice(&la.base_hist);
        // early buyers' revealed history (as of t)
        let mut known: Vec<(f64, u32)> = Vec::new();
        for b in &buyers {
            let ws = h.w.get(&b.0).copied().unwrap_or_default();
            let (mut s, mut c) = (ws.sum, ws.cnt as i64);
            for a in h.ring.iter().rev() {
                if a.rt <= t {
                    break;
                }
                for u in &a.buyers {
                    if *u == b.0 {
                        s -= a.r2;
                        c -= 1;
                    }
                }
            }
            if c >= 3 {
                known.push((s / c as f64, c as u32));
            }
        }
        f[21] = known.len() as f64;
        if !known.is_empty() {
            f[22] = mean(known.iter().map(|k| k.0)).0;
            f[23] = known.iter().map(|k| k.0).fold(f64::NEG_INFINITY, f64::max);
            f[24] = known.iter().map(|k| k.0).fold(f64::INFINITY, f64::min);
            f[25] = mean(known.iter().map(|k| if k.0 > 0.0 { 1.0 } else { 0.0 })).0;
        }
        f[26] = known.iter().fold(0.0, |a, k| a + k.1 as f64);
        // template: (creator buy / 0.05) x (others' buys, log buckets of 15%)
        let k = tpl_key(f[7], f[8]);
        let q = h.seen.entry(k).or_default();
        while q.front().is_some_and(|x| *x <= t - 21600 - MARGIN) {
            q.pop_front();
        }
        f[27] = q.iter().filter(|x| **x > t - 3600 && **x <= t).count() as f64;
        f[28] = q.iter().filter(|x| **x > t - 21600 && **x <= t).count() as f64;
        if let Some(qr) = h.res.get_mut(&k) {
            while qr.front().is_some_and(|x| x.rt <= t - 21600 - MARGIN) {
                qr.pop_front();
            }
            let r6 = || qr.iter().filter(|x| x.rt > t - 21600 && x.rt <= t);
            let (m, n6) = mean(r6().map(|x| x.r));
            if n6 >= 5 {
                f[29] = m;
                f[30] = mean(r6().map(|x| if x.crash { 1.0 } else { 0.0 })).0;
                f[31] = mean(r6().map(|x| if x.sold { 1.0 } else { 0.0 })).0;
            }
            let (m1, n1) = mean(r6().filter(|x| x.rt > t - 3600).map(|x| x.r));
            if n1 >= 3 {
                f[32] = m1;
            }
        }
        f[33..36].copy_from_slice(&la.name_tpl);
        // shape (clf_shape.py): (others' buys, 15% log buckets) x (early buyers, up to 15), and the coarse version
        let ks = shp_key(f[8], buyers.len());
        let kc = csh_key(f[8], buyers.len());
        let (mut b6, mut b1) = (std::mem::take(&mut h.buf6), std::mem::take(&mut h.buf1));
        let a = win_counts(&mut h.shp_seen, &mut h.shp_res, &mut b6, &mut b1, ks, t);
        f[36..41].copy_from_slice(&a);
        let b = win_counts(&mut h.csh_seen, &mut h.csh_res, &mut b6, &mut b1, kc, t);
        (h.buf6, h.buf1) = (b6, b1);
        f[41] = b[0];
        f[42] = b[2];
        f[43] = b[3];
        // repeat wallets: launches each early buyer joined (slots 0-1) in the last 1 h / 6 h
        let wal: Vec<Key> = buyers.iter().map(|b| b.0).collect();
        let rw = rw_feats(h, &wal, t);
        f[44..49].copy_from_slice(&rw);
        f[CP0..CP0 + 11].copy_from_slice(&la.cp);
        // operator-fingerprint group form (fp_tail.py): the three keys from the create transaction (if arrived) and the
        // slot-0/1 layout so far, then the group windows
        let lay = crate::gf::layout(&la.trades, &la.lt, &la.creator, la.recv_us, la.fptx.as_deref());
        let gk = crate::gf::keys(la.fptx.as_deref(), f[7], &lay);
        let mut buf = std::mem::take(&mut h.gf_buf);
        let g = h.gf.feats(&gk, t, la.c_slot, la.seq, &mut buf);
        h.gf_buf = buf;
        f[GF0..GF0 + crate::gf::NG].copy_from_slice(&g);
    let scores = match models {
        Some(m) => m.score(&f),
        None => [f64::NAN; NM],
    };
    Spec { feats: f, scores, key: k, shp_key: ks, csh_key: kc, wal, version: la.version, model_gen, seen_pushes: h.seen_pushes,
           gf_keys: gk, gf_gen: h.gf.gn }
}

/// Whether a speculative result still holds: same inputs, same models, and no launch of the same template decided
/// since (a same-key launch decided later still counts for this one if its timestamp is not later).
/// The same for the shape keys; a shared early buyer pushed since makes it stale whatever its timestamp.
fn fresh(h: &History, s: &Spec, la: &Launch, model_gen: u64) -> bool {
    s.version == la.version
        && s.model_gen == model_gen
        && (s.seen_pushes == h.seen_pushes
            || (h.recent_keys.front().is_some_and(|f| f.0 <= s.seen_pushes + 1)
                && !h.recent_keys.iter().any(|&(n, k, ks, kc, t)| {
                    n > s.seen_pushes && (k == s.key || ks == s.shp_key || kc == s.csh_key) && t < la.t0
                })
                && !s.wal.iter().any(|w| h.wlast.get(w).is_some_and(|&n| n > s.seen_pushes))))
}

/// Adds a trade to its launch; false if it is a copy (same signature and reserves) or before the launch's slot.
#[allow(clippy::too_many_arguments)]
fn add_trade(la: &mut Launch, t: &Trade, slot: u64, recv_ms: i64, recv_us: u64, sig: u64, from_logs: bool, seq: u64,
             exclude: &FxHashSet<Key>) -> bool {
    if slot < la.c_slot {
        return false;
    }
    if !la.keys.insert((sig, t.rsr, t.rtr)) {
        // a copy: if it is the logs copy of a trade first seen in the full transaction, the research (which reads the
        // logs lines only) has it too
        if from_logs {
            if let Some(i) = (0..la.trades.len()).find(|&i| {
                let x = &la.trades[i];
                la.lt[i].0 == sig && !la.lt[i].2 && x.sol == t.sol && x.user == t.user && x.is_buy == t.is_buy && x.tokens == t.tokens
            }) {
                // the research's receive time is the logs line's
                la.lt[i].1 = recv_us;
                la.lt[i].2 = true;
                la.lay_dirty = true;
            }
        }
        return false;
    }
    la.lt.push((sig, recv_us, from_logs));
    la.trades.push(Tr {
        rel: (slot - la.c_slot).min(u32::MAX as u64) as u32,
        ts: t.timestamp,
        recv_ms,
        seq,
        is_buy: t.is_buy,
        own: !exclude.is_empty() && exclude.contains(&t.user),
        by_creator: t.user == la.creator,
        sol: t.sol,
        tokens: t.tokens,
        vsr: t.vsr,
        vtr: t.vtr,
        fee: t.fee_bps.map_or(95.0, |v| v as f64) + t.creator_fee_bps.map_or(30.0, |v| v as f64),
        user: t.user,
    });
    true
}

/// The template key: creator buy rounded to 0.05 SOL, others' slot 0-1 buys in ~15% log buckets (numpy rounding).
fn tpl_key(dev_sol: f64, buy_sol: f64) -> (i32, i32) {
    ((dev_sol / 0.05).round_ties_even() as i32, ((buy_sol + 0.1).ln() / 0.15).round_ties_even() as i32)
}

/// Shape key: others' slot 0-1 buys in ~15% log buckets x early buyers (exact up to 15).
fn shp_key(buy_sol: f64, n_buyers: usize) -> (i32, i32) {
    (((buy_sol + 0.1).ln() / 0.15).round_ties_even() as i32, n_buyers.min(15) as i32)
}

/// Coarse shape key: ~30% log buckets x early buyers in groups of 3.
fn csh_key(buy_sol: f64, n_buyers: usize) -> (i32, i32) {
    (((buy_sol + 0.1).ln() / 0.30).round_ties_even() as i32, (n_buyers.min(15) / 3) as i32)
}

fn pre_vtr(t: &Tr) -> i64 {
    if t.is_buy { t.vtr as i64 + t.tokens as i64 } else { t.vtr as i64 - t.tokens as i64 }
}

/// Puts `idx` (indexes into `tr`) in execution order (skadoosh `facts.execution_rank`): by slot; within a slot, each
/// trade's token reserves before it are the previous trade's after, chains followed from their heads; broken chains
/// joined from where the slot opened, nearest first, ties in arrival order.
pub fn exec_order(tr: &[Tr], idx: &mut Vec<usize>) {
    idx.sort_by_key(|&i| (tr[i].rel, tr[i].recv_ms, tr[i].seq));
    let mut out = Vec::with_capacity(idx.len());
    let mut prev_end: i64 = INITIAL_VTR as i64;
    let mut s = 0;
    while s < idx.len() {
        let rel = tr[idx[s]].rel;
        let mut e = s;
        while e < idx.len() && tr[idx[e]].rel == rel {
            e += 1;
        }
        let g = &idx[s..e];
        if g.len() == 1 {
            out.push(g[0]);
            prev_end = tr[g[0]].vtr as i64;
            s = e;
            continue;
        }
        let n = g.len();
        let posts: Vec<i64> = g.iter().map(|&i| tr[i].vtr as i64).collect();
        let pres: Vec<i64> = g.iter().map(|&i| pre_vtr(&tr[i])).collect();
        let mut seen = vec![false; n];
        let mut pieces: Vec<Vec<usize>> = Vec::new();
        let heads = (0..n).filter(|&k| !posts.contains(&pres[k])).chain(0..n);
        for h in heads {
            if seen[h] {
                continue;
            }
            let mut piece = Vec::new();
            let mut cur = Some(h);
            while let Some(c) = cur {
                if seen[c] {
                    break;
                }
                seen[c] = true;
                piece.push(c);
                cur = (0..n).find(|&k| pres[k] == posts[c] && !seen[k]);
            }
            pieces.push(piece);
        }
        let order: Vec<usize> = if pieces.len() == 1 {
            pieces.pop().unwrap()
        } else {
            let mut o = Vec::with_capacity(n);
            let mut at = prev_end;
            while !pieces.is_empty() {
                let mut j = 0;
                let mut best = i128::MAX;
                for (pi, p) in pieces.iter().enumerate() {
                    let d = (pres[p[0]] as i128 - at as i128).abs();
                    if d < best {
                        best = d;
                        j = pi;
                    }
                }
                let p = pieces.remove(j);
                at = posts[*p.last().unwrap()];
                o.extend(p);
            }
            o
        };
        prev_end = posts[*order.last().unwrap()];
        out.extend(order.iter().map(|&k| g[k]));
        s = e;
    }
    *idx = out;
}

/// A trade in execution order with its reserves as the market would have had them without our wallets' trades
/// (skadoosh `facts.without_own`; only used when `--exclude-wallets` is given).
#[derive(Clone, Copy)]
pub struct View {
    pub i: usize,
    pub vsr: i64,
    pub vtr: i64,
}

fn without_own(tr: &[Tr], order: &[usize]) -> Vec<View> {
    let mut out = Vec::with_capacity(order.len());
    let (mut cs, mut ct) = (0.0f64, 0.0f64);
    let any = order.iter().any(|&i| tr[i].own);
    for &i in order {
        let t = &tr[i];
        if t.own {
            if t.is_buy {
                cs += t.sol as f64;
                ct -= t.tokens as f64;
            } else {
                cs -= t.sol as f64;
                ct += t.tokens as f64;
            }
            continue;
        }
        if any {
            out.push(View { i, vsr: (t.vsr as f64 - cs).round_ties_even() as i64, vtr: (t.vtr as f64 - ct).round_ties_even() as i64 });
        } else {
            out.push(View { i, vsr: t.vsr as i64, vtr: t.vtr as i64 });
        }
    }
    out
}

pub struct Outcome {
    pub entry: (f64, f64, f64),
    pub hole: bool,
    pub exit: (f64, f64, f64),
    pub why: u8,
    pub secs: f64,
    pub ret: f64,
    pub creator_sell: u64,
}

/// skadoosh facts' e2 `tp30_sl20_2m` and backtest.net_return (0.1 SOL, 0.0003 + 0.0003 SOL tx).
pub fn outcome(tr: &[Tr], v: &[View], t0: i64) -> Outcome {
    let rel = |x: &View| tr[x.i].rel;
    let rts = |x: &View| tr[x.i].ts - t0;
    let last2 = v.iter().rposition(|x| rel(x) <= 2);
    let (mut e_vsr, mut e_vtr, e_fee) = match last2 {
        Some(p) => (v[p].vsr as f64, v[p].vtr as f64, tr[v[p].i].fee),
        None => (INITIAL_VSR as f64, INITIAL_VTR as f64, DEFAULT_FEE),
    };
    let nxt = last2.map_or(0, |p| p + 1);
    let mut hole = false;
    if let Some(x) = v.get(nxt) {
        let t = &tr[x.i];
        let (pre_vsr, pre_vtr) = if t.is_buy {
            (x.vsr - t.sol as i64, x.vtr + t.tokens as i64)
        } else {
            (x.vsr + t.sol as i64, x.vtr - t.tokens as i64)
        };
        if pre_vsr as f64 > e_vsr + HOLE_LAMPORTS {
            hole = true;
            e_vsr = pre_vsr as f64;
            e_vtr = pre_vtr as f64;
        }
    }
    let e_price = e_vsr / e_vtr;
    let mut trig: Option<(usize, u8)> = None;
    let mut last_cand: Option<usize> = None;
    for (p, x) in v.iter().enumerate().skip(nxt) {
        if rts(x) > HORIZON_S {
            continue;
        }
        last_cand = Some(p);
        if trig.is_none() {
            let px = (x.vsr as f64 / x.vtr as f64) / e_price;
            if px >= TP {
                trig = Some((p, 0));
            } else if px <= SL {
                trig = Some((p, 1));
            }
        }
    }
    let (exit, why, secs) = match trig {
        Some((p, why)) => {
            let r = rel(&v[p]);
            let mut s = p;
            while s + 1 < v.len() && rel(&v[s + 1]) <= r {
                s += 1;
            }
            ((v[s].vsr as f64, v[s].vtr as f64, tr[v[s].i].fee), why, (rts(&v[s]) as f64).clamp(0.0, HORIZON_S as f64))
        }
        None => match last_cand {
            Some(p) => ((v[p].vsr as f64, v[p].vtr as f64, tr[v[p].i].fee), 2, HORIZON_S as f64),
            None => ((e_vsr, e_vtr, e_fee), 2, HORIZON_S as f64),
        },
    };
    let lamports = SIZE * 1e9 / (1.0 + e_fee / 1e4);
    let tokens = e_vtr - e_vsr * e_vtr / (e_vsr + lamports);
    let (x_vsr, x_vtr, x_fee) = exit;
    let out = (x_vsr - x_vsr * x_vtr / (x_vtr + tokens)) * (1.0 - x_fee / 1e4) / 1e9;
    let ret = (out - SIZE - TX - TX) / SIZE;
    let creator_sell = v.iter().filter(|x| {
        let t = &tr[x.i];
        t.by_creator && !t.is_buy && t.ts - t0 <= HORIZON_S
    }).map(|x| tr[x.i].sol).sum();
    Outcome { entry: (e_vsr, e_vtr, e_fee), hole, exit, why, secs, ret, creator_sell }
}

/// Research record of a finalized launch: decision inputs, outcome, complete early buyers and the per-slot path
/// (execution order, trades with ts <= t0 + REVEAL_S), from exactly the trades `outcome` saw.
fn research_rec(la: &Launch, d: &Decided, v: &[View], o: &Outcome, gap: bool) -> Box<ResearchRec> {
    let tr = &la.trades;
    let mut buyers: Vec<BuyerRec> = Vec::new();
    for x in v.iter().take_while(|x| tr[x.i].rel <= 1) {
        let t = &tr[x.i];
        if t.is_buy && !t.by_creator {
            match buyers.iter_mut().find(|b| b.user == t.user) {
                Some(b) => {
                    b.n_buys += 1;
                    b.lamports += t.sol;
                    b.first_rel = b.first_rel.min(t.rel);
                }
                None => buyers.push(BuyerRec {
                    user: t.user, order: buyers.len() as u32, first_rel: t.rel, n_buys: 1, lamports: t.sol,
                    sell_lamports_150: 0, at_decision: d.wal.contains(&t.user),
                }),
            }
        }
    }
    let mut path: Vec<SlotRec> = Vec::new();
    let mut cur: Option<(u32, f64, f64)> = None; // rel, hi px, lo px
    let mut hi_at = 0usize;
    let mut lo_at = 0usize;
    for (k, x) in v.iter().enumerate() {
        let t = &tr[x.i];
        if t.ts - la.t0 > REVEAL_S {
            continue;
        }
        let px = x.vsr as f64 / x.vtr as f64;
        if cur.is_none_or(|c| c.0 != t.rel) {
            let (ov, ot) = if t.is_buy { (x.vsr - t.sol as i64, x.vtr + t.tokens as i64) } else { (x.vsr + t.sol as i64, x.vtr - t.tokens as i64) };
            path.push(SlotRec {
                rel: t.rel, ts_rel: t.ts - la.t0, n: 0, open_vsr: ov, open_vtr: ot, vsr: x.vsr, vtr: x.vtr, fee_bps: t.fee,
                hi_vsr: x.vsr, hi_vtr: x.vtr, lo_vsr: x.vsr, lo_vtr: x.vtr, hi_first: true, buy_lamports: 0, sell_lamports: 0,
                creator_buy_lamports: 0, creator_sell_lamports: 0, eb_sell_lamports: 0,
            });
            cur = Some((t.rel, px, px));
            hi_at = k;
            lo_at = k;
        }
        let p = path.last_mut().unwrap();
        let c = cur.as_mut().unwrap();
        p.n += 1;
        p.vsr = x.vsr;
        p.vtr = x.vtr;
        p.fee_bps = t.fee;
        p.ts_rel = t.ts - la.t0;
        if px > c.1 {
            c.1 = px;
            p.hi_vsr = x.vsr;
            p.hi_vtr = x.vtr;
            hi_at = k;
        }
        if px < c.2 {
            c.2 = px;
            p.lo_vsr = x.vsr;
            p.lo_vtr = x.vtr;
            lo_at = k;
        }
        p.hi_first = hi_at <= lo_at;
        if t.is_buy {
            p.buy_lamports += t.sol;
            if t.by_creator {
                p.creator_buy_lamports += t.sol;
            }
        } else {
            p.sell_lamports += t.sol;
            if t.by_creator {
                p.creator_sell_lamports += t.sol;
            }
            if let Some(b) = buyers.iter_mut().find(|b| b.user == t.user) {
                b.sell_lamports_150 += t.sol;
                p.eb_sell_lamports += t.sol;
            }
        }
    }
    Box::new(ResearchRec {
        mint: la.mint, t0: la.t0, c_slot: la.c_slot, trig_slot: d.trig_slot, immediate: d.immediate,
        create_recv_us: la.recv_us, name: la.name.clone(), symbol: la.symbol.clone(), uri: la.uri.clone(),
        creator: la.creator, feats: d.feats, wx: (d.wx.0, d.wx.1), ret: o.ret, why: o.why, secs: o.secs, gap, hole: o.hole, entry: o.entry,
        exit: o.exit, n_trades: v.len() as u32, late01: la.late01, creator_sell_lamports: o.creator_sell, buyers, path,
        fp: None,
        quote: None,
    })
}

/// A non-SOL trade on the SOL-equivalent scale (nonsol research, ported from research/engine-nonsol): every quote
/// amount x (raw quote units) becomes round(x * 30e9 / vq0) "lamports", so the launch's curve starts at the SOL curve's
/// 30 SOL and every SOL input, key and threshold means the same position on the curve. Tokens are unchanged (1.073e15
/// initial virtual tokens on every curve). Without the event's quote fields (vsr still 0) the quote reserves come
/// from k = vq0 * vtr0.
fn to_eq(t: &Trade, vq0: u64, st: &mut Stats) -> Trade {
    let k = vq0 as u128 * INITIAL_VTR as u128;
    let sc = |x: u128| -> u64 { ((x * INITIAL_VSR as u128 + vq0 as u128 / 2) / vq0 as u128) as u64 };
    let mut o = *t;
    st.q_trades += 1;
    let (amt, vq, rq) = if t.vsr == 0 {
        st.q_fallback += 1;
        let vq = (k + t.vtr as u128 / 2) / (t.vtr.max(1) as u128);
        let pre_vtr = if t.is_buy { t.vtr as u128 + t.tokens as u128 } else { (t.vtr as u128).saturating_sub(t.tokens as u128) };
        let pre = (k + pre_vtr / 2) / pre_vtr.max(1);
        (vq.abs_diff(pre), vq, 0u128)
    } else {
        let kk = t.vsr as u128 * t.vtr as u128;
        if (kk as f64 - k as f64).abs() > 1e-6 * k as f64 {
            st.q_kdev += 1;
        }
        (t.sol as u128, t.vsr as u128, t.rsr as u128)
    };
    o.sol = sc(amt);
    o.vsr = sc(vq);
    o.rsr = sc(rq);
    o
}
