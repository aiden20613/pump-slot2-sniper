//! Rug memory (RUG_MEMORY_MIN, backtest option "C10" in research/rugmem/eval.py): skip a buy when, within the last
//! RUG_MEMORY_MIN minutes before the decision, any other launch with the same folded NAME (name == name) or the same
//! folded SYMBOL (symbol == symbol) visibly rugged.
//!
//! - rugged: that launch's result under the backtest's exit rule (engine.rs `outcome`: entry = the curve after the
//!   last trade of slots <= 2 in execution order (hole rule included), take profit x1.3 / stop loss x0.8 on any trade
//!   up to 120 s, sold at the end of the trigger's slot) is below -40%;
//! - visible: from its exit on, as the backtest's `vis_rug = ts + 2 + secs` (a rug counts if vis < t0 + 1 of the
//!   launch being decided and vis >= that - window);
//! - fold: research/rugmem/build.py `fold` (NFKC, lowercase, look-alike letters -> Latin, accents off, letters and
//!   digits only), per character from the generated table fold_table.rs (equal to the whole-string fold on every
//!   recorded name and symbol); empty keys never match.
//!
//! Every in-scope launch is followed from its create through the feed (no extra RPC): the trades of a slot are put in
//! execution order once the feed is 2 slots past it, so the work per trade is O(1) (amortised). A launch is dropped
//! at its first trigger or 130 s after its create; rug events after the window (at least 10 min). The engine and
//! aiden-paper are untouched: this module only reads the feed events aiden-live already decodes (ev.rs).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::events::Key;
use crate::ev::{CreateEv, Ev, TradeEv};

// the backtest's exit rule (engine.rs constants; `matches_engine_outcome` checks the whole rule against engine::outcome)
const INITIAL_VSR: u64 = crate::engine::INITIAL_VSR;
const INITIAL_VTR: u64 = crate::engine::INITIAL_VTR;
const DEFAULT_FEE: f64 = 125.0;
const HORIZON_S: i64 = 120;
const HOLE_LAMPORTS: f64 = 0.05 * 1e9;
const TP: f64 = 1.3;
const SL: f64 = 0.8;
const SIZE: f64 = 0.1;
const TX: f64 = 0.0003;
/// a launch's result is final by then (120 s horizon + margin)
const KEEP_LAUNCH_S: i64 = 130;
/// a slot is put in execution order once the feed is this many slots past it (late lines of the slot still count)
const CLOSE_LAG: u64 = 2;
pub const RUG_RET: f64 = -0.4;

/// research/rugmem/build.py `fold()`.
pub fn fold(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            if c.is_ascii_alphanumeric() {
                o.push(c.to_ascii_lowercase());
            }
            continue;
        }
        let u = c as u32;
        let k = &crate::fold_table::KEEP;
        let i = k.partition_point(|r| r.1 < u);
        if i < k.len() && k[i].0 <= u {
            o.push(c);
            continue;
        }
        let m = &crate::fold_table::MAP;
        if let Ok(j) = m.binary_search_by_key(&u, |x| x.0) {
            o.push_str(m[j].1);
        }
    }
    o
}

#[derive(Clone, Copy, Debug)]
struct T {
    vsr: u64,
    vtr: u64,
    sol: u64,
    tokens: u64,
    is_buy: bool,
    ts: i64,
    fee: f64,
}

impl T {
    fn pre(&self) -> (i64, i64) {
        if self.is_buy {
            (self.vsr as i64 - self.sol as i64, self.vtr as i64 + self.tokens as i64)
        } else {
            (self.vsr as i64 + self.sol as i64, self.vtr as i64 - self.tokens as i64)
        }
    }
}

struct Launch {
    t0: i64,
    c_slot: u64,
    name: String,
    symbol: String,
    k_nm: String,
    k_sy: String,
    seen: FxHashSet<u64>,
    /// slots not yet put in order: (rel, trades in arrival order), rel ascending
    open: Vec<(u32, Vec<T>)>,
    /// the highest slot already put in order (later trades of it or earlier slots are late: not counted)
    done_rel: Option<u32>,
    /// execution order: the token reserves after the previous slot
    prev_end: i64,
    /// (vsr, vtr, fee) after the last trade of slots <= 2 (the entry before the hole rule)
    entry: (f64, f64, f64),
    e_price: Option<f64>,
    hole: bool,
    resolved: bool,
    /// the last trade within the 120 s horizon after the entry, in execution order (the engine's time exit)
    last_cand: Option<(f64, f64, f64)>,
    time_done: bool,
}

/// A visible rug: a launch whose exit-rule result was below -40%.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Rug {
    pub mint: Key,
    pub name: String,
    pub symbol: String,
    pub k_nm: String,
    pub k_sy: String,
    pub t0: i64,
    pub secs: f64,
    pub ret: f64,
    /// t0 + 2 + secs: counts for decisions at t0' + 1 > vis
    pub vis: f64,
    pub why: u8,
}

/// Any exit-rule trigger (take profit or stop loss) the tracker resolved: rugs and the rest (the replay check).
#[derive(Clone, Debug)]
pub struct Exit {
    pub mint: Key,
    pub t0: i64,
    pub secs: f64,
    pub ret: f64,
    pub why: u8,
    pub hole: bool,
}

// ------------------------------------------------------------------------------------------------ F1 fast inputs
/// launches older than this (by their create ts) can't count for any fast input any more (6 h window)
const FAST_WIN_S: i64 = 21_600;
/// the engine finalizes a launch at t0 + 150 s (REVEAL_S): a create of the same mint before that is the same launch
const REVEAL_S: i64 = 150;
/// the engine's feed hole: two consecutive trades (by time) this far apart (GAP_S)
const GAP_S: i64 = 60;

#[derive(Clone, Copy)]
struct FEnt {
    ts: i64,
    /// t0 + 2 + secs of a rug (ret < -0.4) found by the tracker, else +inf
    vis_rug: f64,
}

/// The 16 FAST inputs of research/rugmem/build.py (`fast_mem`), in real time: every in-scope launch (re-creates of
/// a mint after the engine finalized it count again, as the launch table's second row), filed under its folded name
/// and folded symbol, with its rug's visible time from the tracker and the engine's feed holes (gap launches count
/// as launches but reveal nothing). Queried at a launch's decision (`RugMem::fast_inputs`).
pub struct FastMem {
    ents: VecDeque<FEnt>,
    /// sequence number of ents[0]
    base: u64,
    by_nm: FxHashMap<String, VecDeque<u64>>,
    by_sy: FxHashMap<String, VecDeque<u64>>,
    /// mint -> (t0, seq, k_nm, k_sy) of its latest create (kept 10 min)
    alive: FxHashMap<Key, (i64, u64, String, String)>,
    alive_q: VecDeque<(i64, Key)>,
    /// the engine's feed holes (last trade ts, next trade ts)
    holes: VecDeque<(i64, i64)>,
    last_trade_ts: i64,
    last_sweep: i64,
    pub creates: u64,
    pub recreates: u64,
}

impl Default for FastMem {
    fn default() -> Self {
        FastMem {
            ents: VecDeque::new(), base: 0, by_nm: Default::default(), by_sy: Default::default(), alive: Default::default(),
            alive_q: VecDeque::new(), holes: VecDeque::new(), last_trade_ts: i64::MIN, last_sweep: 0, creates: 0, recreates: 0,
        }
    }
}

impl FastMem {
    /// An in-scope create. `clock`: the chain clock before it (the engine keeps a launch until t0 + 150 <= clock).
    fn on_create(&mut self, c: &CreateEv, k_nm: &str, k_sy: &str, clock: i64) {
        if let Some(a) = self.alive.get(&c.mint) {
            if a.0 + REVEAL_S > clock {
                return; // the same launch (its full transaction after its logs line, ...)
            }
            self.recreates += 1;
        }
        let seq = self.base + self.ents.len() as u64;
        self.ents.push_back(FEnt { ts: c.ts, vis_rug: f64::INFINITY });
        for (map, k) in [(&mut self.by_nm, k_nm), (&mut self.by_sy, k_sy)] {
            if !k.is_empty() {
                map.entry(k.to_string()).or_default().push_back(seq);
            }
        }
        self.alive.insert(c.mint, (c.ts, seq, k_nm.to_string(), k_sy.to_string()));
        self.alive_q.push_back((c.ts, c.mint));
        self.creates += 1;
    }

    /// Every trade (any mint): the engine's hole detection (engine.rs on_trade).
    fn on_trade_ts(&mut self, ts: i64) {
        if self.last_trade_ts != i64::MIN && ts - self.last_trade_ts >= GAP_S {
            self.holes.push_back((self.last_trade_ts, ts));
        }
        if ts > self.last_trade_ts {
            self.last_trade_ts = ts;
        }
    }

    fn on_rug(&mut self, mint: &Key, t0: i64, vis: f64) {
        if let Some(&(ts, seq, _, _)) = self.alive.get(mint) {
            if ts == t0 && seq >= self.base {
                self.ents[(seq - self.base) as usize].vis_rug = vis;
            }
        }
    }

    fn prune(&mut self, clock: i64) {
        let lim = clock - FAST_WIN_S - 900;
        while self.ents.front().is_some_and(|e| e.ts < lim) {
            self.ents.pop_front();
            self.base += 1;
        }
        while self.alive_q.front().is_some_and(|x| x.0 + 600 < clock) {
            let (t, m) = self.alive_q.pop_front().unwrap();
            if self.alive.get(&m).is_some_and(|a| a.0 == t) {
                self.alive.remove(&m);
            }
        }
        while self.holes.front().is_some_and(|h| h.1 < clock - FAST_WIN_S - 3600) {
            self.holes.pop_front();
        }
        if clock - self.last_sweep >= 600 {
            self.last_sweep = clock;
            let base = self.base;
            for map in [&mut self.by_nm, &mut self.by_sy] {
                map.retain(|_, q| {
                    while q.front().is_some_and(|&s| s < base) {
                        q.pop_front();
                    }
                    !q.is_empty()
                });
            }
        }
    }

    /// engine.rs finalize: a launch is a gap launch when a feed hole overlaps [t0, t0 + 120]
    pub fn gap(&self, ts: i64) -> bool {
        self.holes.iter().any(|&(a, b)| ts <= b && ts + HORIZON_S >= a)
    }

    /// build.py fast_mem for one key: [n10, n30, n60, rug10, rug30, rug60, rugsh60, since_rug].
    fn key_inputs(&self, map: &FxHashMap<String, VecDeque<u64>>, k: &str, ts_i: i64, seq_i: u64) -> [f64; 8] {
        let mut o = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f64::NAN, f64::NAN];
        if k.is_empty() {
            return o;
        }
        let Some(q) = map.get(k) else { return o };
        let td = (ts_i + 1) as f64;
        let (mut nres, mut best) = (0u32, f64::NEG_INFINITY);
        for &s in q.iter() {
            if s < self.base || s == seq_i {
                continue;
            }
            let e = &self.ents[(s - self.base) as usize];
            // earlier in build.py's (ts, output order) sort; output order = create order for equal ts
            if !(e.ts < ts_i || (e.ts == ts_i && s < seq_i)) || e.ts < ts_i - FAST_WIN_S {
                continue;
            }
            let gap = self.gap(e.ts);
            let vr = if gap { f64::INFINITY } else { e.vis_rug };
            let vs = if gap { f64::INFINITY } else if vr.is_finite() { vr } else { e.ts as f64 + REVEAL_S as f64 };
            for (j, w) in [600i64, 1800, 3600].into_iter().enumerate() {
                if e.ts >= ts_i - w {
                    o[j] += 1.0;
                    if vr < td {
                        o[3 + j] += 1.0;
                    }
                }
            }
            if e.ts >= ts_i - 3600 && vs < td {
                nres += 1;
            }
            if vr < td && vr > best {
                best = vr;
            }
        }
        if nres > 0 {
            o[6] = o[5] / nres as f64;
        }
        if best.is_finite() {
            o[7] = (td - best) / 60.0;
        }
        o
    }
}

#[derive(Default)]
pub struct RugMem {
    /// the F1 fast inputs (LIVE_MODEL=f1 only)
    pub fast: Option<FastMem>,
    launches: FxHashMap<Key, Launch>,
    by_age: VecDeque<(i64, Key)>,
    close_q: VecDeque<(u64, Key)>,
    events: VecDeque<Rug>,
    nm_n: FxHashMap<String, u32>,
    sy_n: FxHashMap<String, u32>,
    pub max_slot: u64,
    pub clock: i64,
    /// rugs found since start / the last `take_new`
    pub new: Vec<Rug>,
    /// every trigger (only filled with `record_exits`)
    pub exits: Vec<Exit>,
    pub record_exits: bool,
    /// every result incl. time exits (the rug model's index; RUG model only): drained by the trader
    pub results: Vec<Exit>,
    pub keep_results: bool,
    time_q: VecDeque<(i64, Key)>,
    pub rugs_total: u64,
    pub late_trades: u64,
    pub launches_total: u64,
}

impl RugMem {
    pub fn on_ev(&mut self, e: &Ev) {
        match e {
            Ev::Create(c) => self.on_create(c),
            Ev::Trade(t) => self.on_trade(t),
            Ev::Complete(_) => {}
        }
    }

    pub fn on_create(&mut self, c: &CreateEv) {
        if !c.in_scope {
            return;
        }
        let (k_nm, k_sy) = (fold(&c.name), fold(&c.symbol));
        if let Some(f) = self.fast.as_mut() {
            f.on_create(c, &k_nm, &k_sy, self.clock);
        }
        if self.launches.contains_key(&c.mint) {
            return;
        }
        self.clock = self.clock.max(c.ts);
        self.launches_total += 1;
        self.launches.insert(c.mint, Launch {
            t0: c.ts, c_slot: c.slot, name: c.name.clone(), symbol: c.symbol.clone(), k_nm, k_sy, seen: FxHashSet::default(),
            open: Vec::new(), done_rel: None, prev_end: INITIAL_VTR as i64,
            entry: (INITIAL_VSR as f64, INITIAL_VTR as f64, DEFAULT_FEE), e_price: None, hole: false, resolved: false,
            last_cand: None, time_done: false,
        });
        self.by_age.push_back((c.ts, c.mint));
        if self.keep_results {
            self.time_q.push_back((c.ts, c.mint));
        }
    }

    pub fn on_trade(&mut self, t: &TradeEv) {
        self.clock = self.clock.max(t.ts);
        if let Some(f) = self.fast.as_mut() {
            f.on_trade_ts(t.ts);
        }
        let Some(l) = self.launches.get_mut(&t.mint) else { return };
        if l.resolved || t.slot < l.c_slot {
            return;
        }
        // the same trade from its logs line and its full-transaction line: once
        if t.key != 0 && !l.seen.insert(t.key) {
            return;
        }
        let rel = (t.slot - l.c_slot).min(u32::MAX as u64) as u32;
        if l.done_rel.is_some_and(|d| rel <= d) {
            self.late_trades += 1;
            return;
        }
        let x = T {
            vsr: t.curve.vsr, vtr: t.curve.vtr, sol: t.sol, tokens: t.tokens, is_buy: t.is_buy, ts: t.ts,
            fee: (t.curve.fee_bps + t.curve.creator_fee_bps) as f64,
        };
        match l.open.iter().position(|s| s.0 >= rel) {
            Some(i) if l.open[i].0 == rel => l.open[i].1.push(x),
            Some(i) => {
                l.open.insert(i, (rel, vec![x]));
                self.close_q.push_back((t.slot, t.mint));
            }
            None => {
                l.open.push((rel, vec![x]));
                self.close_q.push_back((t.slot, t.mint));
            }
        }
    }

    /// The feed reached `slot`: slots <= slot - 2 are put in order (triggers found); old launches / rugs dropped.
    /// `window_s`: the rug memory window (events are kept at least 10 min).
    pub fn advance(&mut self, slot: u64, window_s: i64) {
        self.max_slot = self.max_slot.max(slot);
        let lim = self.max_slot.saturating_sub(CLOSE_LAG);
        while self.close_q.front().is_some_and(|x| x.0 <= lim) {
            let (_, m) = self.close_q.pop_front().unwrap();
            self.close_upto(&m, lim);
        }
        let clock = self.clock;
        self.settle(clock);
        while self.by_age.front().is_some_and(|x| x.0 + KEEP_LAUNCH_S < self.clock) {
            let (_, m) = self.by_age.pop_front().unwrap();
            self.launches.remove(&m);
        }
        let keep = window_s.max(600) as f64 + 60.0;
        if let Some(f) = self.fast.as_mut() {
            f.prune(self.clock);
        }
        while self.events.front().is_some_and(|e| e.vis + keep < self.clock as f64) {
            let e = self.events.pop_front().unwrap();
            for (map, k) in [(&mut self.nm_n, &e.k_nm), (&mut self.sy_n, &e.k_sy)] {
                if let Some(n) = map.get_mut(k) {
                    *n -= 1;
                    if *n == 0 {
                        map.remove(k);
                    }
                }
            }
        }
    }

    /// Time exits (no trigger within 120 s) of launches with t0 + 122 <= now: visible at t0 + 2 + 120 (rug model only).
    pub fn settle(&mut self, now: i64) {
        while self.time_q.front().is_some_and(|x| x.0 + 2 + HORIZON_S <= now) {
            let (t0, m) = self.time_q.pop_front().unwrap();
            let Some(l) = self.launches.get_mut(&m) else { continue };
            if l.t0 != t0 || l.resolved || l.time_done {
                continue;
            }
            l.time_done = true;
            let (e_vsr, e_vtr, e_fee) = l.entry;
            let (x_vsr, x_vtr, x_fee) = l.last_cand.unwrap_or(l.entry);
            let lamports = SIZE * 1e9 / (1.0 + e_fee / 1e4);
            let tokens = e_vtr - e_vsr * e_vtr / (e_vsr + lamports);
            let out = (x_vsr - x_vsr * x_vtr / (x_vtr + tokens)) * (1.0 - x_fee / 1e4) / 1e9;
            let ret = (out - SIZE - TX - TX) / SIZE;
            self.results.push(Exit { mint: m, t0, secs: HORIZON_S as f64, ret, why: 2, hole: l.hole });
        }
    }

    fn close_upto(&mut self, mint: &Key, lim: u64) {
        let Some(l) = self.launches.get_mut(mint) else { return };
        while !l.resolved && l.open.first().is_some_and(|s| l.c_slot + s.0 as u64 <= lim) {
            let (rel, v) = l.open.remove(0);
            if let Some(x) = close_slot(l, rel, &v, mint) {
                if self.keep_results {
                    self.results.push(x.0.clone());
                }
                if self.record_exits {
                    self.exits.push(x.0);
                }
                if let Some(r) = x.1 {
                    self.rugs_total += 1;
                    if let Some(f) = self.fast.as_mut() {
                        f.on_rug(&r.mint, r.t0, r.vis);
                    }
                    for (map, k) in [(&mut self.nm_n, &r.k_nm), (&mut self.sy_n, &r.k_sy)] {
                        if !k.is_empty() {
                            *map.entry(k.clone()).or_default() += 1;
                        }
                    }
                    self.new.push(r.clone());
                    self.events.push_back(r);
                }
            }
        }
        if l.resolved {
            l.open = Vec::new();
            l.seen = FxHashSet::default();
        }
    }

    /// The latest visible rug with the same folded name or symbol: vis in [td - window, td).
    pub fn check_keys(&self, k_nm: &str, k_sy: &str, td: i64, window_s: i64) -> Option<&Rug> {
        if window_s <= 0 {
            return None;
        }
        let hit_nm = !k_nm.is_empty() && self.nm_n.contains_key(k_nm);
        let hit_sy = !k_sy.is_empty() && self.sy_n.contains_key(k_sy);
        if !hit_nm && !hit_sy {
            return None;
        }
        let (lo, hi) = ((td - window_s) as f64, td as f64);
        self.events.iter()
            .filter(|e| e.vis >= lo && e.vis < hi && ((hit_nm && e.k_nm == k_nm) || (hit_sy && e.k_sy == k_sy)))
            .max_by(|a, b| a.vis.total_cmp(&b.vis))
    }

    pub fn check(&self, name: &str, symbol: &str, td: i64, window_s: i64) -> Option<&Rug> {
        if window_s <= 0 {
            return None;
        }
        self.check_keys(&fold(name), &fold(symbol), td, window_s)
    }

    /// (rugs visible in the last `window_s` before `now`, distinct name/symbol keys they block)
    pub fn blocked_now(&self, now: i64, window_s: i64) -> (usize, usize) {
        let lo = (now - window_s) as f64;
        let mut keys: FxHashSet<(bool, &str)> = FxHashSet::default();
        let mut n = 0;
        for e in self.events.iter().filter(|e| e.vis >= lo && e.vis <= now as f64) {
            n += 1;
            if !e.k_nm.is_empty() {
                keys.insert((false, &e.k_nm));
            }
            if !e.k_sy.is_empty() {
                keys.insert((true, &e.k_sy));
            }
        }
        (n, keys.len())
    }

    pub fn recent(&self, k: usize) -> impl Iterator<Item = &Rug> {
        self.events.iter().rev().take(k)
    }

    pub fn tracked(&self) -> usize {
        self.launches.len()
    }

    /// The 16 F1 fast inputs (f1.rs FAST order) of launch `mint` created at `t0`, as of now (its decision). A launch
    /// whose create the tracker hasn't seen yet (decided on its own create's line) is after every known launch;
    /// `name` / `symbol` are used then. None when the fast inputs are off.
    pub fn fast_inputs(&self, mint: &Key, t0: i64, name: &str, symbol: &str) -> Option<[f64; 16]> {
        let f = self.fast.as_ref()?;
        let (seq, k_nm, k_sy) = match f.alive.get(mint) {
            Some((ts, seq, a, b)) if *ts == t0 => (*seq, a.clone(), b.clone()),
            _ => (u64::MAX, fold(name), fold(symbol)),
        };
        let a = f.key_inputs(&f.by_nm, &k_nm, t0, seq);
        let b = f.key_inputs(&f.by_sy, &k_sy, t0, seq);
        let mut o = [0.0; 16];
        o[..8].copy_from_slice(&a);
        o[8..].copy_from_slice(&b);
        Some(o)
    }
}

/// engine.rs `exec_order` for one slot: arrival order, chains of reserves followed from their heads, broken chains
/// joined from `prev_end`, nearest first.
fn slot_order(g: &[T], prev_end: i64) -> Vec<usize> {
    let n = g.len();
    if n == 1 {
        return vec![0];
    }
    let posts: Vec<i64> = g.iter().map(|t| t.vtr as i64).collect();
    let pres: Vec<i64> = g.iter().map(|t| t.pre().1).collect();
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
    if pieces.len() == 1 {
        return pieces.pop().unwrap();
    }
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
}

/// One slot of a launch in execution order: the entry (slots <= 2), else the trigger check. Returns the exit and,
/// for a result below -40%, the rug.
fn close_slot(l: &mut Launch, rel: u32, v: &[T], mint: &Key) -> Option<(Exit, Option<Rug>)> {
    let order = slot_order(v, l.prev_end);
    let last = v[*order.last().unwrap()];
    l.prev_end = last.vtr as i64;
    l.done_rel = Some(rel);
    if rel <= 2 {
        l.entry = (last.vsr as f64, last.vtr as f64, last.fee);
        return None;
    }
    if l.e_price.is_none() {
        // engine `outcome`: the first trade after the entry starts above it by > 0.05 SOL (missed trades): enter there
        let (pv, pt) = v[order[0]].pre();
        if pv as f64 > l.entry.0 + HOLE_LAMPORTS {
            l.hole = true;
            l.entry.0 = pv as f64;
            l.entry.1 = pt as f64;
        }
        l.e_price = Some(l.entry.0 / l.entry.1);
    }
    let e_price = l.e_price.unwrap();
    let mut why = None;
    for &k in &order {
        let x = &v[k];
        if x.ts - l.t0 > HORIZON_S {
            continue;
        }
        let px = (x.vsr as f64 / x.vtr as f64) / e_price;
        l.last_cand = Some((x.vsr as f64, x.vtr as f64, x.fee));
        if px >= TP {
            why = Some(0);
            break;
        } else if px <= SL {
            why = Some(1);
            break;
        }
    }
    let why = why?;
    l.resolved = true;
    let (e_vsr, e_vtr, e_fee) = l.entry;
    let lamports = SIZE * 1e9 / (1.0 + e_fee / 1e4);
    let tokens = e_vtr - e_vsr * e_vtr / (e_vsr + lamports);
    let (x_vsr, x_vtr, x_fee) = (last.vsr as f64, last.vtr as f64, last.fee);
    let out = (x_vsr - x_vsr * x_vtr / (x_vtr + tokens)) * (1.0 - x_fee / 1e4) / 1e9;
    let ret = (out - SIZE - TX - TX) / SIZE;
    let secs = ((last.ts - l.t0) as f64).clamp(0.0, HORIZON_S as f64);
    let exit = Exit { mint: *mint, t0: l.t0, secs, ret, why, hole: l.hole };
    let rug = (ret < RUG_RET).then(|| {
        Rug { mint: *mint, name: l.name.clone(), symbol: l.symbol.clone(), k_nm: l.k_nm.clone(), k_sy: l.k_sy.clone(), t0: l.t0, secs, ret, vis: l.t0 as f64 + 2.0 + secs, why }
    });
    Some((exit, rug))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pump::Curve;

    #[test]
    fn folds_like_build_py() {
        // build.py's own assertion, Cyrillic look-alikes, fullwidth / math letters, accents, empty keys
        assert_eq!(fold("thаnkyoumеmеcoins"), "thankyoumemecoins");
        assert_eq!(fold("Ѕоlаnа Cаt!"), "solanacat");
        assert_eq!(fold("ＰＥＰＥ"), "pepe");
        assert_eq!(fold("𝐁𝐎𝐍𝐊"), "bonk");
        assert_eq!(fold("Café Ñ"), "cafen");
        assert_eq!(fold("🚀🚀 $"), "");
        assert_eq!(fold("ΑΒΓ"), "aby");
        assert_eq!(fold("狗狗币"), "狗狗币");
    }

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// The tracker's trigger / result equals engine::outcome on the same trades (random curves with dumps, pumps,
    /// shuffled arrival inside slots, missed trades).
    #[test]
    fn matches_engine_outcome() {
        use crate::engine::{Tr, View, exec_order, outcome};
        let mut s = 0x9e3779b97f4a7c15u64;
        let (mut n_trig, mut n_rug, mut n_hole) = (0, 0, 0);
        for case in 0..4000 {
            let t0 = 1_800_000_000i64;
            let c_slot = 400_000_000u64;
            let (mut vsr, mut vtr) = (INITIAL_VSR as f64, INITIAL_VTR as f64);
            let mut trs: Vec<(u64, Tr, TradeEv)> = Vec::new();
            let n_slots = 20 + rng(&mut s) % 330;
            let style = rng(&mut s) % 4;
            for slot_rel in 0..n_slots {
                let k = match rng(&mut s) % 5 { 0 => 0, 1 | 2 => 1, 3 => 2, _ => 1 + rng(&mut s) % 6 };
                let mut in_slot = Vec::new();
                for _ in 0..k {
                    let dump = style == 0 && slot_rel > 10 && rng(&mut s) % 40 == 0;
                    let is_buy = !dump && rng(&mut s) % 100 < if style == 1 { 70 } else { 50 };
                    let (sol, tokens);
                    if is_buy {
                        let sol_in = (1 + rng(&mut s) % 2_000_000_000) as f64;
                        let tok = vtr - vsr * vtr / (vsr + sol_in);
                        vsr += sol_in;
                        vtr -= tok;
                        sol = sol_in as u64;
                        tokens = tok as u64;
                    } else {
                        let sold = vtr.min(INITIAL_VTR as f64) * if dump { 0.3 + (rng(&mut s) % 100) as f64 / 200.0 } else { (rng(&mut s) % 1000) as f64 / 40_000.0 };
                        let out = vsr - vsr * vtr / (vtr + sold);
                        vsr -= out;
                        vtr += sold;
                        sol = out as u64;
                        tokens = sold as u64;
                    }
                    let fee_bps = 95 + rng(&mut s) % 3;
                    let ts = t0 + (slot_rel as f64 * 0.4) as i64;
                    let tr = Tr {
                        rel: slot_rel as u32, ts, recv_ms: 0, seq: 0, is_buy, own: false, by_creator: false, sol, tokens,
                        vsr: vsr as u64, vtr: vtr as u64, fee: (fee_bps + 30) as f64, user: [0u8; 32],
                    };
                    let ev = TradeEv {
                        mint: [1u8; 32], sol, tokens, is_buy, user: [0u8; 32], ts, slot: c_slot + slot_rel,
                        curve: Curve { vsr: vsr as u64, vtr: vtr as u64, rsr: 0, rtr: 1, fee_bps, creator_fee_bps: 30 },
                        fee: 0, creator: None, creator_fee: 0, sig: None, key: 0,
                    };
                    in_slot.push((c_slot + slot_rel, tr, ev));
                }
                // missed trades (feed holes / dropped lines) and shuffled arrival inside the slot
                if rng(&mut s) % 30 == 0 && !in_slot.is_empty() {
                    in_slot.remove((rng(&mut s) % in_slot.len() as u64) as usize);
                }
                if in_slot.len() > 1 && rng(&mut s) % 3 == 0 {
                    in_slot.reverse();
                }
                trs.extend(in_slot);
            }
            for (i, x) in trs.iter_mut().enumerate() {
                x.1.seq = i as u64;
                x.1.recv_ms = i as i64;
                x.2.key = i as u64 + 1;
            }
            // engine
            let tr: Vec<Tr> = trs.iter().map(|x| x.1.clone()).collect();
            let mut idx: Vec<usize> = (0..tr.len()).collect();
            exec_order(&tr, &mut idx);
            let v: Vec<View> = idx.iter().map(|&i| View { i, vsr: tr[i].vsr as i64, vtr: tr[i].vtr as i64 }).collect();
            let o = outcome(&tr, &v, t0);
            // tracker
            let mut m = RugMem { record_exits: true, ..Default::default() };
            m.on_create(&CreateEv {
                mint: [1u8; 32], creator: [2u8; 32], token_program: None, ts: t0, slot: c_slot, name: "Тest".into(), symbol: "T".into(),
                in_scope: true, vtr: INITIAL_VTR, vsr: INITIAL_VSR, rtr: 0,
            });
            for x in &trs {
                m.on_trade(&x.2);
                m.advance(x.0, 600);
            }
            m.advance(c_slot + 10_000, 600);
            if o.why == 2 {
                assert!(m.exits.is_empty(), "case {case}: engine time exit, tracker {:?}", m.exits);
            } else {
                n_trig += 1;
                assert_eq!(m.exits.len(), 1, "case {case}: engine why {} ret {}", o.why, o.ret);
                let x = &m.exits[0];
                assert_eq!((x.why, x.secs, x.hole), (o.why, o.secs, o.hole), "case {case}");
                assert!((x.ret - o.ret).abs() < 1e-12, "case {case}: {} vs {}", x.ret, o.ret);
                n_rug += (o.ret < RUG_RET) as u32;
                n_hole += o.hole as u32;
                assert_eq!(m.rugs_total, (o.ret < RUG_RET) as u64);
            }
        }
        assert!(n_trig > 1000 && n_rug > 100 && n_hole > 5, "coverage: {n_trig} triggers, {n_rug} rugs, {n_hole} holes");
    }

    #[test]
    fn window_and_keys() {
        let mut m = RugMem::default();
        let rug = |name: &str, sym: &str, vis: f64| Rug {
            mint: [3u8; 32], name: name.into(), symbol: sym.into(), k_nm: fold(name), k_sy: fold(sym), t0: 0, secs: 0.0, ret: -0.6, vis, why: 1,
        };
        for r in [rug("Ramen Friday", "RAMEN", 1000.0), rug("Toly", "", 1500.0)] {
            for (map, k) in [(&mut m.nm_n, &r.k_nm), (&mut m.sy_n, &r.k_sy)] {
                if !k.is_empty() {
                    *map.entry(k.clone()).or_default() += 1;
                }
            }
            m.events.push_back(r);
        }
        assert!(m.check("ramen friday!", "X", 1001, 600).is_some()); // name, folded
        assert!(m.check("other", "rаmen", 1001, 600).is_some()); // symbol, Cyrillic а
        assert!(m.check("RAMEN", "x", 1001, 600).is_none()); // name vs symbol: no cross match (as the backtest)
        assert!(m.check("ramen friday", "", 1000, 600).is_none()); // not visible yet (vis < td)
        assert!(m.check("ramen friday", "", 1600, 600).is_some()); // td - vis = 600: still inside
        assert!(m.check("ramen friday", "", 1601, 600).is_none()); // older than the window
        assert!(m.check("ramen friday", "", 1001, 0).is_none()); // off
        assert!(m.check("", "", 1501, 600).is_none()); // empty keys never match (Toly's empty symbol)
        assert_eq!(m.blocked_now(1550, 600), (2, 3));
    }
}
