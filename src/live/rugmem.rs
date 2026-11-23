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

#[derive(Default)]
pub struct RugMem {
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
        if !c.in_scope || self.launches.contains_key(&c.mint) {
            return;
        }
        self.clock = self.clock.max(c.ts);
        self.launches_total += 1;
        self.launches.insert(c.mint, Launch {
            t0: c.ts, c_slot: c.slot, name: c.name.clone(), symbol: c.symbol.clone(), k_nm: fold(&c.name), k_sy: fold(&c.symbol), seen: FxHashSet::default(),
            open: Vec::new(), done_rel: None, prev_end: INITIAL_VTR as i64,
            entry: (INITIAL_VSR as f64, INITIAL_VTR as f64, DEFAULT_FEE), e_price: None, hole: false, resolved: false,
        });
        self.by_age.push_back((c.ts, c.mint));
    }

    pub fn on_trade(&mut self, t: &TradeEv) {
        self.clock = self.clock.max(t.ts);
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
        while self.by_age.front().is_some_and(|x| x.0 + KEEP_LAUNCH_S < self.clock) {
            let (_, m) = self.by_age.pop_front().unwrap();
            self.launches.remove(&m);
        }
        let keep = window_s.max(600) as f64 + 60.0;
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

    fn close_upto(&mut self, mint: &Key, lim: u64) {
        let Some(l) = self.launches.get_mut(mint) else { return };
        while !l.resolved && l.open.first().is_some_and(|s| l.c_slot + s.0 as u64 <= lim) {
            let (rel, v) = l.open.remove(0);
            if let Some(x) = close_slot(l, rel, &v, mint) {
                if self.record_exits {
                    self.exits.push(x.0);
                }
                if let Some(r) = x.1 {
                    self.rugs_total += 1;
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
