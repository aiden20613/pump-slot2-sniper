//! LIVE_MODEL=whale: the whale-ride rule 'dev N1 M60' of research/whale/analyze.py (signals('dev4', 1, 60)), as the
//! backtest defines it on the engine's launch table (every engine decision = one launch of the universe T):
//!
//!   key   = dev4 = the launch's dev_sol (the engine's creator buys in slots 0-1, d.feats[dev_sol]) rounded to 4
//!           decimals (numpy round: rint(x * 1e4)); a key of 0 / NaN never matches and is never indexed
//!   WHALE = on an indexed launch j: a buy with SOL >= WHALE_MIN_SOL (15) by a wallet != j's creator (CreateEvent
//!           creator), in a slot > j's decision slot (trig_slot), with event time - j's t0 in [0, WHALE_WINDOW_S (180)];
//!           w_ets[j] = the first such buy's event time
//!   BUY i iff >= WHALE_MIN_COPIES (1) earlier launches j with the same key and t0[j] >= t0[i] - WHALE_MEMORY_MIN*60,
//!           and any of them has w_ets[j] <= t0[i]
//!
//! Memory is bounded: launches older than the memory window + the whale window + 2 min (by decision t0) are pruned,
//! creates are dropped at their decision or after 10 min.
//!
//! For WHALE_LINK (links.rs, research/walletlink/pit c2) a decision also returns the launch's PARTICIPANTS (the creator +
//! every buyer in slots <= create slot + 1, as pit_bt.py's parts) and ALL triggering whales (the whale of every earlier
//! same-key launch in the window with w_ets <= t0, pit_bt.py's trig[i]). Whales are tracked on every decided launch (also
//! 0-key ones: the link sidecar learns whale wallets from them, research whales.py does); the rule only reads keyed ones.

//!
//! TRUSTED WHALE (WHALE_MIN_PRIOR_BUYS = K, research/whaleexit/trusted.py 'whale has >= K whale buys'): a rule signal buys
//! only if at least one triggering whale wallet (Hit.trig) has >= K whale buys in the history with event time <= this
//! launch's t0 (the triggering buy itself counts). The history = every whale event of on_trade_any (any decided launch,
//! keyed or not; a replacing earlier whale is one more event, as the replay's "whale" lines), deduped on (mint, user,
//! ets), persisted append-only (WhaleHist, data dir whale_events.jsonl) because the startup catch-up is only ~68 min.
//! K = 1 (default) = the plain rule (no check at all).

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;

use crate::events::Key;

/// Events newer than (newest ets - SETTLE_S) stay itemized (a query at t0 counts only those with ets <= t0); older ones
/// are folded into per-wallet counts. Decisions query t0 within seconds of the newest event, so 30 min is ample.
const SETTLE_S: i64 = 1800;
/// (mint, user, ets) keys kept for dedupe this long behind the newest event (the startup catch-up re-reads ~68 min);
/// events older than that are refused (they could not be deduped).
const DEDUPE_S: i64 = 6 * 3600;

/// Load summary of a whale-event file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HistLoad {
    pub lines: u64,
    pub events: u64,
    pub dupes: u64,
    pub bad: u64,
    pub wallets: usize,
    pub newest_ets: i64,
}

/// The persistent whale-buy history: per-wallet counts (bounded: one u32 per whale wallet ever seen) + the recent events.
#[derive(Default)]
pub struct WhaleHist {
    settled: FxHashMap<Key, u32>,
    settled_to: i64,
    recent: Vec<(i64, Key)>,
    seen: FxHashSet<(Key, Key, i64)>,
    pub max_ets: i64,
    pub events: u64,
    pub dupes: u64,
    pub too_old: u64,
    file: Option<std::fs::File>,
    pub write_errors: u64,
}

impl WhaleHist {
    /// Loads FILE (missing = empty; unparsable lines skipped, e.g. a torn last line), dedupes, and appends new events to
    /// it from now on.
    pub fn open(path: &Path) -> anyhow::Result<(WhaleHist, HistLoad)> {
        let (mut h, st) = Self::load(path)?;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).read(true).open(path)?;
        // a torn last line (crash mid-write): start the next event on a new line
        let len = f.metadata()?.len();
        if len > 0 {
            use std::io::{Read, Seek, SeekFrom};
            let mut b = [0u8; 1];
            f.seek(SeekFrom::Start(len - 1))?;
            f.read_exact(&mut b)?;
            if b[0] != b'\n' {
                f.write_all(b"\n")?;
            }
        }
        h.file = Some(f);
        Ok((h, st))
    }

    /// Loads FILE read-only (whale-replay's seed history; missing = empty).
    pub fn load(path: &Path) -> anyhow::Result<(WhaleHist, HistLoad)> {
        let mut h = WhaleHist::default();
        let mut st = HistLoad::default();
        let s = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(anyhow::anyhow!("{}: {e}", path.display())),
        };
        let mut v: Vec<(i64, Key, Key, u64)> = Vec::new();
        for l in s.lines() {
            if l.trim().is_empty() {
                continue;
            }
            st.lines += 1;
            match parse_event(l) {
                Some(x) => v.push(x),
                None => st.bad += 1,
            }
        }
        v.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (ets, mint, user, sol) in v {
            if h.add(&mint, &user, ets, sol) {
                st.events += 1;
            } else {
                st.dupes += 1;
            }
        }
        st.wallets = h.wallets();
        st.newest_ets = h.max_ets;
        Ok((h, st))
    }

    /// Wallets with at least one whale buy.
    pub fn wallets(&self) -> usize {
        let mut n = self.settled.len();
        let mut extra: Vec<&Key> = self.recent.iter().map(|x| &x.1).filter(|u| !self.settled.contains_key(*u)).collect();
        extra.sort();
        extra.dedup();
        n += extra.len();
        n
    }

    /// A whale event: false = a duplicate (mint, user, ets) or older than the dedupe window. New events are appended to
    /// the file (when opened with `open`).
    pub fn add(&mut self, mint: &Key, user: &Key, ets: i64, sol: u64) -> bool {
        if self.events > 0 && ets < self.max_ets - DEDUPE_S {
            self.too_old += 1;
            return false;
        }
        if !self.seen.insert((*mint, *user, ets)) {
            self.dupes += 1;
            return false;
        }
        self.events += 1;
        if ets <= self.settled_to {
            *self.settled.entry(*user).or_default() += 1;
        } else {
            self.recent.push((ets, *user));
        }
        if let Some(f) = self.file.as_mut() {
            let l = format!("{{\"ets\":{ets},\"mint\":\"{}\",\"user\":\"{}\",\"sol\":{}}}\n", crate::events::b58(mint),
                            crate::events::b58(user), sol as f64 / 1e9);
            if f.write_all(l.as_bytes()).is_err() {
                self.write_errors += 1;
            }
        }
        if ets > self.max_ets {
            self.max_ets = ets;
            if self.max_ets - SETTLE_S > self.settled_to + 600 {
                self.settle(self.max_ets - SETTLE_S);
            }
        }
        true
    }

    fn settle(&mut self, to: i64) {
        self.settled_to = to;
        let mut keep = Vec::with_capacity(self.recent.len());
        for (e, u) in self.recent.drain(..) {
            if e <= to {
                *self.settled.entry(u).or_default() += 1;
            } else {
                keep.push((e, u));
            }
        }
        self.recent = keep;
        let cut = self.max_ets - DEDUPE_S;
        self.seen.retain(|x| x.2 >= cut);
    }

    /// The wallet's whale buys with event time <= t0 (exact for t0 >= the settled point, i.e. any t0 within 30 min of
    /// the newest event; older t0 also count the settled events after it).
    pub fn count(&self, user: &Key, t0: i64) -> u32 {
        self.settled.get(user).copied().unwrap_or(0) + self.recent.iter().filter(|x| x.1 == *user && x.0 <= t0).count() as u32
    }
}

/// One whale_events.jsonl line: {"ets", "mint", "user", "sol"} (extra fields, e.g. a replay's "type": "whale", ignored).
fn parse_event(l: &str) -> Option<(i64, Key, Key, u64)> {
    let v: serde_json::Value = serde_json::from_str(l).ok()?;
    if v.get("type").is_some_and(|t| t != "whale") {
        return None;
    }
    let ets = v["ets"].as_i64()?;
    let mint = crate::events::from_b58(v["mint"].as_str()?)?;
    let user = crate::events::from_b58(v["user"].as_str()?)?;
    let sol = (v["sol"].as_f64().unwrap_or(0.0) * 1e9).round() as u64;
    Some((ets, mint, user, sol))
}

/// The trusted-whale check of one rule signal: the best triggering whale and its whale-buy count at t0.
#[derive(Clone, Debug, PartialEq)]
pub struct Trust {
    pub ok: bool,
    pub k: u32,
    pub user: Key,
    pub count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Whale {
    pub ets: i64,
    pub slot: u64,
    pub sol: u64,
    pub user: Key,
}

#[derive(Clone, Debug)]
struct L {
    t0: i64,
    trig_slot: u64,
    creator: Key,
    key: i64,
    whale: Option<Whale>,
}

/// A create waiting for its decision: creator, create time / slot and the buyers seen so far in slots <= slot + 1.
#[derive(Clone, Debug)]
struct Pending {
    creator: Key,
    ts: i64,
    slot: u64,
    early: Vec<Key>,
}

/// Why a decision buys: the earlier launch whose whale triggered it.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub by: Key,
    pub by_t0: i64,
    pub whale: Whale,
    /// earlier same-key launches in the window (the N count)
    pub prev: usize,
    /// every triggering whale wallet (the whale of each earlier same-key launch in the window with w_ets <= t0), deduped
    pub trig: Vec<Key>,
}

/// One decision of the rule: the key, the hit (rule-a buy signal) and the launch's participants (creator first if known,
/// then the slot 0-1 buyers in arrival order, deduped).
#[derive(Clone, Debug, Default)]
pub struct Dec {
    pub key: Option<i64>,
    /// the signal to trade: the rule's hit, minus untrusted ones when WHALE_MIN_PRIOR_BUYS > 1
    pub hit: Option<Hit>,
    pub parts: Vec<Key>,
    /// the plain rule's hit (= hit when K = 1)
    pub rule_hit: Option<Hit>,
    /// the trusted-whale check of a rule hit (also computed, ok = true, when K = 1: for the log)
    pub trust: Option<Trust>,
}

#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub min_sol: f64,
    pub window_s: i64,
    pub memory_s: i64,
    pub min_copies: usize,
    /// WHALE_MIN_PRIOR_BUYS: a triggering whale needs >= this many whale buys (ets <= t0, its trigger buy included);
    /// 1 = the plain rule
    pub min_prior_buys: u32,
}

impl Default for Rule {
    fn default() -> Self {
        Rule { min_sol: 15.0, window_s: 180, memory_s: 3600, min_copies: 1, min_prior_buys: 1 }
    }
}

/// dev4 as an integer (rint(dev_sol * 1e4), numpy's round(x, 4) before its division); None = never matches.
pub fn dev4(dev_sol: f64) -> Option<i64> {
    if !dev_sol.is_finite() {
        return None;
    }
    let k = (dev_sol * 1e4).round_ties_even();
    if k == 0.0 { None } else { Some(k as i64) }
}

#[derive(Default)]
pub struct WhaleMem {
    pub rule: Rule,
    creators: FxHashMap<Key, Pending>,
    creates_q: VecDeque<(i64, Key)>,
    launches: FxHashMap<Key, L>,
    by_key: FxHashMap<i64, VecDeque<Key>>,
    order: VecDeque<(i64, Key)>,
    pub decided: u64,
    pub whales: u64,
    /// first whales on any decided launch (incl. 0-key launches the rule never reads)
    pub whales_all: u64,
    pub hits: u64,
    /// rule hits that passed the trusted-whale check (= hits when K = 1)
    pub trusted_hits: u64,
    pub last_t0: i64,
    /// every whale event on any decided launch (the trusted-whale history; persisted when opened from a file)
    pub hist: WhaleHist,
}

impl WhaleMem {
    pub fn new(rule: Rule) -> Self {
        WhaleMem { rule, ..Default::default() }
    }

    /// Launches indexed now / creates waiting for their decision.
    pub fn sizes(&self) -> (usize, usize) {
        (self.launches.len(), self.creators.len())
    }

    /// A CreateEvent (its creator for the non-creator whale check).
    #[allow(dead_code)] // tests / tools
    pub fn on_create(&mut self, mint: &Key, creator: &Key, ts: i64) {
        self.on_create_at(mint, creator, ts, u64::MAX);
    }

    /// A CreateEvent with its slot (the slot 0-1 buyers are collected from then on).
    pub fn on_create_at(&mut self, mint: &Key, creator: &Key, ts: i64, slot: u64) {
        if !self.creators.contains_key(mint) {
            self.creators.insert(*mint, Pending { creator: *creator, ts, slot, early: Vec::new() });
            self.creates_q.push_back((ts, *mint));
        }
        while self.creates_q.front().is_some_and(|x| x.0 < ts - 600) {
            let (_, m) = self.creates_q.pop_front().unwrap();
            if self.creators.get(&m).is_some_and(|p| p.ts < ts - 600) {
                self.creators.remove(&m);
            }
        }
    }

    /// A trade seen BEFORE the engine reads its line: a buy in slot <= create slot + 1 of a waiting create is a
    /// participant (pit_bt.py parts: S0 rows with isb == 1).
    pub fn on_early_trade(&mut self, mint: &Key, slot: u64, is_buy: bool, user: &Key) {
        if !is_buy {
            return;
        }
        if let Some(p) = self.creators.get_mut(mint) {
            if slot <= p.slot.saturating_add(1) && !p.early.contains(user) {
                p.early.push(*user);
            }
        }
    }

    /// The engine's decision on a launch: the rule (before this launch is indexed), then the launch joins the index.
    pub fn decide(&mut self, mint: &Key, t0: i64, trig_slot: u64, dev_sol: f64) -> (Option<i64>, Option<Hit>) {
        let d = self.decide_full(mint, t0, trig_slot, dev_sol);
        (d.key, d.hit)
    }

    /// decide() + the participants and every triggering whale (WHALE_LINK). The rule's result is unchanged.
    pub fn decide_full(&mut self, mint: &Key, t0: i64, trig_slot: u64, dev_sol: f64) -> Dec {
        self.decided += 1;
        self.last_t0 = self.last_t0.max(t0);
        self.prune(t0);
        let pend = self.creators.remove(mint);
        let creator = pend.as_ref().map(|x| x.creator).unwrap_or([0u8; 32]);
        let mut parts = Vec::new();
        if let Some(p) = &pend {
            parts.push(p.creator);
            for u in &p.early {
                if !parts.contains(u) {
                    parts.push(*u);
                }
            }
        }
        let key = dev4(dev_sol);
        let mut hit = None;
        if let Some(k) = key {
            if let Some(q) = self.by_key.get(&k) {
                let from = t0 - self.rule.memory_s;
                let prev: Vec<&Key> = q.iter().filter(|m| self.launches.get(*m).is_some_and(|l| l.t0 >= from)).collect();
                if prev.len() >= self.rule.min_copies {
                    let mut trig: Vec<Key> = Vec::new();
                    for m in &prev {
                        let l = &self.launches[*m];
                        if let Some(w) = l.whale.filter(|w| w.ets <= t0) {
                            if hit.is_none() {
                                hit = Some(Hit { by: **m, by_t0: l.t0, whale: w, prev: prev.len(), trig: Vec::new() });
                            }
                            if !trig.contains(&w.user) {
                                trig.push(w.user);
                            }
                        }
                    }
                    if let Some(h) = hit.as_mut() {
                        h.trig = trig;
                    }
                }
            }
        }
        if hit.is_some() {
            self.hits += 1;
        }
        // the trusted-whale check: the triggering whale with the most whale buys at t0 (first in trig order on ties)
        let rule_hit = hit.clone();
        let mut trust = None;
        if let Some(h) = &hit {
            let k = self.rule.min_prior_buys.max(1);
            let mut best: Option<(Key, u32)> = None;
            for u in &h.trig {
                let c = self.hist.count(u, t0);
                if best.map_or(true, |b| c > b.1) {
                    best = Some((*u, c));
                }
            }
            let (user, count) = best.unwrap_or((h.whale.user, 0));
            let ok = k <= 1 || count >= k;
            trust = Some(Trust { ok, k, user, count });
            if ok {
                self.trusted_hits += 1;
            } else {
                hit = None;
            }
        }
        if !self.launches.contains_key(mint) {
            // every decided launch is indexed (its whale is tracked); only keyed ones join the rule's same-key lists
            self.launches.insert(*mint, L { t0, trig_slot, creator, key: key.unwrap_or(0), whale: None });
            if let Some(k) = key {
                self.by_key.entry(k).or_default().push_back(*mint);
            }
            self.order.push_back((t0, *mint));
        }
        Dec { key, hit, parts, rule_hit, trust }
    }

    /// A trade (any copy: the first whale by event time wins). Some(mint's whale) when it is a NEW first whale on a KEYED
    /// launch (the rule's whales; on_trade_any also reports 0-key launches).
    pub fn on_trade(&mut self, mint: &Key, slot: u64, ets: i64, is_buy: bool, sol: u64, user: &Key) -> Option<Whale> {
        self.on_trade_any(mint, slot, ets, is_buy, sol, user).filter(|x| x.1).map(|x| x.0)
    }

    /// on_trade on any decided launch: Some((whale, keyed)) for a NEW first whale.
    pub fn on_trade_any(&mut self, mint: &Key, slot: u64, ets: i64, is_buy: bool, sol: u64, user: &Key) -> Option<(Whale, bool)> {
        if !is_buy || (sol as f64 / 1e9) < self.rule.min_sol {
            return None;
        }
        let l = self.launches.get_mut(mint)?;
        let dt = ets - l.t0;
        if slot <= l.trig_slot || *user == l.creator || dt < 0 || dt > self.rule.window_s {
            return None;
        }
        let w = Whale { ets, slot, sol, user: *user };
        let keyed = l.key != 0;
        match l.whale {
            Some(o) if (o.slot, o.ets) <= (slot, ets) => None,
            _ => {
                self.hist.add(mint, user, ets, sol);
                if l.whale.is_none() {
                    self.whales_all += 1;
                    if keyed {
                        self.whales += 1;
                    }
                }
                l.whale = Some(w);
                Some((w, keyed))
            }
        }
    }

    fn prune(&mut self, now_t0: i64) {
        let keep_from = now_t0 - self.rule.memory_s - self.rule.window_s - 120;
        while self.order.front().is_some_and(|x| x.0 < keep_from) {
            let (_, m) = self.order.pop_front().unwrap();
            if let Some(l) = self.launches.remove(&m) {
                if l.key == 0 {
                    continue;
                }
                if let Some(q) = self.by_key.get_mut(&l.key) {
                    q.retain(|x| *x != m);
                    if q.is_empty() {
                        self.by_key.remove(&l.key);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn k(n: u8) -> Key {
        [n; 32]
    }
    const CR: Key = [200u8; 32];
    const W: Key = [201u8; 32];
    const SOL15: u64 = 15_000_000_000;

    fn mem() -> WhaleMem {
        WhaleMem::new(Rule::default())
    }
    /// launch n: create + decision at t0, decision slot = 100 * n + 2
    fn launch(m: &mut WhaleMem, n: u8, t0: i64, dev: f64) -> Option<Hit> {
        m.on_create(&k(n), &CR, t0);
        m.decide(&k(n), t0, 100 * n as u64 + 2, dev).1
    }

    #[test]
    fn key_rounding() {
        assert_eq!(dev4(0.7), Some(7000));
        assert_eq!(dev4(1.975309), Some(19753));
        assert_eq!(dev4(1.97535), dev4(1.9754)); // rounds to 4 decimals
        assert_ne!(dev4(1.97525), dev4(1.9754));
        assert_eq!(dev4(0.00012345), Some(1));
        // numpy round half to even on the scaled value: 0.00005 * 1e4 = 0.5 -> 0, 0.00015 -> 2 (0.00015*1e4 = 1.4999999999999998 -> 1)
        assert_eq!(dev4(0.00005), None);
        assert_eq!(dev4((0.00015f64 * 1e4).round_ties_even() / 1e4), Some(1));
        assert_eq!(dev4(0.0), None);
        assert_eq!(dev4(0.00004), None); // rounds to 0: excluded
        assert_eq!(dev4(f64::NAN), None);
    }

    #[test]
    fn zero_key_never_matches_or_indexes() {
        let mut m = mem();
        assert!(launch(&mut m, 1, 1000, 0.0).is_none());
        assert!(m.on_trade(&k(1), 200, 1010, true, 20 * SOL15, &W).is_none(), "0-key launches are not the rule's whales");
        assert!(launch(&mut m, 2, 1100, 0.0).is_none());
        assert!(m.by_key.is_empty(), "0-key launches never join a same-key list");
        assert_eq!(m.whales, 0);
        // ... but their whales are tracked for the link sidecar
        assert_eq!(m.on_trade_any(&k(2), 300, 1110, true, SOL15, &W).map(|x| x.1), Some(false));
        assert_eq!(m.whales_all, 2, "both 0-key launches got a tracked whale");
    }

    #[test]
    fn whale_definition_boundaries() {
        let mut m = mem();
        launch(&mut m, 1, 1000, 1.0); // decision slot 102
        assert!(m.on_trade(&k(1), 102, 1001, true, SOL15, &W).is_none(), "slot == decision slot");
        assert!(m.on_trade(&k(1), 103, 1001, true, SOL15 - 1, &W).is_none(), "< 15 SOL");
        assert!(m.on_trade(&k(1), 103, 1001, false, 2 * SOL15, &W).is_none(), "a sell");
        assert!(m.on_trade(&k(1), 103, 1001, true, SOL15, &CR).is_none(), "the creator");
        assert!(m.on_trade(&k(1), 500, 1181, true, SOL15, &W).is_none(), "181 s after create");
        assert!(m.on_trade(&k(1), 103, 999, true, SOL15, &W).is_none(), "before create");
        assert!(m.on_trade(&k(9), 103, 1001, true, SOL15, &W).is_none(), "not a decided launch");
        assert_eq!(m.on_trade(&k(1), 400, 1180, true, SOL15, &W).map(|w| w.ets), Some(1180), "180 s, exactly 15 SOL");
        assert_eq!(m.on_trade(&k(1), 103, 1000, true, SOL15, &W).map(|w| w.ets), Some(1000), "an earlier whale replaces it");
        assert!(m.on_trade(&k(1), 300, 1100, true, SOL15, &W).is_none(), "a later whale doesn't");
        assert_eq!(m.whales, 1);
    }

    #[test]
    fn same_key_window_and_strict_time_order() {
        let mut m = mem();
        launch(&mut m, 1, 1000, 1.23456); // key 12346
        m.on_trade(&k(1), 150, 1030, true, 2 * SOL15, &W);
        // other key: no
        assert!(launch(&mut m, 2, 1100, 1.2344).is_none());
        // same key, whale at 1030 <= t0 1100: buy
        let h = launch(&mut m, 3, 1100, 1.23458).unwrap();
        assert_eq!((h.by, h.by_t0, h.whale.ets), (k(1), 1000, 1030));
        // whale time must be <= this launch's t0: a launch created at 1029 doesn't see the 1030 whale
        let mut m2 = mem();
        launch(&mut m2, 1, 1000, 2.0);
        m2.on_trade(&k(1), 150, 1030, true, SOL15, &W);
        assert!(launch(&mut m2, 2, 1029, 2.0).is_none());
        assert!(launch(&mut m2, 3, 1030, 2.0).is_some(), "w_ets == t0 counts (<=)");
        // 60-min window on the earlier launch's t0: t0[j] >= t0[i] - 3600
        let mut m3 = mem();
        launch(&mut m3, 1, 1000, 3.0);
        m3.on_trade(&k(1), 150, 1010, true, SOL15, &W);
        assert!(launch(&mut m3, 2, 4600, 3.0).is_some(), "exactly 3600 s later");
        let mut m4 = mem();
        launch(&mut m4, 1, 1000, 3.0);
        m4.on_trade(&k(1), 150, 1010, true, SOL15, &W);
        assert!(launch(&mut m4, 2, 4601, 3.0).is_none(), "3601 s later");
    }

    #[test]
    fn min_copies_and_pruning() {
        let mut m = WhaleMem::new(Rule { min_copies: 2, ..Rule::default() });
        launch(&mut m, 1, 1000, 5.0);
        m.on_trade(&k(1), 150, 1010, true, SOL15, &W);
        assert!(launch(&mut m, 2, 1100, 5.0).is_none(), "1 earlier copy < N=2");
        assert!(launch(&mut m, 3, 1200, 5.0).is_some(), "2 earlier copies, one with a whale");
        // memory bounded: far later decisions prune the old launches
        launch(&mut m, 4, 1200 + 3600 + 180 + 120 + 1, 7.0);
        assert_eq!(m.sizes().0, 1);
        assert!(m.by_key.get(&50000).is_none());
    }

    #[test]
    fn participants_and_all_trigger_whales() {
        let mut m = mem();
        let (w2, b1, b2, b3) = ([202u8; 32], [203u8; 32], [204u8; 32], [205u8; 32]);
        // two earlier same-key launches, both with whales (W at 1010, w2 at 1060), a third whale after t0 (ignored)
        for (n, t0) in [(1u8, 1000i64), (2, 1050), (3, 1080)] {
            m.on_create_at(&k(n), &CR, t0, 100 * n as u64);
            m.decide_full(&k(n), t0, 100 * n as u64 + 2, 4.2);
        }
        m.on_trade(&k(1), 150, 1010, true, SOL15, &W);
        m.on_trade(&k(2), 250, 1060, true, SOL15, &w2);
        m.on_trade(&k(3), 350, 1200, true, SOL15, &b3);
        // launch 4 created at 1100 in slot 400: buys in slots 400 / 401 count, 402 doesn't, sells never, dupes once
        m.on_create_at(&k(4), &CR, 1100, 400);
        m.on_early_trade(&k(4), 400, true, &b1);
        m.on_early_trade(&k(4), 401, true, &b2);
        m.on_early_trade(&k(4), 401, true, &b1);
        m.on_early_trade(&k(4), 402, true, &b3);
        m.on_early_trade(&k(4), 401, false, &b3);
        m.on_early_trade(&k(9), 401, true, &b3); // no create: ignored
        let d = m.decide_full(&k(4), 1100, 402, 4.2);
        assert_eq!(d.parts, vec![CR, b1, b2]);
        let h = d.hit.unwrap();
        assert_eq!(h.by, k(1), "the rule's hit is unchanged (first earlier whale launch)");
        assert_eq!(h.trig, vec![W, w2], "every whale with w_ets <= t0");
        // a decision without a seen create: no participants (creator unknown)
        let d = m.decide_full(&k(5), 1101, 502, 4.2);
        assert!(d.parts.is_empty() && d.hit.is_some());
    }

    // ---- trusted whale (WHALE_MIN_PRIOR_BUYS) + the persistent history

    fn mem_k(k: u32) -> WhaleMem {
        WhaleMem::new(Rule { min_prior_buys: k, ..Rule::default() })
    }
    /// launch n (key from dev) decided at t0; optionally a whale `w` at ets on it
    fn wl(m: &mut WhaleMem, n: u8, t0: i64, dev: f64, w: Option<(Key, i64)>) -> Dec {
        m.on_create(&k(n), &CR, t0);
        let d = m.decide_full(&k(n), t0, 100 * n as u64 + 2, dev);
        if let Some((u, e)) = w {
            m.on_trade_any(&k(n), 100 * n as u64 + 3, e, true, SOL15, &u);
        }
        d
    }

    #[test]
    fn trusted_count_includes_trigger_buy_and_ets_le_t0() {
        // W's whale buys: 2 on 0-key launches (they count: history = whale events on ANY launch), the 3rd is the trigger
        let mut m = mem_k(3);
        wl(&mut m, 1, 1000, 0.0, Some((W, 1010)));
        wl(&mut m, 2, 1100, 0.0, Some((W, 1110)));
        wl(&mut m, 3, 1200, 6.0, Some((W, 1210))); // the trigger launch (key 60000)
        assert_eq!(m.hist.count(&W, 1210), 3);
        assert_eq!(m.hist.count(&W, 1209), 2, "ets <= t0 only");
        let d = wl(&mut m, 4, 1300, 6.0, None);
        let t = d.trust.clone().unwrap();
        assert_eq!((t.ok, t.k, t.user, t.count), (true, 3, W, 3), "the trigger buy itself is the 3rd");
        assert!(d.hit.is_some() && d.rule_hit.is_some());
        // only 2 buys (no second 0-key whale): rule signal, not trusted -> no buy, still logged
        let mut m = mem_k(3);
        wl(&mut m, 1, 1000, 0.0, Some((W, 1010)));
        wl(&mut m, 3, 1200, 6.0, Some((W, 1210)));
        let d = wl(&mut m, 4, 1300, 6.0, None);
        assert!(d.hit.is_none() && d.rule_hit.is_some());
        assert_eq!(d.trust.unwrap().count, 2);
        assert_eq!((m.hits, m.trusted_hits), (1, 0));
    }

    #[test]
    fn trusted_whale_buy_after_t0_does_not_count() {
        // W's 3rd whale buy (on another launch) has ets 1301 > t0 1300 of the signal launch: not trusted at 1300
        let mut m = mem_k(3);
        wl(&mut m, 1, 1000, 0.0, Some((W, 1010)));
        wl(&mut m, 3, 1200, 6.0, Some((W, 1210)));
        wl(&mut m, 5, 1250, 0.0, None);
        m.on_trade_any(&k(5), 600, 1301, true, SOL15, &W);
        let d = wl(&mut m, 4, 1300, 6.0, None);
        assert_eq!(d.trust.as_ref().unwrap().count, 2);
        assert!(d.hit.is_none());
        let d = wl(&mut m, 6, 1301, 6.0, None);
        assert_eq!(d.trust.unwrap().count, 3, "== t0 counts");
        assert!(d.hit.is_some());
    }

    #[test]
    fn trusted_any_trigger_whale_suffices() {
        let w2: Key = [202u8; 32];
        let mut m = mem_k(2);
        wl(&mut m, 1, 1000, 0.0, Some((w2, 1005)));
        wl(&mut m, 2, 1010, 7.0, Some((W, 1020))); // W: 1 buy
        wl(&mut m, 3, 1030, 7.0, Some((w2, 1040))); // w2: 2 buys
        let d = wl(&mut m, 4, 1100, 7.0, None);
        assert_eq!(d.hit.as_ref().unwrap().trig, vec![W, w2]);
        let t = d.trust.unwrap();
        assert_eq!((t.ok, t.user, t.count), (true, w2, 2));
    }

    #[test]
    fn k1_is_the_old_rule() {
        // same random stream through K=1 and the old decide(): identical hits; K=1 never blocks (even a 0 count)
        let mut a = mem_k(1);
        let mut b = mem();
        let mut x: u64 = 12345;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for n in 0..250u8 {
            let t0 = 1000 + n as i64 * 20;
            let dev = [1.0, 2.0, 0.0][(r() % 3) as usize];
            for m in [&mut a, &mut b] {
                m.on_create(&k(n), &CR, t0);
            }
            let da = a.decide_full(&k(n), t0, 100 * n as u64 + 2, dev);
            let db = b.decide(&k(n), t0, 100 * n as u64 + 2, dev);
            assert_eq!(da.hit, db.1);
            assert_eq!(da.hit, da.rule_hit);
            assert!(da.trust.as_ref().is_none_or_ok());
            if r() % 4 == 0 {
                let (u, e) = ([(r() % 5) as u8 + 210; 32], t0 + (r() % 30) as i64);
                a.on_trade_any(&k(n), 100 * n as u64 + 3, e, true, SOL15, &u);
                b.on_trade_any(&k(n), 100 * n as u64 + 3, e, true, SOL15, &u);
            }
        }
        assert_eq!(a.hits, b.hits);
        assert_eq!(a.trusted_hits, a.hits);
        assert!(a.hits > 10);
        // an empty history with K=1: still buys
        let mut m = mem_k(1);
        wl(&mut m, 1, 1000, 6.0, None);
        m.launches.get_mut(&k(1)).unwrap().whale = Some(Whale { ets: 1010, slot: 200, sol: SOL15, user: W }); // not in hist
        let d = wl(&mut m, 2, 1100, 6.0, None);
        assert_eq!(d.trust.as_ref().map(|t| (t.ok, t.count)), Some((true, 0)));
        assert!(d.hit.is_some());
    }

    trait OkOrNone {
        fn is_none_or_ok(&self) -> bool;
    }
    impl OkOrNone for Option<&Trust> {
        fn is_none_or_ok(&self) -> bool {
            self.map_or(true, |t| t.ok)
        }
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("whale-hist-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&d);
        d
    }
    fn line(ets: i64, mint: Key, user: Key) -> String {
        format!("{{\"ets\":{ets},\"mint\":\"{}\",\"user\":\"{}\",\"sol\":15.5}}\n", crate::events::b58(&mint), crate::events::b58(&user))
    }

    #[test]
    fn history_load_dedupes_and_persists() {
        let f = tmp("persist");
        let w2: Key = [202u8; 32];
        // replay-style rows (extra fields), a duplicate, a dec row (ignored), a torn last line, out of order
        let mut s = String::new();
        s += &line(2000, k(2), W);
        s += &line(1000, k(1), W);
        s += &line(1000, k(1), W); // dupe
        s += "{\"type\":\"dec\",\"mint\":\"x\",\"t0\":5}\n";
        s += &format!("{{\"type\":\"whale\",\"keyed\":true,\"slot\":9,\"ets\":1500,\"mint\":\"{}\",\"user\":\"{}\",\"sol\":20.0}}\n",
                      crate::events::b58(&k(3)), crate::events::b58(&w2));
        s += "{\"ets\":3000,\"mint\":\"tor";
        std::fs::write(&f, &s).unwrap();
        let (mut h, st) = WhaleHist::open(&f).unwrap();
        assert_eq!(st, HistLoad { lines: 6, events: 3, dupes: 1, bad: 2, wallets: 2, newest_ets: 2000 });
        assert_eq!((h.count(&W, 1999), h.count(&W, 2000), h.count(&w2, 2000)), (1, 2, 1));
        // a re-seen event (startup catch-up) is not appended again; a new one is, on its own line after the torn one
        assert!(!h.add(&k(2), &W, 2000, SOL15));
        assert!(h.add(&k(4), &W, 2100, SOL15));
        drop(h);
        let (h, st) = WhaleHist::load(&f).unwrap();
        assert_eq!((st.events, st.dupes, st.bad), (4, 1, 2));
        assert_eq!(h.count(&W, 9999), 3);
        // through WhaleMem: whales on decided launches are appended as seen; duplicates (relay copies) once
        let f2 = tmp("mem");
        let mut m = mem_k(3);
        m.hist = WhaleHist::open(&f2).unwrap().0;
        wl(&mut m, 1, 1000, 0.0, Some((W, 1010)));
        m.on_trade_any(&k(1), 103, 1010, true, SOL15, &W);
        drop(m);
        let t = std::fs::read_to_string(&f2).unwrap();
        assert_eq!(t.lines().count(), 1);
        assert!(t.contains("\"ets\":1010") && t.contains(&crate::events::b58(&W)));
        let _ = (std::fs::remove_file(&f), std::fs::remove_file(&f2));
    }

    #[test]
    fn history_bounded_and_exact_after_settling() {
        let mut h = WhaleHist::default();
        // 10 days of one event per 10 min for 3 wallets: itemized events stay within the settle window
        for i in 0..1440i64 {
            let u = [(i % 3) as u8 + 1; 32];
            let mut mint = [0u8; 32];
            mint[..8].copy_from_slice(&i.to_le_bytes());
            assert!(h.add(&mint, &u, 1_000_000 + i * 600, SOL15));
        }
        assert!(h.recent.len() <= ((SETTLE_S + 600) / 600 + 1) as usize, "recent {}", h.recent.len());
        assert!(h.seen.len() <= (DEDUPE_S / 600 + 2) as usize, "seen {}", h.seen.len());
        assert_eq!(h.count(&[1u8; 32], i64::MAX), 480);
        // exact at the newest t0 and a few seconds before it
        let last = 1_000_000 + 1439 * 600; // wallet (1439 % 3) + 1 = 3
        assert_eq!(h.count(&[3u8; 32], last), 480);
        assert_eq!(h.count(&[3u8; 32], last - 1), 479);
        // too old to dedupe: refused
        assert!(!h.add(&[9u8; 32], &[1u8; 32], last - DEDUPE_S - 1, SOL15));
        assert_eq!(h.too_old, 1);
    }
}
