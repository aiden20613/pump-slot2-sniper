//! The rug-factory model (RUG_MODEL, research/rugmodel variant 'full', learner/rug_daily.py): P(rug) of an F1 pick
//! from F1's 97 inputs + s / margin + 34 name-burst/creator + 25 factory-wallet inputs, computed causally at the
//! decision (td = t0 + 1) exactly as research/rugmodel/build_rm.py. Veto: skip the buy if P >= RUG_MODEL_THRESHOLD.
//!
//! `RugIdx` follows every in-scope launch from the feed (6 h 15 min): folded name / symbol, creator, creator buy
//! (dev_sol as decided, else its own count), slot 0-1 buyers (logsNotification lines only, as ebx.py), and the
//! exit-rule result from the rug tracker (rugmem.rs: take profit / stop loss at the trigger, time exits at t0 + 122)
//! visible from t0 + 2 + secs. Wallet 'new' history before the feed window: rug_seen.bin (learner/rug_daily.py).

use std::collections::VecDeque;

use anyhow::{Context, bail};
use rustc_hash::{FxHashMap, FxHashSet};
use sha2::{Digest, Sha256};

use crate::engine::{FEATURES, NF};
use crate::events::Key;
use crate::ev::{CreateEv, Ev, TradeEv};
use crate::f1::{FAST, NFAST};
use crate::model::Model;

pub const NRM: usize = 59;
/// research/rugmodel/train.py BUR + WAL, in model order
pub const RM: [&str; NRM] = [
    "nm_c1", "nm_c5", "nm_c10", "nm_c30", "nm_c60", "nm_first_age", "nm_v30", "nm_vrug30", "nm_vtp30", "nm_vrugsh30",
    "nm_vret30", "nm_v60", "nm_vrug60", "nm_vtp60", "nm_vrugsh60", "nm_vret60", "nm_bait", "nm_bait2", "dev_same_nm60",
    "sy_c1", "sy_c5", "sy_c10", "sy_c30", "sy_c60", "sy_first_age", "sy_v30", "sy_vrug30", "sy_vtp30", "sy_vrugsh30",
    "sy_vret30", "nm_last_ret", "nm_last_rug", "nm_since_vis_rug", "dev_same_any10",
    "fw_nm30", "fw_nm60", "fw_nm_sh60", "fw_cr_in_nm60", "fw_n", "eb_n", "fw_idle_n", "fw_idle_sh", "fw_new_n", "fw_new_sh",
    "fw_act_med", "fw_act_max", "fw_w_vis60", "fw_w_rug60", "fw_w_rugsh60", "fw_any_max", "fw_any_maxsh", "fw_any_n2",
    "fw_any_n3", "fw_ov_vis", "fw_ov_rug", "fw_ov_rugsh", "fw_ov_ret", "fw_ov3_rug", "fw_ov3_vis",
];
fn ri(name: &str) -> usize {
    RM.iter().position(|x| *x == name).unwrap()
}

pub struct RugModel {
    model: Model,
    idx: Vec<usize>,
    pub threshold: f64,
    pub model_day: String,
    pub trading_day: String,
    pub train_rows: u64,
    pub sha256: String,
    pub n_features: usize,
    pub seen_until: i64,
}

impl RugModel {
    /// DIR/rug.json + DIR/rug.txt (sha256 checked; LightGBM binary objective, sigmoid applied here).
    pub fn load(dir: &str) -> anyhow::Result<RugModel> {
        let js = std::fs::read_to_string(format!("{dir}/rug.json")).with_context(|| format!("{dir}/rug.json"))?;
        let v: serde_json::Value = serde_json::from_str(&js).context("rug.json")?;
        let file = v["file"].as_str().unwrap_or("rug.txt");
        let bytes = std::fs::read(format!("{dir}/{file}")).with_context(|| format!("{dir}/{file}"))?;
        let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        if v["sha256"].as_str() != Some(sha.as_str()) {
            bail!("{dir}/{file}'s sha256 is not rug.json's (being replaced?)");
        }
        let text = std::str::from_utf8(&bytes)?;
        if !text.lines().any(|l| l.starts_with("objective=binary")) {
            bail!("rug.txt: not a binary model");
        }
        // crate::model reads regression models only: same trees, the sigmoid is applied in `p`
        let text: String = text.lines().map(|l| if l.starts_with("objective=") { "objective=regression" } else { l })
            .collect::<Vec<_>>().join("\n");
        let model = Model::parse(&text)?;
        let feats: Vec<String> = v["features"].as_array().context("features")?.iter()
            .map(|x| x.as_str().map(str::to_string).context("feature name")).collect::<anyhow::Result<_>>()?;
        if model.feature_names != feats {
            bail!("rug.txt's feature names are not rug.json's");
        }
        let mut idx = Vec::with_capacity(feats.len());
        for f in &feats {
            idx.push(if let Some(i) = FEATURES.iter().position(|x| x == f) {
                i
            } else if let Some(k) = FAST.iter().position(|x| x == f) {
                NF + k
            } else if f == "s" {
                NF + NFAST
            } else if f == "margin" {
                NF + NFAST + 1
            } else if let Some(k) = RM.iter().position(|x| x == f) {
                NF + NFAST + 2 + k
            } else {
                bail!("rug model input {f}: unknown");
            });
        }
        Ok(RugModel {
            model, n_features: idx.len(), idx, threshold: v["threshold"].as_f64().unwrap_or(0.3),
            model_day: v["model_day"].as_str().unwrap_or("").into(), trading_day: v["trading_day"].as_str().unwrap_or("").into(),
            train_rows: v["train_rows"].as_u64().unwrap_or(0), sha256: sha, seen_until: v["seen_until"].as_i64().unwrap_or(0),
        })
    }

    pub fn mtime(dir: &str) -> Option<std::time::SystemTime> {
        std::fs::metadata(format!("{dir}/rug.json")).and_then(|m| m.modified()).ok()
    }

    pub fn p(&self, feats: &[f64; NF], fast: &[f64; NFAST], s: f64, margin: f64, rm: &[f64; NRM]) -> f64 {
        let x: Vec<f64> = self.idx.iter().map(|&i| {
            if i < NF { feats[i] } else if i < NF + NFAST { fast[i - NF] } else if i == NF + NFAST { s } else if i == NF + NFAST + 1 { margin } else { rm[i - NF - NFAST - 2] }
        }).collect();
        sigmoid(self.model.predict(&x))
    }
}

pub fn sigmoid(raw: f64) -> f64 {
    1.0 / (1.0 + (-raw).exp())
}

/// The wallet 'new' history (rug_seen.bin: little-endian u64 = first 8 bytes of each wallet).
pub fn load_seen(dir: &str) -> anyhow::Result<FxHashSet<u64>> {
    let b = std::fs::read(format!("{dir}/rug_seen.bin")).with_context(|| format!("{dir}/rug_seen.bin"))?;
    Ok(b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

pub fn wkey(k: &Key) -> u64 {
    u64::from_le_bytes(k[..8].try_into().unwrap())
}

/// np.round(x, 3) as an integer key (rint(x * 1000)); NaN -> 0 (fillna(0))
fn dev_key(x: f64) -> i64 {
    if x.is_nan() { 0 } else { (x * 1000.0).round_ties_even() as i64 }
}

struct Ent {
    mint: Key,
    ts: i64,
    c_slot: u64,
    k_nm: String,
    k_sy: String,
    creator: Key,
    dev_decided: Option<f64>,
    dev_own: u64,
    buyers: Vec<Key>,
    /// (vis = t0 + 2 + secs, ret, take profit)
    res: Option<(f64, f64, bool)>,
}

impl Ent {
    fn dev(&self) -> i64 {
        dev_key(self.dev_decided.unwrap_or(self.dev_own as f64 / 1e9))
    }
}

#[derive(Default)]
pub struct RugIdx {
    ents: VecDeque<Ent>,
    base: u64,
    by_mint: FxHashMap<Key, u64>,
    by_nm: FxHashMap<String, Vec<u64>>,
    by_sy: FxHashMap<String, Vec<u64>>,
    by_wallet: FxHashMap<Key, Vec<u64>>,
    /// wallet -> the first launch it appeared in (0 = rug_seen.bin history)
    first: FxHashMap<u64, u64>,
    seen_tr: FxHashSet<u64>,
    seen_q: VecDeque<u64>,
    clock: i64,
    last_sweep: i64,
    pub history: usize,
}

const WIN_S: i64 = 21_600 + 900;

impl RugIdx {
    pub fn with_history(h: FxHashSet<u64>) -> RugIdx {
        let n = h.len();
        RugIdx { first: h.into_iter().map(|w| (w, 0)).collect(), base: 1, history: n, ..Default::default() }
    }

    pub fn launches(&self) -> usize {
        self.ents.len()
    }

    fn ent(&self, s: u64) -> Option<&Ent> {
        if s < self.base { None } else { self.ents.get((s - self.base) as usize) }
    }

    fn note_wallet(&mut self, w: &Key, s: u64) {
        let f = self.first.entry(wkey(w)).or_insert(s);
        if s < *f {
            *f = s;
        }
        self.by_wallet.entry(*w).or_default().push(s);
    }

    /// A feed line's events. `logs`: the line is a logsNotification (buyers only from those, as ebx.py).
    pub fn on_line(&mut self, evs: &[Ev], logs: bool) {
        for e in evs {
            match e {
                Ev::Create(c) => self.on_create(c),
                Ev::Trade(t) => self.on_trade(t, logs),
                Ev::Complete(_) => {}
            }
        }
    }

    fn on_create(&mut self, c: &CreateEv) {
        if !c.in_scope || self.by_mint.contains_key(&c.mint) {
            return;
        }
        if self.ents.is_empty() && self.base == 0 {
            self.base = 1;
        }
        let s = self.base + self.ents.len() as u64;
        let (k_nm, k_sy) = (crate::rugmem::fold(&c.name), crate::rugmem::fold(&c.symbol));
        if !k_nm.is_empty() {
            self.by_nm.entry(k_nm.clone()).or_default().push(s);
        }
        if !k_sy.is_empty() {
            self.by_sy.entry(k_sy.clone()).or_default().push(s);
        }
        self.ents.push_back(Ent { mint: c.mint, ts: c.ts, c_slot: c.slot, k_nm, k_sy, creator: c.creator, dev_decided: None, dev_own: 0, buyers: Vec::new(), res: None });
        self.by_mint.insert(c.mint, s);
        self.note_wallet(&c.creator, s);
        self.clock = self.clock.max(c.ts);
        self.prune();
    }

    fn on_trade(&mut self, t: &TradeEv, logs: bool) {
        if !logs || !t.is_buy {
            return;
        }
        let Some(&s) = self.by_mint.get(&t.mint) else { return };
        let Some(e) = self.ent(s) else { return };
        if t.slot > e.c_slot + 1 {
            return;
        }
        if t.key != 0 {
            if !self.seen_tr.insert(t.key) {
                return;
            }
            self.seen_q.push_back(t.key);
            if self.seen_q.len() > 200_000 {
                let k = self.seen_q.pop_front().unwrap();
                self.seen_tr.remove(&k);
            }
        }
        let i = (s - self.base) as usize;
        let e = &mut self.ents[i];
        if t.user == e.creator {
            e.dev_own += t.sol;
            return;
        }
        if e.buyers.contains(&t.user) {
            return;
        }
        e.buyers.push(t.user);
        self.note_wallet(&t.user, s);
    }

    /// The engine's decision on a launch: its dev_sol as decided (the launch table's).
    pub fn set_dev(&mut self, mint: &Key, t0: i64, dev: f64) {
        if let Some(&s) = self.by_mint.get(mint) {
            if s >= self.base {
                let e = &mut self.ents[(s - self.base) as usize];
                if e.ts == t0 {
                    e.dev_decided = Some(dev);
                }
            }
        }
    }

    /// A result from the rug tracker (why 0 take profit, 1 stop loss, 2 time).
    pub fn on_result(&mut self, mint: &Key, t0: i64, secs: f64, ret: f64, why: u8) {
        if let Some(&s) = self.by_mint.get(mint) {
            if s >= self.base {
                let e = &mut self.ents[(s - self.base) as usize];
                if e.ts == t0 {
                    e.res = Some((t0 as f64 + 2.0 + secs, ret, why == 0));
                }
            }
        }
    }

    fn prune(&mut self) {
        let lim = self.clock - WIN_S;
        while self.ents.front().is_some_and(|e| e.ts < lim) {
            let e = self.ents.pop_front().unwrap();
            if self.by_mint.get(&e.mint) == Some(&self.base) {
                self.by_mint.remove(&e.mint);
            }
            self.base += 1;
        }
        if self.clock - self.last_sweep >= 600 {
            self.last_sweep = self.clock;
            let b = self.base;
            for m in [&mut self.by_nm, &mut self.by_sy] {
                m.retain(|_, v| {
                    v.retain(|&s| s >= b);
                    !v.is_empty()
                });
            }
            self.by_wallet.retain(|_, v| {
                v.retain(|&s| s >= b);
                !v.is_empty()
            });
        }
    }

    /// build_rm.py's 59 inputs (RM order) of launch `mint` at its decision. `gap(ts)`: the engine's feed-hole rule.
    pub fn inputs(&self, mint: &Key, t0: i64, name: &str, symbol: &str, creator: &Key, dev_i: f64, gap: &dyn Fn(i64) -> bool) -> [f64; NRM] {
        let nan = f64::NAN;
        let mut o = [nan; NRM];
        let (si, k_nm, k_sy, buyers): (u64, String, String, Vec<Key>) = match self.by_mint.get(mint).and_then(|&s| self.ent(s).map(|e| (s, e))) {
            Some((s, e)) if e.ts == t0 => (s, e.k_nm.clone(), e.k_sy.clone(), e.buyers.clone()),
            _ => (self.base + self.ents.len() as u64, crate::rugmem::fold(name), crate::rugmem::fold(symbol), Vec::new()),
        };
        let ti = t0;
        let td = (ti + 1) as f64;
        let dk = dev_key(dev_i);
        // a launch's visible result: (rug, tp, r1)
        let vis = |e: &Ent| -> Option<(bool, bool, f64)> {
            let (v, ret, tp) = e.res?;
            if v < td && !gap(e.ts) { Some((ret < -0.4, tp, ret.clamp(-1.0, 1.0))) } else { None }
        };
        let okvis = |e: &Ent| -> f64 { match e.res { Some((v, _, _)) if !gap(e.ts) => v, _ => f64::INFINITY } };
        for (p, map, k) in [("nm", &self.by_nm, &k_nm), ("sy", &self.by_sy, &k_sy)] {
            let prev: Vec<(u64, &Ent)> = if k.is_empty() {
                Vec::new()
            } else {
                map.get(k).map(|v| v.iter().filter(|&&s| s < si).filter_map(|&s| self.ent(s).map(|e| (s, e)))
                    .filter(|(_, e)| e.ts >= ti - 21_600).collect()).unwrap_or_default()
            };
            let set = |o: &mut [f64; NRM], n: &str, v: f64| o[ri(&format!("{p}_{n}"))] = v;
            for w in [1i64, 5, 10, 30, 60] {
                set(&mut o, &format!("c{w}"), prev.iter().filter(|(_, e)| e.ts >= ti - w * 60).count() as f64);
            }
            let mn = prev.iter().map(|(_, e)| e.ts).min();
            set(&mut o, "first_age", mn.map_or(nan, |m| (ti - m) as f64 / 60.0));
            let ws: &[i64] = if p == "nm" { &[30, 60] } else { &[30] };
            for &w in ws {
                let v: Vec<(bool, bool, f64)> = prev.iter().filter(|(_, e)| e.ts >= ti - w * 60).filter_map(|(_, e)| vis(e)).collect();
                let n = v.len() as f64;
                set(&mut o, &format!("v{w}"), n);
                set(&mut o, &format!("vrug{w}"), v.iter().filter(|x| x.0).count() as f64);
                set(&mut o, &format!("vtp{w}"), v.iter().filter(|x| x.1).count() as f64);
                set(&mut o, &format!("vrugsh{w}"), if v.is_empty() { nan } else { v.iter().filter(|x| x.0).count() as f64 / n });
                set(&mut o, &format!("vret{w}"), if v.is_empty() { nan } else { v.iter().map(|x| x.2).sum::<f64>() / n });
            }
            if p == "nm" {
                let j: Vec<&(u64, &Ent)> = prev.iter().filter(|(_, e)| e.ts >= ti - 3600).collect();
                let v: Vec<(&Ent, (bool, bool, f64))> = j.iter().filter_map(|(_, e)| vis(e).map(|x| (*e, x))).collect();
                if !v.is_empty() {
                    let first_up = v[0].1 .2 > 0.2;
                    let any_rug = v.iter().any(|x| x.1 .0);
                    o[ri("nm_bait")] = (first_up && any_rug) as u8 as f64;
                    let tp_min = v.iter().filter(|x| x.1 .1).map(|x| x.0.ts).min();
                    let rg_min = v.iter().filter(|x| x.1 .0).map(|x| x.0.ts).min();
                    o[ri("nm_bait2")] = matches!((tp_min, rg_min), (Some(a), Some(b)) if a < b) as u8 as f64;
                    let mut last = 0;
                    for (q, x) in v.iter().enumerate() {
                        if okvis(x.0) > okvis(v[last].0) {
                            last = q;
                        }
                    }
                    o[ri("nm_last_ret")] = v[last].1 .2;
                    o[ri("nm_last_rug")] = v[last].1 .0 as u8 as f64;
                    let mr = v.iter().filter(|x| x.1 .0).map(|x| okvis(x.0)).fold(f64::NEG_INFINITY, f64::max);
                    o[ri("nm_since_vis_rug")] = if mr.is_finite() { (td - mr) / 60.0 } else { nan };
                } else {
                    o[ri("nm_bait")] = 0.0;
                    o[ri("nm_bait2")] = 0.0;
                }
                o[ri("dev_same_nm60")] = if dk > 0 { j.iter().filter(|(_, e)| e.dev() == dk).count() as f64 } else { 0.0 };
                let bi: FxHashSet<Key> = buyers.iter().copied().collect();
                let mut wi = bi.clone();
                wi.insert(*creator);
                for w in [30i64, 60] {
                    let mut u: FxHashSet<Key> = FxHashSet::default();
                    for (_, e) in prev.iter().filter(|(_, e)| e.ts >= ti - w * 60) {
                        u.extend(e.buyers.iter().copied());
                        u.insert(e.creator);
                    }
                    o[ri(&format!("fw_nm{w}"))] = wi.iter().filter(|x| u.contains(*x)).count() as f64;
                    if w == 60 {
                        o[ri("fw_nm_sh60")] = if bi.is_empty() { nan } else { bi.iter().filter(|x| u.contains(*x)).count() as f64 / bi.len() as f64 };
                        o[ri("fw_cr_in_nm60")] = u.contains(creator) as u8 as f64;
                    }
                }
            }
        }
        // any-name wallet overlap, last 60 min
        let mut wl: Vec<Key> = buyers.clone();
        if !wl.contains(creator) {
            wl.push(*creator);
        }
        let nw = wl.len() as f64;
        o[ri("fw_n")] = nw;
        o[ri("eb_n")] = buyers.len() as f64;
        let (mut fresh, mut new, mut wv, mut wr) = (0u32, 0u32, 0u32, 0u32);
        let mut act: Vec<f64> = Vec::new();
        let mut cnt: FxHashMap<u64, u32> = FxHashMap::default();
        for u in &wl {
            if self.first.get(&wkey(u)).is_none_or(|&f| f >= si) {
                new += 1;
            }
            let mut segs: Vec<u64> = self.by_wallet.get(u).map(|v| v.iter().copied().filter(|&s| s < si)
                .filter(|&s| self.ent(s).is_some_and(|e| e.ts >= ti - 3600)).collect()).unwrap_or_default();
            segs.sort_unstable();
            segs.dedup();
            act.push(segs.len() as f64);
            for &s in &segs {
                let e = self.ent(s).unwrap();
                if let Some(x) = vis(e) {
                    wv += 1;
                    wr += x.0 as u32;
                }
                *cnt.entry(s).or_default() += 1;
            }
            if segs.is_empty() {
                fresh += 1;
            }
        }
        o[ri("fw_idle_n")] = fresh as f64;
        o[ri("fw_idle_sh")] = fresh as f64 / nw;
        o[ri("fw_new_n")] = new as f64;
        o[ri("fw_new_sh")] = new as f64 / nw;
        act.sort_by(|a, b| a.total_cmp(b));
        let n = act.len();
        o[ri("fw_act_med")] = if n % 2 == 1 { act[n / 2] } else { (act[n / 2 - 1] + act[n / 2]) / 2.0 };
        o[ri("fw_act_max")] = act[n - 1];
        o[ri("fw_w_vis60")] = wv as f64;
        o[ri("fw_w_rug60")] = wr as f64;
        o[ri("fw_w_rugsh60")] = if wv > 0 { wr as f64 / wv as f64 } else { nan };
        if !cnt.is_empty() {
            let mx = *cnt.values().max().unwrap();
            o[ri("fw_any_max")] = mx as f64;
            o[ri("fw_any_maxsh")] = mx as f64 / nw;
            o[ri("fw_any_n2")] = cnt.values().filter(|&&c| c >= 2).count() as f64;
            o[ri("fw_any_n3")] = cnt.values().filter(|&&c| c >= 3).count() as f64;
            let v2: Vec<(bool, bool, f64)> = cnt.iter().filter(|(_, c)| **c >= 2).filter_map(|(s, _)| vis(self.ent(*s).unwrap())).collect();
            let v3: Vec<(bool, bool, f64)> = cnt.iter().filter(|(_, c)| **c >= 3).filter_map(|(s, _)| vis(self.ent(*s).unwrap())).collect();
            let n2 = v2.len() as f64;
            o[ri("fw_ov_vis")] = n2;
            o[ri("fw_ov_rug")] = v2.iter().filter(|x| x.0).count() as f64;
            o[ri("fw_ov_rugsh")] = if v2.is_empty() { nan } else { v2.iter().filter(|x| x.0).count() as f64 / n2 };
            o[ri("fw_ov_ret")] = if v2.is_empty() { nan } else { v2.iter().map(|x| x.2).sum::<f64>() / n2 };
            o[ri("fw_ov3_rug")] = v3.iter().filter(|x| x.0).count() as f64;
            o[ri("fw_ov3_vis")] = v3.len() as f64;
        } else {
            for c in ["fw_any_max", "fw_any_maxsh", "fw_any_n2", "fw_any_n3", "fw_ov_vis", "fw_ov_rug", "fw_ov3_rug", "fw_ov3_vis"] {
                o[ri(c)] = 0.0;
            }
        }
        // same creator buy (3 decimals) among any launches of the last 10 min
        o[ri("dev_same_any10")] = if dk > 0 {
            self.ents.iter().enumerate().filter(|(q, e)| self.base + (*q as u64) < si && e.ts >= ti - 600 && e.dev() == dk).count() as f64
        } else {
            0.0
        };
        o
    }
}

/// The veto rule: skip when P(rug) >= threshold.
pub fn veto(p: f64, threshold: f64) -> Option<String> {
    (p.is_finite() && p >= threshold).then(|| format!("rug model: P(rug) {p:.2} >= {threshold:.2}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pump::Curve;

    fn create(m: u8, cr: u8, ts: i64, slot: u64, name: &str) -> Ev {
        Ev::Create(CreateEv { mint: [m; 32], creator: [cr; 32], token_program: None, ts, slot, name: name.into(), symbol: "S".into(),
                              in_scope: true, vtr: 0, vsr: 0, rtr: 0 })
    }
    fn buy(m: u8, user: u8, ts: i64, slot: u64, sol: u64, key: u64) -> Ev {
        Ev::Trade(TradeEv { mint: [m; 32], sol, tokens: 1, is_buy: true, user: [user; 32], ts, slot,
                            curve: Curve { vsr: 0, vtr: 0, rsr: 0, rtr: 1, fee_bps: 95, creator_fee_bps: 30 },
                            fee: 0, creator: None, creator_fee: 0, sig: None, key })
    }

    #[test]
    fn threshold_rule() {
        assert_eq!(veto(0.30, 0.3).as_deref(), Some("rug model: P(rug) 0.30 >= 0.30"));
        assert_eq!(veto(0.2999, 0.3), None);
        assert_eq!(veto(0.91, 0.3).as_deref(), Some("rug model: P(rug) 0.91 >= 0.30"));
        assert_eq!(veto(f64::NAN, 0.3), None);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-15);
    }

    /// Factory pattern: a same-name copy whose wallets bought an earlier copy that visibly rugged.
    #[test]
    fn factory_inputs() {
        let mut x = RugIdx::with_history([wkey(&[9u8; 32])].into_iter().collect());
        let t = 1_800_000_000i64;
        // launch A (creator 1, buyers 5, 6, 9), rugged at +5 s; launch B other name, buyer 5, not visible yet
        x.on_line(&[create(1, 1, t, 100, "Ramen"), buy(1, 5, t, 100, 1_000_000_000, 1), buy(1, 6, t, 101, 1, 2), buy(1, 9, t, 101, 1, 3),
                    buy(1, 1, t, 100, 500_000_000, 4), buy(1, 7, t, 102, 1, 5)], true);
        x.on_line(&[buy(1, 8, t, 101, 1, 6)], false); // full-tx line: not a buyer (ebx.py reads logs lines only)
        x.set_dev(&[1; 32], t, 0.5);
        x.on_result(&[1; 32], t, 5.0, -0.7, 1);
        x.on_line(&[create(2, 2, t + 10, 125, "Other"), buy(2, 5, t + 10, 126, 1, 7)], true);
        x.on_result(&[2; 32], t + 10, 100.0, 0.27, 0);
        // the decided launch C: same folded name, buyers 5 and 6 (seen before), 4 (new), creator 3 (new)
        x.on_line(&[create(3, 3, t + 60, 250, "RAMEN!"), buy(3, 5, t + 60, 250, 1, 8), buy(3, 6, t + 60, 251, 1, 9), buy(3, 4, t + 60, 251, 1, 10)], true);
        x.on_line(&[buy(3, 6, t + 60, 251, 1, 9)], true); // duplicate copy of a trade
        let g = |_ts: i64| false;
        let o = x.inputs(&[3; 32], t + 60, "", "", &[3; 32], 0.5, &g);
        let v = |n: &str| o[ri(n)];
        assert_eq!((v("nm_c1"), v("nm_c5"), v("nm_v30"), v("nm_vrug30"), v("nm_vrugsh60")), (1.0, 1.0, 1.0, 1.0, 1.0));
        assert_eq!((v("nm_first_age"), v("nm_last_rug"), v("nm_last_ret")), (1.0, 1.0, -0.7));
        assert!((v("nm_since_vis_rug") - (61.0 - 7.0) / 60.0).abs() < 1e-12);
        assert_eq!((v("nm_bait"), v("nm_bait2"), v("dev_same_nm60"), v("dev_same_any10")), (0.0, 0.0, 1.0, 1.0));
        assert_eq!((v("sy_c60"), v("sy_v30")), (2.0, 1.0)); // symbol "S" for all: B not visible yet (vis t+112)
        assert_eq!((v("fw_nm60"), v("fw_nm_sh60"), v("fw_cr_in_nm60")), (2.0, 2.0 / 3.0, 0.0));
        assert_eq!((v("fw_n"), v("eb_n"), v("fw_new_n"), v("fw_idle_n")), (4.0, 3.0, 2.0, 2.0));
        assert_eq!((v("fw_act_max"), v("fw_act_med"), v("fw_w_vis60"), v("fw_w_rug60")), (2.0, 0.5, 2.0, 2.0));
        assert_eq!((v("fw_any_max"), v("fw_any_n2"), v("fw_ov_vis"), v("fw_ov_rug"), v("fw_ov_rugsh")), (2.0, 1.0, 1.0, 1.0, 1.0));
        assert!(v("fw_ov_ret") == -0.7 && v("fw_ov3_vis") == 0.0);
        // a feed hole over A: its result never shows
        let g2 = |ts: i64| ts == t;
        let o2 = x.inputs(&[3; 32], t + 60, "", "", &[3; 32], 0.5, &g2);
        assert_eq!((o2[ri("nm_v30")], o2[ri("fw_w_rug60")]), (0.0, 0.0));
        assert!(o2[ri("nm_vrugsh30")].is_nan());
    }
}
