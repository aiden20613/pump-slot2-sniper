//! Operator-fingerprint "group form" (research: scratch/fp_extract.py + fp_tail.py): three group keys per launch and,
//! per key, how the group's launches did lately. The 21 inputs of the `fp` model (with the copy model's 60).
//!
//! Keys (fp_tail.py):
//!   k_ix   = the create transaction's top-level instruction tokens ('?' without the transaction);
//!   k_full = k_ix | floor(log2(cu_price + 1)) | floor(log2(tip / 1000 + 1)) | alt | n_signers  (no tx: ?|0|0|-1|-1);
//!   k_lay  = round(dev_sol + payer_buy * payer_not_creator, 2) | min(bw5, 12) | min(mtx_max, 6).
//! Per key (fp_tail.py's loop, launches in (ts, slot) order, ties in create order): n6h / n1h = same-key launches
//! before this one (6 h / 1 h, gap launches included); results = clip(ret, -1, 1) and fastdump (stop loss within 5 s)
//! of same-key non-gap launches revealed (launch ts + 150 s) in the last 6 h: ret6h / crash6h (< -0.4) / fast6h (>= 3
//! of them), ret1h (>= 3 revealed in the last hour), known6h = how many.
//!
//! Presence is pushed at a launch's decision with its decision-time keys; at its finalize (ts + 150 s, every slot-0/1
//! trade and its transaction arrived) the keys are recomputed and the entry moved if they changed, and its result is
//! filed under the final keys, as the research (which reads the complete recordings) has them.

use crate::engine::{MARGIN, Tr};
use crate::events::{FpTx, Key};
use crate::textnorm::name_key;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

pub const NG: usize = 21;
const W6: i64 = 21600;
const W1: i64 = 3600;
const LOG_MAX: usize = 1024;

/// A revealed result in a group window (sorted by (rt, slot, seq) = the research's launch order).
#[derive(Clone, Copy)]
pub struct GfRes {
    pub rt: i64,
    pub slot: u64,
    pub seq: u64,
    pub r: f64,
    pub fd: bool,
}

/// One change to the group windows (speculation freshness): a presence entry (ts, slot, seq) added / removed, or a
/// result revealed at rt (= ts).
#[derive(Clone, Copy)]
pub struct GfLog {
    pub gn: u64,
    pub j: u8,
    pub res: bool,
    /// presence: added (else removed)
    pub add: bool,
    pub key: u64,
    pub ts: i64,
    pub slot: u64,
    pub seq: u64,
}

#[derive(Default)]
pub struct Gf {
    /// per key kind (k_ix, k_full, k_lay): key -> (ts, slot, seq) of its launches, sorted
    pub seen: [FxHashMap<u64, VecDeque<(i64, u64, u64)>>; 3],
    /// per key kind: key -> revealed results, sorted by (rt, slot, seq)
    pub res: [FxHashMap<u64, VecDeque<GfRes>>; 3],
    pub log: VecDeque<GfLog>,
    pub gn: u64,
    pub sweep_at: i64,
}

/// The layout fields k_lay needs (fp_extract.py), from a launch's slot-0/1 trades so far.
#[derive(Clone, Copy, Default, Debug)]
pub struct Lay {
    pub payer_buy: f64,
    pub pnc: bool,
    pub bw5: u32,
    pub mtx_max: u32,
}

/// fp_extract.py: payer_buy = SOL the create transaction bought (its signature); among the other buys in slots 0-1 by
/// neither the creator nor the payer: bw5 = distinct wallets buying in the create slot within 5,000 µs of the create's
/// receive time, mtx_max = the most distinct wallets in one transaction. Like the research, only trades that came in a
/// logs line count (a create transaction's buys can reach us only in its full transaction, its logs line missing).
pub fn layout(tr: &[Tr], lt: &[(u64, u64, bool)], creator: &Key, create_recv_us: u64, fx: Option<&FpTx>) -> Lay {
    let mut l = Lay { pnc: fx.is_some_and(|f| f.payer != *creator), ..Default::default() };
    let payer = fx.map(|f| f.payer);
    let csig = fx.map(|f| f.sig);
    let mut fast: Vec<Key> = Vec::new();
    let mut per: Vec<(u64, Vec<Key>)> = Vec::new();
    for (t, &(sig, recv, logs)) in tr.iter().zip(lt.iter()) {
        if !t.is_buy || t.rel > 1 || !logs {
            continue;
        }
        if csig == Some(sig) {
            l.payer_buy += t.sol as f64 / 1e9;
            continue;
        }
        if t.user == *creator || payer == Some(t.user) {
            continue;
        }
        if t.rel == 0 && recv as i64 - create_recv_us as i64 <= 5000 && !fast.contains(&t.user) {
            fast.push(t.user);
        }
        match per.iter_mut().find(|p| p.0 == sig) {
            Some(p) => {
                if !p.1.contains(&t.user) {
                    p.1.push(t.user);
                }
            }
            None => per.push((sig, vec![t.user])),
        }
    }
    l.bw5 = fast.len() as u32;
    l.mtx_max = per.iter().map(|p| p.1.len() as u32).max().unwrap_or(0);
    l
}

fn lg(v: f64) -> i64 {
    (v + 1.0).log2().floor() as i64
}

/// The three key strings (research spelling except k_lay's first part: round(x, 2) * 100 as an integer).
pub fn key_strings(fx: Option<&FpTx>, dev_sol: f64, lay: &Lay) -> [String; 3] {
    let (kix, kfull) = match fx {
        Some(f) => {
            let kf = format!("{}|{}|{}|{}|{}", f.k_ix, lg(f.cu_price as f64), lg(f.tip as f64 / 1000.0), f.alt as i32, f.n_signers);
            (f.k_ix.clone(), kf)
        }
        None => ("?".to_string(), "?|0|0|-1|-1".to_string()),
    };
    let x = dev_sol + lay.payer_buy * if lay.pnc { 1.0 } else { 0.0 };
    let kl = format!("{}|{}|{}", (x * 100.0).round_ties_even() as i64, lay.bw5.min(12), lay.mtx_max.min(6));
    [kix, kfull, kl]
}

pub fn keys(fx: Option<&FpTx>, dev_sol: f64, lay: &Lay) -> [u64; 3] {
    let s = key_strings(fx, dev_sol, lay);
    [name_key(&s[0]), name_key(&s[1]), name_key(&s[2])]
}

fn ins_by<T, K: PartialOrd, F: Fn(&T) -> K>(q: &mut VecDeque<T>, v: T, key: F) {
    let k = key(&v);
    let mut i = q.len();
    while i > 0 && key(&q[i - 1]) > k {
        i -= 1;
    }
    q.insert(i, v);
}

impl Gf {
    fn note(&mut self, j: usize, res: bool, add: bool, key: u64, ts: i64, slot: u64, seq: u64) {
        self.gn += 1;
        self.log.push_back(GfLog { gn: self.gn, j: j as u8, res, add, key, ts, slot, seq });
        if self.log.len() > LOG_MAX {
            self.log.pop_front();
        }
    }

    /// A decided launch now counts for the later ones (its decision-time keys).
    pub fn see(&mut self, keys: &[u64; 3], ts: i64, slot: u64, seq: u64) {
        for j in 0..3 {
            ins_by(self.seen[j].entry(keys[j]).or_default(), (ts, slot, seq), |x| *x);
            self.note(j, false, true, keys[j], ts, slot, seq);
        }
    }

    /// At finalize: moves the launch's presence to its final keys where they differ.
    pub fn moved(&mut self, old: &[u64; 3], new: &[u64; 3], ts: i64, slot: u64, seq: u64) -> u32 {
        let mut n = 0;
        for j in 0..3 {
            if old[j] == new[j] {
                continue;
            }
            n += 1;
            if let Some(q) = self.seen[j].get_mut(&old[j]) {
                if let Some(p) = q.iter().rposition(|x| *x == (ts, slot, seq)) {
                    q.remove(p);
                }
            }
            self.note(j, false, false, old[j], ts, slot, seq);
            ins_by(self.seen[j].entry(new[j]).or_default(), (ts, slot, seq), |x| *x);
            self.note(j, false, true, new[j], ts, slot, seq);
        }
        n
    }

    /// A non-gap launch's result, revealed at rt = ts + 150 (filed now; reads filter on rt).
    pub fn reveal(&mut self, keys: &[u64; 3], rt: i64, slot: u64, seq: u64, r: f64, fd: bool) {
        for j in 0..3 {
            ins_by(self.res[j].entry(keys[j]).or_default(), GfRes { rt, slot, seq, r, fd }, |x| (x.rt, x.slot, x.seq));
            self.note(j, true, true, keys[j], rt, slot, seq);
        }
    }

    /// Every 10 min: drops what can no longer count.
    pub fn sweep(&mut self, t: i64) {
        if t < self.sweep_at {
            return;
        }
        self.sweep_at = t + 600;
        let lo = t - W6 - MARGIN;
        for m in self.seen.iter_mut() {
            m.retain(|_, q| {
                while q.front().is_some_and(|x| x.0 <= lo) {
                    q.pop_front();
                }
                !q.is_empty()
            });
        }
        for m in self.res.iter_mut() {
            m.retain(|_, q| {
                while q.front().is_some_and(|x| x.rt <= lo) {
                    q.pop_front();
                }
                !q.is_empty()
            });
        }
    }

    /// Whether inputs computed at generation `gn` for the launch (t, slot, seq) with `keys` still hold.
    pub fn fresh(&self, keys: &[u64; 3], gn: u64, t: i64, slot: u64, seq: u64) -> bool {
        if gn == self.gn {
            return true;
        }
        if !self.log.front().is_some_and(|f| f.gn <= gn.saturating_add(1)) {
            return false;
        }
        !self.log.iter().rev().take_while(|e| e.gn > gn).any(|e| {
            e.key == keys[e.j as usize] && if e.res { e.ts <= t } else { (e.ts, e.slot, e.seq) < (t, slot, seq) }
        })
    }

    /// Brings the 21 inputs computed at generation `gn` up to date without recomputing them when only presence entries
    /// changed since (the usual case at a decision: launches of the same group decided just before): n6h / n1h move by
    /// exactly the entries `feats` would count. None when a result was filed for the launch's groups since (or the
    /// change log no longer reaches back): then recompute.
    pub fn patch_counts(&self, keys: &[u64; 3], gn: u64, t: i64, slot: u64, seq: u64, f: &mut [f64]) -> Option<bool> {
        if !self.log.front().is_some_and(|x| x.gn <= gn.saturating_add(1)) {
            return None;
        }
        let mut changed = false;
        for e in self.log.iter().rev().take_while(|e| e.gn > gn) {
            let j = e.j as usize;
            if e.key != keys[j] {
                continue;
            }
            if e.res {
                if e.ts <= t {
                    return None;
                }
                continue;
            }
            if (e.ts, e.slot, e.seq) < (t, slot, seq) && e.ts > t - W6 {
                let d = if e.add { 1.0 } else { -1.0 };
                f[j * 7] += d;
                if e.ts > t - W1 {
                    f[j * 7 + 1] += d;
                }
                changed = true;
            }
        }
        Some(changed)
    }

    /// The 21 inputs of the launch (t, slot, seq) with `keys` (fp_tail.py's loop).
    pub fn feats(&self, keys: &[u64; 3], t: i64, slot: u64, seq: u64, buf: &mut Vec<f64>) -> [f64; NG] {
        let mut o = [f64::NAN; NG];
        for j in 0..3 {
            let b0 = j * 7;
            let (mut n6, mut n1) = (0usize, 0usize);
            if let Some(q) = self.seen[j].get(&keys[j]) {
                let b = q.partition_point(|x| *x < (t, slot, seq));
                let a6 = q.partition_point(|x| x.0 <= t - W6);
                let a1 = q.partition_point(|x| x.0 <= t - W1);
                n6 = b.saturating_sub(a6);
                n1 = b.saturating_sub(a1);
            }
            o[b0] = n6 as f64;
            o[b0 + 1] = n1 as f64;
            let mut known = 0usize;
            if let Some(q) = self.res[j].get(&keys[j]) {
                let a = q.partition_point(|x| x.rt <= t - W6);
                let b = q.partition_point(|x| x.rt <= t);
                if b > a {
                    known = b - a;
                    if known >= 3 {
                        buf.clear();
                        let (mut cr, mut fd) = (0usize, 0usize);
                        for x in q.range(a..b) {
                            buf.push(x.r);
                            cr += (x.r < -0.4) as usize;
                            fd += x.fd as usize;
                        }
                        let n = known as f64;
                        o[b0 + 2] = crate::engine::np_sum(buf) / n;
                        o[b0 + 3] = cr as f64 / n;
                        o[b0 + 4] = fd as f64 / n;
                    }
                    let a1 = q.partition_point(|x| x.rt <= t - W1).max(a);
                    if b >= a1 + 3 {
                        buf.clear();
                        buf.extend(q.range(a1..b).map(|x| x.r));
                        o[b0 + 5] = crate::engine::np_sum(buf) / (b - a1) as f64;
                    }
                }
            }
            o[b0 + 6] = known as f64;
        }
        o
    }
}
