//! state.bin v2 ("AIDST002"): the engine's COMPLETE history state at a replay position (normally the end of a UTC
//! day's relay files): creators, names, wallets, template / shape / coarse-shape / repeat-wallet windows, the copy /
//! theme and weather windows, the reveals still pending, and every launch still in flight (trades, decision, queues,
//! orphan trades, recording holes). Loading it and replaying the following relay files gives exactly what one
//! continuous replay gives. Maps are written sorted, so the same state always gives the same bytes.

use crate::engine::*;
use crate::events::{Fingerprint, Key, Trade};
use anyhow::{Context, bail};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::hash::Hash;

pub const MAGIC: &[u8; 8] = b"AIDST002";

pub struct W(pub Vec<u8>);
pub struct R<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n).context("state.bin v2 truncated")?;
        self.at += n;
        Ok(s)
    }
}

pub trait Ser: Sized {
    fn w(&self, w: &mut W);
    fn r(r: &mut R) -> anyhow::Result<Self>;
}

macro_rules! prim {
    ($($t:ty),*) => {$(
        impl Ser for $t {
            fn w(&self, w: &mut W) {
                w.0.extend_from_slice(&self.to_le_bytes());
            }
            fn r(r: &mut R) -> anyhow::Result<Self> {
                Ok(<$t>::from_le_bytes(r.take(std::mem::size_of::<$t>())?.try_into()?))
            }
        }
    )*};
}
prim!(u8, u32, u64, i32, i64, f64);

impl Ser for bool {
    fn w(&self, w: &mut W) {
        w.0.push(*self as u8);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(r.take(1)?[0] != 0)
    }
}
impl Ser for Key {
    fn w(&self, w: &mut W) {
        w.0.extend_from_slice(self);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(r.take(32)?.try_into()?)
    }
}
impl<const N: usize> Ser for [f64; N] {
    fn w(&self, w: &mut W) {
        for x in self {
            x.w(w);
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        let mut a = [0.0; N];
        for x in a.iter_mut() {
            *x = f64::r(r)?;
        }
        Ok(a)
    }
}
impl<const N: usize> Ser for [bool; N] {
    fn w(&self, w: &mut W) {
        for x in self {
            x.w(w);
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        let mut a = [false; N];
        for x in a.iter_mut() {
            *x = bool::r(r)?;
        }
        Ok(a)
    }
}
impl Ser for String {
    fn w(&self, w: &mut W) {
        (self.len() as u64).w(w);
        w.0.extend_from_slice(self.as_bytes());
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        let n = u64::r(r)? as usize;
        Ok(String::from_utf8(r.take(n)?.to_vec())?)
    }
}
impl<T: Ser> Ser for Option<T> {
    fn w(&self, w: &mut W) {
        match self {
            Some(x) => {
                w.0.push(1);
                x.w(w);
            }
            None => w.0.push(0),
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(if bool::r(r)? { Some(T::r(r)?) } else { None })
    }
}
impl<T: Ser> Ser for Box<T> {
    fn w(&self, w: &mut W) {
        (**self).w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(Box::new(T::r(r)?))
    }
}
impl<T: Ser> Ser for Vec<T> {
    fn w(&self, w: &mut W) {
        (self.len() as u64).w(w);
        for x in self {
            x.w(w);
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        let n = u64::r(r)? as usize;
        let mut v = Vec::with_capacity(n.min(1 << 24));
        for _ in 0..n {
            v.push(T::r(r)?);
        }
        Ok(v)
    }
}
impl<T: Ser> Ser for VecDeque<T> {
    fn w(&self, w: &mut W) {
        (self.len() as u64).w(w);
        for x in self {
            x.w(w);
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(Vec::<T>::r(r)?.into())
    }
}
impl<A: Ser, B: Ser> Ser for (A, B) {
    fn w(&self, w: &mut W) {
        self.0.w(w);
        self.1.w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok((A::r(r)?, B::r(r)?))
    }
}
impl<A: Ser, B: Ser, C: Ser> Ser for (A, B, C) {
    fn w(&self, w: &mut W) {
        self.0.w(w);
        self.1.w(w);
        self.2.w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok((A::r(r)?, B::r(r)?, C::r(r)?))
    }
}
impl<A: Ser, B: Ser, C: Ser, D: Ser, E: Ser> Ser for (A, B, C, D, E) {
    fn w(&self, w: &mut W) {
        self.0.w(w);
        self.1.w(w);
        self.2.w(w);
        self.3.w(w);
        self.4.w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok((A::r(r)?, B::r(r)?, C::r(r)?, D::r(r)?, E::r(r)?))
    }
}
impl<K: Ser + Ord + Hash + Eq + Copy, V: Ser> Ser for FxHashMap<K, V> {
    fn w(&self, w: &mut W) {
        let mut ks: Vec<&K> = self.keys().collect();
        ks.sort();
        (ks.len() as u64).w(w);
        for k in ks {
            k.w(w);
            self[k].w(w);
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        let n = u64::r(r)? as usize;
        let mut m = FxHashMap::default();
        m.reserve(n + n / 4);
        for _ in 0..n {
            let k = K::r(r)?;
            m.insert(k, V::r(r)?);
        }
        Ok(m)
    }
}
impl<K: Ser + Ord + Hash + Eq + Copy> Ser for FxHashSet<K> {
    fn w(&self, w: &mut W) {
        let mut ks: Vec<&K> = self.iter().collect();
        ks.sort();
        (ks.len() as u64).w(w);
        for k in ks {
            k.w(w);
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        let n = u64::r(r)? as usize;
        let mut m = FxHashSet::default();
        for _ in 0..n {
            m.insert(K::r(r)?);
        }
        Ok(m)
    }
}

/// Struct (de)serialization field by field, in declaration order.
macro_rules! ser_struct {
    ($t:ident { $($f:ident),* $(,)? }) => {
        impl Ser for $t {
            fn w(&self, w: &mut W) {
                $( self.$f.w(w); )*
            }
            fn r(r: &mut R) -> anyhow::Result<Self> {
                Ok($t { $( $f: Ser::r(r)?, )* })
            }
        }
    };
}
ser_struct!(CrStat { n, sum, cnt, last });
ser_struct!(NmStat { n, sum, cnt });
ser_struct!(WStat { sum, cnt });
ser_struct!(Res { rt, r, crash, sold });
ser_struct!(SRes { rt, r, crash });
ser_struct!(BaseRev { creator, nm, r2, buyers });
ser_struct!(TplRev { k, nm, r1, crash, sold });
ser_struct!(ShpRev { k1, k2, r1, crash, buyers });
ser_struct!(CpRev { k, words, r1 });
ser_struct!(Reveal { rt, base, tpl, shp, cp });
ser_struct!(Applied { rt, creator, nm, r2, buyers });
ser_struct!(Tr { rel, ts, recv_ms, seq, is_buy, own, by_creator, sol, tokens, vsr, vtr, fee, user });
ser_struct!(Fingerprint { cu_price, tip_lamports, alt });
ser_struct!(Trade { mint, sol, tokens, is_buy, user, timestamp, vsr, vtr, rsr, rtr, fee_bps, creator_fee_bps });
ser_struct!(Orphan { t, slot, recv_ms, sig, seq });
ser_struct!(Spec { feats, scores, key, shp_key, csh_key, wal, version, model_gen, seen_pushes });
ser_struct!(Decided { feats, scores, buy, buy_raw, wx, cut, tpl_key, shp_key, csh_key, wal, decided_recv_us, trig_slot, immediate });
ser_struct!(Launch { mint, c_slot, t0, creator, name, symbol, uri, recv_us, seq, fp, trades, keys, nm_base, base_hist, name_tpl,
    nm_tpl, cpk, words, cp, wx, decided, spec, version, late01, catchup });

fn heap_vec<T: Ord + Copy>(h: &BinaryHeap<Reverse<T>>) -> Vec<T> {
    let mut v: Vec<T> = h.iter().map(|r| r.0).collect();
    v.sort();
    v
}

/// Writes the engine's state (as of `end_ts`, unix s) to `path` (tmp + rename). Returns the byte count.
pub fn save(e: &Engine, path: &str, end_ts: i64) -> anyhow::Result<usize> {
    let mut w = W(Vec::with_capacity(64 << 20));
    w.0.extend_from_slice(MAGIC);
    end_ts.w(&mut w);
    let h = &e.hist;
    h.cr.w(&mut w);
    h.nm.w(&mut w);
    h.w.w(&mut w);
    h.seen.w(&mut w);
    h.res.w(&mut w);
    h.nseen.w(&mut w);
    h.nres.w(&mut w);
    // pending reveals in pop order ((rt, seq) is unique)
    let mut ready: Vec<&Ready> = h.ready.iter().collect();
    ready.sort_by_key(|r| (r.0.rt, r.1));
    (ready.len() as u64).w(&mut w);
    for r in ready {
        r.0.w(&mut w);
        r.1.w(&mut w);
    }
    h.ring.w(&mut w);
    h.seq.w(&mut w);
    h.seen_pushes.w(&mut w);
    h.recent_keys.w(&mut w);
    h.applied.w(&mut w);
    h.shp_seen.w(&mut w);
    h.shp_res.w(&mut w);
    h.csh_seen.w(&mut w);
    h.csh_res.w(&mut w);
    h.wseen.w(&mut w);
    h.wres.w(&mut w);
    h.wlast.w(&mut w);
    h.sweep_at.w(&mut w);
    h.cp_seen.w(&mut w);
    h.cp_res.w(&mut w);
    h.th_seen.w(&mut w);
    h.th_res.w(&mut w);
    h.wx.w(&mut w);
    h.cp_sweep_at.w(&mut w);
    // engine: launches in flight, queues, orphan trades, recording holes
    let mut ls: Vec<&Key> = e.launches.keys().collect();
    ls.sort();
    (ls.len() as u64).w(&mut w);
    for k in ls {
        e.launches[k].w(&mut w);
    }
    heap_vec(&e.decide_q).w(&mut w);
    heap_vec(&e.final_q).w(&mut w);
    e.orphans.w(&mut w);
    e.orphan_q.w(&mut w);
    e.max_slot.w(&mut w);
    e.clock.w(&mut w);
    e.last_trade_ts.w(&mut w);
    e.holes.w(&mut w);
    e.seq.w(&mut w);
    e.create_seen.w(&mut w);
    e.create_q.w(&mut w);
    w.0.extend_from_slice(b"END2");
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, &w.0).with_context(|| format!("writing {tmp}"))?;
    std::fs::rename(&tmp, path)?;
    Ok(w.0.len())
}

/// Loads a v2 state into a fresh engine (models may already be set). Returns its end (unix s).
pub fn load(e: &mut Engine, data: &[u8]) -> anyhow::Result<i64> {
    let mut r = R { b: data, at: 0 };
    if r.take(8)? != MAGIC {
        bail!("not a v2 state");
    }
    let end_ts = i64::r(&mut r)?;
    let h = &mut e.hist;
    h.cr = Ser::r(&mut r)?;
    h.nm = Ser::r(&mut r)?;
    h.w = Ser::r(&mut r)?;
    h.seen = Ser::r(&mut r)?;
    h.res = Ser::r(&mut r)?;
    h.nseen = Ser::r(&mut r)?;
    h.nres = Ser::r(&mut r)?;
    let n = u64::r(&mut r)? as usize;
    for _ in 0..n {
        let rv = Reveal::r(&mut r)?;
        let seq = u64::r(&mut r)?;
        h.ready.push(Ready(rv, seq));
    }
    h.ring = Ser::r(&mut r)?;
    h.seq = Ser::r(&mut r)?;
    h.seen_pushes = Ser::r(&mut r)?;
    h.recent_keys = Ser::r(&mut r)?;
    h.applied = Ser::r(&mut r)?;
    h.shp_seen = Ser::r(&mut r)?;
    h.shp_res = Ser::r(&mut r)?;
    h.csh_seen = Ser::r(&mut r)?;
    h.csh_res = Ser::r(&mut r)?;
    h.wseen = Ser::r(&mut r)?;
    h.wres = Ser::r(&mut r)?;
    h.wlast = Ser::r(&mut r)?;
    h.sweep_at = Ser::r(&mut r)?;
    h.cp_seen = Ser::r(&mut r)?;
    h.cp_res = Ser::r(&mut r)?;
    h.th_seen = Ser::r(&mut r)?;
    h.th_res = Ser::r(&mut r)?;
    h.wx = Ser::r(&mut r)?;
    h.cp_sweep_at = Ser::r(&mut r)?;
    let n = u64::r(&mut r)? as usize;
    let stale = e.models.is_some();
    for _ in 0..n {
        let mut la = Launch::r(&mut r)?;
        // no output for launches decided before the state's end
        la.catchup = true;
        if stale {
            // speculative scores were made without (or with other) models: recompute at the decision
            if let Some(s) = la.spec.as_mut() {
                s.model_gen = u64::MAX;
            }
        }
        e.launches.insert(la.mint, la);
    }
    for x in Vec::<(u64, u64, Key)>::r(&mut r)? {
        e.decide_q.push(Reverse(x));
    }
    for x in Vec::<(i64, u64, Key)>::r(&mut r)? {
        e.final_q.push(Reverse(x));
    }
    e.orphans = Ser::r(&mut r)?;
    e.orphan_q = Ser::r(&mut r)?;
    e.max_slot = Ser::r(&mut r)?;
    e.clock = Ser::r(&mut r)?;
    e.last_trade_ts = Ser::r(&mut r)?;
    e.holes = Ser::r(&mut r)?;
    e.seq = Ser::r(&mut r)?;
    e.create_seen = Ser::r(&mut r)?;
    e.create_q = Ser::r(&mut r)?;
    if r.take(4)? != b"END2" {
        bail!("state.bin v2: bad trailer");
    }
    Ok(end_ts)
}
