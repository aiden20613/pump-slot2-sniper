//! state.bin v2 ("AIDST002"): the engine's COMPLETE history state at a replay position (normally the end of a UTC
//! day's relay files): creators, names, wallets, template / shape / coarse-shape / repeat-wallet windows, the copy /
//! theme and weather windows, the reveals still pending, and every launch still in flight (trades, decision, queues,
//! orphan trades, recording holes). Loading it and replaying the following relay files gives exactly what one
//! continuous replay gives. Maps are written sorted, so the same state always gives the same bytes.

use crate::engine::*;
use crate::events::{Fingerprint, FpTx, Key, Trade};
use crate::gf::{GfLog, GfRes, NG};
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
/// v2 part of an orphan trade (its recv_us is in the extension section).
impl Ser for Orphan {
    fn w(&self, w: &mut W) {
        self.t.w(w);
        self.slot.w(w);
        self.recv_ms.w(w);
        self.sig.w(w);
        self.seq.w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(Orphan { t: Ser::r(r)?, slot: Ser::r(r)?, recv_ms: Ser::r(r)?, sig: Ser::r(r)?, seq: Ser::r(r)?, recv_us: 0 })
    }
}
ser_struct!(FpTx { k_ix, cu_price, tip, n_tip, alt, n_signers, payer, sig });
ser_struct!(GfRes { rt, slot, seq, r, fd });
ser_struct!(GfLog { gn, j, res, add, key, ts, slot, seq });
impl Ser for [u64; 3] {
    fn w(&self, w: &mut W) {
        for x in self {
            x.w(w);
        }
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok([u64::r(r)?, u64::r(r)?, u64::r(r)?])
    }
}
/// The v2 part holds the first NF0 (60) inputs of a feature array; the rest are in the extension section.
struct F0<'a>(&'a [f64; NF]);
impl Ser for F0<'_> {
    fn w(&self, w: &mut W) {
        for x in &self.0[..NF0] {
            x.w(w);
        }
    }
    fn r(_: &mut R) -> anyhow::Result<Self> {
        unreachable!()
    }
}
fn r_f0(r: &mut R) -> anyhow::Result<[f64; NF]> {
    let mut a = [f64::NAN; NF];
    for x in a[..NF0].iter_mut() {
        *x = f64::r(r)?;
    }
    Ok(a)
}
/// Per-model arrays in a state hold the first NM_STATE models only (base, template, shape, copy): the v2 format predates
/// the ens model, so states stay byte-identical and old states load. Loaded ens entries are NaN / false: states come
/// from --no-models replays (no scores), loaded speculative scores are recomputed when models are set, and launches
/// decided before the state's end are catch-up (no output).
const NM_STATE: usize = 4;
struct Sc<'a, T>(&'a [T; NM]);
impl Ser for Sc<'_, f64> {
    fn w(&self, w: &mut W) {
        for x in &self.0[..NM_STATE] {
            x.w(w);
        }
    }
    fn r(_: &mut R) -> anyhow::Result<Self> {
        unreachable!()
    }
}
impl Ser for Sc<'_, bool> {
    fn w(&self, w: &mut W) {
        for x in &self.0[..NM_STATE] {
            x.w(w);
        }
    }
    fn r(_: &mut R) -> anyhow::Result<Self> {
        unreachable!()
    }
}
fn r_f(r: &mut R) -> anyhow::Result<[f64; NM]> {
    let mut a = [f64::NAN; NM];
    for x in a[..NM_STATE].iter_mut() {
        *x = f64::r(r)?;
    }
    Ok(a)
}
fn r_b(r: &mut R) -> anyhow::Result<[bool; NM]> {
    let mut a = [false; NM];
    for x in a[..NM_STATE].iter_mut() {
        *x = bool::r(r)?;
    }
    Ok(a)
}
impl Ser for Spec {
    fn w(&self, w: &mut W) {
        F0(&self.feats).w(w);
        Sc(&self.scores).w(w);
        self.key.w(w);
        self.shp_key.w(w);
        self.csh_key.w(w);
        self.wal.w(w);
        self.version.w(w);
        self.model_gen.w(w);
        self.seen_pushes.w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(Spec { feats: r_f0(r)?, scores: r_f(r)?, key: Ser::r(r)?, shp_key: Ser::r(r)?, csh_key: Ser::r(r)?, wal: Ser::r(r)?,
                  version: Ser::r(r)?, model_gen: Ser::r(r)?, seen_pushes: Ser::r(r)?, gf_keys: [0; 3], gf_gen: 0 })
    }
}
impl Ser for Decided {
    fn w(&self, w: &mut W) {
        F0(&self.feats).w(w);
        Sc(&self.scores).w(w);
        Sc(&self.buy).w(w);
        Sc(&self.buy_raw).w(w);
        self.wx.w(w);
        Sc(&self.cut).w(w);
        self.tpl_key.w(w);
        self.shp_key.w(w);
        self.csh_key.w(w);
        self.wal.w(w);
        self.decided_recv_us.w(w);
        self.trig_slot.w(w);
        self.immediate.w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(Decided { feats: r_f0(r)?, scores: r_f(r)?, buy: r_b(r)?, buy_raw: r_b(r)?, wx: Ser::r(r)?, cut: r_f(r)?,
                     tpl_key: Ser::r(r)?, shp_key: Ser::r(r)?, csh_key: Ser::r(r)?, wal: Ser::r(r)?,
                     decided_recv_us: Ser::r(r)?, trig_slot: Ser::r(r)?, immediate: Ser::r(r)?, gf_keys: [0; 3], fx_at_dec: false,
                     lay_dec: String::new(), gn_dec: 0 })
    }
}
/// v2 part of a launch in flight (its fingerprint fields are in the extension section).
impl Ser for Launch {
    fn w(&self, w: &mut W) {
        self.mint.w(w);
        self.c_slot.w(w);
        self.t0.w(w);
        self.creator.w(w);
        self.name.w(w);
        self.symbol.w(w);
        self.uri.w(w);
        self.recv_us.w(w);
        self.seq.w(w);
        self.fp.w(w);
        self.trades.w(w);
        self.keys.w(w);
        self.nm_base.w(w);
        self.base_hist.w(w);
        self.name_tpl.w(w);
        self.nm_tpl.w(w);
        self.cpk.w(w);
        self.words.w(w);
        self.cp.w(w);
        self.wx.w(w);
        self.decided.w(w);
        self.spec.w(w);
        self.version.w(w);
        self.late01.w(w);
        self.catchup.w(w);
    }
    fn r(r: &mut R) -> anyhow::Result<Self> {
        Ok(Launch {
            mint: Ser::r(r)?, c_slot: Ser::r(r)?, t0: Ser::r(r)?, creator: Ser::r(r)?, name: Ser::r(r)?, symbol: Ser::r(r)?,
            uri: Ser::r(r)?, recv_us: Ser::r(r)?, seq: Ser::r(r)?, fp: Ser::r(r)?, trades: Ser::r(r)?, keys: Ser::r(r)?,
            nm_base: Ser::r(r)?, base_hist: Ser::r(r)?, name_tpl: Ser::r(r)?, nm_tpl: Ser::r(r)?, cpk: Ser::r(r)?,
            words: Ser::r(r)?, cp: Ser::r(r)?, wx: Ser::r(r)?, decided: Ser::r(r)?, spec: Ser::r(r)?, version: Ser::r(r)?,
            late01: Ser::r(r)?, catchup: Ser::r(r)?, fptx: None, lt: vec![], lay_dirty: false,
        })
    }
}

/// Extension section after v2's END2 (older binaries stop at END2 and ignore it): the fingerprint group windows and
/// the per-launch / per-orphan fields v2 lacks.
pub const EXT_MAGIC: &[u8; 8] = b"FPGF0001";

fn save_ext(e: &Engine, w: &mut W) {
    w.0.extend_from_slice(EXT_MAGIC);
    let g = &e.hist.gf;
    for j in 0..3 {
        g.seen[j].w(w);
        g.res[j].w(w);
    }
    g.log.w(w);
    g.gn.w(w);
    g.sweep_at.w(w);
    let mut ls: Vec<&Key> = e.launches.keys().collect();
    ls.sort();
    for k in ls {
        let la = &e.launches[k];
        la.fptx.w(w);
        la.lt.w(w);
        if let Some(s) = &la.spec {
            for x in &s.feats[GF0..GF0 + NG] {
                x.w(w);
            }
            s.gf_keys.w(w);
            s.gf_gen.w(w);
        }
        if let Some(d) = &la.decided {
            for x in &d.feats[GF0..GF0 + NG] {
                x.w(w);
            }
            d.gf_keys.w(w);
            d.fx_at_dec.w(w);
            d.lay_dec.w(w);
            d.gn_dec.w(w);
        }
    }
    let mut os: Vec<&Key> = e.orphans.keys().collect();
    os.sort();
    for k in os {
        for o in &e.orphans[k] {
            o.recv_us.w(w);
        }
    }
    w.0.extend_from_slice(b"END3");
}

fn load_ext(e: &mut Engine, r: &mut R) -> anyhow::Result<()> {
    if r.take(8)? != EXT_MAGIC {
        bail!("state.bin: unknown extension section");
    }
    let g = &mut e.hist.gf;
    for j in 0..3 {
        g.seen[j] = Ser::r(r)?;
        g.res[j] = Ser::r(r)?;
    }
    g.log = Ser::r(r)?;
    g.gn = Ser::r(r)?;
    g.sweep_at = Ser::r(r)?;
    let mut ls: Vec<Key> = e.launches.keys().copied().collect();
    ls.sort();
    for k in ls {
        let la = e.launches.get_mut(&k).unwrap();
        la.fptx = Ser::r(r)?;
        la.lt = Ser::r(r)?;
        if let Some(s) = la.spec.as_mut() {
            for x in s.feats[GF0..GF0 + NG].iter_mut() {
                *x = f64::r(r)?;
            }
            s.gf_keys = Ser::r(r)?;
            s.gf_gen = Ser::r(r)?;
        }
        if let Some(d) = la.decided.as_mut() {
            for x in d.feats[GF0..GF0 + NG].iter_mut() {
                *x = f64::r(r)?;
            }
            d.gf_keys = Ser::r(r)?;
            d.fx_at_dec = Ser::r(r)?;
            d.lay_dec = Ser::r(r)?;
            d.gn_dec = Ser::r(r)?;
        }
    }
    let mut os: Vec<Key> = e.orphans.keys().copied().collect();
    os.sort();
    for k in os {
        for o in e.orphans.get_mut(&k).unwrap().iter_mut() {
            o.recv_us = u64::r(r)?;
        }
    }
    if r.take(4)? != b"END3" {
        bail!("state.bin: bad extension trailer");
    }
    Ok(())
}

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
    save_ext(e, &mut w);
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
    if r.at < r.b.len() {
        load_ext(e, &mut r)?;
        if r.at != r.b.len() {
            bail!("state.bin: trailing bytes after the extension section");
        }
    } else {
        // a v2 state written before the fp model: no group windows (they fill over the next 6 h), launches in flight
        // without their fingerprint fields
        e.hist.gf_missing = true;
        for la in e.launches.values_mut() {
            la.lt = la.trades.iter().map(|_| (0, u64::MAX / 2, true)).collect();
            la.version += 1; // speculative inputs lack the fp part: recompute
        }
    }
    Ok(end_ts)
}
