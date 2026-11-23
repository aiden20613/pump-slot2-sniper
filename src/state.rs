//! The warm state `learner/export.py` writes (state.bin): the history as of the end of its last facts day.

use crate::engine::{BaseRev, CrStat, History, NmStat, Res, Reveal, SRes, ShpRev, TplRev, WStat};
use crate::events::{Key, from_b58};
use crate::textnorm::name_key;
use anyhow::{Context, bail};

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n).context("state.bin truncated")?;
        self.at += n;
        Ok(s)
    }
    fn i64(&mut self) -> anyhow::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn u64(&mut self) -> anyhow::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn i32(&mut self) -> anyhow::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn f64(&mut self) -> anyhow::Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn u8(&mut self) -> anyhow::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn s(&mut self) -> anyhow::Result<&'a str> {
        let n = self.u32()? as usize;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }
    fn key(&mut self) -> anyhow::Result<Key> {
        let s = self.s()?;
        Ok(from_b58(s).unwrap_or([0u8; 32]))
    }
}

/// Loads a state file of either version into the engine: v2 (AIDST002, the bot's own complete state, see snap.rs)
/// or v1 (AIDST001, the older export's history). Returns the state's end (unix s: the start of the day after LAST).
pub fn load_any(path: &str, e: &mut crate::engine::Engine) -> anyhow::Result<(i64, u32)> {
    let data = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    if data.starts_with(crate::snap::MAGIC) {
        return Ok((crate::snap::load(e, &data).with_context(|| format!("loading {path}"))?, 2));
    }
    Ok((load_v1(path, &data, &mut e.hist)?, 1))
}

/// Loads a v1 state.bin into `h`; returns the state's end (unix seconds: the start of the day after LAST).
fn load_v1(path: &str, data: &[u8], h: &mut History) -> anyhow::Result<i64> {
    let mut r = Rd { b: data, at: 0 };
    if r.take(8)? != b"AIDST001" {
        bail!("{path}: not an aiden state file");
    }
    let end_ts = r.i64()?;
    let n = r.u64()? as usize;
    h.cr.reserve(n + n / 4);
    for _ in 0..n {
        let k = r.key()?;
        let (cn, sum, cnt, last) = (r.u32()?, r.f64()?, r.u32()?, r.i64()?);
        h.cr.insert(k, CrStat { n: cn, sum, cnt, last: if last <= -(1i64 << 61) { i64::MIN } else { last } });
    }
    let n = r.u64()? as usize;
    h.nm.reserve(n + n / 4);
    for _ in 0..n {
        let s = r.s()?;
        let (nn, sum, cnt) = (r.u32()?, r.f64()?, r.u32()?);
        h.nm.insert(name_key(s), NmStat { n: nn, sum, cnt });
    }
    let n = r.u64()? as usize;
    h.w.reserve(n + n / 2);
    for _ in 0..n {
        let k = r.key()?;
        let (sum, cnt) = (r.f64()?, r.u32()?);
        h.w.insert(k, WStat { sum, cnt });
    }
    // base pending (template part comes with the template pending list, same launches in the same order)
    let n = r.u64()? as usize;
    let mut base_pend = Vec::with_capacity(n);
    for _ in 0..n {
        let rt = r.i64()?;
        let creator = r.key()?;
        let nm = name_key(r.s()?);
        let r2 = r.f64()?;
        let nb = r.u32()? as usize;
        let mut buyers = Vec::with_capacity(nb);
        for _ in 0..nb {
            buyers.push(r.key()?);
        }
        base_pend.push((rt, creator, nm, r2, buyers));
    }
    let n = r.u64()? as usize;
    for _ in 0..n {
        let k = (r.i32()?, r.i32()?);
        let t = r.i64()?;
        h.seen.entry(k).or_default().push_back(t);
    }
    let n = r.u64()? as usize;
    for _ in 0..n {
        let k = (r.i32()?, r.i32()?);
        let (rt, ret, crash, sold) = (r.i64()?, r.f64()?, r.u8()? != 0, r.u8()? != 0);
        h.res.entry(k).or_default().push_back(Res { rt, r: ret, crash, sold });
    }
    let n = r.u64()? as usize;
    for _ in 0..n {
        let nm = name_key(r.s()?);
        let t = r.i64()?;
        let c = r.key()?;
        h.nseen.entry(nm).or_default().push_back((t, c));
    }
    let n = r.u64()? as usize;
    for _ in 0..n {
        let nm = name_key(r.s()?);
        let (rt, ret) = (r.i64()?, r.f64()?);
        h.nres.entry(nm).or_default().push_back((rt, ret));
    }
    let n = r.u64()? as usize;
    let mut tpl_pend = Vec::with_capacity(n);
    for _ in 0..n {
        let rt = r.i64()?;
        let k = (r.i32()?, r.i32()?);
        let s = r.s()?;
        let nm = if s.is_empty() { None } else { Some(name_key(s)) };
        let (r1, crash, sold) = (r.f64()?, r.u8()? != 0, r.u8()? != 0);
        tpl_pend.push((rt, k, nm, r1, crash, sold));
    }
    if r.take(4)? != b"END!" {
        bail!("{path}: bad trailer");
    }
    // extension: the shape windows (absent in exports made before the shape model: they then start empty)
    let mut shp_pend = Vec::new();
    if r.b.len() > r.at {
        if r.take(8)? != b"SHP00001" {
            bail!("{path}: unknown extension");
        }
        for (seen, res) in [(&mut h.shp_seen, &mut h.shp_res), (&mut h.csh_seen, &mut h.csh_res)] {
            let n = r.u64()? as usize;
            for _ in 0..n {
                let k = (r.i32()?, r.i32()?);
                let t = r.i64()?;
                seen.entry(k).or_default().push_back(t);
            }
            let n = r.u64()? as usize;
            for _ in 0..n {
                let k = (r.i32()?, r.i32()?);
                let (rt, ret, crash) = (r.i64()?, r.f64()?, r.u8()? != 0);
                res.entry(k).or_default().push_back(SRes { rt, r: ret, crash });
            }
        }
        let n = r.u64()? as usize;
        for _ in 0..n {
            let k = r.key()?;
            let t = r.i64()?;
            h.wseen.entry(k).or_default().push_back(t);
        }
        let n = r.u64()? as usize;
        for _ in 0..n {
            let k = r.key()?;
            let (rt, ret, crash) = (r.i64()?, r.f64()?, r.u8()? != 0);
            h.wres.entry(k).or_default().push_back(SRes { rt, r: ret, crash });
        }
        let n = r.u64()? as usize;
        for _ in 0..n {
            let rt = r.i64()?;
            let k1 = (r.i32()?, r.i32()?);
            let k2 = (r.i32()?, r.i32()?);
            let r1 = r.f64()?;
            let nb = r.u32()? as usize;
            let mut buyers = Vec::with_capacity(nb);
            for _ in 0..nb {
                buyers.push(r.key()?);
            }
            shp_pend.push((rt, ShpRev { k1, k2, r1, crash: r1 < -0.4, buyers }));
        }
        if r.take(4)? != b"END!" {
            bail!("{path}: bad extension trailer");
        }
    }
    // Applied independently (the base list can hold launches the template list doesn't, and ties may differ).
    for (rt, creator, nm, r2, buyers) in base_pend {
        h.push_ready(Reveal { rt, base: Some(BaseRev { creator, nm, r2, buyers }), tpl: None, shp: None, cp: None });
    }
    for (rt, k, nmt, r1, crash, sold) in tpl_pend {
        h.push_ready(Reveal { rt, base: None, tpl: Some(TplRev { k, nm: nmt, r1, crash, sold }), shp: None, cp: None });
    }
    for (rt, sp) in shp_pend {
        h.push_ready(Reveal { rt, base: None, tpl: None, shp: Some(sp), cp: None });
    }
    Ok(end_ts)
}
