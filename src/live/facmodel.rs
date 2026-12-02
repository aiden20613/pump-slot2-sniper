//! The factory detector (FAC_MODEL; research/factory det.py variant 'busy_full', seed 1; nightly learner/fac_daily.py):
//! P(factory rug) of an F1 pick at its decision (end of slot 1, td = t0 + 1). Veto: skip the buy if P >= FAC_MODEL_THRESHOLD.
//!
//! Inputs (fac.json `features`, 160): fp's 81 + F1's 16 fast + F1 score s + margin (s - q98 cutoff) + the 61 below, computed
//! causally exactly as the research's scripts (learner/fac/: traces.py, feats2.py, labels.py):
//!   29 slot-1 traces + c_w_known  from the feed's logsNotification lines (TradeEvents read like the research's regex: every
//!                                 `Program data: vdt/007m..` of a successful tx, n_te = their number in the tx, outer = the
//!                                 first `invoke [1]` program) and the create's full-transaction line (fee, transfers, Jito
//!                                 tips, compute budget, keys, lookup tables, creator's balance, fee payer);
//!   31 new inputs                 early wallets' factory history (fw_*), wallet-pair co-occurrence (pr_*), market factory
//!                                 share (mk_*), name/symbol factory memory (nmf_/syf_), multi-wallet buys (mb_*), payer.
//! A past launch's result shows at vis = t0 + 2 + secs (rug, ret < -0.4) or t0 + 150 (else), never for gap launches; its
//! factory label (study types F1/F2/U of labels.py) is computed online from its own trades when its result arrives.
//! `FacIdx` has its own rug tracker (rugmem.rs, the engine's exit rule) so the live bot and f1-replay compute the same.
//! History before the feed window: fac_state.bin (learner/fac/fac_state.py: per wallet / wallet pair counts as of the
//! state's `until`, plus the launches whose result shows after it); everything from `until` on is counted live.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use anyhow::{Context, bail};
use base64::Engine as _;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use memchr::memmem;
use rustc_hash::{FxHashMap, FxHashSet};
use sha2::{Digest, Sha256};

use crate::engine::{FEATURES, NF};
use crate::events::Key;
use crate::ev::{CreateEv, Ev};
use crate::f1::{FAST, NFAST};
use crate::line::{Kind, Line};
use crate::model::Model;
use crate::rugmem::{RUG_RET, RugMem, fold};

pub const NFI: usize = 61;
/// research wf.py TRALL (29) + c_w_known + feats2.py's 31 columns
pub const FI: [&str; NFI] = [
    "c_multi_te_share", "c_max_te_tx", "c_n_wallets_shared_tx", "c_buys_per_wallet01", "c_n_buy_tx01", "pk_rugsh6h",
    "c_fee_sol", "x_n_xfers", "c_no_xfer_create", "x_jito_tip", "x_cu_price", "x_cu_limit", "nt_rugsh6h",
    "c_w_prev_rugshare", "c_w_with_rug", "c_w_known_share", "c_w_prev_rugs", "c_w_prev_launches",
    "c_b01_round", "x_cu", "c_ata_first_share", "c_cb_first_share", "c_b01_top_share", "c_b01_med", "c_b01_n_ge1",
    "c_creator_left_sol", "c_creator_pre_sol", "x_n_keys", "x_alt",
    "c_w_known",
    "mk_fac15", "mk_rug15", "mk_fac60", "mk_rug60", "mk_facn60", "nmf_n60", "nmf_since", "syf_n60", "syf_since",
    "mb_wallets", "mb_ntx", "mb_wallet_share", "mb_sol_share", "mb_outer_id", "mb_outer_fac6h", "mb_outer_n6h",
    "fw_known", "fw_frugs", "fw_with_frug", "fw_frugshare", "fw_orugshare",
    "pr_npairs", "pr_seen", "pr_seen_share", "pr_max", "pr_fac", "pr_fac_share", "pr_fac_max", "pr_wal_share", "pr_fac_wal_share",
    "x_payer_is_creator",
];
fn fi(name: &str) -> usize {
    FI.iter().position(|x| *x == name).unwrap()
}

const ATA: &str = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL";
const CB: &str = "ComputeBudget111111111111111111111111111111";
const WSOL_S: &str = "So11111111111111111111111111111111111111112";
const JITO: [&str; 8] = [
    "96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5", "HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe", "Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY",
    "ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49", "DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh", "ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt",
    "DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL", "3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT",
];
/// labels.vis of a non-rug result, and how long a launch's trades are read for its label (xr.py: ets - ts <= 150)
const REVEAL_S: i64 = 150;
/// the window inputs look back 6 h (pk/nt/mb_outer 21600 s, since <= 360 min)
const WIN_S: f64 = 21_600.0 + 900.0;
const B64: GeneralPurpose = GeneralPurpose::new(&base64::alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent).with_decode_allow_trailing_bits(true));

pub fn wkey(k: &Key) -> u64 {
    u64::from_le_bytes(k[..8].try_into().unwrap())
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
/// unordered wallet-pair key (fac_state.py pkey)
pub fn pkey(a: u64, b: u64) -> u64 {
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    mix(a ^ mix(b.wrapping_add(0x9e3779b97f4a7c15)))
}
fn h64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &c in b {
        h ^= c as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ------------------------------------------------------------------------------------------------------------ model
pub struct FacModel {
    model: Model,
    idx: Vec<usize>,
    pub threshold: f64,
    pub model_day: String,
    pub trading_day: String,
    pub train_rows: u64,
    pub sha256: String,
    pub n_features: usize,
    pub state_until: i64,
    /// program -> (research id, launches with it as the multi-buy program in the training data)
    pub programs: FxHashMap<String, (u32, u64)>,
}

impl FacModel {
    /// DIR/fac.json + DIR/fac.txt (sha256 checked; LightGBM binary objective, sigmoid applied here) + DIR/fac_state.bin.
    pub fn load(dir: &str) -> anyhow::Result<(FacModel, FacState)> {
        let js = std::fs::read_to_string(format!("{dir}/fac.json")).with_context(|| format!("{dir}/fac.json"))?;
        let v: serde_json::Value = serde_json::from_str(&js).context("fac.json")?;
        let file = v["file"].as_str().unwrap_or("fac.txt");
        let bytes = std::fs::read(format!("{dir}/{file}")).with_context(|| format!("{dir}/{file}"))?;
        let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        if v["sha256"].as_str() != Some(sha.as_str()) {
            bail!("{dir}/{file}'s sha256 is not fac.json's (being replaced?)");
        }
        let text = std::str::from_utf8(&bytes)?;
        if !text.lines().any(|l| l.starts_with("objective=binary")) {
            bail!("fac.txt: not a binary model");
        }
        let text: String = text.lines().map(|l| if l.starts_with("objective=") { "objective=regression" } else { l }).collect::<Vec<_>>().join("\n");
        let model = Model::parse(&text)?;
        let feats: Vec<String> = v["features"].as_array().context("features")?.iter()
            .map(|x| x.as_str().map(str::to_string).context("feature name")).collect::<anyhow::Result<_>>()?;
        if model.feature_names != feats {
            bail!("fac.txt's feature names are not fac.json's");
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
            } else if let Some(k) = FI.iter().position(|x| x == f) {
                NF + NFAST + 2 + k
            } else {
                bail!("factory model input {f}: unknown");
            });
        }
        let sfile = v["state_file"].as_str().unwrap_or("fac_state.bin");
        let sb = std::fs::read(format!("{dir}/{sfile}")).with_context(|| format!("{dir}/{sfile}"))?;
        let ssha: String = Sha256::digest(&sb).iter().map(|b| format!("{b:02x}")).collect();
        if v["state_sha256"].as_str() != Some(ssha.as_str()) {
            bail!("{dir}/{sfile}'s sha256 is not fac.json's (being replaced?)");
        }
        let state = FacState::parse(&sb)?;
        let until = v["state_until"].as_i64().unwrap_or(0);
        if state.until != until {
            bail!("{sfile}: until {} is not fac.json's {until}", state.until);
        }
        let mut programs = FxHashMap::default();
        if let Some(o) = v["programs"].as_object() {
            for (k, x) in o {
                programs.insert(k.clone(), (x[0].as_u64().unwrap_or(0) as u32, x[1].as_u64().unwrap_or(0)));
            }
        }
        Ok((FacModel {
            model, n_features: idx.len(), idx, threshold: v["threshold"].as_f64().unwrap_or(0.3),
            model_day: v["model_day"].as_str().unwrap_or("").into(), trading_day: v["trading_day"].as_str().unwrap_or("").into(),
            train_rows: v["train_rows"].as_u64().unwrap_or(0), sha256: sha, state_until: until, programs,
        }, state))
    }

    pub fn mtime(dir: &str) -> Option<std::time::SystemTime> {
        std::fs::metadata(format!("{dir}/fac.json")).and_then(|m| m.modified()).ok()
    }

    /// The research trained on a float32 matrix: every input is rounded to f32 first (as LightGBM reads float32 data).
    pub fn p(&self, feats: &[f64; NF], fast: &[f64; NFAST], s: f64, margin: f64, x: &[f64; NFI]) -> f64 {
        let v: Vec<f64> = self.idx.iter().map(|&i| {
            let r = if i < NF { feats[i] } else if i < NF + NFAST { fast[i - NF] } else if i == NF + NFAST { s } else if i == NF + NFAST + 1 { margin } else { x[i - NF - NFAST - 2] };
            r as f32 as f64
        }).collect();
        crate::rugmodel::sigmoid(self.model.predict(&v))
    }
}

/// The veto rule: skip when P(factory) >= threshold.
pub fn veto(p: f64, threshold: f64) -> Option<String> {
    (p.is_finite() && p >= threshold).then(|| format!("factory model: P {p:.2} >= {threshold:.2}"))
}

// ------------------------------------------------------------------------------------------------------------ state
pub struct TailEnt {
    pub ts: i64,
    pub vis: f64,
    pub rug: bool,
    pub fac: bool,
    pub wallets: Vec<u64>,
}

#[derive(Default)]
pub struct FacState {
    pub until: i64,
    wkeys: Vec<u64>,
    wcnt: Vec<[u32; 4]>,
    pkeys: Vec<u64>,
    pcnt: Vec<[u32; 2]>,
    pub tail: Vec<TailEnt>,
}

impl FacState {
    pub fn parse(b: &[u8]) -> anyhow::Result<FacState> {
        let mut o = 0usize;
        let mut take = |n: usize| -> anyhow::Result<&[u8]> {
            let s = b.get(o..o + n).context("fac_state.bin: truncated")?;
            o += n;
            Ok(s)
        };
        if take(8)? != b"FACST001" {
            bail!("fac_state.bin: bad magic");
        }
        let until = i64::from_le_bytes(take(8)?.try_into()?);
        let nw = u64::from_le_bytes(take(8)?.try_into()?) as usize;
        let np = u64::from_le_bytes(take(8)?.try_into()?) as usize;
        let nt = u64::from_le_bytes(take(8)?.try_into()?) as usize;
        let u64s = |s: &[u8]| s.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<u64>>();
        let u32s = |s: &[u8]| s.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<u32>>();
        let wkeys = u64s(take(nw * 8)?);
        let wc = u32s(take(nw * 16)?);
        let pkeys = u64s(take(np * 8)?);
        let pc = u32s(take(np * 8)?);
        let mut tail = Vec::with_capacity(nt);
        for _ in 0..nt {
            let ts = i64::from_le_bytes(take(8)?.try_into()?);
            let vis = f64::from_le_bytes(take(8)?.try_into()?);
            let f = take(2)?;
            let (rug, fac) = (f[0] != 0, f[1] != 0);
            let n = u32::from_le_bytes(take(4)?.try_into()?) as usize;
            let wallets = u64s(take(n * 8)?);
            tail.push(TailEnt { ts, vis, rug, fac, wallets });
        }
        if o != b.len() {
            bail!("fac_state.bin: {} trailing bytes", b.len() - o);
        }
        if !wkeys.windows(2).all(|w| w[0] < w[1]) || !pkeys.windows(2).all(|w| w[0] < w[1]) {
            bail!("fac_state.bin: keys not sorted");
        }
        Ok(FacState {
            until, wkeys, wcnt: wc.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect(), pkeys,
            pcnt: pc.chunks_exact(2).map(|c| [c[0], c[1]]).collect(), tail,
        })
    }
    fn wallet(&self, w: u64) -> [u32; 4] {
        self.wkeys.binary_search(&w).map_or([0; 4], |i| self.wcnt[i])
    }
    fn pair(&self, p: u64) -> [u32; 2] {
        self.pkeys.binary_search(&p).map_or([0; 2], |i| self.pcnt[i])
    }
    pub fn sizes(&self) -> (usize, usize, usize) {
        (self.wkeys.len(), self.pkeys.len(), self.tail.len())
    }
}

// ------------------------------------------------------------------------------------------------------------ feed read
/// One TradeEvent of a logs line, as the research's regex reads it.
#[derive(Clone, Copy, Debug)]
pub struct Te {
    pub mint: Key,
    pub sol: u64,
    pub is_buy: bool,
    pub user: Key,
    pub ets: i64,
    pub vsr: u64,
    pub vtr: u64,
    pub ei: u32,
}

/// tx.py / xr.py: `logsNotification` in the first 2000 bytes, `"err":null`, every `Program data: vdt/007m` + 36 base64
/// characters + more (in line order, ei = its index), the first `"Program X invoke [1]"` (the outer program).
pub fn read_logs(l: &[u8], out: &mut Vec<Te>) -> Option<String> {
    out.clear();
    if memmem::find(&l[..l.len().min(2000)], b"logsNotification").is_none() || memmem::find(l, b"\"err\":null").is_none() {
        return None;
    }
    const P: &[u8] = b"Program data: vdt/007m";
    let is_b = |c: u8| c.is_ascii_alphanumeric() || c == b'+' || c == b'/';
    let mut i = 0usize;
    let mut ei = 0u32;
    let mut buf = Vec::with_capacity(256);
    while let Some(k) = memmem::find(&l[i..], P) {
        let s = i + k + 14; // the captured group starts at vdt/007m
        let mut j = s + 8;
        while j < l.len() && j < s + 8 + 36 && is_b(l[j]) {
            j += 1;
        }
        if j < s + 8 + 36 {
            i = s + 8;
            continue;
        }
        while j < l.len() && (is_b(l[j]) || l[j] == b'=') {
            j += 1;
        }
        let p = &l[s..j];
        let e = ei;
        ei += 1;
        i = j;
        buf.clear();
        if B64.decode_vec(p, &mut buf).is_err() || buf.len() < 129 {
            continue;
        }
        let d = &buf;
        let u = |o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
        out.push(Te {
            mint: d[8..40].try_into().unwrap(), sol: u(40), is_buy: d[56] != 0, user: d[57..89].try_into().unwrap(),
            ets: u(89) as i64, vsr: u(97), vtr: u(105), ei: e,
        });
    }
    // n_te counts every match (also ones that didn't decode): stored in each Te's caller via `ei` total
    let n = ei;
    for t in out.iter_mut() {
        t.ei |= n << 16;
    }
    const INV: &[u8] = b"\"Program ";
    let mut i = 0usize;
    while let Some(k) = memmem::find(&l[i..], INV) {
        let s = i + k + INV.len();
        let mut j = s;
        while j < l.len() && j - s <= 44 && l[j].is_ascii_alphanumeric() {
            j += 1;
        }
        if (32..=44).contains(&(j - s)) && l[j..].starts_with(b" invoke [1]\"") {
            return Some(String::from_utf8_lossy(&l[s..j]).into_owned());
        }
        i = s;
    }
    Some(String::new())
}

/// rx.py ctx_facts: the create transaction's facts the inputs use.
#[derive(Clone, Debug, Default)]
pub struct Ctx {
    pub mint: String,
    pub payer: String,
    pub n_keys: f64,
    pub alt_n: f64,
    pub cu_limit: f64,
    pub cu_price: f64,
    pub tips: f64,
    pub n_xfers: f64,
    pub fee: f64,
    pub cu: f64,
    /// signer -> pre balance (lamports)
    pub bal: Vec<(String, f64)>,
}

pub fn read_ctx(raw: &[u8]) -> Option<Ctx> {
    use sonic_rs::{JsonContainerTrait, JsonValueTrait};
    let v = sonic_rs::from_slice::<sonic_rs::Value>(raw).ok()?;
    let r = v.pointer(&["params", "result"])?;
    let tx = r.get("transaction")?;
    let msg = tx.pointer(&["transaction", "message"])?;
    let meta = tx.get("meta");
    let ak = msg.get("accountKeys")?.as_array()?;
    let keys: Vec<&str> = ak.iter().map(|a| a.get("pubkey").and_then(|x| x.as_str()).unwrap_or("")).collect();
    let mut c = Ctx { payer: keys.first().map(|x| x.to_string())?, n_keys: keys.len() as f64, ..Default::default() };
    c.alt_n = ak.iter().filter(|a| a.get("source").and_then(|x| x.as_str()) == Some("lookupTable")).count() as f64;
    let (mut lim, mut px, mut tips, mut ntips, mut xf) = (f64::NAN, f64::NAN, 0.0, 0, 0);
    if let Some(ixs) = msg.get("instructions").and_then(|x| x.as_array()) {
        for i in ixs.iter() {
            if i.get("programId").and_then(|x| x.as_str()) == Some(CB) {
                if let Ok(b) = bs58::decode(i.get("data").and_then(|x| x.as_str()).unwrap_or("")).into_vec() {
                    if b.first() == Some(&2) && b.len() >= 5 {
                        lim = u32::from_le_bytes(b[1..5].try_into().unwrap()) as f64;
                    } else if b.first() == Some(&3) && b.len() >= 9 {
                        px = u64::from_le_bytes(b[1..9].try_into().unwrap()) as f64;
                    }
                }
            }
            if let Some(p) = i.get("parsed").filter(|p| p.is_object()) {
                if i.get("program").and_then(|x| x.as_str()) == Some("system") && p.get("type").and_then(|x| x.as_str()) == Some("transfer") {
                    xf += 1;
                    let inf = p.get("info");
                    let dst = inf.and_then(|x| x.get("destination")).and_then(|x| x.as_str()).unwrap_or("");
                    if JITO.contains(&dst) {
                        tips += inf.and_then(|x| x.get("lamports")).and_then(|x| x.as_f64()).unwrap_or(0.0);
                        ntips += 1;
                    }
                }
            }
        }
    }
    let _ = ntips;
    c.cu_limit = lim;
    c.cu_price = px;
    c.tips = tips;
    c.n_xfers = xf as f64;
    let meta = meta.filter(|m| m.is_object());
    c.fee = meta.and_then(|m| m.get("fee")).and_then(|x| x.as_f64()).unwrap_or(f64::NAN);
    c.cu = meta.and_then(|m| m.get("computeUnitsConsumed")).and_then(|x| x.as_f64()).unwrap_or(f64::NAN);
    let mut mint = None;
    if let Some(pb) = meta.and_then(|m| m.get("postTokenBalances")).and_then(|x| x.as_array()) {
        for b in pb.iter() {
            let m = b.get("mint").and_then(|x| x.as_str()).unwrap_or("");
            if m != WSOL_S {
                mint = Some(m.to_string());
                break;
            }
        }
    }
    c.mint = mint.filter(|m| !m.is_empty())?;
    if let Some(pre) = meta.and_then(|m| m.get("preBalances")).and_then(|x| x.as_array()) {
        for (k, a) in ak.iter().enumerate() {
            if k < pre.len() && a.get("signer").and_then(|x| x.as_bool()) == Some(true) {
                c.bal.push((keys[k].to_string(), pre.get(k).and_then(|x| x.as_f64()).unwrap_or(f64::NAN)));
            }
        }
    }
    Some(c)
}

// ------------------------------------------------------------------------------------------------------------ labels
/// One trade of a launch for its label (xr.py rugs rows).
#[derive(Clone, Copy, Debug)]
pub struct LTr {
    pub user: u64,
    pub is_buy: bool,
    pub slot: u64,
    pub recv: u64,
    pub ei: u32,
    pub sol: f64,
    pub t: i64,
    pub px: f64,
}

/// labels.py type2 of a rug launch: 'F1', 'F2', 'D', 'S', 'U', 'O' (factory = F1, F2, U).
pub fn rug_type(trs: &[LTr], creator: u64, c_slot: u64) -> &'static str {
    let mut v: Vec<LTr> = trs.to_vec();
    v.sort_by(|a, b| (a.slot, a.recv, a.ei).cmp(&(b.slot, b.recv, b.ei)));
    let nan = f64::NAN;
    // role (creator / unbought / b01 / b2 / late) and role2 (dev / unb / s01 / late) by each wallet's first trade
    let mut role: FxHashMap<u64, (u8, u8)> = FxHashMap::default();
    for t in &v {
        let r = t.slot.saturating_sub(c_slot);
        role.entry(t.user).or_insert(if t.user == creator {
            (0, 0)
        } else if !t.is_buy {
            (1, 1)
        } else if r <= 1 {
            (2, 2)
        } else if r == 2 {
            (3, 3)
        } else {
            (4, 3)
        });
    }
    let rel = |t: &LTr| t.slot as i64 - c_slot as i64;
    let (mut h_cr, mut h_b, mut h_u, mut trig_share, mut crew_sellers) = (nan, nan, nan, nan, f64::NAN);
    let pre: Vec<&LTr> = v.iter().filter(|t| rel(t) <= 2).collect();
    if let Some(pe) = pre.last().map(|t| t.px) {
        if let Some(k) = v.iter().find(|t| rel(t) > 2 && t.t <= 120 && t.px / pe <= 0.8) {
            let cs = k.slot;
            let win = |t: &LTr| !t.is_buy && t.slot + 3 >= cs && t.slot <= cs;
            let tot: f64 = v.iter().filter(|t| win(t)).map(|t| t.sol).sum();
            let part = |r: u8| -> f64 {
                if tot > 0.0 { v.iter().filter(|t| win(t) && role[&t.user].0 == r).map(|t| t.sol).sum::<f64>() / tot } else { nan }
            };
            h_cr = part(0);
            h_b = part(2);
            h_u = part(1);
            let ts_: f64 = v.iter().filter(|t| !t.is_buy && t.slot == cs).map(|t| t.sol).sum();
            trig_share = if tot != 0.0 { ts_ / tot } else { nan };
            let crew: FxHashSet<u64> = v.iter().filter(|t| !t.is_buy && t.slot == cs && role[&t.user].1 <= 2).map(|t| t.user).collect();
            crew_sellers = crew.len() as f64;
        }
    }
    // typ(): Python's `x or 0` keeps NaN (NaN is truthy)
    let or0 = |x: f64| if x == 0.0 { 0.0 } else { x };
    let coord = !crew_sellers.is_nan() && crew_sellers >= 3.0 && trig_share >= 0.6;
    let (u, dv, b) = (or0(h_u), or0(h_cr), or0(h_b));
    let crew = dv + b + u;
    if coord && crew >= 0.7 && u >= 0.3 {
        "F1"
    } else if coord && crew >= 0.7 {
        "F2"
    } else if dv >= 0.5 {
        "D"
    } else if b >= 0.5 {
        "S"
    } else if u >= 0.5 {
        "U"
    } else {
        "O"
    }
}
pub fn is_factory_type(t: &str) -> bool {
    matches!(t, "F1" | "F2" | "U")
}

// ------------------------------------------------------------------------------------------------------------ index
/// A slot 0-1 non-creator buy (traces.py / feats2.py B rows).
#[derive(Clone, Debug)]
struct BRow {
    user: u64,
    sig: u64,
    n_te: u32,
    sol: f64,
    outer: u32,
}

/// A launch in flight (its first ~5 min).
struct Live {
    seq: u64,
    ts: i64,
    c_slot: u64,
    creator: u64,
    k_nm: String,
    k_sy: String,
    seen: FxHashSet<u64>,
    trades: Vec<LTr>,
    b: Vec<BRow>,
    ctx: Option<Ctx>,
    resolved: bool,
    /// f1fix: every slot 0-1 buy (wallet, SOL, is the creator) in arrival order (build_new.py's TR rows)
    nb: Vec<(u64, f64, bool)>,
    /// the creator's slot 0-1 buys as the engine counts dev_sol (every copy of a trade once, logs AND full-tx lines)
    dev_keys: Vec<u64>,
    dev_lam: u64,
}

/// Every launch since the window / history start: what the long histories and the window inputs need.
struct OEnt {
    mint: Key,
    ts: i64,
    /// from the state's tail (ts < until, result after it): only its reveal counts
    tail: bool,
    /// replaced by a newer state
    dead: bool,
    /// W01: slot 0-1 non-creator buyer wallets, first appearance order
    wallets: Vec<u64>,
    vis: f64,
    rug: bool,
    fac: bool,
    revealed: bool,
    pk: bool,
    nt: bool,
    prog: u32,
    keys: Option<Box<(String, String)>>,
    /// f1fix amount memory: the engine's dev_sol as decided (else the creator's own slot 0-1 buys) and the largest
    /// non-creator slot 0-1 buy trade (NaN: none)
    dev: Option<f64>,
    dev_own: f64,
    tb: f64,
}

/// A visible result for the window inputs.
struct Rev {
    vis: f64,
    rug: bool,
    fac: bool,
    pk: bool,
    nt: bool,
    prog: u32,
    keys: Option<Box<(String, String)>>,
}

const NOPROG: u32 = u32::MAX;

pub struct FacIdx {
    pub tracker: RugMem,
    live: FxHashMap<Key, Live>,
    live_q: VecDeque<(i64, Key)>,
    seen_mints: FxHashMap<Key, i64>,
    seen_q: VecDeque<(i64, Key)>,
    ctx_wait: FxHashMap<String, (i64, Ctx)>,
    ctx_q: VecDeque<(i64, String)>,
    ents: VecDeque<OEnt>,
    base: u64,
    pend: BinaryHeap<Reverse<(u64, u64)>>,
    /// counted reveals of the last 10 min (a query subtracts those at or after its td)
    revd: VecDeque<u64>,
    revs: VecDeque<Rev>,
    wc: FxHashMap<u64, [u32; 4]>,
    pc: FxHashMap<u64, [u32; 2]>,
    progs: FxHashMap<String, u32>,
    prog_names: Vec<String>,
    prog_live: Vec<u64>,
    new_prog_ids: FxHashMap<u32, u32>,
    state: Option<FacState>,
    pub until: i64,
    hist_progs: FxHashMap<String, (u32, u64)>,
    pub clock: i64,
    tes: Vec<Te>,
    pub lines: u64,
    pub launches: u64,
    pub labelled_factory: u64,
    pub revealed: u64,
    /// parity checks (f1-replay, env FAC_DEBUG_REVEALS=FILE): every launch's result as revealed
    pub debug: Option<std::io::BufWriter<std::fs::File>>,
}

impl Default for FacIdx {
    fn default() -> Self {
        let mut t = RugMem::default();
        t.fast = Some(Default::default());
        t.keep_results = true;
        FacIdx {
            tracker: t, live: Default::default(), live_q: VecDeque::new(), seen_mints: Default::default(), seen_q: VecDeque::new(),
            ctx_wait: Default::default(), ctx_q: VecDeque::new(), ents: VecDeque::new(), base: 0, pend: BinaryHeap::new(),
            revd: VecDeque::new(), revs: VecDeque::new(), wc: Default::default(), pc: Default::default(), progs: Default::default(),
            prog_names: Vec::new(), prog_live: Vec::new(), new_prog_ids: Default::default(), state: None, until: i64::MAX,
            hist_progs: Default::default(), clock: 0, tes: Vec::new(), lines: 0, launches: 0, labelled_factory: 0, revealed: 0,
            debug: None,
        }
    }
}

/// order-preserving u64 key of an f64 (heap order of visible times)
fn fkey(f: f64) -> u64 {
    let b = f.to_bits();
    if f.is_sign_negative() { !b } else { b | (1 << 63) }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 { f64::NAN } else if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// traces.py packed / amtcu inputs of B rows: (c_multi_te_share, c_max_te_tx, c_n_wallets_shared_tx, c_buys_per_wallet01,
/// c_n_buy_tx01, c_b01_round, c_b01_top_share, c_b01_med, c_b01_n_ge1, wallets in first-appearance order)
fn traces_b(b: &[BRow]) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, Vec<u64>) {
    let nan = f64::NAN;
    if b.is_empty() {
        return (nan, nan, nan, nan, nan, nan, nan, nan, nan, Vec::new());
    }
    let mut users: Vec<u64> = Vec::new();
    let mut per: Vec<f64> = Vec::new();
    for r in b {
        match users.iter().position(|u| *u == r.user) {
            Some(i) => per[i] += r.sol,
            None => {
                users.push(r.user);
                per.push(r.sol);
            }
        }
    }
    let tot: f64 = b.iter().map(|r| r.sol).sum();
    let multi = if tot <= 0.0 { nan } else { b.iter().filter(|r| r.n_te >= 2).map(|r| r.sol).sum::<f64>() / tot.max(1e-12) };
    let max_te = b.iter().map(|r| r.n_te).max().unwrap() as f64;
    let mut sigs: Vec<u64> = b.iter().map(|r| r.sig).collect();
    sigs.sort_unstable();
    sigs.dedup();
    let shared = sigs.iter().map(|s| {
        let mut u: Vec<u64> = b.iter().filter(|r| r.sig == *s).map(|r| r.user).collect();
        u.sort_unstable();
        u.dedup();
        u.len()
    }).max().unwrap() as f64;
    let round = b.iter().filter(|r| {
        let y = ((r.sol * 100.0) * 1e6).round_ties_even() / 1e6;
        y % 1.0 == 0.0
    }).count() as f64 / b.len() as f64;
    let psum: f64 = per.iter().sum();
    let top = per.iter().cloned().fold(f64::NEG_INFINITY, f64::max) / psum;
    let ge1 = per.iter().filter(|x| **x >= 1.0).count() as f64;
    let med = median(&mut per.clone());
    (multi, max_te, shared, b.len() as f64 / users.len() as f64, sigs.len() as f64, round, top, med, ge1, users)
}

/// feats2.py: the multi-wallet buy txs (>= 2 distinct buyer wallets in one tx) and their most frequent outer program.
fn multi_rows(b: &[BRow]) -> Vec<&BRow> {
    let mut by: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
    for r in b {
        let v = by.entry(r.sig).or_default();
        if !v.contains(&r.user) {
            v.push(r.user);
        }
    }
    b.iter().filter(|r| by[&r.sig].len() >= 2).collect()
}
fn top_prog(b: &[BRow]) -> u32 {
    let m = multi_rows(b);
    let mut cnt: Vec<(u32, u32)> = Vec::new();
    for r in &m {
        match cnt.iter_mut().find(|c| c.0 == r.outer) {
            Some(c) => c.1 += 1,
            None => cnt.push((r.outer, 1)),
        }
    }
    if cnt.is_empty() {
        return NOPROG;
    }
    cnt[top_index(&cnt.iter().map(|c| c.1).collect::<Vec<u32>>())].0
}

static TIES: std::sync::LazyLock<FxHashMap<(u8, u32), u8>> =
    std::sync::LazyLock::new(|| crate::fac_ties::TIES.iter().map(|&(n, k, w)| ((n, k), w)).collect());

/// `value_counts().index[0]` of values whose counts (first-appearance order) are `c`: the largest count; on a tie,
/// numpy's (AVX-512, not stable for 4+ values) argsort decides: fac_ties.rs (learner/fac/gen_ties.py) lists every
/// pattern of 4..7 values where that isn't the first maximum.
fn top_index(c: &[u32]) -> usize {
    let mx = *c.iter().max().unwrap();
    let first = c.iter().position(|x| *x == mx).unwrap();
    let n = c.len();
    if c.iter().filter(|x| **x == mx).count() < 2 || !(4..=7).contains(&n) {
        return first;
    }
    let mut vals: Vec<u32> = c.to_vec();
    vals.sort_unstable();
    vals.dedup();
    let key = c.iter().fold(0u32, |k, x| k * 8 + vals.iter().position(|v| v == x).unwrap() as u32);
    TIES.get(&(n as u8, key)).map_or(first, |&w| w as usize)
}

impl FacIdx {
    pub fn sizes(&self) -> serde_json::Value {
        let (w, p, t) = self.state.as_ref().map_or((0, 0, 0), |s| s.sizes());
        serde_json::json!({"history_wallets": w, "history_pairs": p, "history_tail": t, "until": self.until,
            "launches_indexed": self.ents.len(), "live_wallets": self.wc.len(), "live_pairs": self.pc.len(),
            "window_results": self.revs.len(), "in_flight": self.live.len(), "factory_labelled": self.labelled_factory})
    }

    fn ent(&self, s: u64) -> Option<&OEnt> {
        if s < self.base { None } else { self.ents.get((s - self.base) as usize) }
    }

    fn prog_id(&mut self, name: &str) -> u32 {
        if let Some(&i) = self.progs.get(name) {
            return i;
        }
        let i = self.prog_names.len() as u32;
        self.progs.insert(name.to_string(), i);
        self.prog_names.push(name.to_string());
        self.prog_live.push(0);
        i
    }

    /// The earliest feed time (unix s) the index needs at start: the history state's `until` (counted live from there)
    /// and the 6 h windows, at most 30 h back.
    pub fn warm_from(until: Option<i64>, now: i64) -> i64 {
        let w = now - 6 * 3600 - 900;
        let f = until.map_or(w, |u| w.min(u - 300));
        f.max(now - 30 * 3600)
    }

    /// The earliest launch ts the index holds (start of its own history).
    pub fn first_ts(&self) -> Option<i64> {
        self.ents.iter().filter(|e| !e.tail && !e.dead).map(|e| e.ts).min()
    }

    /// A new history state (start-up or the nightly install): counts from its `until` on are rebuilt from the launches seen.
    pub fn set_state(&mut self, st: FacState, programs: &FxHashMap<String, (u32, u64)>) {
        self.until = st.until;
        self.hist_progs = programs.clone();
        self.new_prog_ids.clear();
        for e in self.ents.iter_mut() {
            if e.tail {
                e.dead = true;
            }
        }
        for t in &st.tail {
            self.ents.push_back(OEnt {
                mint: [0; 32], ts: t.ts, tail: true, dead: false, wallets: t.wallets.clone(), vis: t.vis, rug: t.rug, fac: t.fac, revealed: false,
                pk: false, nt: false, prog: NOPROG, keys: None, dev: None, dev_own: 0.0, tb: f64::NAN,
            });
        }
        self.state = Some(st);
        self.rebuild();
    }

    /// Recomputes the live counters (launches with ts >= until; the tail's reveals) from `ents`.
    fn rebuild(&mut self) {
        self.wc.clear();
        self.pc.clear();
        self.pend.clear();
        self.revd.clear();
        for v in self.prog_live.iter_mut() {
            *v = 0;
        }
        let clock = self.clock as f64;
        let mut again = Vec::new();
        for q in 0..self.ents.len() {
            let s = self.base + q as u64;
            let e = &self.ents[q];
            if e.dead {
                continue;
            }
            if !e.tail && e.ts >= self.until {
                let ws = e.wallets.clone();
                for (k, &w) in ws.iter().enumerate() {
                    self.wc.entry(w).or_default()[0] += 1;
                    if k < 40 {
                        for &v in &ws[..k] {
                            self.pc.entry(pkey(v, w)).or_default()[0] += 1;
                        }
                    }
                }
                if e.prog != NOPROG {
                    self.prog_live[e.prog as usize] += 1;
                }
            }
            let e = &self.ents[q];
            if e.revealed {
                if e.tail || e.ts >= self.until {
                    again.push(s);
                }
            } else if e.vis.is_finite() {
                self.pend.push(Reverse((fkey(e.vis), s)));
            }
        }
        for s in again {
            self.count_reveal(s);
            if self.ent(s).is_some_and(|e| e.vis + 600.0 > clock) {
                self.revd.push_back(s);
            }
        }
    }

    fn count_reveal(&mut self, s: u64) {
        let e = &self.ents[(s - self.base) as usize];
        let (rug, fac) = (e.rug, e.fac);
        let ws = e.wallets.clone();
        for w in &ws {
            let c = self.wc.entry(*w).or_default();
            c[1] += 1;
            c[2] += rug as u32;
            c[3] += fac as u32;
        }
        if fac {
            let n = ws.len().min(40);
            for a in 0..n {
                for b in 0..a {
                    self.pc.entry(pkey(ws[a], ws[b])).or_default()[1] += 1;
                }
            }
        }
    }

    /// Reveals every result with vis < t: the window inputs; the long counters for launches from `until` on and the tail.
    fn reveal_upto(&mut self, t: f64) {
        while let Some(Reverse((_, s))) = self.pend.peek().copied() {
            let Some(e) = self.ent(s) else {
                self.pend.pop();
                continue;
            };
            if e.dead || e.revealed {
                self.pend.pop();
                continue;
            }
            if !(e.vis < t) {
                break;
            }
            let counted = e.tail || e.ts >= self.until;
            let r = (!e.tail).then(|| Rev { vis: e.vis, rug: e.rug, fac: e.fac, pk: e.pk, nt: e.nt, prog: e.prog, keys: e.keys.clone() });
            self.pend.pop();
            if let Some(r) = r {
                self.revs.push_back(r);
            }
            if counted {
                self.count_reveal(s);
                self.revd.push_back(s);
            }
            self.ents[(s - self.base) as usize].revealed = true;
            self.revealed += 1;
            if self.debug.is_some() {
                let e = &self.ents[(s - self.base) as usize];
                let line = serde_json::json!({"mint": crate::events::b58(&e.mint), "ts": e.ts, "vis": e.vis, "rug": e.rug, "fac": e.fac, "tail": e.tail,
                    "pk": e.pk, "nt": e.nt, "prog": if e.prog == NOPROG { None } else { Some(self.prog_names[e.prog as usize].clone()) },
                    "wallets": e.wallets.len()});
                use std::io::Write;
                let _ = writeln!(self.debug.as_mut().unwrap(), "{line}");
            }
        }
        let c = self.clock as f64;
        while self.revs.front().is_some_and(|r| r.vis < c - WIN_S) {
            self.revs.pop_front();
        }
        while self.revd.front().is_some_and(|&s| self.ent(s).is_none_or(|e| e.vis + 600.0 < c)) {
            self.revd.pop_front();
        }
    }

    /// A feed line (after its decisions, like the rug index): the private tracker, creates, slot 0-1 trades and label
    /// trades (logs lines), create-transaction facts (full-transaction lines), results.
    pub fn on_line(&mut self, l: &[u8], h: &Line, evs: &[Ev]) {
        self.lines += 1;
        for e in evs {
            if let Ev::Create(c) = e {
                self.on_create(c);
            }
            if let Ev::Trade(t) = e {
                self.on_dev_trade(t);
            }
            self.tracker.on_ev(e);
        }
        self.clock = self.clock.max(self.tracker.clock);
        match h.kind {
            Kind::Logs => self.on_logs(l, h),
            Kind::FullTx => {
                if let Some(c) = read_ctx(h.raw) {
                    self.on_ctx(c);
                }
            }
            Kind::Other => {}
        }
        self.tracker.advance(h.slot, 600);
        self.tracker.new.clear();
        self.drain_results();
        self.reveal_upto(self.clock as f64);
        self.prune();
    }

    fn on_create(&mut self, c: &CreateEv) {
        if !c.in_scope || self.seen_mints.contains_key(&c.mint) {
            return;
        }
        self.seen_mints.insert(c.mint, c.ts);
        self.seen_q.push_back((c.ts, c.mint));
        let seq = self.base + self.ents.len() as u64;
        self.ents.push_back(OEnt {
            mint: c.mint, ts: c.ts, tail: false, dead: false, wallets: Vec::new(), vis: f64::INFINITY, rug: false, fac: false, revealed: false,
            pk: false, nt: false, prog: NOPROG, keys: None, dev: None, dev_own: 0.0, tb: f64::NAN,
        });
        let mut lv = Live {
            seq, ts: c.ts, c_slot: c.slot, creator: wkey(&c.creator), k_nm: fold(&c.name), k_sy: fold(&c.symbol),
            seen: FxHashSet::default(), trades: Vec::new(), b: Vec::new(), ctx: None, resolved: false,
            nb: Vec::new(), dev_keys: Vec::new(), dev_lam: 0,
        };
        if let Some((_, x)) = self.ctx_wait.remove(&crate::events::b58(&c.mint)) {
            lv.ctx = Some(x);
        }
        self.live.insert(c.mint, lv);
        self.live_q.push_back((c.ts, c.mint));
        self.launches += 1;
        self.clock = self.clock.max(c.ts);
    }

    fn on_ctx(&mut self, c: Ctx) {
        // tx.py / traces.py: the first full transaction of a mint
        if let Some(k) = crate::events::from_b58(&c.mint) {
            if let Some(l) = self.live.get_mut(&k) {
                if l.ctx.is_none() {
                    l.ctx = Some(c);
                }
                return;
            }
            if self.seen_mints.contains_key(&k) {
                return;
            }
        }
        if !self.ctx_wait.contains_key(&c.mint) {
            self.ctx_q.push_back((self.clock, c.mint.clone()));
            self.ctx_wait.insert(c.mint.clone(), (self.clock, c));
        }
    }

    fn on_logs(&mut self, l: &[u8], h: &Line) {
        let mut tes = std::mem::take(&mut self.tes);
        let outer = read_logs(l, &mut tes);
        if outer.is_none() || tes.is_empty() || !tes.iter().any(|t| self.live.contains_key(&t.mint)) {
            self.tes = tes;
            return;
        }
        let outer = outer.unwrap();
        let oid = self.prog_id(if outer.is_empty() { "?" } else { &outer });
        let sig = h64(h.sig);
        for t in &tes {
            let n_te = t.ei >> 16;
            let ei = t.ei & 0xffff;
            let Some(lv) = self.live.get_mut(&t.mint) else { continue };
            if h.slot < lv.c_slot {
                continue;
            }
            if !lv.seen.insert(sig ^ (ei as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)) {
                continue;
            }
            let rel = h.slot - lv.c_slot;
            let user = wkey(&t.user);
            if !lv.resolved && t.ets - lv.ts <= REVEAL_S {
                lv.trades.push(LTr { user, is_buy: t.is_buy, slot: h.slot, recv: h.recv_us, ei, sol: t.sol as f64 / 1e9, t: t.ets - lv.ts,
                                     px: t.vsr as f64 / t.vtr as f64 });
            }
            if rel <= 1 && t.is_buy {
                let sol = t.sol as f64 / 1e9;
                let iscr = user == lv.creator;
                lv.nb.push((user, sol, iscr));
                if let Some(e) = lv.seq.checked_sub(self.base).and_then(|q| self.ents.get_mut(q as usize)) {
                    if !iscr && !(e.tb >= sol) {
                        e.tb = sol;
                    }
                }
            }
            if rel <= 1 && t.is_buy && user != lv.creator {
                let new = !lv.b.iter().any(|b| b.user == user);
                lv.b.push(BRow { user, sig, n_te, sol: t.sol as f64 / 1e9, outer: oid });
                if new {
                    let (seq, ts) = (lv.seq, lv.ts);
                    let Some(q) = seq.checked_sub(self.base) else { continue };
                    let Some(e) = self.ents.get_mut(q as usize) else { continue };
                    e.wallets.push(user);
                    if ts >= self.until {
                        self.wc.entry(user).or_default()[0] += 1;
                        let k = e.wallets.len() - 1;
                        if k < 40 {
                            for &v in &e.wallets[..k] {
                                self.pc.entry(pkey(v, user)).or_default()[0] += 1;
                            }
                        }
                    }
                }
            }
        }
        self.tes = tes;
    }

    fn drain_results(&mut self) {
        let res = std::mem::take(&mut self.tracker.results);
        for x in res {
            let Some(lv) = self.live.get_mut(&x.mint) else { continue };
            if lv.ts != x.t0 || lv.resolved {
                continue;
            }
            lv.resolved = true;
            let gap = self.tracker.fast.as_ref().is_some_and(|f| f.gap(x.t0));
            let rug = x.ret < RUG_RET;
            let vis = if gap { f64::INFINITY } else if rug { x.t0 as f64 + 2.0 + x.secs } else { (x.t0 + REVEAL_S) as f64 };
            let fac = rug && is_factory_type(rug_type(&lv.trades, lv.creator, lv.c_slot));
            lv.trades = Vec::new();
            let pk = traces_b(&lv.b).0 >= 0.5;
            let nt = lv.ctx.as_ref().is_some_and(|c| c.n_xfers == 0.0);
            let prog = top_prog(&lv.b);
            let keys = fac.then(|| Box::new((lv.k_nm.clone(), lv.k_sy.clone())));
            let seq = lv.seq;
            self.labelled_factory += fac as u64;
            let until = self.until;
            let Some(q) = seq.checked_sub(self.base) else { continue };
            let Some(e) = self.ents.get_mut(q as usize) else { continue };
            e.vis = vis;
            e.rug = rug;
            e.fac = fac;
            e.pk = pk;
            e.nt = nt;
            e.prog = prog;
            e.keys = keys;
            if prog != NOPROG && e.ts >= until {
                self.prog_live[prog as usize] += 1;
            }
            if vis.is_finite() {
                self.pend.push(Reverse((fkey(vis), seq)));
            }
        }
    }

    fn prune(&mut self) {
        let c = self.clock;
        while self.live_q.front().is_some_and(|x| x.0 + 2 * REVEAL_S < c) {
            let (t, m) = self.live_q.pop_front().unwrap();
            if self.live.get(&m).is_some_and(|l| l.ts == t) {
                self.live.remove(&m);
            }
        }
        while self.seen_q.front().is_some_and(|x| x.0 + 30 * 3600 < c) {
            let (t, m) = self.seen_q.pop_front().unwrap();
            if self.seen_mints.get(&m) == Some(&t) {
                self.seen_mints.remove(&m);
            }
        }
        while self.ctx_q.front().is_some_and(|x| x.0 + 120 < c) {
            let (_, m) = self.ctx_q.pop_front().unwrap();
            self.ctx_wait.remove(&m);
        }
        // launches: kept from the history state's until (counted live) and for the 6 h windows, at most 30 h
        let lim = (c - WIN_S as i64 - 3600).min(self.until.saturating_sub(600)).max(c - 30 * 3600);
        while self.ents.front().is_some_and(|e| e.dead || (e.ts < lim && (e.revealed || !e.vis.is_finite() || e.ts + 3600 < c))) {
            self.ents.pop_front();
            self.base += 1;
        }
    }

    /// Settles the tracker's time exits up to the decision and reveals every result shown before td.
    pub fn settle(&mut self, t0: i64) {
        self.tracker.settle(t0);
        self.drain_results();
        self.reveal_upto((t0 + 1) as f64);
    }

    /// The 61 inputs (FI order) of launch `mint` (created at t0) at its decision, as the research computes them.
    /// `creator`: its creator; `dev_sol`: the launch table's dev_sol (the engine's input).
    pub fn inputs(&mut self, mint: &Key, t0: i64, name: &str, symbol: &str, creator: &Key, dev_sol: f64) -> [f64; NFI] {
        self.settle(t0);
        let nan = f64::NAN;
        let td = (t0 + 1) as f64;
        let mut o = [nan; NFI];
        let set = |o: &mut [f64; NFI], n: &str, v: f64| o[fi(n)] = v;
        let lv = self.live.get(mint).filter(|l| l.ts == t0);
        let b: Vec<BRow> = lv.map(|l| l.b.clone()).unwrap_or_default();
        let ctx = lv.and_then(|l| l.ctx.clone());
        let (k_nm, k_sy) = lv.map_or_else(|| (fold(name), fold(symbol)), |l| (l.k_nm.clone(), l.k_sy.clone()));
        let (multi, max_te, shared, bpw, ntx, round, top, med, ge1, wallets) = traces_b(&b);
        for (n, v) in [("c_multi_te_share", multi), ("c_max_te_tx", max_te), ("c_n_wallets_shared_tx", shared), ("c_buys_per_wallet01", bpw),
                       ("c_n_buy_tx01", ntx), ("c_b01_round", round), ("c_b01_top_share", top), ("c_b01_med", med), ("c_b01_n_ge1", ge1)] {
            set(&mut o, n, v);
        }
        if !b.is_empty() {
            let (ata, cb) = (self.progs.get(ATA).copied(), self.progs.get(CB).copied());
            set(&mut o, "c_ata_first_share", b.iter().filter(|r| Some(r.outer) == ata).count() as f64 / b.len() as f64);
            set(&mut o, "c_cb_first_share", b.iter().filter(|r| Some(r.outer) == cb).count() as f64 / b.len() as f64);
        }
        // the create transaction
        if let Some(c) = &ctx {
            let cr = crate::events::b58(creator);
            set(&mut o, "c_fee_sol", c.fee / 1e9);
            set(&mut o, "x_n_xfers", c.n_xfers);
            set(&mut o, "c_no_xfer_create", (c.n_xfers == 0.0) as u8 as f64);
            set(&mut o, "x_jito_tip", c.tips);
            set(&mut o, "x_cu_price", c.cu_price);
            set(&mut o, "x_cu_limit", c.cu_limit);
            set(&mut o, "x_cu", c.cu);
            set(&mut o, "x_n_keys", c.n_keys);
            set(&mut o, "x_alt", c.alt_n);
            let pre = c.bal.iter().find(|x| x.0 == cr).map_or(nan, |x| x.1 / 1e9);
            set(&mut o, "c_creator_pre_sol", pre);
            set(&mut o, "c_creator_left_sol", pre - dev_sol);
            set(&mut o, "x_payer_is_creator", (c.payer == cr) as u8 as f64);
        }
        // window inputs: results visible in [td - w, td)
        let win = |lo: f64, f: &dyn Fn(&Rev) -> bool| -> (u32, u32, u32) {
            let (mut n, mut r, mut fc) = (0, 0, 0);
            for x in self.revs.iter().filter(|x| x.vis >= lo && x.vis < td && f(x)) {
                n += 1;
                r += x.rug as u32;
                fc += x.fac as u32;
            }
            (n, r, fc)
        };
        for w in [15.0, 60.0] {
            let (n, r, fc) = win(td - w * 60.0, &|_| true);
            set(&mut o, &format!("mk_fac{w}"), if n >= 20 { fc as f64 / n as f64 } else { nan });
            set(&mut o, &format!("mk_rug{w}"), if n >= 20 { r as f64 / n as f64 } else { nan });
            if w == 60.0 {
                set(&mut o, "mk_facn60", fc as f64);
            }
        }
        let (n, r, _) = win(td - 21_600.0, &|x| x.pk);
        set(&mut o, "pk_rugsh6h", if n >= 20 { r as f64 / n as f64 } else { nan });
        let (n, r, _) = win(td - 21_600.0, &|x| x.nt);
        set(&mut o, "nt_rugsh6h", if n >= 20 { r as f64 / n as f64 } else { nan });
        // same folded name / symbol: factory results in [td - 3600, td) and minutes since the last one (<= 6 h)
        for (p, k, j) in [("nmf", &k_nm, 0usize), ("syf", &k_sy, 1)] {
            if k.is_empty() {
                continue;
            }
            let (hi, lo) = (td - 1e-6, td - 3600.0 - 1e-6);
            let mut cnt = 0;
            let mut last = f64::NEG_INFINITY;
            for x in self.revs.iter().filter(|x| x.fac && x.vis < hi) {
                let kk = x.keys.as_ref().map(|b| if j == 0 { &b.0 } else { &b.1 });
                if kk == Some(k) {
                    cnt += (x.vis >= lo) as u32;
                    last = last.max(x.vis);
                }
            }
            set(&mut o, &format!("{p}_n60"), cnt as f64);
            let since = (td - last) / 60.0;
            set(&mut o, &format!("{p}_since"), if last.is_finite() && since <= 360.0 { since } else { nan });
        }
        // multi-wallet buys
        let m = multi_rows(&b);
        let mut mu: Vec<u64> = m.iter().map(|r| r.user).collect();
        mu.sort_unstable();
        mu.dedup();
        let mut ms: Vec<u64> = m.iter().map(|r| r.sig).collect();
        ms.sort_unstable();
        ms.dedup();
        set(&mut o, "mb_wallets", mu.len() as f64);
        set(&mut o, "mb_ntx", ms.len() as f64);
        if !b.is_empty() {
            let tot: f64 = b.iter().map(|r| r.sol).sum();
            set(&mut o, "mb_wallet_share", mu.len() as f64 / wallets.len() as f64);
            set(&mut o, "mb_sol_share", m.iter().map(|r| r.sol).sum::<f64>() / tot.max(1e-12));
        }
        let tp = top_prog(&b);
        set(&mut o, "mb_outer_n6h", 0.0);
        if tp != NOPROG {
            let nm = self.prog_names[tp as usize].clone();
            let hist = self.hist_progs.get(&nm).copied();
            let id = match hist {
                Some((i, _)) => i,
                None => {
                    let n = self.hist_progs.len() as u32 + self.new_prog_ids.len() as u32;
                    *self.new_prog_ids.entry(tp).or_insert(n)
                }
            };
            set(&mut o, "mb_outer_id", id as f64);
            let total = hist.map_or(0, |h| h.1) + self.prog_live[tp as usize] + 1;
            if total >= 20 {
                let (n, _, fc) = win(td - 21_600.0, &|x| x.prog == tp);
                set(&mut o, "mb_outer_n6h", n as f64);
                set(&mut o, "mb_outer_fac6h", if n >= 20 { fc as f64 / n as f64 } else { nan });
            }
        }
        // the early wallets' history (state before until + live from until), as of ts < t0 (launches) / vis < td (results)
        let wset: FxHashSet<u64> = wallets.iter().copied().collect();
        let n40 = wallets.len().min(40);
        let mut pairs: FxHashMap<u64, (usize, usize)> = FxHashMap::default();
        for a in 0..n40 {
            for c in 0..a {
                pairs.insert(pkey(wallets[a], wallets[c]), (a, c));
            }
        }
        let mut wsub: FxHashMap<u64, [u32; 4]> = FxHashMap::default();
        let mut psub: FxHashMap<u64, [u32; 2]> = FxHashMap::default();
        // launches at or after t0 (incl. this one) were counted on arrival: take them out
        for e in self.ents.iter().rev() {
            if e.tail || e.dead {
                continue;
            }
            if e.ts < t0 - 120 {
                break;
            }
            if e.ts >= t0 && e.ts >= self.until {
                for (k, &w) in e.wallets.iter().enumerate() {
                    if wset.contains(&w) {
                        wsub.entry(w).or_default()[0] += 1;
                    }
                    if k < 40 {
                        for &v in &e.wallets[..k] {
                            let pk = pkey(v, w);
                            if pairs.contains_key(&pk) {
                                psub.entry(pk).or_default()[0] += 1;
                            }
                        }
                    }
                }
            }
        }
        // results counted already that show at or after td
        for &s in &self.revd {
            let Some(e) = self.ent(s) else { continue };
            if e.dead || !(e.vis >= td) {
                continue;
            }
            for &w in &e.wallets {
                if wset.contains(&w) {
                    let x = wsub.entry(w).or_default();
                    x[1] += 1;
                    x[2] += e.rug as u32;
                    x[3] += e.fac as u32;
                }
            }
            if e.fac {
                let n = e.wallets.len().min(40);
                for a in 0..n {
                    for c in 0..a {
                        let pk = pkey(e.wallets[a], e.wallets[c]);
                        if pairs.contains_key(&pk) {
                            psub.entry(pk).or_default()[1] += 1;
                        }
                    }
                }
            }
        }
        let st = self.state.as_ref();
        let wcount = |w: u64| -> [i64; 4] {
            let a = st.map_or([0; 4], |s| s.wallet(w));
            let b = self.wc.get(&w).copied().unwrap_or([0; 4]);
            let c = wsub.get(&w).copied().unwrap_or([0; 4]);
            std::array::from_fn(|i| a[i] as i64 + b[i] as i64 - c[i] as i64)
        };
        let (mut known, mut prev, mut nv, mut nr, mut nf, mut with_rug, mut with_f) = (0i64, 0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
        for &w in &wallets {
            let c = wcount(w);
            known += (c[0] > 0) as i64;
            prev += c[0];
            nv += c[1];
            nr += c[2];
            nf += c[3];
            with_rug += (c[2] > 0) as i64;
            with_f += (c[3] > 0) as i64;
        }
        let nw = wallets.len();
        set(&mut o, "c_w_known", known as f64);
        set(&mut o, "c_w_known_share", if nw > 0 { known as f64 / nw as f64 } else { nan });
        set(&mut o, "c_w_prev_launches", prev as f64);
        set(&mut o, "c_w_prev_rugs", nr as f64);
        set(&mut o, "c_w_with_rug", with_rug as f64);
        set(&mut o, "c_w_prev_rugshare", if nv > 0 { nr as f64 / nv as f64 } else { nan });
        if nw > 0 {
            set(&mut o, "fw_known", known as f64);
            set(&mut o, "fw_frugs", nf as f64);
            set(&mut o, "fw_with_frug", with_f as f64);
            set(&mut o, "fw_frugshare", if nv > 0 { nf as f64 / nv as f64 } else { nan });
            set(&mut o, "fw_orugshare", if nv > 0 { (nr - nf) as f64 / nv as f64 } else { nan });
        }
        // wallet pairs among the first 40
        if n40 >= 2 {
            let (mut seen, mut mx, mut fcn, mut fmx) = (0u32, 0i64, 0u32, 0i64);
            let mut ws_seen: FxHashSet<usize> = FxHashSet::default();
            let mut ws_fac: FxHashSet<usize> = FxHashSet::default();
            for (pk, &(a, c)) in &pairs {
                let s0 = st.map_or([0; 2], |s| s.pair(*pk));
                let l0 = self.pc.get(pk).copied().unwrap_or([0; 2]);
                let d0 = psub.get(pk).copied().unwrap_or([0; 2]);
                let prior = s0[0] as i64 + l0[0] as i64 - d0[0] as i64;
                let fc = s0[1] as i64 + l0[1] as i64 - d0[1] as i64;
                mx = mx.max(prior);
                fmx = fmx.max(fc);
                if prior > 0 {
                    seen += 1;
                    ws_seen.insert(a);
                    ws_seen.insert(c);
                }
                if fc > 0 {
                    fcn += 1;
                    ws_fac.insert(a);
                    ws_fac.insert(c);
                }
            }
            let np = pairs.len() as f64;
            set(&mut o, "pr_npairs", np);
            set(&mut o, "pr_seen", seen as f64);
            set(&mut o, "pr_seen_share", seen as f64 / np);
            set(&mut o, "pr_max", mx as f64);
            set(&mut o, "pr_fac", fcn as f64);
            set(&mut o, "pr_fac_share", fcn as f64 / np);
            set(&mut o, "pr_fac_max", fmx as f64);
            set(&mut o, "pr_wal_share", ws_seen.len() as f64 / n40 as f64);
            set(&mut o, "pr_fac_wal_share", ws_fac.len() as f64 / n40 as f64);
        }
        o
    }
}


// ------------------------------------------------------------------------------------------------------------ f1fix
pub const NNEW: usize = 18;
/// research/f1fix prep_x.py NEW (build_new.py), in model order
pub const NEWI: [&str; NNEW] = [
    "nb_dev_share", "nb_dev_rnd", "nb_dev_rndraw", "nb_top_share", "nb_hhi", "nb_top_nc_sol", "nb_top_nc_share", "nb_nc_ge1",
    "nb_big1", "nb_rnd_nc", "nb_n_w", "dv_n60", "dv_n6h", "dv_rug6h", "dv_rugsh6h", "dv_since_rug", "tb_n6h", "tb_rugsh6h",
];

/// pandas groupby sum (cython group_sum: Kahan-compensated, in row order)
pub fn ksum(v: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for x in v {
        if x.is_nan() {
            continue;
        }
        let y = x - c;
        let t = s + y;
        c = t - s - y;
        s = t;
    }
    s
}

/// build_new.py rnd: a round amount (multiple of 0.5 SOL) as paid incl. `fee` (|a*fee - k*0.5| / (k*0.5) < 0.3%), a >= 0.9
pub fn rnd(a: f64, fee: f64) -> bool {
    let v = a * fee;
    let k = (v / 0.5).round_ties_even().max(1.0) * 0.5;
    a >= 0.9 && (v - k).abs() / k < 0.003
}

/// np.round(x, 3)
pub fn r3(x: f64) -> f64 {
    (x * 1000.0).round_ties_even() / 1000.0
}

/// build_new.py's wallet inputs (nb_*, indices 0..11 of NEWI) of one launch from its slot 0-1 buys (wallet, SOL, is the
/// creator; arrival order) and the engine's dev_sol (NaN = 0, as fillna(0)).
pub fn nb_inputs(nb: &[(u64, f64, bool)], dev: f64) -> [f64; 11] {
    let nan = f64::NAN;
    let dev = if dev.is_nan() { 0.0 } else { dev };
    // per wallet, first-appearance order (groupby sort=False)
    let mut users: Vec<(u64, Vec<f64>, bool)> = Vec::new();
    for &(u, x, c) in nb {
        match users.iter_mut().find(|w| w.0 == u) {
            Some(w) => {
                w.1.push(x);
                w.2 |= c;
            }
            None => users.push((u, vec![x], c)),
        }
    }
    let per: Vec<(f64, bool)> = users.iter().map(|w| (ksum(w.1.iter().copied()), w.2)).collect();
    let mut o = [nan; 11];
    let (mut top_nc, mut nct, mut nb_nc_ge1, mut rnd_nc) = (nan, 0.0, nan, nan);
    let mut top_nc_share = nan;
    if !per.is_empty() {
        let tot = ksum(per.iter().map(|p| p.0));
        let sh: Vec<f64> = per.iter().map(|p| p.0 / tot).collect();
        o[3] = sh.iter().cloned().fold(f64::NAN, |a, b| if a.is_nan() || b > a { b } else { a });
        o[4] = ksum(sh.iter().map(|x| x * x));
        o[10] = per.len() as f64;
        let nc: Vec<f64> = per.iter().filter(|p| !p.1).map(|p| p.0).collect();
        if !nc.is_empty() {
            nct = ksum(nc.iter().copied());
            top_nc = nc.iter().cloned().fold(f64::NAN, |a, b| if a.is_nan() || b > a { b } else { a });
            top_nc_share = top_nc / nct;
        }
        nb_nc_ge1 = nc.iter().filter(|x| **x >= 1.0).count() as f64;
        rnd_nc = nb.iter().filter(|x| !x.2 && rnd(x.1, 1.0125)).count() as f64;
    }
    // (nb_dev_share uses others' SOL fillna(0))
    let oth = nct;
    o[0] = if dev + oth > 0.0 { dev / (dev + oth).max(1e-12) } else { nan };
    o[1] = rnd(dev, 1.0125) as u8 as f64;
    o[2] = rnd(dev, 1.0) as u8 as f64;
    o[5] = top_nc;
    o[6] = top_nc_share;
    o[7] = nb_nc_ge1;
    o[8] = (top_nc >= 10.0 && top_nc_share >= 0.6) as u8 as f64;
    o[9] = rnd_nc;
    o
}

impl FacIdx {
    /// dev_sol as the engine computes it (creator buys in slots 0-1, lamports, each trade once): the amount-memory key of
    /// launches the engine didn't decide here (the start-up history before the engine state's end).
    fn on_dev_trade(&mut self, t: &crate::ev::TradeEv) {
        let base = self.base;
        let Some(lv) = self.live.get_mut(&t.mint) else { return };
        if !t.is_buy || t.slot < lv.c_slot || t.slot - lv.c_slot > 1 || wkey(&t.user) != lv.creator || lv.dev_keys.contains(&t.key) {
            return;
        }
        lv.dev_keys.push(t.key);
        lv.dev_lam += t.sol;
        if let Some(e) = lv.seq.checked_sub(base).and_then(|q| self.ents.get_mut(q as usize)) {
            e.dev_own = lv.dev_lam as f64 / 1e9;
        }
    }

    /// The engine's decision on a launch: its dev_sol (the launch table's), the f1fix creator-amount key.
    pub fn set_dev(&mut self, mint: &Key, t0: i64, dev: f64) {
        let seq = self.live.get(mint).filter(|l| l.ts == t0).map(|l| l.seq);
        if let Some(e) = seq.and_then(|s| s.checked_sub(self.base)).and_then(|q| self.ents.get_mut(q as usize)) {
            e.dev = Some(dev);
        }
    }

    /// The 18 f1fix inputs (NEWI order) of launch `mint` at its decision (td = t0 + 1), as research/f1fix/build_new.py.
    pub fn new_inputs(&mut self, mint: &Key, t0: i64, dev_sol: f64) -> [f64; NNEW] {
        self.settle(t0);
        let nan = f64::NAN;
        let mut o = [nan; NNEW];
        let lv = self.live.get(mint).filter(|l| l.ts == t0);
        let nb: Vec<(u64, f64, bool)> = lv.map(|l| l.nb.clone()).unwrap_or_default();
        let seq = lv.map(|l| l.seq);
        let w = nb_inputs(&nb, dev_sol);
        o[..11].copy_from_slice(&w);
        // amount memory: earlier launches (ts, then arrival order) with ts >= t0 - 6 h and the same exact amount
        let tdf = (t0 + 1) as f64;
        let dv_key = if dev_sol >= 0.5 { Some(r3(dev_sol)) } else { None };
        let tbm = nb.iter().filter(|x| !x.2).map(|x| x.1).fold(f64::NAN, |a, b| if a.is_nan() || b > a { b } else { a });
        let tb_key = if tbm >= 2.0 { Some(r3(tbm)) } else { None };
        // (n6h, n60, rugs visible, results visible, latest visible rug) per key
        let mut acc = [(0u32, 0u32, 0u32, 0u32, f64::NEG_INFINITY); 2];
        if dv_key.is_some() || tb_key.is_some() {
            let me = seq.unwrap_or(u64::MAX);
            for (q, e) in self.ents.iter().enumerate().rev() {
                let s = self.base + q as u64;
                if e.ts < t0 - 21_600 - 3_600 {
                    break;
                }
                if e.tail || e.dead || s == me || e.ts < t0 - 21_600 || !(e.ts < t0 || (e.ts == t0 && s < me)) {
                    continue;
                }
                let ek = [e.dev.or(Some(e.dev_own)).filter(|d| *d >= 0.5).map(r3), (e.tb >= 2.0).then(|| r3(e.tb))];
                for (j, key) in [dv_key, tb_key].iter().enumerate() {
                    if key.is_some() && ek[j] == *key {
                        let a = &mut acc[j];
                        a.0 += 1;
                        a.1 += (e.ts >= t0 - 3600) as u32;
                        if e.vis < tdf {
                            a.3 += 1;
                            if e.rug {
                                a.2 += 1;
                                a.4 = a.4.max(e.vis);
                            }
                        }
                    }
                }
            }
        }
        if dv_key.is_some() {
            let a = acc[0];
            o[11] = a.1 as f64;
            o[12] = a.0 as f64;
            o[13] = a.2 as f64;
            o[14] = if a.3 >= 3 { a.2 as f64 / a.3 as f64 } else { nan };
            o[15] = if a.4.is_finite() { (tdf - a.4) / 60.0 } else { nan };
        }
        if tb_key.is_some() {
            let a = acc[1];
            o[16] = a.0 as f64;
            o[17] = if a.3 >= 3 { a.2 as f64 / a.3 as f64 } else { nan };
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tr(user: u64, buy: bool, slot: u64, recv: u64, sol: f64, t: i64, px: f64) -> LTr {
        LTr { user, is_buy: buy, slot, recv, ei: 0, sol, t, px }
    }

    #[test]
    fn threshold_rule() {
        assert_eq!(veto(0.30, 0.3).as_deref(), Some("factory model: P 0.30 >= 0.30"));
        assert_eq!(veto(0.2999, 0.3), None);
        assert_eq!(veto(0.87, 0.3).as_deref(), Some("factory model: P 0.87 >= 0.30"));
        assert_eq!(veto(f64::NAN, 0.3), None);
    }

    /// labels.py type rules: entry = the last price at rel <= 2, trigger = the first later trade <= 0.8 x entry (t <= 120),
    /// window = sells in trigger slot - 3 .. trigger slot.
    #[test]
    fn label_rules() {
        let (cr, cs) = (1u64, 100u64);
        let base = vec![tr(cr, true, 100, 1, 1.0, 0, 1.0), tr(10, true, 100, 2, 1.0, 0, 1.1), tr(11, true, 101, 3, 1.0, 0, 1.2),
                        tr(12, true, 101, 4, 1.0, 0, 1.3), tr(20, true, 102, 5, 0.5, 1, 1.35)];
        // F1: three crew wallets sell in the trigger slot (dev, a slot-1 buyer, a wallet that never bought), unbought >= 30%
        let mut v = base.clone();
        v.extend([tr(cr, false, 110, 10, 1.0, 5, 1.2), tr(11, false, 110, 11, 1.0, 5, 1.1), tr(30, false, 110, 12, 2.0, 5, 0.5)]);
        assert_eq!(rug_type(&v, cr, cs), "F1");
        // F2: coordinated crew but the unbought share < 30%
        let mut v = base.clone();
        v.extend([tr(cr, false, 110, 10, 2.0, 5, 1.2), tr(11, false, 110, 11, 2.0, 5, 1.1), tr(12, false, 110, 12, 1.0, 5, 0.5)]);
        assert_eq!(rug_type(&v, cr, cs), "F2");
        // D: the dev alone (one seller: not coordinated)
        let mut v = base.clone();
        v.push(tr(cr, false, 110, 10, 3.0, 5, 0.4));
        assert_eq!(rug_type(&v, cr, cs), "D");
        // S: a slot 0-1 buyer alone; U (-> factory): a transfer-only wallet alone; O: a late buyer
        let mut v = base.clone();
        v.push(tr(10, false, 110, 10, 3.0, 5, 0.4));
        assert_eq!(rug_type(&v, cr, cs), "S");
        let mut v = base.clone();
        v.push(tr(40, false, 110, 10, 3.0, 5, 0.4));
        assert_eq!(rug_type(&v, cr, cs), "U");
        assert!(is_factory_type("U") && is_factory_type("F1") && is_factory_type("F2") && !is_factory_type("D"));
        let mut v = base.clone();
        v.push(tr(20, false, 110, 10, 3.0, 5, 0.4));
        assert_eq!(rug_type(&v, cr, cs), "O");
        // no drop to 0.8 x entry within 120 s: O
        let mut v = base.clone();
        v.push(tr(cr, false, 110, 10, 3.0, 121, 0.4));
        assert_eq!(rug_type(&v, cr, cs), "O");
        // the window reaches 3 slots back: sells in slot 107 count, slot 106 doesn't
        let mut v = base.clone();
        v.extend([tr(40, false, 106, 9, 9.0, 4, 1.3), tr(cr, false, 107, 10, 1.0, 4, 1.25), tr(11, false, 110, 11, 1.0, 5, 1.0),
                  tr(12, false, 110, 12, 1.0, 5, 0.9), tr(cr, false, 110, 13, 1.0, 5, 0.5)]);
        assert_eq!(rug_type(&v, cr, cs), "F2");
    }

    #[test]
    fn traces_of_buys() {
        let b = vec![
            BRow { user: 5, sig: 1, n_te: 3, sol: 0.5, outer: 0 }, BRow { user: 6, sig: 1, n_te: 3, sol: 1.25, outer: 0 },
            BRow { user: 5, sig: 2, n_te: 1, sol: 0.123456789, outer: 1 }, BRow { user: 7, sig: 3, n_te: 1, sol: 2.0, outer: 1 },
        ];
        let (multi, max_te, shared, bpw, ntx, round, top, med, ge1, w) = traces_b(&b);
        let tot = 0.5 + 1.25 + 0.123456789 + 2.0;
        assert!((multi - 1.75 / tot).abs() < 1e-15);
        assert_eq!((max_te, shared, bpw, ntx, ge1), (3.0, 2.0, 4.0 / 3.0, 3.0, 2.0));
        assert_eq!(round, 0.75); // 0.123456789 x 100 is not a round 0.01 SOL amount
        assert!((top - 2.0 / tot).abs() < 1e-15);
        assert!((med - 1.25).abs() < 1e-15); // per wallet 0.623.., 1.25, 2.0
        assert_eq!(w, vec![5, 6, 7]);
        assert_eq!(top_prog(&b), 0); // the multi-wallet tx (sig 1) came through program 0
        // ties: pandas value_counts (numpy argsort) on this machine: 2 or 3 values keep the first; [2, 2, 3, 3] -> the last
        assert_eq!(top_index(&[2, 3, 3]), 1);
        assert_eq!(top_index(&[2, 2, 3, 3]), 3);
        assert_eq!(top_index(&[1, 1, 2, 2]), 3);
        assert_eq!(top_index(&[5, 1, 2, 2]), 0);
        assert_eq!(multi_rows(&b).len(), 2);
    }

    #[test]
    fn logs_read_like_the_regex() {
        let mut d = vec![0u8; 8 + 32 + 8 + 8 + 1 + 32 + 8 + 8 + 8 + 16];
        d[..8].copy_from_slice(&[189, 219, 127, 211, 78, 230, 97, 238]);
        d[8..40].copy_from_slice(&[7u8; 32]);
        d[40..48].copy_from_slice(&1_500_000_000u64.to_le_bytes());
        d[56] = 1;
        d[57..89].copy_from_slice(&[9u8; 32]);
        d[89..97].copy_from_slice(&1_800_000_000i64.to_le_bytes());
        d[97..105].copy_from_slice(&40_000_000_000u64.to_le_bytes());
        d[105..113].copy_from_slice(&800_000_000_000_000u64.to_le_bytes());
        let p = base64::engine::general_purpose::STANDARD.encode(&d);
        assert!(p.starts_with("vdt/007m"));
        let line = format!(r#"{{"recv_us":1,"slot":5,"signature":"abc","raw":{{"method":"logsNotification","params":{{"result":{{"value":{{"err":null,"logs":["Program XYZ111111111111111111111111111111111111 invoke [1]","Program 6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P invoke [2]","Program data: {p}","Program data: vdt/007mshort","Program data: {p}"]}}}}}}}}}}"#);
        let mut out = Vec::new();
        let outer = read_logs(line.as_bytes(), &mut out).unwrap();
        assert_eq!(outer, "XYZ111111111111111111111111111111111111");
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].ei & 0xffff, out[0].ei >> 16, out[1].ei & 0xffff), (0, 2, 1)); // the short one isn't a match
        assert!(out[0].is_buy && out[0].sol == 1_500_000_000 && out[0].ets == 1_800_000_000 && out[0].mint == [7u8; 32]);
        let failed = line.replace("\"err\":null", "\"err\":{\"x\":1}");
        assert!(read_logs(failed.as_bytes(), &mut out).is_none());
    }

    /// Wallet-pair co-occurrence and the factory history: counts of earlier launches (ts < t0) and of factory results
    /// shown before td, from the state and from launches counted live.
    #[test]
    fn pairs_and_wallet_history() {
        let mut x = FacIdx::default();
        let u = 1_800_000_000i64;
        // history: wallets 5 and 6 bought 3 launches together before `until`, one of them a factory rug
        let mut st = FacState { until: u, ..Default::default() };
        st.wkeys = vec![5, 6];
        st.wcnt = vec![[3, 3, 1, 1], [4, 4, 2, 1]];
        let k = pkey(5, 6);
        st.pkeys = vec![k];
        st.pcnt = vec![[3, 1]];
        // a launch just before until whose factory rug shows after it (the tail): wallets 6, 7
        st.tail = vec![TailEnt { ts: u - 20, vis: u as f64 + 10.0, rug: true, fac: true, wallets: vec![6, 7] }];
        x.clock = u - 1;
        x.set_state(st, &FxHashMap::default());
        // live: a launch A at u + 5 with wallets 5, 7 (counted live)
        x.ents.push_back(OEnt { mint: [0; 32], ts: u + 5, tail: false, dead: false, wallets: vec![5, 7], vis: f64::INFINITY, rug: false, fac: false,
                                revealed: false, pk: false, nt: false, prog: NOPROG, keys: None, dev: None, dev_own: 0.0, tb: f64::NAN });
        x.rebuild();
        assert_eq!(pkey(6, 5), k);
        assert_eq!(x.wc.get(&5).copied(), Some([1, 0, 0, 0]));
        assert_eq!(x.pc.get(&pkey(5, 7)).copied(), Some([1, 0]));
        // the tail reveals at u + 10
        x.clock = u + 11;
        x.reveal_upto(u as f64 + 11.0);
        assert_eq!(x.wc.get(&6).copied(), Some([0, 1, 1, 1]));
        assert_eq!(x.pc.get(&pkey(6, 7)).copied(), Some([0, 1]));
        // the decided launch C at u + 30 with wallets 5, 6, 7 (its own buyers are in ents too)
        let mint = [3u8; 32];
        let seq = x.base + x.ents.len() as u64;
        x.ents.push_back(OEnt { mint: [0; 32], ts: u + 30, tail: false, dead: false, wallets: vec![], vis: f64::INFINITY, rug: false, fac: false,
                                revealed: false, pk: false, nt: false, prog: NOPROG, keys: None, dev: None, dev_own: 0.0, tb: f64::NAN });
        x.live.insert(mint, Live { seq, ts: u + 30, c_slot: 50, creator: 1, k_nm: "c".into(), k_sy: "c".into(), seen: Default::default(),
                                   trades: vec![], b: vec![], ctx: None, resolved: false, nb: vec![], dev_keys: vec![], dev_lam: 0 });
        x.until = u;
        for (i, w) in [5u64, 6, 7].into_iter().enumerate() {
            x.live.get_mut(&mint).unwrap().b.push(BRow { user: w, sig: 100 + i as u64, n_te: 1, sol: 1.0, outer: 0 });
            let e = x.ents.back_mut().unwrap();
            e.wallets.push(w);
        }
        x.rebuild();
        let o = x.inputs(&mint, u + 30, "", "", &[1u8; 32], 0.0);
        let v = |n: &str| o[fi(n)];
        // wallets: 5 = 3 history + A; 6 = 4 history (tail launch is in the history's prev); 7 = A (tail's prev also in history)
        assert_eq!(v("c_w_prev_launches"), 3.0 + 1.0 + 4.0 + 1.0);
        assert_eq!(v("c_w_known"), 3.0);
        // results: 5: 3 (1 rug, 1 factory); 6: 4 + tail (2 + 1 rugs, 1 + 1 factory); 7: tail (1, 1)
        assert_eq!(v("fw_frugs"), 1.0 + 2.0 + 1.0);
        assert!((v("fw_frugshare") - 4.0 / 9.0).abs() < 1e-12);
        assert!((v("c_w_prev_rugshare") - 5.0 / 9.0).abs() < 1e-12);
        // pairs (5,6): prior 3, fac 1; (5,7): prior 1 (A); (6,7): fac 1 (tail; its prior is in the history = not in the state here)
        assert_eq!((v("pr_npairs"), v("pr_seen"), v("pr_max"), v("pr_fac"), v("pr_fac_max")), (3.0, 2.0, 3.0, 2.0, 1.0));
        assert!((v("pr_wal_share") - 1.0).abs() < 1e-12 && (v("pr_fac_wal_share") - 1.0).abs() < 1e-12);
        // C itself and later launches never count for C
        x.ents.push_back(OEnt { mint: [0; 32], ts: u + 31, tail: false, dead: false, wallets: vec![5, 6], vis: f64::INFINITY, rug: false, fac: false,
                                revealed: false, pk: false, nt: false, prog: NOPROG, keys: None, dev: None, dev_own: 0.0, tb: f64::NAN });
        x.rebuild();
        let o2 = x.inputs(&mint, u + 30, "", "", &[1u8; 32], 0.0);
        assert_eq!(o2[fi("pr_max")], 3.0);
        assert_eq!(o2[fi("c_w_prev_launches")], 9.0);
    }
}
