//! The live trader's own read of each feed line: the pump.fun events with the fields the paper engine skips (the
//! create's token program, a trade's fees and the curve's creator now, a curve's completion) and, for the wallet's own
//! trades, the transaction signature. Read beside the engine (which is unchanged), on the hot thread.

use base64::{Engine as _, engine::general_purpose::STANDARD};

use crate::events::{Key, PUMP_FUN, WSOL};
use crate::line::{self, Kind};
use crate::pump::Curve;

const D_CREATE: [u8; 8] = [27, 114, 169, 77, 222, 235, 99, 118];
const D_TRADE: [u8; 8] = [189, 219, 127, 211, 78, 230, 97, 238];
const D_COMPLETE: [u8; 8] = [95, 114, 97, 156, 212, 46, 152, 8];
const CPI_PREFIX: [u8; 8] = [228, 69, 165, 46, 81, 203, 154, 29];

#[derive(Clone, Debug)]
pub struct CreateEv {
    pub mint: Key,
    pub creator: Key,
    pub token_program: Option<Key>,
    pub ts: i64,
    pub slot: u64,
    pub name: String,
    pub symbol: String,
    pub in_scope: bool,
    pub vtr: u64,
    pub vsr: u64,
    pub rtr: u64,
}

#[derive(Clone, Debug)]
pub struct TradeEv {
    pub mint: Key,
    pub sol: u64,
    pub tokens: u64,
    pub is_buy: bool,
    pub user: Key,
    pub ts: i64,
    pub curve: Curve,
    pub fee: u64,
    pub creator: Option<Key>,
    pub creator_fee: u64,
    pub slot: u64,
    /// the transaction's signature: only for the wallet's own trades (`own`)
    pub sig: Option<String>,
    /// identifies the trade across its copies (a create transaction's buys come in its logs line AND its full
    /// transaction line): hash of the signature, the wallet, the amounts and the side
    pub key: u64,
}

#[derive(Clone, Debug)]
pub enum Ev {
    Create(CreateEv),
    Trade(TradeEv),
    Complete(Key),
}

struct R<'a>(&'a [u8]);

impl R<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn b(&mut self) -> Option<bool> {
        Some(self.take(1)?[0] != 0)
    }
    fn key(&mut self) -> Option<Key> {
        self.take(32)?.try_into().ok()
    }
    fn string(&mut self) -> Option<String> {
        let n = u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize;
        Some(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

fn decode(bytes: &[u8], slot: u64) -> Option<Ev> {
    let disc: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
    let mut r = R(&bytes[8..]);
    match disc {
        D_TRADE => {
            let mint = r.key()?;
            let sol = r.u64()?;
            let tokens = r.u64()?;
            let is_buy = r.b()?;
            let user = r.key()?;
            let ts = r.u64()? as i64;
            let vsr = r.u64()?;
            let vtr = r.u64()?;
            let rsr = r.u64().unwrap_or(0);
            let rtr = r.u64().unwrap_or(0);
            let mut t = TradeEv { mint, sol, tokens, is_buy, user, ts, curve: Curve { vsr, vtr, rsr, rtr, fee_bps: 95, creator_fee_bps: 30 },
                                  fee: 0, creator: None, creator_fee: 0, slot, sig: None, key: 0 };
            if r.key().is_some() {
                if let (Some(fb), Some(fee)) = (r.u64(), r.u64()) {
                    t.curve.fee_bps = fb;
                    t.fee = fee;
                    if let Some(c) = r.key() {
                        t.creator = Some(c);
                        if let (Some(cb), Some(cf)) = (r.u64(), r.u64()) {
                            t.curve.creator_fee_bps = cb;
                            t.creator_fee = cf;
                        }
                    }
                }
            }
            Some(Ev::Trade(t))
        }
        D_CREATE => {
            let name = r.string()?;
            let symbol = r.string()?;
            let _uri = r.string()?;
            let mint = r.key()?;
            let _curve = r.key()?;
            let _user = r.key()?;
            let creator = r.key()?;
            let ts = r.u64()? as i64;
            let vtr = r.u64().unwrap_or(1_073_000_000_000_000);
            let vsr = r.u64().unwrap_or(30_000_000_000);
            let rtr = r.u64().unwrap_or(793_100_000_000_000);
            let _supply = r.u64();
            let token_program = r.key();
            let mut mayhem = false;
            let mut quote = None;
            if token_program.is_some() {
                if let Some(m) = r.b() {
                    mayhem = m;
                    if r.b().is_some() {
                        quote = r.key();
                    }
                }
            }
            let in_scope = !mayhem && quote.is_none_or(|q| q == [0u8; 32] || q == WSOL);
            Some(Ev::Create(CreateEv { mint, creator, token_program, ts, slot, name, symbol, in_scope, vtr, vsr, rtr }))
        }
        D_COMPLETE => {
            let _user = r.key()?;
            Some(Ev::Complete(r.key()?))
        }
        _ => None,
    }
}

/// The events of one feed line, in order. `wallet`: trades by it get the line's signature.
pub fn read(bytes: &[u8], wallet: &Key, out: &mut Vec<Ev>) -> Option<u64> {
    let l = line::parse(bytes)?;
    let start = out.len();
    match l.kind {
        Kind::Logs => {
            let mut stack: Vec<bool> = Vec::with_capacity(8);
            line::for_each_log(l.raw, |s| {
                if let Some(data) = s.strip_prefix("Program data: ") {
                    if stack.last().copied() == Some(true) {
                        let mut head = [0u8; 9];
                        let Some(h) = data.as_bytes().get(..12) else { return };
                        let Ok(n) = STANDARD.decode_slice(h, &mut head) else { return };
                        if n < 8 {
                            return;
                        }
                        let d: [u8; 8] = head[..8].try_into().unwrap();
                        if d != D_TRADE && d != D_CREATE && d != D_COMPLETE {
                            return;
                        }
                        if let Ok(b) = STANDARD.decode(data) {
                            if let Some(e) = decode(&b, l.slot) {
                                out.push(e);
                            }
                        }
                    }
                    return;
                }
                let mut parts = s.split(' ');
                if parts.next() == Some("Program") {
                    if let (Some(p), Some(w)) = (parts.next(), parts.next()) {
                        match w {
                            "invoke" => stack.push(p == PUMP_FUN),
                            "success" | "failed:" => {
                                stack.pop();
                            }
                            _ => {}
                        }
                    }
                }
            });
        }
        Kind::FullTx => full_tx(l.raw, l.slot, out),
        Kind::Other => {}
    }
    if out.len() > start {
        let sig = std::str::from_utf8(l.sig).unwrap_or("");
        for e in &mut out[start..] {
            if let Ev::Trade(t) = e {
                let mut h: u64 = 0xcbf29ce484222325;
                for b in l.sig.iter().chain(t.user.iter()).chain(t.tokens.to_le_bytes().iter()).chain(t.sol.to_le_bytes().iter()) {
                    h ^= *b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                t.key = h ^ t.is_buy as u64;
                if &t.user == wallet && !sig.is_empty() {
                    t.sig = Some(sig.to_string());
                }
            }
        }
    }
    Some(l.slot)
}

/// The pump.fun events in a landed transaction's log lines (the getTransaction fallback).
pub fn from_logs(logs: &[String], slot: u64) -> Vec<Ev> {
    let mut out = Vec::new();
    let mut stack: Vec<bool> = Vec::new();
    for s in logs {
        if let Some(data) = s.strip_prefix("Program data: ") {
            if stack.last().copied() == Some(true) {
                if let Ok(b) = STANDARD.decode(data) {
                    if let Some(e) = decode(&b, slot) {
                        out.push(e);
                    }
                }
            }
            continue;
        }
        let mut parts = s.split(' ');
        if parts.next() == Some("Program") {
            if let (Some(p), Some(w)) = (parts.next(), parts.next()) {
                match w {
                    "invoke" => stack.push(p == PUMP_FUN),
                    "success" | "failed:" => {
                        stack.pop();
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

/// A full transaction's pump.fun self-CPI events (a launch's create transaction).
fn full_tx(raw: &[u8], slot: u64, out: &mut Vec<Ev>) {
    use sonic_rs::{JsonContainerTrait, JsonValueTrait};
    let Ok(v) = sonic_rs::from_slice::<sonic_rs::Value>(raw) else { return };
    let Some(tx) = v.pointer(&["params", "result", "transaction"]) else { return };
    if tx.pointer(&["meta", "err"]).is_some_and(|e| !e.is_null()) {
        return;
    }
    let Some(groups) = tx.pointer(&["meta", "innerInstructions"]).and_then(|g| g.as_array()) else { return };
    for g in groups.iter() {
        let Some(l) = g.get("instructions").and_then(|x| x.as_array()) else { continue };
        for ix in l.iter() {
            if ix.get("programId").and_then(|p| p.as_str()) != Some(PUMP_FUN) {
                continue;
            }
            let Some(data) = ix.get("data").and_then(|d| d.as_str()) else { continue };
            if let Ok(b) = bs58::decode(data).into_vec() {
                if b.len() > 16 && b[..8] == CPI_PREFIX {
                    if let Some(e) = decode(&b[8..], slot) {
                        out.push(e);
                    }
                }
            }
        }
    }
}
