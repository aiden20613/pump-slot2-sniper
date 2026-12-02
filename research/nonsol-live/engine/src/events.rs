//! pump.fun events: `Program data:` log lines (counted only while pump.fun is on top of the invoke stack) and the
//! self-CPI copies in a launch's full transaction. Borsh layouts as pump.fun's IDL; fields a shorter (older) event
//! lacks are left unset, as skadoosh's `stream._decode` leaves them.

use base64::{Engine, engine::general_purpose::STANDARD};

pub type Key = [u8; 32];

pub const PUMP_FUN: &str = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P";
const D_CREATE: [u8; 8] = [27, 114, 169, 77, 222, 235, 99, 118];
const D_TRADE: [u8; 8] = [189, 219, 127, 211, 78, 230, 97, 238];
const D_COMPLETE: [u8; 8] = [95, 114, 97, 156, 212, 46, 152, 8];
const CPI_PREFIX: [u8; 8] = [228, 69, 165, 46, 81, 203, 154, 29];

/// So11111111111111111111111111111111111111112 (wrapped SOL).
pub const WSOL: Key = [
    6, 155, 136, 87, 254, 171, 129, 132, 251, 104, 127, 99, 70, 24, 192, 53, 218, 196, 57, 220, 26, 235, 59, 85, 152,
    160, 240, 0, 0, 0, 0, 1,
];

#[derive(Clone, Debug, Default)]
pub struct Create {
    pub name: String,
    pub symbol: String,
    pub mint: Key,
    pub creator: Key,
    pub timestamp: i64,
    pub mayhem: bool,
    pub quote_mint: Option<Key>,
    /// research outputs only (all_creates): metadata uri and the create event's reserves / supply
    pub uri: String,
    pub vtr: Option<u64>,
    pub vsr: Option<u64>,
    pub rtr: Option<u64>,
    pub supply: Option<u64>,
    /// --scope research: the create's explicit `virtual_quote_reserves` (after quote_mint), if present
    pub vqr: Option<u64>,
}

impl Create {
    /// skadoosh's scope: priced in SOL (quote mint absent, all zeros, or wrapped SOL), not mayhem mode.
    pub fn in_scope(&self) -> bool {
        !self.mayhem && self.quote_mint.is_none_or(|q| q == [0u8; 32] || q == WSOL)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Trade {
    pub mint: Key,
    pub sol: u64,
    pub tokens: u64,
    pub is_buy: bool,
    pub user: Key,
    pub timestamp: i64,
    pub vsr: u64,
    pub vtr: u64,
    pub rsr: u64,
    pub rtr: u64,
    pub fee_bps: Option<u64>,
    pub creator_fee_bps: Option<u64>,
}

#[derive(Clone, Debug)]
pub enum Event {
    Create(Box<Create>),
    Trade(Trade),
    Complete,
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
    fn i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.take(8)?.try_into().ok()?))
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

/// The quote tail of a trade event, read after `creator_fee_basis_points`: creator_fee u64, track_volume bool,
/// total_unclaimed u64, total_claimed u64, current_sol_volume u64, last_update_timestamp i64, ix_name string, then
/// 37 bytes (71 when an optional 34-byte block is present) before quote_mint and 3 u64s (quote_amount,
/// virtual_quote_reserves, real_quote_reserves). Layout measured on the recordings (tail after ix_name 117/125 bytes,
/// or 151/159 with the optional block); anything else gives None (the engine then falls back to k = vq0 * vtr0).
/// (ported from research/engine-nonsol)
fn quote_tail(r: &mut R) -> Option<(Key, u64, u64, u64)> {
    r.u64()?;
    r.b()?;
    r.u64()?;
    r.u64()?;
    r.u64()?;
    r.i64()?;
    r.string()?;
    let rest = r.0;
    let off = match rest.len() {
        117 | 125 => 37,
        151 | 159 => 71,
        _ => return None,
    };
    let b = rest.get(off..off + 56)?;
    let q: Key = b[..32].try_into().ok()?;
    let u = |i: usize| u64::from_le_bytes(b[32 + 8 * i..40 + 8 * i].try_into().unwrap());
    Some((q, u(0), u(1), u(2)))
}

/// An event from discriminator + Borsh payload.
pub fn decode_bytes(bytes: &[u8]) -> Option<Event> {
    let disc: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
    let mut r = R(&bytes[8..]);
    match disc {
        D_TRADE => {
            let mut t = Trade {
                mint: r.key()?,
                sol: r.u64()?,
                tokens: r.u64()?,
                is_buy: r.b()?,
                user: r.key()?,
                timestamp: r.i64()?,
                vsr: r.u64()?,
                vtr: r.u64()?,
                ..Default::default()
            };
            t.rsr = r.u64().unwrap_or(0);
            t.rtr = r.u64().unwrap_or(0);
            if r.key().is_some() {
                t.fee_bps = r.u64();
                if r.u64().is_some() && r.key().is_some() {
                    t.creator_fee_bps = r.u64();
                    // non-SOL curves (nonsol research): sol_amount and the SOL reserves are 0; the event's tail carries
                    // quote_mint, quote_amount, virtual_quote_reserves, real_quote_reserves. They replace the zero SOL
                    // fields (in the QUOTE token's raw units); the engine converts them to the SOL-equivalent scale.
                    // SOL trades (non-zero SOL fields) are never touched.
                    if t.sol == 0 && t.vsr == 0 {
                        if let Some((q, amt, vq, rq)) = quote_tail(&mut r) {
                            if q != [0u8; 32] && q != WSOL && vq > 0 {
                                t.sol = amt;
                                t.vsr = vq;
                                t.rsr = rq;
                            }
                        }
                    }
                }
            }
            Some(Event::Trade(t))
        }
        D_CREATE => {
            let name = r.string()?;
            let symbol = r.string()?;
            let uri = r.string()?;
            let mint = r.key()?;
            let _curve = r.key()?;
            let _user = r.key()?;
            let creator = r.key()?;
            let timestamp = r.i64()?;
            let mut c = Create { name, symbol, mint, creator, timestamp, uri, ..Default::default() };
            // vtr, vsr, rtr, supply, token program, mayhem, cashback, quote mint
            c.vtr = r.u64();
            c.vsr = c.vtr.and_then(|_| r.u64());
            c.rtr = c.vsr.and_then(|_| r.u64());
            c.supply = c.rtr.and_then(|_| r.u64());
            let ok = c.supply.is_some() && r.key().is_some();
            if ok {
                if let Some(m) = r.b() {
                    c.mayhem = m;
                    if r.b().is_some() {
                        c.quote_mint = r.key();
                        if c.quote_mint.is_some() {
                            c.vqr = r.u64();
                        }
                    }
                }
            }
            Some(Event::Create(Box::new(c)))
        }
        D_COMPLETE => Some(Event::Complete),
        _ => None,
    }
}

/// Events in log lines, in log order. `lines` yields each log line (already unescaped).
pub struct LogReader {
    /// Per invoke level: is it pump.fun.
    stack: Vec<bool>,
}

impl LogReader {
    pub fn new() -> Self {
        LogReader { stack: Vec::with_capacity(8) }
    }
    pub fn line(&mut self, line: &str, out: &mut Vec<Event>) {
        if let Some(data) = line.strip_prefix("Program data: ") {
            if self.stack.last().copied() == Some(true) {
                // discriminator first: skip events we don't read without decoding them whole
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
                if let Ok(bytes) = STANDARD.decode(data) {
                    if let Some(e) = decode_bytes(&bytes) {
                        out.push(e);
                    }
                }
            }
            return;
        }
        let mut parts = line.split(' ');
        if parts.next() == Some("Program") {
            if let (Some(p), Some(w)) = (parts.next(), parts.next()) {
                match w {
                    "invoke" => self.stack.push(p == PUMP_FUN),
                    "success" | "failed:" => {
                        self.stack.pop();
                    }
                    _ => {}
                }
            }
        }
    }
}

/// How a launch transaction was built (skadoosh `stream.fingerprint`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Fingerprint {
    pub cu_price: Option<u64>,
    pub tip_lamports: u64,
    pub alt: bool,
}

const COMPUTE_BUDGET: &str = "ComputeBudget111111111111111111111111111111";
const TIP_ACCOUNTS: [&str; 31] = [
    "DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL", "ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt",
    "96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5", "ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49",
    "HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe", "Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY",
    "DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh", "3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT",
    "HWEoBxYs7ssKuudEjzjmpfJVX7Dvi7wescFsVx2L5yoY", "95cfoy472fcQHaw4tPGBTKpn6ZQnfEPfBgDQx6gcRmRg",
    "3UQUKjhMKaY2S6bjcQD6yHB7utcZt5bfarRCmctpRtUd", "FogxVNs6Mm2w9rnGL1vkARSwJxvLE8mujTv3LK8RnUhF",
    "NextbLoCkVtMGcV47JzewQdvBpLqT9TxQFozQkN98pE", "NexTbLoCkWykbLuB1NkjXgFWkX9oAtcoagQegygXXA2",
    "NeXTBLoCKs9F1y5PJS9CKrFNNLU1keHW71rfh7KgA1X", "NexTBLockJYZ7QD7p2byrUa6df8ndV2WSd8GkbWqfbb",
    "neXtBLock1LeC67jYd1QdAa32kbVeubsfPNTJC1V5At", "nEXTBLockYgngeRmRrjDV31mGSekVPqZoMGhQEZtPVG",
    "NEXTbLoCkB51HpLBLojQfpyVAMorm3zzKg7w9NFdqid", "nextBLoCkPMgmG8ZgJtABeScP35qLa2AMCNKntAP7Xc",
    "7toBU3inhmrARGngC7z6SjyP85HgGMmCTEwGNRAcYnEK", "6fQaVhYZA4w3MBSXjJ81Vf6W1EDYeUPXpgVQ6UQyU1Av",
    "4HiwLEP2Bzqj3hM2ENxJuzhcPCdsafwiet3oGkMkuQY4", "8mR3wB1nh4D6J9RUCugxUpc6ya8w38LPxZ3ZjcBhgzws",
    "6SiVU5WEwqfFapRuYCndomztEwDjvS5xgtEof3PLEGm9", "TpdxgNJBWZRL8UXF5mrEsyWxDWx9HQexA9P1eTWQ42p",
    "D8f3WkQu6dCF33cZxuAsrKHrGsqGP2yvAHf8mX6RXnwf", "GQPFicsy3P3NXxB5piJohoxACqTvWE9fKpLgdsMduoHE",
    "Ey2JEr8hDkgN8qKJGrLf2yFjRhW7rab99HVxwi5rcvJE", "4iUgjMT8q2hNZnLuhpqZ1QtiV8deFPy2ajvvjEpKKgsS",
    "3Rz8uD83QsU8wKvZbgWAPvCNDU6Fy8TSZTMcPm3RB6zt",
];

/// The operator fingerprint of a launch's create transaction, exactly as the research read it
/// (scratch/fp_extract.py): the top-level instruction tokens (`k_ix`), the compute-unit price, the system transfers
/// ("tips": every top-level system transfer, any destination), address-table use (message.addressTableLookups), the
/// signer count, the fee payer (account 0) and the transaction's signature (hash, as trades carry it).
#[derive(Clone, Debug, Default)]
pub struct FpTx {
    pub k_ix: String,
    pub cu_price: u64,
    pub tip: u64,
    pub n_tip: u32,
    pub alt: bool,
    pub n_signers: u32,
    pub payer: Key,
    pub sig: u64,
}

const SYSTEM: &str = "11111111111111111111111111111111";

/// fp_extract.py's SHORT program names.
fn short(pid: Option<&str>) -> &'static str {
    match pid {
        Some(PUMP_FUN) => "P",
        Some(COMPUTE_BUDGET) => "C",
        Some(SYSTEM) => "S",
        Some("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL") => "A",
        Some("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA") => "T",
        Some("TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb") => "Z",
        Some("MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr") => "M",
        _ => "X",
    }
}

/// fp_extract.py's per-transaction fields from the `transaction` object (None when it has no account keys).
fn read_fp(tx: &sonic_rs::Value) -> Option<FpTx> {
    use sonic_rs::{JsonContainerTrait, JsonValueTrait};
    let msg = tx.pointer(&["transaction", "message"])?;
    let keys = msg.get("accountKeys").and_then(|a| a.as_array())?;
    if keys.is_empty() {
        return None;
    }
    let mut f = FpTx::default();
    let k0 = keys.get(0)?;
    let payer = k0.get("pubkey").and_then(|p| p.as_str()).or_else(|| k0.as_str()).unwrap_or("");
    f.payer = from_b58(payer).unwrap_or([0u8; 32]);
    f.n_signers = keys.iter().filter(|k| k.is_object() && k.get("signer").is_some_and(|s| s.as_bool() == Some(true))).count() as u32;
    f.alt = msg.get("addressTableLookups").and_then(|a| a.as_array()).is_some_and(|a| !a.is_empty());
    let empty = sonic_rs::Array::new();
    let ins = msg.get("instructions").and_then(|a| a.as_array()).unwrap_or(&empty);
    let mut toks: Vec<String> = Vec::with_capacity(ins.len());
    for ix in ins.iter() {
        let pid = ix.get("programId").and_then(|p| p.as_str());
        let mut s = short(pid).to_string();
        let data = || ix.get("data").and_then(|d| d.as_str()).unwrap_or("");
        let parsed = ix.get("parsed").filter(|p| p.is_object());
        if pid == Some(COMPUTE_BUDGET) {
            if let Ok(b) = bs58::decode(data()).into_vec() {
                if b.first() == Some(&3) && b.len() >= 9 {
                    f.cu_price = u64::from_le_bytes(b[1..9].try_into().unwrap());
                    s = "Cp".into();
                } else if b.first() == Some(&2) && b.len() >= 5 {
                    s = "Cl".into();
                }
            }
        } else if pid == Some(PUMP_FUN) {
            if let Ok(b) = bs58::decode(data()).into_vec() {
                s = String::from("P");
                for x in b.iter().take(2) {
                    s.push_str(&format!("{x:02x}"));
                }
            }
        } else if s == "S" && parsed.is_some_and(|p| p.get("type").and_then(|t| t.as_str()) == Some("transfer")) {
            let lam = parsed.unwrap().pointer(&["info", "lamports"]).and_then(|x| x.as_u64()).unwrap_or(0);
            f.tip += lam;
            f.n_tip += 1;
            s = "St".into();
        } else if let Some(p) = parsed {
            let t = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
            s.extend(t.chars().take(6));
        }
        toks.push(s);
    }
    f.k_ix = toks.join(">");
    Some(f)
}

/// A full transaction (`transactionNotification`): its pump.fun events (self-CPI copies, execution order), its
/// fingerprint and the research's operator fingerprint. `None` if the transaction failed.
pub fn read_full_tx(raw: &[u8], out: &mut Vec<Event>) -> Option<(Fingerprint, Option<FpTx>)> {
    use sonic_rs::{JsonContainerTrait, JsonValueTrait};
    let v: sonic_rs::Value = sonic_rs::from_slice(raw).ok()?;
    let tx = v.pointer(&["params", "result", "transaction"])?;
    if let Some(err) = tx.pointer(&["meta", "err"]) {
        if !err.is_null() {
            return None;
        }
    }
    let fpx = read_fp(tx);
    let empty = sonic_rs::Array::new();
    let top = tx.pointer(&["transaction", "message", "instructions"]).and_then(|a| a.as_array()).unwrap_or(&empty);
    let mut inner: Vec<(u64, &sonic_rs::Array)> = Vec::new();
    if let Some(groups) = tx.pointer(&["meta", "innerInstructions"]).and_then(|g| g.as_array()) {
        for g in groups.iter() {
            if let (Some(i), Some(l)) = (g.get("index").and_then(|x| x.as_u64()), g.get("instructions").and_then(|x| x.as_array())) {
                inner.push((i, l));
            }
        }
    }
    let mut fp = Fingerprint::default();
    let mut each = |ix: &sonic_rs::Value, fp: &mut Fingerprint| {
        let program = ix.get("program").and_then(|p| p.as_str());
        let program_id = ix.get("programId").and_then(|p| p.as_str());
        if program == Some("system") {
            if let Some(parsed) = ix.get("parsed") {
                if parsed.get("type").and_then(|t| t.as_str()) == Some("transfer") {
                    if let Some(info) = parsed.get("info") {
                        if let (Some(l), Some(d)) = (info.get("lamports").and_then(|x| x.as_u64()), info.get("destination").and_then(|x| x.as_str())) {
                            if TIP_ACCOUNTS.contains(&d) {
                                fp.tip_lamports += l;
                            }
                        }
                    }
                }
            }
            return;
        }
        if program.is_some() {
            return;
        }
        let Some(data) = ix.get("data").and_then(|d| d.as_str()) else { return };
        if program_id == Some(COMPUTE_BUDGET) {
            if let Ok(b) = bs58::decode(data).into_vec() {
                if b.first() == Some(&3) && b.len() >= 9 {
                    fp.cu_price = Some(u64::from_le_bytes(b[1..9].try_into().unwrap()));
                }
            }
        } else if program_id == Some(PUMP_FUN) {
            if let Ok(b) = bs58::decode(data).into_vec() {
                if b.len() > 16 && b[..8] == CPI_PREFIX {
                    if let Some(e) = decode_bytes(&b[8..]) {
                        out.push(e);
                    }
                }
            }
        }
    };
    for (i, ix) in top.iter().enumerate() {
        each(ix, &mut fp);
        for (gi, l) in &inner {
            if *gi == i as u64 {
                for ix in l.iter() {
                    each(ix, &mut fp);
                }
            }
        }
    }
    if let Some(la) = tx.pointer(&["meta", "loadedAddresses"]) {
        let nonempty = |k: &str| la.get(k).and_then(|a| a.as_array()).is_some_and(|a| !a.is_empty());
        fp.alt = nonempty("writable") || nonempty("readonly");
    }
    Some((fp, fpx))
}

pub fn b58(k: &Key) -> String {
    bs58::encode(k).into_string()
}

pub fn from_b58(s: &str) -> Option<Key> {
    let mut out = [0u8; 32];
    match bs58::decode(s).onto(&mut out) {
        Ok(32) => Some(out),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wsol() {
        assert_eq!(super::from_b58("So11111111111111111111111111111111111111112").unwrap(), super::WSOL);
    }
}
