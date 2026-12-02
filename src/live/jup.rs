//! The Jupiter sale of a coin whose bonding curve completed while held (it migrated to the PumpSwap AMM, so the
//! curve sale fails 6005). Its own worker thread (never the hot thread): quote -> swap -> check -> sign ->
//! simulate (sigVerify on; our wallet's SOL change must match the swap) -> send through the Helius RPC (maxRetries 5)
//! -> confirm (getSignatureStatuses) -> the real proceeds from getTransaction's pre/post SOL balance of our wallet.
//! Re-quoted every 3 s up to JUP_GIVE_UP_S; the slippage widens to any price when JUP_ANY_PRICE=1.
//!
//! The swap transaction comes from Jupiter, so it is checked before it is signed: a version-0 message, one signer,
//! our wallet as the fee payer, top-level programs only ComputeBudget / System / Token / Token-2022 / ATA /
//! Jupiter v6, no System transfer except to our own wSOL account, no token Approve / SetAuthority, closes only to us,
//! a priority fee under 3x JUP_PRIORITY_LAMPORTS; and the simulation's SOL change of our wallet must be at least the
//! quote's minimum out minus fees and rent (anything a CPI would siphon off fails that).
//!
//! Dry positions (and `aiden-live jup-sim <mint>`) stop after the simulation: nothing is sent. A job is sent only
//! when the thread was started with LIVE_SEND=1 AND the job isn't dry.

use std::time::{Duration, Instant};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use crossbeam_channel::{Receiver, Sender};
use ed25519_dalek::{Signer, SigningKey};
use serde_json::{Value, json};

use crate::cfg::redact;
use crate::pump::P;
use crate::rpc::Rpc;
use crate::sol::{Pubkey, b58, key};

pub const SOL_MINT: &str = "So11111111111111111111111111111111111111112";
pub const JUPITER_V6: &str = "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4";
const RETRY_EVERY: Duration = Duration::from_secs(3);
const WARM_EVERY: Duration = Duration::from_secs(10);
/// rent slack in the SOL-change check (a wSOL / token account Jupiter may open: ~0.00204 SOL each)
const RENT_SLACK: i64 = 2_500_000;

/// What the trader asks for (the price terms come from the current Options, so a RELOAD applies to the next job).
#[derive(Clone, Debug)]
pub struct JupJob {
    pub pid: String,
    pub mint: String,
    /// the position's tokens: live jobs sell what the wallet really holds (read first)
    pub tokens: u64,
    pub dry: bool,
    /// the fp stack: another leg of the coin shares the token account: never sell more than `tokens` on a retry
    pub own_only: bool,
    pub slippage_bps: u64,
    pub any_price: bool,
    pub give_up_s: f64,
    pub priority_lamports: u64,
    /// when the trader decided (for the timing log)
    pub trigger: Instant,
}

#[derive(Clone, Debug, Default)]
pub struct Timing {
    pub quote_ms: f64,
    pub swap_ms: f64,
    pub signed_ms: f64,
    pub simulated_ms: f64,
    pub sent_ms: f64,
    pub confirmed_ms: f64,
}

impl Timing {
    pub fn line(&self) -> String {
        format!("trigger->quote {:.0} ms, ->swap {:.0}, ->signed {:.0}, ->simulated {:.0}, ->sent {:.0}, ->confirmed {:.0}",
                self.quote_ms, self.swap_ms, self.signed_ms, self.simulated_ms, self.sent_ms, self.confirmed_ms)
    }
}

pub enum FromJup {
    Note(String),
    Sold { pid: String, signature: String, slot: u64, delta_lamports: i64, fee: u64, tokens: u64, route: String, quoted_out: u64,
           min_out: u64, slippage_bps: u64, tries: u32, timing: Timing, failed_fees: u64,
           /// every signature this job sent (the chain P&L reads them all back)
           sent: Vec<String> },
    /// dry: built, signed and simulated, never sent
    Simulated { pid: String, ok: bool, detail: String, quoted_out: u64, route: String, units: Option<u64>, timing: Timing },
    /// the wallet holds none of the coin (an earlier sale landed)
    NoTokens { pid: String, sent: Vec<String> },
    Failed { pid: String, error: String, tries: u32, failed_fees: u64, sent: Vec<String> },
}

// ---- the transaction: parse, check, sign -------------------------------------------------------------------------

fn short_vec(b: &[u8], at: usize) -> Option<(usize, usize)> {
    let (mut v, mut shift, mut i) = (0usize, 0, at);
    loop {
        let byte = *b.get(i)?;
        v |= ((byte & 0x7f) as usize) << shift;
        i += 1;
        if byte & 0x80 == 0 {
            return Some((v, i));
        }
        shift += 7;
        if shift > 14 {
            return None;
        }
    }
}

pub struct ParsedIx {
    pub program: Pubkey,
    /// static account indices (>= keys.len(): loaded from a lookup table)
    pub accounts: Vec<usize>,
    pub data: Vec<u8>,
}

pub struct Parsed {
    pub n_sigs: usize,
    /// offset of the message in the wire bytes
    pub msg_at: usize,
    pub required_sigs: usize,
    pub keys: Vec<Pubkey>,
    pub ixs: Vec<ParsedIx>,
}

/// A version-0 transaction's wire bytes: [shortvec n_sigs][n x 64][0x80, header(3), keys, blockhash, ixs, lookups].
pub fn parse(tx: &[u8]) -> Result<Parsed, String> {
    let (n_sigs, off) = short_vec(tx, 0).ok_or("no signature count")?;
    let msg_at = off + 64 * n_sigs;
    let m = tx.get(msg_at..).ok_or("too short")?;
    if m.first() != Some(&0x80) {
        return Err("not a version-0 message".into());
    }
    if m.len() < 4 {
        return Err("no header".into());
    }
    let required_sigs = m[1] as usize;
    let (nk, mut i) = short_vec(m, 4).ok_or("no account keys")?;
    let mut keys = Vec::with_capacity(nk);
    for _ in 0..nk {
        keys.push(<[u8; 32]>::try_from(m.get(i..i + 32).ok_or("keys cut")?).unwrap());
        i += 32;
    }
    i += 32; // blockhash
    let (nix, mut j) = short_vec(m, i).ok_or("no instructions")?;
    let mut ixs = Vec::with_capacity(nix);
    for _ in 0..nix {
        let pi = *m.get(j).ok_or("ix cut")? as usize;
        let program = *keys.get(pi).ok_or("program not a static key")?;
        let (na, k) = short_vec(m, j + 1).ok_or("ix accounts")?;
        let accounts: Vec<usize> = m.get(k..k + na).ok_or("ix accounts cut")?.iter().map(|x| *x as usize).collect();
        let (nd, k2) = short_vec(m, k + na).ok_or("ix data")?;
        let data = m.get(k2..k2 + nd).ok_or("ix data cut")?.to_vec();
        j = k2 + nd;
        ixs.push(ParsedIx { program, accounts, data });
    }
    short_vec(m, j).ok_or("no lookup tables section")?;
    Ok(Parsed { n_sigs, msg_at, required_sigs, keys, ixs })
}

/// The checks before signing a swap transaction someone else built. Returns the worst-case priority fee (lamports).
pub fn check(tx: &[u8], wallet: &Pubkey, max_priority: u64) -> Result<u64, String> {
    let p = parse(tx)?;
    if p.n_sigs != 1 || p.required_sigs != 1 {
        return Err(format!("{} signatures required: only our wallet may sign", p.required_sigs));
    }
    if p.keys.first() != Some(wallet) {
        return Err(format!("fee payer {} isn't our wallet", p.keys.first().map(b58).unwrap_or_default()));
    }
    let wsol_ata = crate::pump::ata(wallet, &key(SOL_MINT), &P.token);
    let allowed = [P.compute_budget, P.system, P.token, P.token_2022, P.ata, key(JUPITER_V6)];
    let acc = |ix: &ParsedIx, n: usize| ix.accounts.get(n).and_then(|i| p.keys.get(*i)).copied();
    let (mut cu_limit, mut cu_price) = (None::<u64>, 0u64);
    for (n, ix) in p.ixs.iter().enumerate() {
        if !allowed.contains(&ix.program) {
            return Err(format!("instruction {n}: unexpected program {}", b58(&ix.program)));
        }
        if ix.program == P.compute_budget {
            match ix.data.first() {
                Some(2) if ix.data.len() >= 5 => cu_limit = Some(u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as u64),
                Some(3) if ix.data.len() >= 9 => cu_price = u64::from_le_bytes(ix.data[1..9].try_into().unwrap()),
                _ => {}
            }
        } else if ix.program == P.system {
            let tag = ix.data.get(..4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
            let lamports = ix.data.get(4..12).map(|b| u64::from_le_bytes(b.try_into().unwrap())).unwrap_or(u64::MAX);
            match tag {
                // Transfer: only into our own wSOL account
                Some(2) if acc(ix, 1) == Some(wsol_ata) => {}
                // CreateAccount: rent of a small account only
                Some(0) if lamports <= 10_000_000 => {}
                _ => return Err(format!("instruction {n}: System instruction {tag:?} (to {}) not allowed",
                                        acc(ix, 1).map(|k| b58(&k)).unwrap_or("?".into()))),
            }
        } else if ix.program == P.token || ix.program == P.token_2022 {
            match ix.data.first() {
                // Approve, SetAuthority, ApproveChecked: never
                Some(4) | Some(6) | Some(13) => return Err(format!("instruction {n}: token Approve/SetAuthority not allowed")),
                // CloseAccount: its rent to us only
                Some(9) if acc(ix, 1) != Some(*wallet) => return Err(format!("instruction {n}: CloseAccount pays someone else")),
                _ => {}
            }
        }
    }
    let priority = (cu_limit.unwrap_or(1_400_000) * cu_price).div_ceil(1_000_000);
    if priority > max_priority {
        return Err(format!("priority fee {priority} lamports > {max_priority}"));
    }
    Ok(priority)
}

/// Signs a one-signer version-0 transaction in place (our signature at index 0) after checking the fee payer.
pub fn sign_v0(tx: &mut [u8], k: &SigningKey) -> Result<String, String> {
    let wallet = k.verifying_key().to_bytes();
    let p = parse(tx)?;
    if p.keys.first() != Some(&wallet) {
        return Err("the transaction's fee payer isn't this wallet".into());
    }
    if p.n_sigs == 0 {
        return Err("no room for a signature".into());
    }
    let off = p.msg_at - 64 * p.n_sigs;
    let sig = k.sign(&tx[p.msg_at..]).to_bytes();
    tx[off..off + 64].copy_from_slice(&sig);
    Ok(bs58::encode(sig).into_string())
}

// ---- one try ---------------------------------------------------------------------------------------------------

pub struct Prepared {
    pub bytes: Vec<u8>,
    pub signature: String,
    pub last_valid: u64,
    pub quoted_out: u64,
    pub min_out: u64,
    pub route: String,
    pub priority: u64,
    pub sim_err: Option<Value>,
    pub sim_logs: Vec<String>,
    pub units: Option<u64>,
    /// the simulation's SOL change of our wallet (lamports), if it could be read
    pub sim_delta: Option<i64>,
}

pub struct Jup {
    pub api: String,
    pub agent: ureq::Agent,
    pub rpc: Rpc,
    pub rpc_key: Option<String>,
    pub key: SigningKey,
    pub wallet: Pubkey,
}

fn trunc(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

impl Jup {
    pub fn new(api: &str, rpc_url: &str, rpc_key: Option<String>, rps: f64, key: SigningKey) -> Jup {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(10)))
            .http_status_as_error(false)
            .max_idle_age(Duration::from_secs(300))
            .build()
            .into();
        let wallet = key.verifying_key().to_bytes();
        Jup { api: api.trim_end_matches('/').to_string(), agent, rpc: Rpc::new(rpc_url, rpc_key.clone(), rps), rpc_key, key, wallet }
    }

    fn red(&self, s: String) -> String {
        redact(&s, &self.rpc_key)
    }

    /// Keeps the Jupiter and RPC connections open (a cheap quote / getBlockHeight).
    pub fn warm(&mut self) {
        let _ = self.agent.get(format!("{}/quote", self.api)).query("inputMint", SOL_MINT)
            .query("outputMint", "EPjFWdd5AufqSSqeM2qNBP6dW7CzQQZf6pBJp6mK6UXq")
            .query("amount", "1000000").query("slippageBps", "50").call()
            .map(|r| { let _ = r.into_body().read_to_vec(); });
        let _ = self.rpc.call("getBlockHeight", json!([{"commitment": "confirmed"}]));
    }

    /// The wallet's raw balance of `mint` (both token programs).
    pub fn token_balance(&mut self, mint: &str) -> Result<u64, String> {
        let v = self.rpc.call("getTokenAccountsByOwner", json!([b58(&self.wallet), {"mint": mint}, {"encoding": "jsonParsed", "commitment": "processed"}]))
            .map_err(|e| self.red(format!("{e:#}")))?;
        Ok(v["value"].as_array().map(|a| a.iter().filter_map(|x| x["account"]["data"]["parsed"]["info"]["tokenAmount"]["amount"].as_str()?.parse::<u64>().ok()).sum()).unwrap_or(0))
    }

    /// quote -> swap -> check -> sign -> simulate (sigVerify on). `t` collects the timings since the trigger.
    pub fn prepare(&mut self, mint: &str, amount: u64, slippage_bps: u64, priority_lamports: u64, trigger: Instant, t: &mut Timing)
                   -> Result<Prepared, String> {
        self.prepare_for(None, mint, amount, slippage_bps, priority_lamports, trigger, t)
    }

    /// `shadow`: another wallet (jup-sim only): its swap transaction, checked against it, NOT signed (all-zero
    /// signature), simulated with sigVerify off.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_for(&mut self, shadow: Option<Pubkey>, mint: &str, amount: u64, slippage_bps: u64, priority_lamports: u64, trigger: Instant,
                       t: &mut Timing) -> Result<Prepared, String> {
        let user = shadow.unwrap_or(self.wallet);
        let r = self.agent.get(format!("{}/quote", self.api)).query("inputMint", mint).query("outputMint", SOL_MINT)
            .query("amount", amount.to_string()).query("slippageBps", slippage_bps.to_string())
            .query("restrictIntermediateTokens", "true").call().map_err(|e| format!("quote: {e}"))?;
        let status = r.status().as_u16();
        let quote: Value = r.into_body().read_json().map_err(|e| format!("quote HTTP {status}: {e}"))?;
        t.quote_ms = ms(trigger);
        if status != 200 || quote.get("routePlan").is_none() {
            return Err(format!("quote HTTP {status}: {}", trunc(&quote.to_string(), 160)));
        }
        let quoted_out = quote["outAmount"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0u64);
        let min_out = quote["otherAmountThreshold"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0u64);
        let route = quote["routePlan"].as_array().map(|a| a.iter().filter_map(|x| x["swapInfo"]["label"].as_str()).collect::<Vec<_>>().join(" > "))
            .unwrap_or_default();
        let body = json!({"quoteResponse": quote, "userPublicKey": b58(&user), "wrapAndUnwrapSol": true,
                          "dynamicComputeUnitLimit": true, "prioritizationFeeLamports": priority_lamports});
        let r = self.agent.post(format!("{}/swap", self.api)).send_json(&body).map_err(|e| format!("swap: {e}"))?;
        let status = r.status().as_u16();
        let swap: Value = r.into_body().read_json().map_err(|e| format!("swap HTTP {status}: {e}"))?;
        t.swap_ms = ms(trigger);
        let Some(b64) = swap["swapTransaction"].as_str() else {
            return Err(format!("swap HTTP {status}: {}", trunc(&swap.to_string(), 160)));
        };
        let last_valid = swap["lastValidBlockHeight"].as_u64().unwrap_or(0);
        let mut bytes = STANDARD.decode(b64).map_err(|e| format!("swap transaction base64: {e}"))?;
        let priority = check(&bytes, &user, priority_lamports.saturating_mul(3) + 10_000).map_err(|e| format!("REJECTED swap transaction: {e}"))?;
        let signature = if shadow.is_none() { sign_v0(&mut bytes, &self.key)? } else { "(shadow: unsigned)".to_string() };
        t.signed_ms = ms(trigger);
        // simulate the signed bytes; our wallet's SOL after it, and before (if the RPC gives no preBalances)
        let w = b58(&user);
        let mut cfg = json!({"encoding": "base64", "commitment": "processed", "sigVerify": shadow.is_none(),
                             "accounts": {"encoding": "base64", "addresses": [w]}});
        if shadow.is_some() {
            cfg["replaceRecentBlockhash"] = json!(true);
        }
        let v = self.rpc.call("simulateTransaction", json!([STANDARD.encode(&bytes), cfg]))
            .map_err(|e| self.red(format!("simulate: {e:#}")))?;
        let val = &v["value"];
        let sim_err = val.get("err").filter(|e| !e.is_null()).cloned();
        let sim_logs: Vec<String> = val["logs"].as_array().map(|a| a.iter().filter_map(|l| l.as_str().map(String::from)).collect()).unwrap_or_default();
        let units = val["unitsConsumed"].as_u64();
        let post = val["accounts"][0]["lamports"].as_u64();
        let mut pre = val["preBalances"][0].as_u64();
        if pre.is_none() && post.is_some() {
            pre = self.rpc.call("getBalance", json!([w, {"commitment": "processed"}])).ok().and_then(|b| b["value"].as_u64());
        }
        t.simulated_ms = ms(trigger);
        let sim_delta = post.zip(pre).map(|(a, b)| a as i64 - b as i64);
        Ok(Prepared { bytes, signature, last_valid, quoted_out, min_out, route, priority, sim_err, sim_logs, units, sim_delta })
    }

    /// The simulation's SOL change must cover the minimum out less fees and rent slack.
    pub fn delta_ok(p: &Prepared) -> Result<(), String> {
        let Some(d) = p.sim_delta else { return Err("the simulation didn't return our wallet's balance".into()) };
        let floor = p.min_out as i64 - 5_000 - p.priority as i64 - RENT_SLACK;
        if d < floor {
            return Err(format!("REJECTED: the simulation moves our SOL by {d} lamports, below the swap's minimum {} less fees ({floor})", p.min_out));
        }
        Ok(())
    }

    fn send(&mut self, bytes: &[u8]) -> Result<String, String> {
        let v = self.rpc.call("sendTransaction", json!([STANDARD.encode(bytes), {"encoding": "base64", "skipPreflight": true, "maxRetries": 5}]))
            .map_err(|e| self.red(format!("send: {e:#}")))?;
        v.as_str().map(String::from).ok_or_else(|| "send: no signature".to_string())
    }

    /// Waits for `sig`: Ok(true) landed, Ok(false) expired / not seen, Err(on-chain error).
    fn confirm(&mut self, sig: &str, last_valid: u64) -> Result<bool, String> {
        let t = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(400));
            if let Ok(v) = self.rpc.call("getSignatureStatuses", json!([[sig]])) {
                let s = &v["value"][0];
                if !s.is_null() {
                    if let Some(e) = s.get("err").filter(|e| !e.is_null()) {
                        return Err(e.to_string());
                    }
                    if matches!(s["confirmationStatus"].as_str(), Some("confirmed") | Some("finalized")) {
                        return Ok(true);
                    }
                }
            }
            if t.elapsed() > Duration::from_secs(90) {
                return Ok(false);
            }
            if t.elapsed() > Duration::from_secs(20) && last_valid > 0 {
                let h = self.rpc.call("getBlockHeight", json!([{"commitment": "confirmed"}])).ok().and_then(|v| v.as_u64()).unwrap_or(0);
                if h > last_valid {
                    return Ok(false);
                }
            }
        }
    }

    /// getTransaction: (our SOL change incl. the fee, the fee, the slot).
    fn proceeds(&mut self, sig: &str) -> Option<(i64, u64, u64)> {
        for _ in 0..10 {
            if let Ok(v) = self.rpc.call("getTransaction", json!([sig, {"encoding": "json", "commitment": "confirmed", "maxSupportedTransactionVersion": 0}])) {
                if !v.is_null() {
                    let pre = v["meta"]["preBalances"][0].as_u64()?;
                    let post = v["meta"]["postBalances"][0].as_u64()?;
                    return Some((post as i64 - pre as i64, v["meta"]["fee"].as_u64().unwrap_or(0), v["slot"].as_u64().unwrap_or(0)));
                }
            }
            std::thread::sleep(Duration::from_millis(700));
        }
        None
    }

    /// The whole sale of one job (retries included).
    pub fn run(&mut self, job: &JupJob, may_send: bool, tx: &Sender<FromJup>) -> FromJup {
        let note = |m: String| {
            let _ = tx.send(FromJup::Note(m));
        };
        let short = job.mint.chars().take(8).collect::<String>();
        let send = may_send && !job.dry;
        let started = Instant::now();
        let mut tries = 0u32;
        let mut sent: Vec<String> = Vec::new();
        let mut failed_fees = 0u64;
        let mut last_err = String::new();
        loop {
            if tries > 0 {
                if started.elapsed() + RETRY_EVERY > Duration::from_secs_f64(job.give_up_s) {
                    break;
                }
                std::thread::sleep(RETRY_EVERY);
            }
            tries += 1;
            let trigger = if tries == 1 { job.trigger } else { Instant::now() };
            let slip = match (tries, job.any_price) {
                (1, _) | (_, false) => job.slippage_bps,
                (2, true) => (job.slippage_bps + 10_000) / 2,
                _ => 10_000,
            }
            .min(10_000);
            // the first try sells the position's tokens at once (its fill); later tries what the wallet really holds
            let amount = if send && (tries > 1 || job.tokens == 0) {
                match self.token_balance(&job.mint) {
                    Ok(0) => {
                        // an earlier try may have landed late
                        for s in &sent {
                            if let Ok(v) = self.rpc.call("getSignatureStatuses", json!([[s]])) {
                                if !v["value"][0].is_null() && v["value"][0]["err"].is_null() {
                                    if let Some((d, fee, slot)) = self.proceeds(s) {
                                        return FromJup::Sold { pid: job.pid.clone(), signature: s.clone(), slot, delta_lamports: d, fee, tokens: job.tokens,
                                                               route: String::new(), quoted_out: 0, min_out: 0, slippage_bps: slip, tries, timing: Timing::default(), failed_fees,
                                                               sent: sent.clone() };
                                    }
                                }
                            }
                        }
                        return FromJup::NoTokens { pid: job.pid.clone(), sent };
                    }
                    Ok(n) if job.own_only && job.tokens > 0 => n.min(job.tokens),
                    Ok(n) => n,
                    Err(e) => {
                        last_err = format!("token balance: {e}");
                        continue;
                    }
                }
            } else {
                job.tokens
            };
            let mut t = Timing::default();
            let p = match self.prepare(&job.mint, amount, slip, job.priority_lamports, trigger, &mut t) {
                Ok(p) => p,
                Err(e) => {
                    note(format!("JUPITER {short}… try {tries}: {e}"));
                    last_err = e;
                    continue;
                }
            };
            if !send {
                let ok = p.sim_err.is_none();
                let mut detail = match &p.sim_err {
                    None => format!("simulation OK ({} CU)", p.units.unwrap_or(0)),
                    Some(e) => format!("simulation error {e}: {}", p.sim_logs.iter().rev().take(3).rev().cloned().collect::<Vec<_>>().join(" | ")),
                };
                if ok {
                    if let Err(e) = Jup::delta_ok(&p) {
                        detail = format!("{detail}; {e}");
                    }
                }
                return FromJup::Simulated { pid: job.pid.clone(), ok, detail, quoted_out: p.quoted_out, route: p.route, units: p.units, timing: t };
            }
            if let Some(e) = &p.sim_err {
                last_err = format!("simulation: {e} {}", p.sim_logs.last().cloned().unwrap_or_default());
                note(format!("JUPITER {short}… try {tries} ({slip} bps): {last_err}"));
                continue;
            }
            if let Err(e) = Jup::delta_ok(&p) {
                last_err = e;
                note(format!("JUPITER {short}… try {tries}: {last_err}"));
                continue;
            }
            match self.send(&p.bytes) {
                Ok(sig) => {
                    if sig != p.signature {
                        note(format!("JUPITER {short}…: the RPC returned signature {sig}, ours {}", p.signature));
                    }
                }
                Err(e) => {
                    last_err = e;
                    note(format!("JUPITER {short}… try {tries}: {last_err}"));
                    continue;
                }
            }
            t.sent_ms = ms(trigger);
            sent.push(p.signature.clone());
            note(format!("JUPITER SENT {short}… {} via {} ({slip} bps, quote {:.6} SOL, min {:.6}); {}", &p.signature[..8], p.route,
                         p.quoted_out as f64 / 1e9, p.min_out as f64 / 1e9, t.line()));
            match self.confirm(&p.signature, p.last_valid) {
                Ok(true) => {
                    t.confirmed_ms = ms(trigger);
                    let (d, fee, slot) = self.proceeds(&p.signature).unwrap_or((p.sim_delta.unwrap_or(0), 5_000 + p.priority, 0));
                    return FromJup::Sold { pid: job.pid.clone(), signature: p.signature, slot, delta_lamports: d, fee, tokens: amount, route: p.route,
                                           quoted_out: p.quoted_out, min_out: p.min_out, slippage_bps: slip, tries, timing: t, failed_fees, sent };
                }
                Ok(false) => last_err = "not confirmed (blockhash expired)".into(),
                Err(e) => {
                    failed_fees += 5_000 + p.priority;
                    last_err = format!("failed on chain: {e}");
                }
            }
            note(format!("JUPITER {short}… try {tries}: {last_err}"));
        }
        FromJup::Failed { pid: job.pid.clone(), error: last_err, tries, failed_fees, sent }
    }
}

/// The worker thread: one job at a time; keeps its connections warm while idle.
pub fn jupiter_thread(mut j: Jup, may_send: bool, rx: Receiver<JupJob>, tx: Sender<FromJup>) {
    j.warm();
    let mut warmed = Instant::now();
    loop {
        match rx.recv_timeout(WARM_EVERY.saturating_sub(warmed.elapsed()).max(Duration::from_millis(1))) {
            Ok(job) => {
                let r = j.run(&job, may_send, &tx);
                let _ = tx.send(r);
                warmed = Instant::now();
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                j.warm();
                warmed = Instant::now();
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sol::{self, Ix};
    use ed25519_dalek::Verifier;

    fn kp(seed: u8) -> SigningKey {
        SigningKey::from_bytes(&[seed; 32])
    }

    fn tx_of(payer: &Pubkey, ixs: &[Ix]) -> Vec<u8> {
        sol::unsigned(&sol::message(payer, ixs, &[7u8; 32]))
    }

    #[test]
    fn v0_sign_round_trip() {
        let k = kp(1);
        let me = sol::pubkey_of(&k);
        let ixs = vec![crate::pump::compute_limit(200_000), crate::pump::compute_price(500_000)];
        let mut tx = tx_of(&me, &ixs);
        let sig = sign_v0(&mut tx, &k).unwrap();
        let p = parse(&tx).unwrap();
        assert_eq!(p.keys[0], me);
        let sig_bytes: [u8; 64] = tx[1..65].try_into().unwrap();
        assert_eq!(bs58::encode(sig_bytes).into_string(), sig);
        k.verifying_key().verify(&tx[p.msg_at..], &ed25519_dalek::Signature::from_bytes(&sig_bytes)).unwrap();
        // the message itself is unchanged
        assert_eq!(&tx[p.msg_at..], &sol::message(&me, &ixs, &[7u8; 32])[..]);
        assert!(check(&tx, &me, 200_000).is_ok());
    }

    #[test]
    fn rejects_foreign_payer() {
        let k = kp(1);
        let other = sol::pubkey_of(&kp(2));
        let mut tx = tx_of(&other, &[crate::pump::compute_limit(200_000)]);
        assert!(check(&tx, &sol::pubkey_of(&k), 200_000).unwrap_err().contains("fee payer"));
        assert!(sign_v0(&mut tx, &k).is_err());
    }

    #[test]
    fn rejects_sol_leaving() {
        let me = sol::pubkey_of(&kp(1));
        let thief = sol::pubkey_of(&kp(3));
        let tx = tx_of(&me, &[crate::pump::transfer(&me, &thief, 1_000_000)]);
        assert!(check(&tx, &me, 200_000).unwrap_err().contains("System"));
        // into our own wSOL account: fine
        let wsol = crate::pump::ata(&me, &key(SOL_MINT), &P.token);
        let tx = tx_of(&me, &[crate::pump::transfer(&me, &wsol, 1_000_000)]);
        assert!(check(&tx, &me, 200_000).is_ok());
        // an unknown program
        let tx = tx_of(&me, &[Ix { program: thief, accounts: vec![], data: vec![] }]);
        assert!(check(&tx, &me, 200_000).unwrap_err().contains("unexpected program"));
        // a priority fee over the cap
        let tx = tx_of(&me, &[crate::pump::compute_limit(1_000_000), crate::pump::compute_price(10_000_000)]);
        assert!(check(&tx, &me, 200_000).unwrap_err().contains("priority"));
    }
}
