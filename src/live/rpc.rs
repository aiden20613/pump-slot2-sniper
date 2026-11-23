//! aiden-live's slow threads, so the hot thread never waits:
//! * `rpc`: one thread, rate-limited (Options::rpc_max_rps, exponential backoff on 429): the blockhash with its
//!   lastValidBlockHeight, the wallet's balance, and the trader's requests (statuses, a landed transaction, token
//!   accounts, a curve's account, simulateTransaction).
//!   At low priority (only when nothing else is queued) it also reads every transaction of each closed live position
//!   back (getTransaction, finalized) and sums our wallet's SOL change: the position's P&L as the chain booked it.
//! * `sender` (spawned ONLY when LIVE_SEND=1): each signed transaction to Helius Sender (skipPreflight, maxRetries 0)
//!   over a kept-alive connection, pinged while idle.
//! Every URL may carry a key: every error string is redacted before it leaves these threads.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use crossbeam_channel::{Receiver, Sender};
use serde_json::{Value, json};

use crate::cfg::{Options, redact};
use crate::sol::{Pubkey, b58};

#[derive(Clone, Debug)]
pub struct Status {
    pub err: Option<Value>,
    pub slot: u64,
}

#[derive(Clone, Debug)]
pub struct Holding {
    pub mint: String,
    pub amount: u64,
    pub account: String,
    pub program: String,
}

#[derive(Clone, Debug)]
pub struct SimResult {
    pub err: Option<Value>,
    pub logs: Vec<String>,
    pub units: Option<u64>,
}

pub enum ToRpc {
    Statuses(Vec<String>),
    Transaction(String),
    Holdings,
    Curve(String),
    TokenBalance(String, String),
    /// (tag, wire bytes, sigVerify): tag routes the answer back
    Simulate(String, Vec<u8>, bool),
    Exists(String, Pubkey),
    /// low priority: our wallet's SOL change over these signatures (a closed live position), from `closed_at` (unix s)
    ChainNet { pid: String, sigs: Vec<String>, closed_at: f64 },
}

/// A closed position's P&L as the chain booked it: the sum of our wallet's SOL change over its transactions.
#[derive(Clone, Debug)]
pub struct ChainNet {
    pub pid: String,
    pub net_lamports: i64,
    /// signatures asked
    pub total: u32,
    /// of them, found on chain (landed, failed or not)
    pub found: u32,
    /// every signature resolved: found, or provably never landed (unknown to the cluster once its blockhash expired)
    pub complete: bool,
    pub detail: String,
}

pub enum FromRpc {
    Chain { blockhash: [u8; 32], last_valid: u64 },
    Balance(u64),
    Statuses(Vec<(String, Option<Status>)>),
    Transaction(String, Option<(Option<Value>, Vec<String>, u64)>),
    Holdings(Vec<Holding>),
    Curve(String, Option<crate::pump::CurveAccount>),
    TokenBalance(String, Option<u64>),
    Simulated(String, Result<SimResult, String>, f64),
    Exists(String, Option<bool>),
    ChainNet(ChainNet),
    Failed(String),
}

pub struct Rpc {
    url: String,
    key: Option<String>,
    agent: ureq::Agent,
    min_gap: Duration,
    last: Instant,
    backoff: Duration,
    pub calls: u64,
    pub limited: u64,
}

impl Rpc {
    pub fn new(url: &str, key: Option<String>, rps: f64) -> Rpc {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(10)))
            .http_status_as_error(false)
            .build()
            .into();
        Rpc { url: url.to_string(), key, agent, min_gap: Duration::from_secs_f64(1.0 / rps.max(0.1)),
              last: Instant::now() - Duration::from_secs(10), backoff: Duration::ZERO, calls: 0, limited: 0 }
    }

    fn red(&self, s: String) -> String {
        redact(&s, &self.key)
    }

    /// One JSON-RPC call, after the rate limit's gap (and any backoff) since the last.
    pub fn call(&mut self, method: &str, params: Value) -> anyhow::Result<Value> {
        let gap = self.min_gap.max(self.backoff);
        let since = self.last.elapsed();
        if since < gap {
            std::thread::sleep(gap - since);
        }
        self.last = Instant::now();
        self.calls += 1;
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
        let resp = self.agent.post(&self.url).send_json(&body).map_err(|e| anyhow!(self.red(e.to_string())))?;
        let status = resp.status().as_u16();
        if status == 429 {
            self.limited += 1;
            self.backoff = (self.backoff * 2).max(Duration::from_secs(1)).min(Duration::from_secs(30));
            bail!("{method}: HTTP 429 (rate limited; backing off {:.0} s)", self.backoff.as_secs_f64());
        }
        let v: Value = resp.into_body().read_json().map_err(|e| anyhow!(self.red(format!("{method}: HTTP {status}: {e}"))))?;
        if let Some(e) = v.get("error") {
            if e["code"].as_i64() == Some(429) || e["code"].as_i64() == Some(-32429) {
                self.limited += 1;
                self.backoff = (self.backoff * 2).max(Duration::from_secs(1)).min(Duration::from_secs(30));
            }
            bail!("{method}: {}", self.red(e.to_string()));
        }
        self.backoff = Duration::ZERO;
        Ok(v.get("result").cloned().unwrap_or(Value::Null))
    }

    pub fn latest_blockhash(&mut self) -> anyhow::Result<([u8; 32], u64)> {
        let v = self.call("getLatestBlockhash", json!([{"commitment": "confirmed"}]))?;
        let hash = crate::events::from_b58(v["value"]["blockhash"].as_str().context("blockhash")?).context("blockhash")?;
        Ok((hash, v["value"]["lastValidBlockHeight"].as_u64().context("lastValidBlockHeight")?))
    }

    pub fn balance(&mut self, owner: &Pubkey) -> anyhow::Result<u64> {
        self.call("getBalance", json!([b58(owner), {"commitment": "confirmed"}]))?["value"].as_u64().context("balance")
    }

    pub fn account(&mut self, address: &Pubkey) -> anyhow::Result<Option<Vec<u8>>> {
        let v = self.call("getAccountInfo", json!([b58(address), {"encoding": "base64", "commitment": "confirmed"}]))?;
        match v["value"]["data"][0].as_str() {
            Some(d) => Ok(Some(STANDARD.decode(d)?)),
            None => Ok(None),
        }
    }

    pub fn statuses(&mut self, sigs: &[String]) -> anyhow::Result<Vec<Option<Status>>> {
        let v = self.call("getSignatureStatuses", json!([sigs]))?;
        let list = v["value"].as_array().context("statuses")?;
        Ok(list.iter().map(|s| (!s.is_null()).then(|| Status { err: s.get("err").filter(|e| !e.is_null()).cloned(), slot: s["slot"].as_u64().unwrap_or(0) })).collect())
    }

    pub fn holdings(&mut self, owner: &Pubkey) -> anyhow::Result<Vec<Holding>> {
        let mut out = Vec::new();
        for program in ["TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA", "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"] {
            let v = self.call("getTokenAccountsByOwner",
                              json!([b58(owner), {"programId": program}, {"encoding": "jsonParsed", "commitment": "confirmed"}]))?;
            for a in v["value"].as_array().cloned().unwrap_or_default() {
                let info = &a["account"]["data"]["parsed"]["info"];
                out.push(Holding {
                    mint: info["mint"].as_str().unwrap_or_default().to_string(),
                    amount: info["tokenAmount"]["amount"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0),
                    account: a["pubkey"].as_str().unwrap_or_default().to_string(),
                    program: program.to_string(),
                });
            }
        }
        Ok(out)
    }

    pub fn token_balance(&mut self, account: &str) -> anyhow::Result<Option<u64>> {
        match self.call("getTokenAccountBalance", json!([account, {"commitment": "confirmed"}])) {
            Ok(v) => Ok(v["value"]["amount"].as_str().and_then(|s| s.parse().ok())),
            Err(e) if e.to_string().contains("could not find account") => Ok(Some(0)),
            Err(e) => Err(e),
        }
    }

    pub fn transaction(&mut self, sig: &str) -> anyhow::Result<Option<(Option<Value>, Vec<String>, u64)>> {
        let v = self.call("getTransaction", json!([sig, {"encoding": "json", "commitment": "confirmed", "maxSupportedTransactionVersion": 0}]))?;
        if v.is_null() {
            return Ok(None);
        }
        let logs = v["meta"]["logMessages"].as_array().map(|a| a.iter().filter_map(|l| l.as_str().map(String::from)).collect());
        Ok(Some((v["meta"].get("err").filter(|e| !e.is_null()).cloned(), logs.unwrap_or_default(), v["slot"].as_u64().unwrap_or(0))))
    }

    /// A finalized transaction, whole (encoding json); None: not (yet) known at finalized.
    pub fn transaction_json(&mut self, sig: &str) -> anyhow::Result<Option<Value>> {
        let v = self.call("getTransaction", json!([sig, {"encoding": "json", "commitment": "finalized", "maxSupportedTransactionVersion": 0}]))?;
        Ok((!v.is_null()).then_some(v))
    }

    /// Whether the cluster knows the signature at all (searchTransactionHistory: landed at any commitment, ok or failed).
    pub fn known(&mut self, sig: &str) -> anyhow::Result<bool> {
        let v = self.call("getSignatureStatuses", json!([[sig], {"searchTransactionHistory": true}]))?;
        Ok(!v["value"][0].is_null())
    }

    /// simulateTransaction: replaceRecentBlockhash (a dry run's blockhash may be old), sigVerify as asked.
    pub fn simulate(&mut self, tx: &[u8], sig_verify: bool) -> anyhow::Result<SimResult> {
        let mut cfg = json!({"encoding": "base64", "commitment": "processed", "sigVerify": sig_verify});
        if !sig_verify {
            cfg["replaceRecentBlockhash"] = json!(true);
        }
        let v = self.call("simulateTransaction", json!([STANDARD.encode(tx), cfg]))?;
        let logs = v["value"]["logs"].as_array().map(|a| a.iter().filter_map(|l| l.as_str().map(String::from)).collect());
        Ok(SimResult { err: v["value"].get("err").filter(|e| !e.is_null()).cloned(), logs: logs.unwrap_or_default(),
                       units: v["value"]["unitsConsumed"].as_u64() })
    }
}

/// Our wallet's SOL change in one transaction (getTransaction, encoding json): postBalances - preBalances at the
/// wallet's account index (the static keys, then the loaded writable and readonly addresses, as the runtime orders
/// them). It includes everything the wallet paid or got: fees, tips, rent paid and refunded, the trade itself.
/// None: the wallet isn't in the transaction or the balances are missing.
pub fn wallet_delta(tx: &Value, wallet: &str) -> Option<i64> {
    let key_list = |v: &Value| v.as_array().map(|a| a.iter().map(|k| k.as_str().or_else(|| k["pubkey"].as_str()).unwrap_or("").to_string()).collect::<Vec<_>>()).unwrap_or_default();
    let mut keys = key_list(&tx["transaction"]["message"]["accountKeys"]);
    keys.extend(key_list(&tx["meta"]["loadedAddresses"]["writable"]));
    keys.extend(key_list(&tx["meta"]["loadedAddresses"]["readonly"]));
    let i = keys.iter().position(|k| k == wallet)?;
    let pre = tx["meta"]["preBalances"].get(i)?.as_i64()?;
    let post = tx["meta"]["postBalances"].get(i)?.as_i64()?;
    Some(post - pre)
}

/// first read of a closed position's transactions (finalized lags landing by ~15 s), then the retry gap
const CHAIN_FIRST_S: f64 = 15.0;
const CHAIN_RETRY_S: f64 = 10.0;
/// a signature still unknown this long after the close never landed (its blockhash, fetched before it was signed and
/// so before the close, expired after ~60-80 s): it counts as 0
const CHAIN_NOT_LANDED_S: f64 = 90.0;
/// give up: the position keeps the estimate (chain_complete false)
const CHAIN_GIVE_UP_S: f64 = 130.0;

struct ChainJob {
    pid: String,
    closed_at: f64,
    /// CHAIN_GIVE_UP_S after the close, or a minute after it was queued (a position re-queued at a restart)
    give_up_at: f64,
    /// (signature, None: unresolved | Some(None): never landed | Some(Some(delta)), next try (unix s))
    sigs: Vec<(String, Option<Option<i64>>, f64)>,
    errors: u32,
}

impl ChainJob {
    fn new(pid: String, sigs: Vec<String>, closed_at: f64, now: f64) -> ChainJob {
        ChainJob { pid, closed_at, give_up_at: (closed_at + CHAIN_GIVE_UP_S).max(now + 60.0),
                   sigs: sigs.into_iter().map(|s| (s, None, closed_at + CHAIN_FIRST_S)).collect(), errors: 0 }
    }

    fn due(&self, now: f64) -> bool {
        now >= self.give_up_at || self.sigs.iter().all(|s| s.1.is_some()) || self.sigs.iter().any(|s| s.1.is_none() && s.2 <= now)
    }

    fn result(&self, complete: bool) -> ChainNet {
        let found: Vec<i64> = self.sigs.iter().filter_map(|s| s.1.flatten()).collect();
        let open = self.sigs.iter().filter(|s| s.1.is_none()).count();
        let never = self.sigs.iter().filter(|s| s.1 == Some(None)).count();
        ChainNet { pid: self.pid.clone(), net_lamports: found.iter().sum(), total: self.sigs.len() as u32, found: found.len() as u32, complete,
                   detail: format!("{} found, {never} never landed, {open} unresolved, {} rpc errors", found.len(), self.errors) }
    }

    /// One RPC call for the first due signature. Some: the job is done.
    fn step(&mut self, rpc: &mut Rpc, wallet: &str, now: f64) -> Option<ChainNet> {
        if self.sigs.iter().all(|s| s.1.is_some()) {
            return Some(self.result(true));
        }
        if now >= self.give_up_at {
            return Some(self.result(false));
        }
        let age = now - self.closed_at;
        let i = self.sigs.iter().position(|s| s.1.is_none() && s.2 <= now)?;
        let sig = self.sigs[i].0.clone();
        match rpc.transaction_json(&sig) {
            Ok(Some(tx)) => match wallet_delta(&tx, wallet) {
                Some(d) => self.sigs[i].1 = Some(Some(d)),
                // not ours (can't happen for our own signatures): nothing of our wallet moved
                None => self.sigs[i].1 = Some(Some(0)),
            },
            Ok(None) if age >= CHAIN_NOT_LANDED_S => match rpc.known(&sig) {
                Ok(false) => self.sigs[i].1 = Some(None),
                Ok(true) => self.sigs[i].2 = now + CHAIN_RETRY_S,
                Err(_) => {
                    self.errors += 1;
                    self.sigs[i].2 = now + CHAIN_RETRY_S;
                }
            },
            Ok(None) => self.sigs[i].2 = now + CHAIN_RETRY_S,
            Err(_) => {
                self.errors += 1;
                self.sigs[i].2 = now + CHAIN_RETRY_S;
            }
        }
        self.sigs.iter().all(|s| s.1.is_some()).then(|| self.result(true))
    }
}

/// The RPC thread. Periodic reads run first when due; requests queue behind them (simulations older than 60 s are
/// dropped: their answer would come too late to mean anything).
pub fn rpc_thread(url: String, key: Option<String>, opts: Options, wallet: Pubkey, rx: Receiver<ToRpc>, tx: Sender<FromRpc>) {
    let mut rpc = Rpc::new(&url, key, opts.rpc_max_rps);
    let mut chain_at = Instant::now() - Duration::from_secs(600);
    let mut balance_at = Instant::now() - Duration::from_secs(600);
    let mut queue: VecDeque<(Instant, ToRpc)> = VecDeque::new();
    let mut chain: Vec<ChainJob> = Vec::new();
    let wallet_s = b58(&wallet);
    // the last trader request served: chain reads wait while the trader is busy (statuses of sends in flight)
    let mut last_req = Instant::now();
    loop {
        while let Ok(m) = rx.try_recv() {
            queue.push_back((Instant::now(), m));
        }
        if chain_at.elapsed() >= Duration::from_millis(opts.blockhash_every_ms) {
            chain_at = Instant::now();
            match rpc.latest_blockhash() {
                Ok((blockhash, last_valid)) => {
                    let _ = tx.send(FromRpc::Chain { blockhash, last_valid });
                }
                Err(e) => {
                    let _ = tx.send(FromRpc::Failed(format!("blockhash: {e:#}")));
                }
            }
            continue;
        }
        if balance_at.elapsed() >= Duration::from_millis(opts.balance_every_ms) {
            balance_at = Instant::now();
            match rpc.balance(&wallet) {
                Ok(b) => {
                    let _ = tx.send(FromRpc::Balance(b));
                }
                Err(e) => {
                    let _ = tx.send(FromRpc::Failed(format!("balance: {e:#}")));
                }
            }
            continue;
        }
        let Some((at, req)) = queue.pop_front() else {
            // idle: one low-priority chain read (closed positions' transactions), else wait for requests
            let now = crate::trader::now();
            let quiet = last_req.elapsed() >= Duration::from_millis(1500);
            if let Some(i) = chain.iter().position(|j| j.due(now)).filter(|_| quiet) {
                if let Some(r) = chain[i].step(&mut rpc, &wallet_s, now) {
                    chain.remove(i);
                    let _ = tx.send(FromRpc::ChainNet(r));
                }
                continue;
            }
            if let Ok(m) = rx.recv_timeout(Duration::from_millis(20)) {
                queue.push_back((Instant::now(), m));
            }
            continue;
        };
        if let ToRpc::ChainNet { pid, sigs, closed_at } = req {
            chain.retain(|j| j.pid != pid);
            chain.push(ChainJob::new(pid, sigs, closed_at, crate::trader::now()));
            continue;
        }
        last_req = Instant::now();
        let reply = match req {
            ToRpc::Statuses(sigs) => rpc.statuses(&sigs).map(|st| FromRpc::Statuses(sigs.into_iter().zip(st).collect())),
            ToRpc::Transaction(sig) => rpc.transaction(&sig).map(|t| FromRpc::Transaction(sig, t)),
            ToRpc::Holdings => rpc.holdings(&wallet).map(FromRpc::Holdings),
            ToRpc::Curve(mint) => match crate::events::from_b58(&mint) {
                Some(m) => rpc.account(&crate::pump::bonding_curve(&m)).map(|d| FromRpc::Curve(mint, d.and_then(|d| crate::pump::decode_curve(&d)))),
                None => Ok(FromRpc::Curve(mint, None)),
            },
            ToRpc::TokenBalance(id, acc) => rpc.token_balance(&acc).map(|b| FromRpc::TokenBalance(id, b)),
            ToRpc::Simulate(tag, bytes, verify) => {
                if at.elapsed() > Duration::from_secs(60) {
                    Ok(FromRpc::Simulated(tag, Err("skipped: queued over 60 s (rate limit)".into()), 0.0))
                } else {
                    let t = Instant::now();
                    let r = rpc.simulate(&bytes, verify).map_err(|e| format!("{e:#}"));
                    Ok(FromRpc::Simulated(tag, r, t.elapsed().as_secs_f64() * 1000.0))
                }
            }
            ToRpc::Exists(tag, k) => match rpc.account(&k) {
                Ok(d) => Ok(FromRpc::Exists(tag, Some(d.is_some()))),
                Err(_) => Ok(FromRpc::Exists(tag, None)),
            },
            ToRpc::ChainNet { .. } => continue,
        };
        let _ = tx.send(reply.unwrap_or_else(|e| FromRpc::Failed(format!("{e:#}"))));
    }
}

pub struct ToSend {
    pub signature: String,
    pub bytes: Vec<u8>,
}

pub struct FromSend {
    pub signature: String,
    pub ok: bool,
    pub error: Option<String>,
    pub ms: f64,
}

/// A sender thread (exists only with LIVE_SEND=1): posts each transaction to Helius Sender; pings while idle.
pub fn sender_thread(url: String, key: Option<String>, rx: Receiver<ToSend>, tx: Sender<FromSend>) {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .http_status_as_error(false)
        .max_idle_age(Duration::from_secs(120))
        .build()
        .into();
    let ping_url = {
        let base = url.split('?').next().unwrap_or(&url).to_string();
        base.replace("/fast", "/ping")
    };
    let mut last = Instant::now() - Duration::from_secs(60);
    loop {
        let wait = Duration::from_secs(15).saturating_sub(last.elapsed()).max(Duration::from_millis(1));
        match rx.recv_timeout(wait) {
            Ok(job) => {
                let started = Instant::now();
                let body = json!({"jsonrpc": "2.0", "id": 1, "method": "sendTransaction",
                                  "params": [STANDARD.encode(&job.bytes), {"encoding": "base64", "skipPreflight": true, "maxRetries": 0}]});
                let result = agent.post(&url).send_json(&body).map_err(|e| e.to_string())
                    .and_then(|r| r.into_body().read_json::<Value>().map_err(|e| e.to_string()));
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                let (ok, error) = match result {
                    Ok(v) if v.get("error").is_none() => (true, None),
                    Ok(v) => (false, Some(redact(&v["error"].to_string(), &key))),
                    Err(e) => (false, Some(redact(&e, &key))),
                };
                let _ = tx.send(FromSend { signature: job.signature, ok, error, ms });
                last = Instant::now();
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                if last.elapsed() >= Duration::from_secs(15) {
                    let _ = agent.get(&ping_url).call();
                    last = Instant::now();
                }
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WALLET: &str = "66ESxhQPHHUcZzKa29SYvCL7ta5ku5QKXRkdXf8cuo4d";
    /// getTransaction (json, v0) of a real buy of ours ('United States Energy Fund'): pump.fun moved 650240 lamports of
    /// rent into a new creator fee vault on top of the creator fee, which the TradeEvent estimate missed.
    const BUY_TX: &str = include_str!("testdata/buy_tx_creator_vault_rent.json");

    #[test]
    fn wallet_delta_of_a_recorded_buy() {
        let tx: Value = serde_json::from_str(BUY_TX).unwrap();
        // the wallet's whole change: 0.1 SOL spend + protocol / creator fees + 650240 vault rent + ATA rent + fee + tip
        assert_eq!(wallet_delta(&tx, WALLET), Some(-102_382_080));
        assert_eq!(wallet_delta(&tx, "11111111111111111111111111111112"), None);
    }

    #[test]
    fn wallet_delta_finds_loaded_addresses_and_failed_txs() {
        let mut tx: Value = serde_json::from_str(BUY_TX).unwrap();
        // a failed transaction still books its fee: the balances, not the error, decide
        tx["meta"]["err"] = json!({"InstructionError": [3, {"Custom": 6042}]});
        assert_eq!(wallet_delta(&tx, WALLET), Some(-102_382_080));
        // an address from a lookup table sits after the static keys
        let n = tx["transaction"]["message"]["accountKeys"].as_array().unwrap().len();
        tx["meta"]["loadedAddresses"]["writable"] = json!(["Lkd1111111111111111111111111111111111111111"]);
        tx["meta"]["preBalances"].as_array_mut().unwrap().push(json!(1_000));
        tx["meta"]["postBalances"].as_array_mut().unwrap().push(json!(4_000));
        assert_eq!(wallet_delta(&tx, "Lkd1111111111111111111111111111111111111111"), Some(3_000));
        assert_eq!(tx["meta"]["preBalances"].as_array().unwrap().len(), n + 1);
    }

    #[test]
    fn chain_job_sums_resolved_and_waits() {
        let mut j = ChainJob::new("p".into(), vec!["a".into(), "b".into(), "c".into()], 1000.0, 1000.0);
        assert!(!j.due(1010.0));
        assert!(j.due(1015.0));
        j.sigs[0].1 = Some(Some(-50_000_000));
        j.sigs[1].1 = Some(Some(60_000_000));
        let r = j.result(false);
        assert_eq!((r.net_lamports, r.found, r.total, r.complete), (10_000_000, 2, 3, false));
        j.sigs[2].1 = Some(None);
        let r = j.result(true);
        assert_eq!((r.net_lamports, r.found, r.total, r.complete), (10_000_000, 2, 3, true));
        // give-up time makes an unresolved job due
        let k = ChainJob::new("q".into(), vec!["x".into()], 0.0, 0.0);
        assert!(k.due(CHAIN_GIVE_UP_S));
        // re-queued long after its close (a restart): a minute to read it, not an instant give-up
        let r = ChainJob::new("r".into(), vec!["x".into()], 0.0, 5000.0);
        assert_eq!(r.give_up_at, 5060.0);
    }
}
