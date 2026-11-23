//! aiden-live's slow threads, so the hot thread never waits:
//! * `rpc`: one thread, rate-limited (Options::rpc_max_rps, exponential backoff on 429): the blockhash with its
//!   lastValidBlockHeight, the wallet's balance, and the trader's requests (statuses, a landed transaction, token
//!   accounts, a curve's account, simulateTransaction).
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

/// The RPC thread. Periodic reads run first when due; requests queue behind them (simulations older than 60 s are
/// dropped: their answer would come too late to mean anything).
pub fn rpc_thread(url: String, key: Option<String>, opts: Options, wallet: Pubkey, rx: Receiver<ToRpc>, tx: Sender<FromRpc>) {
    let mut rpc = Rpc::new(&url, key, opts.rpc_max_rps);
    let mut chain_at = Instant::now() - Duration::from_secs(600);
    let mut balance_at = Instant::now() - Duration::from_secs(600);
    let mut queue: VecDeque<(Instant, ToRpc)> = VecDeque::new();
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
            if let Ok(m) = rx.recv_timeout(Duration::from_millis(20)) {
                queue.push_back((Instant::now(), m));
            }
            continue;
        };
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
