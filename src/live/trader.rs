//! The live trader, on the hot thread: it takes the engine's decisions (the same ones aiden-paper makes), buys the
//! chosen model's top launches the moment they are decided, follows its fills on the feed (its own TradeEvents),
//! sells each at the backtested exits (+30% / -20% / 120 s from the launch) the moment a trade or the timer triggers,
//! and retries what fails. Everything slow (RPC, sending, disk) is another thread's, through channels.
//!
//! Sending: a transaction leaves this machine only when `armed()` holds (LIVE_SEND=1, a Helius key, a valid session
//! file, no KILL file, a funded wallet) and the sender thread exists (spawned only with LIVE_SEND=1). Otherwise every
//! transaction is built and signed exactly the same, then simulated (dry run): `dispatch` is the one place that
//! chooses.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crossbeam_channel::Sender;
use ed25519_dalek::SigningKey;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cfg::{self, Options, Paths, Settings};
use crate::engine::NM;
use crate::ev::{CreateEv, Ev, TradeEv};
use crate::events::Key;
use crate::jup::{FromJup, JupJob};
use crate::out::DecisionRec;
use crate::pump::{self, Addresses, Curve, P};
use crate::rpc::{ChainNet, FromRpc, FromSend, Holding, SimResult, ToRpc, ToSend};
use crate::sol::{self, Ix, Pubkey, b58};

/// Rent of a token account (165 bytes; Token-2022 accounts with the immutable-owner extension are ~170): 0.0021 SOL.
pub const ATA_RENT: u64 = 2_100_000;
const READ_BACK: Duration = Duration::from_secs(3);
const PENDING_SPEND: Duration = Duration::from_secs(30);
const FINAL: [&str; 3] = ["closed", "failed", "stranded"];

static DEV_I: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| crate::engine::FEATURES.iter().position(|x| *x == "dev_sol").unwrap());

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn new_id() -> String {
    let n = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{:012x}", (n ^ (n >> 17).wrapping_mul(0x9e37_79b9_7f4a_7c15)) & 0xffff_ffff_ffff)
}

pub enum ToWriter {
    State(Value),
    Positions(Value),
    Trade(Value),
    Sim(Value),
    Decision(Value),
    Alert(Value),
    Control(Value),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Buy {
    pub signature: String,
    pub signatures: Vec<String>,
    pub quote_tokens: u64,
    pub min_tokens: u64,
    pub lamports: u64,
    pub tip_slot: u64,
    pub sent_ms: f64,
    pub send_ms: Option<f64>,
    /// the decision's line read -> the buy's signed bytes (µs)
    pub build_us: u64,
    /// on_decision -> signed bytes (µs)
    pub sign_us: u64,
    pub curve: Curve,
    pub creator_now: String,
    pub hedge: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Fill {
    pub signature: Option<String>,
    pub slot: u64,
    pub slots_after_launch: i64,
    pub cost_sol: f64,
    pub tokens: u64,
    pub price: f64,
    pub ms: f64,
    pub hypothetical: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Sale {
    pub reason: Option<String>,
    pub trigger_ms: Option<f64>,
    pub trigger_x: Option<f64>,
    pub sent_ms: Option<f64>,
    pub min_sol: Option<f64>,
    pub signature: Option<String>,
    pub slot: Option<u64>,
    pub proceeds_sol: Option<f64>,
    pub price: Option<f64>,
    pub ms: Option<f64>,
    pub hypothetical: bool,
}

/// The fp stack (STACK_FP, research/stackfp R2aF): which buy of a coin a position is. Only on positions of F1 buys made
/// while STACK_FP=1 (absent otherwise: records unchanged).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StackLeg {
    /// 1: F1's buy, 2: the fp stack's 2nd buy of the same coin
    pub leg: u8,
    /// a 2nd buy was made on this coin (both legs carry it)
    pub stack: bool,
    /// the other leg's position id
    pub pair: Option<String>,
    /// the engine's fp score and fp cutoff (q98 of yesterday) at the decision
    pub fp_score: Option<f64>,
    pub fp_cut: Option<f64>,
    /// leg 1 without a 2nd buy: why not
    pub why_not: Option<String>,
    /// leg 2: the entry price its +TP / -SL are measured from = leg 1's entry once filled (the backtest sold both legs at
    /// the same moment); None = its own entry
    pub exit_entry: Option<f64>,
}

/// What a buy needs to know of the 1st leg to stack a 2nd one right behind it.
#[derive(Clone, Debug)]
struct Leg1 {
    id: String,
    spend: u64,
    tokens: u64,
    curve: Curve,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Position {
    pub id: String,
    pub mint: String,
    pub name: Option<String>,
    pub symbol: Option<String>,
    pub model: String,
    pub rule: String,
    pub score: f64,
    pub cutoff: f64,
    pub model_day: String,
    pub t0: i64,
    pub c_slot: u64,
    pub decided_slot: u64,
    pub creator: Option<String>,
    pub token_program: Option<String>,
    pub size_sol: f64,
    pub state: String,
    /// built and simulated only: never sent
    pub dry: bool,
    /// dry run only: a launch the live rule skipped (weather pause, top 2% not 1%), simulated for coverage
    pub probe: bool,
    pub opened_at: f64,
    pub buy: Option<Buy>,
    pub fill: Option<Fill>,
    pub sale: Option<Sale>,
    pub sigs: Vec<(String, String)>,
    pub tokens: Option<u64>,
    pub entry_price: Option<f64>,
    pub account: Option<String>,
    /// lamports: every transaction fee (base + priority + tip) paid
    pub tx_costs: u64,
    pub sell_attempts: u32,
    pub recounts: u32,
    pub vault_switches: u32,
    pub vault_creator: Option<String>,
    pub last_error: Option<String>,
    pub buy_errors: Vec<String>,
    pub sims: Vec<Value>,
    pub closed_at: Option<f64>,
    pub why: Option<String>,
    /// live: our wallet's SOL change over every transaction of the position once the chain has them all
    /// (`chain_complete`); until then (or if they never all come back) the estimate below
    pub net_sol: Option<f64>,
    pub ret: Option<f64>,
    /// the estimate from the TradeEvents and our own fee count (misses e.g. the creator-vault rent pump.fun charges)
    pub net_sol_est: Option<f64>,
    /// the sum of our wallet's SOL change (postBalances - preBalances) over the position's transactions: buy, hedge,
    /// failed tries, sale(s), resends; fees, tips and rent paid / refunded included
    pub chain_net_sol: Option<f64>,
    pub chain_sigs: Option<u32>,
    pub chain_sigs_found: Option<u32>,
    pub chain_complete: Option<bool>,
    pub leftover: Option<String>,
    pub sell_request: Option<String>,
    /// a manual sale (livectl.sh sell --any-price): min_sol_output 0
    pub any_price: bool,
    /// STACK_FP: leg 1 / leg 2 of a coin (absent when the fp stack is off)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stack: Option<StackLeg>,
    #[serde(skip)]
    pub sending: bool,
}

impl Position {
    pub fn open(&self) -> bool {
        !FINAL.contains(&self.state.as_str())
    }
}

struct Sent {
    kind: &'static str,
    pid: String,
    last_valid: u64,
    sent_at: Instant,
    landed_at: Option<Instant>,
    resent: bool,
    pair: Vec<String>,
}

/// What the trader knows of a launch: from its create and every trade since (the feed).
struct Coin {
    creator: Key,
    creator_now: Key,
    token_program: Option<Key>,
    c_slot: u64,
    t0: i64,
    name: String,
    symbol: String,
    curve: Curve,
    /// the curve after the last trade of slots <= c_slot + 2 (the backtest's entry)
    slot2: Curve,
    complete: bool,
    /// net tokens per wallet since the create (dry run: the stand-in holder for sale simulations)
    holders: FxHashMap<Key, i128>,
}

struct SimCtx {
    pid: String,
    mint: String,
    name: String,
    role: String,
    kind: &'static str,
    probe: bool,
    payer: String,
}

pub struct Out {
    pub rpc: Sender<ToRpc>,
    pub send: Option<Sender<ToSend>>,
    pub writer: Sender<ToWriter>,
    /// the Jupiter worker (sales of coins whose curve completed while held)
    pub jup: Sender<JupJob>,
}

#[derive(Default, Serialize)]
pub struct Stats {
    pub decisions: u64,
    pub wanted: u64,
    pub wanted_paused: u64,
    pub skipped: BTreeMap<String, u64>,
    pub buys_built: u64,
    pub hedges_built: u64,
    pub sales_built: u64,
    pub probes: u64,
    pub sims_sent: u64,
    pub sims_skipped_rate: u64,
    pub sims: BTreeMap<String, u64>,
    pub sim_verdicts: BTreeMap<String, u64>,
    pub layout_checked: u64,
    pub layout_errors: u64,
    pub layout_examples: Vec<String>,
    pub rpc_errors: u64,
    pub foreign_trades: u64,
    pub alerts: u64,
}

pub struct Trader {
    pub settings: Settings,
    pub opts: Options,
    fingerprint: String,
    key: SigningKey,
    pub wallet: Pubkey,
    pub wallet_b58: String,
    volume: Pubkey,
    pub paths: Paths,
    helius: bool,
    pub positions: Vec<Position>,
    sent: FxHashMap<String, Sent>,
    signed: FxHashMap<String, (&'static str, String)>,
    coins: FxHashMap<Key, Coin>,
    chain: Option<([u8; 32], u64)>,
    balance: Option<u64>,
    pending: VecDeque<(Instant, u64, String)>,
    kill: bool,
    paused: Option<String>,
    session: Option<cfg::Session>,
    session_err: String,
    foreign: Option<Value>,
    dry_paused: Option<String>,
    /// (closed at, net SOL, dry, id) of every closed position (not probes): the session breaker and the totals
    closed: Vec<(f64, f64, bool, String)>,
    /// closed live positions waiting for the chain's P&L (the RPC thread reads their transactions back)
    chain_wait: FxHashMap<String, Position>,
    retries: Vec<(Instant, String)>,
    rng: u64,
    sims: FxHashMap<String, SimCtx>,
    sim_bucket: (f64, Instant),
    big_buyers: VecDeque<(Key, i64, Key)>,
    q99: [f64; NM],
    /// the paper models' q98 cutoffs (models/meta.json `cutoff`, = the engine's decision cut): status only
    pub q98: [f64; NM],
    pub model_day: String,
    last_files: Instant,
    last_follow: Instant,
    following: bool,
    last_state: Instant,
    last_prune: Instant,
    pub stats: Stats,
    lat_build: Vec<f32>,
    lat_sign: Vec<f32>,
    lines: VecDeque<Value>,
    started: f64,
    recovered: bool,
    pub max_slot: u64,
    pub clock: i64,
    fresh_payer: Option<Pubkey>,
    shadow_n: u64,
    reload_waiting: bool,
    seen_trades: rustc_hash::FxHashSet<u64>,
    errors: VecDeque<Value>,
    /// the last decision's weather: (crash30, n, paused for aiden-live, paused by the models' theta)
    weather: (f64, u32, bool, bool),
    pub meta_theta: f64,
    seen_q: VecDeque<u64>,
    /// rug memory (RUG_MEMORY_MIN): every launch's exit-rule result from the feed, rugs by folded name / symbol
    pub rug: crate::rugmem::RugMem,
    /// LIVE_MODEL=f1: the nightly F1 model (F1_MODELS_DIR, hot-reloaded); None = not loaded (no buys)
    pub f1: Option<crate::f1::F1>,
    f1_missing_logged: bool,
    /// LIVE_MODEL=f1: the rug model's launch index (always, for rug_p logging) and model (rug.txt/json, hot-reloaded)
    pub rugidx: Option<crate::rugmodel::RugIdx>,
    pub rugm: Option<crate::rugmodel::RugModel>,
    /// LIVE_MODEL=f1: the factory detector's index (always, for fac_p logging) and model (fac.txt/json/state, hot-reloaded)
    pub facidx: Option<crate::facmodel::FacIdx>,
    pub facm: Option<crate::facmodel::FacModel>,
    /// F1FIX (research/f1fix V1F, f1fix.txt/json, hot-reloaded): decides instead of F1 when F1FIX_MODEL=1, else logged
    pub f1fix: Option<crate::f1fix::F1fix>,
    f1fix_missing_logged: bool,
    /// STACK_FP counters since start: F1 buys seen, fp agreed, 2nd buys made, 2nd buys skipped by the risk gate,
    /// fp score/cut missing
    stack_n: [u64; 5],
    /// mints whose sale left the shared token account open (another leg still held): closed by a small transaction
    /// once the coin's last leg closes (the account's rent comes back)
    ata_open: rustc_hash::FxHashSet<String>,
    /// LIVE_MODEL=whale: the whale-ride rule's launch index (whale.rs)
    pub whale: Option<crate::whale::WhaleMem>,
    /// WHALE_LINK=1: the sidecar's whale clusters (links.rs), hot-reloaded; (file mtime, loaded at) of the current one
    pub links: Option<crate::links::LinkIndex>,
    pub links_loaded_at: f64,
    /// a stale / missing link file was alerted (reset when a fresh file loads)
    link_alerted: bool,
    /// WHALE_LINK counters: rule signals, link ok, link failed, blocked (file missing / stale)
    pub link_n: [u64; 4],
}

fn pct(v: &[f32], q: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(s[((s.len() - 1) as f64 * q).round() as usize] as f64)
}

pub struct Signed {
    pub bytes: Vec<u8>,
    pub signature: String,
}

fn sign(key: &SigningKey, payer: &Pubkey, ixs: &[Ix], blockhash: &[u8; 32]) -> Signed {
    let m = sol::message(payer, ixs, blockhash);
    let (bytes, sig) = sol::sign(&m, key);
    Signed { bytes, signature: bs58::encode(sig).into_string() }
}

impl Trader {
    #[allow(clippy::too_many_arguments)]
    pub fn new(settings: Settings, opts: Options, key: SigningKey, paths: Paths, helius: bool, q99: [f64; NM], model_day: String) -> Trader {
        let wallet = sol::pubkey_of(&key);
        Trader {
            fingerprint: settings.fingerprint(),
            settings,
            opts,
            key,
            wallet,
            wallet_b58: b58(&wallet),
            volume: pump::user_volume(&wallet),
            paths,
            helius,
            positions: Vec::new(),
            sent: FxHashMap::default(),
            signed: FxHashMap::default(),
            coins: FxHashMap::default(),
            chain: None,
            balance: None,
            pending: VecDeque::new(),
            kill: false,
            paused: None,
            session: None,
            session_err: "not read yet".into(),
            foreign: None,
            dry_paused: None,
            closed: Vec::new(),
            chain_wait: FxHashMap::default(),
            retries: Vec::new(),
            rng: 0x2545_f491_4f6c_dd1d ^ now().to_bits(),
            sims: FxHashMap::default(),
            sim_bucket: (0.0, Instant::now()),
            big_buyers: VecDeque::new(),
            q99,
            q98: [f64::NAN; NM],
            model_day,
            last_files: Instant::now() - Duration::from_secs(10),
            last_follow: Instant::now(),
            following: false,
            last_state: Instant::now() - Duration::from_secs(10),
            last_prune: Instant::now(),
            stats: Stats::default(),
            lat_build: Vec::new(),
            lat_sign: Vec::new(),
            lines: VecDeque::new(),
            started: now(),
            recovered: false,
            max_slot: 0,
            clock: 0,
            fresh_payer: None,
            shadow_n: 0,
            reload_waiting: false,
            seen_trades: Default::default(),
            errors: VecDeque::new(),
            weather: (f64::NAN, 0, false, false),
            meta_theta: f64::NAN,
            seen_q: VecDeque::new(),
            rug: Default::default(),
            f1: None,
            rugidx: None,
            rugm: None,
            facidx: None,
            facm: None,
            f1fix: None,
            f1fix_missing_logged: false,
            f1_missing_logged: false,
            stack_n: [0; 5],
            ata_open: Default::default(),
            whale: None,
            links: None,
            links_loaded_at: 0.0,
            link_alerted: false,
            link_n: [0; 4],
        }
    }

    /// WHALE_LINK=1: a (re)loaded link file (between feed lines).
    pub fn set_links(&mut self, ix: crate::links::LinkIndex) {
        let age = now() - ix.built_at as f64;
        self.log(format!("whale links loaded: built {:.0} s ago, {} whales, {} cluster wallets, {} edges",
                         age, ix.n_whales, ix.n_wallets, ix.n_edges));
        self.links = Some(ix);
        self.links_loaded_at = now();
        if age <= self.settings.whale_link_max_age_min as f64 * 60.0 {
            self.link_alerted = false;
        }
    }

    /// WHALE_LINK=1: why buys are blocked now (no link file / too old), None = usable.
    pub fn link_block(&self) -> Option<String> {
        if !self.settings.whale_link {
            return None;
        }
        match &self.links {
            None => Some(format!("whale link: no cluster file loaded ({})", self.paths.whale_links.display())),
            Some(ix) => {
                let age = now() - ix.built_at as f64;
                (age > self.settings.whale_link_max_age_min as f64 * 60.0)
                    .then(|| format!("whale link: cluster file stale ({:.0} min old > WHALE_LINK_MAX_AGE_MIN {})", age / 60.0, self.settings.whale_link_max_age_min))
            }
        }
    }

    /// WHALE_LINK=1: alert once when the link file is missing / stale (called from the main loop).
    pub fn link_watch(&mut self, out: &Out) {
        if let Some(b) = self.link_block() {
            if !self.link_alerted {
                self.link_alerted = true;
                self.alert(out, format!("{b}: NO BUYS until the sidecar (pm2 aiden-whale-links) writes a fresh file"));
            }
        }
    }

    /// LIVE_MODEL=whale
    pub fn is_whale(&self) -> bool {
        self.settings.model == "whale"
    }

    /// LIVE_MODEL=whale: a feed line's creates (before the engine reads the line: their creators).
    pub fn whale_creates(&mut self, evs: &[Ev]) {
        if let Some(w) = self.whale.as_mut() {
            for x in evs {
                match x {
                    Ev::Create(c) => w.on_create_at(&c.mint, &c.creator, c.ts, c.slot),
                    // slot 0-1 buyers (WHALE_LINK participants): read before the engine can decide on this line
                    Ev::Trade(t) => w.on_early_trade(&t.mint, t.slot, t.is_buy, &t.user),
                    _ => {}
                }
            }
        }
    }

    /// LIVE_MODEL=whale: a feed line's trades (after the line's decisions): whale buys on indexed launches.
    pub fn whale_trades(&mut self, evs: &[Ev], log: bool) {
        let Some(w) = self.whale.as_mut() else { return };
        let mut found = Vec::new();
        for x in evs {
            if let Ev::Trade(t) = x {
                if let Some(wh) = w.on_trade(&t.mint, t.slot, t.ts, t.is_buy, t.sol, &t.user) {
                    found.push((t.mint, wh));
                }
            }
        }
        if log {
            for (m, wh) in found {
                let name = self.coins.get(&m).map(|c| c.name.clone()).unwrap_or_default();
                self.log(format!("WHALE on {name} ({}…): {:.2} SOL by {}… at +{} s", &b58(&m)[..8], wh.sol as f64 / 1e9, &b58(&wh.user)[..6],
                                 wh.ets - self.coins.get(&m).map_or(wh.ets, |c| c.t0)));
            }
        }
    }

    /// LIVE_MODEL=f1
    pub fn is_f1(&self) -> bool {
        self.settings.model == "f1"
    }

    /// A (re)loaded F1 model (between feed lines, never mid-decision).
    pub fn set_f1(&mut self, m: crate::f1::F1) {
        self.log(format!("F1 model loaded: model day {} (trading day {}), {} inputs, trained on {} rows, cutoff q98 {:.6} q99 {:.6}, sha256 {}…",
                         m.model_day, m.trading_day, m.n_features, m.train_rows, m.cutoff, m.cutoff_q99, &m.sha256[..12]));
        self.f1 = Some(m);
        self.f1_missing_logged = false;
    }

    /// A (re)loaded F1FIX model (between feed lines).
    pub fn set_f1fix(&mut self, m: crate::f1fix::F1fix) {
        self.log(format!("F1FIX model loaded: model day {} (trading day {}), {} inputs, trained on {} rows, cutoff q98 {:.6} q99 {:.6} ({}), buy line {}, sha256 {}…",
                         m.model_day, m.trading_day, m.n_features, m.train_rows, m.cutoff, m.cutoff_q99,
                         if self.settings.f1fix_model { "ON: decides the buys" } else { "OFF: logged only" },
                         self.settings.f1fix_line_text(Some(m.cutoff)), &m.sha256[..12]));
        self.f1fix = Some(m);
        self.f1fix_missing_logged = false;
    }

    /// The F1FIX score of a decision (None: no model / index): its 18 new + 31 factory inputs from the factory index.
    pub fn f1fix_score(&mut self, d: &DecisionRec, fast: &[f64; 16]) -> Option<f64> {
        let (name, symbol, creator) = self.coins.get(&d.mint).map(|c| (c.name.clone(), c.symbol.clone(), c.creator)).unwrap_or_default();
        let m = self.f1fix.as_ref()?;
        let ix = self.facidx.as_mut()?;
        let x = ix.inputs(&d.mint, d.t0, &name, &symbol, &creator, d.feats[*DEV_I]);
        let nw = ix.new_inputs(&d.mint, d.t0, d.feats[*DEV_I]);
        Some(m.score(&d.feats, fast, &nw, &x))
    }

    /// A (re)loaded rug model (between feed lines).
    pub fn set_rug(&mut self, m: crate::rugmodel::RugModel) {
        self.log(format!("rug model loaded: model day {} (trading day {}), {} inputs, trained on {} rows, veto P(rug) >= {:.2} ({}), sha256 {}…",
                         m.model_day, m.trading_day, m.n_features, m.train_rows, self.settings.rug_model_threshold,
                         if self.settings.rug_model { "ON" } else { "OFF: logged only" }, &m.sha256[..12]));
        self.rugm = Some(m);
    }

    /// A (re)loaded factory model and its history state (between feed lines).
    pub fn set_fac(&mut self, m: crate::facmodel::FacModel, st: crate::facmodel::FacState) {
        let (w, p, t) = st.sizes();
        let gap = self.facidx.as_ref().and_then(|x| x.first_ts()).is_some_and(|f| f > st.until + 300);
        if let Some(ix) = self.facidx.as_mut() {
            ix.set_state(st, &m.programs);
        }
        self.log(format!("factory model loaded: model day {} (trading day {}), {} inputs, trained on {} rows, veto P >= {:.2} ({}), \
                          history to {} ({w} wallets, {p} wallet pairs, {t} launches still to show){}, sha256 {}…",
                         m.model_day, m.trading_day, m.n_features, m.train_rows, self.settings.fac_model_threshold,
                         if self.settings.fac_model { "ON" } else { "OFF: logged only" }, m.state_until,
                         if gap { " WARNING: the feed index starts after the history's end (inputs miss the launches between)" } else { "" },
                         &m.sha256[..12]));
        self.facm = Some(m);
    }

    /// The factory index: a feed line (every line, after its decisions).
    pub fn fac_line(&mut self, l: &[u8], h: &crate::line::Line, evs: &[Ev]) {
        if let Some(ix) = self.facidx.as_mut() {
            ix.on_line(l, h, evs);
        }
    }

    /// P(factory) of an F1 pick (None: no factory model / index).
    pub fn fac_p(&mut self, d: &DecisionRec, fast: &[f64; 16], score: f64, cut_q98: f64) -> Option<f64> {
        let (name, symbol, creator) = self.coins.get(&d.mint).map(|c| (c.name.clone(), c.symbol.clone(), c.creator)).unwrap_or_default();
        let m = self.facm.as_ref()?;
        let ix = self.facidx.as_mut()?;
        let x = ix.inputs(&d.mint, d.t0, &name, &symbol, &creator, d.feats[*DEV_I]);
        Some(m.p(&d.feats, fast, score, score - cut_q98, &x))
    }

    pub fn log(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        let t = now();
        let secs = t as i64;
        println!("{:02}:{:02}:{:02} {msg}", secs / 3600 % 24, secs / 60 % 60, secs % 60);
        self.lines.push_back(json!({"at": t, "msg": msg}));
        while self.lines.len() > 200 {
            self.lines.pop_front();
        }
    }

    fn note_error(&mut self, msg: &str) {
        self.errors.push_back(json!({"at": now(), "msg": msg}));
        while self.errors.len() > 20 {
            self.errors.pop_front();
        }
    }

    fn alert(&mut self, out: &Out, msg: String) {
        self.note_error(&msg);
        self.stats.alerts += 1;
        self.log(format!("ALERT: {msg}"));
        let _ = out.writer.send(ToWriter::Alert(json!({"at": now(), "msg": msg})));
    }

    fn pick(&mut self, list: &[Pubkey]) -> Pubkey {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        list[(self.rng % list.len() as u64) as usize]
    }

    pub fn set_q99(&mut self, q: [f64; NM], day: String) {
        self.q99 = q;
        self.model_day = day;
    }

    fn pos(&mut self, id: &str) -> Option<&mut Position> {
        self.positions.iter_mut().find(|p| p.id == id)
    }

    fn holding(&self, mint: &str) -> bool {
        self.positions.iter().any(|p| p.mint == mint && p.open())
    }

    fn persist(&self, out: &Out) {
        let map: serde_json::Map<String, Value> =
            self.positions.iter().filter(|p| p.open()).map(|p| (p.id.clone(), serde_json::to_value(p).unwrap_or(Value::Null))).collect();
        let _ = out.writer.send(ToWriter::Positions(Value::Object(map)));
    }

    /// Whether real sending is armed now; else the reasons.
    pub fn armed(&self, out: &Out) -> Result<(), Vec<String>> {
        let mut why = Vec::new();
        if !self.opts.live_send {
            why.push("LIVE_SEND is not 1 (dry run)".to_string());
        }
        if out.send.is_none() {
            why.push("no sender thread (started without LIVE_SEND=1)".to_string());
        }
        if !self.helius {
            why.push("HELIUS_API_KEY unset in .env".to_string());
        }
        if self.session.is_none() {
            why.push(format!("no valid session: {}", self.session_err));
        }
        if self.kill {
            why.push("KILL file present".to_string());
        }
        if self.balance.is_none_or(|b| b == 0) {
            why.push("wallet not funded (balance 0 or unknown)".to_string());
        }
        if why.is_empty() { Ok(()) } else { Err(why) }
    }

    /// Sales of live positions may be sent with LIVE_SEND, the sender and the key, whatever the session / KILL / pause.
    fn can_sell_live(&self, out: &Out) -> bool {
        self.opts.live_send && out.send.is_some() && self.helius
    }

    fn pending_spend(&mut self) -> u64 {
        while self.pending.front().is_some_and(|p| p.0.elapsed() > PENDING_SPEND) {
            self.pending.pop_front();
        }
        self.pending.iter().map(|p| p.1).sum()
    }

    fn session_net(&self, dry: bool) -> f64 {
        let since = if dry { self.started } else { self.session.as_ref().map_or(f64::INFINITY, |s| s.started) };
        self.closed.iter().filter(|c| c.2 == dry && c.0 >= since).map(|c| c.1).sum()
    }

    // ---- the feed ---------------------------------------------------------------------------------------------

    pub fn on_create(&mut self, c: &CreateEv) {
        if !c.in_scope || self.coins.contains_key(&c.mint) {
            return;
        }
        let curve = Curve { vsr: c.vsr, vtr: c.vtr, rsr: 0, rtr: c.rtr, fee_bps: 95, creator_fee_bps: 30 };
        self.coins.insert(c.mint, Coin {
            creator: c.creator, creator_now: c.creator, token_program: c.token_program, c_slot: c.slot, t0: c.ts,
            name: c.name.clone(), symbol: c.symbol.clone(), curve, slot2: curve, complete: false, holders: FxHashMap::default(),
        });
    }

    pub fn on_ev(&mut self, e: Ev, out: &Out) {
        match e {
            Ev::Create(c) => self.on_create(&c),
            Ev::Trade(t) => self.on_trade(t, out),
            Ev::Complete(m) => {
                if let Some(c) = self.coins.get_mut(&m) {
                    c.complete = true;
                }
                let ms = b58(&m);
                if self.holding(&ms) {
                    self.log(format!("curve of {}… completed while held", &ms[..8]));
                    self.complete_held(&ms, out);
                }
            }
        }
    }

    fn on_trade(&mut self, t: TradeEv, out: &Out) {
        // the same trade from its logs line and its full-transaction line: counted once
        if t.key != 0 {
            if !self.seen_trades.insert(t.key) {
                return;
            }
            self.seen_q.push_back(t.key);
            if self.seen_q.len() > 50_000 {
                let k = self.seen_q.pop_front().unwrap();
                self.seen_trades.remove(&k);
            }
        }
        if t.is_buy && t.sol >= 300_000_000 && t.user != self.wallet {
            self.big_buyers.push_back((t.user, t.ts, t.mint));
            if self.big_buyers.len() > 300 {
                self.big_buyers.pop_front();
            }
        }
        let mut completed = false;
        if let Some(c) = self.coins.get_mut(&t.mint) {
            completed = !c.complete && t.curve.rtr == 0;
            c.curve = t.curve;
            if t.slot <= c.c_slot + 2 {
                c.slot2 = t.curve;
            }
            if let Some(cr) = t.creator {
                if cr != [0u8; 32] {
                    c.creator_now = cr;
                }
            }
            if t.curve.rtr == 0 {
                c.complete = true;
            }
            let h = c.holders.entry(t.user).or_insert(0);
            *h += if t.is_buy { t.tokens as i128 } else { -(t.tokens as i128) };
        }
        if t.user == self.wallet {
            self.on_own(&t, out);
        }
        let ms = b58(&t.mint);
        if self.positions.iter().any(|p| p.mint == ms && p.open()) {
            if completed {
                // the curve just completed (the coin migrates to the AMM): straight to Jupiter, no curve sale
                self.log(format!("curve of {}… completed while held", &ms[..8]));
                self.complete_held(&ms, out);
            }
            self.check_exits(&ms, out);
        }
    }

    /// Rug memory: a feed line's events and slot (every line, after its decisions). `log`: one stdout line per rug.
    pub fn rug_line(&mut self, evs: &[Ev], slot: Option<u64>, log: bool, logs_line: bool) {
        for x in evs {
            self.rug.on_ev(x);
        }
        if let Some(ix) = self.rugidx.as_mut() {
            ix.on_line(evs, logs_line);
        }
        let w = self.settings.rug_memory_min;
        if let Some(s) = slot {
            self.rug.advance(s, w as i64 * 60);
        }
        self.drain_results();
        if self.rug.new.is_empty() {
            return;
        }
        let new = std::mem::take(&mut self.rug.new);
        if log {
            let t = now() as i64;
            for r in new {
                println!("{:02}:{:02}:{:02} RUG {} / {} ({}…) {:+.1}% at +{:.0} s: same name/symbol {}", t / 3600 % 24, t / 60 % 60, t % 60,
                         r.name, r.symbol, &b58(&r.mint)[..8], r.ret * 100.0, r.secs,
                         if w > 0 { format!("blocked {w} min") } else { "not blocked (RUG_MEMORY_MIN=0)".to_string() });
            }
        }
    }

    fn drain_results(&mut self) {
        if let Some(ix) = self.rugidx.as_mut() {
            for x in self.rug.results.drain(..) {
                ix.on_result(&x.mint, x.t0, x.secs, x.ret, x.why);
            }
        }
    }

    /// P(rug) of an F1 pick (None: no rug model / index). Settles time exits up to its t0 first.
    pub fn rug_p(&mut self, d: &DecisionRec, fast: &[f64; 16], score: f64, cut_q98: f64) -> Option<f64> {
        self.rug.settle(d.t0);
        self.drain_results();
        let (m, ix) = (self.rugm.as_ref()?, self.rugidx.as_ref()?);
        let (name, symbol, creator) = self.coins.get(&d.mint).map(|c| (c.name.clone(), c.symbol.clone(), c.creator)).unwrap_or_default();
        let fm = self.rug.fast.as_ref();
        let gap = |ts: i64| fm.is_some_and(|f| f.gap(ts));
        let rm = ix.inputs(&d.mint, d.t0, &name, &symbol, &creator, d.feats[*DEV_I], &gap);
        Some(m.p(&d.feats, fast, score, score - cut_q98, &rm))
    }

    /// Dry run: a buy decided earlier "fills" at the end of slot 2, at the curve of the last trade of slots <= 2
    /// (the backtest's entry), the moment a line of a later slot arrives.
    pub fn on_slot(&mut self, slot: u64, out: &Out) {
        if slot > self.max_slot {
            self.max_slot = slot;
        }
        let due: Vec<String> = self.positions.iter().filter(|p| p.dry && p.state == "buying" && slot > p.c_slot + 2).map(|p| p.id.clone()).collect();
        for id in due {
            let Some(p) = self.positions.iter().find(|p| p.id == id) else { continue };
            let Some(m) = crate::events::from_b58(&p.mint) else { continue };
            let Some(c) = self.coins.get(&m) else { continue };
            let mut curve = c.slot2;
            // the fp stack's 2nd buy fills behind its 1st (the 1st's hypothetical fill moved the curve)
            if let Some(pair) = p.stack.as_ref().filter(|x| x.leg == 2).and_then(|x| x.pair.as_ref()) {
                if let Some(f) = self.positions.iter().find(|q| &q.id == pair).and_then(|q| q.fill.as_ref()) {
                    curve = pump::after_buy(&curve, (f.cost_sol * 1e9).round() as u64, f.tokens);
                }
            }
            let spend = (p.size_sol * 1e9).round() as u64;
            let Some(q) = pump::buy_quote(&curve, spend, 0) else { continue };
            let fees = self.settings.tx_lamports(self.settings.buy_tip_lamports);
            let p = self.pos(&id).unwrap();
            p.state = "held".into();
            p.tokens = Some(q.tokens_out);
            p.entry_price = Some(curve.price());
            p.tx_costs += fees;
            p.fill = Some(Fill { signature: None, slot: p.c_slot + 2, slots_after_launch: 2, cost_sol: spend as f64 / 1e9,
                                 tokens: q.tokens_out, price: curve.price(), ms: now() * 1000.0, hypothetical: true });
            let label = p.name.clone().unwrap_or_default();
            let probe = p.probe;
            self.log(format!("DRY {}FILL {label}: {} tokens at {:.3e} (end of slot 2, as the backtest)", if probe { "PROBE " } else { "" }, q.tokens_out, curve.price()));
            self.link_exit(&id);
            self.persist(out);
            self.check_exits(&self.positions.iter().find(|p| p.id == id).map(|p| p.mint.clone()).unwrap_or_default(), out);
        }
    }

    // ---- decisions and buys -------------------------------------------------------------------------------------

    /// The risk gate. `leg2`: the fp stack's 2nd buy of a coin whose 1st buy was just made (not 'already held'; the
    /// balance check reserves the 2nd buy's size).
    fn why_not(&mut self, mint: &Key, mint_s: &str, c_slot: u64, live: bool, leg2: bool) -> Option<String> {
        if let Some(r) = &self.paused {
            return Some(format!("buys paused: {r}"));
        }
        if self.kill {
            return Some("KILL file".into());
        }
        if let Some(f) = &self.foreign {
            return Some(format!("wallet traded by someone else ({})", f["signature"].as_str().unwrap_or("?").chars().take(8).collect::<String>()));
        }
        if !live {
            if let Some(r) = &self.dry_paused {
                return Some(format!("dry buys paused: {r}"));
            }
        }
        if self.settings.rug_memory_min > 0 {
            if let Some(c) = self.coins.get(mint) {
                // as the backtest (research/rugmem eval.py C): rugs visible before t0 + 1, within the window
                let td = c.t0 + 1;
                if let Some(r) = self.rug.check(&c.name, &c.symbol, td, self.settings.rug_memory_min as i64 * 60) {
                    return Some(format!("rug memory: {} rugged {:.0} s ago ({}…)", r.name, td as f64 - (r.vis - 2.0), &b58(&r.mint)[..8]));
                }
            }
        }
        if !leg2 && self.holding(mint_s) {
            return Some("already held".into());
        }
        let open = self.positions.iter().filter(|p| p.open() && !p.probe).count() as u32;
        if open >= self.settings.max_open_positions {
            return Some(format!("{open} positions open (max {})", self.settings.max_open_positions));
        }
        if self.max_slot > c_slot + self.settings.late_slots {
            return Some(format!("too late: tip slot {} > launch slot + {}", self.max_slot - c_slot, self.settings.late_slots));
        }
        let Some(c) = self.coins.get(mint) else { return Some("its create wasn't seen".into()) };
        if c.complete {
            return Some("its curve completed".into());
        }
        if c.token_program.is_none() {
            return Some("its token program is unknown".into());
        }
        if self.chain.is_none() {
            return Some("no blockhash yet".into());
        }
        if live {
            let s = &self.settings;
            let spend = ((if leg2 { s.stack_fp_size_sol } else { s.max_size() }) * 1e9).round() as u64;
            let need = spend + ATA_RENT + 2 * s.tx_lamports(s.buy_tip_lamports.max(s.sell_tip_lamports)) + (s.min_balance_after_sol * 1e9).round() as u64;
            let pend = self.pending_spend();
            if self.balance.is_none_or(|b| b.saturating_sub(pend) < need) {
                return Some(format!("balance too low: a buy needs {:.4} SOL free (pending {:.4})", need as f64 / 1e9, pend as f64 / 1e9));
            }
            let net = self.session_net(false);
            if net <= -self.settings.max_session_loss_sol {
                return Some(format!("session loss {net:.3} SOL reached the -{} SOL breaker", self.settings.max_session_loss_sol));
            }
        }
        None
    }

    /// The engine's decision on a launch (every scored launch). `read_at`: when its triggering line was read.
    pub fn on_decision(&mut self, d: &DecisionRec, read_at: Instant, out: &Out) {
        let t_in = Instant::now();
        self.stats.decisions += 1;
        let mi = self.settings.model_index().unwrap();
        let (mut score, mut cut, mut cut_q98, mut model_day) =
            (d.scores[mi], if self.settings.rule == "q99" { self.q99[mi] } else { d.cut[mi] }, d.cut[mi], d.model_day.clone());
        let mut fast = None;
        if let Some(ix) = self.rugidx.as_mut() {
            ix.set_dev(&d.mint, d.t0, d.feats[*DEV_I]);
        }
        if let Some(ix) = self.facidx.as_mut() {
            ix.set_dev(&d.mint, d.t0, d.feats[*DEV_I]);
        }
        if self.is_f1() {
            // F1: fp's 81 engine inputs (this decision's) + the 16 fast inputs from the rug tracker as of now
            let (name, symbol) = self.coins.get(&d.mint).map(|c| (c.name.clone(), c.symbol.clone())).unwrap_or_default();
            let fi = self.rug.fast_inputs(&d.mint, d.t0, &name, &symbol);
            match (&self.f1, fi) {
                (Some(m), Some(fi)) => {
                    score = m.score(&d.feats, &fi);
                    cut = m.cut(&self.settings.rule);
                    cut_q98 = m.cutoff;
                    model_day = m.model_day.clone();
                    fast = Some(fi);
                }
                _ => {
                    score = f64::NAN;
                    cut = f64::NAN;
                    cut_q98 = f64::NAN;
                    model_day = String::new();
                    if !self.f1_missing_logged {
                        self.f1_missing_logged = true;
                        self.note_error("LIVE_MODEL=f1 but no F1 model loaded (F1_MODELS_DIR/f1.json): no buys");
                        self.log("ALERT: LIVE_MODEL=f1 but no F1 model is loaded: no buys until learner/f1_daily.py installs one");
                    }
                }
            }
        }
        // LIVE_MODEL=whale: the whale-ride rule decides (score 1 = buy, 0 = no; cut 1); the engine's scores are not used
        let mut whale_j = Value::Null;
        let mut whale_sig = false;
        let mut link_block: Option<String> = None;
        if self.is_whale() {
            let dec = match self.whale.as_mut() {
                Some(w) => w.decide_full(&d.mint, d.t0, d.trig_slot, d.feats[*DEV_I]),
                None => Default::default(),
            };
            // hit = the signal to trade (trusted-whale checked when WHALE_MIN_PRIOR_BUYS > 1), rule_hit = the plain rule's
            let (key, mut hit, rule_hit, trust) = (dec.key, dec.hit, dec.rule_hit, dec.trust);
            whale_sig = rule_hit.is_some();
            // WHALE_LINK=1 (c2): the rule's signal stands only if a participant is in a triggering whale's cluster
            let mut link_j = Value::Null;
            if self.settings.whale_link && hit.is_some() {
                self.link_n[0] += 1;
                let tl = Instant::now();
                link_block = self.link_block();
                let file_age = self.links.as_ref().map(|ix| now() - ix.built_at as f64);
                match (&link_block, self.links.as_mut()) {
                    (None, Some(ix)) => {
                        let v = ix.check(d.t0, &dec.parts, &hit.as_ref().unwrap().trig);
                        let us = tl.elapsed().as_secs_f64() * 1e6;
                        self.link_n[if v.ok { 1 } else { 2 }] += 1;
                        link_j = json!({"ok": v.ok, "linked": v.linked, "wallet": v.wallet.map(|k| b58(&k)), "via_whale": v.via.map(|k| b58(&k)),
                                        "trig_whale": v.trig.map(|k| b58(&k)), "cluster": v.cluster.map(|k| b58(&k)), "parts": dec.parts.len(),
                                        "trig": hit.as_ref().unwrap().trig.iter().map(b58).collect::<Vec<_>>(), "file_age_s": file_age.map(|a| a.round()),
                                        "check_us": (us * 10.0).round() / 10.0});
                        if !v.ok {
                            hit = None;
                        }
                    }
                    _ => {
                        self.link_n[3] += 1;
                        link_j = json!({"ok": null, "blocked": link_block, "parts": dec.parts.len(), "file_age_s": file_age.map(|a| a.round())});
                    }
                }
            }
            score = if hit.is_some() || (whale_sig && link_block.is_some()) { 1.0 } else { 0.0 };
            cut = 1.0;
            cut_q98 = 1.0;
            model_day = "whale".into();
            if let Some(h) = &rule_hit {
                let by = b58(&h.by);
                let by_name = self.coins.get(&h.by).map(|c| c.name.clone());
                whale_j = json!({"dev4": key.map(|k| k as f64 / 1e4), "by": by, "by_name": by_name, "by_t0": h.by_t0, "prev": h.prev,
                                 "w_ets": h.whale.ets, "w_slot": h.whale.slot, "w_sol": h.whale.sol as f64 / 1e9, "w_user": b58(&h.whale.user)});
            }
            if let Some(t) = &trust {
                // trusted whale: yes / no, the best triggering whale's whale-buy count at t0 (its trigger buy included)
                whale_j["trusted"] = json!(t.ok);
                whale_j["trust"] = json!({"k": t.k, "count": t.count, "user": b58(&t.user), "trig": rule_hit.as_ref().map_or(0, |h| h.trig.len())});
            }
            if !link_j.is_null() {
                // WHALE_LINK=1: the rule's signal (rule_signal) and the c2 result (c2 = link ok)
                whale_j["rule_signal"] = json!(true);
                whale_j["c2"] = json!(hit.is_some() && link_block.is_none());
                whale_j["link"] = link_j;
            }
        }
        // F1FIX_MODEL=1: the f1fix score / cutoff decide instead of F1's (rug / factory models keep F1's score as trained)
        let (f1_score, f1_cut_q98) = (score, cut_q98);
        let mut fix_score: Option<f64> = None;
        if self.is_f1() && self.settings.f1fix_model {
            let fx = match fast { Some(fi) => self.f1fix_score(d, &fi), None => None };
            match (fx, self.f1fix.as_ref()) {
                (Some(x), Some(m)) => {
                    fix_score = Some(x);
                    score = x;
                    // F1FIX_FIXED_CUT (q98 rule only): a fixed line for the pick AND the tier margin; 0 = the model's cutoff
                    cut = self.settings.f1fix_line(m.cut(&self.settings.rule)).0;
                    cut_q98 = m.cutoff;
                    model_day = m.model_day.clone();
                }
                _ => {
                    score = f64::NAN;
                    cut = f64::NAN;
                    cut_q98 = f64::NAN;
                    if !self.f1fix_missing_logged {
                        self.f1fix_missing_logged = true;
                        self.note_error("F1FIX_MODEL=1 but no F1FIX model / factory index loaded (models-live/f1fix.json): no buys");
                        self.log("ALERT: F1FIX_MODEL=1 but no F1FIX model is loaded: no buys until learner/f1fix_daily.py installs one");
                    }
                }
            }
        }
        // the weather pause: as the engine decided it (meta.json theta), or WEATHER_THETA, or off (WEATHER_PAUSE=0)
        let (raw, paused) = self.settings.rule_pick(score, cut, d.wx);
        self.weather = (d.wx.0, d.wx.1, paused, d.wx.2);
        let want = raw && !paused;
        let rug_p = match (raw, fast) { (true, Some(fi)) => self.rug_p(d, &fi, f1_score, f1_cut_q98), _ => None };
        // the factory detector: before the buy only when it can veto it (FAC_MODEL=1); else logged after (same value)
        let mut fac_p = None;
        let mut fac_done = false;
        if self.settings.fac_model {
            fac_p = match (raw, fast) { (true, Some(fi)) => self.fac_p(d, &fi, f1_score, f1_cut_q98), _ => None };
            fac_done = true;
        }
        let q98 = score.is_finite() && score >= cut_q98;
        let mint_s = b58(&d.mint);
        let live = self.armed(out).is_ok();
        let mut action = "none".to_string();
        let mut why = None;
        let mut stack_note: Option<String> = None;
        if want {
            self.stats.wanted += 1;
            // WHALE_LINK=1 with no usable link file: no buys (safety default)
            let mut wn = match link_block.take() {
                Some(b) => Some(b),
                None => self.why_not(&d.mint, &mint_s, d.c_slot, live, false),
            };
            if wn.is_none() && self.settings.rug_model {
                wn = match rug_p {
                    Some(p) => crate::rugmodel::veto(p, self.settings.rug_model_threshold),
                    None => Some("rug model: not loaded (RUG_MODEL=1 needs models-live/rug.json)".into()),
                };
            }
            if wn.is_none() && self.settings.fac_model {
                wn = match fac_p {
                    Some(p) => crate::facmodel::veto(p, self.settings.fac_model_threshold),
                    None => Some("factory model: not loaded (FAC_MODEL=1 needs models-live/fac.json)".into()),
                };
            }
            match wn {
                Some(w) => {
                    *self.stats.skipped.entry(w.split(':').next().unwrap_or("").to_string()).or_default() += 1;
                    let name = self.coins.get(&d.mint).map(|c| c.name.clone()).unwrap_or_default();
                    self.log(format!("SKIP {name} ({}…): {w}", &mint_s[..8]));
                    why = Some(w);
                    action = "skipped".into();
                }
                None => {
                    let l1 = self.buy(d, &mint_s, score, cut, read_at, t_in, !live, false, None, out);
                    action = if live { "buy sent".into() } else { "dry buy".into() };
                    if self.is_f1() && self.settings.stack_fp {
                        stack_note = Some(match l1 {
                            Some(l1) => self.stack_leg2(d, &mint_s, &l1, score, cut, read_at, t_in, live, out),
                            None => "no 1st buy (its curve sells no tokens)".into(),
                        });
                    }
                }
            }
        } else if raw && paused {
            self.stats.wanted_paused += 1;
        }
        let every = self.opts.probe_every_n > 0 && self.stats.decisions % self.opts.probe_every_n == 0;
        if !want && !live && self.opts.probes && (q98 || raw || every) {
            let probes = self.positions.iter().filter(|p| p.open() && p.probe).count() as u32;
            if probes < self.opts.max_probe_positions && self.why_not(&d.mint, &mint_s, d.c_slot, false, false).is_none() {
                self.stats.probes += 1;
                self.buy(d, &mint_s, score, cut, read_at, t_in, true, true, None, out);
                action = "probe".into();
            }
        }
        if !fac_done {
            fac_p = match (raw, fast) { (true, Some(fi)) => self.fac_p(d, &fi, f1_score, f1_cut_q98), _ => None };
        }
        // F1FIX shadow (off): its score on every F1 pick, after the buy
        if self.is_f1() && !self.settings.f1fix_model && raw {
            if let Some(fi) = fast {
                fix_score = self.f1fix_score(d, &fi);
            }
        }
        if raw || q98 || action != "none" || want || whale_sig {
            let mut v = json!({
                "at": now(), "mint": mint_s, "t0": d.t0, "c_slot": d.c_slot, "trig_slot": d.trig_slot, "model": self.settings.model,
                "rule": self.settings.rule, "score": score, "cut": cut, "cut_q98": cut_q98, "paused": paused, "crash30": d.wx.0,
                "want": want, "q98": q98, "action": action, "why": why, "model_day": model_day, "live": live,
            });
            if self.is_f1() {
                // F1 audit: its 16 fast inputs (f1.rs FAST order) and the engine's fp score / cutoff on the same launch
                v["f1_fast"] = json!(fast.map(|f| f.to_vec()));
                v["fp_score"] = json!(d.scores[mi]);
                v["fp_cut_q98"] = json!(d.cut[mi]);
                v["rug_p"] = json!(rug_p);
                v["rug_model_day"] = json!(self.rugm.as_ref().map(|m| m.model_day.clone()));
                v["fac_p"] = json!(fac_p);
                v["fac_model_day"] = json!(self.facm.as_ref().map(|m| m.model_day.clone()));
                v["f1_score"] = json!(f1_score);
                // cut = the line used (F1FIX_FIXED_CUT or the model's cutoff of LIVE_RULE), cut_q98 = the model's dynamic q98
                let line = self.f1fix.as_ref().map(|m| self.settings.f1fix_line(m.cut(&self.settings.rule)).0);
                v["f1fix"] = json!({"on": self.settings.f1fix_model, "score": fix_score,
                    "cut": line, "cut_q98": self.f1fix.as_ref().map(|m| m.cutoff), "fixed": self.settings.f1fix_fixed(),
                    "pick": fix_score.zip(line).map(|(x, c)| x >= c),
                    "model_day": self.f1fix.as_ref().map(|m| m.model_day.clone())});
                if raw {
                    // the fp stack on every F1 pick: fp agrees? and what the 2nd buy did (shadow when STACK_FP=0)
                    let pick = crate::cfg::Settings::stack_fp_pick(d.scores[mi], d.cut[mi]);
                    let leg2 = match (&stack_note, self.settings.stack_fp) {
                        (Some(n), _) => n.clone(),
                        (None, false) => format!("off ({})", if pick.is_ok() { "would 2nd buy if F1 buys it" } else { "no 2nd buy" }),
                        (None, true) => "no 1st buy".into(),
                    };
                    v["stack_fp"] = json!({"on": self.settings.stack_fp, "fp_pick": pick.is_ok(), "leg2": leg2});
                }
            } else if self.is_whale() {
                v["whale"] = whale_j;
            } else {
                // a paper model traded alone (e.g. LIVE_MODEL=fp): the engine's own paper flags on the same launch (aiden-paper's
                // decisions.jsonl buy / buy_raw of this model) and the weather's launch count, for the live-vs-paper audit
                v["wx_n"] = json!(d.wx.1);
                v["engine_paused"] = json!(d.wx.2);
                v["paper_buy"] = json!(d.buy[mi]);
                v["paper_buy_raw"] = json!(d.buy_raw[mi]);
            }
            let _ = out.writer.send(ToWriter::Decision(v));
        }
    }

    /// STACK_FP: F1 just bought this coin (leg 1, after every veto). If fp also picks it and the risk gate allows one more
    /// position, the 2nd buy (flat STACK_FP_SIZE_SOL) goes out right behind it. Returns what happened (decision log).
    #[allow(clippy::too_many_arguments)]
    fn stack_leg2(&mut self, d: &DecisionRec, mint_s: &str, l1: &Leg1, score: f64, cut: f64, read_at: Instant, t_in: Instant, live: bool,
                  out: &Out) -> String {
        let mi = self.settings.model_index().unwrap();
        let (fs, fc) = (d.scores[mi], d.cut[mi]);
        self.stack_n[0] += 1;
        let mut leg1 = StackLeg { leg: 1, fp_score: fs.is_finite().then_some(fs), fp_cut: fc.is_finite().then_some(fc), ..Default::default() };
        let note = match crate::cfg::Settings::stack_fp_pick(fs, fc) {
            Err(w) => {
                if !fs.is_finite() || !fc.is_finite() {
                    self.stack_n[4] += 1;
                }
                leg1.why_not = Some(w.clone());
                format!("no: {w}")
            }
            Ok(()) => {
                self.stack_n[1] += 1;
                match self.why_not(&d.mint, mint_s, d.c_slot, live, true) {
                    Some(w) => {
                        self.stack_n[3] += 1;
                        *self.stats.skipped.entry(format!("stack 2nd buy: {}", w.split(':').next().unwrap_or(""))).or_default() += 1;
                        let name = self.coins.get(&d.mint).map(|c| c.name.clone()).unwrap_or_default();
                        self.log(format!("SKIP 2nd buy (fp stack) {name} ({}…): {w}", &mint_s[..8]));
                        leg1.why_not = Some(w.clone());
                        format!("skipped: {w}")
                    }
                    None => match self.buy(d, mint_s, score, cut, read_at, t_in, !live, false, Some(l1), out) {
                        Some(l2) => {
                            self.stack_n[2] += 1;
                            leg1.stack = true;
                            leg1.pair = Some(l2.id);
                            if live { "2nd buy sent".into() } else { "dry 2nd buy".into() }
                        }
                        None => {
                            leg1.why_not = Some("its curve sells no tokens for the 2nd buy".into());
                            "no: its curve sells no tokens for the 2nd buy".into()
                        }
                    },
                }
            }
        };
        if let Some(p) = self.pos(&l1.id) {
            p.stack = Some(leg1);
        }
        self.persist(out);
        note
    }

    /// A buy (F1's / the model's, a probe, or with `leg2` the fp stack's 2nd buy right behind `leg2`'s 1st). None: no
    /// tokens for the spend (nothing sent).
    #[allow(clippy::too_many_arguments)]
    fn buy(&mut self, d: &DecisionRec, mint_s: &str, score: f64, cut: f64, read_at: Instant, t_in: Instant, dry: bool, probe: bool,
           leg2: Option<&Leg1>, out: &Out) -> Option<Leg1> {
        let s = self.settings.clone();
        let (blockhash, last_valid) = self.chain.unwrap();
        let c = &self.coins[&d.mint];
        let (curve, creator_now, program, c_slot, t0) = (c.curve, c.creator_now, c.token_program.unwrap(), c.c_slot, c.t0);
        let (name, symbol, creator) = (c.name.clone(), c.symbol.clone(), c.creator);
        // the 2nd buy lands behind the 1st: quote it on the curve after the 1st buy's quoted tokens
        let curve = match leg2 { Some(l1) => pump::after_buy(&l1.curve, l1.spend, l1.tokens), None => curve };
        let size = if leg2.is_some() { s.stack_fp_size_sol } else { s.size_for(score, cut) };
        let spend = (size * 1e9).round() as u64;
        let Some(q) = pump::buy_quote(&curve, spend, s.buy_slippage_bps) else {
            self.log(format!("skip {}: its curve sells no tokens for {spend} lamports", &mint_s[..8]));
            return None;
        };
        let a = Addresses::new(&d.mint, &program, &self.wallet, Some(&self.volume));
        let fee = self.pick(&P.fee_recipients);
        let buyback = self.pick(&P.buyback_recipients);
        let tip_acc = self.pick(&P.sender_tips);
        let vault = pump::creator_vault(&creator_now);
        let ixs = buy_ixs(&s, &a, &vault, &fee, &buyback, spend, &q, &tip_acc, true);
        let main = sign(&self.key, &self.wallet, &ixs, &blockhash);
        let build_us = read_at.elapsed().as_micros() as u64;
        let sign_us = t_in.elapsed().as_micros() as u64;
        let id = new_id();
        let mut sigs = vec![main.signature.clone()];
        let main_bytes = main.bytes;
        // dispatch the buy first, then build the hedge
        let shared = pump::sharing_config(&d.mint);
        self.dispatch(&id, "buy", "own-buy", main.signature.clone(), main_bytes, dry, probe, mint_s, &name, out);
        let mut hedge_ixs = None;
        if s.hedge && creator_now != shared {
            let tip2 = self.pick(&P.sender_tips);
            let hx = buy_ixs(&s, &a, &pump::creator_vault(&shared), &fee, &buyback, spend, &q, &tip2, false);
            let h = sign(&self.key, &self.wallet, &hx, &blockhash);
            sigs.push(h.signature.clone());
            self.stats.hedges_built += 1;
            self.dispatch(&id, "buy", "own-hedge", h.signature.clone(), h.bytes, dry, probe, mint_s, &name, out);
            hedge_ixs = Some(hx);
        }
        self.stats.buys_built += 1;
        // (probes too: the same code path)
        self.lat_build.push(build_us as f32);
        self.lat_sign.push(sign_us as f32);
        if self.lat_build.len() > 10_000 {
            self.lat_build.drain(..5_000);
            self.lat_sign.drain(..5_000);
        }
        // offline layout check against the IDL (after the send: off the latency path)
        self.check_layout(&ixs[3], &a, &creator_now, true, "buy");
        if let Some(hx) = &hedge_ixs {
            self.check_layout(&hx[3], &a, &shared, true, "hedge");
        }
        // dry run: the same buy with a funded stand-in payer (sigVerify off): do the accounts work?
        if dry {
            self.shadow_n += 1;
            let fresh = self.fresh_payer.filter(|_| self.shadow_n % 2 == 0);
            let role = if fresh.is_some() { "shadow-buy-fresh" } else { "shadow-buy" };
            if let Some(payer) = fresh.or_else(|| self.shadow_payer(&d.mint, &creator)) {
                let sa = Addresses::new(&d.mint, &program, &payer, None);
                let sx = buy_ixs(&s, &sa, &vault, &fee, &buyback, spend, &q, &tip_acc, true);
                let bytes = sol::unsigned(&sol::message(&payer, &sx, &blockhash));
                self.simulate(&format!("{id}:{role}"), bytes, &id, mint_s, &name, role, "buy", probe, &b58(&payer), out);
                if hedge_ixs.is_some() {
                    let hx = buy_ixs(&s, &sa, &pump::creator_vault(&shared), &fee, &buyback, spend, &q, &tip_acc, false);
                    let bytes = sol::unsigned(&sol::message(&payer, &hx, &blockhash));
                    self.simulate(&format!("{id}:shadow-hedge"), bytes, &id, mint_s, &name, "shadow-hedge", "buy", probe, &b58(&payer), out);
                }
            }
        }
        let t = now();
        for sig in &sigs {
            self.signed.insert(sig.clone(), ("buy", id.clone()));
            if !dry {
                self.sent.insert(sig.clone(), Sent { kind: "buy", pid: id.clone(), last_valid, sent_at: Instant::now(), landed_at: None,
                                                     resent: false, pair: sigs.iter().filter(|x| *x != sig).cloned().collect() });
            }
        }
        if !dry {
            self.pending.push_back((Instant::now(), spend + ATA_RENT + 2 * s.tx_lamports(s.buy_tip_lamports), id.clone()));
        }
        let mi = s.model_index().unwrap();
        let stack = leg2.map(|l1| StackLeg {
            leg: 2, stack: true, pair: Some(l1.id.clone()), fp_score: Some(d.scores[mi]).filter(|x| x.is_finite()),
            fp_cut: Some(d.cut[mi]).filter(|x| x.is_finite()), ..Default::default()
        });
        self.positions.push(Position {
            stack,
            id: id.clone(), mint: mint_s.to_string(), name: Some(name.clone()), symbol: Some(symbol), model: s.model.clone(),
            rule: s.rule.clone(), score, cutoff: cut, model_day: if s.model == "f1" { self.f1.as_ref().map_or(String::new(), |m| m.model_day.clone()) } else { d.model_day.clone() }, t0, c_slot, decided_slot: d.trig_slot,
            creator: Some(b58(&creator)), token_program: Some(b58(&program)), size_sol: size, state: "buying".into(), dry, probe,
            opened_at: t,
            buy: Some(Buy { signature: sigs[0].clone(), signatures: sigs.clone(), quote_tokens: q.tokens_out, min_tokens: q.min_tokens_out,
                            lamports: spend, tip_slot: self.max_slot, sent_ms: t * 1000.0, send_ms: None, build_us, sign_us, curve,
                            creator_now: b58(&creator_now), hedge: sigs.len() > 1 }),
            sigs: sigs.iter().map(|x| (x.clone(), "buy".to_string())).collect(),
            ..Default::default()
        });
        self.persist(out);
        if leg2.is_some() {
            self.log(format!("{} {name} ({}…) fp score {:.4} >= fp cut {:.4}: {} SOL, min {} tokens{}, signed {build_us} µs after the decision's line",
                             if dry { "DRY 2ND BUY (fp stack)" } else { "2ND BUY SENT (fp stack)" }, &mint_s[..8], d.scores[mi], d.cut[mi], size,
                             q.min_tokens_out, if sigs.len() > 1 { " (+ hedge)" } else { "" }));
        } else {
            self.log(format!("{} {name} ({}…) score {score:.4} {} {cut:.4}: {} SOL, min {} tokens{}, signed {build_us} µs after the decision's line",
                             if probe { "DRY PROBE BUY" } else if dry { "DRY BUY" } else { "BUY SENT" }, &mint_s[..8],
                             if score >= cut { ">=" } else { "< (probe) cut" }, size, q.min_tokens_out,
                             if sigs.len() > 1 { " (+ hedge)" } else { "" }));
        }
        Some(Leg1 { id, spend, tokens: q.tokens_out, curve })
    }

    fn check_layout(&mut self, ix: &Ix, a: &Addresses, creator: &Pubkey, buy: bool, what: &str) {
        self.stats.layout_checked += 1;
        let bad = pump::validate(ix, a, creator, buy);
        if !bad.is_empty() {
            self.stats.layout_errors += 1;
            let msg = format!("{what}: {}", bad.join("; "));
            if self.stats.layout_examples.len() < 20 {
                self.stats.layout_examples.push(msg.clone());
            }
            self.log(format!("LAYOUT ERROR {msg}"));
        }
    }

    /// A funded wallet that recently bought (>= 0.3 SOL) some other coin: the dry run's stand-in payer.
    fn shadow_payer(&self, mint: &Key, creator: &Key) -> Option<Pubkey> {
        self.big_buyers.iter().rev().find(|(u, _, m)| m != mint && u != creator).map(|x| x.0)
    }

    /// The one place that decides: a live transaction goes to the sender; anything else is simulated.
    #[allow(clippy::too_many_arguments)]
    fn dispatch(&mut self, pid: &str, kind: &'static str, role: &str, sig: String, bytes: Vec<u8>, dry: bool, probe: bool,
                mint: &str, name: &str, out: &Out) {
        if !dry {
            if let Some(tx) = &out.send {
                let _ = tx.send(ToSend { signature: sig, bytes });
                return;
            }
            self.log(format!("cannot send {kind} {}…: no sender thread", &sig[..8]));
            return;
        }
        let payer = self.wallet_b58.clone();
        self.simulate(&format!("{pid}:{role}"), bytes, pid, mint, name, role, kind, probe, &payer, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate(&mut self, tag: &str, bytes: Vec<u8>, pid: &str, mint: &str, name: &str, role: &str, kind: &'static str, probe: bool,
                payer: &str, out: &Out) {
        let rate = self.opts.sim_per_sec.max(0.0);
        let cap = (rate * 60.0).max(1.0);
        let (tokens, at) = self.sim_bucket;
        let tokens = (tokens + at.elapsed().as_secs_f64() * rate).min(cap);
        if tokens < 1.0 {
            self.sim_bucket = (tokens, Instant::now());
            self.stats.sims_skipped_rate += 1;
            return;
        }
        self.sim_bucket = (tokens - 1.0, Instant::now());
        self.stats.sims_sent += 1;
        self.sims.insert(tag.to_string(), SimCtx { pid: pid.into(), mint: mint.into(), name: name.into(), role: role.into(), kind, probe,
                                                   payer: payer.into() });
        let _ = out.rpc.send(ToRpc::Simulate(tag.to_string(), bytes, false));
    }

    // ---- fills --------------------------------------------------------------------------------------------------

    fn on_own(&mut self, t: &TradeEv, out: &Out) {
        let Some(sig) = t.sig.clone() else { return };
        let sent = self.sent.remove(&sig);
        let Some((kind, pid)) = self.signed.get(&sig).cloned() else {
            self.stats.foreign_trades += 1;
            let mint = b58(&t.mint);
            self.foreign = Some(json!({"at": now(), "mint": mint, "kind": if t.is_buy { "buy" } else { "sale" }, "signature": sig}));
            let msg = format!("FOREIGN {} of {}… on this wallet ({}…): not sent by aiden-live. Buys stop (wallet exclusivity).",
                              if t.is_buy { "BUY" } else { "SALE" }, &mint[..8], &sig[..8]);
            self.alert(out, msg.clone());
            write_file(&self.paths.pause, &msg);
            self.paused = Some(msg);
            return;
        };
        let price = t.curve.price();
        if kind == "buy" {
            let Some(p) = self.pos(&pid) else { return };
            if p.state != "buying" {
                return;
            }
            let cost = t.sol + t.fee + t.creator_fee;
            let c_slot = p.c_slot;
            let fees = self.settings.tx_lamports(self.settings.buy_tip_lamports);
            let p = self.pos(&pid).unwrap();
            p.state = "held".into();
            p.tokens = Some(t.tokens);
            p.entry_price = Some(price);
            p.tx_costs += fees;
            p.fill = Some(Fill { signature: Some(sig.clone()), slot: t.slot, slots_after_launch: t.slot as i64 - c_slot as i64,
                                 cost_sol: cost as f64 / 1e9, tokens: t.tokens, price, ms: now() * 1000.0, hypothetical: false });
            let hedge = p.buy.as_ref().is_some_and(|b| b.signature != sig);
            let name = p.name.clone().unwrap_or_default();
            self.pending.retain(|x| x.2 != pid);
            let _ = sent;
            self.link_exit(&pid);
            self.persist(out);
            self.log(format!("BOUGHT {name}: {:.4} SOL, {} tokens, slot +{} after launch{}", cost as f64 / 1e9, t.tokens,
                             t.slot as i64 - c_slot as i64, if hedge { " (the hedge: its creator had switched)" } else { "" }));
            let mint = b58(&t.mint);
            self.check_exits(&mint, out);
            return;
        }
        let Some(p) = self.pos(&pid) else { return };
        if p.state != "selling" && p.state != "held" && p.state != "jupiter" {
            return;
        }
        let back = t.sol.saturating_sub(t.fee + t.creator_fee);
        let fees = self.settings.tx_lamports(self.settings.sell_tip_lamports);
        let p = self.pos(&pid).unwrap();
        p.tx_costs += fees;
        let sale = p.sale.get_or_insert_with(Sale::default);
        sale.signature = Some(sig);
        sale.slot = Some(t.slot);
        sale.proceeds_sol = Some(back as f64 / 1e9);
        sale.price = Some(price);
        sale.ms = Some(now() * 1000.0);
        self.close(&pid, "closed", None, out);
    }

    /// The fp stack: once a leg fills, leg 2's exits are measured from leg 1's entry (if leg 1 filled).
    fn link_exit(&mut self, id: &str) {
        let Some(p) = self.positions.iter().find(|p| p.id == id) else { return };
        let Some(st) = p.stack.clone() else { return };
        let Some(pair) = st.pair.clone() else { return };
        if st.leg == 1 {
            let e = p.entry_price;
            if let Some(x) = self.pos(&pair).and_then(|q| q.stack.as_mut()) {
                x.exit_entry = e;
            }
        } else if st.leg == 2 {
            let e = self.positions.iter().find(|q| q.id == pair).and_then(|q| q.entry_price);
            if e.is_some() {
                if let Some(x) = self.pos(id).and_then(|q| q.stack.as_mut()) {
                    x.exit_entry = e;
                }
            }
        }
    }

    /// Other open positions (legs) of the same coin: they share the wallet's one token account.
    fn siblings_open(&self, id: &str, mint: &str) -> bool {
        self.positions.iter().any(|q| q.mint == mint && q.id != id && q.open())
    }

    /// A recounted token balance of the coin of position `id`: its share (minus the tokens of the coin's other open
    /// legs). Without other legs: the balance itself.
    fn own_share(&self, id: &str, balance: u64) -> u64 {
        let Some(p) = self.positions.iter().find(|p| p.id == id) else { return balance };
        let others: u64 = self.positions.iter().filter(|q| q.mint == p.mint && q.id != id && q.open()).map(|q| q.tokens.unwrap_or(0)).sum();
        balance.saturating_sub(others)
    }

    /// The fp stack: the coin's last leg closed while an earlier leg's sale left the shared token account open (it
    /// could not close it: the other leg's tokens were in it). One small transaction closes it (its rent comes back);
    /// its signature joins this position's (so its chain P&L counts it). Some((sig, fee)).
    fn close_ata(&mut self, p: &Position, out: &Out) -> Option<(String, u64)> {
        let (blockhash, _) = self.chain?;
        let m = crate::events::from_b58(&p.mint)?;
        let program = p.token_program.as_deref().and_then(crate::events::from_b58).unwrap_or(P.token);
        let mut a = Addresses::new(&m, &program, &self.wallet, Some(&self.volume));
        if let Some(acc) = p.account.as_deref().and_then(crate::events::from_b58) {
            a.user_ata = acc;
        }
        let s = self.settings.clone();
        let tip_acc = self.pick(&P.sender_tips);
        const CLOSE_CU: u32 = 20_000;
        let ixs = vec![pump::compute_limit(CLOSE_CU), pump::compute_price(s.cu_price_micro_lamports), pump::close_account(&a),
                       pump::transfer(&a.user, &tip_acc, s.sell_tip_lamports)];
        let t = sign(&self.key, &self.wallet, &ixs, &blockhash);
        let fee = 5_000 + (CLOSE_CU as u64 * s.cu_price_micro_lamports).div_ceil(1_000_000) + s.sell_tip_lamports;
        let name = p.name.clone().unwrap_or_default();
        self.dispatch(&p.id, "close", "own-close", t.signature.clone(), t.bytes, p.dry, p.probe, &p.mint, &name, out);
        self.log(format!("{}CLOSE ACCOUNT {name}: every leg of the coin is done, closing its token account (rent back; {}…)",
                         if p.dry { "DRY " } else { "" }, &t.signature[..8]));
        Some((t.signature, fee))
    }

    // ---- exits and sales ----------------------------------------------------------------------------------------

    fn exit_due(&self, p: &Position) -> Option<(String, f64)> {
        if p.state != "held" {
            return None;
        }
        if let Some(r) = &p.sell_request {
            return Some((r.clone(), f64::NAN));
        }
        let entry = p.entry_price?;
        // the fp stack's 2nd buy: measured from the 1st buy's entry (both legs sell at the same moment, as backtested)
        let entry = p.stack.as_ref().and_then(|x| x.exit_entry).unwrap_or(entry);
        let m = crate::events::from_b58(&p.mint)?;
        let s = &self.settings;
        let mut x = f64::NAN;
        if let Some(c) = self.coins.get(&m) {
            x = c.curve.price() / entry;
            if x >= s.take_profit {
                return Some(("take profit".into(), x));
            }
            if x <= s.stop_loss {
                return Some(("stop loss".into(), x));
            }
        }
        let limit = p.t0 as f64 + s.time_limit_s;
        // chain time (the feed's event timestamps); the wall clock as a fallback if the feed stalls
        if (self.clock > 0 && self.clock as f64 >= limit) || now() >= limit + 5.0 {
            return Some(("time limit".into(), x));
        }
        None
    }

    fn check_exits(&mut self, mint: &str, out: &Out) {
        let due: Vec<(String, String, f64)> = self.positions.iter().filter(|p| p.mint == mint)
            .filter_map(|p| self.exit_due(p).map(|(w, x)| (p.id.clone(), w, x))).collect();
        for (id, why, x) in due {
            self.send_sale(&id, &why, x, out);
        }
    }

    /// The sale's curve, its creator now (for the vault), and whether it is complete.
    fn sale_terms(&self, p: &Position) -> Option<(Curve, Pubkey, bool)> {
        let m = crate::events::from_b58(&p.mint)?;
        let c = self.coins.get(&m)?;
        let creator = p.vault_creator.as_deref().and_then(crate::events::from_b58).unwrap_or(c.creator_now);
        Some((c.curve, creator, c.complete))
    }

    fn send_sale(&mut self, id: &str, reason: &str, x: f64, out: &Out) {
        let Some(i) = self.positions.iter().position(|p| p.id == id) else { return };
        if !self.positions[i].open() || self.positions[i].sending || self.positions[i].state == "buying" || self.positions[i].state == "jupiter" {
            return;
        }
        let dry = self.positions[i].dry;
        if !dry && !self.can_sell_live(out) {
            if self.positions[i].sell_request.is_none() {
                self.positions[i].sell_request = Some(reason.to_string());
                self.log(format!("SALE of {} due ({reason}) but sending isn't possible (LIVE_SEND / sender / Helius key): waiting",
                                 self.positions[i].mint));
            }
            return;
        }
        let Some((curve, creator, complete)) = self.sale_terms(&self.positions[i]) else {
            if !dry {
                let _ = out.rpc.send(ToRpc::Curve(self.positions[i].mint.clone()));
                self.positions[i].sending = true;
            }
            return;
        };
        let first = self.positions[i].state == "held";
        if first {
            let p = &mut self.positions[i];
            p.sell_request = None;
            p.state = "selling".into();
            p.sale = Some(Sale { reason: Some(reason.into()), trigger_ms: Some(now() * 1000.0), trigger_x: x.is_finite().then_some(x),
                                 hypothetical: dry, ..Default::default() });
            let name = p.name.clone().unwrap_or_else(|| p.mint[..8].to_string());
            self.log(format!("{}SELL {name} ({reason}{})", if dry { "DRY " } else { "" },
                             if x.is_finite() { format!(", x{x:.3}") } else { String::new() }));
        }
        if complete {
            if self.start_jupiter(id, "curve complete", out) {
                return;
            }
            let msg = format!("{}: its bonding curve completed (6005). The PumpSwap AMM sale is NOT implemented: sell it by hand on pump.fun / PumpSwap", self.positions[i].mint);
            if !dry {
                self.alert(out, msg.clone());
            }
            self.close(id, "stranded", Some(msg), out);
            return;
        }
        let s = self.settings.clone();
        let p = &self.positions[i];
        let stop = p.sale.as_ref().and_then(|x| x.reason.as_deref()) == Some("stop loss");
        let slip = if p.sell_attempts > 0 { s.retry_sell_slippage_bps } else { s.sell_slippage_bps };
        let tokens = p.tokens.unwrap_or(0);
        // the fp stack: another leg of the coin still holds tokens in the same account: sell ours, keep the account
        let keep_account = self.siblings_open(id, &p.mint);
        let q = pump::sell_quote(&curve, tokens, slip);
        let min_sol = if (stop && s.stop_loss_any_price) || p.any_price { 0 } else { q.min_sol_output };
        let program = p.token_program.as_deref().and_then(crate::events::from_b58).unwrap_or(P.token);
        let Some(m) = crate::events::from_b58(&p.mint) else { return };
        let mut a = Addresses::new(&m, &program, &self.wallet, Some(&self.volume));
        if let Some(acc) = p.account.as_deref().and_then(crate::events::from_b58) {
            a.user_ata = acc;
        }
        let (mint_s, name, probe) = (p.mint.clone(), p.name.clone().unwrap_or_default(), p.probe);
        let fee = self.pick(&P.fee_recipients);
        let buyback = self.pick(&P.buyback_recipients);
        let tip_acc = self.pick(&P.sender_tips);
        let vault = pump::creator_vault(&creator);
        let Some((blockhash, last_valid)) = self.chain else { return };
        let ixs = sale_ixs(&s, &a, &vault, &fee, &buyback, tokens, min_sol, &tip_acc, !keep_account);
        if keep_account {
            self.ata_open.insert(mint_s.clone());
        }
        let t = sign(&self.key, &self.wallet, &ixs, &blockhash);
        let sig = t.signature.clone();
        self.stats.sales_built += 1;
        self.dispatch(id, "sell", "own-sell", sig.clone(), t.bytes, dry, probe, &mint_s, &name, out);
        self.check_layout(&ixs[2], &a, &creator, false, "sell");
        self.signed.insert(sig.clone(), ("sell", id.to_string()));
        let p = &mut self.positions[i];
        p.sigs.push((sig.clone(), "sell".into()));
        let sale = p.sale.get_or_insert_with(Sale::default);
        sale.sent_ms = sale.sent_ms.or(Some(now() * 1000.0));
        sale.min_sol = Some(min_sol as f64 / 1e9);
        if dry {
            // the sale's layout with a real holder of the coin as the stand-in seller (all its tokens, so the
            // CloseAccount after it is valid too)
            let holder = self.coins.get(&m).and_then(|c| c.holders.iter().filter(|(u, n)| **n > 0 && **u != self.wallet)
                .max_by_key(|(_, n)| **n).map(|(u, n)| (*u, *n as u64)));
            if let Some((u, n)) = holder {
                let ha = Addresses::new(&m, &program, &u, None);
                let hq = pump::sell_quote(&curve, n, slip);
                let hx = sale_ixs(&s, &ha, &vault, &fee, &buyback, n, if stop { 0 } else { hq.min_sol_output }, &tip_acc, true);
                let bytes = sol::unsigned(&sol::message(&u, &hx, &blockhash));
                self.simulate(&format!("{id}:shadow-sell"), bytes, id, &mint_s, &name, "shadow-sell", "sell", probe, &b58(&u), out);
            }
            // hypothetical proceeds at the trigger's curve, our sale's own fees
            let p = &mut self.positions[i];
            p.tx_costs += s.tx_lamports(s.sell_tip_lamports);
            let sale = p.sale.get_or_insert_with(Sale::default);
            sale.proceeds_sol = Some(q.sol_out_net as f64 / 1e9);
            sale.price = Some(curve.price());
            sale.ms = Some(now() * 1000.0);
            self.close(id, "closed", None, out);
            return;
        }
        self.sent.insert(sig, Sent { kind: "sell", pid: id.to_string(), last_valid, sent_at: Instant::now(), landed_at: None,
                                     resent: false, pair: vec![] });
        self.persist(out);
    }

    /// Every open position of `mint` (its curve just completed): straight to the Jupiter sale.
    fn complete_held(&mut self, mint: &str, out: &Out) {
        let ids: Vec<String> = self.positions.iter()
            .filter(|p| p.mint == mint && p.open() && (p.state == "held" || p.state == "selling")).map(|p| p.id.clone()).collect();
        for id in ids {
            self.start_jupiter(&id, "curve completed (feed)", out);
        }
    }

    /// Hands the position to the Jupiter worker (JUP_SELL=1). False: not possible (JUP_SELL=0, or a live position
    /// that can't be sold live now): the caller keeps the old behaviour.
    fn start_jupiter(&mut self, id: &str, why: &str, out: &Out) -> bool {
        if !self.opts.jup_sell {
            return false;
        }
        let Some(i) = self.positions.iter().position(|p| p.id == id && p.open()) else { return false };
        let dry = self.positions[i].dry;
        if self.positions[i].state == "jupiter" {
            return true;
        }
        if !dry && !self.can_sell_live(out) {
            return false;
        }
        let o = self.opts.clone();
        let p = &mut self.positions[i];
        p.state = "jupiter".into();
        p.sending = true;
        p.last_error = Some(why.to_string());
        if p.sale.is_none() {
            p.sale = Some(Sale { reason: Some("curve completed".into()), trigger_ms: Some(now() * 1000.0), hypothetical: dry, ..Default::default() });
        }
        let tokens = p.tokens.unwrap_or(0);
        // the fp stack: never sell more than this leg's tokens (the other leg sells its own)
        let own_only = p.stack.as_ref().is_some_and(|x| x.stack);
        let job = JupJob { pid: id.to_string(), mint: p.mint.clone(), tokens, dry, own_only, slippage_bps: o.jup_slippage_bps, any_price: o.jup_any_price,
                           give_up_s: o.jup_give_up_s, priority_lamports: o.jup_priority_lamports, trigger: Instant::now() };
        let name = p.name.clone().unwrap_or_else(|| p.mint[..8].to_string());
        let _ = out.jup.send(job);
        self.log(format!("{}JUPITER SALE {name}: {why}: {tokens} tokens via Jupiter ({} bps{})", if dry { "DRY " } else { "" },
                         o.jup_slippage_bps, if o.jup_any_price { ", widening to any price" } else { "" }));
        self.persist(out);
        true
    }

    /// The Jupiter worker's answers.
    pub fn on_jup(&mut self, m: FromJup, out: &Out) {
        match m {
            FromJup::Note(msg) => self.log(msg),
            FromJup::Sold { pid, signature, slot, delta_lamports, fee, tokens, route, quoted_out, min_out, slippage_bps, tries, timing, failed_fees, sent } => {
                self.signed.insert(signature.clone(), ("sell", pid.clone()));
                let Some(p) = self.pos(&pid) else {
                    self.log(format!("JUPITER sale {} landed for a position already closed", &signature[..8]));
                    return;
                };
                let was = p.sale.as_ref().and_then(|s| s.reason.clone()).unwrap_or_default();
                p.tx_costs += fee + failed_fees;
                p.sending = false;
                add_sigs(p, &sent);
                add_sigs(p, std::slice::from_ref(&signature));
                let sale = p.sale.get_or_insert_with(Sale::default);
                sale.reason = Some("migrated: Jupiter".into());
                sale.signature = Some(signature);
                sale.slot = Some(slot);
                sale.proceeds_sol = Some((delta_lamports + fee as i64) as f64 / 1e9);
                sale.min_sol = Some(min_out as f64 / 1e9);
                sale.sent_ms = sale.sent_ms.or(Some(now() * 1000.0));
                sale.ms = Some(now() * 1000.0);
                let why = format!("curve completed (sale was: {was}); sold {tokens} tokens via Jupiter ({route}), {slippage_bps} bps, try {tries}, quote {:.6} SOL; {}",
                                  quoted_out as f64 / 1e9, timing.line());
                self.log(format!("JUPITER SOLD: {why}"));
                self.close(&pid, "closed", Some(why), out);
            }
            FromJup::Simulated { pid, ok, detail, quoted_out, route, units, timing } => {
                let fee = 5_000 + self.opts.jup_priority_lamports;
                let Some(p) = self.pos(&pid) else { return };
                let (mint, name, probe) = (p.mint.clone(), p.name.clone().unwrap_or_default(), p.probe);
                p.tx_costs += fee;
                p.sending = false;
                let sale = p.sale.get_or_insert_with(Sale::default);
                sale.reason = Some("migrated: Jupiter".into());
                sale.proceeds_sol = Some(quoted_out as f64 / 1e9);
                sale.ms = Some(now() * 1000.0);
                sale.hypothetical = true;
                let why = format!("DRY Jupiter sale ({route}): quote {:.6} SOL; {detail}; {}", quoted_out as f64 / 1e9, timing.line());
                let _ = out.writer.send(ToWriter::Sim(json!({"at": now(), "pid": pid, "mint": mint, "name": name, "role": "own-jupiter", "probe": probe,
                    "payer": self.wallet_b58, "class": detail, "verdict": if ok { "pass" } else { "info" }, "units": units, "ms": timing.simulated_ms})));
                self.close(&pid, "closed", Some(why), out);
            }
            FromJup::NoTokens { pid, sent } => {
                let in_flight = self.sent.values().any(|s| s.pid == pid);
                let Some(p) = self.pos(&pid) else { return };
                p.sending = false;
                add_sigs(p, &sent);
                if in_flight {
                    // a curve sale sent before the completion landed: its fill closes the position
                    p.state = "selling".into();
                    self.log(format!("JUPITER: no tokens of {} left: an earlier curve sale landed, waiting for it", pid));
                } else {
                    self.close(&pid, "closed", Some("no tokens left in the wallet at the Jupiter sale".into()), out);
                }
            }
            FromJup::Failed { pid, error, tries, failed_fees, sent } => {
                let Some(p) = self.pos(&pid) else { return };
                p.tx_costs += failed_fees;
                add_sigs(p, &sent);
                p.sending = false;
                let (mint, name, dry) = (p.mint.clone(), p.name.clone().unwrap_or_default(), p.dry);
                let msg = format!("{mint} ({name}): curve complete; the Jupiter sale failed after {tries} tries (last: {error}): sell it by hand");
                if !dry {
                    self.alert(out, msg.clone());
                }
                self.close(&pid, "stranded", Some(msg), out);
            }
        }
    }

    fn sale_failed(&mut self, id: &str, why: String, out: &Out) {
        self.note_error(&format!("sale {id}: {why}"));
        let s = self.settings.clone();
        let Some(i) = self.positions.iter().position(|p| p.id == id && p.open()) else { return };
        let custom = custom_code(&why);
        if self.positions[i].state == "jupiter" {
            // a curve sale still in flight when the Jupiter sale started: its failure means nothing now
            self.positions[i].sell_attempts += 1;
            return;
        }
        let p = &mut self.positions[i];
        p.sell_attempts += 1;
        p.last_error = Some(why.clone());
        p.sending = false;
        let name = p.name.clone().unwrap_or_else(|| p.mint[..8].to_string());
        match custom {
            Some(6005) => {
                if self.start_jupiter(id, "curve complete (6005)", out) {
                    return;
                }
                let p = &self.positions[i];
                let msg = format!("{} ({name}): curve complete (6005); the PumpSwap AMM sale is NOT implemented: sell it by hand", p.mint);
                self.alert(out, msg.clone());
                self.close(id, "stranded", Some(msg), out);
                return;
            }
            Some(6023) => {
                p.recounts += 1;
                if p.recounts > s.recount_give_up {
                    let msg = format!("{} recounts failed (6023 NotEnoughTokensToSell): sell it by hand", s.recount_give_up);
                    self.close(id, "stranded", Some(msg), out);
                    return;
                }
                // recount the token account, then sell what is there
                let program = p.token_program.as_deref().and_then(crate::events::from_b58).unwrap_or(P.token);
                let acc = match p.account.clone() {
                    Some(a) => a,
                    None => match crate::events::from_b58(&p.mint) {
                        Some(m) => b58(&pump::ata(&self.wallet, &m, &program)),
                        None => return,
                    },
                };
                self.positions[i].sending = true;
                let _ = out.rpc.send(ToRpc::TokenBalance(id.to_string(), acc));
                self.log(format!("sale of {name}: 6023, recounting its tokens"));
                return;
            }
            Some(2006) => {
                p.vault_switches += 1;
                if p.vault_switches > s.vault_switch_give_up {
                    self.close(id, "stranded", Some(format!("creator vault mismatch (2006) {} times: sell it by hand", s.vault_switch_give_up)), out);
                    return;
                }
                // read the creator from the stream again, or switch to the sharing config's vault
                let m = crate::events::from_b58(&p.mint);
                let now_creator = m.and_then(|m| self.coins.get(&m)).map(|c| c.creator_now);
                let shared = m.map(|m| pump::sharing_config(&m));
                let cur = p.vault_creator.as_deref().and_then(crate::events::from_b58).or(now_creator);
                let next = if cur == shared { now_creator.filter(|c| Some(*c) != shared).or(p.creator.as_deref().and_then(crate::events::from_b58)) } else { shared };
                p.vault_creator = next.map(|k| b58(&k));
            }
            _ => {}
        }
        let p = &self.positions[i];
        if p.sell_attempts >= s.sell_give_up {
            let msg = format!("{} sale attempts failed (last: {why}): sell it by hand", s.sell_give_up);
            self.alert(out, format!("{} ({name}) stranded: {msg}", p.mint));
            self.close(id, "stranded", Some(msg), out);
            return;
        }
        let attempts = p.sell_attempts;
        self.log(format!("sale of {name} failed ({why}); retry {attempts}"));
        let wait = Duration::from_secs_f64((0.4 * attempts as f64).min(5.0));
        self.retries.push((Instant::now() + wait, id.to_string()));
        self.persist(out);
    }

    fn buy_failed(&mut self, sig: &str, pair: &[String], why: String, out: &Out) {
        let Some(pid) = self.signed.get(sig).map(|s| s.1.clone()) else { return };
        let others = pair.iter().any(|s| self.sent.contains_key(s));
        let Some(p) = self.pos(&pid) else { return };
        p.buy_errors.push(why);
        if others || p.state != "buying" {
            self.persist(out);
            return;
        }
        let mut seen: Vec<String> = Vec::new();
        for e in &p.buy_errors {
            if !seen.contains(e) {
                seen.push(e.clone());
            }
        }
        self.pending.retain(|x| x.2 != pid);
        self.close(&pid, "failed", Some(seen.join("; ")), out);
    }

    fn close(&mut self, id: &str, state: &str, why: Option<String>, out: &Out) {
        let Some(i) = self.positions.iter().position(|p| p.id == id) else { return };
        let mut p = self.positions.remove(i);
        p.state = state.into();
        p.closed_at = Some(now());
        if why.is_some() {
            p.why = why.clone();
        }
        // the fp stack: the coin's last leg is done and an earlier sale kept the shared token account open: close it
        if self.ata_open.contains(&p.mint) && !self.positions.iter().any(|q| q.mint == p.mint && q.open()) {
            self.ata_open.remove(&p.mint);
            if state != "stranded" && !p.probe {
                if let Some((sig, fee)) = self.close_ata(&p, out) {
                    p.sigs.push((sig, "close".into()));
                    p.tx_costs += fee;
                }
            }
        }
        let cost = p.fill.as_ref().map_or(0.0, |f| f.cost_sol);
        let proceeds = p.sale.as_ref().and_then(|s| s.proceeds_sol).unwrap_or(0.0);
        let net = if p.leftover.is_some() || (state == "failed" && p.fill.is_none() && p.tx_costs == 0) {
            if state == "failed" { Some(-(p.tx_costs as f64) / 1e9) } else { None }
        } else if state == "stranded" {
            Some(-cost - p.tx_costs as f64 / 1e9)
        } else {
            Some(proceeds - cost - p.tx_costs as f64 / 1e9)
        };
        p.net_sol = net;
        p.ret = net.filter(|_| p.size_sol > 0.0).map(|n| n / p.size_sol);
        if let Some(n) = net.filter(|_| !p.probe) {
            self.closed.push((now(), n, p.dry, p.id.clone()));
        }
        // live: the chain's P&L replaces the estimate once the RPC thread has read every transaction back
        if !p.dry && !p.probe {
            p.net_sol_est = net;
            self.queue_chain(&p, out);
        }
        let label = p.name.clone().unwrap_or_else(|| p.mint[..8].to_string());
        let reason = p.sale.as_ref().and_then(|s| s.reason.clone()).unwrap_or_default();
        let (dry, probe) = (p.dry, p.probe);
        let _ = out.writer.send(ToWriter::Trade(serde_json::to_value(&p).unwrap_or(Value::Null)));
        self.persist(out);
        let tag = if probe { "DRY PROBE " } else if dry { "DRY " } else { "" };
        match (state, net) {
            ("closed", Some(n)) => self.log(format!("{tag}SOLD {label} ({reason}): {n:+.4} SOL ({:+.1}%)", n / p.size_sol * 100.0)),
            _ => self.log(format!("{tag}{} {label}: {}", state.to_uppercase(), why.unwrap_or_default())),
        }
        self.breaker(dry, probe, out);
    }

    /// The session-loss breaker (live: the PAUSED file; dry run: in memory).
    fn breaker(&mut self, dry: bool, probe: bool, out: &Out) {
        if !dry {
            let net = self.session_net(false);
            if net <= -self.settings.max_session_loss_sol && self.paused.is_none() {
                let msg = format!("session loss {net:.3} SOL reached -{} SOL: buys paused (sales continue). Delete {} to resume.",
                                  self.settings.max_session_loss_sol, self.paths.pause.display());
                write_file(&self.paths.pause, &msg);
                self.paused = Some(msg.clone());
                self.alert(out, msg);
            }
        } else if !probe {
            let net = self.session_net(true);
            if net <= -self.settings.max_session_loss_sol && self.dry_paused.is_none() {
                self.dry_paused = Some(format!("dry session loss {net:.3} SOL reached the breaker"));
                self.log("DRY: the loss breaker would pause buys now (dry run: in memory only)");
            }
        }
    }

    /// Every signature of a position: buy (+ hedge), failed tries, sale(s), resends, Jupiter sends.
    pub fn position_sigs(p: &Position) -> Vec<String> {
        let mut all: Vec<&str> = p.sigs.iter().map(|s| s.0.as_str()).collect();
        if let Some(b) = &p.buy {
            all.push(&b.signature);
            all.extend(b.signatures.iter().map(|s| s.as_str()));
        }
        all.extend(p.fill.as_ref().and_then(|f| f.signature.as_deref()));
        all.extend(p.sale.as_ref().and_then(|s| s.signature.as_deref()));
        let mut out: Vec<String> = Vec::new();
        for s in all {
            if !s.is_empty() && !s.starts_with('(') && !out.iter().any(|x| x == s) {
                out.push(s.to_string());
            }
        }
        out
    }

    /// Hands a closed live position to the RPC thread (low priority) for its chain P&L. Leftovers (no buy of this
    /// position) keep no P&L.
    fn queue_chain(&mut self, p: &Position, out: &Out) {
        if p.dry || p.probe || p.leftover.is_some() {
            return;
        }
        let sigs = Self::position_sigs(p);
        if sigs.is_empty() {
            return;
        }
        let _ = out.rpc.send(ToRpc::ChainNet { pid: p.id.clone(), sigs, closed_at: p.closed_at.unwrap_or_else(now) });
        self.chain_wait.insert(p.id.clone(), p.clone());
    }

    /// The chain's P&L of a closed live position: net_sol / ret from the chain when complete, the record appended
    /// again (same id: readers keep the last record per id), the totals and the breaker updated.
    fn on_chain(&mut self, c: ChainNet, out: &Out) {
        let Some(mut p) = self.chain_wait.remove(&c.pid) else { return };
        apply_chain(&mut p, c.net_lamports, c.total, c.found, c.complete);
        let complete = p.chain_complete == Some(true);
        let label = p.name.clone().unwrap_or_else(|| p.mint[..8].to_string());
        let est = p.net_sol_est;
        if complete {
            if let Some(e) = self.closed.iter_mut().find(|e| e.3 == p.id) {
                e.1 = p.net_sol.unwrap_or(e.1);
            } else if let (Some(at), Some(n)) = (p.closed_at, p.net_sol) {
                self.closed.push((at, n, p.dry, p.id.clone()));
            }
            self.log(format!("CHAIN P&L {label}: {:+.6} SOL (estimate {}; {})", c.net_lamports as f64 / 1e9,
                             est.map_or("none".into(), |e| format!("{e:+.6}, diff {:+.6}", c.net_lamports as f64 / 1e9 - e)), c.detail));
        } else {
            self.log(format!("CHAIN P&L {label}: incomplete ({}); keeping the estimate {}", c.detail, est.map_or("none".into(), |e| format!("{e:+.6}"))));
        }
        let _ = out.writer.send(ToWriter::Trade(serde_json::to_value(&p).unwrap_or(Value::Null)));
        self.breaker(p.dry, p.probe, out);
    }

    // ---- what the other threads answer ------------------------------------------------------------------------

    pub fn on_send(&mut self, r: FromSend, out: &Out) {
        if let Some(pid) = self.signed.get(&r.signature).map(|s| s.1.clone()) {
            if let Some(b) = self.pos(&pid).and_then(|p| p.buy.as_mut()) {
                if b.signatures.contains(&r.signature) && b.send_ms.is_none() {
                    b.send_ms = Some(r.ms);
                }
            }
        }
        if r.ok {
            return;
        }
        let why = format!("not sent: {}", r.error.unwrap_or_default());
        let Some(sent) = self.sent.remove(&r.signature) else { return };
        if sent.kind == "buy" {
            self.buy_failed(&r.signature, &sent.pair, why, out);
        } else {
            self.sale_failed(&sent.pid, why, out);
        }
    }

    pub fn on_rpc(&mut self, m: FromRpc, out: &Out) {
        match m {
            FromRpc::Chain { blockhash, last_valid } => self.chain = Some((blockhash, last_valid)),
            FromRpc::Balance(b) => self.balance = Some(b),
            FromRpc::Failed(e) => {
                self.stats.rpc_errors += 1;
                self.note_error(&format!("RPC: {e}"));
                if self.stats.rpc_errors % 20 == 1 {
                    self.log(format!("RPC: {e}"));
                }
            }
            FromRpc::Statuses(list) => {
                self.following = false;
                let height = self.chain.map_or(0, |c| c.1.saturating_sub(150));
                for (sig, st) in list {
                    let Some(sent) = self.sent.get_mut(&sig) else { continue };
                    match st {
                        None => {
                            if height > sent.last_valid {
                                let sent = self.sent.remove(&sig).unwrap();
                                if sent.kind == "buy" {
                                    self.buy_failed(&sig, &sent.pair, "the buy never landed (blockhash expired)".into(), out);
                                } else if !self.sent.values().any(|s| s.pid == sent.pid) {
                                    self.retry_sale(&sent.pid, out);
                                }
                            } else if sent.kind == "sell" && !sent.resent && sent.sent_at.elapsed() >= Duration::from_secs_f64(self.settings.resend_s) {
                                sent.resent = true;
                                let pid = sent.pid.clone();
                                self.retry_sale(&pid, out);
                            }
                        }
                        Some(crate::rpc::Status { err: Some(e), .. }) => {
                            let sent = self.sent.remove(&sig).unwrap();
                            let fee = 5_000 + (self.settings.cu_limit as u64 * self.settings.cu_price_micro_lamports).div_ceil(1_000_000);
                            if let Some(p) = self.pos(&sent.pid) {
                                p.tx_costs += fee;
                            }
                            let why = format!("failed on chain: {e}");
                            if sent.kind == "buy" {
                                self.buy_failed(&sig, &sent.pair, format!("the buy {why}"), out);
                            } else {
                                self.sale_failed(&sent.pid, why, out);
                            }
                        }
                        Some(_) => {
                            let landed = *sent.landed_at.get_or_insert_with(Instant::now);
                            if landed.elapsed() >= READ_BACK {
                                sent.landed_at = Some(Instant::now());
                                let _ = out.rpc.send(ToRpc::Transaction(sig));
                            }
                        }
                    }
                }
            }
            FromRpc::Transaction(sig, tx) => {
                let Some((err, logs, slot)) = tx else { return };
                let Some(sent) = self.sent.get(&sig) else { return };
                let (kind, pid, pair) = (sent.kind, sent.pid.clone(), sent.pair.clone());
                if let Some(e) = err {
                    self.sent.remove(&sig);
                    if kind == "buy" {
                        self.buy_failed(&sig, &pair, format!("the buy failed on chain: {e}"), out);
                    } else {
                        self.sale_failed(&pid, format!("failed on chain: {e}"), out);
                    }
                    return;
                }
                let own = crate::ev::from_logs(&logs, slot).into_iter().find_map(|e| match e {
                    Ev::Trade(t) if t.user == self.wallet => Some(t),
                    _ => None,
                });
                match own {
                    Some(mut t) => {
                        t.sig = Some(sig);
                        self.on_own(&t, out);
                    }
                    None => {
                        self.sent.remove(&sig);
                    }
                }
            }
            FromRpc::Simulated(tag, res, ms) => self.on_sim(tag, res, ms, out),
            FromRpc::Holdings(h) => self.on_holdings(h, out),
            FromRpc::Curve(mint, acc) => {
                for p in self.positions.iter_mut().filter(|p| p.mint == mint) {
                    p.sending = false;
                }
                match acc {
                    Some(a) => {
                        if let Some(m) = crate::events::from_b58(&mint) {
                            let c = self.coins.entry(m).or_insert_with(|| Coin {
                                creator: a.creator, creator_now: a.creator, token_program: None, c_slot: 0, t0: 0, name: String::new(),
                                symbol: String::new(), curve: Curve::default(), slot2: Curve::default(), complete: false, holders: FxHashMap::default(),
                            });
                            c.curve = Curve { vsr: a.vsr, vtr: a.vtr, rsr: a.rsr, rtr: a.rtr, fee_bps: 95, creator_fee_bps: 30 };
                            c.complete = a.complete;
                            c.creator_now = a.creator;
                        }
                        let ids: Vec<(String, String)> = self.positions.iter().filter(|p| p.mint == mint)
                            .map(|p| (p.id.clone(), p.sale.as_ref().and_then(|s| s.reason.clone()).or(p.sell_request.clone()).unwrap_or("leftover".into()))).collect();
                        for (id, r) in ids {
                            self.send_sale(&id, &r, f64::NAN, out);
                        }
                    }
                    None => {
                        let ids: Vec<String> = self.positions.iter().filter(|p| p.mint == mint).map(|p| p.id.clone()).collect();
                        for id in ids {
                            self.close(&id, "stranded", Some("its bonding curve could not be read".into()), out);
                        }
                    }
                }
            }
            FromRpc::TokenBalance(id, b) => {
                // the fp stack: the account also holds the coin's other open legs' tokens: only this position's share
                let b = b.map(|n| self.own_share(&id, n));
                if let Some(p) = self.pos(&id) {
                    p.sending = false;
                    if let Some(n) = b {
                        p.tokens = Some(n);
                    }
                }
                match b {
                    Some(0) => self.close(&id, "closed", Some("no tokens left in the account at the recount".into()), out),
                    _ => self.retry_sale(&id, out),
                }
            }
            FromRpc::ChainNet(c) => self.on_chain(c, out),
            FromRpc::Exists(tag, e) => {
                if tag == "fresh-volume" {
                    self.log(format!("fresh stand-in payer {}: its pump volume accumulator {}", self.opts.fresh_shadow_payer,
                                     match e { Some(true) => "EXISTS (not fresh: choose another)", Some(false) => "does not exist (a fresh wallet, as ours)", None => "unknown" }));
                    if e == Some(true) {
                        self.fresh_payer = None;
                    }
                }
            }
        }
    }

    fn on_sim(&mut self, tag: String, res: Result<SimResult, String>, ms: f64, out: &Out) {
        let Some(ctx) = self.sims.remove(&tag) else { return };
        let (class, verdict) = match &res {
            Ok(r) => classify(ctx.kind, &ctx.role, r),
            Err(e) if e.starts_with("skipped") => ("skipped (queued too long)".to_string(), "skip"),
            Err(e) => (format!("rpc error: {}", e.chars().take(120).collect::<String>()), "skip"),
        };
        *self.stats.sims.entry(format!("{} | {class}", ctx.role)).or_default() += 1;
        *self.stats.sim_verdicts.entry(verdict.to_string()).or_default() += 1;
        let (err, units, logs) = match &res {
            Ok(r) => (r.err.clone(), r.units, if r.err.is_some() { r.logs.iter().rev().take(10).rev().cloned().collect::<Vec<_>>() } else { vec![] }),
            Err(e) => (Some(json!(e)), None, vec![]),
        };
        let rec = json!({"at": now(), "pid": ctx.pid, "mint": ctx.mint, "name": ctx.name, "role": ctx.role, "probe": ctx.probe,
                         "payer": ctx.payer, "class": class, "verdict": verdict, "err": err, "units": units, "ms": ms, "logs": logs});
        if verdict == "fail" {
            self.note_error(&format!("simulation FAIL {} {}: {class}", ctx.role, ctx.name));
            self.log(format!("SIM FAIL {} {} ({}…): {class}", ctx.role, ctx.name, &ctx.mint[..8]));
        } else {
            self.log(format!("sim {} {}: {class} ({verdict}{})", ctx.role, ctx.name, units.map(|u| format!(", {u} CU")).unwrap_or_default()));
        }
        let _ = out.writer.send(ToWriter::Sim(rec));
    }

    fn retry_sale(&mut self, id: &str, out: &Out) {
        let reason = self.pos(id).and_then(|p| p.sale.as_ref().and_then(|s| s.reason.clone())).unwrap_or_else(|| "retry".into());
        self.send_sale(id, &reason, f64::NAN, out);
    }

    // ---- restart ------------------------------------------------------------------------------------------------

    /// positions.json from the last run: live positions are reconciled with the wallet's token accounts (both token
    /// programs) and sold; dry ones are dropped.
    pub fn recover(&mut self, out: &Out) {
        if self.recovered {
            return;
        }
        self.recovered = true;
        if let Some(k) = crate::events::from_b58(&self.opts.fresh_shadow_payer) {
            self.fresh_payer = Some(k);
            let _ = out.rpc.send(ToRpc::Exists("fresh-volume".into(), pump::user_volume(&k)));
        }
        let saved: Value = std::fs::read_to_string(&self.paths.positions).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(json!({}));
        if let Value::Object(map) = saved {
            for (_, v) in map {
                let Ok(p) = serde_json::from_value::<Position>(v) else { continue };
                for (sig, kind) in &p.sigs {
                    self.signed.insert(sig.clone(), (if kind == "buy" { "buy" } else { "sell" }, p.id.clone()));
                }
                if p.open() {
                    if p.dry {
                        let mut p = p;
                        p.state = "failed".into();
                        p.closed_at = Some(now());
                        p.why = Some("dry run position dropped at a restart".into());
                        let _ = out.writer.send(ToWriter::Trade(serde_json::to_value(&p).unwrap_or(Value::Null)));
                    } else {
                        self.positions.push(p);
                    }
                }
            }
        }
        if let Ok(text) = std::fs::read_to_string(&self.paths.trades) {
            // a position's record may come twice (the estimate at the close, then the chain's P&L): the last one counts
            let mut last: FxHashMap<String, Value> = FxHashMap::default();
            let mut order: Vec<String> = Vec::new();
            for l in text.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(l) {
                    let id = v["id"].as_str().unwrap_or_default().to_string();
                    if !last.contains_key(&id) {
                        order.push(id.clone());
                    }
                    last.insert(id, v);
                }
            }
            let t = now();
            for id in order {
                let v = &last[&id];
                if let (Some(at), Some(n)) = (v["closed_at"].as_f64(), v["net_sol"].as_f64()) {
                    if !v["probe"].as_bool().unwrap_or(false) {
                        self.closed.push((at, n, v["dry"].as_bool().unwrap_or(true), id.clone()));
                    }
                }
                // closed shortly before a restart: its chain P&L was still being read
                let recent = v["closed_at"].as_f64().is_some_and(|at| t - at < 6.0 * 3600.0);
                if recent && !v["dry"].as_bool().unwrap_or(true) && v.get("chain_complete").is_none_or(|c| c.is_null()) {
                    if let Ok(p) = serde_json::from_value::<Position>(v.clone()) {
                        let mut p = p;
                        p.net_sol_est = p.net_sol_est.or(p.net_sol);
                        self.queue_chain(&p, out);
                    }
                }
            }
        }
        let _ = out.rpc.send(ToRpc::Holdings);
        self.persist(out);
    }

    /// Mints aiden-live really bought (a non-dry record with a fill or a buy signature) in trades.jsonl or open positions.
    fn mints_bought_live(&self) -> std::collections::HashSet<String> {
        let mut s: std::collections::HashSet<String> = self.positions.iter()
            .filter(|p| !p.dry && (p.fill.is_some() || p.buy.is_some())).map(|p| p.mint.clone()).collect();
        if let Ok(text) = std::fs::read_to_string(&self.paths.trades) {
            for l in text.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(l) {
                    let real = !v["dry"].as_bool().unwrap_or(true);
                    let bought = !v["fill"].is_null() || !v["buy"]["signature"].is_null();
                    if real && bought {
                        if let Some(m) = v["mint"].as_str() {
                            s.insert(m.to_string());
                        }
                    }
                }
            }
        }
        s
    }

    fn on_holdings(&mut self, holdings: Vec<Holding>, out: &Out) {
        let mut held: FxHashMap<String, Holding> = holdings.into_iter().filter(|h| h.amount > 0).map(|h| (h.mint.clone(), h)).collect();
        let ids: Vec<String> = self.positions.iter().filter(|p| p.open() && !p.dry).map(|p| p.id.clone()).collect();
        // the fp stack: two legs of one coin share its token account: each leg gets its own tokens (in order, the last
        // leg the rest); a single position gets the whole account, as before
        let mut shares: FxHashMap<String, u64> = FxHashMap::default();
        {
            let mut by_mint: Vec<(String, Vec<String>)> = Vec::new();
            for id in &ids {
                let m = self.positions.iter().find(|p| &p.id == id).unwrap().mint.clone();
                match by_mint.iter_mut().find(|x| x.0 == m) {
                    Some(x) => x.1.push(id.clone()),
                    None => by_mint.push((m, vec![id.clone()])),
                }
            }
            for (m, legs) in by_mint.iter().filter(|x| x.1.len() > 1) {
                let Some(h) = held.get(m) else { continue };
                let mut rem = h.amount;
                for (k, id) in legs.iter().enumerate() {
                    let own = self.positions.iter().find(|p| &p.id == id).and_then(|p| p.tokens).unwrap_or(rem);
                    let take = if k + 1 == legs.len() { rem } else { own.min(rem) };
                    rem -= take;
                    shares.insert(id.clone(), take);
                }
            }
        }
        let mut taken: FxHashMap<String, Holding> = FxHashMap::default();
        for id in ids {
            let mint = self.pos(&id).unwrap().mint.clone();
            let h = match held.remove(&mint) {
                Some(h) => {
                    taken.insert(mint.clone(), h.clone());
                    Some(h)
                }
                None => taken.get(&mint).cloned(),
            };
            let h = h.map(|mut h| {
                if let Some(n) = shares.get(&id) {
                    h.amount = *n;
                }
                h
            }).filter(|h| h.amount > 0);
            match h {
                None => {
                    let state = if self.pos(&id).unwrap().state == "buying" { "failed" } else { "closed" };
                    self.close(&id, state, Some("not in the wallet at the restart".into()), out);
                }
                Some(h) => {
                    let p = self.pos(&id).unwrap();
                    p.state = "held".into();
                    p.tokens = Some(h.amount);
                    p.account = Some(h.account);
                    p.token_program = Some(h.program);
                    p.sell_request = Some("restart".into());
                    p.sending = false;
                    let name = p.name.clone().unwrap_or_else(|| mint[..8].to_string());
                    self.log(format!("RESTART: {name} was held: selling it"));
                }
            }
        }
        let bought = self.mints_bought_live();
        for (mint, h) in held {
            if self.foreign.is_some() {
                self.log(format!("{}… in the wallet left alone: the wallet isn't aiden-live's alone", &mint[..8]));
                continue;
            }
            if !bought.contains(&mint) {
                // never bought by aiden-live: an airdrop / spam transfer. Leave it alone, no position, no alert.
                self.log(format!("IGNORED {}…: {} tokens in the wallet that aiden-live never bought (airdrop/transfer)", &mint[..8], h.amount));
                continue;
            }
            let id = new_id();
            self.positions.push(Position {
                id: id.clone(), mint: mint.clone(), state: "held".into(), tokens: Some(h.amount), account: Some(h.account),
                token_program: Some(h.program), opened_at: now(), leftover: Some("in the wallet at the start".into()),
                sell_request: Some("leftover".into()), model: self.settings.model.clone(), rule: self.settings.rule.clone(), ..Default::default()
            });
            self.log(format!("LEFTOVER {}…: {} tokens in the wallet: selling", &mint[..8], h.amount));
            let _ = out.rpc.send(ToRpc::Curve(mint));
        }
        self.persist(out);
    }

    // ---- the clock ----------------------------------------------------------------------------------------------

    /// Every few ms from the hot loop: control files, time exits, retries, statuses, state, pruning.
    pub fn tick(&mut self, out: &Out) {
        if self.last_files.elapsed() >= Duration::from_millis(500) {
            self.last_files = Instant::now();
            let k = self.paths.kill.exists();
            if k != self.kill {
                self.kill = k;
                self.log(if k { "KILL file found: no new buys (held positions keep selling)" } else { "KILL file removed" });
            }
            let p = std::fs::read_to_string(&self.paths.pause).ok().map(|s| if s.trim().is_empty() { "PAUSED file".to_string() } else { s.trim().to_string() });
            if p != self.paused {
                self.log(match &p { Some(r) => format!("buys PAUSED: {r}"), None => "buys resumed (PAUSED file removed)".into() });
                if p.is_none() {
                    self.foreign = None;
                }
                self.paused = p;
            }
            if self.paths.reload.exists() {
                self.reload(out);
            }
            self.control_requests(out);
            match cfg::read_session(&self.paths, &self.wallet_b58, &self.settings) {
                Ok(s) => {
                    let over = s.hours > 0.0 && now() > s.started + s.hours * 3600.0;
                    if over {
                        if self.session.is_some() {
                            self.log("session time is up: buying stops");
                        }
                        self.session = None;
                        self.session_err = "session time is up".into();
                    } else {
                        if self.session.is_none() {
                            self.log(format!("SESSION started (fingerprint {})", self.fingerprint));
                        }
                        self.session = Some(s);
                    }
                }
                Err(e) => {
                    if self.session.is_some() {
                        self.log(format!("session ended: {e}"));
                    }
                    self.session = None;
                    self.session_err = e;
                }
            }
        }
        let due: Vec<(String, String, f64)> = self.positions.iter().filter_map(|p| self.exit_due(p).map(|(w, x)| (p.id.clone(), w, x))).collect();
        for (id, why, x) in due {
            self.send_sale(&id, &why, x, out);
        }
        let ready: Vec<String> = {
            let t = Instant::now();
            let (now_, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.retries).into_iter().partition(|(at, _)| *at <= t);
            self.retries = later;
            now_.into_iter().map(|(_, id)| id).collect()
        };
        for id in ready {
            if self.pos(&id).is_some_and(|p| p.state == "selling" && !p.sending) {
                self.retry_sale(&id, out);
            }
        }
        // waiting sales (live, not sendable before): try again
        if self.last_prune.elapsed() >= Duration::from_secs(1) {
            let waiting: Vec<(String, String)> = self.positions.iter().filter(|p| p.state == "held" && !p.dry && p.sell_request.is_some())
                .map(|p| (p.id.clone(), p.sell_request.clone().unwrap())).collect();
            for (id, r) in waiting {
                self.send_sale(&id, &r, f64::NAN, out);
            }
            self.last_prune = Instant::now();
            let clock = self.clock;
            let held: Vec<String> = self.positions.iter().filter(|p| p.open()).map(|p| p.mint.clone()).collect();
            self.coins.retain(|m, c| c.t0 >= clock - 900 || held.contains(&b58(m)));
        }
        if !self.sent.is_empty() && !self.following && self.last_follow.elapsed() >= Duration::from_millis(self.opts.status_every_ms) {
            self.following = true;
            self.last_follow = Instant::now();
            let _ = out.rpc.send(ToRpc::Statuses(self.sent.keys().take(256).cloned().collect()));
        }
        if self.last_state.elapsed() >= Duration::from_secs(2) {
            self.last_state = Instant::now();
            let st = self.state(out);
            let _ = out.writer.send(ToWriter::State(st));
        }
    }

    /// livectl.sh's requests: CONTROL_DIR/*.json, {"action": "sell" | "sell_all", "mint": .., "any_price": bool,
    /// "at": .., "by": ..}. Each is logged (CONTROL_LOG) with its outcome, then deleted.
    fn control_requests(&mut self, out: &Out) {
        let Ok(rd) = std::fs::read_dir(&self.paths.control) else { return };
        let mut files: Vec<std::path::PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
        files.sort();
        for f in files {
            let req: Value = std::fs::read_to_string(&f).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(json!({}));
            let _ = std::fs::remove_file(&f);
            let action = req["action"].as_str().unwrap_or("").to_string();
            let any = req["any_price"].as_bool().unwrap_or(false);
            let outcome = match action.as_str() {
                "sell" | "sell_all" => {
                    let mint = req["mint"].as_str().unwrap_or("").to_string();
                    let ids: Vec<String> = self.positions.iter()
                        .filter(|p| p.open() && (action == "sell_all" || p.mint == mint || p.id == mint))
                        .map(|p| p.id.clone()).collect();
                    let mut n = 0;
                    let mut waiting = 0;
                    for id in &ids {
                        let p = self.pos(id).unwrap();
                        p.any_price |= any;
                        let reason = if any { "manual (any price)" } else { "manual" };
                        match p.state.as_str() {
                            "held" => {
                                p.sell_request = Some(reason.into());
                                n += 1;
                                self.send_sale(id, reason, f64::NAN, out);
                            }
                            // already selling: its retries now use the new price limit
                            "selling" | "jupiter" => n += 1,
                            _ => {
                                p.sell_request = Some(reason.into());
                                waiting += 1;
                            }
                        }
                    }
                    if ids.is_empty() { format!("no open position for {}", if action == "sell_all" { "sell-all" } else { &mint }) }
                    else { format!("selling {n} position(s){}{}", if any { " at any price" } else { " at the configured slippage" },
                                   if waiting > 0 { format!("; {waiting} still buying: sold once filled") } else { String::new() }) }
                }
                other => format!("unknown action {other:?}"),
            };
            self.log(format!("MANUAL {action}{}: {outcome}", req["mint"].as_str().map(|m| format!(" {m}")).unwrap_or_default()));
            let _ = out.writer.send(ToWriter::Control(json!({"at": now(), "by": "engine", "request": req, "outcome": outcome})));
        }
    }

    /// The RELOAD file: re-read .env and apply it, only while nothing is held (else it waits). LIVE_SEND, the RPC /
    /// Sender URLs, the Helius key, the wallet and the paths only change on a restart.
    fn reload(&mut self, out: &Out) {
        if self.positions.iter().any(|p| p.open() && !p.probe) {
            if !self.reload_waiting {
                self.reload_waiting = true;
                self.log("RELOAD requested: waits until nothing is held");
            }
            return;
        }
        self.reload_waiting = false;
        let _ = std::fs::remove_file(&self.paths.reload);
        match cfg::load(&self.paths.env) {
            Ok(c) => {
                let mut restart = Vec::new();
                if c.opts.live_send != self.opts.live_send {
                    restart.push("LIVE_SEND");
                }
                if c.opts.rpc_url != self.opts.rpc_url || c.opts.sender_url != self.opts.sender_url || c.helius.is_some() != self.helius {
                    restart.push("RPC_URL / SENDER_URL / HELIUS_API_KEY");
                }
                if c.paths.key != self.paths.key || c.paths.pubkey_expected != self.wallet_b58 {
                    restart.push("WALLET_KEY_FILE / WALLET_PUBKEY_EXPECTED");
                }
                if (c.settings.model == "f1") != self.is_f1() || (c.settings.model == "whale") != self.is_whale() {
                    self.log(format!("RELOAD refused (settings kept): LIVE_MODEL {} -> {} needs a restart (pm2 restart aiden-live, nothing held): \
                                      the F1 fast inputs need 6 h of feed history read at start", self.settings.model, c.settings.model));
                    return;
                }
                if c.settings.whale_min_prior_buys != self.settings.whale_min_prior_buys || c.paths.whale_events != self.paths.whale_events {
                    self.log("RELOAD refused (settings kept): WHALE_MIN_PRIOR_BUYS / WHALE_EVENTS_FILE changes need a restart (pm2 restart \
                              aiden-live-whale, nothing held): the whale rule and its history are set up at start");
                    return;
                }
                if c.settings.whale_link != self.settings.whale_link || c.paths.whale_links != self.paths.whale_links {
                    self.log("RELOAD refused (settings kept): WHALE_LINK / WHALE_LINK_FILE changes need a restart (pm2 restart aiden-live-whale, \
                              nothing held): the link file watcher starts with the process");
                    return;
                }
                let mut opts = c.opts.clone();
                opts.live_send = self.opts.live_send;
                opts.rpc_url = self.opts.rpc_url.clone();
                opts.sender_url = self.opts.sender_url.clone();
                opts.blockhash_every_ms = self.opts.blockhash_every_ms;
                opts.balance_every_ms = self.opts.balance_every_ms;
                opts.status_every_ms = self.opts.status_every_ms;
                if let Err(e) = cfg::check_tips(&c.settings, &opts) {
                    self.log(&format!("RELOAD refused (settings kept): {e}"));
                    return;
                }
                self.settings = c.settings.clone();
                self.opts = opts;
                self.fingerprint = self.settings.fingerprint();
                self.log(format!("RELOAD applied: settings fingerprint now {}{}\n{}", self.fingerprint,
                                 if restart.is_empty() { String::new() } else { format!(" ({} change only on a restart)", restart.join(", ")) },
                                 cfg::describe(&c)));
            }
            Err(e) => self.log(format!("RELOAD refused, settings unchanged: {e:#}")),
        }
        let _ = out;
    }

    /// An open position for status: entry, the price now, the move, the P&L if sold now (fees included), its age.
    fn open_view(&self, p: &Position) -> Value {
        let c = crate::events::from_b58(&p.mint).and_then(|m| self.coins.get(&m));
        let now_price = c.map(|c| c.curve.price());
        let cost = p.fill.as_ref().map(|f| f.cost_sol);
        let value = c.zip(p.tokens).map(|(c, t)| pump::sell_quote(&c.curve, t, 0).sol_out_net as f64 / 1e9);
        let fees = (p.tx_costs + self.settings.tx_lamports(self.settings.sell_tip_lamports)) as f64 / 1e9;
        let pnl = value.zip(cost).map(|(v, c)| v - c - fees);
        json!({"id": p.id, "mint": p.mint, "name": p.name, "state": p.state, "dry": p.dry, "probe": p.probe, "tokens": p.tokens,
               "entry_price": p.entry_price, "now_price": now_price, "move": now_price.zip(p.entry_price).map(|(n, e)| n / e - 1.0),
               "cost_sol": cost, "pnl_if_sold_now_sol": pnl, "age_s": (self.clock - p.t0).max(0), "t0": p.t0,
               "sell_attempts": p.sell_attempts, "last_error": p.last_error, "sale_reason": p.sale.as_ref().and_then(|s| s.reason.clone()),
               "leg": p.stack.as_ref().filter(|x| x.stack).map(|x| x.leg)})
    }

    pub fn state(&self, out: &Out) -> Value {
        let armed = self.armed(out);
        let today = (now() / 86400.0).floor();
        let day = |dry: bool| {
            let v: Vec<f64> = self.closed.iter().filter(|c| c.2 == dry && (c.0 / 86400.0).floor() == today).map(|c| c.1).collect();
            json!({"trades": v.len(), "wins": v.iter().filter(|x| **x > 0.0).count(), "net_sol": v.iter().sum::<f64>()})
        };
        let sum = |dry: bool| {
            let v: Vec<f64> = self.closed.iter().filter(|c| c.2 == dry).map(|c| c.1).collect();
            json!({"trades": v.len(), "wins": v.iter().filter(|x| **x > 0.0).count(), "net_sol": v.iter().sum::<f64>()})
        };
        let rug = {
            let w = self.settings.rug_memory_min as i64 * 60;
            let (rugs, keys) = self.rug.blocked_now(self.clock, w.max(1));
            json!({"min": self.settings.rug_memory_min, "rugs_in_window": rugs, "names_blocked_now": keys,
                   "rugs_seen": self.rug.rugs_total, "launches_followed": self.rug.tracked(), "late_trades": self.rug.late_trades,
                   "skipped": self.stats.skipped.get("rug memory").copied().unwrap_or(0),
                   "recent": self.rug.recent(5).map(|r| json!({"name": r.name, "symbol": r.symbol, "mint": b58(&r.mint), "ret": r.ret,
                                                                "ago_s": self.clock as f64 - (r.vis - 2.0)})).collect::<Vec<_>>()})
        };
        let stack = json!({"on": self.settings.stack_fp, "size_sol": self.settings.stack_fp_size_sol, "f1_buys": self.stack_n[0],
                           "fp_agreed": self.stack_n[1], "second_buys": self.stack_n[2], "skipped": self.stack_n[3],
                           "fp_missing": self.stack_n[4], "accounts_to_close": self.ata_open.len(),
                           "open_legs2": self.positions.iter().filter(|p| p.open() && p.stack.as_ref().is_some_and(|x| x.leg == 2)).count()});
        // the F1FIX block (its own json! call: the state json! below is at the macro recursion limit)
        let f1fix_block = json!({"on": self.settings.f1fix_model, "loaded": self.f1fix.is_some(),
                                "model_day": self.f1fix.as_ref().map(|m| m.model_day.clone()),
                                "cutoff": self.f1fix.as_ref().map(|m| m.cut(&self.settings.rule)),
                                "cutoff_q98": self.f1fix.as_ref().map(|m| m.cutoff),
                                "line": self.f1fix.as_ref().map(|m| self.settings.f1fix_line(m.cut(&self.settings.rule)).0),
                                "fixed": self.settings.f1fix_fixed(), "fixed_cut": self.settings.f1fix_fixed_cut,
                                "line_text": self.settings.f1fix_line_text(self.f1fix.as_ref().map(|m| m.cutoff)),
                                "sha256": self.f1fix.as_ref().map(|m| m.sha256.clone())});
        let whale_v = self.whale.as_ref().map(|w| {
            let (n, c) = w.sizes();
            json!({"rule": format!("dev N{} M{}: buy when an earlier same-creator-buy launch (dev_sol to 4 decimals) in the last {} min got a >= {} SOL non-creator buy within {} s after its decision slot",
                                   self.settings.whale_min_copies, self.settings.whale_memory_min, self.settings.whale_memory_min, self.settings.whale_min_sol, self.settings.whale_window_s),
                   "launches_indexed": n, "creates_waiting": c, "decided": w.decided, "whales_seen": w.whales, "buy_signals": w.hits, "last_t0": w.last_t0})
        });
        let mut st = json!({
            "updated": now(), "mode": if armed.is_ok() { "LIVE" } else { "DRY RUN" }, "not_armed_because": armed.err(),
            "wallet": self.wallet_b58, "balance_sol": self.balance.map(|b| b as f64 / 1e9),
            "phrase": cfg::phrase(&self.wallet_b58), "fingerprint": self.fingerprint, "settings": self.settings, "options": {
                "live_send": self.opts.live_send, "rpc_max_rps": self.opts.rpc_max_rps, "sim_per_sec": self.opts.sim_per_sec,
                "probes": self.opts.probes, "helius_key": self.helius, "jup_sell": self.opts.jup_sell},
            "session": self.session.as_ref().map(|s| json!({"started": s.started, "hours": s.hours})), "session_error": self.session_err,
            "kill": self.kill, "paused": self.paused, "dry_paused": self.dry_paused, "foreign": self.foreign,
            "model_day": if self.is_f1() { self.f1.as_ref().map_or(String::new(), |m| m.model_day.clone()) } else { self.model_day.clone() },
            "cutoff": if self.is_f1() { self.f1.as_ref().map_or(f64::NAN, |m| m.cut(&self.settings.rule)) }
                      else if self.settings.rule == "q98" { self.q98[self.settings.model_index().unwrap()] } else { self.q99[self.settings.model_index().unwrap()] },
            "f1": if self.is_f1() {
                match &self.f1 {
                    Some(m) => json!({"loaded": true, "model_day": m.model_day, "trading_day": m.trading_day, "cutoff_q98": m.cutoff,
                                      "cutoff_q99": m.cutoff_q99, "inputs": m.n_features, "train_rows": m.train_rows, "sha256": m.sha256,
                                      "dir": self.paths.f1_models, "fast_launches_followed": self.rug.fast.as_ref().map_or(0, |f| f.creates)}),
                    None => json!({"loaded": false, "dir": self.paths.f1_models}),
                }
            } else { Value::Null },
            "open": self.positions.iter().filter(|p| p.open()).map(|p| self.open_view(p)).collect::<Vec<_>>(),
            "weather": {"pause_on": self.settings.weather_pause, "theta": self.settings.theta_override().unwrap_or(self.meta_theta),
                        "theta_from": if self.settings.theta_override().is_some() { "WEATHER_THETA" } else { "models/meta.json" },
                        "crash30": if self.weather.0.is_finite() { json!(self.weather.0) } else { Value::Null }, "n": self.weather.1,
                        "paused_now": self.weather.2, "paused_by_models_theta": self.weather.3},
            "today_live": day(false), "today_dry": day(true), "errors": self.errors,
            "live": sum(false), "dry": sum(true), "session_net_live": self.session_net(false), "session_net_dry": self.session_net(true),
            "chain_pending": self.chain_wait.len(),
            "rug_memory": rug,
            "rug_model": json!({"on": self.settings.rug_model, "threshold": self.settings.rug_model_threshold,
                                "loaded": self.rugm.is_some(), "model_day": self.rugm.as_ref().map(|m| m.model_day.clone()),
                                "sha256": self.rugm.as_ref().map(|m| m.sha256.clone()),
                                "launches_indexed": self.rugidx.as_ref().map_or(0, |x| x.launches()),
                                "history_wallets": self.rugidx.as_ref().map_or(0, |x| x.history),
                                "vetoed": self.stats.skipped.get("rug model").copied().unwrap_or(0)}),
            "f1fix_model": f1fix_block,
            "fac_model": json!({"on": self.settings.fac_model, "threshold": self.settings.fac_model_threshold,
                                "loaded": self.facm.is_some(), "model_day": self.facm.as_ref().map(|m| m.model_day.clone()),
                                "trading_day": self.facm.as_ref().map(|m| m.trading_day.clone()),
                                "sha256": self.facm.as_ref().map(|m| m.sha256.clone()),
                                "index": self.facidx.as_ref().map(|x| x.sizes()),
                                "vetoed": self.stats.skipped.get("factory model").copied().unwrap_or(0)}),
            "stack_fp": stack,
            "stats": self.stats,
            "latency_us": {"decision_line_to_signed": {"p50": pct(&self.lat_build, 0.5), "p90": pct(&self.lat_build, 0.9), "p99": pct(&self.lat_build, 0.99), "max": pct(&self.lat_build, 1.0), "n": self.lat_build.len()},
                           "on_decision_to_signed": {"p50": pct(&self.lat_sign, 0.5), "p99": pct(&self.lat_sign, 0.99), "max": pct(&self.lat_sign, 1.0)}},
            "coins_followed": self.coins.len(), "max_slot": self.max_slot, "chain_clock": self.clock,
            "blockhash_known": self.chain.is_some(),
            "log": self.lines.iter().rev().take(60).rev().collect::<Vec<_>>(),
        });
        if let Some(w) = whale_v {
            st["whale"] = w;
            if let Some(m) = self.whale.as_ref() {
                st["whale"]["trusted"] = json!({"min_prior_buys": self.settings.whale_min_prior_buys, "rule_signals": m.hits,
                    "trusted_signals": m.trusted_hits, "history_file": self.paths.whale_events, "history_events": m.hist.events,
                    "history_newest_ets": m.hist.max_ets, "history_write_errors": m.hist.write_errors});
            }
        }
        if self.is_whale() {
            let ix = self.links.as_ref();
            st["whale_link"] = json!({"on": self.settings.whale_link, "file": self.paths.whale_links, "loaded": ix.is_some(),
                "built_at": ix.map(|x| x.built_at), "age_s": ix.map(|x| (now() - x.built_at as f64).round()),
                "data_until": ix.map(|x| x.data_until), "whales": ix.map(|x| x.n_whales), "wallets": ix.map(|x| x.n_wallets),
                "edges": ix.map(|x| x.n_edges), "max_age_min": self.settings.whale_link_max_age_min, "blocked": self.link_block(),
                "signals": self.link_n[0], "link_ok": self.link_n[1], "link_fail": self.link_n[2], "blocked_n": self.link_n[3]});
        }
        st
    }
}

fn add_sigs(p: &mut Position, sigs: &[String]) {
    for s in sigs {
        if !p.sigs.iter().any(|x| &x.0 == s) {
            p.sigs.push((s.clone(), "sell".into()));
        }
    }
}

/// The chain's P&L on a closed position. Complete: every signature resolved, and at least one found when the
/// position was filled (a filled position can't have moved no SOL). Then net_sol / ret come from the chain.
pub fn apply_chain(p: &mut Position, net_lamports: i64, total: u32, found: u32, complete: bool) {
    let net = net_lamports as f64 / 1e9;
    let complete = complete && (found > 0 || p.fill.is_none());
    if p.net_sol_est.is_none() {
        p.net_sol_est = p.net_sol;
    }
    p.chain_net_sol = Some(net);
    p.chain_sigs = Some(total);
    p.chain_sigs_found = Some(found);
    p.chain_complete = Some(complete);
    if complete {
        p.net_sol = Some(net);
        p.ret = (p.size_sol > 0.0).then(|| net / p.size_sol);
    }
}

#[allow(clippy::too_many_arguments)]
fn buy_ixs(s: &Settings, a: &Addresses, vault: &Pubkey, fee: &Pubkey, buyback: &Pubkey, spend: u64, q: &pump::BuyQuote, tip: &Pubkey,
           idempotent: bool) -> Vec<Ix> {
    vec![
        pump::compute_limit(s.cu_limit),
        pump::compute_price(s.cu_price_micro_lamports),
        pump::create_ata(a, idempotent),
        pump::buy_exact_sol_in(a, vault, fee, buyback, spend, q),
        pump::transfer(&a.user, tip, s.buy_tip_lamports),
    ]
}

#[allow(clippy::too_many_arguments)]
/// A sale. `close`: also close the token account (always, unless another leg of the coin still holds tokens in it).
#[allow(clippy::too_many_arguments)]
fn sale_ixs(s: &Settings, a: &Addresses, vault: &Pubkey, fee: &Pubkey, buyback: &Pubkey, tokens: u64, min_sol: u64, tip: &Pubkey,
            close: bool) -> Vec<Ix> {
    let mut v = vec![
        pump::compute_limit(s.cu_limit),
        pump::compute_price(s.cu_price_micro_lamports),
        pump::sell(a, vault, fee, buyback, tokens, min_sol),
    ];
    if close {
        v.push(pump::close_account(a));
    }
    v.push(pump::transfer(&a.user, tip, s.sell_tip_lamports));
    v
}

fn write_file(path: &std::path::Path, text: &str) {
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let _ = std::fs::write(path, format!("{text}\n"));
}

/// The `Custom` code in an error string, if any.
pub fn custom_code(s: &str) -> Option<u64> {
    let i = s.find("\"Custom\":")? + 9;
    let rest = s[i..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// A simulation's outcome: (class, verdict). Verdicts: `pass` (the accounts and their order worked up to the
/// expected point), `info` (a market outcome, not a layout one: slippage, curve complete, a hedge that can't land),
/// `fail` (accounts or ordering wrong: a layout error to fix).
pub fn classify(kind: &str, role: &str, r: &SimResult) -> (String, &'static str) {
    let has = |s: &str| r.logs.iter().any(|l| l.contains(s));
    let Some(e) = &r.err else { return ("ok: would succeed".into(), "pass") };
    if let Some(s) = e.as_str() {
        return match s {
            "AccountNotFound" | "InsufficientFundsForFee" | "InsufficientFundsForRent" if role.starts_with("own") => {
                (format!("unfunded wallet: {s} (expected: the fee payer has no SOL yet)"), "pass")
            }
            _ => (format!("{s}"), if role.starts_with("own") { "info" } else { "info" }),
        };
    }
    let Some(arr) = e.get("InstructionError").and_then(|x| x.as_array()) else { return (e.to_string(), "fail") };
    let i = arr.first().and_then(|x| x.as_u64()).unwrap_or(99);
    let x = arr.get(1).cloned().unwrap_or(Value::Null);
    let custom = x.get("Custom").and_then(|c| c.as_u64());
    let what = custom.map_or_else(|| x.to_string(), |c| format!("Custom {c}"));
    let pump_ix = if kind == "buy" { 3 } else { 2 };
    let tip_ix = 4;
    let funds = has("insufficient lamports") || x.as_str() == Some("InsufficientFunds") || (custom == Some(1) && (i == pump_ix || i == tip_ix));
    if funds && (i == pump_ix || i == tip_ix || i == 2) {
        return (format!("insufficient funds at instruction {i} (expected point: accounts OK)"), "pass");
    }
    if i == pump_ix {
        return match custom {
            Some(6042) => ("6042 BuySlippageBelowMinTokensOut (market moved; layout OK)".into(), "info"),
            Some(6003) => ("6003 TooLittleSolReceived (market moved; layout OK)".into(), "info"),
            Some(6005) => ("6005 BondingCurveComplete (layout OK)".into(), "info"),
            Some(6023) => ("6023 NotEnoughTokensToSell (stand-in holder's balance; layout OK)".into(), "info"),
            Some(2006) if role.contains("hedge") => ("2006 ConstraintSeeds on the hedge (expected: the creator hasn't switched)".into(), "pass"),
            // the creator vault moved to the sharing config after the decision: the hedge (built for exactly this)
            // pays the new vault; its own simulation shows whether its accounts pass. A layout bug would fail both.
            Some(2006) if kind == "buy" && r.logs.iter().any(|l| l.contains("caused by account: creator_vault")) =>
                ("2006 creator_vault moved (creator switched to the sharing config): the hedge covers it".into(), "info"),
            Some(2006) => ("2006 ConstraintSeeds: PDA mismatch".into(), "fail"),
            Some(3012) if role.starts_with("shadow-sell") && has("caused by account: associated_user") =>
                ("3012 the stand-in holder keeps its tokens outside its canonical token account (not our layout)".into(), "info"),
            Some(c) if (2000..4000).contains(&c) => (format!("Anchor account error {c} at the trade (layout)"), "fail"),
            Some(c) => (format!("pump.fun error {c}"), "info"),
            None => (format!("{what} at the trade"), "fail"),
        };
    }
    if kind == "buy" && i == 2 && role.contains("hedge") {
        return (format!("hedge's token account create failed ({what}: exists already, as designed)"), "pass");
    }
    if kind == "sell" && i == 3 {
        return (format!("CloseAccount failed ({what})"), if has("Non-native account can only be closed if its balance is zero") { "info" } else { "fail" });
    }
    (format!("{what} at instruction {i}"), "fail")
}

#[cfg(test)]
mod chain_tests {
    use super::*;

    fn filled() -> Position {
        Position {
            id: "x".into(), size_sol: 0.05, net_sol: Some(-0.0004), ret: Some(-0.008),
            buy: Some(Buy { signature: "B1".into(), signatures: vec!["B1".into(), "B2".into()], ..Default::default() }),
            fill: Some(Fill { signature: Some("B1".into()), ..Default::default() }),
            sale: Some(Sale { signature: Some("S2".into()), ..Default::default() }),
            sigs: vec![("B1".into(), "buy".into()), ("B2".into(), "buy".into()), ("S1".into(), "sell".into()), ("S2".into(), "sell".into())],
            ..Default::default()
        }
    }

    #[test]
    fn every_signature_once() {
        let mut p = filled();
        add_sigs(&mut p, &["J1".to_string(), "S2".to_string()]);
        assert_eq!(Trader::position_sigs(&p), vec!["B1", "B2", "S1", "S2", "J1"]);
    }

    #[test]
    fn chain_replaces_the_estimate_when_complete() {
        let mut p = filled();
        apply_chain(&mut p, -1_050_000, 4, 3, true);
        assert_eq!(p.net_sol_est, Some(-0.0004));
        assert_eq!(p.chain_net_sol, Some(-0.00105));
        assert_eq!(p.net_sol, Some(-0.00105));
        assert!((p.ret.unwrap() - -0.021).abs() < 1e-12);
        assert_eq!((p.chain_sigs, p.chain_sigs_found, p.chain_complete), (Some(4), Some(3), Some(true)));
    }

    #[test]
    fn incomplete_keeps_the_estimate() {
        let mut p = filled();
        apply_chain(&mut p, -50_000_000, 4, 1, false);
        assert_eq!((p.net_sol, p.chain_complete), (Some(-0.0004), Some(false)));
        // a filled position with no transaction found can't be right
        let mut q = filled();
        apply_chain(&mut q, 0, 4, 0, true);
        assert_eq!((q.net_sol, q.chain_complete), (Some(-0.0004), Some(false)));
        // a failed buy that never landed: 0 is the truth
        let mut f = Position { id: "f".into(), size_sol: 0.05, net_sol: Some(-0.0), ..Default::default() };
        apply_chain(&mut f, 0, 2, 0, true);
        assert_eq!((f.net_sol, f.chain_complete), (Some(0.0), Some(true)));
    }
}

#[cfg(test)]
mod stack_tests {
    use super::*;
    use crossbeam_channel::{Receiver, unbounded};

    const MINT: Key = [9u8; 32];

    fn curve() -> Curve {
        Curve { vsr: 40_000_000_000, vtr: 800_000_000_000_000, rsr: 10_000_000_000, rtr: 500_000_000_000_000, fee_bps: 95, creator_fee_bps: 30 }
    }

    fn trader(stack: bool) -> (Trader, Out, Receiver<ToWriter>, Receiver<ToRpc>) {
        let dir = std::env::temp_dir().join(format!("stack-test-{}-{}", std::process::id(), new_id()));
        let p = |n: &str| dir.join(n);
        let paths = Paths { env: p("env"), key: p("key"), pubkey_expected: String::new(), models: String::new(), f1_models: String::new(),
                            socket: String::new(), frames: String::new(), data: dir.clone(), kill: p("KILL"), pause: p("PAUSED"),
                            session: p("SESSION"), reload: p("RELOAD"), state: p("state.json"), positions: p("positions.json"),
                            trades: p("trades.jsonl"), sims: p("sims.jsonl"), decisions: p("decisions.jsonl"), alerts: p("alerts.jsonl"),
                            engine_status: p("engine.json"), control: p("control"), control_log: p("control.jsonl"), whale_links: p("links.bin"), whale_events: p("whale_events.jsonl") };
        let settings = Settings { model: "f1".into(), stack_fp: stack, max_open_positions: 5, ..Default::default() };
        let mut t = Trader::new(settings, Options::default(), SigningKey::from_bytes(&[7u8; 32]), paths, false, [0.0; NM], String::new());
        t.chain = Some(([1u8; 32], 1000));
        t.coins.insert(MINT, Coin { creator: [3u8; 32], creator_now: [3u8; 32], token_program: Some(P.token), c_slot: 100, t0: now() as i64,
                                    name: "TEST".into(), symbol: "T".into(), curve: curve(), slot2: curve(), complete: false,
                                    holders: FxHashMap::default() });
        let (rpc, rr) = unbounded();
        let (w, wr) = unbounded();
        let (j, jr) = unbounded::<JupJob>();
        std::mem::forget(jr);
        (t, Out { rpc, send: None, writer: w, jup: j }, wr, rr)
    }

    fn leg(id: &str, mint: &str, leg: u8, pair: &str, tokens: u64, dry: bool, entry: f64) -> Position {
        Position { id: id.into(), mint: mint.into(), name: Some(format!("leg{leg}")), state: "held".into(), dry, tokens: Some(tokens),
                   entry_price: Some(entry), size_sol: 0.0425, t0: now() as i64, token_program: Some(b58(&P.token)), model: "f1".into(),
                   fill: Some(Fill { cost_sol: 0.0425, tokens, hypothetical: dry, ..Default::default() }),
                   stack: Some(StackLeg { leg, stack: true, pair: Some(pair.into()), ..Default::default() }), ..Default::default() }
    }

    fn other(id: &str, n: u8) -> Position {
        Position { id: id.into(), mint: b58(&[n; 32]), state: "held".into(), dry: true, tokens: Some(1), ..Default::default() }
    }

    fn trades(wr: &Receiver<ToWriter>) -> Vec<Value> {
        wr.try_iter().filter_map(|m| if let ToWriter::Trade(v) = m { Some(v) } else { None }).collect()
    }

    #[test]
    fn two_legs_sell_their_own_tokens_and_the_last_closes_the_account() {
        let (mut t, out, wr, _rr) = trader(true);
        let m = b58(&MINT);
        let e = curve().price();
        t.positions.push(leg("a", &m, 1, "b", 1_000_000_000, true, e));
        t.positions.push(leg("b", &m, 2, "a", 900_000_000, true, e));
        t.send_sale("a", "take profit", 1.3, &out);
        // leg 1 sold only its tokens and kept the shared account (leg 2 still holds tokens in it)
        assert!(t.ata_open.contains(&m));
        assert!(t.positions.iter().any(|p| p.id == "b" && p.open()));
        t.send_sale("b", "take profit", 1.3, &out);
        assert!(t.ata_open.is_empty() && t.positions.is_empty());
        let tr = trades(&wr);
        assert_eq!(tr.len(), 2);
        let q1 = pump::sell_quote(&curve(), 1_000_000_000, 0).sol_out_net as f64 / 1e9;
        let q2 = pump::sell_quote(&curve(), 900_000_000, 0).sol_out_net as f64 / 1e9;
        assert_eq!(tr[0]["id"], "a");
        assert!((tr[0]["sale"]["proceeds_sol"].as_f64().unwrap() - q1).abs() < 1e-12);
        assert!((tr[1]["sale"]["proceeds_sol"].as_f64().unwrap() - q2).abs() < 1e-12);
        // leg 1 has no account close; the last leg carries the one close transaction (rent back)
        let closes = |v: &Value| v["sigs"].as_array().unwrap().iter().filter(|x| x[1] == "close").count();
        assert_eq!((closes(&tr[0]), closes(&tr[1])), (0, 1));
        assert_eq!(tr[0]["stack"]["leg"], 1);
        assert_eq!(tr[1]["stack"]["leg"], 2);
    }

    #[test]
    fn sale_instructions_keep_or_close_the_account() {
        let s = Settings::default();
        let a = Addresses::new(&MINT, &P.token, &[7u8; 32], None);
        let (k, z) = ([1u8; 32], [2u8; 32]);
        let close = sale_ixs(&s, &a, &k, &k, &k, 123_456, 7, &z, true);
        let keep = sale_ixs(&s, &a, &k, &k, &k, 123_456, 7, &z, false);
        assert_eq!(close.len(), 5);
        assert_eq!(keep.len(), 4);
        assert_eq!(close[3].data, vec![9]);
        assert!(keep.iter().all(|x| x.data != vec![9] || x.program != P.token));
        // the sell itself is identical: same token amount
        assert_eq!(close[2].data, keep[2].data);
        assert_eq!(u64::from_le_bytes(keep[2].data[8..16].try_into().unwrap()), 123_456);
    }

    #[test]
    fn single_position_sale_unchanged() {
        // no other leg (fp stack off or no 2nd buy): the sale closes the account as before, no extra transaction
        let (mut t, out, wr, _rr) = trader(false);
        let m = b58(&MINT);
        let mut p = leg("a", &m, 1, "x", 1_000_000_000, true, curve().price());
        p.stack = None;
        t.positions.push(p);
        t.send_sale("a", "time limit", 1.0, &out);
        assert!(t.ata_open.is_empty());
        let tr = trades(&wr);
        assert_eq!(tr.len(), 1);
        assert!(tr[0].get("stack").is_none(), "no stack field when off");
        assert!(tr[0]["sigs"].as_array().unwrap().iter().all(|x| x[1] != "close"));
    }

    #[test]
    fn cap_counts_the_second_leg() {
        let (mut t, _out, _wr, _rr) = trader(true);
        let m = b58(&MINT);
        // leg 1 just bought + 3 other open positions = 4 open: the 2nd leg fits (5th position)
        for i in 0..3 {
            t.positions.push(other(&format!("o{i}"), 20 + i as u8));
        }
        t.positions.push(leg("a", &m, 1, "", 1, true, 1.0));
        assert_eq!(t.why_not(&MINT, &m, 100, false, true), None);
        // the 1st leg's rule is unchanged: the coin is held
        assert_eq!(t.why_not(&MINT, &m, 100, false, false).as_deref(), Some("already held"));
        // 4 others + leg 1 = 5 open: no room for the 2nd leg
        t.positions.push(other("o9", 40));
        assert_eq!(t.why_not(&MINT, &m, 100, false, true).as_deref(), Some("5 positions open (max 5)"));
    }

    #[test]
    fn leg2_exits_with_leg1() {
        let (mut t, _out, _wr, _rr) = trader(true);
        let m = b58(&MINT);
        let e1 = curve().price();
        let e2 = e1 * 1.004; // the 2nd buy filled a little higher (behind the 1st)
        t.positions.push(leg("a", &m, 1, "b", 1, true, e1));
        let mut b = leg("b", &m, 2, "a", 1, true, e2);
        b.stack.as_mut().unwrap().exit_entry = None;
        t.positions.push(b);
        t.link_exit("b");
        assert_eq!(t.positions[1].stack.as_ref().unwrap().exit_entry, Some(e1));
        // the price is exactly +30% over leg 1's entry (< +30% over leg 2's own): both take profit together
        t.coins.get_mut(&MINT).unwrap().curve.vsr = curve().vsr / 10_000 * 13_001;
        let x = t.coins[&MINT].curve.price() / e1;
        assert!(x >= 1.3 && x / 1.004 < 1.3, "x {x}");
        assert_eq!(t.exit_due(&t.positions[0]).map(|z| z.0), Some("take profit".into()));
        assert_eq!(t.exit_due(&t.positions[1]).map(|z| z.0), Some("take profit".into()));
        // leg 1 filling later sets leg 2's reference too
        t.positions[1].stack.as_mut().unwrap().exit_entry = None;
        t.link_exit("a");
        assert_eq!(t.positions[1].stack.as_ref().unwrap().exit_entry, Some(e1));
    }

    #[test]
    fn restart_splits_the_account_between_legs() {
        let m = b58(&MINT);
        for (amount, want_a, want_b) in [(1_900u64, Some(1_000u64), Some(900u64)), (1_500, Some(1_000), Some(500)), (800, Some(800), None)] {
            let (mut t, out, wr, _rr) = trader(true);
            t.positions.push(leg("a", &m, 1, "b", 1_000, false, 1.0));
            t.positions.push(leg("b", &m, 2, "a", 900, false, 1.0));
            t.on_holdings(vec![Holding { mint: m.clone(), amount, account: "acc".into(), program: b58(&P.token) }], &out);
            let held = |id: &str| t.positions.iter().find(|p| p.id == id).and_then(|p| p.tokens);
            assert_eq!((held("a"), held("b")), (want_a, want_b), "amount {amount}");
            let tr = trades(&wr);
            assert_eq!(tr.len(), want_b.is_none() as usize);
        }
        // a single position still gets the whole account
        let (mut t, out, _wr, _rr) = trader(false);
        let mut p = leg("a", &m, 1, "x", 1_000, false, 1.0);
        p.stack = None;
        t.positions.push(p);
        t.on_holdings(vec![Holding { mint: m.clone(), amount: 1_234, account: "acc".into(), program: b58(&P.token) }], &out);
        assert_eq!(t.positions[0].tokens, Some(1_234));
    }

    #[test]
    fn recount_takes_only_this_legs_share() {
        let (mut t, _out, _wr, _rr) = trader(true);
        let m = b58(&MINT);
        t.positions.push(leg("a", &m, 1, "b", 1_000, false, 1.0));
        t.positions.push(leg("b", &m, 2, "a", 900, false, 1.0));
        assert_eq!(t.own_share("a", 1_900), 1_000);
        assert_eq!(t.own_share("b", 1_850), 850);
        assert_eq!(t.own_share("b", 700), 0);
        t.positions.retain(|p| p.id == "b");
        assert_eq!(t.own_share("b", 1_234), 1_234);
    }
}

#[cfg(test)]
mod fp_alone_tests {
    //! LIVE_MODEL=fp traded alone (aiden-live-fp): the paper fp rule (score >= meta q98 cut, the paper's weather pause),
    //! flat SIZE_SOL, one buy per coin, no 2nd buy.
    use super::*;
    use crossbeam_channel::{Receiver, unbounded};

    const MINT: Key = [9u8; 32];

    fn fpi() -> usize {
        crate::engine::MODEL_NAMES.iter().position(|m| *m == "fp").unwrap()
    }

    fn curve() -> Curve {
        Curve { vsr: 40_000_000_000, vtr: 800_000_000_000_000, rsr: 10_000_000_000, rtr: 500_000_000_000_000, fee_bps: 95, creator_fee_bps: 30 }
    }

    /// the .env.fp trading settings
    pub(super) fn fp_settings() -> Settings {
        Settings { model: "fp".into(), rule: "q98".into(), size_sol: 0.05, weather_pause: true, rug_memory_min: 0, max_open_positions: 5,
                   max_session_loss_sol: 1.0, ..Default::default() }
    }

    fn trader(settings: Settings) -> (Trader, Out, Receiver<ToWriter>, Receiver<ToRpc>) {
        let dir = std::env::temp_dir().join(format!("fp-alone-test-{}-{}", std::process::id(), new_id()));
        let p = |n: &str| dir.join(n);
        let paths = Paths { env: p("env"), key: p("key"), pubkey_expected: String::new(), models: String::new(), f1_models: String::new(),
                            socket: String::new(), frames: String::new(), data: dir.clone(), kill: p("KILL"), pause: p("PAUSED"),
                            session: p("SESSION"), reload: p("RELOAD"), state: p("state.json"), positions: p("positions.json"),
                            trades: p("trades.jsonl"), sims: p("sims.jsonl"), decisions: p("decisions.jsonl"), alerts: p("alerts.jsonl"),
                            engine_status: p("engine.json"), control: p("control"), control_log: p("control.jsonl"), whale_links: p("links.bin"), whale_events: p("whale_events.jsonl") };
        let opts = Options { probes: false, ..Default::default() };
        let mut t = Trader::new(settings, opts, SigningKey::from_bytes(&[7u8; 32]), paths, false, [0.0; NM], String::new());
        t.chain = Some(([1u8; 32], 1000));
        let (rpc, rr) = unbounded();
        let (w, wr) = unbounded();
        let (j, jr) = unbounded::<JupJob>();
        std::mem::forget(jr);
        (t, Out { rpc, send: None, writer: w, jup: j }, wr, rr)
    }

    fn add_coin(t: &mut Trader, mint: Key) {
        t.coins.insert(mint, Coin { creator: [3u8; 32], creator_now: [3u8; 32], token_program: Some(P.token), c_slot: 100, t0: now() as i64,
                                    name: "TEST".into(), symbol: "T".into(), curve: curve(), slot2: curve(), complete: false,
                                    holders: FxHashMap::default() });
    }

    /// an engine decision as the paper engine makes it: buy_raw = score >= cut, buy = buy_raw && !paused
    fn dec(mint: Key, score: f64, cut: f64, wx: (f64, u32, bool)) -> DecisionRec {
        let i = fpi();
        let (mut sc, mut c, mut b, mut br) = ([f64::NAN; NM], [f64::NAN; NM], [false; NM], [false; NM]);
        sc[i] = score;
        c[i] = cut;
        br[i] = score >= cut;
        b[i] = br[i] && !wx.2;
        DecisionRec { mint, t0: now() as i64, c_slot: 100, trig_slot: 101, create_recv_us: 0, trig_recv_us: 0, now_us: 0, proc_us: 0.0,
                      immediate: false, feats: [0.0; crate::engine::NF], scores: sc, cut: c, buy: b, buy_raw: br, wx, model_day: "2026-12-02".into() }
    }

    fn decisions(wr: &Receiver<ToWriter>) -> Vec<Value> {
        wr.try_iter().filter_map(|m| if let ToWriter::Decision(v) = m { Some(v) } else { None }).collect()
    }

    #[test]
    fn buys_iff_the_paper_fp_flag_flat_size_one_leg() {
        let cut = 0.022641156860102103;
        // (score, weather) -> the paper's buy flag decides; theta 0.054 is the engine's (wx.2 = crash30 >= theta)
        let cases = [(0.0300, (0.030, 400, false)), (cut, (0.030, 400, false)), (cut - 1e-12, (0.030, 400, false)),
                     (0.0900, (0.054, 400, true)), (0.0900, (0.0539, 400, false)), (0.0900, (f64::NAN, 12, false)),
                     (-0.0300, (0.010, 400, false)), (f64::NAN, (0.010, 400, false))];
        for (score, wx) in cases {
            let (mut t, out, wr, _rr) = trader(fp_settings());
            add_coin(&mut t, MINT);
            let d = dec(MINT, score, cut, wx);
            t.on_decision(&d, Instant::now(), &out);
            let i = fpi();
            let bought: Vec<&Position> = t.positions.iter().filter(|p| !p.probe).collect();
            assert_eq!(bought.len(), d.buy[i] as usize, "score {score} wx {wx:?}");
            for p in &bought {
                assert_eq!(p.size_sol, 0.05, "flat 0.05 whatever the margin");
                assert!(p.stack.is_none(), "no 2nd buy / stack leg");
            }
            let ds = decisions(&wr);
            if d.buy_raw[i] || d.buy[i] {
                let v = &ds[0];
                assert_eq!(v["want"].as_bool(), Some(d.buy[i]));
                assert_eq!(v["paused"].as_bool(), Some(wx.2));
                assert_eq!(v["paper_buy"].as_bool(), Some(d.buy[i]));
                assert_eq!(v["paper_buy_raw"].as_bool(), Some(d.buy_raw[i]));
                assert_eq!(v["model"], "fp");
                assert!(v.get("f1_fast").is_none() && v.get("stack_fp").is_none());
            }
        }
    }

    #[test]
    fn one_buy_per_coin_and_max_five_open() {
        let (mut t, out, _wr, _rr) = trader(fp_settings());
        for k in 0..7u8 {
            let m = [k + 20; 32];
            add_coin(&mut t, m);
            t.on_decision(&dec(m, 0.05, 0.02, (0.01, 300, false)), Instant::now(), &out);
            // the same coin decided again (never happens in the engine, but the gate must hold)
            t.on_decision(&dec(m, 0.05, 0.02, (0.01, 300, false)), Instant::now(), &out);
        }
        let open = t.positions.iter().filter(|p| p.open() && !p.probe).count();
        assert_eq!(open, 5, "max 5 open, one position per coin");
        assert!(t.stats.skipped.contains_key("5 positions open (max 5)"));
        assert!(t.positions.iter().all(|p| p.size_sol == 0.05));
    }

    #[derive(serde::Deserialize)]
    struct Row {
        score: f64,
        cut: f64,
        crash30: Option<f64>,
        n: u32,
        paused: bool,
        buy: bool,
        buy_raw: bool,
    }

    #[test]
    fn rule_matches_aiden_paper_fp_flags_on_3_dec() {
        // aiden-paper's own fp flags on 3 Dec 2026 (every buy_raw row, the 150 rows with crash30 closest to theta 0.054,
        // 100 others): research/live/fplive/make_fixture.py
        let text = include_str!("testdata/fp_paper_1203.jsonl");
        let rows: Vec<Row> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert!(rows.len() > 300 && rows.iter().filter(|r| r.buy_raw).count() == 145 && rows.iter().any(|r| r.paused && r.buy_raw));
        let s = fp_settings();
        // the paper's pause recomputed from crash30 alone with the meta.json theta (WEATHER_THETA=0.054 = same value)
        let s_theta = Settings { weather_theta: "0.054".into(), ..fp_settings() };
        let mut n_edge = 0;
        for r in &rows {
            let wx = (r.crash30.unwrap_or(f64::NAN), r.n, r.paused);
            let (raw, paused) = s.rule_pick(r.score, r.cut, wx);
            assert_eq!((raw, paused, raw && !paused), (r.buy_raw, r.paused, r.buy), "row {:?}", (r.score, r.cut, r.crash30));
            let (_, p2) = s_theta.rule_pick(r.score, r.cut, (wx.0, wx.1, false));
            assert_eq!(p2, r.paused, "crash30 {:?} >= 0.054 must be the paper's pause", r.crash30);
            n_edge += (r.crash30 == Some(0.054)) as u32;
            assert_eq!(s.size_for(r.score, r.cut), 0.05);
        }
        assert!(n_edge > 0, "the fixture holds crash30 == theta exactly (paused: >=)");
    }
}

#[cfg(test)]
mod whale_link_tests {
    //! LIVE_MODEL=whale + WHALE_LINK=1 (c2): the rule's signal buys only with a usable link file and a participant in a
    //! triggering whale's cluster; missing / stale file = no buys + one alert; a reloaded file replaces the clusters.
    use super::*;
    use crate::links::{LinkFile, LinkIndex, NEVER};
    use crossbeam_channel::{Receiver, unbounded};

    const CR1: Key = [31u8; 32];
    const WH: Key = [41u8; 32];
    const BUN: Key = [51u8; 32];

    fn curve() -> Curve {
        Curve { vsr: 40_000_000_000, vtr: 800_000_000_000_000, rsr: 10_000_000_000, rtr: 500_000_000_000_000, fee_bps: 95, creator_fee_bps: 30 }
    }

    fn trader(link: bool) -> (Trader, Out, Receiver<ToWriter>, Receiver<ToRpc>) {
        let dir = std::env::temp_dir().join(format!("whale-link-test-{}-{}", std::process::id(), new_id()));
        let p = |n: &str| dir.join(n);
        let paths = Paths { env: p("env"), key: p("key"), pubkey_expected: String::new(), models: String::new(), f1_models: String::new(),
                            socket: String::new(), frames: String::new(), data: dir.clone(), kill: p("KILL"), pause: p("PAUSED"),
                            session: p("SESSION"), reload: p("RELOAD"), state: p("state.json"), positions: p("positions.json"),
                            trades: p("trades.jsonl"), sims: p("sims.jsonl"), decisions: p("decisions.jsonl"), alerts: p("alerts.jsonl"),
                            engine_status: p("engine.json"), control: p("control"), control_log: p("control.jsonl"), whale_links: p("links.bin"), whale_events: p("whale_events.jsonl") };
        let settings = Settings { model: "whale".into(), rule: "q98".into(), size_sol: 0.03, weather_pause: false, rug_memory_min: 0,
                                  max_open_positions: 5, max_session_loss_sol: 1000.0, whale_link: link, ..Default::default() };
        let opts = Options { probes: false, ..Default::default() };
        let mut t = Trader::new(settings, opts, SigningKey::from_bytes(&[7u8; 32]), paths, false, [0.0; NM], String::new());
        t.chain = Some(([1u8; 32], 1000));
        t.whale = Some(crate::whale::WhaleMem::new(crate::whale::Rule::default()));
        let (rpc, rr) = unbounded();
        let (w, wr) = unbounded();
        let (j, jr) = unbounded::<JupJob>();
        std::mem::forget(jr);
        (t, Out { rpc, send: None, writer: w, jup: j }, wr, rr)
    }

    fn mint(n: u8) -> Key {
        [n; 32]
    }

    /// launch n created at t0 (slot 100 n) by `creator` with slot 0-1 buyers `early`, dev buy 1.2345 SOL; decided
    fn launch(t: &mut Trader, out: &Out, n: u8, t0: i64, creator: Key, early: &[Key]) {
        let m = mint(n);
        t.coins.insert(m, Coin { creator, creator_now: creator, token_program: Some(P.token), c_slot: 100 * n as u64, t0, name: format!("C{n}"),
                                 symbol: "C".into(), curve: curve(), slot2: curve(), complete: false, holders: FxHashMap::default() });
        let w = t.whale.as_mut().unwrap();
        w.on_create_at(&m, &creator, t0, 100 * n as u64);
        for u in early {
            w.on_early_trade(&m, 100 * n as u64 + 1, true, u);
        }
        let mut feats = [0.0; crate::engine::NF];
        feats[*DEV_I] = 1.2345;
        let d = DecisionRec { mint: m, t0, c_slot: 100 * n as u64, trig_slot: 100 * n as u64 + 2, create_recv_us: 0, trig_recv_us: 0, now_us: 0,
                              proc_us: 0.0, immediate: false, feats, scores: [f64::NAN; NM], cut: [f64::NAN; NM], buy: [false; NM],
                              buy_raw: [false; NM], wx: (f64::NAN, 0, false), model_day: String::new() };
        t.on_decision(&d, Instant::now(), out);
    }

    /// launch 1 at now-100 gets whale WH at now-90; launch 2 (same dev) at now-10 is the rule's signal
    fn scenario(t: &mut Trader, out: &Out, early2: &[Key]) {
        let now = now() as i64;
        launch(t, out, 1, now - 100, CR1, &[]);
        t.whale.as_mut().unwrap().on_trade(&mint(1), 200, now - 90, true, 20_000_000_000, &WH);
        launch(t, out, 2, now - 10, CR1, early2);
    }

    /// clusters: WH known at now-90; BUN linked to WH (tx 1 day ago); built `age` seconds ago
    fn file(age: i64) -> LinkFile {
        let now = now() as i64;
        LinkFile { built_at: now - age, data_until: now - age, whales: vec![(WH, now - 90)], edges: vec![(BUN, 0, now - 86400, NEVER)] }
    }

    fn decisions(wr: &Receiver<ToWriter>) -> Vec<Value> {
        wr.try_iter().filter_map(|m| if let ToWriter::Decision(v) = m { Some(v) } else { None }).collect()
    }

    fn alerts(wr: &Receiver<ToWriter>) -> usize {
        wr.try_iter().filter(|m| matches!(m, ToWriter::Alert(_))).count()
    }

    fn buys(t: &Trader) -> usize {
        t.positions.iter().filter(|p| !p.probe).count()
    }

    #[test]
    fn trusted_whale_k3_blocks_new_whales_and_logs_counts() {
        // WH has 1 whale buy (the trigger): K=3 -> no buy, logged trusted false / count 1; K=1 -> buys (trusted true)
        let (mut t, out, wr, _rr) = trader(false);
        t.settings.whale_min_prior_buys = 3;
        t.whale.as_mut().unwrap().rule.min_prior_buys = 3;
        scenario(&mut t, &out, &[]);
        assert_eq!(buys(&t), 0);
        let d = decisions(&wr);
        let w = &d.last().unwrap()["whale"];
        assert_eq!((w["trusted"].as_bool(), w["trust"]["count"].as_u64(), w["trust"]["k"].as_u64()), (Some(false), Some(1), Some(3)));
        assert_eq!(w["w_user"], b58(&WH), "the rule's trigger is still logged");
        assert_eq!(d.last().unwrap()["want"].as_bool(), Some(false));
        // two earlier whale buys of WH on other launches (0-key: any launch counts) -> trusted, buys
        let (mut t, out, wr, _rr) = trader(false);
        t.settings.whale_min_prior_buys = 3;
        t.whale.as_mut().unwrap().rule.min_prior_buys = 3;
        let now = now() as i64;
        for (n, t0) in [(7u8, now - 400), (8, now - 300)] {
            let w = t.whale.as_mut().unwrap();
            w.on_create_at(&mint(n), &CR1, t0, 100 * n as u64);
            w.decide_full(&mint(n), t0, 100 * n as u64 + 2, 0.0);
            w.on_trade_any(&mint(n), 100 * n as u64 + 5, t0 + 5, true, 20_000_000_000, &WH);
        }
        scenario(&mut t, &out, &[]);
        assert_eq!(buys(&t), 1);
        let d = decisions(&wr);
        let w = &d.last().unwrap()["whale"];
        assert_eq!((w["trusted"].as_bool(), w["trust"]["count"].as_u64()), (Some(true), Some(3)));
        // K=1 (default): the plain rule buys with a count of 1
        let (mut t, out, wr, _rr) = trader(false);
        scenario(&mut t, &out, &[]);
        assert_eq!(buys(&t), 1);
        let d = decisions(&wr);
        let w = &d.last().unwrap()["whale"];
        assert_eq!((w["trusted"].as_bool(), w["trust"]["count"].as_u64(), w["trust"]["k"].as_u64()), (Some(true), Some(1), Some(1)));
    }

    #[test]
    fn off_is_the_plain_rule() {
        let (mut t, out, wr, _rr) = trader(false);
        scenario(&mut t, &out, &[]);
        assert_eq!(buys(&t), 1, "WHALE_LINK=0: the rule's signal buys, no link file needed");
        let d = decisions(&wr);
        assert_eq!(d.len(), 1);
        assert!(d[0]["whale"].get("link").is_none() && d[0]["whale"].get("c2").is_none());
        assert!(t.link_block().is_none());
    }

    #[test]
    fn link_ok_buys_link_fail_does_not() {
        let (mut t, out, wr, _rr) = trader(true);
        t.set_links(LinkIndex::new(&file(30)));
        scenario(&mut t, &out, &[BUN]);
        assert_eq!(buys(&t), 1, "slot 0-1 buyer BUN is in WH's cluster");
        let d = decisions(&wr);
        let w = &d.last().unwrap()["whale"];
        assert_eq!((w["c2"].as_bool(), w["link"]["ok"].as_bool()), (Some(true), Some(true)));
        assert_eq!(w["link"]["wallet"], b58(&BUN));
        assert_eq!(w["link"]["trig_whale"], b58(&WH));
        assert!(w["link"]["check_us"].as_f64().unwrap() >= 0.0 && w["link"]["file_age_s"].as_f64().unwrap() >= 29.0);
        // the same signal without a linked participant: no buy, logged as rule signal + c2 false
        let (mut t, out, wr, _rr) = trader(true);
        t.set_links(LinkIndex::new(&file(30)));
        scenario(&mut t, &out, &[[77u8; 32]]);
        assert_eq!(buys(&t), 0);
        let d = decisions(&wr);
        let v = d.last().unwrap();
        assert_eq!((v["want"].as_bool(), v["whale"]["rule_signal"].as_bool(), v["whale"]["c2"].as_bool()), (Some(false), Some(true), Some(false)));
        assert_eq!(v["whale"]["link"]["ok"].as_bool(), Some(false));
        assert_eq!(v["whale"]["w_user"], b58(&WH), "the rule's trigger is still logged");
        assert_eq!(t.link_n, [1, 0, 1, 0]);
    }

    #[test]
    fn missing_or_stale_file_blocks_buys_and_alerts_once() {
        // no file loaded
        let (mut t, out, wr, _rr) = trader(true);
        assert!(t.link_block().unwrap().contains("no cluster file"));
        t.link_watch(&out);
        t.link_watch(&out);
        assert_eq!(alerts(&wr), 1, "one alert per episode");
        scenario(&mut t, &out, &[BUN]);
        assert_eq!(buys(&t), 0);
        let d = decisions(&wr);
        let v = d.last().unwrap();
        assert_eq!(v["action"], "skipped");
        assert!(v["why"].as_str().unwrap().starts_with("whale link: no cluster file"));
        assert_eq!(t.link_n[3], 1);
        // a stale file (built 91 min ago, max 90): blocked; 89 min: usable
        let (mut t, out, wr, _rr) = trader(true);
        t.set_links(LinkIndex::new(&file(91 * 60)));
        assert!(t.link_block().unwrap().contains("stale"));
        scenario(&mut t, &out, &[BUN]);
        assert_eq!(buys(&t), 0);
        assert!(decisions(&wr).last().unwrap()["why"].as_str().unwrap().contains("stale"));
        t.link_watch(&out);
        assert_eq!(alerts(&wr), 1);
        // a fresh file arrives: usable again, the alert re-arms
        t.set_links(LinkIndex::new(&file(89 * 60)));
        assert!(t.link_block().is_none());
        assert!(!t.link_alerted);
    }

    #[test]
    fn reloaded_file_replaces_the_clusters() {
        let dir = std::env::temp_dir().join(format!("whale-link-reload-{}-{}", std::process::id(), new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("links.bin");
        // v1: BUN not linked to anyone
        let mut v1 = file(10);
        v1.edges.clear();
        std::fs::write(&f, v1.to_bytes()).unwrap();
        let (mut t, out, _wr, _rr) = trader(true);
        t.set_links(LinkIndex::new(&crate::links::load(&f).unwrap()));
        scenario(&mut t, &out, &[BUN]);
        assert_eq!(buys(&t), 0);
        // v2 (atomic replace, as the sidecar): BUN linked -> the next signal buys
        std::fs::write(dir.join("links.bin.tmp"), file(5).to_bytes()).unwrap();
        std::fs::rename(dir.join("links.bin.tmp"), &f).unwrap();
        t.set_links(LinkIndex::new(&crate::links::load(&f).unwrap()));
        assert_eq!(t.links.as_ref().unwrap().n_edges, 1);
        launch(&mut t, &out, 3, now() as i64 - 5, CR1, &[BUN]);
        assert_eq!(buys(&t), 1);
        // a corrupt file is refused (the watcher keeps the current index)
        std::fs::write(&f, b"WLNK0001 garbage").unwrap();
        assert!(crate::links::load(&f).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
