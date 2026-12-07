//! aiden-live's configuration: ALL of it from one file, /root/aiden-bot/.env (KEY=VALUE lines, `#` comments).
//! The file must be owned by root and mode 600, or aiden-live refuses to start. Every key has a default (the
//! backtested rules): see .env.example. Unknown keys are refused (a typo must not silently fall back to a default).
//! The process environment is NOT read: only the file counts (pm2 sets nothing). The paper bot never reads it.
//!
//! Secrets: HELIUS_API_KEY is never printed (only "set" / "unset"); the wallet's secret key is never in .env, only
//! in the mode-600 key file named by WALLET_KEY_FILE.
//!
//! Sending is armed only by LIVE_SEND=1 AND a valid session file AND no KILL file AND a funded wallet (and the Helius
//! key): see `Trader::armed`. The default, and what ships, is the dry run.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

pub const PUBLIC_RPC: &str = "https://api.mainnet-beta.solana.com";
pub const HELIUS_RPC: &str = "https://mainnet.helius-rpc.com/?api-key=";
pub const SENDER_URL: &str = "https://sender.helius-rpc.com/fast";
pub const ENV_FILE: &str = "/root/aiden-bot/.env";

/// The trading settings: everything that changes what is bought, how, and at what price. The session file must carry
/// their fingerprint (a settings change ends the session).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub model: String,
    pub rule: String,
    pub size_sol: f64,
    pub take_profit: f64,
    pub stop_loss: f64,
    pub time_limit_s: f64,
    pub buy_slippage_bps: u64,
    pub sell_slippage_bps: u64,
    pub retry_sell_slippage_bps: u64,
    pub stop_loss_any_price: bool,
    pub cu_limit: u32,
    pub cu_price_micro_lamports: u64,
    pub buy_tip_lamports: u64,
    pub sell_tip_lamports: u64,
    pub hedge: bool,
    pub max_open_positions: u32,
    pub min_balance_after_sol: f64,
    pub max_session_loss_sol: f64,
    pub late_slots: u64,
    pub session_hours: f64,
    pub resend_s: f64,
    pub sell_give_up: u32,
    pub recount_give_up: u32,
    pub vault_switch_give_up: u32,
    /// the weather pause (as backtested: on). Off = a deviation from the backtested rules.
    pub weather_pause: bool,
    /// empty: models/meta.json weather_theta (hot-reloaded with the models); else this threshold
    pub weather_theta: String,
    /// rug memory (backtest option C10, research/rugmem): skip a buy when another launch with the same folded name or
    /// symbol visibly rugged (< -40% under the exit rule) in the last N minutes before the decision; 0 = off
    pub rug_memory_min: u64,
    /// bet size by F1 score (research: scratch/size_by_score.py): `flat` = SIZE_SOL for every buy; `tiers` = SIZE_SOL x
    /// SIZE_TIER_MULT[group], group = how many SIZE_TIER_EDGES the margin (score - cutoff) is above (numpy searchsorted
    /// 'left', as the backtest). Not serialized while at their defaults, so the fingerprint of a flat .env is unchanged.
    #[serde(skip_serializing_if = "is_flat")]
    pub size_mode: String,
    #[serde(skip_serializing_if = "is_default_edges")]
    pub size_tier_edges: String,
    #[serde(skip_serializing_if = "is_default_mult")]
    pub size_tier_mult: String,
    /// the rug-factory model veto (research/rugmodel 'full', learner/rug_daily.py): skip an F1 pick when P(rug) >=
    /// RUG_MODEL_THRESHOLD. Needs LIVE_MODEL=f1. Not serialized at its defaults (off, 0.3): the fingerprint is unchanged.
    #[serde(skip_serializing_if = "is_false")]
    pub rug_model: bool,
    #[serde(skip_serializing_if = "is_default_rug_thr")]
    pub rug_model_threshold: f64,
    /// the factory detector veto (research/factory det.py busy_full, learner/fac_daily.py): skip an F1 pick when
    /// P(factory rug) >= FAC_MODEL_THRESHOLD. Needs LIVE_MODEL=f1; independent of RUG_MODEL. Not serialized at its
    /// defaults (off, 0.3): the fingerprint is unchanged.
    #[serde(skip_serializing_if = "is_false")]
    pub fac_model: bool,
    #[serde(skip_serializing_if = "is_default_rug_thr")]
    pub fac_model_threshold: f64,
    /// the fp stack (research/stackfp rule R2aF, approved by Aiden): when F1 buys a coin (after the vetoes) and fp also
    /// picks it (the engine's fp score >= fp's own cutoff, q98 of yesterday), a 2nd buy of STACK_FP_SIZE_SOL (flat) on
    /// the same coin right after the 1st: its own position (own tokens, sale, P&L), its own place under
    /// MAX_OPEN_POSITIONS. Needs LIVE_MODEL=f1. Not serialized at its defaults (off, 0.0425): the fingerprint is unchanged.
    #[serde(skip_serializing_if = "is_false")]
    pub stack_fp: bool,
    #[serde(skip_serializing_if = "is_default_stack_size")]
    pub stack_fp_size_sol: f64,
    /// the F1FIX model ('V1F', research/f1fix, learner/f1fix_daily.py): F1 + 18 bait inputs + the factory detector's 31
    /// history inputs decides the buy (its own score and q98 / q99 cutoff) instead of F1. Needs LIVE_MODEL=f1; tiers,
    /// vetoes, the fp stack, exits and the cap are unchanged. Off: its score is only logged on F1 picks. Not serialized
    /// while off: the fingerprint is unchanged.
    #[serde(skip_serializing_if = "is_false")]
    pub f1fix_model: bool,
    /// F1FIX_FIXED_CUT (approved by Aiden): > 0 = a FIXED buy line for the F1FIX score instead of f1fix.json's dynamic
    /// q98 cutoff: buy iff score >= this value, and the tier margin is score - this value (same edges / mults). Applies
    /// only with LIVE_RULE=q98 (the q99 rule keeps f1fix.json's cutoff_q99); decides only with F1FIX_MODEL=1 (with 0 it
    /// is just the line of the logged shadow pick). 0 (default) = the dynamic q98 cutoff, not serialized: the
    /// fingerprint of an .env without the key (or with 0) is unchanged.
    #[serde(skip_serializing_if = "is_zero")]
    pub f1fix_fixed_cut: f64,
    /// LIVE_MODEL=whale (research/whale 'dev N1 M60', aiden-live-whale; see whale.rs): a WHALE is a buy >= WHALE_MIN_SOL
    /// by a non-creator wallet after a launch's decision slot, <= WHALE_WINDOW_S after its create; buy a launch when >=
    /// WHALE_MIN_COPIES earlier launches with the same creator buy (dev_sol rounded to 4 decimals) were created in the last
    /// WHALE_MEMORY_MIN minutes and one of them had a whale by this launch's create time. Defaults = the backtest
    /// (15 / 180 / 60 / 1); not serialized at their defaults (other bots' fingerprints unchanged).
    #[serde(skip_serializing_if = "is_whale_sol")]
    pub whale_min_sol: f64,
    #[serde(skip_serializing_if = "is_whale_window")]
    pub whale_window_s: u64,
    #[serde(skip_serializing_if = "is_whale_memory")]
    pub whale_memory_min: u64,
    #[serde(skip_serializing_if = "is_whale_copies")]
    pub whale_min_copies: u64,
    /// LIVE_MODEL=whale + WHALE_LINK=1 (research/walletlink/pit 'c2'): buy a whale-rule signal only if the launch's
    /// creator or a slot 0-1 buyer is in the wallet cluster of a triggering whale (links.rs; clusters from the sidecar
    /// tools/whale_links.py, WHALE_LINK_FILE, hot-reloaded). A missing / unreadable link file or one built more than
    /// WHALE_LINK_MAX_AGE_MIN ago = no buys (safety default) + alert. 0 (default) = the plain rule; neither key is
    /// serialized at its default (fingerprints unchanged).
    #[serde(skip_serializing_if = "is_false")]
    pub whale_link: bool,
    #[serde(skip_serializing_if = "is_link_age")]
    pub whale_link_max_age_min: u64,
    /// LIVE_MODEL=whale, trusted whale (research/whaleexit/trusted.py): buy a rule signal only if a triggering whale wallet
    /// has >= WHALE_MIN_PRIOR_BUYS whale buys (any launch, event time <= the new launch's create, its trigger buy
    /// included) in the persistent history (WHALE_EVENTS_FILE). 1 (default) = the plain rule, not serialized (fingerprint
    /// unchanged).
    #[serde(skip_serializing_if = "is_one_u64")]
    pub whale_min_prior_buys: u64,
}

fn is_one_u64(x: &u64) -> bool {
    *x == 1
}

fn is_link_age(x: &u64) -> bool {
    *x == 90
}

fn is_whale_sol(x: &f64) -> bool {
    *x == 15.0
}
fn is_whale_window(x: &u64) -> bool {
    *x == 180
}
fn is_whale_memory(x: &u64) -> bool {
    *x == 60
}
fn is_whale_copies(x: &u64) -> bool {
    *x == 1
}

fn is_false(b: &bool) -> bool {
    !*b
}
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}
fn is_default_rug_thr(x: &f64) -> bool {
    *x == 0.3
}
pub const DEFAULT_STACK_SIZE: f64 = 0.0425;
fn is_default_stack_size(x: &f64) -> bool {
    *x == DEFAULT_STACK_SIZE
}

pub const DEFAULT_TIER_EDGES: &str = "0.0065,0.0155,0.0292,0.0549";
pub const DEFAULT_TIER_MULT: &str = "0.5,1,1,1,2";
fn is_flat(s: &str) -> bool {
    s == "flat"
}
fn is_default_edges(s: &str) -> bool {
    s == DEFAULT_TIER_EDGES
}
fn is_default_mult(s: &str) -> bool {
    s == DEFAULT_TIER_MULT
}
fn floats(s: &str) -> Option<Vec<f64>> {
    s.split(',').map(|x| x.trim().parse::<f64>().ok().filter(|v| v.is_finite())).collect()
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            model: "fp".into(),
            rule: "q99".into(),
            size_sol: 0.1,
            take_profit: 1.3,
            stop_loss: 0.8,
            time_limit_s: 120.0,
            buy_slippage_bps: 1500,
            sell_slippage_bps: 1500,
            retry_sell_slippage_bps: 2000,
            stop_loss_any_price: true,
            cu_limit: 130_000,
            cu_price_micro_lamports: 100_000,
            buy_tip_lamports: 200_000,
            sell_tip_lamports: 200_000,
            hedge: true,
            max_open_positions: 5,
            min_balance_after_sol: 0.1,
            max_session_loss_sol: 1.5,
            late_slots: 4,
            session_hours: 0.0,
            resend_s: 8.0,
            sell_give_up: 30,
            recount_give_up: 3,
            vault_switch_give_up: 3,
            weather_pause: true,
            weather_theta: String::new(),
            rug_memory_min: 10,
            size_mode: "flat".into(),
            size_tier_edges: DEFAULT_TIER_EDGES.into(),
            size_tier_mult: DEFAULT_TIER_MULT.into(),
            rug_model: false,
            rug_model_threshold: 0.3,
            fac_model: false,
            fac_model_threshold: 0.3,
            stack_fp: false,
            stack_fp_size_sol: DEFAULT_STACK_SIZE,
            f1fix_model: false,
            f1fix_fixed_cut: 0.0,
            whale_min_sol: 15.0,
            whale_window_s: 180,
            whale_memory_min: 60,
            whale_min_copies: 1,
            whale_link: false,
            whale_link_max_age_min: 90,
            whale_min_prior_buys: 1,
        }
    }
}

impl Settings {
    /// The whale rule's parameters (LIVE_MODEL=whale).
    pub fn whale_rule(&self) -> crate::whale::Rule {
        crate::whale::Rule { min_sol: self.whale_min_sol, window_s: self.whale_window_s as i64, memory_s: self.whale_memory_min as i64 * 60,
                             min_copies: self.whale_min_copies as usize, min_prior_buys: self.whale_min_prior_buys as u32 }
    }

    /// WEATHER_THETA if set, else None (the models' meta.json theta).
    pub fn theta_override(&self) -> Option<f64> {
        self.weather_theta.trim().parse().ok()
    }

    pub fn fingerprint(&self) -> String {
        let s = serde_json::to_string(self).unwrap_or_default();
        let h: [u8; 32] = Sha256::digest(s.as_bytes()).into();
        h[..8].iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The engine model whose decision record this trades on: the model itself, or fp for LIVE_MODEL=f1 (F1 is
    /// scored by aiden-live on fp's 81 engine inputs + the 16 fast inputs; see f1.rs).
    pub fn model_index(&self) -> Option<usize> {
        // f1 and whale trade on the engine's decision records (fp's index: its scores are logged / shown only)
        let m = if self.model == "f1" || self.model == "whale" { "fp" } else { self.model.as_str() };
        crate::engine::MODEL_NAMES.iter().position(|x| *x == m)
    }

    /// F1FIX_FIXED_CUT in force? (> 0 and LIVE_RULE=q98; the q99 rule keeps the model's cutoff_q99)
    pub fn f1fix_fixed(&self) -> bool {
        self.f1fix_fixed_cut > 0.0 && self.rule == "q98"
    }

    /// The F1FIX buy line: (line, fixed). `model_cut` = the model's cutoff of LIVE_RULE (f1fix.json q98 / q99). The same
    /// line is the pick bar (score >= line) and the tier margin's base (score - line).
    pub fn f1fix_line(&self, model_cut: f64) -> (f64, bool) {
        if self.f1fix_fixed() { (self.f1fix_fixed_cut, true) } else { (model_cut, false) }
    }

    /// One line for logs / status: the F1FIX buy line.
    pub fn f1fix_line_text(&self, model_q98: Option<f64>) -> String {
        let q = model_q98.map_or("n/a".to_string(), |c| format!("{c:.4}"));
        if self.f1fix_fixed() {
            format!("fixed {} (model q98 {q})", self.f1fix_fixed_cut)
        } else if self.f1fix_fixed_cut > 0.0 {
            format!("{} (F1FIX_FIXED_CUT={} ignored: LIVE_RULE={})", if self.rule == "q99" { "dynamic q99" } else { "dynamic" }, self.f1fix_fixed_cut, self.rule)
        } else {
            format!("dynamic q98 {q}")
        }
    }

    /// The buy rule on one engine decision of the traded model's score: (raw, paused). raw = score >= cut (finite score);
    /// paused = the weather (crash) pause: off with WEATHER_PAUSE=0; with WEATHER_THETA set, crash30 >= that theta; else
    /// the engine's own pause flag `wx.2`, computed exactly as aiden-paper's (crash30 = share of the launches revealed in
    /// the last 30 min with ret < -40%, NaN under 20 launches, >= models/meta.json weather_theta). The trader buys iff
    /// raw && !paused (then the risk gate). With LIVE_MODEL=fp, LIVE_RULE=q98, WEATHER_PAUSE=1 and no WEATHER_THETA this
    /// is aiden-paper's fp `buy` flag (decisions.jsonl buy.fp) and raw its `buy_raw.fp`.
    pub fn rule_pick(&self, score: f64, cut: f64, wx: (f64, u32, bool)) -> (bool, bool) {
        let paused = if !self.weather_pause {
            false
        } else if let Some(th) = self.theta_override() {
            wx.0.is_finite() && wx.0 >= th
        } else {
            wx.2
        };
        (score.is_finite() && score >= cut, paused)
    }

    /// SOL to spend on one buy with this score and cutoff (SIZE_MODE).
    pub fn size_for(&self, score: f64, cut: f64) -> f64 {
        if self.size_mode != "tiers" {
            return self.size_sol;
        }
        let (Some(e), Some(m)) = (floats(&self.size_tier_edges), floats(&self.size_tier_mult)) else { return self.size_sol };
        let margin = score - cut;
        let g = if margin.is_finite() { e.iter().filter(|x| margin > **x).count() } else { 0 };
        self.size_sol * m.get(g).copied().unwrap_or(1.0)
    }

    /// The largest buy SIZE_MODE can make (for the balance check).
    pub fn max_size(&self) -> f64 {
        if self.size_mode != "tiers" {
            return self.size_sol;
        }
        self.size_sol * floats(&self.size_tier_mult).map_or(1.0, |m| m.into_iter().fold(0.0, f64::max))
    }

    /// One line for logs / status.
    pub fn size_text(&self) -> String {
        if self.size_mode == "tiers" {
            let m = floats(&self.size_tier_mult).unwrap_or_default();
            format!("tiers by score margin (edges {}): {} SOL", self.size_tier_edges,
                    m.iter().map(|x| format!("{:.4}", x * self.size_sol)).collect::<Vec<_>>().join(" / "))
        } else {
            format!("{} SOL", self.size_sol)
        }
    }

    /// The fp stack's 2nd buy on an F1 pick: Ok when fp also picks it (fp score >= fp's cutoff, as research/stackfp
    /// eval.py `b.s >= b.cut`), else why not. Fails closed: a missing / non-finite score or cutoff = no 2nd buy.
    pub fn stack_fp_pick(fp_score: f64, fp_cut: f64) -> Result<(), String> {
        if !fp_score.is_finite() || !fp_cut.is_finite() {
            return Err(format!("fp score / cutoff missing ({fp_score} / {fp_cut}): no 2nd buy"));
        }
        if fp_score >= fp_cut { Ok(()) } else { Err(format!("fp score {fp_score:.4} < fp cut {fp_cut:.4}")) }
    }

    /// One line for logs / status: the fp stack.
    pub fn stack_text(&self) -> String {
        format!("{}, 2nd buy {} SOL (flat) when fp also picks an F1 buy (fp score >= fp's q98 cut)",
                if self.stack_fp { "ON" } else { "OFF" }, self.stack_fp_size_sol)
    }

    /// Worst-case fees of one transaction: base fee + priority + tip.
    pub fn tx_lamports(&self, tip: u64) -> u64 {
        5_000 + (self.cu_limit as u64 * self.cu_price_micro_lamports).div_ceil(1_000_000) + tip
    }
}

/// Process options (not in the fingerprint: they don't change what is traded).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    pub live_send: bool,
    pub rpc_url: String,
    pub sender_url: String,
    pub rpc_max_rps: f64,
    pub blockhash_every_ms: u64,
    pub balance_every_ms: u64,
    pub status_every_ms: u64,
    pub sim_per_sec: f64,
    pub probes: bool,
    pub max_probe_positions: u32,
    /// 0: off; N: also probe every N-th decision whatever its score (dry-run coverage of the transaction layouts)
    pub probe_every_n: u64,
    pub fresh_shadow_payer: String,
    /// a held coin whose curve completed (6005): sell it through Jupiter (else: stranded + ALERT)
    pub jup_sell: bool,
    pub jup_api: String,
    pub jup_slippage_bps: u64,
    /// widen the Jupiter slippage on retries up to any price
    pub jup_any_price: bool,
    pub jup_give_up_s: f64,
    pub jup_priority_lamports: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            live_send: false,
            rpc_url: String::new(),
            sender_url: SENDER_URL.into(),
            rpc_max_rps: 2.0,
            blockhash_every_ms: 1_000,
            balance_every_ms: 2_000,
            status_every_ms: 250,
            sim_per_sec: 0.5,
            probes: true,
            max_probe_positions: 3,
            probe_every_n: 20,
            fresh_shadow_payer: "5tzFkiKscXHK5ZXCGbXZxdw7gTjjD1mBwuoFbhUvuAi9".into(),
            jup_sell: true,
            jup_api: "https://lite-api.jup.ag/swap/v1".into(),
            jup_slippage_bps: 3000,
            jup_any_price: true,
            jup_give_up_s: 60.0,
            jup_priority_lamports: 100_000,
        }
    }
}

/// .env key -> (section, field). `s`: Settings, `o`: Options.
const KEYS: [(&str, char, &str); 63] = [
    ("LIVE_MODEL", 's', "model"),
    ("LIVE_RULE", 's', "rule"),
    ("SIZE_SOL", 's', "size_sol"),
    ("SIZE_MODE", 's', "size_mode"),
    ("SIZE_TIER_EDGES", 's', "size_tier_edges"),
    ("SIZE_TIER_MULT", 's', "size_tier_mult"),
    ("TAKE_PROFIT", 's', "take_profit"),
    ("STOP_LOSS", 's', "stop_loss"),
    ("TIME_LIMIT_S", 's', "time_limit_s"),
    ("BUY_SLIPPAGE_BPS", 's', "buy_slippage_bps"),
    ("TP_SELL_SLIPPAGE_BPS", 's', "sell_slippage_bps"),
    ("RETRY_SELL_SLIPPAGE_BPS", 's', "retry_sell_slippage_bps"),
    ("SL_SELL_ANY_PRICE", 's', "stop_loss_any_price"),
    ("CU_LIMIT", 's', "cu_limit"),
    ("CU_PRICE_MICROLAMPORTS", 's', "cu_price_micro_lamports"),
    ("TIP_LAMPORTS", 's', "buy_tip_lamports"),
    ("SELL_TIP_LAMPORTS", 's', "sell_tip_lamports"),
    ("HEDGE", 's', "hedge"),
    ("MAX_OPEN_POSITIONS", 's', "max_open_positions"),
    ("MIN_BALANCE_SOL", 's', "min_balance_after_sol"),
    ("MAX_SESSION_LOSS_SOL", 's', "max_session_loss_sol"),
    ("TOO_LATE_SLOTS", 's', "late_slots"),
    ("SESSION_HOURS", 's', "session_hours"),
    ("RESEND_S", 's', "resend_s"),
    ("SELL_GIVE_UP", 's', "sell_give_up"),
    ("RECOUNT_GIVE_UP", 's', "recount_give_up"),
    ("VAULT_SWITCH_GIVE_UP", 's', "vault_switch_give_up"),
    ("WEATHER_PAUSE", 's', "weather_pause"),
    ("WEATHER_THETA", 's', "weather_theta"),
    ("RUG_MEMORY_MIN", 's', "rug_memory_min"),
    ("RUG_MODEL", 's', "rug_model"),
    ("RUG_MODEL_THRESHOLD", 's', "rug_model_threshold"),
    ("FAC_MODEL", 's', "fac_model"),
    ("FAC_MODEL_THRESHOLD", 's', "fac_model_threshold"),
    ("STACK_FP", 's', "stack_fp"),
    ("STACK_FP_SIZE_SOL", 's', "stack_fp_size_sol"),
    ("F1FIX_MODEL", 's', "f1fix_model"),
    ("F1FIX_FIXED_CUT", 's', "f1fix_fixed_cut"),
    ("WHALE_MIN_SOL", 's', "whale_min_sol"),
    ("WHALE_WINDOW_S", 's', "whale_window_s"),
    ("WHALE_MEMORY_MIN", 's', "whale_memory_min"),
    ("WHALE_MIN_COPIES", 's', "whale_min_copies"),
    ("WHALE_LINK", 's', "whale_link"),
    ("WHALE_LINK_MAX_AGE_MIN", 's', "whale_link_max_age_min"),
    ("WHALE_MIN_PRIOR_BUYS", 's', "whale_min_prior_buys"),
    ("LIVE_SEND", 'o', "live_send"),
    ("RPC_URL", 'o', "rpc_url"),
    ("SENDER_URL", 'o', "sender_url"),
    ("RPC_MAX_RPS", 'o', "rpc_max_rps"),
    ("BLOCKHASH_EVERY_MS", 'o', "blockhash_every_ms"),
    ("BALANCE_EVERY_MS", 'o', "balance_every_ms"),
    ("STATUS_EVERY_MS", 'o', "status_every_ms"),
    ("DRY_RUN_MAX_SIM_PER_SEC", 'o', "sim_per_sec"),
    ("DRY_PROBES", 'o', "probes"),
    ("DRY_MAX_PROBE_POSITIONS", 'o', "max_probe_positions"),
    ("DRY_PROBE_EVERY_N", 'o', "probe_every_n"),
    ("DRY_FRESH_SHADOW_PAYER", 'o', "fresh_shadow_payer"),
    ("JUP_SELL", 'o', "jup_sell"),
    ("JUP_API", 'o', "jup_api"),
    ("JUP_SLIPPAGE_BPS", 'o', "jup_slippage_bps"),
    ("JUP_ANY_PRICE", 'o', "jup_any_price"),
    ("JUP_GIVE_UP_S", 'o', "jup_give_up_s"),
    ("JUP_PRIORITY_LAMPORTS", 'o', "jup_priority_lamports"),
];

/// File keys (paths and secrets), with their defaults.
const FILE_KEYS: [(&str, &str); 23] = [
    ("HELIUS_API_KEY", ""),
    ("WALLET_KEY_FILE", "/root/aiden-bot/secrets/live-wallet.json"),
    ("WALLET_PUBKEY_EXPECTED", ""),
    ("MODELS_DIR", "/root/aiden-bot/models"),
    ("F1_MODELS_DIR", "/root/aiden-bot/models-live"),
    ("FEED_SOCKET", "/root/pump-feed/data/feed.sock"),
    ("FRAMES_DIR", "/root/pump-feed/data/frames"),
    ("DATA_DIR", "/root/aiden-bot/data-live"),
    ("KILL_FILE", "/root/aiden-bot/data-live/KILL"),
    ("PAUSE_FILE", "/root/aiden-bot/data-live/PAUSED"),
    ("SESSION_FILE", "/root/aiden-bot/data-live/SESSION"),
    ("RELOAD_FILE", "/root/aiden-bot/data-live/RELOAD"),
    ("STATE_FILE", "/root/aiden-bot/data-live/state.json"),
    ("POSITIONS_FILE", "/root/aiden-bot/data-live/positions.json"),
    ("TRADES_LOG", "/root/aiden-bot/data-live/trades.jsonl"),
    ("SIMS_LOG", "/root/aiden-bot/data-live/sims.jsonl"),
    ("DECISIONS_LOG", "/root/aiden-bot/data-live/decisions.jsonl"),
    ("ALERTS_LOG", "/root/aiden-bot/data-live/alerts.jsonl"),
    ("ENGINE_STATUS_FILE", "/root/aiden-bot/data-live/engine.json"),
    ("CONTROL_DIR", "/root/aiden-bot/data-live/control"),
    ("CONTROL_LOG", "/root/aiden-bot/data-live/control.jsonl"),
    ("WHALE_LINK_FILE", "/root/aiden-bot/data-whale-links/links.bin"),
    // empty = DATA_DIR/whale_events.jsonl
    ("WHALE_EVENTS_FILE", ""),
];

#[derive(Clone, Debug)]
pub struct Paths {
    pub env: PathBuf,
    pub key: PathBuf,
    pub pubkey_expected: String,
    pub models: String,
    /// LIVE_MODEL=f1: f1.txt + f1.json from learner/f1_daily.py (hot-reloaded)
    pub f1_models: String,
    pub socket: String,
    pub frames: String,
    pub data: PathBuf,
    pub kill: PathBuf,
    pub pause: PathBuf,
    pub session: PathBuf,
    pub reload: PathBuf,
    pub state: PathBuf,
    pub positions: PathBuf,
    pub trades: PathBuf,
    pub sims: PathBuf,
    pub decisions: PathBuf,
    pub alerts: PathBuf,
    pub engine_status: PathBuf,
    /// livectl.sh's requests (sell / sell-all): one JSON file each, root-only directory (mode 700)
    pub control: PathBuf,
    pub control_log: PathBuf,
    /// WHALE_LINK=1: the sidecar's cluster file (tools/whale_links.py)
    pub whale_links: PathBuf,
    /// LIVE_MODEL=whale: the append-only whale-event history (trusted whale), WHALE_EVENTS_FILE or DATA_DIR/whale_events.jsonl
    pub whale_events: PathBuf,
}

pub struct Config {
    pub settings: Settings,
    pub opts: Options,
    pub paths: Paths,
    /// never printed
    pub helius: Option<String>,
}

/// KEY=VALUE pairs of a .env file (comments, blank lines, `export `, single or double quotes allowed).
fn parse_env(text: &str) -> anyhow::Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let l = raw.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let l = l.strip_prefix("export ").unwrap_or(l);
        let Some((k, v)) = l.split_once('=') else { anyhow::bail!(".env line {}: not KEY=VALUE", n + 1) };
        let mut v = v.trim();
        if v.len() >= 2 && ((v.starts_with('"') && v.ends_with('"')) || (v.starts_with('\'') && v.ends_with('\''))) {
            v = &v[1..v.len() - 1];
        } else if let Some(i) = v.find(" #") {
            v = v[..i].trim();
        }
        out.push((k.trim().to_string(), v.to_string()));
    }
    Ok(out)
}

fn set(obj: &mut serde_json::Value, field: &str, key: &str, v: &str) -> anyhow::Result<()> {
    let cur = &obj[field];
    let new = match cur {
        serde_json::Value::Bool(_) => match v.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => serde_json::Value::Bool(true),
            "0" | "false" | "no" | "off" | "" => serde_json::Value::Bool(false),
            _ => anyhow::bail!("{key}={v}: must be 0 or 1"),
        },
        serde_json::Value::Number(_) => {
            let x: f64 = v.parse().map_err(|_| anyhow::anyhow!("{key}={v}: not a number"))?;
            if cur.is_u64() || cur.is_i64() {
                if x < 0.0 || x.fract() != 0.0 {
                    anyhow::bail!("{key}={v}: must be a whole number >= 0");
                }
                serde_json::json!(x as u64)
            } else {
                serde_json::json!(x)
            }
        }
        _ => serde_json::Value::String(v.to_string()),
    };
    obj[field] = new;
    Ok(())
}

/// Loads `.env` (must be root-owned, mode 600): settings, options, paths and the Helius key.
pub fn load(env: &Path) -> anyhow::Result<Config> {
    let meta = std::fs::metadata(env).map_err(|e| anyhow::anyhow!("{}: {e} (copy .env.example to .env, chmod 600)", env.display()))?;
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        anyhow::bail!("{} has mode {mode:o}: it must be mode 600 (chmod 600 {})", env.display(), env.display());
    }
    if meta.uid() != 0 {
        anyhow::bail!("{} is owned by uid {}: it must be owned by root", env.display(), meta.uid());
    }
    let pairs = parse_env(&std::fs::read_to_string(env)?)?;
    let mut s = serde_json::to_value(Settings::default())?;
    // fields left out of the serialized defaults: typed defaults so `set` parses their values
    s["rug_model"] = serde_json::json!(false);
    s["rug_model_threshold"] = serde_json::json!(0.3);
    s["fac_model"] = serde_json::json!(false);
    s["fac_model_threshold"] = serde_json::json!(0.3);
    s["stack_fp"] = serde_json::json!(false);
    s["stack_fp_size_sol"] = serde_json::json!(DEFAULT_STACK_SIZE);
    s["f1fix_model"] = serde_json::json!(false);
    s["f1fix_fixed_cut"] = serde_json::json!(0.0);
    s["whale_min_sol"] = serde_json::json!(15.0);
    s["whale_window_s"] = serde_json::json!(180u64);
    s["whale_memory_min"] = serde_json::json!(60u64);
    s["whale_min_copies"] = serde_json::json!(1u64);
    s["whale_link"] = serde_json::json!(false);
    s["whale_link_max_age_min"] = serde_json::json!(90u64);
    s["whale_min_prior_buys"] = serde_json::json!(1u64);
    let mut o = serde_json::to_value(Options::default())?;
    let mut files: std::collections::HashMap<&str, String> = FILE_KEYS.iter().map(|(k, d)| (*k, d.to_string())).collect();
    for (k, v) in &pairs {
        if let Some((_, sec, field)) = KEYS.iter().find(|x| x.0 == k) {
            set(if *sec == 's' { &mut s } else { &mut o }, field, k, v)?;
        } else if let Some((fk, _)) = FILE_KEYS.iter().find(|x| x.0 == k) {
            files.insert(fk, v.clone());
        } else {
            anyhow::bail!("{}: unknown key {k} (see .env.example)", env.display());
        }
    }
    let settings: Settings = serde_json::from_value(s)?;
    let opts: Options = serde_json::from_value(o)?;
    if settings.model_index().is_none() {
        anyhow::bail!("LIVE_MODEL={}: unknown model (base, template, shape, copy, ens, fp, f1 or whale)", settings.model);
    }
    if settings.model == "whale" && settings.weather_pause {
        anyhow::bail!("LIVE_MODEL=whale needs WEATHER_PAUSE=0 (the whale backtest has no crash pause, and the whale engine runs without the warm state)");
    }
    if settings.whale_link && settings.model != "whale" {
        anyhow::bail!("WHALE_LINK=1 needs LIVE_MODEL=whale");
    }
    if settings.whale_link_max_age_min == 0 || settings.whale_link_max_age_min > 24 * 60 {
        anyhow::bail!("WHALE_LINK_MAX_AGE_MIN={}: minutes, 1 .. 1440", settings.whale_link_max_age_min);
    }
    if !(settings.whale_min_sol > 0.0 && settings.whale_window_s > 0 && settings.whale_memory_min > 0 && settings.whale_min_copies >= 1) {
        anyhow::bail!("WHALE_MIN_SOL / WHALE_WINDOW_S / WHALE_MEMORY_MIN must be > 0, WHALE_MIN_COPIES >= 1");
    }
    if settings.whale_min_prior_buys == 0 || settings.whale_min_prior_buys > 1000 {
        anyhow::bail!("WHALE_MIN_PRIOR_BUYS={}: 1 (off: the plain rule) .. 1000", settings.whale_min_prior_buys);
    }
    if settings.whale_min_prior_buys > 1 && settings.model != "whale" {
        anyhow::bail!("WHALE_MIN_PRIOR_BUYS > 1 needs LIVE_MODEL=whale");
    }
    if settings.rule != "q99" && settings.rule != "q98" {
        anyhow::bail!("LIVE_RULE must be q99 or q98, not {}", settings.rule);
    }
    if !settings.weather_theta.trim().is_empty() && settings.weather_theta.trim().parse::<f64>().is_err() {
        anyhow::bail!("WEATHER_THETA={}: a number, or empty for models/meta.json's weather_theta", settings.weather_theta);
    }
    if settings.rug_memory_min > 24 * 60 {
        anyhow::bail!("RUG_MEMORY_MIN={}: minutes, 0 (off) .. 1440", settings.rug_memory_min);
    }
    if settings.rug_model && settings.model != "f1" {
        anyhow::bail!("RUG_MODEL=1 needs LIVE_MODEL=f1 (its inputs include the F1 score)");
    }
    if !(settings.rug_model_threshold > 0.0 && settings.rug_model_threshold <= 1.0) {
        anyhow::bail!("RUG_MODEL_THRESHOLD={}: a probability in (0, 1]", settings.rug_model_threshold);
    }
    if settings.fac_model && settings.model != "f1" {
        anyhow::bail!("FAC_MODEL=1 needs LIVE_MODEL=f1 (its inputs include the F1 score)");
    }
    if !(settings.fac_model_threshold > 0.0 && settings.fac_model_threshold <= 1.0) {
        anyhow::bail!("FAC_MODEL_THRESHOLD={}: a probability in (0, 1]", settings.fac_model_threshold);
    }
    if settings.stack_fp && settings.model != "f1" {
        anyhow::bail!("STACK_FP=1 needs LIVE_MODEL=f1 (it stacks a 2nd buy on F1's picks)");
    }
    if settings.f1fix_model && settings.model != "f1" {
        anyhow::bail!("F1FIX_MODEL=1 needs LIVE_MODEL=f1 (it replaces F1's score and cutoff)");
    }
    if !(settings.f1fix_fixed_cut.is_finite() && settings.f1fix_fixed_cut >= 0.0 && settings.f1fix_fixed_cut <= 0.5) {
        anyhow::bail!("F1FIX_FIXED_CUT={}: 0 (off: f1fix.json's dynamic q98 cutoff) or a fixed F1FIX buy line in (0, 0.5]", settings.f1fix_fixed_cut);
    }
    if !(settings.stack_fp_size_sol > 0.0 && settings.stack_fp_size_sol <= 0.5) {
        anyhow::bail!("STACK_FP_SIZE_SOL={}: SOL per 2nd buy, in (0, 0.5]", settings.stack_fp_size_sol);
    }
    if settings.size_mode != "flat" && settings.size_mode != "tiers" {
        anyhow::bail!("SIZE_MODE must be flat or tiers, not {}", settings.size_mode);
    }
    match (floats(&settings.size_tier_edges), floats(&settings.size_tier_mult)) {
        (Some(e), Some(m)) if m.len() == e.len() + 1 && e.windows(2).all(|w| w[0] < w[1])
            && m.iter().all(|x| *x > 0.0 && *x <= 4.0) && settings.size_sol * m.iter().fold(0.0, |a: f64, b| a.max(*b)) <= 0.5 => {}
        _ => anyhow::bail!("SIZE_TIER_EDGES must be ascending numbers and SIZE_TIER_MULT one more number each in (0, 4], \
                            with SIZE_SOL x the largest multiplier <= 0.5 SOL"),
    }
    if settings.size_sol <= 0.0 || settings.buy_slippage_bps > 5000 || settings.sell_slippage_bps > 5000 {
        anyhow::bail!("SIZE_SOL must be > 0 and slippages <= 5000 bps");
    }
    if opts.jup_slippage_bps == 0 || opts.jup_slippage_bps > 10_000 || !opts.jup_api.starts_with("https://") || opts.jup_priority_lamports > 5_000_000 {
        anyhow::bail!("JUP_SLIPPAGE_BPS must be 1..10000, JUP_API an https URL, JUP_PRIORITY_LAMPORTS <= 5000000");
    }
    let helius = Some(files["HELIUS_API_KEY"].trim().to_string()).filter(|k| !k.is_empty());
    if let Some(k) = &helius {
        if !k.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            anyhow::bail!("HELIUS_API_KEY: not a Helius API key (letters, digits, '-')");
        }
    }
    let p = |k: &str| PathBuf::from(&files[k]);
    let paths = Paths {
        env: env.to_path_buf(),
        key: p("WALLET_KEY_FILE"),
        pubkey_expected: files["WALLET_PUBKEY_EXPECTED"].trim().to_string(),
        models: files["MODELS_DIR"].clone(),
        f1_models: files["F1_MODELS_DIR"].clone(),
        socket: files["FEED_SOCKET"].clone(),
        frames: files["FRAMES_DIR"].clone(),
        data: p("DATA_DIR"),
        kill: p("KILL_FILE"),
        pause: p("PAUSE_FILE"),
        session: p("SESSION_FILE"),
        reload: p("RELOAD_FILE"),
        state: p("STATE_FILE"),
        positions: p("POSITIONS_FILE"),
        trades: p("TRADES_LOG"),
        sims: p("SIMS_LOG"),
        decisions: p("DECISIONS_LOG"),
        alerts: p("ALERTS_LOG"),
        engine_status: p("ENGINE_STATUS_FILE"),
        control: p("CONTROL_DIR"),
        control_log: p("CONTROL_LOG"),
        whale_links: p("WHALE_LINK_FILE"),
        whale_events: if files["WHALE_EVENTS_FILE"].trim().is_empty() { p("DATA_DIR").join("whale_events.jsonl") } else { p("WHALE_EVENTS_FILE") },
    };
    if paths.pubkey_expected.is_empty() {
        anyhow::bail!("WALLET_PUBKEY_EXPECTED is empty: set it to the wallet's public key");
    }
    Ok(Config { settings, opts, paths, helius })
}

/// The effective non-secret configuration, as .env keys (HELIUS_API_KEY: set / unset; URLs redacted).
pub fn describe(c: &Config) -> String {
    let mut s = serde_json::to_value(&c.settings).unwrap_or_default();
    // (the SIZE_* tier fields are left out of the serialized settings at their defaults: show them anyway)
    s["size_mode"] = serde_json::json!(c.settings.size_mode);
    s["size_tier_edges"] = serde_json::json!(c.settings.size_tier_edges);
    s["size_tier_mult"] = serde_json::json!(c.settings.size_tier_mult);
    s["rug_model"] = serde_json::json!(c.settings.rug_model);
    s["rug_model_threshold"] = serde_json::json!(c.settings.rug_model_threshold);
    s["fac_model"] = serde_json::json!(c.settings.fac_model);
    s["fac_model_threshold"] = serde_json::json!(c.settings.fac_model_threshold);
    s["stack_fp"] = serde_json::json!(c.settings.stack_fp);
    s["stack_fp_size_sol"] = serde_json::json!(c.settings.stack_fp_size_sol);
    s["f1fix_model"] = serde_json::json!(c.settings.f1fix_model);
    s["f1fix_fixed_cut"] = serde_json::json!(c.settings.f1fix_fixed_cut);
    s["whale_min_sol"] = serde_json::json!(c.settings.whale_min_sol);
    s["whale_window_s"] = serde_json::json!(c.settings.whale_window_s);
    s["whale_memory_min"] = serde_json::json!(c.settings.whale_memory_min);
    s["whale_min_copies"] = serde_json::json!(c.settings.whale_min_copies);
    s["whale_link"] = serde_json::json!(c.settings.whale_link);
    s["whale_link_max_age_min"] = serde_json::json!(c.settings.whale_link_max_age_min);
    s["whale_min_prior_buys"] = serde_json::json!(c.settings.whale_min_prior_buys);
    let o = serde_json::to_value(&c.opts).unwrap_or_default();
    let mut lines = Vec::new();
    for (k, sec, f) in KEYS.iter() {
        let v = if *sec == 's' { &s[f] } else { &o[f] };
        let v = match v {
            serde_json::Value::Bool(b) => (*b as u8).to_string(),
            serde_json::Value::String(x) => redact(x, &c.helius),
            x => x.to_string(),
        };
        lines.push(format!("{k}={v}"));
    }
    let pth = &c.paths;
    lines.push(format!("HELIUS_API_KEY={}", if c.helius.is_some() { "set" } else { "unset" }));
    for (k, v) in [("WALLET_KEY_FILE", pth.key.display().to_string()), ("WALLET_PUBKEY_EXPECTED", pth.pubkey_expected.clone()),
                   ("MODELS_DIR", pth.models.clone()), ("F1_MODELS_DIR", pth.f1_models.clone()), ("FEED_SOCKET", pth.socket.clone()), ("FRAMES_DIR", pth.frames.clone()),
                   ("DATA_DIR", pth.data.display().to_string()), ("KILL_FILE", pth.kill.display().to_string()),
                   ("PAUSE_FILE", pth.pause.display().to_string()), ("SESSION_FILE", pth.session.display().to_string()),
                   ("RELOAD_FILE", pth.reload.display().to_string()), ("STATE_FILE", pth.state.display().to_string()),
                   ("POSITIONS_FILE", pth.positions.display().to_string()), ("TRADES_LOG", pth.trades.display().to_string()),
                   ("SIMS_LOG", pth.sims.display().to_string()), ("DECISIONS_LOG", pth.decisions.display().to_string()),
                   ("ALERTS_LOG", pth.alerts.display().to_string()), ("ENGINE_STATUS_FILE", pth.engine_status.display().to_string()),
                   ("CONTROL_DIR", pth.control.display().to_string()), ("CONTROL_LOG", pth.control_log.display().to_string()),
                   ("WHALE_EVENTS_FILE", pth.whale_events.display().to_string())] {
        lines.push(format!("{k}={v}"));
    }
    lines.push(format!("(settings fingerprint {})", c.settings.fingerprint()));
    lines.join("\n")
}

/// (RPC URL, Sender URL), keys included: never print these; `redact` them.
pub fn urls(opts: &Options, helius: &Option<String>) -> (String, String) {
    let rpc = if !opts.rpc_url.is_empty() {
        opts.rpc_url.clone()
    } else if let Some(k) = helius {
        format!("{HELIUS_RPC}{k}")
    } else {
        PUBLIC_RPC.to_string()
    };
    let sender = match helius {
        Some(k) if !opts.sender_url.contains("api-key=") => {
            let sep = if opts.sender_url.contains('?') { '&' } else { '?' };
            format!("{}{sep}api-key={k}", opts.sender_url)
        }
        _ => opts.sender_url.clone(),
    };
    (rpc, sender)
}

/// Helius Sender's minimum tip for this URL: 5,000 lamports with `swqos_only=true`, else 200,000 (dual route).
pub fn sender_min_tip(sender_url: &str) -> u64 {
    if sender_url.contains("swqos_only=true") { 5_000 } else { 200_000 }
}

/// Refuse tips Helius Sender would reject (only matters when sending).
pub fn check_tips(settings: &Settings, opts: &Options) -> anyhow::Result<()> {
    let min = sender_min_tip(&opts.sender_url);
    if opts.live_send && (settings.buy_tip_lamports < min || settings.sell_tip_lamports < min) {
        anyhow::bail!("TIP_LAMPORTS / SELL_TIP_LAMPORTS must be >= {min} for SENDER_URL {} (swqos_only=true allows 5000)", opts.sender_url);
    }
    Ok(())
}

/// A URL or message with any `api-key=...` value (and the given key) blanked.
pub fn redact(s: &str, key: &Option<String>) -> String {
    let mut out = s.to_string();
    if let Some(k) = key {
        if !k.is_empty() {
            out = out.replace(k.as_str(), "***");
        }
    }
    let mut from = 0;
    while let Some(j) = out[from..].find("api-key=") {
        let i = from + j + 8;
        let rest = &out[i..];
        let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '-')).unwrap_or(rest.len());
        if !rest.starts_with("***") {
            out = format!("{}***{}", &out[..i], &rest[end..]);
        }
        from = i + 3;
    }
    out
}

/// The session file (SESSION_FILE): line 1 the phrase, line 2 the settings fingerprint, optional `hours=N`.
pub struct Session {
    pub started: f64,
    pub hours: f64,
}

pub fn phrase(wallet_b58: &str) -> String {
    format!("I ACCEPT REAL LOSSES ON {}", &wallet_b58[..8])
}

pub fn read_session(paths: &Paths, wallet_b58: &str, settings: &Settings) -> Result<Session, String> {
    let meta = std::fs::metadata(&paths.session).map_err(|_| format!("no session file ({})", paths.session.display()))?;
    let text = std::fs::read_to_string(&paths.session).map_err(|e| e.to_string())?;
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let want = phrase(wallet_b58);
    if lines.next() != Some(want.as_str()) {
        return Err(format!("the session file's first line must be exactly: {want}"));
    }
    let fp = settings.fingerprint();
    if lines.next() != Some(fp.as_str()) {
        return Err(format!("the session file's settings fingerprint is not the running settings' ({fp})"));
    }
    let mut hours = settings.session_hours;
    for l in lines {
        if let Some(h) = l.strip_prefix("hours=") {
            hours = h.parse().map_err(|_| format!("bad {l}"))?;
        }
    }
    let started = meta.modified().ok().and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64());
    Ok(Session { started, hours })
}

#[cfg(test)]
mod tests {
    #[test]
    fn redacts() {
        let k = Some("abc-123".to_string());
        assert_eq!(super::redact("https://x/?api-key=abc-123&y=1", &k), "https://x/?api-key=***&y=1");
        assert_eq!(super::redact("https://x/?api-key=zzz9", &None), "https://x/?api-key=***");
    }

    #[test]
    fn sender_url_joins_key() {
        let mut o = super::Options::default();
        let k = Some("K".to_string());
        o.sender_url = "https://sender.helius-rpc.com/fast".into();
        assert_eq!(super::urls(&o, &k).1, "https://sender.helius-rpc.com/fast?api-key=K");
        o.sender_url = "https://sender.helius-rpc.com/fast?swqos_only=true".into();
        assert_eq!(super::urls(&o, &k).1, "https://sender.helius-rpc.com/fast?swqos_only=true&api-key=K");
        assert_eq!(super::sender_min_tip(&o.sender_url), 5_000);
        assert_eq!(super::sender_min_tip("https://sender.helius-rpc.com/fast"), 200_000);
    }

    #[test]
    fn parses_env() {
        let v = super::parse_env("# c\nexport A=1\nB = \"x y\"\nC=2 # note\n\n").unwrap();
        assert_eq!(v, vec![("A".into(), "1".into()), ("B".into(), "x y".into()), ("C".into(), "2".into())]);
    }

    #[test]
    fn f1_trades_on_fps_decisions() {
        let mut s = super::Settings::default();
        s.model = "f1".into();
        assert_eq!(s.model_index(), crate::engine::MODEL_NAMES.iter().position(|m| *m == "fp"));
        s.model = "nope".into();
        assert!(s.model_index().is_none());
    }

    #[test]
    fn size_tiers() {
        let mut s = super::Settings { size_sol: 0.0425, ..Default::default() };
        assert_eq!(s.size_for(0.5, 0.0), 0.0425);
        let fp_flat = s.fingerprint();
        s.size_mode = "tiers".into();
        assert_ne!(s.fingerprint(), fp_flat);
        let cut = 0.0044;
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        assert!(close(s.size_for(cut + 0.0010, cut), 0.02125));
        assert!(close(s.size_for(cut + 0.0065, cut), 0.02125)); // on an edge: lower group (searchsorted 'left')
        assert!(close(s.size_for(cut + 0.0200, cut), 0.0425));
        assert!(close(s.size_for(cut + 0.0990, cut), 0.085));
        assert!(close(s.size_for(cut - 0.0100, cut), 0.02125)); // probes below the cutoff
        assert!(close(s.max_size(), 0.085));
    }

    #[test]
    fn flat_fingerprint_unchanged() {
        // the three SIZE_* tier fields are not serialized at their defaults: an existing flat .env keeps its session
        let v = serde_json::to_value(super::Settings::default()).unwrap();
        assert!(v.get("size_mode").is_none() && v.get("size_tier_edges").is_none() && v.get("size_tier_mult").is_none());
        assert!(v.get("rug_model").is_none() && v.get("rug_model_threshold").is_none());
        let base = super::Settings::default().fingerprint();
        let on = super::Settings { rug_model: true, ..Default::default() };
        assert_ne!(on.fingerprint(), base);
        let thr = super::Settings { rug_model_threshold: 0.25, ..Default::default() };
        assert_ne!(thr.fingerprint(), base);
        // the factory detector: off / 0.3 leave the fingerprint unchanged, on or another threshold change it
        assert!(v.get("fac_model").is_none() && v.get("fac_model_threshold").is_none());
        let off = super::Settings { fac_model: false, fac_model_threshold: 0.3, ..Default::default() };
        assert_eq!(off.fingerprint(), base);
        let fon = super::Settings { fac_model: true, ..Default::default() };
        assert_ne!(fon.fingerprint(), base);
        assert_ne!(fon.fingerprint(), on.fingerprint());
        let both = super::Settings { fac_model: true, rug_model: true, ..Default::default() };
        assert_ne!(both.fingerprint(), fon.fingerprint());
        let fthr = super::Settings { fac_model_threshold: 0.25, ..Default::default() };
        assert_ne!(fthr.fingerprint(), base);
    }

    #[test]
    fn stack_fp_off_keeps_the_fingerprint() {
        // off / 0.0425 are not serialized: an .env without the keys (or with STACK_FP=0) keeps its session
        let v = serde_json::to_value(super::Settings::default()).unwrap();
        assert!(v.get("stack_fp").is_none() && v.get("stack_fp_size_sol").is_none());
        let base = super::Settings::default().fingerprint();
        let off = super::Settings { stack_fp: false, stack_fp_size_sol: 0.0425, ..Default::default() };
        assert_eq!(off.fingerprint(), base);
        let on = super::Settings { stack_fp: true, ..Default::default() };
        assert_ne!(on.fingerprint(), base);
        let sz = super::Settings { stack_fp_size_sol: 0.05, ..Default::default() };
        assert_ne!(sz.fingerprint(), base);
        // with today's live settings (f1, tiers, factory veto on): off = the running fingerprint's settings
        let live = super::Settings { model: "f1".into(), fac_model: true, size_mode: "tiers".into(), ..Default::default() };
        let live_off = super::Settings { stack_fp: false, ..live.clone() };
        assert_eq!(live.fingerprint(), live_off.fingerprint());
        assert_ne!(super::Settings { stack_fp: true, ..live.clone() }.fingerprint(), live.fingerprint());
    }

    #[test]
    fn f1fix_off_keeps_the_fingerprint() {
        let v = serde_json::to_value(super::Settings::default()).unwrap();
        assert!(v.get("f1fix_model").is_none());
        // the running live settings (f1, tiers, factory veto off, purple on)
        let live = super::Settings { model: "f1".into(), size_mode: "tiers".into(), stack_fp: true, ..Default::default() };
        let off = super::Settings { f1fix_model: false, ..live.clone() };
        assert_eq!(off.fingerprint(), live.fingerprint());
        assert_ne!(super::Settings { f1fix_model: true, ..live.clone() }.fingerprint(), live.fingerprint());
        let dir = std::env::temp_dir().join(format!("f1fix-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("env");
        let load = |extra: &str| {
            std::fs::write(&f, format!("WALLET_PUBKEY_EXPECTED=x\n{extra}")).unwrap();
            std::fs::set_permissions(&f, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
            super::load(&f)
        };
        let fp0 = load("LIVE_MODEL=f1\n").unwrap().settings.fingerprint();
        assert_eq!(load("LIVE_MODEL=f1\nF1FIX_MODEL=0\n").unwrap().settings.fingerprint(), fp0);
        let on = load("LIVE_MODEL=f1\nF1FIX_MODEL=1\n").unwrap().settings;
        assert!(on.f1fix_model && on.fingerprint() != fp0);
        assert!(load("F1FIX_MODEL=1\n").is_err(), "needs LIVE_MODEL=f1");
        assert!(load("LIVE_MODEL=f1\nF1FIX_MODEL=2\n").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// the settings of the running live .env (3 Dec): f1, q98, 0.06375 tiers, factory veto off at 0.2, purple off, V1F on
    fn live_1203() -> super::Settings {
        super::Settings { model: "f1".into(), rule: "q98".into(), size_sol: 0.06375, size_mode: "tiers".into(), fac_model: false,
                          fac_model_threshold: 0.2, stack_fp: false, f1fix_model: true, ..Default::default() }
    }

    #[test]
    fn f1fix_fixed_cut_off_keeps_the_fingerprint() {
        let v = serde_json::to_value(super::Settings::default()).unwrap();
        assert!(v.get("f1fix_fixed_cut").is_none());
        let live = live_1203();
        let off = super::Settings { f1fix_fixed_cut: 0.0, ..live.clone() };
        assert_eq!(off.fingerprint(), live.fingerprint());
        let on = super::Settings { f1fix_fixed_cut: 0.025, ..live.clone() };
        assert_ne!(on.fingerprint(), live.fingerprint());
        // off: the line is the model's cutoff of LIVE_RULE, exactly as before
        assert_eq!(live.f1fix_line(0.039), (0.039, false));
        assert_eq!(on.f1fix_line(0.039), (0.025, true));
        // the q99 rule keeps the model's cutoff_q99
        let q99 = super::Settings { rule: "q99".into(), ..on.clone() };
        assert!(!q99.f1fix_fixed());
        assert_eq!(q99.f1fix_line(0.0736), (0.0736, false));
        assert_eq!(live.f1fix_line_text(Some(0.039)), "dynamic q98 0.0390");
        assert_eq!(on.f1fix_line_text(Some(0.038991)), "fixed 0.025 (model q98 0.0390)");
        assert!(q99.f1fix_line_text(Some(0.0736)).contains("ignored"));
    }

    #[test]
    fn f1fix_fixed_cut_picks_and_tiers() {
        // pick iff score >= the fixed line; tier margin = score - the fixed line (searchsorted 'left' on the same edges)
        let on = super::Settings { f1fix_fixed_cut: 0.025, ..live_1203() };
        let (line, fixed) = on.f1fix_line(0.039);
        assert!(fixed && line == 0.025);
        let pick = |s: f64| s.is_finite() && s >= line;
        assert!(pick(0.025) && pick(0.0251) && !pick(0.0249) && !pick(f64::NAN));
        assert!(pick(0.03)); // a coin the dynamic 0.039 line would not buy
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        let b = 0.06375;
        assert!(close(on.size_for(0.025 + 0.0010, line), 0.5 * b));
        assert!(close(on.size_for(0.025 + 0.0065, line), 0.5 * b)); // on an edge: lower group
        assert!(close(on.size_for(0.025 + 0.0066, line), b));
        assert!(close(on.size_for(0.025 + 0.0292, line), b));
        assert!(close(on.size_for(0.025 + 0.0549, line), b));
        assert!(close(on.size_for(0.025 + 0.0550, line), 2.0 * b));
        // the same score against the dynamic 0.039 line is one group lower
        assert!(close(on.size_for(0.044, line), b) && close(on.size_for(0.044, 0.039), 0.5 * b));
    }

    #[test]
    fn f1fix_fixed_cut_env_keys() {
        let dir = std::env::temp_dir().join(format!("fixcut-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("env");
        let base = "WALLET_PUBKEY_EXPECTED=x\nLIVE_MODEL=f1\nLIVE_RULE=q98\nSIZE_SOL=0.06375\nSIZE_MODE=tiers\nFAC_MODEL=0\nFAC_MODEL_THRESHOLD=0.2\nSTACK_FP=0\nF1FIX_MODEL=1\n";
        let load = |extra: &str| {
            std::fs::write(&f, format!("{base}{extra}")).unwrap();
            std::fs::set_permissions(&f, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
            super::load(&f)
        };
        let fp0 = load("").unwrap().settings.fingerprint();
        assert_eq!(fp0, live_1203().fingerprint());
        // (the real .env's fingerprint dbcad40668a5d611 is checked with the binary: research/live/FIXCUT_DEPLOY.md)
        assert_eq!(load("F1FIX_FIXED_CUT=0\n").unwrap().settings.fingerprint(), fp0);
        assert_eq!(load("F1FIX_FIXED_CUT=0.0\n").unwrap().settings.fingerprint(), fp0);
        let on = load("F1FIX_FIXED_CUT=0.025\n").unwrap().settings;
        assert!(on.f1fix_fixed_cut == 0.025 && on.f1fix_fixed() && on.fingerprint() != fp0);
        assert!(load("F1FIX_FIXED_CUT=-0.01\n").is_err());
        assert!(load("F1FIX_FIXED_CUT=0.6\n").is_err());
        assert!(load("F1FIX_FIXED_CUT=nan\n").is_err());
        assert!(load("F1FIX_FIXED_CUT=x\n").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// the trading keys of the running aiden-live .env on 3 Dec (from `aiden-live config`), fingerprint dbcad40668a5d611
    const LIVE_1203_ENV: &str = "WALLET_PUBKEY_EXPECTED=x\nLIVE_MODEL=f1\nLIVE_RULE=q98\nSIZE_SOL=0.06375\nSIZE_MODE=tiers\n\
        SIZE_TIER_EDGES=0.0065,0.0155,0.0292,0.0549\nSIZE_TIER_MULT=0.5,1,1,1,2\nTAKE_PROFIT=1.3\nSTOP_LOSS=0.8\nTIME_LIMIT_S=120.0\n\
        BUY_SLIPPAGE_BPS=5000\nTP_SELL_SLIPPAGE_BPS=1500\nRETRY_SELL_SLIPPAGE_BPS=2000\nSL_SELL_ANY_PRICE=1\nCU_LIMIT=130000\n\
        CU_PRICE_MICROLAMPORTS=100000\nTIP_LAMPORTS=10000\nSELL_TIP_LAMPORTS=10000\nHEDGE=1\nMAX_OPEN_POSITIONS=5\nMIN_BALANCE_SOL=0.1\n\
        MAX_SESSION_LOSS_SOL=1.5\nTOO_LATE_SLOTS=4\nSESSION_HOURS=0.0\nRESEND_S=8.0\nSELL_GIVE_UP=30\nRECOUNT_GIVE_UP=3\n\
        VAULT_SWITCH_GIVE_UP=3\nWEATHER_PAUSE=0\nWEATHER_THETA=\nRUG_MEMORY_MIN=0\nRUG_MODEL=0\nRUG_MODEL_THRESHOLD=0.3\nFAC_MODEL=0\n\
        FAC_MODEL_THRESHOLD=0.2\nSTACK_FP=0\nSTACK_FP_SIZE_SOL=0.0425\nF1FIX_MODEL=1\n";

    /// the trading keys of /root/aiden-bot/.env.fp (aiden-live-fp): aiden-live's execution keys, the paper fp rule
    pub(crate) const FP_ENV: &str = "WALLET_PUBKEY_EXPECTED=x\nLIVE_MODEL=fp\nLIVE_RULE=q98\nSIZE_SOL=0.05\nSIZE_MODE=flat\n\
        TAKE_PROFIT=1.3\nSTOP_LOSS=0.8\nTIME_LIMIT_S=120\n\
        BUY_SLIPPAGE_BPS=5000\nTP_SELL_SLIPPAGE_BPS=1500\nRETRY_SELL_SLIPPAGE_BPS=2000\nSL_SELL_ANY_PRICE=1\nCU_LIMIT=130000\n\
        CU_PRICE_MICROLAMPORTS=100000\nTIP_LAMPORTS=10000\nSELL_TIP_LAMPORTS=10000\nHEDGE=1\nMAX_OPEN_POSITIONS=5\nMIN_BALANCE_SOL=0.1\n\
        MAX_SESSION_LOSS_SOL=1.0\nTOO_LATE_SLOTS=4\nSESSION_HOURS=0.0\nRESEND_S=8.0\nSELL_GIVE_UP=30\nRECOUNT_GIVE_UP=3\n\
        VAULT_SWITCH_GIVE_UP=3\nWEATHER_PAUSE=1\nWEATHER_THETA=\nRUG_MEMORY_MIN=0\nRUG_MODEL=0\nFAC_MODEL=0\nSTACK_FP=0\nF1FIX_MODEL=0\n";

    fn load_text(tag: &str, text: &str) -> anyhow::Result<super::Config> {
        let dir = std::env::temp_dir().join(format!("{tag}-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("env");
        std::fs::write(&f, text).unwrap();
        std::fs::set_permissions(&f, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        let r = super::load(&f);
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    #[test]
    fn running_live_fingerprint_unchanged() {
        // this build (rule_pick, fp-replay, keygen --key-file) adds no setting: aiden-live's .env keeps its session
        let c = load_text("live1203", LIVE_1203_ENV).unwrap();
        assert_eq!(c.settings.fingerprint(), "dbcad40668a5d611");
    }

    #[test]
    fn fp_alone_settings() {
        let s = load_text("fplive", FP_ENV).unwrap().settings;
        assert_eq!((s.model.as_str(), s.rule.as_str(), s.size_mode.as_str()), ("fp", "q98", "flat"));
        assert_eq!(s.model_index(), crate::engine::MODEL_NAMES.iter().position(|m| *m == "fp"));
        assert!(s.weather_pause && s.theta_override().is_none(), "the paper's pause with models/meta.json weather_theta");
        assert!(!s.rug_model && !s.fac_model && !s.stack_fp && !s.f1fix_model && s.rug_memory_min == 0);
        assert_eq!((s.take_profit, s.stop_loss, s.time_limit_s), (1.3, 0.8, 120.0));
        assert_eq!((s.max_open_positions, s.max_session_loss_sol), (5, 1.0));
        // flat 0.05 at every margin, no tiers
        for (sc, cut) in [(0.0227, 0.0226), (0.2, 0.0226), (0.03, 0.0)] {
            assert_eq!(s.size_for(sc, cut), 0.05);
        }
        assert_eq!(s.max_size(), 0.05);
        // pick == score >= cut; paused == the engine's paper flag; NaN score never buys
        assert_eq!(s.rule_pick(0.0226, 0.0226, (0.01, 300, false)), (true, false));
        assert_eq!(s.rule_pick(0.02259, 0.0226, (0.01, 300, false)), (false, false));
        assert_eq!(s.rule_pick(0.05, 0.0226, (0.06, 300, true)), (true, true));
        assert_eq!(s.rule_pick(f64::NAN, 0.0226, (0.01, 300, false)).0, false);
        assert_ne!(s.fingerprint(), live_1203().fingerprint());
        // = /root/aiden-bot/.env.fp (`aiden-live --env .env.fp fingerprint`, 3 Dec)
        assert_eq!(s.fingerprint(), "7ef5697d81714be5");
        // aiden-live's f1 rule_pick = its old inline code: WEATHER_PAUSE=0 never pauses
        let live = load_text("live1203b", LIVE_1203_ENV).unwrap().settings;
        assert_eq!(live.rule_pick(0.05, 0.039, (0.2, 300, true)), (true, false));
        assert_eq!(live.rule_pick(0.038, 0.039, (0.2, 300, true)), (false, false));
    }

    /// the trading keys of /root/aiden-bot/.env.whale (aiden-live-whale): FP_ENV's execution keys, the whale rule
    pub(crate) const WHALE_ENV: &str = "WALLET_PUBKEY_EXPECTED=x\nLIVE_MODEL=whale\nLIVE_RULE=q98\nSIZE_SOL=0.03\nSIZE_MODE=flat\n\
        TAKE_PROFIT=1.3\nSTOP_LOSS=0.8\nTIME_LIMIT_S=120\n\
        BUY_SLIPPAGE_BPS=5000\nTP_SELL_SLIPPAGE_BPS=1500\nRETRY_SELL_SLIPPAGE_BPS=2000\nSL_SELL_ANY_PRICE=1\nCU_LIMIT=130000\n\
        CU_PRICE_MICROLAMPORTS=100000\nTIP_LAMPORTS=10000\nSELL_TIP_LAMPORTS=10000\nHEDGE=1\nMAX_OPEN_POSITIONS=5\nMIN_BALANCE_SOL=0.1\n\
        MAX_SESSION_LOSS_SOL=1000\nTOO_LATE_SLOTS=4\nSESSION_HOURS=0.0\nRESEND_S=8.0\nSELL_GIVE_UP=30\nRECOUNT_GIVE_UP=3\n\
        VAULT_SWITCH_GIVE_UP=3\nWEATHER_PAUSE=0\nWEATHER_THETA=\nRUG_MEMORY_MIN=0\nRUG_MODEL=0\nFAC_MODEL=0\nSTACK_FP=0\nF1FIX_MODEL=0\n\
        WHALE_MIN_SOL=15\nWHALE_WINDOW_S=180\nWHALE_MEMORY_MIN=60\nWHALE_MIN_COPIES=1\n";

    #[test]
    fn whale_settings() {
        let s = load_text("whale", WHALE_ENV).unwrap().settings;
        assert_eq!((s.model.as_str(), s.size_mode.as_str(), s.size_sol), ("whale", "flat", 0.03));
        assert_eq!(s.model_index(), crate::engine::MODEL_NAMES.iter().position(|m| *m == "fp"));
        assert!(!s.weather_pause && s.rug_memory_min == 0 && !s.rug_model && !s.fac_model && !s.stack_fp && !s.f1fix_model);
        assert_eq!((s.max_open_positions, s.max_session_loss_sol), (5, 1000.0));
        let r = s.whale_rule();
        assert_eq!((r.min_sol, r.window_s, r.memory_s, r.min_copies), (15.0, 180, 3600, 1));
        assert_eq!(s.size_for(1.0, 1.0), 0.03);
        // the defaults are not serialized: other bots' fingerprints are unchanged (checked above), the whale keys at
        // their defaults = the same fingerprint as without them
        let v = serde_json::to_value(super::Settings::default()).unwrap();
        assert!(v.get("whale_min_sol").is_none() && v.get("whale_memory_min").is_none());
        let bare = load_text("whale2", &WHALE_ENV.replace("WHALE_MIN_SOL=15\nWHALE_WINDOW_S=180\nWHALE_MEMORY_MIN=60\nWHALE_MIN_COPIES=1\n", "")).unwrap();
        assert_eq!(bare.settings.fingerprint(), s.fingerprint());
        assert_ne!(load_text("whale3", &WHALE_ENV.replace("WHALE_MEMORY_MIN=60", "WHALE_MEMORY_MIN=30")).unwrap().settings.fingerprint(), s.fingerprint());
        assert!(load_text("whale4", &WHALE_ENV.replace("WEATHER_PAUSE=0", "WEATHER_PAUSE=1")).is_err());
        assert!(load_text("whale5", &WHALE_ENV.replace("WHALE_MIN_COPIES=1", "WHALE_MIN_COPIES=0")).is_err());
    }

    #[test]
    fn whale_link_settings() {
        let s = load_text("wl0", WHALE_ENV).unwrap().settings;
        assert!(!s.whale_link && s.whale_link_max_age_min == 90);
        // WHALE_LINK=0 / WHALE_LINK_MAX_AGE_MIN=90 written out = the same fingerprint as without them (the running
        // aiden-live-whale's fingerprint is unchanged until WHALE_LINK=1 is appended)
        let z = load_text("wl1", &format!("{WHALE_ENV}WHALE_LINK=0\nWHALE_LINK_MAX_AGE_MIN=90\n")).unwrap().settings;
        assert_eq!(z.fingerprint(), s.fingerprint());
        let on = load_text("wl2", &format!("{WHALE_ENV}WHALE_LINK=1\n")).unwrap();
        assert!(on.settings.whale_link);
        assert_ne!(on.settings.fingerprint(), s.fingerprint());
        assert_eq!(on.paths.whale_links, std::path::PathBuf::from("/root/aiden-bot/data-whale-links/links.bin"));
        let p = load_text("wl3", &format!("{WHALE_ENV}WHALE_LINK=1\nWHALE_LINK_FILE=/tmp/x.bin\n")).unwrap();
        assert_eq!((p.paths.whale_links.to_str().unwrap(), p.settings.fingerprint()), ("/tmp/x.bin", on.settings.fingerprint()));
        assert_ne!(load_text("wl4", &format!("{WHALE_ENV}WHALE_LINK=1\nWHALE_LINK_MAX_AGE_MIN=30\n")).unwrap().settings.fingerprint(),
                   on.settings.fingerprint());
        assert!(load_text("wl5", &format!("{WHALE_ENV}WHALE_LINK_MAX_AGE_MIN=0\n")).is_err());
        assert!(load_text("wl6", &format!("{}WHALE_LINK=1\n", WHALE_ENV.replace("LIVE_MODEL=whale", "LIVE_MODEL=fp"))).is_err(),
                "WHALE_LINK=1 needs LIVE_MODEL=whale");
    }

    #[test]
    fn whale_min_prior_buys_settings() {
        let s = load_text("wk0", WHALE_ENV).unwrap();
        assert_eq!((s.settings.whale_min_prior_buys, s.settings.whale_rule().min_prior_buys), (1, 1));
        assert!(s.paths.whale_events.ends_with("whale_events.jsonl"), "default: DATA_DIR/whale_events.jsonl");
        assert_eq!(s.paths.whale_events, s.paths.data.join("whale_events.jsonl"));
        // =1 written out (and an events file path) = the same fingerprint as without them (aiden-live-whale unchanged)
        let z = load_text("wk1", &format!("{WHALE_ENV}WHALE_MIN_PRIOR_BUYS=1\nWHALE_EVENTS_FILE=/tmp/w.jsonl\n")).unwrap();
        assert_eq!(z.settings.fingerprint(), s.settings.fingerprint());
        assert_eq!(z.paths.whale_events, std::path::PathBuf::from("/tmp/w.jsonl"));
        assert!(!serde_json::to_string(&s.settings).unwrap().contains("prior"));
        let k = load_text("wk2", &format!("{WHALE_ENV}WHALE_MIN_PRIOR_BUYS=3\n")).unwrap();
        assert_eq!((k.settings.whale_min_prior_buys, k.settings.whale_rule().min_prior_buys), (3, 3));
        assert_ne!(k.settings.fingerprint(), s.settings.fingerprint());
        assert!(super::describe(&k).contains("WHALE_MIN_PRIOR_BUYS=3"));
        assert!(load_text("wk3", &format!("{WHALE_ENV}WHALE_MIN_PRIOR_BUYS=0\n")).is_err());
        assert!(load_text("wk4", &format!("{}WHALE_MIN_PRIOR_BUYS=3\n", WHALE_ENV.replace("LIVE_MODEL=whale", "LIVE_MODEL=fp"))).is_err());
    }

    #[test]
    fn env_example_has_every_key() {
        let ex = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/.env.example")).unwrap();
        let keys: Vec<&str> = ex.lines().filter_map(|l| l.trim().split_once('=').map(|x| x.0.trim())).filter(|k| !k.starts_with('#')).collect();
        for (k, _, _) in super::KEYS.iter() {
            assert!(keys.contains(k), ".env.example lacks {k}");
        }
        assert!(ex.contains("F1FIX_FIXED_CUT=0\n"));
    }

    #[test]
    fn stack_fp_rule() {
        use super::Settings as S;
        assert!(S::stack_fp_pick(0.0201, 0.0200).is_ok());
        assert!(S::stack_fp_pick(0.0200, 0.0200).is_ok()); // >= as eval.py
        assert!(S::stack_fp_pick(0.0199, 0.0200).is_err());
        // fails closed
        assert!(S::stack_fp_pick(f64::NAN, 0.02).is_err());
        assert!(S::stack_fp_pick(0.5, f64::NAN).is_err());
        assert!(S::stack_fp_pick(f64::INFINITY, 0.02).is_err());
    }

    #[test]
    fn stack_fp_env_keys() {
        let dir = std::env::temp_dir().join(format!("stackfp-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("env");
        let base = "WALLET_PUBKEY_EXPECTED=x\nLIVE_MODEL=f1\n";
        let load = |extra: &str| {
            std::fs::write(&f, format!("{base}{extra}")).unwrap();
            std::fs::set_permissions(&f, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
            super::load(&f)
        };
        let fp0 = load("").unwrap().settings.fingerprint();
        assert_eq!(load("STACK_FP=0\nSTACK_FP_SIZE_SOL=0.0425\n").unwrap().settings.fingerprint(), fp0);
        let on = load("STACK_FP=1\n").unwrap().settings;
        assert!(on.stack_fp && on.stack_fp_size_sol == 0.0425 && on.fingerprint() != fp0);
        assert!(load("STACK_FP=1\nSTACK_FP_SIZE_SOL=0\n").is_err());
        assert!(load("STACK_FP=2\n").is_err());
        std::fs::write(&f, "WALLET_PUBKEY_EXPECTED=x\nSTACK_FP=1\n").unwrap();
        assert!(super::load(&f).is_err(), "STACK_FP needs LIVE_MODEL=f1");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keys_cover_every_field() {
        let s = serde_json::to_value(super::Settings::default()).unwrap();
        let o = serde_json::to_value(super::Options::default()).unwrap();
        let mut s = s;
        for k in ["size_mode", "size_tier_edges", "size_tier_mult", "rug_model", "rug_model_threshold", "fac_model", "fac_model_threshold",
                  "stack_fp", "stack_fp_size_sol", "f1fix_model", "f1fix_fixed_cut",
                  "whale_min_sol", "whale_window_s", "whale_memory_min", "whale_min_copies", "whale_link", "whale_link_max_age_min",
                  "whale_min_prior_buys"] {
            s[k] = serde_json::json!("");
        }
        for f in s.as_object().unwrap().keys() {
            assert!(super::KEYS.iter().any(|k| k.1 == 's' && k.2 == f), "settings.{f} has no .env key");
        }
        for f in o.as_object().unwrap().keys() {
            assert!(super::KEYS.iter().any(|k| k.1 == 'o' && k.2 == f), "options.{f} has no .env key");
        }
    }
}
