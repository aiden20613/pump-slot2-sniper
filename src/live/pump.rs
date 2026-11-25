//! pump.fun's buy and sale instructions, per the IDL (/root/pumpbot/idl/pump_fun.json) and the seniors' live
//! engines: `buy_exact_sol_in` takes 16 named accounts and `sell` 14, in different orders (token program and creator
//! vault swap places), then two remaining accounts the IDL doesn't list: the coin's bonding-curve-v2 PDA (read-only)
//! and a buyback fee recipient (writable). The creator vault follows the curve's creator *now* (the TradeEvent's
//! `creator`), which changes when a coin's creator fees get shared (`sharing_config`).

use std::sync::LazyLock;

use crate::sol::{Ix, Meta, Pubkey, key, pda, r, signer_w, w};

pub struct Programs {
    pub pump: Pubkey,
    pub fees: Pubkey,
    pub system: Pubkey,
    pub token: Pubkey,
    pub token_2022: Pubkey,
    pub ata: Pubkey,
    pub compute_budget: Pubkey,
    pub global: Pubkey,
    pub event_authority: Pubkey,
    pub global_volume: Pubkey,
    pub fee_config: Pubkey,
    pub fee_recipients: Vec<Pubkey>,
    pub buyback_recipients: Vec<Pubkey>,
    pub sender_tips: Vec<Pubkey>,
}

pub static P: LazyLock<Programs> = LazyLock::new(|| {
    let pump = key("6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P");
    let fees = key("pfeeUxB6jkeY1Hxd7CsFCAjcbHA9rWtchMGdZ6VojVZ");
    Programs {
        pump,
        fees,
        system: [0; 32],
        token: key("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"),
        token_2022: key("TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"),
        ata: key("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL"),
        compute_budget: key("ComputeBudget111111111111111111111111111111"),
        global: pda(&[b"global"], &pump),
        event_authority: pda(&[b"__event_authority"], &pump),
        global_volume: pda(&[b"global_volume_accumulator"], &pump),
        fee_config: pda(&[b"fee_config", &pump], &fees),
        // pump.fun Global's fee recipients (any one of them): Global.fee_recipient (offset 41) + fee_recipients[7]
        // (offset 162). pump.fun rotated all 8 on 25 Nov ~21:08 UTC (old ones now fail 6000 NotAuthorized);
        // check with research tool scratch/fee_probe2.py / `aiden-live` startup log if buys start failing 6000.
        fee_recipients: [
            "2aSWZ3QXsNLVVBr1UB1HxSw7sqMRR2pv2qa5ohsTi5Gp", "3Mqk6qHEj7r3TFNFYjCP85a5venbp2mefYQTSKVVchBC",
            "A3cm36KqisUXVTSRCK6VQ7kvXLene4gsbQedhcd5MujQ", "BWNNnhN6id5j71h5wfkzmXjnV2fgF9zA61FqGJJjnakw",
            "DrcDxWxLi3i7Yd7cTyCyd44DE7pwS9BvFxSsPx1c7XTv", "EAN7utdjyxhKVaqA69DRyxW5ffBhnidRZfifmfhwUgPm",
            "Eh7hTLi6iMbT55jAEYVgtN5QaSb6z9Ytzwxs2LGG5qg4", "Fso3Ggq2Um1pQT6Uzq8wDicgRh62vANYZUT8uqJd2fXh",
        ]
        .map(key)
        .to_vec(),
        // the buyback fee recipients (the trade's last remaining account)
        buyback_recipients: [
            "5YxQFdt3Tr9zJLvkFccqXVUwhdTWJQc1fFg2YPbxvxeD", "9M4giFFMxmFGXtc3feFzRai56WbBqehoSeRE5GK7gf7",
            "GXPFM2caqTtQYC2cJ5yJRi9VDkpsYZXzYdwYpGnLmtDL", "3BpXnfJaUTiwXnJNe7Ej1rcbzqTTQUvLShZaWazebsVR",
            "5cjcW9wExnJJiqgLjq7DEG75Pm6JBgE1hNv4B2vHXUW6", "EHAAiTxcdDwQ3U4bU6YcMsQGaekdzLS3B5SmYo46kJtL",
            "5eHhjP8JaYkz83CWwvGU2uMUXefd3AazWGx4gpcuEEYD", "A7hAgCzFw14fejgCp387JUJRMNyz4j89JKnhtKU8piqW",
        ]
        .map(key)
        .to_vec(),
        // Helius Sender's tip accounts
        sender_tips: [
            "4ACfpUFoaSD9bfPdeu6DBt89gB6ENTeHBXCAi87NhDEE", "D2L6yPZ2FmmmTKPgzaMKdhu6EWZcTpLy1Vhx8uvZe7NZ",
            "9bnz4RShgq1hAnLnZbP8kbgBg1kEmcJBYQq3gQbmnSta", "5VY91ws6B2hMmBFRsXkoAAdsPHBJwRfBht4DXox3xkwn",
            "2nyhqdwKcJZR2vcqCyrYsaPVdAnFoJjiksCXJ7hfEYgD", "2q5pghRs6arqVjRvT5gfgWfWcHWmw1ZuCzphgd5KfWGJ",
            "wyvPkWjVZz1M8fHQnMMCDTQDbkManefNNhweYk5WkcF", "3KCKozbAaF75qEU33jtzozcJ29yJuaLJTy2jFdzUY8bT",
            "4vieeGHPYPG2MmyPRcYjdiDmmhN3ww7hsFNap8pVN3Ey", "4TQLFNWK8AovT1gFvda5jfw2oJeRMKEmw7aH6MGBJ3or",
        ]
        .map(key)
        .to_vec(),
    }
});

pub const IX_BUY_EXACT_SOL_IN: [u8; 8] = [56, 252, 116, 8, 158, 223, 205, 95];
pub const IX_SELL: [u8; 8] = [51, 230, 133, 164, 1, 127, 131, 173];
const ACC_CURVE: [u8; 8] = [23, 183, 248, 55, 96, 216, 172, 96];
const BPS: u128 = 10_000;
pub const MAX_SLIPPAGE_BPS: u64 = 5_000;

pub fn bonding_curve(mint: &Pubkey) -> Pubkey {
    pda(&[b"bonding-curve", mint], &P.pump)
}

pub fn ata(owner: &Pubkey, mint: &Pubkey, token_program: &Pubkey) -> Pubkey {
    pda(&[owner, token_program, mint], &P.ata)
}

pub fn sharing_config(mint: &Pubkey) -> Pubkey {
    pda(&[b"sharing-config", mint], &P.fees)
}

pub fn creator_vault(creator: &Pubkey) -> Pubkey {
    pda(&[b"creator-vault", creator], &P.pump)
}

pub fn user_volume(user: &Pubkey) -> Pubkey {
    pda(&[b"user_volume_accumulator", user], &P.pump)
}

/// Every per-coin, per-user address a buy or sale needs (derived once per coin and user: each PDA costs µs).
#[derive(Clone, Debug)]
pub struct Addresses {
    pub mint: Pubkey,
    pub token_program: Pubkey,
    pub curve: Pubkey,
    pub curve_v2: Pubkey,
    pub curve_ata: Pubkey,
    pub user: Pubkey,
    pub user_ata: Pubkey,
    pub user_volume: Pubkey,
}

impl Addresses {
    pub fn new(mint: &Pubkey, token_program: &Pubkey, user: &Pubkey, volume: Option<&Pubkey>) -> Addresses {
        let curve = bonding_curve(mint);
        Addresses {
            mint: *mint,
            token_program: *token_program,
            curve,
            curve_v2: pda(&[b"bonding-curve-v2", mint], &P.pump),
            curve_ata: ata(&curve, mint, token_program),
            user: *user,
            user_ata: ata(user, mint, token_program),
            user_volume: volume.copied().unwrap_or_else(|| user_volume(user)),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Curve {
    pub vsr: u64,
    pub vtr: u64,
    pub rsr: u64,
    pub rtr: u64,
    pub fee_bps: u64,
    pub creator_fee_bps: u64,
}

impl Curve {
    pub fn price(&self) -> f64 {
        self.vsr as f64 / self.vtr.max(1) as f64
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BuyQuote {
    pub tokens_out: u64,
    pub min_tokens_out: u64,
}

/// `buy_exact_sol_in` with `spend` lamports, fees included: the largest net amount whose fees still fit.
pub fn buy_quote(c: &Curve, spend: u64, slippage_bps: u64) -> Option<BuyQuote> {
    if slippage_bps > MAX_SLIPPAGE_BPS {
        return None;
    }
    let bps = (c.fee_bps + c.creator_fee_bps) as u128;
    let net = spend as u128 * BPS / (BPS + bps);
    let tokens = (net * c.vtr as u128 / (c.vsr as u128 + net)).min(c.rtr as u128) as u64;
    if tokens == 0 {
        return None;
    }
    Some(BuyQuote { tokens_out: tokens, min_tokens_out: (tokens as u128 * (BPS - slippage_bps as u128) / BPS) as u64 })
}

/// The curve after a buy of `tokens` for `net` lamports into it (the dry run's hypothetical fill).
pub fn after_buy(c: &Curve, spend: u64, tokens: u64) -> Curve {
    let bps = (c.fee_bps + c.creator_fee_bps) as u128;
    let net = (spend as u128 * BPS / (BPS + bps)) as u64;
    Curve { vsr: c.vsr + net, vtr: c.vtr - tokens, rsr: c.rsr + net, rtr: c.rtr.saturating_sub(tokens), ..*c }
}

#[derive(Clone, Copy, Debug)]
pub struct SellQuote {
    pub sol_out_net: u64,
    pub min_sol_output: u64,
}

pub fn sell_quote(c: &Curve, tokens: u64, slippage_bps: u64) -> SellQuote {
    let slippage_bps = slippage_bps.min(MAX_SLIPPAGE_BPS);
    let gross = tokens as u128 * c.vsr as u128 / (c.vtr as u128 + tokens as u128);
    let net = gross - gross * c.fee_bps as u128 / BPS - gross * c.creator_fee_bps as u128 / BPS;
    SellQuote { sol_out_net: net as u64, min_sol_output: (net * (BPS - slippage_bps as u128) / BPS) as u64 }
}

pub fn compute_limit(units: u32) -> Ix {
    let mut data = vec![2];
    data.extend(units.to_le_bytes());
    Ix { program: P.compute_budget, accounts: vec![], data }
}

pub fn compute_price(micro_lamports: u64) -> Ix {
    let mut data = vec![3];
    data.extend(micro_lamports.to_le_bytes());
    Ix { program: P.compute_budget, accounts: vec![], data }
}

/// A plain SOL transfer (Sender's tip).
pub fn transfer(from: &Pubkey, to: &Pubkey, lamports: u64) -> Ix {
    let mut data = 2u32.to_le_bytes().to_vec();
    data.extend(lamports.to_le_bytes());
    Ix { program: P.system, accounts: vec![signer_w(*from), w(*to)], data }
}

/// The user's token account for the coin, under the coin's token program (Token-2022 aware). `idempotent` (the
/// buy's): no error if it exists. The hedge uses the plain Create, which fails once the buy's account exists, so only
/// one of the two buys can land.
pub fn create_ata(a: &Addresses, idempotent: bool) -> Ix {
    Ix {
        program: P.ata,
        accounts: vec![signer_w(a.user), w(a.user_ata), r(a.user), r(a.mint), r(P.system), r(a.token_program)],
        data: vec![idempotent as u8],
    }
}

fn trade_metas(a: &Addresses, vault: &Pubkey, fee: &Pubkey, buy: bool) -> Vec<Meta> {
    let mut m = vec![r(P.global), w(*fee), r(a.mint), w(a.curve), w(a.curve_ata), w(a.user_ata), signer_w(a.user), r(P.system)];
    if buy {
        m.extend([r(a.token_program), w(*vault), r(P.event_authority), r(P.pump), r(P.global_volume), w(a.user_volume),
                  r(P.fee_config), r(P.fees)]);
    } else {
        m.extend([w(*vault), r(a.token_program), r(P.event_authority), r(P.pump), r(P.fee_config), r(P.fees)]);
    }
    m
}

/// IDL account names, in order, for `validate` (buy_exact_sol_in: 16 + 2 remaining; sell: 14 + 2 remaining).
pub const BUY_NAMES: [&str; 18] = ["global", "fee_recipient", "mint", "bonding_curve", "associated_bonding_curve",
    "associated_user", "user", "system_program", "token_program", "creator_vault", "event_authority", "program",
    "global_volume_accumulator", "user_volume_accumulator", "fee_config", "fee_program", "(bonding_curve_v2)", "(buyback_fee_recipient)"];
pub const SELL_NAMES: [&str; 16] = ["global", "fee_recipient", "mint", "bonding_curve", "associated_bonding_curve",
    "associated_user", "user", "system_program", "creator_vault", "token_program", "event_authority", "program",
    "fee_config", "fee_program", "(bonding_curve_v2)", "(buyback_fee_recipient)"];

/// `vault`: the creator vault of the curve's creator now.
pub fn buy_exact_sol_in(a: &Addresses, vault: &Pubkey, fee: &Pubkey, buyback: &Pubkey, spend: u64, q: &BuyQuote) -> Ix {
    let mut data = IX_BUY_EXACT_SOL_IN.to_vec();
    data.extend(spend.to_le_bytes());
    data.extend(q.min_tokens_out.to_le_bytes());
    data.push(1); // track_volume: OptionBool(true)
    let mut accounts = trade_metas(a, vault, fee, true);
    accounts.extend([r(a.curve_v2), w(*buyback)]);
    Ix { program: P.pump, accounts, data }
}

pub fn sell(a: &Addresses, vault: &Pubkey, fee: &Pubkey, buyback: &Pubkey, tokens: u64, min_sol_output: u64) -> Ix {
    let mut data = IX_SELL.to_vec();
    data.extend(tokens.to_le_bytes());
    data.extend(min_sol_output.to_le_bytes());
    let mut accounts = trade_metas(a, vault, fee, false);
    accounts.extend([r(a.curve_v2), w(*buyback)]);
    Ix { program: P.pump, accounts, data }
}

/// SPL CloseAccount (9) under the coin's token program: the token account's rent comes back after a full sale.
pub fn close_account(a: &Addresses) -> Ix {
    Ix {
        program: a.token_program,
        accounts: vec![w(a.user_ata), w(a.user), Meta { key: a.user, signer: true, writable: false }],
        data: vec![9],
    }
}

/// A coin's `BondingCurve` account (the read-back fallback when the stream has no trade of it).
#[derive(Clone, Copy, Debug)]
pub struct CurveAccount {
    pub vtr: u64,
    pub vsr: u64,
    pub rtr: u64,
    pub rsr: u64,
    pub complete: bool,
    pub creator: Pubkey,
}

pub fn decode_curve(d: &[u8]) -> Option<CurveAccount> {
    if d.get(..8)? != ACC_CURVE {
        return None;
    }
    let u = |o: usize| d.get(o..o + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    Some(CurveAccount {
        vtr: u(8)?,
        vsr: u(16)?,
        rtr: u(24)?,
        rsr: u(32)?,
        complete: *d.get(48)? != 0,
        creator: d.get(49..81)?.try_into().ok()?,
    })
}

/// Checks an instruction's accounts against the IDL's: count, the fixed addresses, the PDAs (derived again here),
/// the signer / writable flags. Returns the problems found (empty: the layout is right).
pub fn validate(ix: &Ix, a: &Addresses, vault_creator: &Pubkey, buy: bool) -> Vec<String> {
    let mut bad = Vec::new();
    let names: &[&str] = if buy { &BUY_NAMES } else { &SELL_NAMES };
    if ix.program != P.pump {
        bad.push("program is not pump.fun".into());
    }
    if ix.accounts.len() != names.len() {
        bad.push(format!("{} accounts, want {}", ix.accounts.len(), names.len()));
        return bad;
    }
    let disc: &[u8] = if buy { &IX_BUY_EXACT_SOL_IN } else { &IX_SELL };
    if ix.data.get(..8) != Some(disc) {
        bad.push("wrong discriminator".into());
    }
    if ix.data.len() != if buy { 25 } else { 24 } {
        bad.push(format!("data {} bytes", ix.data.len()));
    }
    let want = |n: &str| -> Option<(Pubkey, bool, bool)> {
        Some(match n {
            "global" => (pda(&[b"global"], &P.pump), false, false),
            "mint" => (a.mint, false, false),
            "bonding_curve" => (pda(&[b"bonding-curve", &a.mint], &P.pump), false, true),
            "associated_bonding_curve" => (pda(&[&pda(&[b"bonding-curve", &a.mint], &P.pump), &a.token_program, &a.mint], &P.ata), false, true),
            "associated_user" => (pda(&[&a.user, &a.token_program, &a.mint], &P.ata), false, true),
            "user" => (a.user, true, true),
            "system_program" => ([0; 32], false, false),
            "token_program" => (a.token_program, false, false),
            "creator_vault" => (pda(&[b"creator-vault", vault_creator], &P.pump), false, true),
            "event_authority" => (pda(&[b"__event_authority"], &P.pump), false, false),
            "program" => (P.pump, false, false),
            "global_volume_accumulator" => (pda(&[b"global_volume_accumulator"], &P.pump), false, false),
            "user_volume_accumulator" => (pda(&[b"user_volume_accumulator", &a.user], &P.pump), false, true),
            "fee_config" => (pda(&[b"fee_config", &P.pump], &P.fees), false, false),
            "fee_program" => (P.fees, false, false),
            "(bonding_curve_v2)" => (pda(&[b"bonding-curve-v2", &a.mint], &P.pump), false, false),
            _ => return None,
        })
    };
    for (i, n) in names.iter().enumerate() {
        let m = &ix.accounts[i];
        match want(n) {
            Some((k, s, wr)) => {
                if m.key != k || m.signer != s || m.writable != wr {
                    bad.push(format!("account {i} ({n}) differs"));
                }
            }
            None => {
                let ok = match *n {
                    "fee_recipient" => P.fee_recipients.contains(&m.key) && m.writable,
                    "(buyback_fee_recipient)" => P.buyback_recipients.contains(&m.key) && m.writable,
                    _ => false,
                };
                if !ok {
                    bad.push(format!("account {i} ({n}) differs"));
                }
            }
        }
    }
    if a.token_program != P.token && a.token_program != P.token_2022 {
        bad.push("token program is neither Token nor Token-2022".into());
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sol::b58;

    fn same(ix: &Ix, want: &serde_json::Value) {
        assert_eq!(b58(&ix.program), want["program"].as_str().unwrap());
        let accounts: Vec<(String, bool, bool)> = ix.accounts.iter().map(|m| (b58(&m.key), m.signer, m.writable)).collect();
        let expected: Vec<(String, bool, bool)> = serde_json::from_value(want["accounts"].clone()).unwrap();
        assert_eq!(accounts, expected);
        let data: String = ix.data.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(data, want["data"].as_str().unwrap());
    }

    /// Byte for byte against pumpbot's builder output (the fixture skadoosh's engine checks against), if present.
    #[test]
    fn instructions_as_pumpbot() {
        let Ok(text) = std::fs::read_to_string("/root/skadoosh-pump/engine/testdata/pump_ix.json") else { return };
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mint = key("DoshbxmG3xzvYbkYopLRAVTmYomJWrQhB5CzCCSHpump");
        let creator = key("9MsrGFJqAD1JmQCfTR86XfLMsLFKFGTsUQFCLRoykZZf");
        let user = key("5tJ45yYXqCG2D2jScKukB3kt3isbaFdpAFFdrUaPTKTT");
        let fee = key("62qc2CNXwrYqQScmEdiZFFAnJR262PxWEuNQtxfafNgV");
        let buyback = key("5YxQFdt3Tr9zJLvkFccqXVUwhdTWJQc1fFg2YPbxvxeD");
        let c = Curve { vsr: 32_123_456_789, vtr: 1_002_345_678_901_234, rsr: 2_123_456_789, rtr: 722_345_678_901_234,
                        fee_bps: 95, creator_fee_bps: 30 };
        let a = Addresses::new(&mint, &P.token_2022, &user, None);
        let bq = buy_quote(&c, 200_000_000, 1500).unwrap();
        assert_eq!((bq.tokens_out, bq.min_tokens_out), (v["buy_tokens"].as_u64().unwrap(), v["buy_min"].as_u64().unwrap()));
        let sq = sell_quote(&c, 5_432_100_000_000, 2000);
        assert_eq!((sq.sol_out_net, sq.min_sol_output), (v["sell_net"].as_u64().unwrap(), v["sell_min"].as_u64().unwrap()));
        let vault = creator_vault(&creator);
        let b = buy_exact_sol_in(&a, &vault, &fee, &buyback, 200_000_000, &bq);
        same(&b, &v["buy"]);
        // (the fixture predates pump.fun's 25 Nov fee-recipient rotation: validate with a current recipient)
        let fee = P.fee_recipients[0];
        let b = buy_exact_sol_in(&a, &vault, &fee, &buyback, 200_000_000, &bq);
        assert!(validate(&b, &a, &creator, true).is_empty());
        let old_fee = key("62qc2CNXwrYqQScmEdiZFFAnJR262PxWEuNQtxfafNgV");
        let s = sell(&a, &vault, &old_fee, &buyback, 5_432_100_000_000, sq.min_sol_output);
        same(&s, &v["sell"]);
        let s = sell(&a, &vault, &fee, &buyback, 5_432_100_000_000, sq.min_sol_output);
        assert!(validate(&s, &a, &creator, false).is_empty());
        same(&close_account(&a), &v["close"]);
        same(&create_ata(&a, true), &v["ata"]);
    }
}
