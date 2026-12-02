//! What a transaction needs from Solana and nothing more: program-derived addresses, a version-0 message (no lookup
//! tables), its signature and wire bytes, and the wallet's key file (Solana CLI format: a JSON array of 64 bytes).
//! Layout modelled on skadoosh's engine (checked there against solders and mainnet's simulateTransaction).

use ed25519_dalek::{Signer, SigningKey};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;

pub type Pubkey = [u8; 32];

pub fn key(s: &str) -> Pubkey {
    crate::events::from_b58(s).unwrap_or_else(|| panic!("bad address {s}"))
}

pub fn b58(k: &Pubkey) -> String {
    bs58::encode(k).into_string()
}

/// `find_program_address`: the first bump from 255 down whose hash is off the ed25519 curve.
pub fn pda(seeds: &[&[u8]], program: &Pubkey) -> Pubkey {
    for bump in (0..=255u8).rev() {
        let mut h = Sha256::new();
        for s in seeds {
            h.update(s);
        }
        h.update([bump]);
        h.update(program);
        h.update(b"ProgramDerivedAddress");
        let out: [u8; 32] = h.finalize().into();
        if curve25519_dalek::edwards::CompressedEdwardsY(out).decompress().is_none() {
            return out;
        }
    }
    panic!("no program address");
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meta {
    pub key: Pubkey,
    pub signer: bool,
    pub writable: bool,
}

pub fn w(key: Pubkey) -> Meta {
    Meta { key, signer: false, writable: true }
}

pub fn r(key: Pubkey) -> Meta {
    Meta { key, signer: false, writable: false }
}

pub fn signer_w(key: Pubkey) -> Meta {
    Meta { key, signer: true, writable: true }
}

#[derive(Clone, Debug)]
pub struct Ix {
    pub program: Pubkey,
    pub accounts: Vec<Meta>,
    pub data: Vec<u8>,
}

fn short_vec(out: &mut Vec<u8>, mut n: usize) {
    loop {
        let mut b = (n & 0x7f) as u8;
        n >>= 7;
        if n != 0 {
            b |= 0x80;
        }
        out.push(b);
        if n == 0 {
            break;
        }
    }
}

/// A version-0 message: accounts signers first (the payer first of all), writable before read-only in each half,
/// first-appearance order within a class.
pub fn message(payer: &Pubkey, ixs: &[Ix], blockhash: &[u8; 32]) -> Vec<u8> {
    let mut keys: Vec<Meta> = vec![Meta { key: *payer, signer: true, writable: true }];
    let add = |m: Meta, keys: &mut Vec<Meta>| match keys.iter_mut().find(|k| k.key == m.key) {
        Some(k) => {
            k.signer |= m.signer;
            k.writable |= m.writable;
        }
        None => keys.push(m),
    };
    for ix in ixs {
        for a in &ix.accounts {
            add(*a, &mut keys);
        }
        add(r(ix.program), &mut keys);
    }
    let class = |m: &Meta| match (m.signer, m.writable) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (false, false) => 3,
    };
    keys.sort_by_key(class);
    let signers = keys.iter().filter(|k| k.signer).count();
    let ro_signed = keys.iter().filter(|k| k.signer && !k.writable).count();
    let ro_unsigned = keys.iter().filter(|k| !k.signer && !k.writable).count();
    let index = |k: &Pubkey| keys.iter().position(|m| &m.key == k).unwrap() as u8;
    let mut out = Vec::with_capacity(1024);
    out.push(0x80);
    out.extend([signers as u8, ro_signed as u8, ro_unsigned as u8]);
    short_vec(&mut out, keys.len());
    for k in &keys {
        out.extend_from_slice(&k.key);
    }
    out.extend_from_slice(blockhash);
    short_vec(&mut out, ixs.len());
    for ix in ixs {
        out.push(index(&ix.program));
        short_vec(&mut out, ix.accounts.len());
        for a in &ix.accounts {
            out.push(index(&a.key));
        }
        short_vec(&mut out, ix.data.len());
        out.extend_from_slice(&ix.data);
    }
    short_vec(&mut out, 0);
    out
}

/// Wire bytes of a one-signer transaction and its signature.
pub fn sign(message: &[u8], key: &SigningKey) -> (Vec<u8>, [u8; 64]) {
    let sig = key.sign(message).to_bytes();
    let mut tx = Vec::with_capacity(1 + 64 + message.len());
    short_vec(&mut tx, 1);
    tx.extend_from_slice(&sig);
    tx.extend_from_slice(message);
    (tx, sig)
}

/// The same message with an all-zero signature (shadow simulations: sigVerify off, a payer that isn't ours).
pub fn unsigned(message: &[u8]) -> Vec<u8> {
    let mut tx = Vec::with_capacity(1 + 64 + message.len());
    short_vec(&mut tx, 1);
    tx.extend_from_slice(&[0u8; 64]);
    tx.extend_from_slice(message);
    tx
}

pub fn pubkey_of(key: &SigningKey) -> Pubkey {
    key.verifying_key().to_bytes()
}

/// Loads the wallet key: refuses a file (or directory) readable by others, a malformed file, or a key whose public
/// half isn't `expected` (WALLET_PUBKEY_EXPECTED). The secret never leaves this function except as the SigningKey.
pub fn load_wallet(key_file: &Path, expected: &str) -> anyhow::Result<SigningKey> {
    let meta = std::fs::metadata(key_file).map_err(|e| anyhow::anyhow!("{}: {e}", key_file.display()))?;
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        anyhow::bail!("{} has mode {mode:o}; the key file must be mode 600 (chmod 600 it)", key_file.display());
    }
    if let Some(dir) = key_file.parent() {
        let dmode = std::fs::metadata(dir)?.permissions().mode() & 0o777;
        if dmode & 0o077 != 0 {
            anyhow::bail!("{} has mode {dmode:o}; the secrets directory must be mode 700", dir.display());
        }
    }
    let mut text = String::new();
    std::fs::File::open(key_file)?.read_to_string(&mut text)?;
    let bytes: Vec<u8> = serde_json::from_str::<Vec<u8>>(text.trim()).map_err(|_| anyhow::anyhow!("{}: not a Solana key file (a JSON array of 64 numbers)", key_file.display()))?;
    text.clear();
    if bytes.len() != 64 {
        anyhow::bail!("{}: {} bytes, a Solana key file holds 64", key_file.display(), bytes.len());
    }
    let seed: [u8; 32] = bytes[..32].try_into()?;
    let key = SigningKey::from_bytes(&seed);
    if bytes[32..] != key.verifying_key().to_bytes() {
        anyhow::bail!("{}: its public half doesn't match its secret", key_file.display());
    }
    let have = b58(&pubkey_of(&key));
    if expected.trim() != have {
        anyhow::bail!("the key file's public key {have} is not WALLET_PUBKEY_EXPECTED ({})", expected.trim());
    }
    Ok(key)
}

/// A fresh keypair from the kernel's random source, written as a Solana CLI key file (mode 600, in a mode-700
/// directory, never overwriting), and its public key beside it. Returns the public key only.
pub fn keygen(key_file: &Path, pubkey_file: &Path) -> anyhow::Result<String> {
    if key_file.exists() {
        anyhow::bail!("{} exists already: not overwritten", key_file.display());
    }
    if let Some(dir) = key_file.parent() {
        std::fs::create_dir_all(dir)?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    let mut seed = [0u8; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut seed)?;
    let key = SigningKey::from_bytes(&seed);
    let mut all = seed.to_vec();
    all.extend_from_slice(&key.verifying_key().to_bytes());
    let mut text = serde_json::to_string(&all)?;
    seed.fill(0);
    all.fill(0);
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(key_file)?;
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    // zero the buffer
    unsafe { text.as_bytes_mut().fill(0) };
    std::fs::set_permissions(key_file, std::fs::Permissions::from_mode(0o600))?;
    let pk = b58(&key.verifying_key().to_bytes());
    std::fs::write(pubkey_file, format!("{pk}\n"))?;
    Ok(pk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdas_known() {
        let pump = key("6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P");
        assert_eq!(b58(&pda(&[b"global"], &pump)), "4wTV1YmiEkRvAtNtsSGPtUrqRYQMe5SKy2uB4Jjaxnjf");
        assert_eq!(b58(&pda(&[b"__event_authority"], &pump)), "Ce6TQqeHC9p8KetsN6JsjHK7UTZk7nasjjnr7XxXp9F1");
        let fees = key("pfeeUxB6jkeY1Hxd7CsFCAjcbHA9rWtchMGdZ6VojVZ");
        assert_eq!(b58(&pda(&[b"fee_config", &pump], &fees)), "8Wf5TiAheLUqBrKXeYg2JtAFFMWtKdG2BSFgqUcPVwTt");
    }

    #[test]
    fn short_vec_encoding() {
        let mut v = Vec::new();
        short_vec(&mut v, 0x3fff);
        assert_eq!(v, [0xff, 0x7f]);
    }
}
