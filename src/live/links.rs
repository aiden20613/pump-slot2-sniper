//! WHALE_LINK (research/walletlink/pit 'c2'): buy a whale-rule signal only if the launch's creator or a slot 0-1 buyer is
//! in the wallet cluster of a TRIGGERING whale (any whale of the earlier same-dev4 copies, whale.rs Hit::trig).
//!
//! The clusters come from the sidecar tools/whale_links.py as a binary LINK FILE (atomically replaced):
//!   b"WLNK0001", built_at i64, data_until i64, n_whales u32, n_edges u32,
//!   n_whales x (whale key 32, known i64)                     known = the whale's first >= 15 SOL non-creator buy
//!   n_edges  x (wallet key 32, whale index u32, at i64, union_at i64)
//!   b"END!"
//! An edge = a strict strong link (cosign, paid_by, sol_in/out >= 0.05, close_in, rent_to, airdrop_fp) found in the whale's
//! history, usable from `at` = max(tx time, whale known) (strictly before the launch's create time, as pit_bt.py's
//! `ev[e][0] < t`). `union_at` = from when the wallet joins the union-find with the whale (pit_bt.py unions a cluster wallet
//! only when it is a launch participant or a whale; i64::MAX = never). Whales are active wallets of their own cluster from
//! `known`.
//!
//! pit_bt.py at launch i (time t = create time): linked when a participant u has an active edge; c2 when one of u's roots
//! equals the root of a triggering whale. Here: OK iff some participant u has an active edge (w', u) with root(w') ==
//! root(trigger whale) (u's own root equals root(w') once u is unioned, so this is the same test, and it also holds for a
//! wallet the sidecar did not yet know as a participant).

use rustc_hash::FxHashMap;

use crate::events::Key;

pub const MAGIC: &[u8; 8] = b"WLNK0001";
pub const NEVER: i64 = i64::MAX;

#[derive(Clone, Debug, Default)]
pub struct LinkFile {
    pub built_at: i64,
    pub data_until: i64,
    pub whales: Vec<(Key, i64)>,
    /// (wallet, whale index, at, union_at)
    pub edges: Vec<(Key, u32, i64, i64)>,
}

impl LinkFile {
    pub fn parse(b: &[u8]) -> anyhow::Result<LinkFile> {
        let mut r = b;
        let mut take = |n: usize| -> anyhow::Result<&[u8]> {
            if r.len() < n {
                anyhow::bail!("link file truncated");
            }
            let (a, c) = r.split_at(n);
            r = c;
            Ok(a)
        };
        if take(8)? != MAGIC {
            anyhow::bail!("not a link file (magic)");
        }
        let i64_ = |x: &[u8]| i64::from_le_bytes(x.try_into().unwrap());
        let built_at = i64_(take(8)?);
        let data_until = i64_(take(8)?);
        let nw = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        let ne = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        let mut whales = Vec::with_capacity(nw);
        for _ in 0..nw {
            let k: Key = take(32)?.try_into().unwrap();
            whales.push((k, i64_(take(8)?)));
        }
        let mut edges = Vec::with_capacity(ne);
        for _ in 0..ne {
            let k: Key = take(32)?.try_into().unwrap();
            let w = u32::from_le_bytes(take(4)?.try_into().unwrap());
            if w as usize >= nw {
                anyhow::bail!("link file: whale index {w} out of range");
            }
            let at = i64_(take(8)?);
            let ua = i64_(take(8)?);
            edges.push((k, w, at, ua));
        }
        if take(4)? != b"END!" {
            anyhow::bail!("link file: no END marker");
        }
        Ok(LinkFile { built_at, data_until, whales, edges })
    }

    #[allow(dead_code)] // tests / tools
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(32 + self.whales.len() * 40 + self.edges.len() * 52);
        v.extend_from_slice(MAGIC);
        v.extend_from_slice(&self.built_at.to_le_bytes());
        v.extend_from_slice(&self.data_until.to_le_bytes());
        v.extend_from_slice(&(self.whales.len() as u32).to_le_bytes());
        v.extend_from_slice(&(self.edges.len() as u32).to_le_bytes());
        for (k, t) in &self.whales {
            v.extend_from_slice(k);
            v.extend_from_slice(&t.to_le_bytes());
        }
        for (k, w, at, ua) in &self.edges {
            v.extend_from_slice(k);
            v.extend_from_slice(&w.to_le_bytes());
            v.extend_from_slice(&at.to_le_bytes());
            v.extend_from_slice(&ua.to_le_bytes());
        }
        v.extend_from_slice(b"END!");
        v
    }
}

/// The verdict of one decision.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub ok: bool,
    /// the participant that matched, the whale of its edge, the triggering whale it shares a cluster with
    pub wallet: Option<Key>,
    pub via: Option<Key>,
    pub trig: Option<Key>,
    /// cluster id = the triggering whale's union-find root (a wallet key)
    pub cluster: Option<Key>,
    /// participants with any active edge (pit_bt.py 'linked')
    pub linked: bool,
}

pub struct LinkIndex {
    pub built_at: i64,
    pub data_until: i64,
    keys: Vec<Key>,
    ids: FxHashMap<Key, u32>,
    par: Vec<u32>,
    /// wallet id -> [(whale id, at)] (a whale's own entry: (itself, known))
    edges_of: FxHashMap<u32, Vec<(u32, i64)>>,
    /// (union_at, wallet id, whale id), sorted; applied when union_at < t
    unions: Vec<(i64, u32, u32)>,
    next_union: usize,
    pub n_whales: usize,
    pub n_edges: usize,
    pub n_wallets: usize,
    pub applied_to: i64,
}

impl LinkIndex {
    pub fn new(f: &LinkFile) -> LinkIndex {
        let mut ix = LinkIndex {
            built_at: f.built_at,
            data_until: f.data_until,
            keys: Vec::new(),
            ids: FxHashMap::default(),
            par: Vec::new(),
            edges_of: FxHashMap::default(),
            unions: Vec::new(),
            next_union: 0,
            n_whales: f.whales.len(),
            n_edges: f.edges.len(),
            n_wallets: 0,
            applied_to: i64::MIN,
        };
        let wid: Vec<u32> = f.whales.iter().map(|(k, _)| ix.id(k)).collect();
        for (i, (_, known)) in f.whales.iter().enumerate() {
            ix.edges_of.entry(wid[i]).or_default().push((wid[i], *known));
        }
        for (k, w, at, ua) in &f.edges {
            let o = ix.id(k);
            let w = wid[*w as usize];
            if o == w {
                continue;
            }
            ix.edges_of.entry(o).or_default().push((w, *at));
            if *ua != NEVER {
                ix.unions.push(((*ua).max(*at), o, w));
            }
        }
        ix.unions.sort_unstable();
        ix.n_wallets = ix.edges_of.len();
        ix
    }

    fn id(&mut self, k: &Key) -> u32 {
        if let Some(i) = self.ids.get(k) {
            return *i;
        }
        let i = self.keys.len() as u32;
        self.keys.push(*k);
        self.par.push(i);
        self.ids.insert(*k, i);
        i
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.par[x as usize] != x {
            let p = self.par[x as usize];
            self.par[x as usize] = self.par[p as usize];
            x = p;
        }
        x
    }

    /// Applies the unions usable before time t (monotone: an earlier t later is not undone).
    pub fn advance(&mut self, t: i64) {
        while self.next_union < self.unions.len() && self.unions[self.next_union].0 < t {
            let (_, o, w) = self.unions[self.next_union];
            self.next_union += 1;
            let (a, b) = (self.find(o), self.find(w));
            if a != b {
                self.par[a as usize] = b;
            }
        }
        self.applied_to = self.applied_to.max(t);
    }

    /// The c2 test at create time t: participants `parts`, triggering whales `trig`.
    pub fn check(&mut self, t: i64, parts: &[Key], trig: &[Key]) -> Verdict {
        self.advance(t);
        let mut roots: Vec<(u32, Key)> = Vec::with_capacity(trig.len());
        for w in trig {
            if let Some(&i) = self.ids.get(w) {
                let r = self.find(i);
                roots.push((r, *w));
            }
        }
        let mut v = Verdict { ok: false, wallet: None, via: None, trig: None, cluster: None, linked: false };
        for u in parts {
            let Some(&ui) = self.ids.get(u) else { continue };
            let Some(es) = self.edges_of.get(&ui) else { continue };
            let es: Vec<(u32, i64)> = es.iter().filter(|e| e.1 < t).copied().collect();
            if es.is_empty() {
                continue;
            }
            v.linked = true;
            for (w, _) in es {
                let r = self.find(w);
                if let Some((_, tw)) = roots.iter().find(|x| x.0 == r) {
                    return Verdict { ok: true, wallet: Some(*u), via: Some(self.keys[w as usize]), trig: Some(*tw),
                                     cluster: Some(self.keys[r as usize]), linked: true };
                }
            }
        }
        v
    }
}

pub fn mtime(p: &std::path::Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

pub fn load(p: &std::path::Path) -> anyhow::Result<LinkFile> {
    LinkFile::parse(&std::fs::read(p)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn k(n: u8) -> Key {
        [n; 32]
    }
    // whales A=1 (known 100), B=2 (known 200), C=3 (known 300)
    fn file(edges: Vec<(Key, u32, i64, i64)>) -> LinkFile {
        LinkFile { built_at: 1000, data_until: 990, whales: vec![(k(1), 100), (k(2), 200), (k(3), 300)], edges }
    }

    #[test]
    fn roundtrip_and_corrupt() {
        let f = file(vec![(k(10), 0, 150, 150), (k(11), 2, 400, NEVER)]);
        let b = f.to_bytes();
        let g = LinkFile::parse(&b).unwrap();
        assert_eq!((g.built_at, g.data_until, g.whales.clone(), g.edges.clone()), (1000, 990, f.whales.clone(), f.edges.clone()));
        assert!(LinkFile::parse(&b[..b.len() - 1]).is_err(), "truncated");
        let mut c = b.clone();
        c[0] = b'X';
        assert!(LinkFile::parse(&c).is_err(), "magic");
        let bad = file(vec![(k(10), 7, 150, 150)]).to_bytes();
        assert!(LinkFile::parse(&bad).is_err(), "whale index out of range");
    }

    #[test]
    fn edge_activation_is_strict() {
        let mut ix = LinkIndex::new(&file(vec![(k(10), 0, 150, 150)]));
        assert!(!ix.check(150, &[k(10)], &[k(1)]).ok, "at == t: not yet usable");
        let v = ix.check(151, &[k(10)], &[k(1)]);
        assert!(v.ok && v.linked);
        assert_eq!((v.wallet, v.via, v.trig, v.cluster), (Some(k(10)), Some(k(1)), Some(k(1)), Some(k(1))));
        assert!(!ix.check(151, &[k(10)], &[k(2)]).ok, "other whale's cluster");
        assert!(ix.check(151, &[k(10)], &[k(2)]).linked, "still linked (to another cluster)");
        assert!(!ix.check(151, &[k(99)], &[k(1)]).ok, "unknown wallet");
    }

    #[test]
    fn whale_itself_is_in_its_cluster_from_known() {
        let mut ix = LinkIndex::new(&file(vec![]));
        assert!(!ix.check(100, &[k(1)], &[k(1)]).ok);
        assert!(ix.check(101, &[k(1)], &[k(1)]).ok, "the whale bought in slot 0-1 of a copy");
    }

    #[test]
    fn groups_merge_through_shared_participant_only_after_union_at() {
        // wallet 20 is linked to A (at 150) and to B (at 250); unioned from 500 (became a participant then)
        let mut ix = LinkIndex::new(&file(vec![(k(20), 0, 150, 500), (k(20), 1, 250, 500), (k(21), 1, 260, NEVER)]));
        // before 500: 21 (B's wallet) is not in A's cluster
        assert!(!ix.check(400, &[k(21)], &[k(1)]).ok);
        // ... but 20 itself matches both A and B (its own edges)
        assert!(ix.check(400, &[k(20)], &[k(1)]).ok && ix.check(400, &[k(20)], &[k(2)]).ok);
        // after 500: A and B are one group, 21 matches a trigger by A
        let v = ix.check(501, &[k(21)], &[k(1)]);
        assert!(v.ok);
        assert_eq!(v.via, Some(k(2)));
        // NEVER-union wallets never merge groups
        let mut ix = LinkIndex::new(&file(vec![(k(20), 0, 150, NEVER), (k(20), 1, 250, NEVER), (k(21), 1, 260, NEVER)]));
        assert!(!ix.check(10_000, &[k(21)], &[k(1)]).ok);
    }

    #[test]
    fn any_trigger_whale_and_any_participant() {
        let mut ix = LinkIndex::new(&file(vec![(k(10), 2, 310, 310)]));
        // triggers A and C; participant 99 unknown, 10 linked to C
        let v = ix.check(400, &[k(99), k(10)], &[k(1), k(3)]);
        assert!(v.ok);
        assert_eq!(v.trig, Some(k(3)));
        assert!(!ix.check(400, &[k(10)], &[]).ok, "no trigger whale");
        assert!(!ix.check(400, &[], &[k(3)]).ok, "no participants");
    }
}
