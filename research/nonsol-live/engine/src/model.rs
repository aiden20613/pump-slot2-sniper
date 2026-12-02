//! LightGBM text model (`Booster.save_model`) evaluated in Rust: numerical splits with LightGBM's missing-value rules
//! (tree.h `NumericalDecision`): NaN becomes 0 unless the split's missing type is NaN; missing type Zero sends |x| <=
//! 1e-35 to the default side; missing type NaN sends NaN to the default side. Regression only (no output transform).

use anyhow::{Context, bail};

/// 16 bytes: four nodes per cache line.
#[derive(Clone, Copy)]
#[repr(C)]
struct Node {
    threshold: f64,
    left: i16,
    right: i16,
    feature: u16,
    default_left: bool,
    missing: u8, // 0 none, 1 zero, 2 nan
}

pub struct Model {
    nodes: Vec<Node>,
    leaves: Vec<f64>,
    trees: Vec<(u32, u32, u32)>, // first node, first leaf, number of nodes
    pub feature_names: Vec<String>,
}

fn parse_list<T: std::str::FromStr>(v: &str) -> anyhow::Result<Vec<T>> {
    v.split_whitespace().map(|s| s.parse::<T>().map_err(|_| anyhow::anyhow!("bad number {s:?}"))).collect()
}

impl Model {
    pub fn parse(text: &str) -> anyhow::Result<Model> {
        let mut m = Model { nodes: vec![], leaves: vec![], trees: vec![], feature_names: vec![] };
        let mut cur: Vec<(&str, &str)> = Vec::new();
        let mut in_tree = false;
        let finish = |kv: &Vec<(&str, &str)>, m: &mut Model| -> anyhow::Result<()> {
            let get = |k: &str| kv.iter().find(|(a, _)| *a == k).map(|(_, b)| *b);
            if get("num_cat").is_some_and(|n| n != "0") {
                bail!("categorical splits are not supported");
            }
            let leaves: Vec<f64> = parse_list(get("leaf_value").context("leaf_value")?)?;
            let (n0, l0) = (m.nodes.len() as u32, m.leaves.len() as u32);
            if leaves.len() > 1 {
                let sf: Vec<u32> = parse_list(get("split_feature").context("split_feature")?)?;
                let th: Vec<f64> = parse_list(get("threshold").context("threshold")?)?;
                let dt: Vec<u32> = parse_list(get("decision_type").context("decision_type")?)?;
                let lc: Vec<i32> = parse_list(get("left_child").context("left_child")?)?;
                let rc: Vec<i32> = parse_list(get("right_child").context("right_child")?)?;
                for i in 0..sf.len() {
                    if dt[i] & 1 != 0 {
                        bail!("categorical split");
                    }
                    m.nodes.push(Node {
                        threshold: th[i],
                        left: i16::try_from(lc[i])?,
                        right: i16::try_from(rc[i])?,
                        feature: u16::try_from(sf[i])?,
                        default_left: dt[i] & 2 != 0,
                        missing: ((dt[i] >> 2) & 3) as u8,
                    });
                }
            }
            let nn = m.nodes.len() as u32 - n0;
            m.leaves.extend_from_slice(&leaves);
            m.trees.push((n0, l0, nn));
            Ok(())
        };
        for line in text.lines() {
            if line.starts_with("Tree=") {
                if in_tree {
                    finish(&cur, &mut m)?;
                }
                cur.clear();
                in_tree = true;
                continue;
            }
            if line.starts_with("end of trees") {
                if in_tree {
                    finish(&cur, &mut m)?;
                }
                in_tree = false;
                break;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            if in_tree {
                cur.push((k, v));
            } else if k == "feature_names" {
                m.feature_names = v.split(' ').map(str::to_string).collect();
            } else if k == "objective" && !v.starts_with("regression") {
                bail!("objective {v}: only regression is supported");
            }
        }
        if m.trees.is_empty() {
            bail!("no trees");
        }
        Ok(m)
    }

    /// The sum of every tree's leaf, in tree order (as LightGBM adds them). Trees are walked 16 at a time, one level
    /// per round, so their cache misses overlap instead of queueing one after another.
    #[inline]
    pub fn predict(&self, x: &[f64]) -> f64 {
        const W: usize = 16;
        let mut sum = 0.0;
        for chunk in self.trees.chunks(W) {
            let n = chunk.len();
            let mut cur = [0i32; W];
            let mut leaf = [0.0f64; W];
            let mut live = 0u32;
            for (j, &(_, l0, nn)) in chunk.iter().enumerate() {
                if nn == 0 {
                    leaf[j] = self.leaves[l0 as usize];
                    cur[j] = -1;
                } else {
                    live |= 1 << j;
                }
            }
            while live != 0 {
                let mut m = live;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let (n0, l0, _) = chunk[j];
                    let nd = &self.nodes[n0 as usize + cur[j] as usize];
                    let mut v = x[nd.feature as usize];
                    if v.is_nan() && nd.missing != 2 {
                        v = 0.0;
                    }
                    let left = if (nd.missing == 1 && v.abs() <= 1e-35) || (nd.missing == 2 && v.is_nan()) {
                        nd.default_left
                    } else {
                        v <= nd.threshold
                    };
                    let next = if left { nd.left } else { nd.right } as i32;
                    if next < 0 {
                        leaf[j] = self.leaves[l0 as usize + (!next) as usize];
                        live &= !(1 << j);
                    } else {
                        cur[j] = next;
                    }
                }
            }
            for v in &leaf[..n] {
                sum += *v;
            }
        }
        sum
    }

    /// Reads every node: keeps the model warm in cache while idle.
    pub fn touch(&self) -> f64 {
        self.nodes.iter().map(|n| n.threshold).sum::<f64>() + self.leaves.iter().sum::<f64>()
    }
}
