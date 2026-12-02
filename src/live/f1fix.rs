//! The F1FIX model ('V1F', research/f1fix; F1FIX_MODEL, nightly learner/f1fix_daily.py): F1's 97 inputs (fp's 81 engine
//! inputs + the 16 FAST name-memory inputs) + 18 'bait' inputs (facmodel.rs `FacIdx::new_inputs`: creator share of the
//! slot 0-1 buying, round creator buy incl. the 1.25% fee, biggest wallet share, HHI, biggest non-creator buyer, single big
//! buyer, round buys by others, same-exact-amount memory 1 h / 6 h) + the factory detector's 31 history inputs (facmodel.rs
//! FI: fw_/pr_/mk_/nmf_/syf_/mb_/payer), 146 inputs, LightGBM regression on float64 inputs (the research's matrix).
//! DIR/f1fix.txt + DIR/f1fix.json (features, cutoff = q98 of its own scores on the previous day, cutoff_q99, sha256).
//! With F1FIX_MODEL=1 its score and cutoff decide the buy instead of F1's; tiers, vetoes, stack, exits are unchanged.

use anyhow::{Context, bail};
use sha2::{Digest, Sha256};

use crate::engine::{FEATURES, NF};
use crate::f1::{FAST, NFAST};
use crate::facmodel::{FI, NEWI, NFI, NNEW};
use crate::model::Model;

pub struct F1fix {
    pub model: Model,
    /// per model input: index into [engine feats (NF) ++ fast (NFAST) ++ new (NNEW) ++ factory FI (NFI)]
    idx: Vec<usize>,
    pub cutoff: f64,
    pub cutoff_q99: f64,
    pub model_day: String,
    pub trading_day: String,
    pub train_rows: u64,
    pub sha256: String,
    pub n_features: usize,
}

impl F1fix {
    pub fn load(dir: &str) -> anyhow::Result<F1fix> {
        let js = std::fs::read_to_string(format!("{dir}/f1fix.json")).with_context(|| format!("{dir}/f1fix.json"))?;
        let v: serde_json::Value = serde_json::from_str(&js).context("f1fix.json")?;
        let file = v["file"].as_str().unwrap_or("f1fix.txt");
        let bytes = std::fs::read(format!("{dir}/{file}")).with_context(|| format!("{dir}/{file}"))?;
        let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        if v["sha256"].as_str() != Some(sha.as_str()) {
            bail!("{dir}/{file}'s sha256 is not f1fix.json's (being replaced?)");
        }
        let feats: Vec<String> = v["features"].as_array().context("features")?.iter()
            .map(|x| x.as_str().map(str::to_string).context("feature name")).collect::<anyhow::Result<_>>()?;
        let model = Model::parse(std::str::from_utf8(&bytes)?)?;
        if model.feature_names != feats {
            bail!("f1fix.txt's feature names are not f1fix.json's");
        }
        let mut idx = Vec::with_capacity(feats.len());
        for f in &feats {
            if let Some(i) = FEATURES.iter().position(|x| x == f) {
                idx.push(i);
            } else if let Some(k) = FAST.iter().position(|x| x == f) {
                idx.push(NF + k);
            } else if let Some(k) = NEWI.iter().position(|x| x == f) {
                idx.push(NF + NFAST + k);
            } else if let Some(k) = FI.iter().position(|x| x == f) {
                idx.push(NF + NFAST + NNEW + k);
            } else {
                bail!("f1fix input {f}: not an engine / fast / new / factory input");
            }
        }
        let cutoff = v["cutoff"].as_f64().context("cutoff")?;
        let cutoff_q99 = v["cutoff_q99"].as_f64().context("cutoff_q99")?;
        if !cutoff.is_finite() || !cutoff_q99.is_finite() {
            bail!("f1fix.json cutoffs not finite");
        }
        Ok(F1fix {
            model, n_features: idx.len(), idx, cutoff, cutoff_q99,
            model_day: v["model_day"].as_str().unwrap_or("").to_string(),
            trading_day: v["trading_day"].as_str().unwrap_or("").to_string(),
            train_rows: v["train_rows"].as_u64().unwrap_or(0), sha256: sha,
        })
    }

    pub fn mtime(dir: &str) -> Option<std::time::SystemTime> {
        std::fs::metadata(format!("{dir}/f1fix.json")).and_then(|m| m.modified()).ok()
    }

    pub fn inputs(&self, feats: &[f64; NF], fast: &[f64; NFAST], new: &[f64; NNEW], fac: &[f64; NFI]) -> Vec<f64> {
        self.idx.iter().map(|&i| {
            if i < NF { feats[i] } else if i < NF + NFAST { fast[i - NF] } else if i < NF + NFAST + NNEW { new[i - NF - NFAST] } else { fac[i - NF - NFAST - NNEW] }
        }).collect()
    }

    pub fn score(&self, feats: &[f64; NF], fast: &[f64; NFAST], new: &[f64; NNEW], fac: &[f64; NFI]) -> f64 {
        self.model.predict(&self.inputs(feats, fast, new, fac))
    }

    /// The cutoff of LIVE_RULE (q98: `cutoff`, q99: `cutoff_q99`).
    pub fn cut(&self, rule: &str) -> f64 {
        if rule == "q99" { self.cutoff_q99 } else { self.cutoff }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_maps_every_input_group() {
        let dir = std::env::temp_dir().join(format!("f1fixtest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let txt = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=3\nobjective=regression\n\
                   feature_names=hour nm_rug10 nb_dev_rnd fw_frugs\nfeature_infos=[0:23] [0:5] [0:1] [0:9]\ntree_sizes=1\n\nTree=0\nnum_leaves=2\nnum_cat=0\n\
                   split_feature=2\nsplit_gain=1\nthreshold=0.5\ndecision_type=2\nleft_child=-1\nright_child=-2\nleaf_value=0.1 -0.3\n\
                   leaf_weight=1 1\nleaf_count=1 1\ninternal_value=0\ninternal_weight=0\ninternal_count=2\nis_linear=0\nshrinkage=1\n\n\
                   end of trees\n";
        std::fs::write(dir.join("f1fix.txt"), txt).unwrap();
        let sha: String = Sha256::digest(txt.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        let js = serde_json::json!({"file": "f1fix.txt", "sha256": sha, "features": ["hour", "nm_rug10", "nb_dev_rnd", "fw_frugs"],
                                    "cutoff": 0.05, "cutoff_q99": 0.07, "model_day": "2026-12-01", "trading_day": "2026-12-02"});
        std::fs::write(dir.join("f1fix.json"), js.to_string()).unwrap();
        let d = dir.to_str().unwrap();
        let m = F1fix::load(d).unwrap();
        let mut feats = [f64::NAN; NF];
        feats[0] = 3.0;
        let mut fast = [0.0; NFAST];
        fast[3] = 2.0;
        let mut new = [f64::NAN; NNEW];
        new[1] = 0.0;
        let mut fac = [f64::NAN; NFI];
        fac[FI.iter().position(|x| *x == "fw_frugs").unwrap()] = 7.0;
        assert_eq!(m.inputs(&feats, &fast, &new, &fac), vec![3.0, 2.0, 0.0, 7.0]);
        assert_eq!(m.score(&feats, &fast, &new, &fac), 0.1);
        new[1] = 1.0;
        assert_eq!(m.score(&feats, &fast, &new, &fac), -0.3);
        assert_eq!((m.cut("q98"), m.cut("q99")), (0.05, 0.07));
        std::fs::write(dir.join("f1fix.txt"), txt.replace("0.1 -0.3", "0.2 -0.3")).unwrap();
        assert!(F1fix::load(d).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// facmodel::nb_inputs == research/f1fix/build_new.py on the fixtures of research/f1fix/live/fixture_nb.py (pandas output)
    #[test]
    fn nb_inputs_match_build_new() {
        use crate::facmodel::{nb_inputs, r3};
        let n = f64::NAN;
        let (c, a, b, x, y) = (1u64, 2u64, 3u64, 4u64, 5u64);
        let cases: Vec<(f64, Vec<(u64, f64, bool)>, [f64; 11])> = vec![
            (3.45679, vec![(c, 3.45679, true), (a, 0.5, false), (b, 1.2, false), (a, 0.73, false), (6, 9.876, false)],
             [0.2193006441118609, 1.0, 0.0, 0.626538829737629, 0.45252822270465554, 9.876, 0.802535348610434, 3.0, 0.0, 1.0, 4.0]),
            (0.0, vec![(a, 20.0, false), (b, 0.3, false)],
             [0.0, 0.0, 0.0, 0.9852216748768473, 0.9708801475405859, 20.0, 0.9852216748768473, 1.0, 1.0, 0.0, 2.0]),
            (1.975308642, vec![(c, 1.975308642, true)], [1.0, 1.0, 0.0, 1.0, 1.0, n, n, 0.0, 0.0, 0.0, 1.0]),
            (0.25, vec![], [1.0, 0.0, 0.0, n, n, n, n, n, 0.0, n, n]),
            (10.0, vec![(c, 10.0, true), (c, 0.1, true), (x, 0.987654, false), (y, 2.469136, false), (x, 0.1, false)],
             [0.7376377446283375, 0.0, 1.0, 0.7395588568030993, 0.5859784820454862, 2.469136, 0.6942034812288609, 2.0, 0.0, 2.0, 3.0]),
        ];
        for (i, (dev, nb, want)) in cases.iter().enumerate() {
            let got = nb_inputs(nb, *dev);
            for k in 0..11 {
                assert!(got[k] == want[k] || (got[k].is_nan() && want[k].is_nan()), "case {i} input {}: {} vs {}", crate::facmodel::NEWI[k], got[k], want[k]);
            }
        }
        // NaN dev = 0 (fillna(0))
        assert_eq!(nb_inputs(&[], f64::NAN)[0].is_nan(), true);
        assert_eq!([r3(3.45679), r3(1.9755), r3(2.0005), r3(0.0015)], [3.457, 1.976, 2.001, 0.002]);
    }
}
