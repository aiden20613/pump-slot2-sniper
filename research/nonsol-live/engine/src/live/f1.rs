//! The F1 model for aiden-live (LIVE_MODEL=f1): fp's 81 engine inputs + the 16 FAST rug-memory inputs computed by
//! the live rug tracker (rugmem.rs `FastMem`, research/rugmem/build.py), LightGBM text model trained nightly by
//! learner/f1_daily.py into F1_MODELS_DIR (default models-live/): f1.txt + f1.json (features, cutoff = the 98th
//! percentile of the model's scores on the previous day, cutoff_q99, model_day). Read-only use of crate::model::Model.
//! The engine and aiden-paper are unchanged: the 81 inputs come from the engine's DecisionRec.feats by name.

use anyhow::{Context, bail};
use sha2::{Digest, Sha256};

use crate::engine::{FEATURES, NF};
use crate::model::Model;

pub const NFAST: usize = 16;
/// research/rugmem/wf.py FAST, in this order
pub const FAST: [&str; NFAST] = [
    "nm_n10", "nm_n30", "nm_n60", "nm_rug10", "nm_rug30", "nm_rug60", "nm_rugsh60", "nm_since_rug",
    "sy_n10", "sy_n30", "sy_n60", "sy_rug10", "sy_rug30", "sy_rug60", "sy_rugsh60", "sy_since_rug",
];

pub struct F1 {
    pub model: Model,
    /// per model input: index into [engine feats (NF) ++ fast (NFAST)]
    idx: Vec<usize>,
    pub cutoff: f64,
    pub cutoff_q99: f64,
    pub model_day: String,
    pub trading_day: String,
    pub train_rows: u64,
    pub sha256: String,
    pub n_features: usize,
}

impl F1 {
    /// Loads DIR/f1.json + DIR/f1.txt; refuses a model whose file hash, feature list or cutoffs don't check out.
    pub fn load(dir: &str) -> anyhow::Result<F1> {
        let js = std::fs::read_to_string(format!("{dir}/f1.json")).with_context(|| format!("{dir}/f1.json"))?;
        let v: serde_json::Value = serde_json::from_str(&js).context("f1.json")?;
        let file = v["file"].as_str().unwrap_or("f1.txt");
        let bytes = std::fs::read(format!("{dir}/{file}")).with_context(|| format!("{dir}/{file}"))?;
        let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        if v["sha256"].as_str() != Some(sha.as_str()) {
            bail!("{dir}/{file}'s sha256 is not f1.json's (being replaced?)");
        }
        let feats: Vec<String> = v["features"].as_array().context("features")?.iter()
            .map(|x| x.as_str().map(str::to_string).context("feature name")).collect::<anyhow::Result<_>>()?;
        let model = Model::parse(std::str::from_utf8(&bytes)?)?;
        if model.feature_names != feats {
            bail!("f1.txt's feature names are not f1.json's");
        }
        let mut idx = Vec::with_capacity(feats.len());
        for f in &feats {
            if let Some(i) = FEATURES.iter().position(|x| x == f) {
                idx.push(i);
            } else if let Some(k) = FAST.iter().position(|x| x == f) {
                idx.push(NF + k);
            } else {
                bail!("f1 input {f}: neither an engine input nor a fast input");
            }
        }
        let cutoff = v["cutoff"].as_f64().context("cutoff")?;
        let cutoff_q99 = v["cutoff_q99"].as_f64().context("cutoff_q99")?;
        if !cutoff.is_finite() || !cutoff_q99.is_finite() {
            bail!("f1.json cutoffs not finite");
        }
        Ok(F1 {
            model, n_features: idx.len(), idx, cutoff, cutoff_q99,
            model_day: v["model_day"].as_str().unwrap_or("").to_string(),
            trading_day: v["trading_day"].as_str().unwrap_or("").to_string(),
            train_rows: v["train_rows"].as_u64().unwrap_or(0), sha256: sha,
        })
    }

    pub fn mtime(dir: &str) -> Option<std::time::SystemTime> {
        std::fs::metadata(format!("{dir}/f1.json")).and_then(|m| m.modified()).ok()
    }

    /// The model's input vector (model order) from the engine's inputs and the fast inputs.
    pub fn inputs(&self, feats: &[f64; NF], fast: &[f64; NFAST]) -> Vec<f64> {
        self.idx.iter().map(|&i| if i < NF { feats[i] } else { fast[i - NF] }).collect()
    }

    pub fn score(&self, feats: &[f64; NF], fast: &[f64; NFAST]) -> f64 {
        self.model.predict(&self.inputs(feats, fast))
    }

    /// The cutoff of LIVE_RULE (q98: `cutoff`, q99: `cutoff_q99`).
    pub fn cut(&self, rule: &str) -> f64 {
        if rule == "q99" { self.cutoff_q99 } else { self.cutoff }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-input stump model in LightGBM's text format: f1.json / f1.txt checks and the input mapping.
    #[test]
    fn loads_and_maps_inputs() {
        let dir = std::env::temp_dir().join(format!("f1test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let txt = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=1\nobjective=regression\n\
                   feature_names=hour nm_rug10\nfeature_infos=[0:23] [0:5]\ntree_sizes=1\n\nTree=0\nnum_leaves=2\nnum_cat=0\n\
                   split_feature=1\nsplit_gain=1\nthreshold=0.5\ndecision_type=2\nleft_child=-1\nright_child=-2\nleaf_value=0.1 -0.3\n\
                   leaf_weight=1 1\nleaf_count=1 1\ninternal_value=0\ninternal_weight=0\ninternal_count=2\nis_linear=0\nshrinkage=1\n\n\
                   end of trees\n";
        std::fs::write(dir.join("f1.txt"), txt).unwrap();
        let sha: String = Sha256::digest(txt.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        let js = serde_json::json!({"file": "f1.txt", "sha256": sha, "features": ["hour", "nm_rug10"], "cutoff": 0.05,
                                    "cutoff_q99": 0.07, "model_day": "2026-11-23", "trading_day": "2026-11-24", "train_rows": 9});
        std::fs::write(dir.join("f1.json"), js.to_string()).unwrap();
        let d = dir.to_str().unwrap();
        let m = F1::load(d).unwrap();
        let mut feats = [f64::NAN; NF];
        feats[0] = 3.0;
        let mut fast = [0.0; NFAST];
        assert_eq!(m.inputs(&feats, &fast), vec![3.0, 0.0]);
        assert_eq!(m.score(&feats, &fast), 0.1);
        fast[3] = 2.0;
        assert_eq!(m.score(&feats, &fast), -0.3);
        assert_eq!((m.cut("q98"), m.cut("q99")), (0.05, 0.07));
        // a model file that doesn't match f1.json's hash is refused
        std::fs::write(dir.join("f1.txt"), txt.replace("0.1 -0.3", "0.2 -0.3")).unwrap();
        assert!(F1::load(d).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
