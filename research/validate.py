"""Validates the research dataset (pf/*.parquet).
 (a) 2026-11-18: slot-0/1 inputs + outcomes vs the live binary's plain replay (val1118/decisions+outcomes.jsonl);
     history inputs: share of launches that differ (warm vs cold state).
 (b) launches per day vs the replay's own log counters (in-scope creates / finalized per day).
 (c) 3 hand spot-checks from the path rows.
 (d) every launch's +30/-20/120 s outcome recomputed from paths.parquet.
  python validate.py PF_DIR
"""
import sys, json, re, math, collections
import numpy as np, pandas as pd, pyarrow.parquet as pq

PF = sys.argv[1]
OUT = {}
L = pd.read_parquet(f"{PF}/launches.parquet")
FEAT = list(L.columns[L.columns.get_loc("hour"):L.columns.get_loc("rw_crash_6h") + 1])
assert len(FEAT) == 49
SLOT01 = FEAT[:16]   # hour .. sym_upper: launch build + slots 0-1 + name/symbol text
HIST = FEAT[16:]


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a == b) | (np.isnan(a) & np.isnan(b))


# ---------------------------------------------------------------- (a)
dec = pd.DataFrame([json.loads(l) for l in open(f"{PF}/val1118/decisions.jsonl")])
f = pd.DataFrame(list(dec.pop("f")))
dec = pd.concat([dec[["mint", "ts", "slot"]], f], axis=1).astype({c: float for c in FEAT})
oc = pd.DataFrame([json.loads(l) for l in open(f"{PF}/val1118/outcomes.jsonl")])  # json module: exact floats (pandas read_json rounds)
day = L[L.day == "2026-11-18"]
dec = dec[(dec.ts >= 1794960000) & (dec.ts < 1795046400)]
m = day.merge(dec, on="mint", suffixes=("", "_v"), how="outer", indicator=True)
a = {"ours": len(day), "live_decisions": len(dec), "both": int((m._merge == "both").sum()),
     "only_ours": int((m._merge == "left_only").sum()), "only_live": int((m._merge == "right_only").sum())}
b = m[m._merge == "both"]
a["ts_slot_equal"] = int(((b.ts == b.ts_v) & (b.slot == b.slot_v)).sum())
eq = np.column_stack([same(b[c], b[c + "_v"]) for c in SLOT01])
a["slot01_inputs_all_equal_launches"] = int(eq.all(1).sum())
a["slot01_inputs_mismatch_per_feature"] = {c: int((~eq[:, i]).sum()) for i, c in enumerate(SLOT01) if (~eq[:, i]).any()}
he = np.column_stack([same(b[c], b[c + "_v"]) for c in HIST])
a["history_inputs_all_equal_launches"] = int(he.all(1).sum())
a["history_diff_share_per_feature"] = {c: round(float((~he[:, i]).mean()), 4) for i, c in enumerate(HIST)}
o = day.merge(oc, on="mint", suffixes=("", "_v"))
a["outcome_rows_compared"] = len(o)
a["outcome_live_rows_for_day"] = int(((oc.ts >= 1794960000) & (oc.ts < 1795046400)).sum())
a["ret_equal"] = int(same(o.ret, o.ret_v).sum())
a["why_equal"] = int((o.why == o.why_v).sum())
a["secs_equal"] = int((o.secs == o.secs_v).sum())
a["gap_equal"] = int((o.gap == o.gap_v).sum())
a["crash_equal_(ret<-0.4)"] = int(((o.ret < -0.4) == (o.ret_v < -0.4)).sum())
OUT["a"] = a

# ---------------------------------------------------------------- (b)
log = open(f"{PF}/raw_run.log").read()
rx = re.compile(r"frames/(\d{4}-\d\d-\d\d)/relay-(\d\d)\.ndjson\.gz: \d+ lines .*?creates in scope (\d+) out (\d+), finalized (\d+)")
last = {}
for d_, h, ins, out_, fin in rx.findall(log):
    last[d_] = (int(ins), int(out_), int(fin))
prev = (0, 0, 0)
per = {}
for d_ in sorted(last):
    cur = last[d_]
    per[d_] = {"log_in_scope": cur[0] - prev[0], "log_finalized": cur[2] - prev[2]}
    prev = cur
cnt = L.groupby("day").size()
gp = L.groupby("day").gap.sum()
AC = pd.read_parquet(f"{PF}/all_creates.parquet", columns=["day", "in_scope", "quote_mint", "mayhem"])
acn = AC.groupby("day").size()
acs = AC[AC.in_scope].groupby("day").size()
rows = []
for d_ in sorted(set(cnt.index) | set(per)):
    r = {"day": d_, "rows": int(cnt.get(d_, 0)), "gap_rows": int(gp.get(d_, 0)), "all_creates": int(acn.get(d_, 0)),
         "all_creates_in_scope": int(acs.get(d_, 0)), **per.get(d_, {})}
    rows.append(r)
B = pd.DataFrame(rows)
B["rows_minus_log_in_scope"] = B.rows - B.log_in_scope
OUT["b_table"] = B
eb = pq.read_metadata(f"{PF}/early_buyers.parquet").num_rows
OUT["b_totals"] = {"launches": int(len(L)), "all_creates": int(len(AC)), "early_buyers": eb,
                   "paths": pq.read_metadata(f"{PF}/paths.parquet").num_rows,
                   "launches_not_in_all_creates_in_scope": None}

# ---------------------------------------------------------------- (d)
COLS = ["rel", "ts_rel", "open_vsr", "open_vtr", "vsr", "vtr", "fee_bps", "hi_vsr", "hi_vtr", "lo_vsr", "lo_vtr", "hi_first"]
import pyarrow.compute as pc
mint_arr = pc.dictionary_encode(pq.read_table(f"{PF}/paths.parquet", columns=["mint"])["mint"]).combine_chunks()
codes = mint_arr.indices.to_numpy()
dic = mint_arr.dictionary.to_pylist()
del mint_arr
FLOATC = {"vsr", "vtr", "hi_vsr", "hi_vtr", "lo_vsr", "lo_vtr", "open_vsr", "open_vtr"}
A = {}
for c in COLS:
    col = pq.read_table(f"{PF}/paths.parquet", columns=[c])[c].to_numpy()
    A[c] = col.astype(float) if c in FLOATC else col
    del col
starts = np.r_[0, np.nonzero(np.diff(codes))[0] + 1]
ends = np.r_[starts[1:], len(codes)]
assert len(set(codes[starts].tolist())) == len(starts), "a launch's path rows are not contiguous"
assert all((np.diff(A["rel"][a:b]) > 0).all() for a, b in zip(starts[:2000], ends[:2000]))
TP, SL, H, SIZE, TX = 1.3, 0.8, 120, 0.1, 0.0003


def replay(a, b, verbose=False):
    rel = A["rel"][a:b]
    e = (30_000_000_000.0, 1_073_000_000_000_000.0, 125.0)
    k2 = np.nonzero(rel <= 2)[0]
    if len(k2):
        j = a + k2[-1]
        e = (A["vsr"][j], A["vtr"][j], float(A["fee_bps"][j]))
    nxt = a + ((k2[-1] + 1) if len(k2) else 0)
    hole = False
    if nxt < b and A["open_vsr"][nxt] > e[0] + 0.05e9:
        hole = True
        e = (A["open_vsr"][nxt], A["open_vtr"][nxt], e[2])
    ep = e[0] / e[1]
    trig, lastc = None, None
    for j in range(nxt, b):
        if A["ts_rel"][j] > H:
            continue
        lastc = j
        if trig is None:
            hi = (A["hi_vsr"][j] / A["hi_vtr"][j]) / ep >= TP
            lo = (A["lo_vsr"][j] / A["lo_vtr"][j]) / ep <= SL
            if hi and lo:
                trig = (j, "take profit" if A["hi_first"][j] else "stop loss")
            elif hi:
                trig = (j, "take profit")
            elif lo:
                trig = (j, "stop loss")
    if trig:
        j = trig[0]
        x, why, secs = (A["vsr"][j], A["vtr"][j], float(A["fee_bps"][j])), trig[1], float(min(max(A["ts_rel"][j], 0), H))
    elif lastc is not None:
        j = lastc
        x, why, secs = (A["vsr"][j], A["vtr"][j], float(A["fee_bps"][j])), "time limit", float(H)
    else:
        x, why, secs = e, "time limit", float(H)
    lam = SIZE * 1e9 / (1.0 + e[2] / 1e4)
    tok = e[1] - e[0] * e[1] / (e[0] + lam)
    out = (x[0] - x[0] * x[1] / (x[1] + tok)) * (1.0 - x[2] / 1e4) / 1e9
    ret = (out - SIZE - TX - TX) / SIZE
    if verbose:
        return dict(entry_vsr_vtr_fee=[float(v) for v in e], hole=hole, exit_vsr_vtr_fee=[float(v) for v in x], why=why,
                    secs=secs, exit_over_entry_price=float((x[0] / x[1]) / ep), tokens_bought=float(tok),
                    sol_out=float(out), ret=float(ret),
                    trigger_slot=(int(A["rel"][trig[0]]) if trig else None))
    return float(ret), why, secs, hole


idx = L.set_index("mint")
pos = {dic[codes[a]]: (a, b) for a, b in zip(starts, ends)}
res = [(dic[codes[a]], *replay(a, b)) for a, b in zip(starts, ends)]
R = pd.DataFrame(res, columns=["mint", "r_ret", "r_why", "r_secs", "r_hole"]).merge(
    L[["mint", "ret", "why", "secs", "hole", "n_path_slots"]], on="mint", how="right")
nopath = R.r_ret.isna()
d = {"launches": len(R), "with_path": int((~nopath).sum()), "without_path": int(nopath.sum())}
if nopath.any():
    e0 = replay(0, 0)
    R.loc[nopath, "r_ret"] = e0[0]
    R.loc[nopath, "r_why"] = e0[1]
    R.loc[nopath, "r_secs"] = e0[2]
    R.loc[nopath, "r_hole"] = False
okret = R.r_ret.values == R.ret.values
okall = okret & (R.r_why == R.why).values & (R.r_secs == R.secs).values
d["ret_exact"] = int(okret.sum())
d["why_exact"] = int((R.r_why == R.why).sum())
d["secs_exact"] = int((R.r_secs == R.secs).sum())
d["hole_exact"] = int((R.r_hole == R.hole).sum())
d["all_exact"] = int(okall.sum())
d["mismatch_examples"] = R[~okall].head(10).to_dict("records")
d["max_abs_ret_diff"] = float(np.nanmax(np.abs(R.r_ret.astype(float) - R.ret)))
OUT["d"] = d

# ---------------------------------------------------------------- (c)
rng = np.random.default_rng(7)
picks = []
for why in ["take profit", "stop loss", "time limit"]:
    c = L[(L.why == why) & (L.day == "2026-11-18") & (L.n_path_slots > 5) & ~L.gap]
    picks.append(c.iloc[int(rng.integers(len(c)))].mint)
spot = []
for mint in picks:
    a_, b_ = pos[mint]
    r = replay(a_, b_, verbose=True)
    row = idx.loc[mint]
    spot.append({"mint": mint, "name": row["name"], "stored": {"ret": row.ret, "why": row.why, "secs": row.secs},
                 "from_path": r})
OUT["c"] = spot

pd.set_option("display.width", 250, "display.max_rows", 100)
print(json.dumps(OUT["a"], indent=1))
print(OUT["b_table"].to_string(index=False))
print(json.dumps(OUT["b_totals"]))
print(json.dumps(OUT["d"], indent=1, default=str))
print(json.dumps(OUT["c"], indent=1, default=str))
OUT["b_table"].to_csv(f"{PF}/per_day_counts.csv", index=False)
json.dump({k: v for k, v in OUT.items() if k != "b_table"}, open(f"{PF}/validation.json", "w"), indent=1, default=str)
