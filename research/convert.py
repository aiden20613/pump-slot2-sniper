"""Converts the research replay's raw files (launches.jsonl.gz, all_creates.jsonl.gz, early_buyers.csv.gz, paths.csv.gz)
into parquet. Keeps launches with ts < END (2026-11-19 00:00 UTC): the 11-19 relay-00 file was only replayed to finish
the outcomes of 11-18's last launches.

  python convert.py RAW_DIR OUT_DIR
"""
import sys, json, gzip, datetime as dt
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.csv as pcsv, pyarrow.compute as pc

RAW, OUT = sys.argv[1], sys.argv[2]
START = int(dt.datetime(2026, 10, 9, tzinfo=dt.timezone.utc).timestamp())
END = int(dt.datetime(2026, 11, 19, tzinfo=dt.timezone.utc).timestamp())
FEATURES = ["hour", "full_tx", "cu_price", "tip_lamports", "alt", "s_trades", "s_rsr_sol", "dev_sol", "s_buy_sol",
            "s_sell_sol", "creator_sold_by_s1", "n_buyers01", "n_buyers0", "max_buy", "name_len", "sym_upper", "cr_prev",
            "cr_prev_ret", "cr_gap_min", "nm_prev", "nm_prev_ret", "w_known", "w_mean", "w_max", "w_min", "w_pos",
            "w_hist_n", "tpl_n_1h", "tpl_n_6h", "tpl_ret_6h", "tpl_crash_6h", "tpl_sold_6h", "tpl_ret_1h",
            "name_others_1h", "name_ret_6h", "name_n_6h", "shp_n_1h", "shp_n_6h", "shp_ret_6h", "shp_crash_6h",
            "shp_ret_1h", "csh_n_1h", "csh_ret_6h", "csh_crash_6h", "rw_max_1h", "rw_max_6h", "rw_n3_1h", "rw_ret_6h",
            "rw_crash_6h"]
L_SCHEMA = pa.schema(
    [("mint", pa.string()), ("ts", pa.int64()), ("slot", pa.int64()), ("trig_slot", pa.int64()), ("immediate", pa.bool_()),
     ("create_recv_us", pa.int64()), ("name", pa.string()), ("symbol", pa.string()), ("uri", pa.string()),
     ("creator", pa.string())]
    + [(f, pa.float64()) for f in FEATURES]
    + [("ret", pa.float64()), ("why", pa.string()), ("secs", pa.float64()), ("gap", pa.bool_()), ("crash", pa.bool_()),
       ("hole", pa.bool_()), ("entry_vsr", pa.float64()), ("entry_vtr", pa.float64()), ("entry_fee_bps", pa.float64()),
       ("exit_vsr", pa.float64()), ("exit_vtr", pa.float64()), ("exit_fee_bps", pa.float64()), ("n_trades", pa.int64()),
       ("late01", pa.int64()), ("creator_sell_sol_120", pa.float64()), ("n_early_buyers_final", pa.int64()),
       ("n_path_slots", pa.int64())])
C_SCHEMA = pa.schema([("mint", pa.string()), ("ts", pa.int64()), ("slot", pa.int64()), ("recv_us", pa.int64()),
                      ("name", pa.string()), ("symbol", pa.string()), ("uri", pa.string()), ("creator", pa.string()),
                      ("quote_mint", pa.string()), ("mayhem", pa.bool_()), ("in_scope", pa.bool_()),
                      ("virtual_quote_reserves", pa.int64()), ("virtual_token_reserves", pa.int64()),
                      ("real_token_reserves", pa.int64()), ("token_supply", pa.int64())])


def day_col(ts):
    return pc.strftime(pc.cast(pc.multiply(ts, 1000), pa.timestamp("ms", tz="UTC")), format="%Y-%m-%d")


def read_jsonl(name, schema, chunk=200_000):
    parts, buf = [], []
    with gzip.open(f"{RAW}/{name}", "rt") as f:
        for line in f:
            buf.append(json.loads(line))
            if len(buf) >= chunk:
                parts.append(pa.Table.from_pylist(buf, schema=schema))
                buf.clear()
    parts.append(pa.Table.from_pylist(buf, schema=schema))
    return pa.concat_tables(parts)


def in_range(t):
    return pc.and_(pc.greater_equal(t["ts"], START), pc.less(t["ts"], END)).to_numpy(zero_copy_only=False)


def write(t, out):
    t = t.append_column("day", day_col(t["ts"]))
    pq.write_table(t, out, compression="zstd", row_group_size=250_000)
    return len(t)


def csv(name, types, out, flags, row_keep):
    """row_keep: bool per raw row (launch blocks in the same order as launches.jsonl.gz)."""
    rd = pcsv.open_csv(f"{RAW}/{name}", read_options=pcsv.ReadOptions(block_size=64 << 20),
                       convert_options=pcsv.ConvertOptions(column_types=types))
    w, n, dropped, at = None, 0, 0, 0
    for b in rd:
        t = pa.Table.from_batches([b])
        keep = row_keep[at:at + len(t)]
        at += len(t)
        t = t.filter(pa.array(keep))
        for f in flags:
            t = t.set_column(t.schema.get_field_index(f), f, pc.cast(t[f], pa.bool_()))
        t = t.append_column("day", day_col(t["ts"]))
        if w is None:
            w = pq.ParquetWriter(out, t.schema, compression="zstd")
        w.write_table(t)
        n += len(t)
    w.close()
    assert at == len(row_keep), (name, at, len(row_keep))
    return n, int((~row_keep).sum())


import numpy as np
res = {}
# launches: one row per mint. The engine can finalize the same mint twice when the relay file holds a second copy of
# its create far out of order (dual-source days 10-26..11-02): keep the first, flag it, drop the late re-create.
L = read_jsonl("launches.jsonl.gz", L_SCHEMA)
rng_ok = in_range(L)
mints = L["mint"].to_numpy(zero_copy_only=False)
first = ~pd.Series(mints).duplicated(keep="first").to_numpy()
recreated = pd.Series(mints).duplicated(keep=False).to_numpy() & first
lkeep = rng_ok & first
path_keep = np.repeat(lkeep, L["n_path_slots"].to_numpy())
eb_keep = np.repeat(lkeep, L["n_early_buyers_final"].to_numpy())
Lk = L.append_column("recreated_later", pa.array(recreated)).filter(pa.array(lkeep))
res["launches"] = (write(Lk, f"{OUT}/launches.parquet"), int((~lkeep).sum()))
print("launches: outside range", int((~rng_ok).sum()), "late re-creates dropped", int((rng_ok & ~first).sum()))
C = read_jsonl("all_creates.jsonl.gz", C_SCHEMA)
ck = in_range(C)
res["all_creates"] = (write(C.filter(pa.array(ck)), f"{OUT}/all_creates.parquet"), int((~ck).sum()))
del C
i64, f64, s = pa.int64(), pa.float64(), pa.string()
res["early_buyers"] = csv("early_buyers.csv.gz", {"mint": s, "ts": i64, "order": i64, "wallet": s, "first_rel": i64,
                          "n_buys": i64, "sol": f64, "sell_sol_150": f64, "at_decision": pa.int8()},
                          f"{OUT}/early_buyers.parquet", ["at_decision"], eb_keep)
res["paths"] = csv("paths.csv.gz", {"mint": s, "ts": i64, "rel": i64, "ts_rel": i64, "n": i64, "open_vsr": i64,
                   "open_vtr": i64, "vsr": i64, "vtr": i64, "fee_bps": f64, "hi_vsr": i64, "hi_vtr": i64, "lo_vsr": i64,
                   "lo_vtr": i64, "hi_first": pa.int8(), "buy_sol": f64, "sell_sol": f64, "creator_buy_sol": f64,
                   "creator_sell_sol": f64, "eb_sell_sol": f64}, f"{OUT}/paths.parquet", ["hi_first"], path_keep)
for k, (n, d) in res.items():
    print(f"{k}: {n} rows written, {d} rows dropped (outside 2026-10-09..2026-11-18, or a late re-create)")
