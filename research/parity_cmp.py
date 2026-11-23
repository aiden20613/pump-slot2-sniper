"""Default-mode parity: research build vs live binary, same inputs. Strips only wall-clock timing fields."""
import json, sys, hashlib
a, b = sys.argv[1], sys.argv[2]
TIMING = ("decided_us", "proc_us", "lat_us")
for f in ("decisions.jsonl", "outcomes.jsonl", "trades.jsonl"):
    la = open(f"{a}/{f}", "rb").read()
    lb = open(f"{b}/{f}", "rb").read()
    raw_same = la == lb
    def norm(x):
        out = []
        for line in x.splitlines():
            d = json.loads(line)
            for k in TIMING:
                d.pop(k, None)
            out.append(json.dumps(d, sort_keys=False))
        return "\n".join(out).encode()
    na, nb = norm(la), norm(lb)
    print(f, "lines", la.count(b"\n"), lb.count(b"\n"), "raw byte-identical:", raw_same,
          "identical without timing fields:", na == nb, hashlib.sha256(na).hexdigest()[:16])
