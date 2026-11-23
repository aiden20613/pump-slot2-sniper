"""Per relay file: lines per src, and how many lines arrive > 150 s / > 10 s behind the newest recv_us already seen."""
import gzip, re, sys, collections
rx = re.compile(rb'"src":"([^"]*)","recv_us":(\d+)')
for path in sys.argv[1:]:
    c = collections.Counter()
    late150 = late10 = 0
    mx = 0
    with gzip.open(path, "rb") as f:
        for line in f:
            m = rx.search(line, 0, 200)
            if not m:
                c[b"?"] += 1
                continue
            s, r = m.group(1), int(m.group(2))
            c[s] += 1
            if r < mx - 150_000_000:
                late150 += 1
            if r < mx - 10_000_000:
                late10 += 1
            mx = max(mx, r)
    print(path.split("frames/")[1], dict((k.decode(), v) for k, v in c.items()), "late>10s", late10, "late>150s", late150, flush=True)
