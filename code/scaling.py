"""Running time by stage.  Usage: python scaling.py [100,500,1000,2000,4000]"""
import sys, time
import numpy as np, pandas as pd
import experiments as E
from soccqp import solve
dims = [int(z) for z in (sys.argv[1] if len(sys.argv) > 1 else "100,500,1000,2000,4000").split(",")]
rows = []
solve(E.inst_generic(50, 1.4, np.random.default_rng(0)))      # warm-up
for n in dims:
    for rep in range(1, (1 if n >= 4000 else 3) + 1):
        inst = E.inst_generic(n, 1.4, np.random.default_rng([E.SEED, n, 2, rep]))
        t0 = time.perf_counter(); res = solve(inst); t = time.perf_counter() - t0
        rows.append(dict(n=n, rep=rep, total=t, **res["timing"]))
        print(n, rep, f"{t:.2f}s", flush=True)
        pd.DataFrame(rows).to_csv("scaling.csv", index=False)
print(pd.DataFrame(rows).groupby("n").mean().drop(columns="rep").round(3).to_string())
