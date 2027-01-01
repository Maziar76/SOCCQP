"""Eigenvalue (QZ) vs grid search vs SLSQP: values and times.
Usage: python compare_table.py 100,500      (needs results_instances.csv for SLSQP)"""
import sys, os, time, warnings
import numpy as np, pandas as pd
import experiments as E, soccqp as S, soccqp_paper as P
warnings.filterwarnings("ignore")

def eig_value(inst):
    """Global value from the eigenvalue route (Algorithm 1 candidates)."""
    Q, q, b, c, a = (inst[k] for k in ("Q", "q", "b", "c", "a"))
    nb = np.linalg.norm(b)
    R = S.reduce_instance(Q, q, b, c, a); D = P.Data(R)
    pts, fam, unres = [], [], []
    if nb >= 1 - 1e-12:
        r = P.solve(Q, q, b, c, a)
        if r["status"].startswith("unb"):
            return None, "unbounded"
        if r["value"] is not None:
            return r["value"], "certified"
        if S.boundedness(R)["status"] != "bounded" or not r["points"]:
            return None, "not certified"
        # coercive case: the minimum is attained, so take the best candidate
        rule = str(S.boundedness(R).get("rule", ""))
        return min(p["value"] for p in r["points"]), "enumeration " + rule
    P.generate(D, pts, fam, unres)            # compact region: the minimum is a candidate
    vals = [D.f(p["y"]) for p in pts]
    y0 = np.linalg.lstsq(2 * D.Qb, -D.qb, rcond=None)[0]
    if np.linalg.eigvalsh(D.Qb)[0] >= 0 and D.g(y0) < 0 and D.branch(y0) > 0:
        vals.append(D.f(y0))
    return (min(vals), "compact") if vals else (None, "no candidate")

def timed(fun, *a):
    t = time.perf_counter(); out = fun(*a)
    return out, time.perf_counter() - t

dims = [int(z) for z in (sys.argv[1] if len(sys.argv) > 1 else "100,500").split(",")]
rows = pd.read_csv("compare_table.csv").to_dict("records") if os.path.exists("compare_table.csv") else []
done = {(r["n"], r["cls"], r["rep"]) for r in rows}
old = pd.read_csv("results_instances.csv") if os.path.exists("results_instances.csv") else None
skip = ("ball_b0_TRS", "parabolic_ray")       # solved by closed routines, no method to compare
for n in dims:
    for ci, (name, gen) in enumerate(E.CLASSES):
        for rep in (1, 2, 3):
            if name in skip or (n, name, rep) in done:
                continue
            inst = gen(n, np.random.default_rng([E.SEED, n, ci, rep]))
            g, tg = timed(S.solve, inst)
            (v, how), te = timed(eig_value, inst)
            row = dict(n=n, cls=name, rep=rep, eig=v, grid=None if g["status"] == "unbounded" else g["objective"],
                       eig_how=how, t_eig=te, t_grid=tg, slsqp=np.nan, t_slsqp=np.nan)
            if old is not None:
                m = old[(old.n == n) & (old.cls == name) & (old.rep == rep)]
                if len(m):
                    row.update(slsqp=m.slsqp_best.iloc[0], t_slsqp=m.slsqp_time.iloc[0])
            rows.append(row); pd.DataFrame(rows).to_csv("compare_table.csv", index=False)
            print(n, name, rep, how, f"eig {te:.2f}s grid {tg:.2f}s", flush=True)

d = pd.DataFrame(rows)
for c in ("eig", "grid", "slsqp"):
    d[c] = pd.to_numeric(d[c])
rel = lambda a, b: (a - b).abs() / (1 + b.abs())
d["same_eig_grid"] = (rel(d.eig, d.grid) <= 1e-5) | (d.eig.isna() & d.grid.isna())
d["slsqp_same"] = rel(d.slsqp, d.grid) <= 1e-4
out = d.groupby(["cls", "n"]).agg(inst=("rep", "count"), eig_grid=("same_eig_grid", "sum"),
        slsqp=("slsqp_same", "sum"), t_eig=("t_eig", "mean"), t_grid=("t_grid", "mean"),
        t_slsqp=("t_slsqp", "mean")).reset_index()
out.columns = ["class", "n", "inst", "eig=grid", "SLSQP=grid", "eig (s)", "grid (s)", "SLSQP (s)"]
print(out.to_string(index=False))
open("tab_compare.tex", "w").write(out.to_latex(index=False, float_format="%.3g", escape=True, na_rep="--"))
