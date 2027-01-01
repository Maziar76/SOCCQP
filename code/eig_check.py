"""Run the eigenvalue route next to the grid solver on every validation and targeted
instance.  SLSQP checks are those already inside validate.py and targeted.py.
Usage: python eig_check.py targeted   |   python eig_check.py validate [scale]"""
import sys, warnings, collections
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import soccqp as S, soccqp_paper as P

grid_solve = S.solve
T, bad = collections.Counter(), []

def eig_value(Q, q, b, c, a):
    nb = np.linalg.norm(b)
    R = S.reduce_instance(Q, q, b, c, a); D = P.Data(R)
    if nb >= 1 - 1e-12:
        r = P.solve(Q, q, b, c, a)
        if r["status"].startswith("unb"):
            return "unbounded", None
        if r["value"] is not None:
            return "value", r["value"]
        if S.boundedness(R)["status"] == "bounded" and r["points"]:
            return "value", min(p["value"] for p in r["points"])
        if r["status"] == "unresolved":
            # eta* = 0: boundedness is left open by soccqp_paper; compare the candidates only
            vals = [p["value"] for p in r["points"]]
            g2 = lambda x: (x - c) @ (x - c) - (b @ x - a) ** 2
            vals += [m["x0"] @ Q @ m["x0"] + q @ m["x0"] + m["lam"] * g2(m["x0"])
                     for m in r["families"] if m["lam"] is not None]
            if vals:
                T["(boundedness taken from grid solver)"] += 1
                return "value", min(vals)
        return "no value", None
    pts, fam, unres = [], [], []
    P.generate(D, pts, fam, unres)
    vals = [D.f(p["y"]) for p in pts]
    # continuous families: f is constant on each, f = L(y0, lam); keep the nonempty ones
    vals += [D.f(m["y0"]) + m["lam"] * D.g(m["y0"]) for m in fam
             if m["lam"] is not None and (m["N"].shape[1] < 2 or S.singular_family(m["lam"], R)[0])]
    y0 = np.linalg.lstsq(2 * D.Qb, -D.qb, rcond=None)[0]
    if np.linalg.eigvalsh(D.Qb)[0] >= 0 and D.g(y0) < 0 and D.branch(y0) > 0:
        vals.append(D.f(y0))
    return ("value", min(vals)) if vals else ("no value", None)

def both(inst, *args, **kw):
    res = grid_solve(inst, *args, **kw)
    Q, q, b, c, a = (np.asarray(inst[k], float) for k in ("Q", "q", "b", "c", "a"))
    nb = np.linalg.norm(b)
    ray = abs(nb - 1) <= 1e-12 and abs(b @ c - a) <= 1e-12 * (1 + abs(a))
    single = nb < 1 - 1e-12 and abs(b @ c - a) <= 1e-12 * (1 + abs(a))
    if len(q) == 1 or nb <= 1e-14 or ray or single or res["status"] == "infeasible":
        T["no lambda search"] += 1
        return res
    try:
        how, v = eig_value(Q, q, b, c, a)
    except Exception as err:
        how, v = "error: " + type(err).__name__, None
    g = res["objective"]
    if res["status"] == "unbounded":
        out = "agree" if how == "unbounded" else "DIFFER" if how == "value" else how
    elif how == "value":
        out = "agree" if abs(v - g) <= 1e-5 * (1 + abs(g)) else "DIFFER"
    else:
        out = "DIFFER" if how == "unbounded" else how
    T[out] += 1
    if out != "agree":
        bad.append(dict(outcome=out, n=len(q), norm_b=nb, grid_status=res["status"], grid=g, eig=v))
    return res

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "targeted":
        import targeted as M
        M.solve = both
        M.lower_neighbor = lambda *a, **k: False          # SLSQP search already done by targeted.py
        M.T1(); M.T4(); M.T5(); M.T3_T6()
    else:
        import validate as M
        M.solve = both
        M.slice_reference = lambda *a, **k: dict(value=0.0, unbounded=False)   # done by validate.py
        M.main(float(sys.argv[2]) if len(sys.argv) > 2 else 2.5)
    print("eigenvalue vs grid:", dict(T))
    pd.DataFrame(bad).to_csv(f"eig_check_{what}.csv", index=False)
