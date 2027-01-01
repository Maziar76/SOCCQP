"""Targeted tests T1-T6.  Usage: python targeted.py"""
import numpy as np, pandas as pd, warnings
from scipy.optimize import minimize
from soccqp import *
warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261117)

def orth(n):
    Z, R = np.linalg.qr(rng.normal(size=(n, n)))
    return Z * np.sign(np.diag(R))

def sym(n, lo=-1.0, hi=1.5):
    V = orth(n)
    return V @ np.diag(rng.uniform(lo, hi, n)) @ V.T

def match(res, ref):
    if res["status"] == "unbounded" or ref["unbounded"]:
        return res["status"] == "unbounded" and ref["unbounded"]
    return abs(res["objective"] - ref["value"]) <= 1e-5 * (1 + abs(ref["value"]))

def T1(reps=8):
    """||b||=1, c1<0, q11=0: all sub-cases of the theorem."""
    rows = []
    for kind in ("pd", "indefinite", "psd_singular"):
        for case in ("q12", "phi_neg", "phi_pos", "psi_zero", "psi_neg"):
            if kind == "pd" and case == "psi_neg":
                continue                      # psi = 0 necessarily
            for _ in range(reps):
                n = int(rng.integers(3, 7)); m = n - 1
                ev = rng.uniform(0.3, 2.0, m)
                if kind == "indefinite": ev[0] = -rng.uniform(0.3, 1.0)
                if kind == "psd_singular": ev[0] = 0.0
                V = orth(m); Q22 = V @ np.diag(ev) @ V.T
                Qb = np.zeros((n, n)); Qb[1:, 1:] = Q22
                yc = rng.normal(size=n); g = rng.uniform(0.5, 1.5)     # g = b'c - a
                c1, c2 = -2 * g, -2 * yc[1:]
                ls = min(ev.min(), 0.0)
                q1 = c1 * ls
                q2 = rng.normal(size=m)
                v0 = V[:, 0]
                if case == "psi_zero" and kind != "pd":
                    r = q2 - ls * c2
                    q2 = q2 - (v0 @ r) * v0
                if case == "psi_neg":
                    r = q2 - ls * c2
                    q2 = q2 + (np.sign(v0 @ r or 1) - v0 @ r) * v0
                if case == "phi_neg": q1 -= 0.5
                if case == "phi_pos": q1 += 0.5
                if case == "q12":
                    q12 = rng.normal(size=m); Qb[1:, 0] = Qb[0, 1:] = q12
                e1 = np.eye(n)[0]; W = orth(n); b = W @ e1
                c = W @ yc; qb = np.r_[q1, q2]
                inst = dict(Q=W @ Qb @ W.T, q=W @ qb, b=b, c=c, a=float(b @ c) - g)
                expect = case in ("q12", "phi_neg", "psi_neg")        # unbounded?
                res = solve(inst); ref = slice_reference(inst, ngrid=1200)
                rows.append(dict(ok=(res["status"] == "unbounded") == expect,
                                 ref_ok=ref["unbounded"] == expect, kind=kind, case=case))
    return rows

def T2(N=120):
    """Apex with ell* = 0.  Exact reference: c is a strict local minimizer iff d(u*)' Q d(u*) > 0,
    u* = -U'pc/||U'pc||."""
    rows = []
    while len(rows) < N:
        n = int(rng.integers(2, 6)); beta = rng.uniform(1.2, 3.0); h = beta**2 - 1
        W = orth(n); e = W[:, 0]; U = W[:, 1:]; b = beta * e
        Q = sym(n, -1.5, 1.5); c = rng.normal(size=n)
        w = rng.normal(size=n - 1); w /= np.linalg.norm(w)
        pc = np.sqrt(h) * e + U @ w
        d = e - np.sqrt(h) * U @ w
        H = float(d @ Q @ d)
        if abs(H) < 0.05: continue
        inst = dict(Q=Q, q=pc - 2 * Q @ c, b=b, c=c, a=float(b @ c))
        ap = apex_tests(inst)
        rows.append(dict(ok=ap["local_min"] == (H > 0), local=H > 0))
    return rows

def lower_neighbor(inst, x, r=1e-2, starts=12):
    Q, q = inst["Q"], inst["q"]; cons, jac = nlp_funcs(inst)
    f0 = f_obj(x, Q, q)
    for _ in range(starts):
        x0 = x + 0.5 * r * rng.normal(size=len(x)) / np.sqrt(len(x))
        o = minimize(lambda z: f_obj(z, Q, q), x0, jac=lambda z: 2 * Q @ z + q, method="SLSQP",
                     constraints=[dict(type="ineq", fun=cons, jac=jac),
                                  dict(type="ineq", fun=lambda z: r * r - (z - x) @ (z - x))],
                     options=dict(ftol=1e-14, maxiter=300))
        z = o.x
        if (np.linalg.norm(z - inst["c"]) - (inst["b"] @ z - inst["a"]) <= 1e-9
                and np.linalg.norm(z - x) <= 1.01 * r and f_obj(z, Q, q) < f0 - 1e-8 * (1 + abs(f0))):
            return True
    return False

def random_inst(n, beta):
    b = rng.normal(size=n); b *= beta / np.linalg.norm(b); c = rng.normal(size=n)
    return dict(Q=sym(n), q=rng.normal(size=n), b=b, c=c, a=float(b @ c) - abs(rng.normal()) - 0.05)

def T3_T6(N=300):
    t3, t6 = [], []
    for _ in range(N):
        n = int(rng.integers(2, 6)); inst = random_inst(n, rng.choice([0.7, 1.0, 1.5, 3.0]))
        res = solve(inst)
        if "all_kkt" not in res: continue
        R = reduce_instance(inst["Q"], inst["q"], inst["b"], inst["c"], inst["a"])
        for k in res["all_kkt"]:
            if not k["type"].endswith("boundary") or k["degenerate_psd"]: continue
            x = R["W"] @ k["y"]
            if np.linalg.norm(x) > 1e2: continue
            low = lower_neighbor(inst, x)
            t3.append(dict(ok=low != k["second_order_ok"], local=k["second_order_ok"]))
            if k["second_order_ok"]:
                ev = np.linalg.eigvalsh(R["Qb"] + k["lam"] * R["H"])
                t6.append(dict(ok=int((ev < -1e-7).sum()) <= 1))
    return t3, t6

def T4(N=80):
    """Singular multiplier: KKT point on the right branch, on the wrong branch, or inconsistent."""
    rows = []
    for it in range(N):
        mode = ("inside", "outside", "inconsistent")[it % 3]
        k = 1 + it % 2; n = int(rng.integers(k + 2, 7)); beta = [0.7, 1.0, 1.4, 2.5][it % 4]
        W = orth(n); e = W[:, 0]; b = beta * e; lam = 0.7
        Hd = np.r_[1 - beta**2, np.ones(n - 1)]
        D = -lam * Hd + rng.uniform(0.3, 1.5, n); D[1:1 + k] = -lam * Hd[1:1 + k]
        Q = W @ np.diag(D) @ W.T; c = rng.normal(size=n)
        xs = c + 0.8 * rng.normal(size=n) + 0.5 * b
        r = np.linalg.norm(xs - c)
        a = float(b @ xs) + (r if mode == "outside" else -r)
        q = -2 * Q @ xs - lam * (2 * (xs - c) - 2 * (b @ xs - a) * b)
        if mode == "inconsistent": q = q + W[:, 1]
        inst = dict(Q=Q, q=q, b=b, c=c, a=a)
        res = solve(inst)
        if res["status"] == "infeasible": continue
        rows.append(dict(ok=match(res, slice_reference(inst, ngrid=1500)), mode=mode))
    return rows

def T5(N=40):
    """Q PSD singular, strictly feasible minimizers exist."""
    rows = []
    for _ in range(N):
        n = int(rng.integers(2, 6)); beta = rng.choice([0.7, 1.0, 1.5])
        inst = random_inst(n, beta); V = orth(n)
        ev = rng.uniform(0.3, 2.0, n); ev[0] = 0.0
        Q = V @ np.diag(ev) @ V.T
        u = rng.normal(size=n); u /= np.linalg.norm(u)
        xs = inst["c"] + 0.3 * (inst["b"] @ inst["c"] - inst["a"]) / (1 + beta) * u
        inst.update(Q=Q, q=-2 * Q @ xs)
        x_ln = np.linalg.pinv(Q) @ (-0.5 * inst["q"])
        infeas = np.linalg.norm(x_ln - inst["c"]) > inst["b"] @ x_ln - inst["a"]
        res = solve(inst)
        ok = abs(res["objective"] - f_obj(xs, Q, inst["q"])) <= 1e-6 * (1 + abs(res["objective"]))
        rows.append(dict(ok=ok, least_norm_infeasible=bool(infeas)))
    return rows

if __name__ == "__main__":
    out = {"T1": T1(), "T2": T2(), "T4": T4(), "T5": T5()}
    out["T3"], out["T6"] = T3_T6()
    rows = [dict(test=k, **r) for k, v in out.items() for r in v]
    pd.DataFrame(rows).to_csv("targeted.csv", index=False)
    for k, v in sorted(out.items()):
        print(k, "instances/points:", len(v), "correct:", sum(r["ok"] for r in v))
    d = pd.DataFrame(rows)
    print(d[~d.ok.astype(bool)].dropna(axis=1, how="all").to_string())
    print("T1 reference correct:", sum(r["ref_ok"] for r in out["T1"]))
