"""
validate.py -- small-dimension validation of the SOCCQP solver against
independent references, for every branch of the paper.

Independent references (not using KKT/multiplier theory):
  * slice_reference: exact TRS on each slice y1=t + 1-D scan (global value,
    unboundedness trend)
  * multi-start SLSQP (local minimizers, used to test candidate completeness)
  * dense grid / direct enumeration for n=1, b=0 (n=2 angle scan)
"""
import sys, json, time
import numpy as np
import pandas as pd
from soccqp import *
from soccqp import _tangent_min_eig

SEED = 20261117
rng = np.random.default_rng(SEED)


def haar(n):
    Z = rng.normal(size=(n, n))
    Qm, Rm = np.linalg.qr(Z)
    return Qm * np.sign(np.diag(Rm))


def make_Q(n, kind):
    V = haar(n)
    if kind == "indefinite":
        ev = rng.normal(size=n)
    elif kind == "pd":
        ev = rng.uniform(0.3, 2.0, size=n)
    elif kind == "psd_singular":
        ev = rng.uniform(0.3, 2.0, size=n)
        ev[0] = 0.0
    elif kind == "one_negative":
        ev = rng.uniform(0.3, 2.0, size=n)
        ev[0] = -rng.uniform(0.1, 0.6)
    elif kind == "nsd":
        ev = -rng.uniform(0.3, 2.0, size=n)
    elif kind == "zero":
        ev = np.zeros(n)
    else:
        raise ValueError(kind)
    Q = V @ np.diag(ev) @ V.T
    return 0.5 * (Q + Q.T)


def make_b(n, beta):
    b = rng.normal(size=n)
    return b * (beta / np.linalg.norm(b))


def generic_instance(n, beta, qkind, mode="strict"):
    b = make_b(n, beta)
    c = rng.normal(size=n)
    Q = make_Q(n, qkind)
    q = rng.normal(size=n)
    if mode == "strict":
        a = float(b @ c) - abs(rng.normal()) - 0.05
    elif mode == "apex":
        a = float(b @ c)
    elif mode == "infeasible":
        a = float(b @ c) + abs(rng.normal()) + 0.05
    elif mode == "neg_gap_beta_gt1":
        a = float(b @ c) + abs(rng.normal()) + 0.05
    return dict(Q=Q, q=q, b=b, c=c, a=a)


def apex_dual_instance(n, beta, qkind):
    """apex with grad f(c) strictly inside the dual cone => apex is a local min"""
    inst = generic_instance(n, beta, qkind, "apex")
    b, c, Q = inst["b"], inst["c"], inst["Q"]
    e = b / np.linalg.norm(b)
    w = rng.normal(size=n)
    w -= (w @ e) * e
    tau = 1.0 + abs(rng.normal())
    pc = tau * b + 0.3 * tau * w / max(np.linalg.norm(w), 1e-9) * min(1, np.linalg.norm(b))
    inst["q"] = pc - 2 * Q @ c
    return inst


def singular_instance(n, k, beta, lam0=0.7, with_zero_index=False):
    b = make_b(n, beta)
    e = b / beta
    Rm = haar(n)
    Rm[:, 0] = e
    # re-orthonormalize the rest against e
    P = np.eye(n) - np.outer(e, e)
    Z = P @ rng.normal(size=(n, n - 1))
    Zq, _ = np.linalg.qr(Z)
    Rm = np.column_stack([e, Zq[:, :n - 1]])
    Hd = np.r_[1 - beta ** 2, np.ones(n - 1)]
    S = list(range(1, 1 + k)) if not with_zero_index else [0] + list(range(1, k))
    Dq = -lam0 * Hd + rng.uniform(0.3, 1.5, size=n)
    for i in S:
        Dq[i] = -lam0 * Hd[i]
    Q = Rm @ np.diag(Dq) @ Rm.T
    Q = 0.5 * (Q + Q.T)
    c = rng.normal(size=n)
    xs = c + rng.normal(size=n) * 0.8 + 0.5 * beta * e
    a = float(b @ xs - np.linalg.norm(xs - c))
    gg = 2 * (xs - c) - 2 * float(b @ xs - a) * b
    q = -2 * Q @ xs - lam0 * gg
    return dict(Q=Q, q=q, b=b, c=c, a=a), xs


def critical_instance(which):
    beta = 1.5
    h = beta ** 2 - 1
    sh = np.sqrt(h)
    n = 3
    b = np.array([beta, 0, 0.0])
    c = np.array([0.4, 0.3, -0.2])
    a = float(b @ c) - 1.0
    ct = -2 * (c - a * b)
    Hinv_ct = ct.copy()
    Hinv_ct[0] = ct[0] / (1 - beta ** 2)
    Qb = np.zeros((3, 3))
    if which == "bounded_p2":
        Qb[1:, 1:] = np.diag([0.0, 1.0 / h])
    else:
        Qb[0, 0] = 1.0
        Qb[1, 0] = Qb[0, 1] = -1.0 / (2 * sh)
        Qb[1:, 1:] = np.diag([0.0, -1.0 / (2 * h)])
    qhat = np.array([0.0, 0.0, -1.0 / sh])
    qb = qhat + Qb @ Hinv_ct
    return dict(Q=Qb, q=qb, b=b, c=c, a=a)


def ident_singular_beta1(n):
    """||b||=1, q11 = q12 = 0 => det M(lam) == 0 identically (Thm identically-singular)."""
    b = make_b(n, 1.0)
    b = b / np.linalg.norm(b)
    c = rng.normal(size=n)
    a = float(b @ c) - 1.0
    e = b
    P = np.eye(n) - np.outer(e, e)
    Zq, _ = np.linalg.qr(P @ rng.normal(size=(n, n - 1)))
    Rm = np.column_stack([e, Zq[:, :n - 1]])
    Q22 = make_Q(n - 1, "indefinite")
    Qb = np.zeros((n, n))
    Qb[1:, 1:] = Q22
    Q = Rm @ Qb @ Rm.T
    q = rng.normal(size=n)
    return dict(Q=0.5 * (Q + Q.T), q=q, b=b, c=c, a=a)


# ------------------------------------------------------------------ checks
def match_global(res, ref, rtol=1e-5):
    if res["status"] == "unbounded":
        return bool(ref["unbounded"])
    if ref["unbounded"] or not np.isfinite(res["objective"]):
        return False
    scale = 1 + abs(ref["value"])
    return (res["objective"] <= ref["value"] + 1e-5 * scale) and \
           (res["objective"] >= ref["value"] - rtol * scale)


def run_global_category(name, gen, N):
    rows = []
    for it in range(N):
        inst, meta = gen()
        res = solve(inst)
        if meta.get("kind") == "singleton":
            ref = dict(value=f_obj(inst["c"], inst["Q"], inst["q"]), unbounded=False)
        else:
            ref = slice_reference(inst, ngrid=1200)
        ok = match_global(res, ref)
        rows.append(dict(category=name, ok=ok, status=res["status"], bounded=res["bounded"],
                         cert=res["global_certificate"], cert_type=res.get("cert_type", ""), n=len(inst["q"]), beta=float(np.linalg.norm(inst["b"])),
                         obj=res["objective"], ref=ref["value"], ref_unb=ref["unbounded"],
                         n_kkt=res["n_kkt"], n_local=res["n_local"], unresolved=res["unresolved"],
                         **meta))
        if not ok:
            rows[-1]["inst"] = inst
    return rows


def local_completeness(inst, res, nstarts=25):
    """Every SLSQP point that converged to a KKT point must be in all_kkt."""
    miss = 0
    tot = 0
    n = len(inst["q"])
    R = reduce_instance(inst["Q"], inst["q"], inst["b"], inst["c"], inst["a"])
    W = R["W"]
    cons, jac = nlp_funcs(inst)
    starts = feasible_starts(inst, nstarts, int(rng.integers(1 << 30)))
    for x0 in starts:
        try:
            r = minimize(lambda x: f_obj(x, inst["Q"], inst["q"]), x0, jac=lambda x: 2 * inst["Q"] @ x + inst["q"],
                         method="SLSQP", constraints=[dict(type="ineq", fun=cons, jac=jac)],
                         options=dict(maxiter=400, ftol=1e-13))
        except Exception:
            continue
        if not r.success:
            continue
        x = r.x
        s = cons(x)
        if s[0] < -1e-7 or s[1] < -1e-7:
            continue
        if np.linalg.norm(x) > 1e3:
            continue
        # skip points at the apex or with vanishing gradient (degenerate)
        gg = 2 * (x - inst["c"]) - 2 * (inst["b"] @ x - inst["a"]) * inst["b"]
        y = W.T @ x
        tot += 1
        found = any(np.linalg.norm(k["y"] - y) <= 1e-3 * (1 + np.linalg.norm(y)) for k in res["all_kkt"])
        if not found:
            # accept if apex
            if np.linalg.norm(x - inst["c"]) <= 1e-4 and abs(inst["b"] @ inst["c"] - inst["a"]) <= 1e-9:
                continue
            miss += 1
    return tot, miss


def main(scale=1.0):
    out = []
    t0 = time.time()
    N = lambda k: max(5, int(k * scale))

    # A. generic strict-feasible instances, all regimes
    for beta in (0.3, 0.7, 1.0, 1.3, 2.0, 5.0):
        for qk in ("indefinite", "pd", "psd_singular", "one_negative", "nsd", "zero"):
            def gen(beta=beta, qk=qk):
                n = int(rng.integers(2, 7))
                bb = beta if beta != 1.0 else 1.0
                return generic_instance(n, bb, qk, "strict"), dict(kind=f"generic_{qk}", beta_target=beta)
            out += run_global_category(f"A_beta{beta}_{qk}", gen, N(12))
    print("A done", time.time() - t0, flush=True)

    # B. apex instances (beta>1) incl. local-min apex
    for beta in (1.3, 2.0, 5.0):
        for qk in ("indefinite", "pd", "one_negative", "nsd"):
            def gen(beta=beta, qk=qk):
                n = int(rng.integers(2, 6))
                inst = apex_dual_instance(n, beta, qk) if rng.random() < 0.5 else generic_instance(n, beta, qk, "apex")
                return inst, dict(kind="apex", beta_target=beta)
            out += run_global_category(f"B_apex_beta{beta}_{qk}", gen, N(12))
    print("B done", time.time() - t0, flush=True)

    # C. parabolic ray (beta=1, a=b'c)
    for qk in ("indefinite", "pd", "psd_singular", "nsd"):
        def gen(qk=qk):
            n = int(rng.integers(2, 6))
            inst = generic_instance(n, 1.0, qk, "apex")
            inst["b"] = inst["b"] / np.linalg.norm(inst["b"])
            inst["a"] = float(inst["b"] @ inst["c"])
            return inst, dict(kind="ray", beta_target=1.0)
        out += run_global_category(f"C_ray_{qk}", gen, N(15))
    # D. singleton beta<1
    def gen():
        n = int(rng.integers(2, 6))
        return generic_instance(n, 0.6, "indefinite", "apex"), dict(kind="singleton", beta_target=0.6)
    out += run_global_category("D_singleton", gen, N(10))
    print("C/D done", time.time() - t0, flush=True)

    # E. interior optimum
    def gen_int():
        n = int(rng.integers(2, 6))
        beta = float(rng.choice([0.5, 1.0, 1.5, 3.0]))
        b = make_b(n, beta)
        c = rng.normal(size=n)
        Q = make_Q(n, "pd")
        x0 = c + 0.3 * rng.normal(size=n) / np.sqrt(n) + 0.1 * b / max(beta, 1e-9)
        a = float(b @ x0) - np.linalg.norm(x0 - c) - 0.5   # x0 strictly feasible
        q = -2 * Q @ x0
        return dict(Q=Q, q=q, b=b, c=c, a=a), dict(kind="interior", beta_target=beta)
    rows = run_global_category("E_interior", gen_int, N(40))
    out += rows
    print("E done", time.time() - t0, flush=True)

    # F. singular multipliers (nullity 1 and 2, also with index 0)
    for (k, z) in ((1, False), (2, False), (3, False), (2, True)):
        for beta in (0.8, 1.0, 1.4, 2.5):
            def gen(k=k, z=z, beta=beta):
                n = int(rng.integers(max(4, k + 2), 8))
                inst, xs = singular_instance(n, k, beta, with_zero_index=z)
                return inst, dict(kind=f"singular_k{k}{'_idx0' if z else ''}", beta_target=beta,
                                  fstar=f_obj(xs, inst["Q"], inst["q"]))
            rows = run_global_category(f"F_singular_k{k}{'_z' if z else ''}_beta{beta}", gen, N(8))
            for r in rows:
                r["fstar_match"] = bool(np.isfinite(r["obj"]) and abs(r["obj"] - r["fstar"]) <= 1e-6 * (1 + abs(r["fstar"])))
            out += rows
    print("F done", time.time() - t0, flush=True)

    # G. identically singular pencil (beta=1, q11=q12=0)
    def gen():
        n = int(rng.integers(3, 7))
        return ident_singular_beta1(n), dict(kind="ident_singular", beta_target=1.0)
    out += run_global_category("G_ident_singular", gen, N(30))

    # H. critical eta*=0 cases from the paper's remark
    crit = []
    for which, expect in (("bounded_p2", "bounded"), ("unbounded_p43", "unbounded")):
        inst = critical_instance(which)
        res = solve(inst)
        ref = slice_reference(inst, ngrid=3000)
        crit.append(dict(which=which, expect=expect, got=res["bounded"], rule=res.get("bound_rule"),
                         p=res["bound_detail"].get("puiseux_p"), ref_unbounded=ref["unbounded"],
                         ok=(res["bounded"] == expect) or (expect == "bounded" and res["bounded"] == "critical")))
    print("H done", time.time() - t0, crit, flush=True)

    # I. infeasible / b=0 / n=1
    inf_rows = []
    for beta in (0.3, 0.8, 1.0):
        for _ in range(N(15)):
            n = int(rng.integers(2, 6))
            inst = generic_instance(n, beta, "indefinite", "infeasible")
            res = solve(inst)
            # independent test: min of ||x-c|| - (b'x-a) strictly positive
            o = minimize(lambda x: np.linalg.norm(x - inst["c"]) - (inst["b"] @ x - inst["a"]), np.zeros(n))
            inf_rows.append(dict(beta=beta, ok=(res["status"] == "infeasible") and o.fun > 1e-9))
    for beta in (1.5, 3.0):
        for _ in range(N(8)):
            n = int(rng.integers(2, 6))
            inst = generic_instance(n, beta, "indefinite", "infeasible")
            res = solve(inst)
            ref = slice_reference(inst, ngrid=1000)
            inf_rows.append(dict(beta=beta, ok=(res["status"] != "infeasible") and match_global(res, ref)))
    print("I done", time.time() - t0, flush=True)

    # J. b = 0 : TRS (compare to n=2 angle scan / n general SLSQP-free brute force)
    b0_rows = []
    for _ in range(N(80)):               # 200 instances at scale 2.5
        n = int(rng.integers(2, 6))
        Q = make_Q(n, "indefinite")
        q = rng.normal(size=n)
        c = rng.normal(size=n)
        a = float(rng.choice([-1.0, -0.3, 0.0, 0.7]))
        inst = dict(Q=Q, q=q, b=np.zeros(n), c=c, a=a)
        res = solve(inst)
        if a > 0:
            b0_rows.append(dict(a=a, ok=res["status"] == "infeasible"))
        elif a == 0:
            b0_rows.append(dict(a=a, ok=abs(res["objective"] - f_obj(c, Q, q)) < 1e-12))
        else:                            # multistart SLSQP on the ball
            best = np.inf
            for _ in range(30):
                u = rng.normal(size=n)
                x0 = c - a * rng.random() * u / np.linalg.norm(u)
                o = minimize(lambda x: f_obj(x, Q, q), x0, jac=lambda x: 2 * Q @ x + q, method="SLSQP",
                             constraints=[dict(type="ineq", fun=lambda x: a * a - (x - c) @ (x - c),
                                               jac=lambda x: -2 * (x - c))],
                             options=dict(ftol=1e-13, maxiter=500))
                if (o.x - c) @ (o.x - c) <= a * a * (1 + 1e-8):
                    best = min(best, o.fun)
            b0_rows.append(dict(a=a, ok=abs(res["objective"] - best) <= 1e-5 * (1 + abs(best))))
    print("J done", time.time() - t0, flush=True)

    # K. n=1
    n1_rows = []
    for _ in range(N(120)):              # 300 instances at scale 2.5
        Q = np.array([[rng.normal()]])
        q = rng.normal(size=1)
        b = rng.normal(size=1) * rng.choice([0.3, 1.0, 2.0])
        c = rng.normal(size=1)
        a = float(rng.normal())
        res = solve(dict(Q=Q, q=q, b=b, c=c, a=a))
        # exact reference: endpoints of |x-c| = b x - a and the stationary point
        feas = lambda x: abs(x - c[0]) <= b[0] * x - a + 1e-9 * (1 + abs(x))
        pts = [-q[0] / (2 * Q[0, 0])] + [(s * c[0] - a) / (s - b[0]) for s in (1, -1) if abs(s - b[0]) > 1e-12]
        pts = [x for x in pts if feas(x)]
        rays = [s for s in (1, -1) if b[0] * s > 1]       # unbounded feasible directions (|b| != 1)
        unb = any(Q[0, 0] < 0 for _ in rays)
        if not pts and not rays:
            ok = res["status"] == "infeasible"
        elif unb:
            ok = res["status"] == "unbounded"
        else:
            best = min(Q[0, 0] * x * x + q[0] * x for x in pts)
            ok = res["status"] != "unbounded" and abs(res["objective"] - best) <= 1e-7 * (1 + abs(best))
        n1_rows.append(dict(ok=bool(ok)))
    print("K done", time.time() - t0, flush=True)

    # L. completeness of KKT candidate list vs SLSQP multistart (beta >= 0.5, strictly feasible)
    comp = []
    for beta in (0.7, 1.0, 1.5, 3.0):
        for qk in ("indefinite", "one_negative"):
            tot = miss = 0
            for _ in range(N(15)):
                n = int(rng.integers(2, 6))
                inst = generic_instance(n, beta, qk, "strict")
                res = solve(inst)
                tt, mm = local_completeness(inst, res, nstarts=12)
                tot += tt
                miss += mm
            comp.append(dict(beta=beta, qkind=qk, slsqp_points=tot, missing_from_kkt_list=miss))
    print("L done", time.time() - t0, flush=True)

    # M. apex local test (Remark of the paper) and a few exact checks
    Q = np.array([[1.0, 0], [0, -1.0]]); q = np.array([1.0, 0]); b = np.array([2.0, 0]); c = np.zeros(2); a = 0.0
    ap = apex_tests(dict(Q=Q, q=q, b=b, c=c, a=a))
    remark = dict(ell=ap["ell"], chi=ap["chi"], global_min=ap["global_min"], local=ap["local_min"], strict=ap["strict_local"])
    print("remark apex", remark)
    return out, crit, inf_rows, b0_rows, n1_rows, comp, remark


if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    out, crit, inf_rows, b0_rows, n1_rows, comp, remark = main(scale)
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "inst"} for r in out])
    df.to_csv("validation_global.csv", index=False)
    summ = df.groupby("category").agg(instances=("ok", "count"), agree=("ok", "sum"),
                                       certified=("cert", "mean"), unbounded=("status", lambda s: (s == "unbounded").mean()),
                                       unresolved=("unresolved", "sum")).reset_index()
    summ.to_csv("validation_summary.csv", index=False)
    print(summ.to_string())
    bad = df[~df["ok"]]
    print("TOTAL", len(df), "disagree", len(bad))
    print(bad.head(20).to_string())
    json.dump(dict(crit=crit, inf=pd.DataFrame(inf_rows).groupby("beta")["ok"].agg(["count", "sum"]).reset_index().to_dict("records"),
                   b0=pd.DataFrame(b0_rows).groupby("a")["ok"].agg(["count", "sum"]).reset_index().to_dict("records"),
                   n1=dict(count=len(n1_rows), ok=int(sum(r["ok"] for r in n1_rows))),
                   comp=comp, remark=remark), open("validation_extra.json", "w"), indent=1, default=float)
    print(json.dumps(dict(crit=crit, comp=comp, remark=remark), indent=1, default=float))
    import pickle
    pickle.dump([r for r in out if not r["ok"]], open("validation_failures.pkl", "wb"))
