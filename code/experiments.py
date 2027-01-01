"""
experiments.py -- large-scale numerical study of the SOCCQP procedure.

For every (n, class, replication) instance we run
  * the proposed multiplier-based procedure           (soccqp.solve)
  * the independent exact slice reference             (soccqp.slice_reference)
  * multi-start SLSQP on the ORIGINAL SOC             (all n)
  * trust-constr (secondary, n <= 100 only)

Usage:  python experiments.py [dims comma-separated] [reps]
"""
import sys, time, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize, NonlinearConstraint, BFGS
from soccqp import *
from soccqp import _tangent_min_eig

SEED = 20261117
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
except Exception:
    pass


# ------------------------------------------------------------ generators
def haar(n, rng):
    Z = rng.normal(size=(n, n))
    Qm, Rm = np.linalg.qr(Z)
    return Qm * np.sign(np.diag(Rm))


def spectrum_Q(n, rng, frac=0.02, neg=(0.15, 0.45), pos=(0.8, 2.0)):
    k = min(max(2, int(round(frac * n))), n - 2)
    ev = np.r_[-rng.uniform(*neg, size=k), rng.uniform(*pos, size=n - k)]
    V = haar(n, rng)
    Q = V @ np.diag(ev) @ V.T
    return 0.5 * (Q + Q.T)


def rand_b(n, beta, rng):
    b = rng.normal(size=n)
    return b * (beta / np.linalg.norm(b))


def inst_generic(n, beta, rng, frac=0.02, neg=(0.15, 0.45)):
    Q = spectrum_Q(n, rng, frac, neg)
    b = rand_b(n, beta, rng)
    c = rng.normal(scale=0.25, size=n)
    q = rng.normal(scale=0.5, size=n)
    return dict(Q=Q, q=q, b=b, c=c, a=float(b @ c) - 2.5)


def inst_unbounded(n, beta, rng):
    b = rand_b(n, beta, rng)
    e = b / beta
    smax = np.sqrt(beta ** 2 - 1.0)
    P = np.eye(n) - np.outer(e, e)
    u = P @ rng.normal(size=n)
    u /= np.linalg.norm(u)
    d0 = e + 0.6 * smax * u
    d0 /= np.linalg.norm(d0)
    Q = np.eye(n) - 3.0 * np.outer(d0, d0)
    c = rng.normal(scale=0.25, size=n)
    q = rng.normal(scale=0.5, size=n)
    return dict(Q=0.5 * (Q + Q.T), q=q, b=b, c=c, a=float(b @ c) - 2.5)


def inst_apex(n, beta, rng, local=True, unbounded=False):
    inst = inst_unbounded(n, beta, rng) if unbounded else inst_generic(n, beta, rng)
    inst["a"] = float(inst["b"] @ inst["c"])
    if local:
        e = inst["b"] / beta
        w = rng.normal(size=n)
        w -= (w @ e) * e
        w *= 0.4 * beta / np.linalg.norm(w)
        tau = 1.0
        pc = tau * inst["b"] + tau * w * 0.5
        inst["q"] = pc - 2 * inst["Q"] @ inst["c"]
    return inst


def inst_ray(n, rng):
    inst = inst_generic(n, 1.0, rng)
    inst["b"] = inst["b"] / np.linalg.norm(inst["b"])
    inst["a"] = float(inst["b"] @ inst["c"])
    return inst


def inst_ball(n, rng):
    Q = spectrum_Q(n, rng)
    return dict(Q=Q, q=rng.normal(scale=0.5, size=n), b=np.zeros(n), c=rng.normal(scale=0.25, size=n), a=-2.5)


def inst_singular(n, k, beta, rng, lam0=0.7):
    b = rand_b(n, beta, rng)
    e = b / beta
    P = np.eye(n) - np.outer(e, e)
    Zq, _ = np.linalg.qr(P @ rng.normal(size=(n, n - 1)))
    Rm = np.column_stack([e, Zq[:, :n - 1]])
    Hd = np.r_[1 - beta ** 2, np.ones(n - 1)]
    Dq = -lam0 * Hd + rng.uniform(0.3, 1.5, size=n)
    Dq[1:1 + k] = -lam0 * Hd[1:1 + k]
    Q = Rm @ np.diag(Dq) @ Rm.T
    Q = 0.5 * (Q + Q.T)
    c = rng.normal(scale=0.25, size=n)
    xs = c + rng.normal(scale=0.8 / np.sqrt(n) * 3, size=n) + 0.5 * beta * e
    a = float(b @ xs - np.linalg.norm(xs - c))
    gg = 2 * (xs - c) - 2 * float(b @ xs - a) * b
    q = -2 * Q @ xs - lam0 * gg
    return dict(Q=Q, q=q, b=b, c=c, a=a, fstar=f_obj(xs, Q, q))


def inst_ident(n, rng):
    b = rand_b(n, 1.0, rng)
    b /= np.linalg.norm(b)
    c = rng.normal(scale=0.25, size=n)
    a = float(b @ c) - 2.5
    P = np.eye(n) - np.outer(b, b)
    Zq, _ = np.linalg.qr(P @ rng.normal(size=(n, n - 1)))
    Rm = np.column_stack([b, Zq[:, :n - 1]])
    V = haar(n - 1, rng)
    ev = np.r_[-rng.uniform(0.02, 0.06, size=2), rng.uniform(0.8, 2.0, size=n - 3)]
    Qb = np.zeros((n, n))
    Qb[1:, 1:] = V @ np.diag(ev) @ V.T
    Q = Rm @ Qb @ Rm.T
    q = rng.normal(scale=0.5, size=n)
    q = q - (b @ q) * b + 1.0 * b            # q1 = +1  =>  phi = q1 + alpha*lmin > 0 : bounded
    return dict(Q=0.5 * (Q + Q.T), q=q, b=b, c=c, a=a)


CLASSES = [
    ("beta_0.8_generic", lambda n, r: inst_generic(n, 0.8, r)),
    ("beta_1.0_generic", lambda n, r: inst_generic(n, 1.0, r)),
    ("beta_1.4_generic", lambda n, r: inst_generic(n, 1.4, r)),
    ("beta_1.4_heavy_neg", lambda n, r: inst_generic(n, 1.4, r, frac=0.10, neg=(0.15, 0.45))),
    ("beta_1.4_unbounded", lambda n, r: inst_unbounded(n, 1.4, r)),
    ("apex_local", lambda n, r: inst_apex(n, 1.4, r, local=True)),
    ("apex_nonlocal", lambda n, r: inst_apex(n, 1.4, r, local=False)),
    ("apex_local_unbounded", lambda n, r: inst_apex(n, 1.4, r, local=True, unbounded=True)),
    ("parabolic_ray", lambda n, r: inst_ray(n, r)),
    ("ball_b0_TRS", lambda n, r: inst_ball(n, r)),
    ("singular_nullity1", lambda n, r: inst_singular(n, 1, 1.4, r)),
    ("singular_nullity2", lambda n, r: inst_singular(n, 2, 1.4, r)),
    ("ident_singular_beta1", lambda n, r: inst_ident(n, r)),
]


# ------------------------------------------------------------ baselines
def run_trust(inst, starts=2, maxiter=300):
    Q, q = inst["Q"], inst["q"]
    cons, jac = nlp_funcs(inst)
    con = NonlinearConstraint(cons, lb=np.zeros(2), ub=np.full(2, np.inf), jac=jac, hess=BFGS())
    best = np.nan
    t0 = time.perf_counter()
    for x0 in feasible_starts(inst, starts, 7):
        try:
            r = minimize(lambda x: f_obj(x, Q, q), x0, method="trust-constr", jac=lambda x: 2 * Q @ x + q,
                         hess=lambda x: 2 * Q, constraints=[con],
                         options=dict(maxiter=maxiter, gtol=1e-8, xtol=1e-10, verbose=0))
            viol = float(np.linalg.norm(r.x - inst["c"]) - (inst["b"] @ r.x - inst["a"]))
            if viol <= 1e-7 * (1 + np.linalg.norm(r.x - inst["c"])):
                v = f_obj(r.x, Q, q)
                best = v if not np.isfinite(best) else min(best, v)
        except Exception:
            pass
    return best, time.perf_counter() - t0


def ball_slsqp(inst):
    Q, q, c, a = inst["Q"], inst["q"], inst["c"], inst["a"]
    best = np.inf
    rng = np.random.default_rng(3)
    for _ in range(4):
        x0 = c + rng.normal(size=len(c)) * 0.01
        o = minimize(lambda x: f_obj(x, Q, q), x0, jac=lambda x: 2 * Q @ x + q, method="SLSQP",
                     constraints=[dict(type="ineq", fun=lambda x: a * a - (x - c) @ (x - c),
                                        jac=lambda x: -2 * (x - c))], options=dict(maxiter=500, ftol=1e-12))
        if (o.x - c) @ (o.x - c) <= a * a * (1 + 1e-6):
            best = min(best, o.fun)
    return best


def run_instance(n, rep, name, inst, do_trust):
    row = dict(n=n, rep=rep, cls=name, beta=float(np.linalg.norm(inst["b"])))
    t0 = time.perf_counter()
    res = solve(inst)
    row["alg_time"] = time.perf_counter() - t0
    for k in ("branch", "status", "bounded", "bound_rule", "cert_type", "coercive"):
        row[k] = res.get(k, "")
    row["alg_obj"] = res["objective"]
    row["global_cert"] = res["global_certificate"]
    row["n_poles"] = res["n_poles"]
    row["n_roots"] = res["n_regular_roots"]
    row["n_kkt"] = res["n_kkt"]
    row["n_local"] = res["n_local"]
    row["n_strict"] = res["n_strict"]
    row["n_degenerate"] = res["n_degenerate"]
    row["n_sing_flags"] = res["n_singular_flags"]
    row["unresolved"] = res["unresolved"]
    row["orig_feasible"] = res.get("original_feasible", np.nan)
    row["evaluator_calls"] = res.get("evaluator_calls", 0)
    for k, v in res["timing"].items():
        row["t_" + k] = v
    if res.get("apex"):
        ap = res["apex"]
        row.update(apex_ell=ap["ell"], apex_chi=ap["chi"], apex_global=bool(ap["global_min"]),
                   apex_local=bool(ap["local_min"]), apex_strict=bool(ap["strict_local"]))
    # best candidate details
    if res["candidates"]:
        b0 = res["candidates"][0]
        row["best_type"] = b0["type"]
        row["best_lambda"] = b0["lam"]
        row["best_stat_res"] = b0["stat_res"]
        row["best_min_tangent_eig"] = b0["min_tangent_eig"]
    if "fstar" in inst and np.isfinite(res["objective"]):
        row["fstar_err"] = abs(res["objective"] - inst["fstar"])
    # independent exact reference (slice scan); not for b=0
    if name != "ball_b0_TRS":
        t0 = time.perf_counter()
        ref = slice_reference(inst, ngrid=3000)
        row["ref_time"] = time.perf_counter() - t0
        row["ref_value"] = ref["value"]
        row["ref_unbounded"] = ref["unbounded"]
        if res["status"] == "unbounded":
            row["gap_vs_ref"] = 0.0 if ref["unbounded"] else np.nan
            row["agree_ref"] = bool(ref["unbounded"])
        elif np.isfinite(res["objective"]) and np.isfinite(ref["value"]):
            row["gap_vs_ref"] = res["objective"] - ref["value"]
            row["agree_ref"] = bool((not ref["unbounded"]) and abs(row["gap_vs_ref"]) <= 1e-5 * (1 + abs(ref["value"])))
        else:
            row["agree_ref"] = False
    # SLSQP on the original SOC
    t0 = time.perf_counter()
    if name == "ball_b0_TRS":
        sb = ball_slsqp(inst)
        row["slsqp_best"] = sb
        row["slsqp_time"] = time.perf_counter() - t0
    else:
        sl = run_slsqp(inst, starts=5, maxiter=400, seed=SEED + n + rep, time_limit=90)
        row["slsqp_best"] = sl["best"]
        row["slsqp_time"] = sl["total_time"]
        row["slsqp_runs"] = len(sl["runs"])
        row["slsqp_feasible_runs"] = sum(1 for r_ in sl["runs"] if r_["feasible"])
    if np.isfinite(row.get("slsqp_best", np.nan)) and np.isfinite(res["objective"]):
        row["gap_vs_slsqp"] = res["objective"] - row["slsqp_best"]     # <= 0 means algorithm at least as good
    if do_trust and name not in ("ball_b0_TRS",) and res["status"] != "unbounded":
        tb, tt = run_trust(inst)
        row["trust_best"] = tb
        row["trust_time"] = tt
        if np.isfinite(tb) and np.isfinite(res["objective"]):
            row["gap_vs_trust"] = res["objective"] - tb
    return row, res


def main(dims, reps, tag="results"):
    import os, gc
    rows, cand_rows = [], []
    done = set()
    if os.path.exists(f"{tag}_instances.csv"):
        prev = pd.read_csv(f"{tag}_instances.csv")
        rows = prev.to_dict("records")
        done = set(zip(prev.n, prev.cls, prev.rep))
        if os.path.exists(f"{tag}_candidates.csv"):
            cand_rows = pd.read_csv(f"{tag}_candidates.csv").to_dict("records")
    t_all = time.time()
    for n in dims:
        for ci, (name, gen) in enumerate(CLASSES):
            for rep in range(1, reps + 1):
                if (n, name, rep) in done:
                    continue
                rng = np.random.default_rng([SEED, n, ci, rep])
                inst = gen(n, rng)
                row, res = run_instance(n, rep, name, inst, do_trust=(n <= 100))
                rows.append(row)
                for j, c_ in enumerate(res["candidates"][:50], 1):
                    cand_rows.append(dict(n=n, rep=rep, cls=name, rank=j, type=c_["type"], lam=c_["lam"], obj=c_["obj"],
                                          min_tangent_eig=c_["min_tangent_eig"], strict=c_["strict_local"],
                                          degenerate=c_["degenerate_psd"]))
                print(f"n={n:5d} rep={rep} {name:24s} {row['status']:24s} {row.get('cert_type',''):20s}"
                      f" alg={row['alg_time']:.2f}s ref_ok={row.get('agree_ref')} gapSLSQP={row.get('gap_vs_slsqp', np.nan):.2e}"
                      f" [{time.time()-t_all:.0f}s]", flush=True)
                pd.DataFrame(rows).to_csv(f"{tag}_instances.csv", index=False)
                pd.DataFrame(cand_rows).to_csv(f"{tag}_candidates.csv", index=False)
                del inst, res, row
                gc.collect()
    return pd.DataFrame(rows)


if __name__ == "__main__":
    dims = [int(z) for z in (sys.argv[1] if len(sys.argv) > 1 else "100,500,1000").split(",")]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tag = sys.argv[3] if len(sys.argv) > 3 else "results"
    main(dims, reps, tag)
