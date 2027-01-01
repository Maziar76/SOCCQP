import time
import numpy as np, pandas as pd
import mosek.fusion as mf
import experiments as E
from soccqp import solve

def sdp_soc(inst):
    Q, q, b, c, a = (inst[k] for k in ("Q", "q", "b", "c", "a"))
    n = len(q)
    C = np.zeros((n + 1, n + 1)); C[1:, 1:] = Q; C[0, 1:] = C[1:, 0] = 0.5 * q
    A = np.zeros((n + 1, n + 1)); A[1:, 1:] = np.eye(n) - np.outer(b, b)
    A[0, 1:] = A[1:, 0] = -(c - a * b)
    with mf.Model() as M:
        M.setSolverParam("numThreads", 1)
        Y = M.variable("Y", mf.Domain.inPSDCone(n + 1))
        x = mf.Expr.flatten(Y.slice([1, 0], [n + 1, 1]))
        M.constraint(Y.index(0, 0), mf.Domain.equalsTo(1.0))
        M.constraint(mf.Expr.dot(mf.Matrix.dense(A), Y), mf.Domain.lessThan(float(a * a - c @ c)))
        s = mf.Expr.sub(mf.Expr.dot(b, x), float(a))
        M.constraint(mf.Expr.vstack(s, mf.Expr.sub(x, c)), mf.Domain.inQCone())   # ||x-c|| <= b'x-a
        M.objective(mf.ObjectiveSense.Minimize, mf.Expr.dot(mf.Matrix.dense(C), Y))
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Anything)
        t = time.perf_counter(); M.solve(); t = time.perf_counter() - t
        sol = str(M.getPrimalSolutionStatus()).split(".")[-1]
        return sol, (M.dualObjValue() if sol == "Optimal" else np.nan), t

names = [n for n, _ in E.CLASSES]
plan = [(n, k, r) for n, reps in [(50, 3), (100, 3), (200, 1)]
        for k in ["beta_0.8_generic", "beta_1.0_generic", "beta_1.4_generic", "beta_1.4_heavy_neg", "apex_nonlocal"]
        for r in range(1, reps + 1)]
rows = []
for n, cls, rep in plan:
    ci = names.index(cls)
    inst = E.CLASSES[ci][1](n, np.random.default_rng([E.SEED, n, ci, rep]))
    t = time.perf_counter(); res = solve(inst); tp = time.perf_counter() - t
    try:
        sol, val, ts = sdp_soc(inst)
    except Exception as err:
        sol, val, ts = "FAILED " + str(err)[:80], np.nan, np.nan
    f = res["objective"]
    rows.append(dict(n=n, cls=cls, rep=rep, proc=f, sdp=val, gap=abs(f - val) / (1 + abs(f)),
                     proc_time=tp, sdp_time=ts, solution=sol))
    pd.DataFrame(rows).to_csv("mosek_soc35.csv", index=False)
    print(n, cls, rep, sol, f"gap {rows[-1]['gap']:.1e} proc {tp:.2f}s sdp {ts:.2f}s", flush=True)
