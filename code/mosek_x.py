import time
import numpy as np, pandas as pd
import mosek.fusion as mf
import experiments as E
from soccqp import solve
LAST = [np.nan, np.nan]

def recover_x(Y, inst):
    """Minimizer from the SDP matrix Y. Returns (x, relative objective of x, seconds)."""
    Q, q, b, c, a = (inst[k] for k in ("Q", "q", "b", "c", "a"))
    t0 = time.perf_counter()
    f = lambda x: x @ Q @ x + q @ x
    x = Y[1:, 0] / Y[0, 0]
    val = np.sum(Q * Y[1:, 1:]) + q @ Y[1:, 0]
    if abs(f(x) - val) > 1e-6 * (1 + abs(val)):          # rank > 1: move to the boundary
        w, V = np.linalg.eigh(Y[1:, 1:] - np.outer(x, x))
        v = V[:, -1]
        g = lambda z: (z - c) @ (z - c) - (b @ z - a) ** 2
        coef = [v @ v - (b @ v) ** 2, 2 * (v @ (x - c) - (b @ x - a) * (b @ v)), g(x)]
        cand = [x + r.real * v for r in np.roots(coef) if abs(r.imag) < 1e-8]
        cand = [z for z in cand if b @ z - a >= -1e-7]
        if cand:
            x = min(cand, key=f)
    return x, (f(x) - val) / (1 + abs(val)), time.perf_counter() - t0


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
        LAST[:] = [np.nan, np.nan]
        if sol == "Optimal":
            _, g, tr = recover_x(np.array(Y.level()).reshape(n + 1, n + 1), inst)
            LAST[:] = [g, tr]
            print(f"   x gap {g:.1e}  recovery {tr:.2f}s", flush=True)
        return sol, (M.dualObjValue() if sol == "Optimal" else np.nan), t

names = [n for n, _ in E.CLASSES]
d = pd.read_csv("compare_table.csv")
plan = [(int(r.n), r.cls, int(r.rep)) for r in d.sort_values("n").itertuples()]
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
                     proc_time=tp, sdp_time=ts, solution=sol, x_gap=LAST[0], rec_time=LAST[1]))
    pd.DataFrame(rows).to_csv("mosek_x.csv", index=False)
    print(n, cls, rep, sol, f"gap {rows[-1]['gap']:.1e} proc {tp:.2f}s sdp {ts:.2f}s", flush=True)

m = pd.read_csv("mosek_x.csv")
print(m.groupby("n")[["sdp_time", "rec_time"]].mean().round(3))
print(m.groupby(["n", "cls"])[["sdp_time", "rec_time"]].mean().round(2))
print("largest x gap:", m.x_gap.max())
