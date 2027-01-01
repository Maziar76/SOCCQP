"""Secular-function poles vs QZ poles, on the same instances.
'QZ run' = soccqp.solve with poles from scipy QZ and 300 grid points per interval."""
import numpy as np, pandas as pd, warnings
import soccqp, experiments as E
warnings.filterwarnings("ignore")
fast, red = soccqp.poles_fast, soccqp.reduce_instance
last = {}
def reduce_keep(*a):
    last["R"] = red(*a); return last["R"]
def qz_poles(ev):
    P, ident = soccqp.multiplier_poles(last["R"])
    return list(P), [], ident, set(P)
soccqp.reduce_instance = reduce_keep

def run(inst, qz):
    soccqp.poles_fast = qz_poles if qz else fast
    soccqp.OPT["GRID"] = 300 if qz else 100
    return soccqp.solve(inst)

rows = []
rng = np.random.default_rng(E.SEED)
plan = [(int(rng.integers(3, 8)), i % 13) for i in range(501)] + [(150 + 10 * (i % 36), i % 13) for i in range(39)]
for i, (n, ci) in enumerate(plan):
    name, gen = E.CLASSES[ci]
    inst = gen(max(n, 4), np.random.default_rng([E.SEED, 7, i]))
    A, B = run(inst, False), run(inst, True)
    same = A["status"] == B["status"]
    d = 0.0
    if np.isfinite(A["objective"]) and np.isfinite(B["objective"]):
        d = abs(A["objective"] - B["objective"]) / (1 + abs(B["objective"]))
    rows.append(dict(cls=name, n=n, same_status=same, obj_diff=d, same_poles=A["n_poles"] == B["n_poles"],
                     same_kkt=A["n_kkt"] == B["n_kkt"]))
d = pd.DataFrame(rows); d.to_csv("speedup_check.csv", index=False)
print("instances", len(d), "same status", d.same_status.sum(), "max rel. obj diff %.2e" % d.obj_diff.max(),
      "same pole count", d.same_poles.sum(), "same KKT count", d.same_kkt.sum())
print(d[~(d.same_status & d.same_poles & d.same_kkt)].groupby("cls").size().to_string())
