import time
import numpy as np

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
