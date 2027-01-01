"""Comparison of the procedure with (i) Shor SDP relaxation (self-written ADMM), (ii) SLSQP with 30 starts,
(iii) trust-constr, (iv) dual annealing on a feasible parametrization (global heuristic)."""
import sys, os, time, gc
import numpy as np, pandas as pd
from scipy.optimize import dual_annealing
import soccqp as new
from sdp_admm import shor_admm
import experiments as E

def global_heuristic(inst, maxfun=150000, seed=0, time_limit=120):
    R=new.reduce_instance(inst["Q"],inst["q"],inst["b"],inst["c"],inst["a"])
    Qb,qb,ct,d,beta,a=R["Qb"],R["qb"],R["ct"],R["d"],R["beta"],R["a"]
    n=len(qb); h0=1-beta**2; c1=ct[0]; c2=ct[1:]; u0=-0.5*c2; Rr=d+0.25*c2@c2; tlo=a/beta
    scale=1+abs(tlo)+np.sqrt(abs(Rr))+np.linalg.norm(c2)
    if beta<1:
        disc=c1*c1+4*h0*Rr
        tm=(-c1-np.sqrt(max(disc,0)))/(2*h0); tp=(-c1+np.sqrt(max(disc,0)))/(2*h0); lo,hi=max(tlo,tm),tp
    else:
        lo,hi=tlo,tlo+20*scale
    t0=time.perf_counter()
    def f(z):
        if time.perf_counter()-t0>time_limit: return 1e9
        t=z[0]; w=z[1:]
        r=Rr-h0*t*t-c1*t
        if r<0: return 1e6*(1+abs(r))
        nw=np.linalg.norm(w)
        if nw>1: w=w/nw
        y=np.concatenate(([t],u0+np.sqrt(r)*w))
        return float(y@Qb@y+qb@y)
    bounds=[(lo,hi)]+[(-1,1)]*(n-1)
    rng=np.random.default_rng(seed)
    res=dual_annealing(f,bounds,maxfun=maxfun,seed=seed)
    return float(res.fun), time.perf_counter()-t0

def run_trust_many(inst,starts=3,maxiter=500,time_limit=200):
    from scipy.optimize import minimize, NonlinearConstraint, BFGS
    Q,q=inst["Q"],inst["q"]; cons,jac=E.nlp_funcs(inst) if hasattr(E,"nlp_funcs") else new.nlp_funcs(inst)
    con=NonlinearConstraint(cons,lb=np.zeros(2),ub=np.full(2,np.inf),jac=jac,hess=BFGS())
    best=np.nan; t0=time.perf_counter()
    for x0 in new.feasible_starts(inst,starts,7):
        if time.perf_counter()-t0>time_limit: break
        try:
            r=minimize(lambda x:new.f_obj(x,Q,q),x0,method="trust-constr",jac=lambda x:2*Q@x+q,hess=lambda x:2*Q,constraints=[con],options=dict(maxiter=maxiter,gtol=1e-8,xtol=1e-10))
            viol=np.linalg.norm(r.x-inst["c"])-(inst["b"]@r.x-inst["a"])
            if viol<=1e-7*(1+np.linalg.norm(r.x-inst["c"])):
                v=new.f_obj(r.x,Q,q); best=v if not np.isfinite(best) else min(best,v)
        except Exception: pass
    return best,time.perf_counter()-t0

out="solver_comparison.csv"; rows=[]; done=set()
if os.path.exists(out):
    rows=pd.read_csv(out).to_dict("records"); done={(r["n"],r["cls"],r["rep"]) for r in rows}
plan=[(50,3,True),(100,3,True),(200,1,False)]
classes=["beta_0.8_generic","beta_1.0_generic","beta_1.4_generic","beta_1.4_heavy_neg","apex_nonlocal"]
for n,reps,do_da in plan:
    for cls in classes:
        ci=[i for i,(nm,_) in enumerate(E.CLASSES) if nm==cls][0]
        for rep in range(1,reps+1):
            if (n,cls,rep) in done: continue
            rng=np.random.default_rng([E.SEED,n,ci,rep]); inst=E.CLASSES[ci][1](n,rng)
            t=time.perf_counter(); res=new.solve(inst); tp=time.perf_counter()-t
            row=dict(n=n,cls=cls,rep=rep,proc_obj=res["objective"],proc_time=tp,proc_status=res["status"],proc_cert=res.get("cert_type",""))
            sd=shor_admm(inst,tol=1e-5,maxit=200000,time_limit=(150 if n<=100 else 300))
            row.update(sdp_dual=sd["dual"],sdp_primal=sd["primal"],sdp_time=sd["time"],sdp_iters=sd["iters"],sdp_conv=sd["converged"])
            sl=new.run_slsqp(inst,starts=30,maxiter=500,seed=E.SEED+n+rep,time_limit=120)
            row.update(slsqp30_obj=sl["best"],slsqp30_time=sl["total_time"])
            tb,tt=run_trust_many(inst); row.update(trust_obj=tb,trust_time=tt)
            if do_da:
                try: fo,ft=global_heuristic(inst,maxfun=150000,seed=rep); row.update(da_obj=fo,da_time=ft)
                except Exception as e: row.update(da_obj=np.nan,da_time=np.nan)
            rows.append(row); pd.DataFrame(rows).to_csv(out,index=False)
            print(n,cls,rep,"proc %.5f sdp %.5f(%s) slsqp %.5f trust %.5f da %s"%(row["proc_obj"],row["sdp_dual"],row["sdp_conv"],row["slsqp30_obj"],row["trust_obj"],row.get("da_obj")),flush=True)
            del inst,res; gc.collect()
