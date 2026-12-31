import numpy as np, rustmc as r, time
rng=np.random.default_rng(0)
for g,t in ((20,104),(39,156),(100,104),(200,104),(8,730)):
    y=rng.poisson(20,(g,t)).astype(float); t0=time.time()
    try: f=r.BayesianDynamicPoisson(shared_process_sd=.02).fit(y,chains=4,warmup=1,draws=1000,seed=1) if g*t<3000 else r.BayesianDynamicPoisson(shared_process_sd=.02).fit(y,chains=4,warmup=1000,draws=1000,seed=1); print(g,t,"fits %.0fs"%(time.time()-t0),flush=True)
    except Exception as e: print(g,t,type(e).__name__,str(e)[:200],flush=True)
