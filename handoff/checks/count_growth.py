import numpy as np, rustmc as r, time
rng=np.random.default_rng(42); y=rng.poisson(100,(1,730)).astype(float)
for sd in (0.1,0.02):
    t=time.time(); m=r.BayesianDynamicPoisson(process_sd=sd); f=m.fit(y,chains=4,warmup=500,draws=500,seed=1)
    fc=f.forecast(365,seed=2); mean=fc.mean_samples.reshape(-1,365).mean(0); tot=fc.observation_samples.reshape(-1,365).sum(1)
    print(f"process_sd {sd}: day 1 {mean[0]:.0f}, day 365 {mean[-1]:.0f}; year median {np.median(tot):.0f}, 90% {np.quantile(tot,.05):.0f} to {np.quantile(tot,.95):.0f}, mean {tot.mean():.0f}; truth 36500; failed", len([w for w in f.warnings() if w['status']=='fail']), "%.0fs"%(time.time()-t),flush=True)
print(__import__("inspect").signature(r.BayesianDynamicPoisson))
