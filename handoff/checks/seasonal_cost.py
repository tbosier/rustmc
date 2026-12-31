import numpy as np, rustmc as r, time, resource, sys
from rustmc import StructuralComponent as C, StructuralModel, VarianceParameter as VP
P=r.InverseGammaPrior; rng=np.random.default_rng(0); u=lambda: resource.getrusage(resource.RUSAGE_SELF).ru_utime
def go(name,fit):
    c,t=u(),time.time(); f=fit(); print(name,"| CPU %.0f s, wall %.0f s | failed %d"%(u()-c,time.time()-t,len([w for w in f.warnings() if w["status"]=="fail"])),flush=True)
y=10+np.sin(2*np.pi*np.arange(156)/52)+rng.normal(0,.3,156)
kw=dict(chains=4,warmup=500,draws=1000,seed=1)
if sys.argv[1]=="a":
    go("seasonal, 156 weeks, period 12",lambda: r.BayesianSeasonalLocalLevel(period=12,level_variance_prior=P(3,.01),seasonal_variance_prior=P(3,.001),observation_variance_prior=P(3,.1),initial_level=10.).fit(y,**kw))
    go("seasonal, 156 weeks, period 52",lambda: r.BayesianSeasonalLocalLevel(period=52,level_variance_prior=P(3,.01),seasonal_variance_prior=P(3,.001),observation_variance_prior=P(3,.1),initial_level=10.).fit(y,**kw))
else:
    for learn in (False,True):
        go("structural, 156 weeks, 5 harmonics, "+("learned" if learn else "fixed"),lambda: StructuralModel([C.level("level",VP.inverse_gamma(3,.01),initial_mean=10.,initial_variance=1.),C.seasonal("s",period=52,harmonics=5,innovation=VP.inverse_gamma(3,.0001) if learn else VP.fixed(0),initial_variance=1.)],observation_variance=VP.inverse_gamma(3,.1)).fit(y,**kw))
