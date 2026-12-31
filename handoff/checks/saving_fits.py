import numpy as np, rustmc as r, pickle, inspect
P=r.InverseGammaPrior; rng=np.random.default_rng(0); y=10+rng.normal(0,.3,40); kw=dict(chains=2,warmup=100,draws=100,seed=1); q=dict(level_variance_prior=P(3,.01),observation_variance_prior=P(3,.1))
def t(name,f):
    try: fit=f()
    except Exception as e: print(name,"SETUP",type(e).__name__,str(e)[:90]); return
    j=[a for a in dir(fit) if "json" in a or a in("save","load","to_dict")]
    try: pickle.loads(pickle.dumps(fit)); p="pickles"
    except Exception as e: p="no pickle: "+str(e)[:50]
    print(f"{name:28s} {type(fit).__name__:30s} {j} {p}")
def go(cls,*a,**k): return lambda: getattr(r,cls)(**k).fit(*a,**kw)
t("local level",go("BayesianLocalLevel",y,process_variance_prior=P(3,.01),observation_variance_prior=P(3,.1),initial_mean=10.))
t("seasonal",go("BayesianSeasonalLocalLevel",y,period=4,seasonal_variance_prior=P(3,.001),initial_level=10.,**q))
print(inspect.signature(r.BayesianLocalLinearTrend)); print(inspect.signature(r.BayesianAR)); print(inspect.signature(r.StructuralModel))
t("trend",go("BayesianLocalLinearTrend",y,level_variance_prior=P(3,.01),slope_variance_prior=P(3,.001),observation_variance_prior=P(3,.1),initial_level=10.))
t("hurdle",go("BayesianHurdleLogNormal",np.where(rng.random(40)<.5,0,100.),process_variance_prior=P(4.,.03),observation_variance_prior=P(4.,.3),initial_log_level=4.6))
t("dynamic glm",lambda: r.BayesianDynamicPoisson().fit(rng.poisson(5,(2,40)).astype(float),**kw))
t("runoff",lambda: r.DirichletMultinomialRunoff(alpha=[5.,3.,1.],total_shape=4.,total_rate=.1).fit(np.array([[18.,9.,4.],[16.,8.,np.nan],[12.,np.nan,np.nan]]),origins=[0,1,2],valuation=2,**kw))
t("hierarchy",lambda: r.BayesianHierarchicalMean(group_variance_prior=P(3,1),program_variance_prior=P(3,1),observation_variance_prior=P(3,1)).fit([y,y],[0,0],**kw))
from rustmc import StructuralComponent as C, StructuralModel, VarianceParameter as VP
t("structural",lambda: StructuralModel([C.level("l",VP.inverse_gamma(3,.01),initial_mean=10.,initial_variance=1.)],observation_variance=VP.inverse_gamma(3,.1)).fit(y,**kw))
m=r.ModelBuilder(); a=m.normal_prior("a",0.,10.); m.normal_likelihood("o",a,1.0,"y")
t("graph",lambda: m.compile().sample({"y":y},show_progress=False,**kw))
