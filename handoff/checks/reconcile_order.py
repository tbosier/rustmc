import numpy as np, rustmc as r
rng=np.random.default_rng(1); P=r.InverseGammaPrior
prog=["A","B","C","D"]; level=[10.,100.,50.,70.]
m=r.BayesianHierarchicalMean(group_variance_prior=P(shape=3,scale=2000),program_variance_prior=P(shape=3,scale=2000),observation_variance_prior=P(shape=3,scale=2),population_mean_prior=50.,population_variance_prior=1e4)
f=m.fit([rng.normal(l,1,104) for l in level],[0,0,1,1],program_names=prog,group_names=["East","West"],chains=2,warmup=300,draws=500,seed=1); fc=f.forecast(1,seed=2)
for labels in ([("East","A"),("East","B"),("West","C"),("West","D")],[("East","B"),("East","A"),("West","C"),("West","D")],[("West","C"),("West","D"),("East","A"),("East","B")]):
    h=r.Hierarchy.from_labels(labels)
    try: q=r.reconcile(fc,h,method="bottom_up"); s=np.asarray(q.observation_samples).mean(axis=(0,1))[:,0]; print({n:round(float(v),1) for n,v in zip(h.node_names,s)})
    except Exception as e: print(type(e).__name__,str(e)[:120])
