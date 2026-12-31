import numpy as np, rustmc as r
P=r.InverseGammaPrior
m=r.BayesianHurdleLogNormal(process_variance_prior=P(4.0,.03),observation_variance_prior=P(4.0,.3),occurrence_alpha=1.,occurrence_beta=1.,initial_log_level=np.log(100.),initial_variance=.2,process_variance_upper=1.,observation_variance_upper=4.)
for T in (12,26,52):
    est=[]
    for s in range(6):
        f=m.fit(np.zeros(T),chains=4,warmup=100,draws=1000,seed=s); est.append(f.forecast(steps=1,seed=100+s).mean_samples.mean())
    def e(a,b,up,c):  # E[exp(c v)] for v ~ IG(a,b) cut at up, trapezoid on log v
        u=np.linspace(np.log(b/200),np.log(up),2_000_001); v=np.exp(u); w=np.exp(-a*u-b/v); g=w*np.exp(c*v); return np.trapezoid(g,u)/np.trapezoid(w,u)
    ex=100*np.exp(.1)*e(4,.03,1.,(T+1)/2)*e(4,.3,4.,.5)/(T+2)
    print(T,"zero weeks: rustmc",[round(float(x),2) for x in est],"exact %.2f"%ex, "failed",len([w for w in f.warnings() if w["status"]=="fail"]))
