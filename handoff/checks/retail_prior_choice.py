import sys, numpy as np, time, collections
from rustmc import StructuralComponent as C, StructuralModel, VarianceParameter as V, crps
rows=[l.split(",") for l in open(sys.argv[1]).read().split()[1:]]
d=[r[0] for r in rows]; s=np.array([float(r[1]) for r in rows])
def fit(end,slope,level,years=8,h=24,seed=1,draws=500):
    t=np.log(s[end-12*years:end])
    m=StructuralModel([C.trend("trend",V.inverse_gamma(3,level),V.fixed(0) if slope==0 else V.inverse_gamma(3,slope),initial_mean=[t[0],0.],initial_covariance=[[.04,0],[0,.0004]]),
        C.seasonal("season",period=12,harmonics=5,innovation=V.fixed(0),initial_variance=.04)],observation_variance=V.inverse_gamma(3,.0008))
    f=m.fit(t,chains=2,draws=draws,warmup=500,seed=seed); return f,np.exp(f.forecast(h,seed=seed+1).observation_samples.reshape(-1,h))
def pin(p,a):
    r=0
    for q in np.arange(.05,1,.05):
        v=np.quantile(p,q,axis=0); r=r+2*np.maximum(q*(a-v),(q-1)*(a-v))
    return (r/19/a).mean()*100
f,_=fit(394,1e-5,4e-4); w=f.warnings(); print(w[0]); print(collections.Counter((x.get("code") or x.get("name") or x.get("kind"),x.get("status"),x.get("severity")) for x in w))
ends=[i for i in range(len(d)) if d[i].endswith("-11-01")]; tune=[e for e in ends if 2000<=int(d[e][:4])<=2012]
print("tuning on history up to Oct of",[d[e][:4] for e in tune])
for slope in (1e-5,1e-6,1e-7,0):
    for level in (4e-4,1e-4):
        sc=[];c=0
        for e in tune:
            _,p=fit(e,slope,level); a=s[e:e+24]; q=np.quantile(p,[.05,.95],axis=0); c+=((a>=q[0])&(a<=q[1])).sum(); sc.append(pin(p,a))
        print("slope",slope,"level",level,"score %.2f%% of sales | in 90%%: %.0f%%"%(np.mean(sc),100*c/24/len(tune)),flush=True)
