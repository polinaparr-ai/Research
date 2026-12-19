import pandas as pd,numpy as np,json,warnings
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings('ignore')
d=pd.read_csv('data/prices.csv',index_col=0,parse_dates=True).loc['1985':]
L=np.log(d)
H=12; Q=[0.05,0.5,0.95]
def feats(m):
    x=L[m]; f=pd.DataFrame(index=L.index)
    f['r1']=x.diff(1); f['r3']=x.diff(3); f['r12']=x.diff(12)
    f['dev60']=x-x.rolling(60).mean()
    f['vol12']=x.diff().rolling(12).std()
    f['cuni']=(L['cu']-L['ni'])-(L['cu']-L['ni']).rolling(60).mean()
    f['al12']=L['al'].diff(12); f['zn12']=L['zn'].diff(12)
    return f
def pinv(y,q,t): e=y-q; return np.maximum(t*e,(t-1)*e)
def dm(dl,lag=H-1):
    # Diebold-Mariano test on loss differences, Newey-West variance (overlapping 12-month targets)
    dl=np.asarray(dl); n=len(dl); u=dl-dl.mean(); v=u@u/n
    for k in range(1,lag+1): v+=2*(1-k/(lag+1))*(u[k:]@u[:-k])/n
    t=dl.mean()/np.sqrt(v/n)
    from math import erf,sqrt
    return round(float(t),2),round(float(2*(1-0.5*(1+erf(abs(t)/sqrt(2))))),3)
out={}
for m in ['cu','ni']:
    F=feats(m); y=L[m].shift(-H)-L[m]
    D=F.assign(y=y).dropna(subset=list(F.columns))
    origins=D.loc['2000-01':'2025-11'].index
    res=[]; models=None; last_fit=None
    for t in origins:
        train=D.loc[:t-pd.DateOffset(months=H)].dropna(subset=['y'])  # targets fully observed by t
        if models is None or (t-last_fit).days>360:
            models={q:GradientBoostingRegressor(loss='quantile',alpha=q,n_estimators=150,max_depth=2,learning_rate=0.05,subsample=0.8,random_state=0).fit(train[F.columns],train['y']) for q in Q}
            last_fit=t
        xt=D.loc[[t],F.columns]
        ml={q:float(models[q].predict(xt)[0]) for q in Q}
        base={q:float(np.quantile(train['y'],q)) for q in Q}
        res.append((t,D.loc[t,'y'],ml,base))
    r=pd.DataFrame([(t,yv,*[a[q] for q in Q],*[b[q] for q in Q]) for t,yv,a,b in res],columns=['t','y','m05','m50','m95','b05','b50','b95']).set_index('t')
    lm=np.mean([pinv(r.y,r[f'm{int(q*100):02d}'],q) for q in Q],axis=0)
    lb=np.mean([pinv(r.y,r[f'b{int(q*100):02d}'],q) for q in Q],axis=0)
    s={'m':{'pinball_avg':round(float(lm.mean()),4),'cover90':round(float(((r.y>=r.m05)&(r.y<=r.m95)).mean()),3)},
       'b':{'pinball_avg':round(float(lb.mean()),4),'cover90':round(float(((r.y>=r.b05)&(r.y<=r.b95)).mean()),3)}}
    s['dm_t'],s['dm_p']=dm(lm-lb)
    out[m]=s; print(m,json.dumps(s))
json.dump(out,open('data/backtest_summary.json','w'),indent=1)
