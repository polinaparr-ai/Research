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
def pin(y,q,t): e=y-q; return np.mean(np.maximum(t*e,(t-1)*e))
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
    s={}
    for k in ['m','b']:
        s[k]={'pinball_avg':round(np.mean([pin(r.y,r[f'{k}{int(q*100):02d}'],q) for q in Q]),4),
              'cover90':round(float(((r.y>=r[f'{k}05'])&(r.y<=r[f'{k}95'])).mean()),3),
              'dir_hit':round(float((np.sign(r[f'{k}50'])==np.sign(r.y)).mean()),3)}
    # regime split
    for per in [('2000','2012'),('2013','2025')]:
        rr=r.loc[per[0]:per[1]]
        s[f'{per[0]}-{per[1]}']={k:round(np.mean([pin(rr.y,rr[f'{k}{int(q*100):02d}'],q) for q in Q]),4) for k in ['m','b']}
    out[m]=s; print(m,json.dumps(s))
    r.to_csv(f'data/backtest_{m}.csv')
json.dump(out,open('data/backtest_summary.json','w'),indent=1)
