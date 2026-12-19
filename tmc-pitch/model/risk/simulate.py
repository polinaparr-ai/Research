import pandas as pd,numpy as np,json
rng=np.random.default_rng(42)
d=pd.read_csv('data/prices.csv',index_col=0,parse_dates=True).loc['1990':]
R=np.log(d[['cu','ni']]).diff().dropna().values
R=R-R.mean(0)                      # zero drift: median path stays near today's price (forward ~ spot)
N,M=10000,108                      # paths, months Jan-2027..Dec-2035
YEARS=list(range(2027,2036))
# stationary block bootstrap, mean block 12 months: keeps fat tails, Cu-Ni correlation and momentum
idx=np.empty((N,M),dtype=int); T=len(R); p=1/12
cur=rng.integers(0,T,N)
for m in range(M):
    new=rng.random(N)<p
    cur=np.where(new,rng.integers(0,T,N),(cur+1)%T); idx[:,m]=cur
cu_r=R[idx,0]; ni_r=R[idx,1]
# cobalt and manganese: no monthly history in the World Bank data -> lognormal, assumed vols
sig_co,sig_mn,rho=0.45/np.sqrt(12),0.25/np.sqrt(12),0.3
zni=(ni_r)/R[:,1].std()
co_r=sig_co*(rho*zni+np.sqrt(1-rho**2)*rng.standard_normal((N,M)))-0.5*sig_co**2
mn_r=sig_mn*rng.standard_normal((N,M))-0.5*sig_mn**2
S0={'cu':11892.5,'ni':14925.0,'co':44100.0,'mn':462.0}
def path(r,s0): return s0*np.exp(np.cumsum(r,1))
P={k:path(v,S0[k]) for k,v in zip(['cu','ni','co','mn'],[cu_r,ni_r,co_r,mn_r])}
A={k:v.reshape(N,9,12).mean(2) for k,v in P.items()}   # annual average prices, N x 9
KG={'ni':8.981,'cu':6.481,'co':0.685,'mn':221.204}; OPEX=243.6
VOL={'plan':[0.2,3,4.5,6,10.8,10.8,10.8,10.8,10.8],'base':[0,0,1,3,3,6,10.8,10.8,10.8],'bear':[0,0,0,0,1,3,3,3,3]}
def pct(x,qs=(5,25,50,75,95)): return [round(float(v),1) for v in np.percentile(x,qs,axis=0).reshape(len(qs),-1).T.flatten()] if x.ndim==1 else None
res={}
HS=[0,5,10,15,20]; KS=[0,13000,15000,17000,19000]; MNS=[1.0,0.5,0.0]
for sc,v in VOL.items():
    v=np.array(v)                                 # Mt wet per year
    prod=np.nonzero(v>0)[0]; hy=prod[:3]          # hedged years: first 3 production years
    rev_t={k:KG[k]/1000*A[k] for k in KG}         # $ per wet tonne by metal, N x 9
    ni_kt=v*KG['ni']                              # kt nickel per year
    for mn in MNS:
        rpt=rev_t['ni']+rev_t['cu']+rev_t['co']+rev_t['mn']*mn
        base_margin=(rpt-OPEX)*v                  # $M per year (Mt * $/t)
        for H in HS:
            hedge_cu=np.zeros((N,9)); hkt=np.minimum(H,v[hy]*KG['cu']); hedge_cu[:,hy]=hkt*1e3*(A['cu'][:,hy].mean(0)-A['cu'][:,hy])/1e6   # never hedge more copper than is produced
            for K in KS:
                for prem in ['fair','free']:
                    hedge_ni=np.zeros((N,9))
                    if K:
                        q=0.5*ni_kt[hy]*1e3                      # tonnes covered
                        pay=np.maximum(K-A['ni'][:,hy],0)*q/1e6
                        hedge_ni[:,hy]=pay-(pay.mean(0) if prem=='fair' else 0)
                    if not K and prem=='free': continue
                    m=base_margin+hedge_cu+hedge_ni
                    key=f'{sc}|{mn}|{H}|{K}|{prem}'
                    cum=m.sum(1)
                    res[key]={'q':np.percentile(m,[5,25,50,75,95],axis=0).round(0).T.tolist(),
                              'pneg':[round(float((m[:,j]<0).mean()),3) if v[j]>0 else None for j in range(9)],
                              'cum':np.percentile(cum,[5,50,95]).round(0).tolist(),
                              'pneg_hy':round(float((m[:,hy]<0).any(1).mean()),3)}
# per-tonne view and copper price fan for the site
fan={k:np.percentile(A[k],[5,25,50,75,95],axis=0).round(0).T.tolist() for k in ['cu','ni']}
rpt_full=sum(KG[k]/1000*A[k] for k in KG)
p_below={'mn100':[round(float((rpt_full[:,j]<OPEX).mean()),3) for j in range(9)],
         'mn0':[round(float(((rpt_full-KG['mn']/1000*A['mn'])[:,j]<OPEX).mean()),3) for j in range(9)]}
bt=json.load(open('data/backtest_summary.json'))
out={'years':YEARS,'grid':res,'fan':fan,'p_below_opex_per_t':p_below,'backtest':bt,
     'meta':{'paths':N,'hist':f"{d.index[0]:%b %Y}-{d.index[-1]:%b %Y}",'vol_cu':round(float(R[:,0].std()*np.sqrt(12)),3),'vol_ni':round(float(R[:,1].std()*np.sqrt(12)),3),'corr':round(float(np.corrcoef(R.T)[0,1]),2)}}
json.dump(out,open('data/risk.json','w'),separators=(',',':'))
print(len(res),'combos; size',len(json.dumps(out,separators=(',',':')))//1024,'KB')
for k in ['plan|1.0|0|0|fair','plan|1.0|20|0|fair','plan|1.0|20|17000|fair','plan|1.0|20|17000|free','plan|0.0|0|0|fair','bear|1.0|0|0|fair','bear|1.0|20|17000|free']:
    r=res[k]; print(k,'pneg',r['pneg'],'cum',r['cum'],'pneg_hy',r['pneg_hy'])
print('fan cu 2035',fan['cu'][-1],'ni 2035',fan['ni'][-1])
print('P(rev/t<opex)',p_below)
