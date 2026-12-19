import pandas as pd,numpy as np,json
rng=np.random.default_rng(42)
d=pd.read_csv('data/prices.csv',index_col=0,parse_dates=True).loc['1990':]
R=np.log(d[['cu','ni']]).diff().dropna().values; R=R-R.mean(0)
N,M=10000,108; T=len(R); p=1/12
idx=np.empty((N,M),dtype=int); cur=rng.integers(0,T,N)
for m in range(M):
    new=rng.random(N)<p; cur=np.where(new,rng.integers(0,T,N),(cur+1)%T); idx[:,m]=cur
cu_r=R[idx,0]; ni_r=R[idx,1]
sig_co,sig_mn,rho=0.45/np.sqrt(12),0.25/np.sqrt(12),0.3
zni=ni_r/R[:,1].std()
co_r=sig_co*(rho*zni+np.sqrt(1-rho**2)*rng.standard_normal((N,M)))
mn_r=sig_mn*rng.standard_normal((N,M))
S0={'cu':11892.5,'ni':14925.0,'co':44100.0,'mn':462.0}
def path(r,s0):
    P=s0*np.exp(np.cumsum(r,1)); return P*s0/P.mean(0)   # flat forward curve for every metal
A={k:path(r,S0[k]).reshape(N,9,12).mean(2) for k,r in zip(['cu','ni','co','mn'],[cu_r,ni_r,co_r,mn_r])}
KG={'ni':8.981,'cu':6.481,'co':0.685,'mn':221.204}; OPEX=243.6
VOL={'plan':[0.2,3,4.5,6,10.8,10.8,10.8,10.8,10.8],'base':[0,0,1,3,3,6,10.8,10.8,10.8],'bear':[0,0,0,0,1,3,3,3,3]}
OPS={'availability':'triangular 55%-75%-80% vs PFS 75% (Koinon ranges)',
     'collector_recovery':'main nodule type 70-90% of the field; 77% vs 62% pick-up (Koinon)',
     'metal_recovery':'normal, sd 3% around PFS recoveries (assumption)',
     'rampup':'TMC\'s planned volumes already include the ramp-up; no further cut is applied',
     'opex':'unit cost lognormal, P10-P90 about -15%/+15% around PFS; 40% of cost fixed against planned volume (assumption)'}
# operating risk: persistent per-path factors plus yearly noise
avail=rng.triangular(0.55,0.75,0.80,N)/0.75
s1=rng.uniform(0.7,0.9,N); coll=(0.77*s1+0.62*(1-s1))/0.748
metr=np.clip(rng.normal(1,0.03,N),0.85,1.1)
yr_noise=np.clip(rng.normal(1,0.05,(N,9)),0.8,1.2)
opex_mult=np.exp(rng.normal(0,0.117,N))[:,None]*np.exp(rng.normal(0,0.04,(N,9)))
def ops_volume(v): return np.array(v,float)[None,:]*(avail*coll*metr)[:,None]*yr_noise   # Mt processed, N x 9
def margin(v_plan,v_act,mn,opx_mult):
    rpt=sum(KG[k]/1000*A[k]*(mn if k=='mn' else 1) for k in KG)       # $/wet t
    opex=OPEX*opx_mult*(0.4*np.array(v_plan)[None,:]+0.6*v_act)       # $M: 40% fixed against planned volume
    return rpt*v_act-opex
def cvar(x,a=0.05): q=np.quantile(x,a); return float(x[x<=q].mean())

out={'ops_assumptions':OPS,'decomp':{},'opt':{}}
HS=np.arange(0,32.5,2.5); KS=[0]+list(range(13000,23000,1000)); CV=[0.25,0.5,0.75,1.0]
FWD_COST=0.015   # forward bid/offer plus margin funding, share of notional per hedged year (assumption)
MARKUP=0.10      # bank margin on floor premium
for sc,vp in VOL.items():
    vp=np.array(vp,float); hy=np.nonzero(vp>=1)[0][:3]                 # first 3 commercial years
    v_act=ops_volume(vp)
    cu_p90=np.percentile(v_act[:,hy],10,axis=0)*KG['cu']              # copper output reached in 90% of paths, kt
    ni_p90=np.percentile(v_act[:,hy],10,axis=0)*KG['ni']
    for mn in [1.0,0.5,0.0]:
        m_price=margin(vp,np.tile(vp,(N,1)),mn,np.ones((N,9)))
        rpt_spot=sum(KG[k]/1000*S0[k]*(mn if k=='mn' else 1) for k in KG)
        m_ops=rpt_spot*v_act-OPEX*opex_mult*(0.4*vp[None,:]+0.6*v_act)   # prices held at today's level
        m_both=margin(vp,v_act,mn,opex_mult)
        pl=lambda m:round(float((m[:,hy]<0).any(1).mean()),3)
        out['decomp'][f'{sc}|{mn}']={'price':pl(m_price),'ops':pl(m_ops),'both':pl(m_both),
            'vol_p50':round(float(np.median(v_act[:,hy].sum(1)/vp[hy].sum())),3)}
        base=m_both[:,hy]; pts=[]
        for H in HS:
            hk=np.minimum(H,cu_p90)                                    # never more than P90 copper output
            hcu=(S0['cu']-A['cu'][:,hy])*hk*1e3/1e6-FWD_COST*S0['cu']*hk*1e3/1e6
            for K in KS:
                for c in (CV if K else [0]):
                    if K:
                        q=c*ni_p90*1e3
                        pay=np.maximum(K-A['ni'][:,hy],0)*q/1e6
                        hni=pay-pay.mean(0)*(1+MARKUP)
                    else: hni=0
                    y=base+hcu+hni; tot=y.sum(1)
                    pts.append({'H':float(H),'K':K,'c':c,'mean':round(float(tot.mean()),0),'cvar5':round(cvar(tot),0),
                                'pcum':round(float((tot<0).mean()),3),'pany':round(float((y<0).any(1).mean()),3)})
        unh=pts[0]; best=max(pts,key=lambda r:r['cvar5'])
        pick=max([r for r in pts if r['mean']>=0.95*unh['mean']],key=lambda r:(r['cvar5'],-r['H'])) if unh['mean']>0 else None
        fr=[]
        for r in sorted(pts,key=lambda r:-r['mean']):
            if not fr or r['cvar5']>fr[-1]['cvar5']: fr.append(r)
        out['opt'][f'{sc}|{mn}']={'unhedged':unh,'max_protection':best,'pick':pick,'n':len(pts),
            'cu_p90':[round(float(x),1) for x in cu_p90],'pareto':[[r['mean'],r['cvar5'],r['H'],r['K'],r['c']] for r in fr]}
json.dump(out,open('data/ops_opt.json','w'),separators=(',',':'))
