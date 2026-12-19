import json
# PFS NORI-D steady state (payable products), per year at 10.8 Mtpa wet
SS_WET=10.8e6
prod={'Ni':97e3,'Cu':70e3,'Co':7.4e3,'Mn':2389e3}
per_wt={k:v/SS_WET for k,v in prod.items()}  # tonnes metal per wet tonne
decks={
 'TMC PFS deck':{'Ni':20295,'Cu':11440,'Co':56117,'Mn':545},
 'Spot Dec-2026':{'Ni':14925,'Cu':11892.5,'Co':20*2204.62,'Mn':462},
 'Street long-term':{'Ni':16000,'Cu':13500,'Co':16*2204.62,'Mn':450},
 'Spot, Mn unsold':{'Ni':14925,'Cu':11892.5,'Co':20*2204.62,'Mn':0},
}
OPEX=243.6
out={}
for d,p in decks.items():
    rev={k:per_wt[k]*p[k] for k in prod}
    tot=sum(rev.values())
    out[d]={'rev':{k:round(v,1) for k,v in rev.items()},'total':round(tot,1),
            'share':{k:round(100*v/tot,1) for k,v in rev.items()},
            'margin':round(tot-OPEX,1),'annual_rev_bn':round(tot*SS_WET/1e9,2)}
print(json.dumps(out,indent=1))
print('kg per wet t',{k:round(v*1000,3) for k,v in per_wt.items()})
# market shares
mkt={'Ni':4.07e6,'Cu':25.8e6,'Co':310e3,'Mn':20.0e6}
print('share of world supply %',{k:round(100*prod[k]/mkt[k],2) for k in prod})
# deck vs spot gaps
for k in prod:
    g=decks['Spot Dec-2026'][k]/decks['TMC PFS deck'][k]-1
    print(k,'spot vs deck %',round(100*g,1),' annual $M gap',round((decks['Spot Dec-2026'][k]-decks['TMC PFS deck'][k])*prod[k]/1e6))
# 10% sensitivity per wet t and annual
for k in prod: print(k,'10% move $/wt',round(per_wt[k]*decks['Spot Dec-2026'][k]*0.1,1),'annual $M',round(prod[k]*decks['Spot Dec-2026'][k]*0.1/1e6))
# COMEX premium value
print('copper 7% premium on 70kt at spot $M',round(0.07*11892.5*70e3/1e6))
# volume scenarios (Mt wet)
years=list(range(2027,2036))
vol={
 'Company plan':[0.2,3.0,4.5,6.0,10.8,10.8,10.8,10.8,10.8],
 'Base (2-yr slip)':[0,0,1.0,3.0,3.0,6.0,10.8,10.8,10.8],
 'Bear (delays, single system)':[0,0,0,0,1.0,3.0,3.0,3.0,3.0],
}
price_paths={  # Cu path
 'Cu':{'Low':[11000]*9,'Base':[12900,12500,13000,13500,13800,14100,14400,14700,15000],'High':[13500,14000,15000,15800,16000,16300,16600,16800,17000]},
}
res={}
for s,v in vol.items():
    cu=[round(x*1e6*per_wt['Cu']/1e3,1) for x in v]
    ni=[round(x*1e6*per_wt['Ni']/1e3,1) for x in v]
    rev=[round(x*1e6*out['Spot Dec-2026']['total']/1e9,2) for x in v]
    res[s]={'wet_Mt':v,'Cu_kt':cu,'Ni_kt':ni,'Rev_bn_spot':rev,'cum_Cu_kt':round(sum(cu),0),'cum_rev_bn':round(sum(rev),1)}
print(json.dumps(res,indent=1))
json.dump({'decks':out,'per_wt':per_wt,'scen':res,'years':years},open('model.json','w'),indent=1)
