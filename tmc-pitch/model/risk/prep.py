import sys, openpyxl, pandas as pd, numpy as np
wb=openpyxl.load_workbook(sys.argv[1],read_only=True,data_only=True)
rows=list(wb['Monthly Prices'].iter_rows(values_only=True))
hdr=rows[4]
ci,ni,ai,zi=hdr.index('Copper'),hdr.index('Nickel'),hdr.index('Aluminum'),hdr.index('Zinc')
rec=[]
for r in rows[6:]:
    if not r[0] or 'M' not in str(r[0]): continue
    y,m=str(r[0]).split('M')
    def f(v):
        try: return float(v)
        except: return np.nan
    rec.append((pd.Timestamp(int(y),int(m),1),f(r[ci]),f(r[ni]),f(r[ai]),f(r[zi])))
df=pd.DataFrame(rec,columns=['date','cu','ni','al','zn']).set_index('date')
df.to_csv(sys.argv[2])
print(df.tail(3)); print(df.loc['1990':].isna().sum())
