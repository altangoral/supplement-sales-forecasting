"""Duyarlılık: IRPD toplam serisi TÜFE ile arındırılınca dört modelin yüzde hatası değişiyor mu? (protokol dışı)"""
import sys; import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','analysis'))
import numpy as np, pandas as pd, pipeline as P
w,S,_,_=P.build_series(sys.argv[1]); X=P.exog(w).values; y0=S['Toplam takviye'].values.astype(float)
# yıl sonu yıllık enflasyon (BPS): 2023 %2,61, 2024 %1,57, 2025 %2,92; yıl içine eşit dağıtılır
t=(w-pd.Timestamp('2023-01-01')).days/365.25; pi=np.log([1.0261,1.0157,1.0292]); c=np.r_[0,np.cumsum(pi)]
idx=np.exp(np.interp(t,[0,1,2,3],c)); y1=y0/idx
g=lambda y:pd.Series(y,index=w).groupby(w.year).mean()
print('2023-25 değişim: nominal %.1f, arındırılmış %.1f'%tuple(100*(g(v)[2025]/g(v)[2023]-1) for v in (y0,y1)),flush=True)
for ad,y in (('nominal',y0),('arındırılmış',y1)):
    r={}
    for M in (P.Naive,P.ETS,P.MLP,P.LSTM):
        e={1:[],4:[]}; a={1:[],4:[]}
        for k in range(4):
            n=104+13*k; sc=y[:n].mean(); m=M().fit(y[:n]/sc,X[:n])
            for o in range(n-1,n+12):
                h=min(4,len(y)-1-o); f=np.asarray(m.predict(y/sc,X,o,h))*sc
                for q in (1,4):
                    if q<=h: e[q].append(abs(f[q-1]-y[o+q])); a[q].append(y[o+q])
        r[m.name]={q:round(100*sum(e[q])/sum(a[q]),1) for q in (1,4)}; print(ad,m.name,r[m.name],flush=True)
