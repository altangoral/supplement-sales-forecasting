"""Duyarlılık koşularının özeti (protokol dışı ek analiz): her ayar için Holt'a göre medyan MASE farkı ve DM-HLN testi.

  python ek_ozet.py        # sonuc2/irpd.csv ve ek/duyarlilik_*.csv okur, ek/duyarlilik_ozet.csv yazar
"""
import glob, pandas as pd, numpy as np
from degerlendir import dm_hln, holm
R=""
def mase(d): return d.assign(ae=(d.gercek-d.tahmin).abs()).groupby(["seri","h"]).apply(lambda g: g.ae.mean()/g.olcek.iloc[0]).rename("MASE").reset_index()
base=pd.read_csv(R+"sonuc2/irpd.csv"); base=base[base.seviye!="3-Ürün"]
B={m: mase(base[base.model==m]) for m in ["Holt (ETS)","MLP (YSA)","LSTM"]}
def dm_say(d, h):
    """Varyantın Holt'a karşı DM-HLN testi (mutlak hata farkı), seri bazında; Holm düzeltmesi 8 seri üzerinden."""
    ho = base[(base.model == "Holt (ETS)") & (base.h == h)]
    ps, ts = [], []
    for seri, a in d[d.h == h].groupby("seri"):
        a = a.sort_values("hedef_hafta"); b = ho[ho.seri == seri].sort_values("hedef_hafta")
        assert list(a.hedef_hafta.astype(str)) == list(b.hedef_hafta.astype(str)), seri
        t, p = dm_hln((a.gercek.values - a.tahmin.values).__abs__() - (b.gercek.values - b.tahmin.values).__abs__(), h)
        ps.append(1.0 if np.isnan(p) else p); ts.append(t)
    adj = holm(ps); ts = np.array(ts)
    return int(((adj < 0.05) & (ts < 0)).sum()), int(((adj < 0.05) & (ts > 0)).sum()), float(min(ps))
rows=[]
for f in sorted(x for x in glob.glob(R+"ek/duyarlilik_*.csv") if not x.endswith("duyarlilik_ozet.csv")):
    d=pd.read_csv(f); v=d.varyant.iloc[0]; M=mase(d); ref="MLP (YSA)" if d.model.iloc[0]=="MLP" else "LSTM"
    for h in (1,4):
        a=M[M.h==h].set_index("seri").MASE; b=B[ref][B[ref].h==h].set_index("seri").MASE; ho=B["Holt (ETS)"][B["Holt (ETS)"].h==h].set_index("seri").MASE
        a,b,ho=a.align(b,join="inner")[0],b.reindex(a.index),ho.reindex(a.index)
        rows.append({"varyant":v,"h":h,"n_seri":len(a),"medyan_MASE":a.median(),"temel_medyan":b.median(),"holt_medyan":ho.median(),
                     "temele_gore_medyan_fark_%":100*((a-b)/b).median(),"temelden_iyi_seri":int((a<b).sum()),"holttan_iyi_seri":int((a<ho).sum()),
                     "holta_gore_medyan_fark_%":100*((a-ho)/ho).median(),"maks_fark_temel":float((a-b).abs().max()),
                     **dict(zip(("anlamli_iyi","anlamli_kotu","en_kucuk_p"), dm_say(d, h)))})
for h in (1,4):
    a=B["LSTM"][B["LSTM"].h==h].set_index("seri").MASE; ho=B["Holt (ETS)"][B["Holt (ETS)"].h==h].set_index("seri").MASE.reindex(a.index)
    rows.append({"varyant":"LSTM temel","h":h,"n_seri":len(a),"medyan_MASE":a.median(),"temel_medyan":a.median(),"holt_medyan":ho.median(),
                 "temele_gore_medyan_fark_%":0.0,"temelden_iyi_seri":0,"holttan_iyi_seri":int((a<ho).sum()),
                 "holta_gore_medyan_fark_%":100*((a-ho)/ho).median(),"maks_fark_temel":0.0,
                 **dict(zip(("anlamli_iyi","anlamli_kotu","en_kucuk_p"), dm_say(base[base.model=="LSTM"], h)))})
S=pd.DataFrame(rows); S.to_csv("ek/duyarlilik_ozet.csv",index=False)
print(S[["varyant","h","medyan_MASE","holt_medyan","holta_gore_medyan_fark_%","holttan_iyi_seri","anlamli_iyi","anlamli_kotu","en_kucuk_p"]].round(3).to_string())
for m in ["MLP (YSA)","LSTM"]:
  for h in (1,4):
    a=B[m][B[m].h==h].set_index("seri").MASE; ho=B["Holt (ETS)"][B["Holt (ETS)"].h==h].set_index("seri").MASE
    print(m,h,"n",len(a),"medyan",round(a.median(),3),"holt",round(ho.median(),3),"holttan iyi",int((a<ho).sum()),"fark%",round(100*((a-ho)/ho).median(),1))
