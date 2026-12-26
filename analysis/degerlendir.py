"""
Metrikler ve anlamlılık testleri: PROTOCOL.tr.md'deki karşılaştırmalar

  python degerlendir.py --dir sonuc2
Girdi: deney.py çıktıları. Çıktı: sonuc2/ozet_*.csv
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy import stats

ORDER = ["Naive", "Holt (ETS)", "SARIMAX", "MLP (YSA)", "LSTM"]
PAIRS = [("MLP (YSA)", "Holt (ETS)"), ("LSTM", "Holt (ETS)"), ("SARIMAX", "Holt (ETS)"), ("Holt (ETS)", "Naive")]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def dm_hln(d, h):
    """Diebold–Mariano, Harvey–Leybourne–Newbold küçük örnek düzeltmesi, Bartlett çekirdeği (h-1 gecikme)."""
    d = np.asarray(d, float); n = len(d); dc = d - d.mean()
    g = [(dc[k:] * dc[:n - k]).sum() / n for k in range(h)]
    var = (g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))) / n
    if var <= 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return t, 2 * stats.t.sf(abs(t), n - 1)


def metrics(F, keys):
    F = F.assign(ae=(F.tahmin - F.gercek).abs())
    F["sae"] = F.ae / F.olcek
    g = F.groupby(keys)
    return pd.DataFrame({"MASE": g.sae.mean(), "WAPE": 100 * g.ae.sum() / g.gercek.sum(),
                         "sapma": 100 * (g.tahmin.sum() / g.gercek.sum() - 1), "n": g.size()}).reset_index()


def add_bottom_up(F):
    """Grup tahminlerinin toplamı → 'Toplam (gruplardan)' serisi; ölçek doğrudan toplam serisinden."""
    out = [F]
    for v, d in F.groupby("veri"):
        grp = d[d.seviye == "2-Grup"].groupby(["donem", "egitim_hafta", "model", "h", "origin", "hedef_hafta"])[["gercek", "tahmin"]].sum().reset_index()
        sc = d[d.seviye == "1-Toplam"].drop_duplicates("donem").set_index("donem").olcek
        grp["olcek"] = grp.donem.map(sc); grp["veri"] = v; grp["seri"] = "Toplam (gruplardan)"; grp["seviye"] = "1-Toplam"
        out.append(grp)
    return pd.concat(out, ignore_index=True)


def group_level(F, out):
    F = add_bottom_up(F)
    M = metrics(F, ["veri", "seviye", "seri", "model", "h"]); M.to_csv(f"{out}/ozet_metrik.csv", index=False)
    Mf = metrics(F, ["veri", "seviye", "seri", "donem", "model", "h"]); Mf.to_csv(f"{out}/ozet_metrik_donem.csv", index=False)
    ranks, tests = [], []
    for (v, h), d in M[M.seviye == "2-Grup"].groupby(["veri", "h"]):
        P_ = d.pivot(index="seri", columns="model", values="MASE")[ORDER]
        r = P_.rank(axis=1)
        fr = stats.friedmanchisquare(*[P_[c].values for c in ORDER])
        for c in ORDER:
            ranks.append({"veri": v, "h": h, "model": c, "ort_sira": r[c].mean(), "ort_MASE": P_[c].mean(),
                          "medyan_MASE": P_[c].median(), "birinci_oldugu_seri": int((r[c] == 1).sum()),
                          "seri_sayisi": len(P_), "friedman_p": fr.pvalue})
    R = pd.DataFrame(ranks); R.to_csv(f"{out}/ozet_sira.csv", index=False)
    F = F.assign(ae=(F.tahmin - F.gercek).abs())
    for (v, h), d in F[F.h.isin([1, 4])].groupby(["veri", "h"]):
        for a, b in PAIRS:
            block = []
            for s, ds_ in d.groupby("seri"):
                A = ds_[ds_.model == a].sort_values("hedef_hafta"); B = ds_[ds_.model == b].sort_values("hedef_hafta")
                t, p = dm_hln(A.ae.values - B.ae.values, h)
                block.append({"veri": v, "h": h, "seri": s, "seviye": ds_.seviye.iloc[0], "karsilastirma": f"{a} – {b}",
                              "n": len(A), "dm_t": t, "p": p})
            block = pd.DataFrame(block); block["p_holm"] = holm(block.p.fillna(1).values)
            tests.append(block)
    T = pd.concat(tests, ignore_index=True)
    T["sonuc"] = np.where(T.p_holm < 0.05, np.where(T.dm_t < 0, "ilk model daha iyi", "ikinci model daha iyi"), "fark anlamlı değil")
    T.to_csv(f"{out}/ozet_dm.csv", index=False)
    return M, Mf, R, T


def learning_curve(L, out):
    """L: tüm eğitim uzunlukları (etiket sütunu 'pencere'); kazanç = (MASE_Holt - MASE_model) / MASE_Holt."""
    M = metrics(L, ["pencere", "seri", "seviye", "model", "h"])
    P_ = M.pivot_table(index=["pencere", "seri", "h"], columns="model", values="MASE").reset_index()
    rows = []
    for (w, h), d in P_.groupby(["pencere", "h"]):
        for c in ORDER:
            rows.append({"pencere": w, "h": h, "model": c, "medyan_MASE": d[c].median(), "ort_MASE": d[c].mean(),
                         "medyan_kazanc_yuzde": 100 * ((d["Holt (ETS)"] - d[c]) / d["Holt (ETS)"]).median(),
                         "holtu_gectigi_seri": int((d[c] < d["Holt (ETS)"]).sum()), "seri_sayisi": len(d)})
    C = pd.DataFrame(rows); C.to_csv(f"{out}/ozet_ogrenme.csv", index=False)
    return C


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="sonuc2"); a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    files = [f for f in glob.glob(f"{a.dir}/irpd*.csv") + glob.glob(f"{a.dir}/amazon_p*.csv")]
    if files:
        F = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        M, Mf, R, T = group_level(F, a.dir)
        print(R.round(3).to_string(index=False))
    lfiles = sorted(glob.glob(f"{a.dir}/ogrenme_*.csv"))
    if files and lfiles:
        L = pd.concat([pd.read_csv(f) for f in lfiles], ignore_index=True)
        L["pencere"] = L.egitim_hafta.map({52: "1 yıl", 104: "2 yıl", 208: "4 yıl"})
        full = F[(F.veri == "amazon") & F.donem.isin([2, 3])].assign(pencere="Tüm geçmiş")   # Adım 1'in son iki dönemi
        C = learning_curve(pd.concat([L, full], ignore_index=True), a.dir)
        print(C[C.h.isin([1, 4])].round(3).to_string(index=False))
