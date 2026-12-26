"""
Protokol 2 değerlendirmesi (bkz. PROTOCOL.tr.md, "Protokol 2")

  python degerlendir_v2.py            # sonuc2/ (Protokol 1) ve sonuc3/ (Protokol 2) okur, sonuc3/ozet_p2_*.csv yazar
  python degerlendir_v2.py --veri irpd   # yalnız bir veri seti (diğeri henüz koşmadıysa)

Beş modelin Protokol 2 kümesi: Naive ve Holt (Protokol 1'den, değişmedi) +
SARIMAX (P2), MLP (P2), LSTM (P2). Ablasyon: her zaman takvimsiz MLP ve LSTM.
"""
import argparse, glob
import numpy as np
import pandas as pd
from scipy import stats
from degerlendir import metrics, add_bottom_up, dm_hln, holm

SABIT = ["Naive", "Holt (ETS)"]
P1 = ["Naive", "Holt (ETS)", "SARIMAX", "MLP (YSA)", "LSTM"]
P2 = ["Naive", "Holt (ETS)", "SARIMAX (P2)", "MLP (P2)", "LSTM (P2)"]
HOLTA_KARSI = ["MLP (YSA)", "LSTM", "SARIMAX", "MLP (P2)", "LSTM (P2)", "SARIMAX (P2)", "MLP takvimsiz", "LSTM takvimsiz",
               "MLP takvimli", "LSTM takvimli"]   # son ikisi: aynı koşudaki Protokol 1 kolu (ortam farkını ayırmak için)


def oku(veriler):
    f1 = [pd.read_csv(f) for v in veriler for f in sorted(glob.glob(f"sonuc2/{v}.csv") + glob.glob(f"sonuc2/{v}_p*.csv"))]
    f2 = [pd.read_csv(f) for v in veriler for f in sorted(glob.glob(f"sonuc3/{v}.csv") + glob.glob(f"sonuc3/{v}_p[0-9].csv"))]
    s2 = [pd.read_csv(f) for v in veriler for f in sorted(glob.glob(f"sonuc3/{v}.secim.csv") + glob.glob(f"sonuc3/{v}_p[0-9].secim.csv"))]
    F1 = pd.concat(f1, ignore_index=True); F1 = F1[F1.seviye != "3-Ürün"]
    F2 = pd.concat(f2, ignore_index=True)
    for F in (F1, F2):
        F["origin"] = F.origin.astype(str); F["hedef_hafta"] = F.hedef_hafta.astype(str)
    return F1, F2, pd.concat(s2, ignore_index=True)


def oku_p2(veriler):
    f2 = [pd.read_csv(f) for v in veriler for f in sorted(glob.glob(f"sonuc3/{v}.csv") + glob.glob(f"sonuc3/{v}_p[0-9].csv"))]
    s2 = [pd.read_csv(f) for v in veriler for f in sorted(glob.glob(f"sonuc3/{v}.secim.csv") + glob.glob(f"sonuc3/{v}_p[0-9].secim.csv"))]
    F2 = pd.concat(f2, ignore_index=True)
    F2["origin"] = F2.origin.astype(str); F2["hedef_hafta"] = F2.hedef_hafta.astype(str)
    return None, F2, pd.concat(s2, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--veri", default="irpd,amazon")
    ap.add_argument("--tek-kosu", action="store_true", help="Protokol 1 modellerini de sonuc3/ içinden al (deney_v2.py --sabit ile üretilen koşu)")
    a = ap.parse_args()
    veriler = a.veri.split(",")
    if a.tek_kosu:
        _, F2, S = oku_p2(veriler)
        es = {"MLP takvimli": "MLP (YSA)", "LSTM takvimli": "LSTM", "SARIMAX takvimli": "SARIMAX"}
        F1 = pd.concat([F2[F2.model.isin(SABIT)], F2[F2.model.isin(es)].assign(model=lambda d: d.model.map(es))], ignore_index=True)
        F2 = F2[~F2.model.isin(SABIT + ["SARIMAX takvimli"])]
    else:
        F1, F2, S = oku(veriler)
    # tutarlılık: aynı seri, dönem, hedef haftalar
    k1 = F1[F1.model == "Holt (ETS)"].groupby(["veri", "seri"]).size(); k2 = F2[F2.model == "MLP (P2)"].groupby(["veri", "seri"]).size()
    assert k1.sort_index().equals(k2.sort_index()), "Protokol 1 ve 2 satır sayıları uyuşmuyor"
    # 'takvimli' kolları Protokol 1 ile aynı olmalı (tek koşu kipinde zaten aynı satırlar)
    for m2, m1 in (() if a.tek_kosu else (("MLP takvimli", "MLP (YSA)"), ("LSTM takvimli", "LSTM"))):
        x = F2[F2.model == m2].sort_values(["veri", "seri", "origin", "h"]).tahmin.values
        y = F1[F1.model == m1].sort_values(["veri", "seri", "origin", "h"]).tahmin.values
        print(f"{m2} ile Protokol 1 arasındaki en büyük fark: {np.abs(x - y).max():.6f}")
    F = add_bottom_up(pd.concat([F1, F2], ignore_index=True))
    F = F.assign(ae=(F.tahmin - F.gercek).abs())
    M = metrics(F, ["veri", "seviye", "seri", "model", "h"]); M.to_csv("sonuc3/ozet_p2_metrik.csv", index=False)

    # 1) ortalama sıra: grup serileri, Protokol 1 ve Protokol 2 kümeleri
    rows = []
    for (v, h), d in M[M.seviye == "2-Grup"].groupby(["veri", "h"]):
        T = d.pivot(index="seri", columns="model", values="MASE")
        for ad, kume in (("Protokol 1", P1), ("Protokol 2", P2)):
            R = T[kume].rank(axis=1); fr = stats.friedmanchisquare(*[T[c].values for c in kume])
            for c in kume:
                rows.append({"veri": v, "h": h, "protokol": ad, "model": c, "ort_sira": R[c].mean(), "medyan_MASE": T[c].median(), "ort_MASE": T[c].mean(),
                             "birinci_oldugu_seri": int((R[c] == 1).sum()), "seri_sayisi": len(T), "friedman_p": fr.pvalue})
    pd.DataFrame(rows).to_csv("sonuc3/ozet_p2_sira.csv", index=False)

    # 2) Holt'a karşı DM-HLN + Holm (Protokol 1'deki gibi: toplamlar dahil tüm seriler; Holm her veri x ufuk x model için)
    tests = []
    for (v, h), d in F[F.h.isin([1, 4])].groupby(["veri", "h"]):
        H = d[d.model == "Holt (ETS)"]
        for m in HOLTA_KARSI:
            blok = []
            for s, A in d[d.model == m].groupby("seri"):
                A = A.sort_values("hedef_hafta"); B = H[H.seri == s].sort_values("hedef_hafta")
                assert list(A.hedef_hafta) == list(B.hedef_hafta), (v, h, m, s)
                t, p = dm_hln(A.ae.values - B.ae.values, h)
                blok.append({"veri": v, "h": h, "seri": s, "model": m, "n": len(A), "dm_t": t, "p": p})
            blok = pd.DataFrame(blok); blok["p_holm"] = holm(blok.p.fillna(1).values); tests.append(blok)
    T = pd.concat(tests, ignore_index=True)
    T["sonuc"] = np.where(T.p_holm < 0.05, np.where(T.dm_t < 0, "model daha iyi", "Holt daha iyi"), "fark anlamlı değil")
    T.to_csv("sonuc3/ozet_p2_dm.csv", index=False)

    # 3) yön: doğrudan seriler (toplam + gruplar; gruplardan toplanan seri hariç)
    yon = []
    D = M[M.seri != "Toplam (gruplardan)"]
    for (v, h), d in D[D.h.isin([1, 4])].groupby(["veri", "h"]):
        T_ = d.pivot(index="seri", columns="model", values="MASE"); ho = T_["Holt (ETS)"]
        for m in HOLTA_KARSI:
            r = (T_[m] - ho) / ho
            yon.append({"veri": v, "h": h, "model": m, "seri_sayisi": len(r), "holttan_iyi": int((r < 0).sum()), "medyan_fark_yuzde": 100 * r.median(),
                        "medyan_MASE": T_[m].median(), "holt_medyan_MASE": ho.median()})
    Y = pd.DataFrame(yon); Y.to_csv("sonuc3/ozet_p2_yon.csv", index=False)

    # 4) seçim sıklığı
    sec = S.groupby(["veri", "model"]).secilen.apply(lambda x: (x == "takvimsiz").mean() * 100).rename("takvimsiz_secim_yuzde").reset_index()
    sec["n"] = S.groupby(["veri", "model"]).size().values; sec.to_csv("sonuc3/ozet_p2_secim.csv", index=False)

    pd.set_option("display.width", 220)
    R = pd.DataFrame(rows)
    for v in veriler:
        for h in (1, 4):
            r = R[(R.veri == v) & (R.h == h)].pivot(index="model", columns="protokol", values="ort_sira").round(2)
            print(f"\n== {v}, {h} hafta: ortalama sıra"); print(r.to_string())
    print("\n== Holt'a karşı (yön)"); print(Y.round(3).to_string())
    print("\n== Holt'a karşı (anlamlılık)"); print(T.groupby(["veri", "h", "model", "sonuc"]).size().unstack(fill_value=0).to_string())
    print("\n== seçim"); print(sec.round(1).to_string())


if __name__ == "__main__":
    main()
