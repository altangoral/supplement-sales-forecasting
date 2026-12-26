"""
Amazon takviye yorum serileri ve takvim değişkenleri (amazon_filtre.py çıktısından).
deney.py bu dosyadaki build() ve amazon_exog() işlevlerini kullanır.

Dönem: 2017-01-02 – 2023-03-19. Mart 2023 sonundan itibaren veri toplama seyreldiği için sonrası kullanılmaz.
Doğrudan çalıştırılırsa ilk turdaki tek dönemlik (son 26 hafta) hızlı değerlendirmeyi yapar:
    python amazon_analiz.py --ozet amazon_ozet --out sonuc_amazon
"""
import argparse, os, warnings
import numpy as np
import pandas as pd
import pipeline as P   # modeller ve ayarlar IRPD ile birebir aynı

warnings.filterwarnings("ignore")
START, END = "2017-01-02", "2023-03-13"   # son tam toplanmış hafta (bkz. PROTOCOL.tr.md)
PRIME_DAY = ["2017-07-11", "2018-07-16", "2019-07-15", "2020-10-13", "2021-06-21", "2022-07-12"]
BLACK_FRIDAY = ["2017-11-24", "2018-11-23", "2019-11-29", "2020-11-27", "2021-11-26", "2022-11-25"]


def amazon_exog(weeks):
    """Takvim değişkenleri: yorum alımdan 1-3 hafta sonra yazıldığı için kampanyaların sonraki 3 haftası işaretlenir."""
    X = pd.DataFrame(index=weeks)
    def after(dates):
        v = np.zeros(len(weeks))
        for d in dates:
            w0 = pd.Timestamp(d).to_period("W-SUN").start_time
            for k in (1, 2, 3):
                idx = weeks.get_indexer([w0 + pd.Timedelta(weeks=k)])[0]
                if idx >= 0:
                    v[idx] = 1.0
        return v
    X["prime_sonrasi"] = after(PRIME_DAY)
    X["bf_sonrasi"] = after(BLACK_FRIDAY)
    t = np.arange(len(weeks)) / 52.1775
    for k in (1, 2):
        X[f"sin{k}"], X[f"cos{k}"] = np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)
    return X


def build(ozet):
    weeks = pd.date_range(START, END, freq="W-MON")
    g = pd.read_csv(f"{ozet}/haftalik_gruplar.csv", parse_dates=["hafta"])
    G = g.pivot_table(index="hafta", columns="grup", values="yorum", aggfunc="sum").reindex(weeks).fillna(0)
    series = {"Toplam takviye": G.sum(axis=1)}
    for c in G.columns:
        series[c] = G[c]
    p = pd.read_csv(f"{ozet}/haftalik_urunler.csv", parse_dates=["hafta"])
    p = p[(p.hafta >= START) & (p.hafta <= END)]
    meta = pd.read_csv(f"{ozet}/urunler.csv", usecols=["parent_asin", "grup", "baslik"]).set_index("parent_asin")
    for asin in p.groupby("parent_asin").yorum.sum().sort_values(ascending=False).head(5).index:
        x = p[p.parent_asin == asin].set_index("hafta").yorum.reindex(weeks).fillna(0)
        series[f"Ürün: {meta.loc[asin, 'baslik'][:45]}"] = x
    level = {k: ("1-Toplam" if k == "Toplam takviye" else "3-Ürün" if k.startswith("Ürün:") else "2-Grup") for k in series}
    return weeks, series, level


def run(ozet, out):
    os.makedirs(out, exist_ok=True)
    weeks, series, level = build(ozet)
    Xs = amazon_exog(weeks).values; n = len(weeks); n_tr = n - P.TEST_WEEKS
    rows, info = [], []
    for name, ser in series.items():
        y_raw = ser.values.astype(float); scale = y_raw[:n_tr].mean(); y = y_raw / scale
        for M in P.MODELS:
            m = M().fit(y[:n_tr], Xs[:n_tr])
            extra = getattr(m, "order", None) or getattr(m, "cfg", None)
            info.append({"seri": name, "model": m.name, "secim": str(extra) if extra else ""})
            for o in range(n_tr - 1, n - 1):
                h = min(P.HORIZON, n - 1 - o)
                f = m.predict(y, Xs, o, h) * scale
                for i in range(h):
                    rows.append({"seri": name, "seviye": level[name], "model": m.name, "h": i + 1,
                                 "origin": weeks[o].date(), "hedef_hafta": weeks[o + 1 + i].date(),
                                 "gercek": y_raw[o + 1 + i], "tahmin": max(f[i], 0.0)})
            print(f"{name:50s} {m.name:20s} tamam", flush=True)
    F = pd.DataFrame(rows)
    grp = F[F.seviye == "2-Grup"].groupby(["model", "h", "origin", "hedef_hafta"])[["gercek", "tahmin"]].sum().reset_index()
    grp["seri"], grp["seviye"] = "Toplam takviye (gruplardan)", "1-Toplam"
    F = pd.concat([F, grp], ignore_index=True)
    F.to_csv(f"{out}/tahminler.csv", index=False)
    def sc(name):
        base = "Toplam takviye" if name.startswith("Toplam takviye") else name
        return np.mean(np.abs(np.diff(series[base].values[:n_tr])))
    def metr(g):
        e = g.tahmin - g.gercek; nz = g.gercek > 0
        return pd.Series({"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                          "MAPE": 100 * (e[nz].abs() / g.gercek[nz]).mean(), "MASE": e.abs().mean() / sc(g.name[0])})
    R = F.groupby(["seri", "model", "h"]).apply(metr).reset_index()
    R["seviye"] = R.seri.map(lambda s: "1-Toplam" if s.startswith("Toplam") else level.get(s, ""))
    R.to_csv(f"{out}/metrikler.csv", index=False)
    pd.DataFrame(info).to_csv(f"{out}/model_secimleri.csv", index=False)
    # seri özellikleri (hacim ve gürültü), IRPD ile aynı eksende kıyas için
    feats = pd.DataFrame([{"seri": k, "seviye": level[k], "ort_haftalik": v.values[:n_tr].mean(),
                           "CV": v.values[:n_tr].std() / v.values[:n_tr].mean(),
                           "acf1": pd.Series(v.values[:n_tr]).autocorr(1)} for k, v in series.items()])
    feats.to_csv(f"{out}/seri_ozellikleri.csv", index=False)
    return R, F


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ozet", default="amazon_ozet"); ap.add_argument("--out", default="sonuc_amazon")
    a = ap.parse_args(); run(a.ozet, a.out)
