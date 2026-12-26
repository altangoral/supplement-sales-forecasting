"""
Çok dönemli değerlendirme: PROTOCOL.tr.md Adım 1 (ve --egitim ile Adım 2, öğrenme eğrisi)

Örnekler:
  python deney.py --veri irpd   --raw raw_dataset/sales_raw.csv --out sonuc2/irpd.csv
  python deney.py --veri amazon --ozet amazon_ozet             --out sonuc2/amazon.csv
  python deney.py --veri amazon --ozet amazon_ozet --donemler 2,3 --egitim 104 --out sonuc2/ogrenme_104.csv

Çıktı: her tahmin bir satır (seri, dönem, model, ufuk, hedef hafta, gerçek, tahmin, ölçek).
Metrikler ve testler degerlendir.py ile hesaplanır.
"""
import argparse, gc, os, time, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import pipeline as P

warnings.filterwarnings("ignore")
PLAN = {"irpd": (13, 4), "amazon": (26, 4)}     # (dönem başına test haftası, dönem sayısı)


def load(veri, raw, ozet):
    if veri == "irpd":
        weeks, series, level, _ = P.build_series(raw)
        X = P.exog(weeks).values
    else:
        import amazon_analiz as A
        weeks, series, level = A.build(ozet)
        X = A.amazon_exog(weeks).values
    series = {k: v for k, v in series.items() if level[k] != "3-Ürün"}   # ürün serileri bu değerlendirmeye girmez
    return weeks, series, level, X


def folds_of(n, veri):
    tw, nf = PLAN[veri]
    return [(n - tw * (nf - k), tw) for k in range(nf)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", choices=["irpd", "amazon"], required=True)
    ap.add_argument("--raw", default="raw_dataset/sales_raw.csv")
    ap.add_argument("--ozet", default="amazon_ozet")
    ap.add_argument("--parca", default="0/1", help="serilerin i/n alt kümesi (paralel çalıştırma)")
    ap.add_argument("--donemler", default="", help="örn. 2,3 → yalnız bu dönemler (0'dan başlar)")
    ap.add_argument("--egitim", type=int, default=0, help="0 = tüm geçmiş; N = eğitimde yalnız son N hafta")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    weeks, series, level, X = load(a.veri, a.raw, a.ozet)
    n = len(weeks)
    folds = folds_of(n, a.veri)
    use = [int(x) for x in a.donemler.split(",")] if a.donemler else list(range(len(folds)))
    i, m = map(int, a.parca.split("/"))
    names = [k for j, k in enumerate(series) if j % m == i]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    first = True
    for name in names:
        y_raw = series[name].values.astype(float)
        for k in use:
            n_tr, n_te = folds[k]
            t0 = time.time()
            start = max(0, n_tr - a.egitim) if a.egitim else 0
            y_all, X_all, ntr = y_raw[start:], X[start:], n_tr - start
            scale = y_all[:ntr].mean()                              # yalnız eğitim penceresinden
            y = y_all / scale
            olcek = np.mean(np.abs(np.diff(y_raw[:n_tr])))          # MASE ölçeği: tam geçmişteki naive hatası
            rows = []
            for M in P.MODELS:
                mdl = M().fit(y[:ntr], X_all[:ntr])
                for o in range(ntr - 1, ntr - 1 + n_te):
                    h = min(P.HORIZON, len(y) - 1 - o)
                    if h <= 0:
                        continue
                    f = mdl.predict(y, X_all, o, h) * scale
                    for j in range(h):
                        rows.append({"veri": a.veri, "seri": name, "seviye": level[name], "donem": k,
                                     "egitim_hafta": ntr, "model": mdl.name, "h": j + 1,
                                     "origin": weeks[start + o].date(), "hedef_hafta": weeks[start + o + 1 + j].date(),
                                     "gercek": y_raw[start + o + 1 + j], "tahmin": max(float(f[j]), 0.0), "olcek": olcek})
            pd.DataFrame(rows).to_csv(a.out, mode="w" if first else "a", header=first, index=False)
            first = False
            tf.keras.backend.clear_session(); gc.collect()
            print(f"{a.veri} | {name[:40]:40s} | dönem {k} | eğitim {ntr:3d} hf | {time.time() - t0:5.0f} sn", flush=True)


if __name__ == "__main__":
    main()
