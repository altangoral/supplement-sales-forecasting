"""
Protokol 2: takvim girdileri seçimlik (bkz. PROTOCOL.tr.md, "Protokol 2").
SARIMAX, MLP ve LSTM her seri ve dönemde takvimli ve takvimsiz kurulur; hangisinin kullanılacağına yalnız eğitim penceresi karar verir
(ağlarda son 20 haftalık doğrulama hatası, SARIMAX'ta AIC). Başka hiçbir ayar değişmez.

  python deney_v2.py --veri irpd   --raw raw_dataset/sales_raw.csv --out sonuc3/irpd.csv
  python deney_v2.py --veri amazon --ozet amazon_ozet --out sonuc3/amazon.csv   [--parca i/n]

Çıktı: tahmin satırları (deney.py ile aynı sütunlar) ve <out>.secim.csv (seri, dönem, model, doğrulama ölçütleri, seçilen girdi seti).
Model adları: "MLP takvimli" (= Protokol 1), "MLP takvimsiz", "MLP (P2)" (seçilen); LSTM için aynısı; "SARIMAX (P2)".
"""
import argparse, gc, os, time, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import pipeline as P
from deney import load, folds_of

warnings.filterwarnings("ignore")


class MLP2(P.MLP):
    """P.MLP ile aynı eğitim; ek olarak seçilen yapının doğrulama MAE'sini saklar."""
    def fit(self, y, X):
        n = len(y); idx = np.arange(P.LAGS - 1, n - 1)
        tr, va = idx[idx < n - P.VAL_WEEKS - 1], idx[idx >= n - P.VAL_WEEKS - 1]
        best = None
        for hid, a in self.grid:
            m = self._make(hid, a, 0).fit(P.lag_matrix(y, X, tr), y[tr + 1])
            err = np.mean(np.abs(m.predict(P.lag_matrix(y, X, va)) - y[va + 1]))
            if best is None or err < best[0]:
                best = (err, hid, a)
        self.val, self.cfg = float(best[0]), best[1:]
        self.models = [self._make(*self.cfg, s).fit(P.lag_matrix(y, X, idx), y[idx + 1]) for s in P.RNG_SEEDS]
        return self


class LSTM2(P.LSTM):
    """P.LSTM ile aynı eğitim; ek olarak 3 başlangıcın en düşük doğrulama kayıplarının ortalamasını saklar."""
    def fit(self, y, X):
        import tensorflow as tf
        n = len(y); idx = np.arange(P.LAGS - 1, n - 1)
        tr, va = idx[idx < n - P.VAL_WEEKS - 1], idx[idx >= n - P.VAL_WEEKS - 1]
        Xtr, ytr = self._xy(y, X, tr); Xva, yva = self._xy(y, X, va)
        self.models, vals = [], []
        for s in P.RNG_SEEDS[:3]:
            m = self._net(Xtr.shape[2], s)
            h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=400, batch_size=16, verbose=0,
                      callbacks=[tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
            vals.append(min(h.history["val_loss"])); self.models.append(m)
        self.val = float(np.mean(vals))
        return self


class SARIMAX2:
    """18 derece x {takvimli, takvimsiz}; en düşük AIC. Eşitlikte takvimli (önce denenir)."""
    def fit(self, y, X):
        from statsmodels.tsa.statespace.sarimax import SARIMAX as S
        self.fits = {}                                             # use -> (aic, derece, sonuç)
        for use in (True, False):
            for d in (0, 1):
                for p in (0, 1, 2):
                    for q in (0, 1, 2):
                        try:
                            r = S(y, exog=X if use else None, order=(p, d, q), trend="c" if d == 0 else "n").fit(disp=False)
                        except Exception:
                            continue
                        if use not in self.fits or r.aic < self.fits[use][0]:
                            self.fits[use] = (float(r.aic), (p, d, q), r)
        self.aic = {u: f[0] for u, f in self.fits.items()}
        self.use = True if (True in self.fits and (False not in self.fits or self.fits[True][0] <= self.fits[False][0])) else False
        self.order = self.fits[self.use][1]
        return self

    def predict(self, y, X, o, h, use=None):
        use = self.use if use is None else use
        res = self.fits[use][2]
        if use:
            return np.asarray(res.apply(endog=y[:o + 1], exog=X[:o + 1]).forecast(h, exog=X[o + 1:o + 1 + h]))
        return np.asarray(res.apply(endog=y[:o + 1]).forecast(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", choices=["irpd", "amazon"], required=True)
    ap.add_argument("--raw", default="raw_dataset/sales_raw.csv")
    ap.add_argument("--ozet", default="amazon_ozet")
    ap.add_argument("--parca", default="0/1")
    ap.add_argument("--donemler", default="")
    ap.add_argument("--seri", default="", help="yalnız bu seri (deneme için)")
    ap.add_argument("--sabit", action="store_true", help="aynı koşuda Protokol 1'in değişmeyen modellerini ve takvimli SARIMAX'ı da üret "
                                                         "(başka bir ortamda tek başına çalıştırmak için)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    weeks, series, level, X = load(a.veri, a.raw, a.ozet)
    X = np.asarray(X, float); X0 = np.zeros((len(X), 0))
    n = len(weeks); folds = folds_of(n, a.veri)
    use = [int(x) for x in a.donemler.split(",")] if a.donemler else list(range(len(folds)))
    i, m = map(int, a.parca.split("/"))
    names = [k for k in series if level[k] != "3-Ürün"]
    names = [k for j, k in enumerate(names) if j % m == i and (not a.seri or k == a.seri)]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    sec_out = a.out.replace(".csv", ".secim.csv")
    first = True
    for name in names:
        y_raw = series[name].values.astype(float)
        for k in use:
            n_tr, n_te = folds[k]; t0 = time.time()
            scale = y_raw[:n_tr].mean(); y = y_raw / scale
            olcek = np.mean(np.abs(np.diff(y_raw[:n_tr])))
            rows, secim = [], []

            def tahmin(mdl, Xk, ad, **kw):
                for o in range(n_tr - 1, n_tr - 1 + n_te):
                    h = min(P.HORIZON, len(y) - 1 - o)
                    if h <= 0:
                        continue
                    f = mdl.predict(y, Xk, o, h, **kw) * scale
                    for j in range(h):
                        rows.append({"veri": a.veri, "seri": name, "seviye": level[name], "donem": k, "egitim_hafta": n_tr, "model": ad, "h": j + 1,
                                     "origin": weeks[o].date(), "hedef_hafta": weeks[o + 1 + j].date(),
                                     "gercek": y_raw[o + 1 + j], "tahmin": max(float(f[j]), 0.0), "olcek": olcek})

            for Sinif, ad in ((MLP2, "MLP"), (LSTM2, "LSTM")):
                v = {}
                for etiket, Xk in (("takvimli", X), ("takvimsiz", X0)):
                    mdl = Sinif().fit(y[:n_tr], Xk[:n_tr]); v[etiket] = mdl.val
                    n0 = len(rows); tahmin(mdl, Xk, f"{ad} {etiket}")
                    v[etiket + "_rows"] = rows[n0:]
                sec = "takvimli" if v["takvimli"] <= v["takvimsiz"] else "takvimsiz"
                rows += [dict(r, model=f"{ad} (P2)") for r in v[sec + "_rows"]]
                secim.append({"veri": a.veri, "seri": name, "donem": k, "model": ad, "olcut_takvimli": v["takvimli"], "olcut_takvimsiz": v["takvimsiz"],
                              "secilen": sec, "ayrinti": ""})
            sx = SARIMAX2().fit(y[:n_tr], X[:n_tr]); tahmin(sx, X, "SARIMAX (P2)")
            if a.sabit:
                tahmin(sx, X, "SARIMAX takvimli", use=True)
                for Sinif in (P.Naive, P.ETS):
                    tahmin(Sinif().fit(y[:n_tr], X[:n_tr]), X, Sinif.name)
            secim.append({"veri": a.veri, "seri": name, "donem": k, "model": "SARIMAX", "olcut_takvimli": sx.aic.get(True), "olcut_takvimsiz": sx.aic.get(False),
                          "secilen": "takvimli" if sx.use else "takvimsiz", "ayrinti": str(sx.order)})
            pd.DataFrame(rows).to_csv(a.out, mode="w" if first else "a", header=first, index=False)
            pd.DataFrame(secim).to_csv(sec_out, mode="w" if first else "a", header=first, index=False)
            first = False
            tf.keras.backend.clear_session(); gc.collect()
            print(f"{a.veri} | {name[:36]:36s} | dönem {k} | " + " ".join(f"{s['model']}:{s['secilen']}" for s in secim) + f" | {time.time() - t0:4.0f} sn", flush=True)


if __name__ == "__main__":
    main()
