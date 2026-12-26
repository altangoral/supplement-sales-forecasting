"""
Ek analizler (protokol dışı, açıklama ve duyarlılık amaçlı): parametre seçimlerinin gerekçesi.
Bu dosyanın çıktıları model seçimi için KULLANILMADI; asıl sonuçlar PROTOCOL.tr.md'deki ayarlarla üretildi.

  python ek_analiz.py egri        --raw raw_dataset/sales_raw.csv --out ek      # eğitim/doğrulama eğrileri, hata ayrışması
  python ek_analiz.py sarimax     --raw raw_dataset/sales_raw.csv --out ek      # seçilen SARIMAX dereceleri
  python ek_analiz.py duyarlilik  --raw ... --out ek --model MLP  --pencere 12  # girdi penceresi / hücre / takvim / öğrenme oranı duyarlılığı
"""
import argparse, gc, os, time, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import pipeline as P
from deney import folds_of

warnings.filterwarnings("ignore")


def tf_setup():
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    return tf


def load(raw, takvim=True):
    weeks, series, level, _ = P.build_series(raw)
    X = P.exog(weeks).values if takvim else np.zeros((len(weeks), 0))
    series = {k: v for k, v in series.items() if level[k] != "3-Ürün"}
    return weeks, series, level, X


# ----------------------------------------------------------------- eğitim eğrileri
def egri(raw, out, seriler=("Toplam takviye", "C vitamini / bağışıklık")):
    tf = tf_setup()
    weeks, series, level, X = load(raw)
    n = len(weeks); n_tr, n_te = folds_of(n, "irpd")[-1]                 # son dönem: eğitim 143 hafta, test 13 hafta
    hist, gap, grid, mlp_curve = [], [], [], []
    for name in seriler:
        y_raw = series[name].values.astype(float); scale = y_raw[:n_tr].mean(); y = y_raw / scale
        ytr_, Xtr_ = y[:n_tr], X[:n_tr]
        idx = np.arange(P.LAGS - 1, n_tr - 1)
        tr, va = idx[idx < n_tr - P.VAL_WEEKS - 1], idx[idx >= n_tr - P.VAL_WEEKS - 1]
        te = np.arange(n_tr - 1, n - 1)                                   # 1 hafta ileri test satırları
        # ---- LSTM: protokoldeki eğitim (erken durdurma) + karşılaştırma için erken durdurmasız tek koşu
        L = P.LSTM(); A_tr, b_tr = L._xy(ytr_, Xtr_, tr); A_va, b_va = L._xy(ytr_, Xtr_, va); A_te, b_te = L._xy(y, X, te)
        nets = []
        for seed in P.RNG_SEEDS[:3]:
            net = L._net(A_tr.shape[2], seed)
            h = net.fit(A_tr, b_tr, validation_data=(A_va, b_va), epochs=400, batch_size=16, verbose=0,
                        callbacks=[tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
            best = int(np.argmin(h.history["val_loss"])) + 1
            for e, (a, b) in enumerate(zip(h.history["loss"], h.history["val_loss"])):
                hist.append({"seri": name, "kosu": f"tohum {seed}", "epoch": e + 1, "egitim_mse": a, "dogrulama_mse": b, "en_iyi_epoch": best})
            nets.append(net)
        net = L._net(A_tr.shape[2], 0)
        h = net.fit(A_tr, b_tr, validation_data=(A_va, b_va), epochs=400, batch_size=16, verbose=0)
        for e, (a, b) in enumerate(zip(h.history["loss"], h.history["val_loss"])):
            hist.append({"seri": name, "kosu": "erken durdurmasız", "epoch": e + 1, "egitim_mse": a, "dogrulama_mse": b, "en_iyi_epoch": int(np.argmin(h.history["val_loss"])) + 1})
        pred = lambda A_: np.mean([m(A_, training=False).numpy()[:, 0] for m in nets], axis=0)
        for part, A_, b_ in (("Eğitim", A_tr, b_tr), ("Doğrulama", A_va, b_va), ("Test", A_te, b_te)):
            gap.append({"seri": name, "model": "LSTM", "bolum": part, "MAE_yuzde": 100 * np.mean(np.abs(pred(A_) - b_)), "n": len(b_)})
        n_par = int(sum(np.prod(w.shape) for w in nets[0].trainable_weights))
        # ---- MLP: yapı seçimi (doğrulama hatası) ve eğitim eğrisi
        M = P.MLP(); F_tr, F_va, F_te = P.lag_matrix(ytr_, Xtr_, tr), P.lag_matrix(ytr_, Xtr_, va), P.lag_matrix(y, X, te)
        best = None
        for hid, alpha in M.grid:
            m = M._make(hid, alpha, 0).fit(F_tr, ytr_[tr + 1])
            e_tr, e_va = np.mean(np.abs(m.predict(F_tr) - ytr_[tr + 1])), np.mean(np.abs(m.predict(F_va) - ytr_[va + 1]))
            npar = int(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_))
            grid.append({"seri": name, "yapi": str(hid), "alpha": alpha, "egitim_MAE_yuzde": 100 * e_tr, "dogrulama_MAE_yuzde": 100 * e_va,
                         "iterasyon": m.n_iter_, "parametre": npar})
            if best is None or e_va < best[0]:
                best = (e_va, hid, alpha, e_tr)
        gap.append({"seri": name, "model": "MLP", "bolum": "Eğitim", "MAE_yuzde": 100 * best[3], "n": len(tr)})
        gap.append({"seri": name, "model": "MLP", "bolum": "Doğrulama", "MAE_yuzde": 100 * best[0], "n": len(va)})
        finals = [M._make(best[1], best[2], s).fit(P.lag_matrix(ytr_, Xtr_, idx), ytr_[idx + 1]) for s in P.RNG_SEEDS]
        p_te = np.mean([m.predict(F_te) for m in finals], axis=0)
        gap.append({"seri": name, "model": "MLP", "bolum": "Test", "MAE_yuzde": 100 * np.mean(np.abs(p_te - y[te + 1])), "n": len(te)})
        # eğitim/doğrulama eğrisi: seçilen yapı, epoch epoch (partial_fit)
        m = M._make(best[1], best[2], 0)
        for ep in range(1, 601):
            m.partial_fit(F_tr, ytr_[tr + 1])
            if ep <= 20 or ep % 5 == 0:
                mlp_curve.append({"seri": name, "epoch": ep, "egitim_mse": float(np.mean((m.predict(F_tr) - ytr_[tr + 1]) ** 2)),
                                  "dogrulama_mse": float(np.mean((m.predict(F_va) - ytr_[va + 1]) ** 2))})
        # kıyas: aynı satırlarda Holt ve naive
        ets = P.ETS().fit(ytr_, None)
        holt = lambda rows: np.mean([abs(ets.predict(y, None, t, 1)[0] - y[t + 1]) for t in rows])
        for part, rows in (("Eğitim", tr), ("Doğrulama", va), ("Test", te)):
            gap.append({"seri": name, "model": "Holt", "bolum": part, "MAE_yuzde": 100 * holt(rows), "n": len(rows)})
            gap.append({"seri": name, "model": "Naive", "bolum": part, "MAE_yuzde": 100 * np.mean(np.abs(y[rows] - y[rows + 1])), "n": len(rows)})
        print(f"{name}: LSTM parametre {n_par}, eğitim satırı {len(tr)}, doğrulama {len(va)}, test {len(te)}; MLP seçilen {best[1]}", flush=True)
        pd.DataFrame([{"seri": name, "lstm_parametre": n_par, "egitim_satiri": len(tr), "dogrulama_satiri": len(va), "test_satiri": len(te),
                       "girdi_mlp": F_tr.shape[1], "lstm_adim": A_tr.shape[1], "lstm_ozellik": A_tr.shape[2], "mlp_secilen": str(best[1])}]
                     ).to_csv(f"{out}/boyutlar.csv", mode="a", header=not os.path.exists(f"{out}/boyutlar.csv"), index=False)
        tf.keras.backend.clear_session(); gc.collect()
    pd.DataFrame(hist).to_csv(f"{out}/lstm_egri.csv", index=False)
    pd.DataFrame(mlp_curve).to_csv(f"{out}/mlp_egri.csv", index=False)
    pd.DataFrame(grid).to_csv(f"{out}/mlp_yapi.csv", index=False)
    pd.DataFrame(gap).to_csv(f"{out}/hata_bolum.csv", index=False)


# ----------------------------------------------------------------- SARIMAX dereceleri
def sarimax(raw, out):
    weeks, series, level, X = load(raw)
    rows = []
    for name, ser in series.items():
        y_raw = ser.values.astype(float)
        for k, (n_tr, n_te) in enumerate(folds_of(len(weeks), "irpd")):
            y = y_raw[:n_tr] / y_raw[:n_tr].mean()
            m = P.SARIMAX().fit(y, X[:n_tr])
            par = dict(zip(m.res.param_names, m.res.params)); pv = dict(zip(m.res.param_names, m.res.pvalues))
            rows.append({"seri": name, "donem": k, "p": m.order[0], "d": m.order[1], "q": m.order[2], "aic": m.res.aic,
                         "ramazan": par.get("x1"), "ramazan_p": pv.get("x1"), "bayram": par.get("x2"), "bayram_p": pv.get("x2")})
            print(name, k, m.order, flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/sarimax_derece.csv", index=False)


# ----------------------------------------------------------------- duyarlılık
def duyarlilik(raw, out, model, pencere, hucre, takvim, etiket, lr=0.005, seriler=None):
    tf = tf_setup()
    P.LAGS = pencere                                                      # girdi penceresi (hafta)
    weeks, series, level, X = load(raw, takvim)
    if seriler:
        series = {k: v for k, v in series.items() if k in seriler}

    class LSTMx(P.LSTM):
        def _net(self, nfeat, seed):
            tf.keras.utils.set_random_seed(seed)
            m = tf.keras.Sequential([tf.keras.Input((P.LAGS, nfeat)), tf.keras.layers.LSTM(hucre), tf.keras.layers.Dense(1)])
            m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
            return m
    Model = P.MLP if model == "MLP" else LSTMx
    n = len(weeks); rows = []
    for name, ser in series.items():
        y_raw = ser.values.astype(float)
        for k, (n_tr, n_te) in enumerate(folds_of(n, "irpd")):
            t0 = time.time(); scale = y_raw[:n_tr].mean(); y = y_raw / scale
            olcek = np.mean(np.abs(np.diff(y_raw[:n_tr])))
            mdl = Model().fit(y[:n_tr], X[:n_tr])
            for o in range(n_tr - 1, n_tr - 1 + n_te):
                h = min(P.HORIZON, n - 1 - o)
                if h <= 0:
                    continue
                f = mdl.predict(y, X, o, h) * scale
                for j in range(h):
                    rows.append({"varyant": etiket, "model": model, "pencere": pencere, "hucre": hucre if model == "LSTM" else "", "takvim": int(takvim),
                                 "seri": name, "seviye": level[name], "donem": k, "h": j + 1, "hedef_hafta": weeks[o + 1 + j].date(),
                                 "gercek": y_raw[o + 1 + j], "tahmin": max(float(f[j]), 0.0), "olcek": olcek,
                                 "secilen_yapi": str(getattr(mdl, "cfg", ""))})
            tf.keras.backend.clear_session(); gc.collect()
            print(f"{etiket} | {name[:30]:30s} | dönem {k} | {time.time() - t0:4.0f} sn", flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/duyarlilik_{etiket.replace(' ', '_').replace(',', '')}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("is_", choices=["egri", "sarimax", "duyarlilik"])
    ap.add_argument("--raw", default="raw_dataset/sales_raw.csv")
    ap.add_argument("--out", default="ek")
    ap.add_argument("--model", choices=["MLP", "LSTM"], default="MLP")
    ap.add_argument("--pencere", type=int, default=8)
    ap.add_argument("--hucre", type=int, default=16)
    ap.add_argument("--takvimsiz", action="store_true")
    ap.add_argument("--etiket", default="")
    ap.add_argument("--seriler", default="")                              # "|" ile ayrılmış seri adları (boş: hepsi)
    ap.add_argument("--lr", type=float, default=0.005)                    # yalnız LSTM (öğrenme oranı duyarlılığı)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.is_ == "egri":
        egri(a.raw, a.out)
    elif a.is_ == "sarimax":
        sarimax(a.raw, a.out)
    else:
        duyarlilik(a.raw, a.out, a.model, a.pencere, a.hucre, not a.takvimsiz, a.etiket or f"{a.model} pencere {a.pencere}", a.lr,
                   [x for x in a.seriler.split("|") if x] or None)
