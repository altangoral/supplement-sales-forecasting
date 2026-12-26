"""
Gıda takviyesi satış tahmini: IRPD (Endonezya eczane verisi, 2023–2025)

Bu dosya: (1) ürün adından takviye sınıflaması (7 grup), (2) haftalık ciro serileri,
(3) modeller: Naive, Holt (ETS), SARIMAX, MLP (YSA), LSTM.

Asıl değerlendirme PROTOCOL.tr.md'ye göre deney.py (çok dönemli test)
ve degerlendir.py (metrikler, testler) ile yapılır.

Bu dosya doğrudan çalıştırılırsa ilk turdaki tek dönemlik (son 26 hafta) hızlı değerlendirmeyi yapar:
    python pipeline.py --raw "raw_dataset/sales_raw.csv" --out sonuc
"""
import argparse, os, re, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RNG_SEEDS = [0, 1, 2, 3, 4]
TEST_WEEKS, VAL_WEEKS, HORIZON, LAGS = 26, 20, 4, 8
LAST_FULL_WEEK = "2025-12-22"   # 29-31 Aralık 2025 yalnızca 3 gün: eksik hafta seriye alınmaz

# ---------------------------------------------------------------- 1. Sınıflama
DRUG_EXCL = (r"DOLO NEUROBION|VITAQUIN|VITACID|ROSUVASTATIN|CALCITRIOL|VITROLENTA|STREPSILS|GELAS AIR|"
             r"LAMBUNG VIT|ERPHAVITALGIN|IMBOOST.*COUGH|COUGH|OB HERBAL|OBH|HERBAKOF|KOMIX|VICK|SILADEX|"
             r"KONIDIN|PROSPAN|LASERIN|ENKASARI|HERBABLEND|ENTROSTOP|MINYAK HERBA|GREEN OIL|LANG GPU|"
             r"HERBALUNG|AROMATERAP|PERMEN HERBAL|MIXAGRIP|MUPIROCIN|SPIRONOLACTONE|PROMAG|MADURASA|"
             r"HEROCYN|CREAM|SALEP|\bCR\b|SGM|SWEETENER|TROPICANA|SULTANA|MINYAK ZAITUN")
VIT = (r"\bVIT|VITAMIN|VITA|IMBOOST|STIMUNO|SANGOBION|ENERVON|BECOM|NEUROBION|CALCI|KALSIUM|CALCIUM|ZINC|"
       r"ZEGAVIT|REDOXON|HEMAVITON|SAKATONIK|SCOTT|MULTIVIT|NATUR E|BLACKMORES|COLLAGEN|COLLABITES|LACTO B|"
       r"PROBIO|FERRO|FOLAVIT|FOLIC|CDR|XONCE|OSTEO|GLUCOSAMIN|FISH OIL|OMEGA|MINYAK IKAN|CURCUMA|CURVIT|"
       r"PROMAVIT|LISOVIT|ELEVIT|EYEVIT|YOUVIT|ALVITA|VITAZEN|VITACIMIN|VITAL TT|VITROMEGA|ENERVIT|IPI |"
       r"TONIKUM|BOOST D|FORTIBOOST|MELATONIN|H-BOOSTER|ASI BOOST|PHARMATON")
MILK = r"ANLENE|ENTRASOL|DIABETASOL|PRENAGEN|LACTAMOM|ANMUM|LACTAMIL|ENSURE|GOLDSURE|PEPTISOL|SGM BUNDA|SKYGOAT|ETAWA"
HERB = (r"TOLAK ANGIN|TOLAK LINU|ANTANGIN|MADU|HABBATUS|HABASY|HABBASY|HABBA |PROPOLIS|SPIRULINA|JAMU|TEMULAWAK|"
        r"KUNYIT|JAHE MERAH|SARI KURMA|KURMA|ZAITUN|VCO|MENGKUDU|GARLIC|GAMAT|GOLD G\b|TEH JATI|TEH DAUN|"
        r"INSULIN TEH|TILUNG|GURAH|HERBA|VEGETA HERBAL")
VIT_SUB = [  # sıra önemli: ilk eşleşen grup kazanır, kalan vitaminler multivitamine düşer
    ("Demir / folat", r"SANGOBION|FOLAVIT|FOLIC|ELEVIT|PREGNA|FERRO|ZAT BESI|ASI BOOST"),
    ("B vitaminleri", r"NEUROBION|B COMPLE|B1\b|B12|B6\b|BECOM|VIT B|VITAMIN B"),
    ("Kalsiyum / eklem / D", r"CALCI|KALSIUM|CDR|GLUCOSAMIN|OSTEO|D3|SOLVITA|BOOST D"),
    ("C vitamini / bağışıklık", r"VIT C|VITAMIN C|REDOXON|IMBOOST|STIMUNO|ENERVON|VITACIMIN|XONCE|VITALONG|"
                                r"ZINC|BIO C|EVER E|VITGO VITAMIN C|FORTIBOOST IMMUNO|H-BOOSTER"),
    ("Multivitamin / tonik", r"."),  # E vitamini / kolajen dahil (ayrı grup için çok küçük)
]


def classify(df):
    n = df.DrugName.str.upper()
    has = lambda p: n.str.contains(p, regex=True, na=False)
    excl = has(DRUG_EXCL)
    grp = pd.Series(None, index=df.index, dtype=object)
    grp[has(MILK) & (~excl | has("SGM BUNDA")) & ~has("SWEETENER")] = "Beslenme sütleri (yetişkin / hamile)"
    vit = has(VIT) & ~excl & grp.isna()
    for name, pat in VIT_SUB:
        grp[vit & grp.isna() & has(pat)] = name
    herb = (has(HERB) | (df.Category == "Herbal")) & ~excl & grp.isna()
    grp[herb] = "Herbal / jamu / bal"
    return grp


# ---------------------------------------------------------------- 2. Seriler
RAMADAN = [("2023-03-23", "2023-04-21"), ("2024-03-11", "2024-04-09"), ("2025-03-01", "2025-03-30")]
EID = ["2023-04-22", "2024-04-10", "2025-03-31"]  # Ramazan Bayramı 1. gün


def build_series(raw_path):
    df = pd.read_csv(raw_path, low_memory=False,
                     usecols=["DateTime", "Category", "DrugCode", "DrugName", "TotalPrice"])
    df["ts"] = pd.to_datetime(df.DateTime, format="%d %b %Y %H:%M:%S")
    df["grup"] = classify(df)
    s = df[df.grup.notna()].copy()
    s["hafta"] = s.ts.dt.to_period("W-SUN").dt.start_time
    weeks = pd.date_range("2023-01-02", LAST_FULL_WEEK, freq="W-MON")
    G = s.pivot_table(index="hafta", columns="grup", values="TotalPrice", aggfunc="sum").reindex(weeks).fillna(0) / 1e6
    series = {"Toplam takviye": G.sum(axis=1)}
    for c in G.columns:
        series[c] = G[c]
    top = s.groupby(["DrugCode", "DrugName"]).TotalPrice.sum().sort_values(ascending=False).head(5)
    for (code, name), _ in top.items():
        x = s[s.DrugCode == code].groupby("hafta").TotalPrice.sum().reindex(weeks).fillna(0) / 1e6
        series["Ürün: " + name.strip()] = x
    level = {k: ("1-Toplam" if k == "Toplam takviye" else "3-Ürün" if k.startswith("Ürün:") else "2-Grup") for k in series}
    return weeks, series, level, s


def exog(weeks):
    days = pd.DataFrame({"d": pd.date_range(weeks[0], weeks[-1] + pd.Timedelta(days=6))})
    days["ram"] = False
    for a, b in RAMADAN:
        days.loc[(days.d >= a) & (days.d <= b), "ram"] = True
    days["w"] = days.d.dt.to_period("W-SUN").dt.start_time
    X = pd.DataFrame(index=weeks)
    X["ramazan"] = days.groupby("w").ram.mean().reindex(weeks).values  # haftanın Ramazan'a düşen oranı
    ew = [pd.Timestamp(e).to_period("W-SUN").start_time for e in EID]
    X["bayram"] = [1.0 if w in ew else 0.0 for w in weeks]
    t = np.arange(len(weeks)) / 52.1775
    for k in (1, 2):
        X[f"sin{k}"], X[f"cos{k}"] = np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)
    return X


# ---------------------------------------------------------------- 3. Modeller
# Her model: fit(y_train, X_train) ve predict(y_hist, X_all, origin, h) -> h adımlık tahmin.
# Parametreler yalnızca eğitim döneminde (ilk 131 hafta) öğrenilir; test boyunca sabit kalır,
# her başlangıç noktasında yalnızca o güne kadar gerçekleşen değerler kullanılır.

class Naive:
    name = "Naive"
    def fit(self, y, X): return self
    def predict(self, y, X, o, h): return np.repeat(y[o], h)

class ETS:
    name = "Holt (ETS)"
    def fit(self, y, X):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        self.res = ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated").fit()
        self.p = {k: self.res.params[k] for k in ("smoothing_level", "smoothing_trend", "damping_trend")}
        return self
    def predict(self, y, X, o, h):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        m = ExponentialSmoothing(y[:o + 1], trend="add", damped_trend=True, initialization_method="known",
                                 initial_level=self.res.params["initial_level"],
                                 initial_trend=self.res.params["initial_trend"])
        return m.fit(**self.p, optimized=False).forecast(h)

class SARIMAX:
    name = "SARIMAX"
    def fit(self, y, X):
        from statsmodels.tsa.statespace.sarimax import SARIMAX as S
        best = None
        for d in (0, 1):
            for p in (0, 1, 2):
                for q in (0, 1, 2):
                    try:
                        r = S(y, exog=X, order=(p, d, q), trend="c" if d == 0 else "n").fit(disp=False)
                        if best is None or r.aic < best[0]:
                            best = (r.aic, (p, d, q), r)
                    except Exception:
                        pass
        self.order, self.res = best[1], best[2]
        return self
    def predict(self, y, X, o, h):
        r = self.res.apply(endog=y[:o + 1], exog=X[:o + 1])
        return np.asarray(r.forecast(h, exog=X[o + 1:o + 1 + h]))


def lag_matrix(y, X, idx):
    """t anındaki bilgiyle y[t+1]'i tahmin etmek için girdi: son 8 hafta + t+1'in takvim özellikleri."""
    return np.array([np.r_[y[t - LAGS + 1:t + 1][::-1], X[t + 1]] for t in idx])


class MLP:
    name = "MLP (YSA)"
    grid = [((8,), 1e-3), ((16,), 1e-3), ((16,), 1e-2), ((32, 16), 1e-2)]
    def _make(self, hid, a, seed):
        from sklearn.neural_network import MLPRegressor
        return MLPRegressor(hidden_layer_sizes=hid, alpha=a, max_iter=3000, learning_rate_init=0.005,
                            early_stopping=False, random_state=seed)
    def fit(self, y, X):
        n = len(y); idx = np.arange(LAGS - 1, n - 1)
        tr, va = idx[idx < n - VAL_WEEKS - 1], idx[idx >= n - VAL_WEEKS - 1]
        best = None
        for hid, a in self.grid:
            m = self._make(hid, a, 0).fit(lag_matrix(y, X, tr), y[tr + 1])
            err = np.mean(np.abs(m.predict(lag_matrix(y, X, va)) - y[va + 1]))
            if best is None or err < best[0]:
                best = (err, hid, a)
        self.cfg = best[1:]
        self.models = [self._make(*self.cfg, s).fit(lag_matrix(y, X, idx), y[idx + 1]) for s in RNG_SEEDS]
        return self
    def predict(self, y, X, o, h):
        hist = list(y[:o + 1]); out = []
        for i in range(h):
            arr = np.array(hist)
            f = np.r_[arr[-LAGS:][::-1], X[o + 1 + i]][None, :]
            p = float(np.mean([m.predict(f)[0] for m in self.models]))
            out.append(p); hist.append(p)
        return np.array(out)


class LSTM:
    name = "LSTM"
    def _xy(self, y, X, idx):
        seq = np.array([np.c_[y[t - LAGS + 1:t + 1], X[t - LAGS + 2:t + 2]] for t in idx], dtype="float32")
        return seq, y[idx + 1].astype("float32")
    def _net(self, nfeat, seed):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        m = tf.keras.Sequential([tf.keras.Input((LAGS, nfeat)), tf.keras.layers.LSTM(16), tf.keras.layers.Dense(1)])
        m.compile(optimizer=tf.keras.optimizers.Adam(0.005), loss="mse")
        return m
    def fit(self, y, X):
        import tensorflow as tf
        n = len(y); idx = np.arange(LAGS - 1, n - 1)
        tr, va = idx[idx < n - VAL_WEEKS - 1], idx[idx >= n - VAL_WEEKS - 1]
        Xtr, ytr = self._xy(y, X, tr); Xva, yva = self._xy(y, X, va)
        self.models = []
        for s in RNG_SEEDS[:3]:
            m = self._net(Xtr.shape[2], s)
            m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=400, batch_size=16, verbose=0,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
            self.models.append(m)
        return self
    def predict(self, y, X, o, h):
        hist = list(y[:o + 1]); out = []
        for i in range(h):
            arr = np.array(hist); t = o + i
            seq = np.c_[arr[-LAGS:], X[t - LAGS + 2:t + 2]][None].astype("float32")
            p = float(np.mean([m(seq, training=False).numpy()[0, 0] for m in self.models]))
            out.append(p); hist.append(p)
        return np.array(out)


MODELS = [Naive, ETS, SARIMAX, MLP, LSTM]


# ---------------------------------------------------------------- 4. Değerlendirme
def run(raw, out):
    os.makedirs(out, exist_ok=True)
    weeks, series, level, lines = build_series(raw)
    Xdf = exog(weeks); n = len(weeks); n_tr = n - TEST_WEEKS
    Xs = Xdf.values.copy()
    rows, info = [], []
    for name, ser in series.items():
        y_raw = ser.values.astype(float)
        scale = y_raw[:n_tr].mean()                  # seriyi eğitim ortalamasına bölerek ölçekle
        y = y_raw / scale
        for M in MODELS:
            m = M().fit(y[:n_tr], Xs[:n_tr])
            extra = getattr(m, "order", None) or getattr(m, "cfg", None)
            info.append({"seri": name, "model": m.name, "secim": str(extra) if extra else ""})
            for o in range(n_tr - 1, n - 1):         # başlangıç noktası: o haftanın sonu
                h = min(HORIZON, n - 1 - o)
                f = m.predict(y, Xs, o, h) * scale
                for i in range(h):
                    rows.append({"seri": name, "seviye": level[name], "model": m.name, "h": i + 1,
                                 "origin": weeks[o].date(), "hedef_hafta": weeks[o + 1 + i].date(),
                                 "gercek": y_raw[o + 1 + i], "tahmin": max(f[i], 0.0)})
            print(f"{name:45s} {m.name:20s} tamam", flush=True)
    F = pd.DataFrame(rows)
    # bottom-up: 7 grubun tahminlerinin toplamı -> toplam seri
    grp = F[F.seviye == "2-Grup"].groupby(["model", "h", "origin", "hedef_hafta"])[["gercek", "tahmin"]].sum().reset_index()
    grp["seri"], grp["seviye"] = "Toplam takviye (gruplardan toplama)", "1-Toplam"
    F = pd.concat([F, grp], ignore_index=True)
    F.to_csv(f"{out}/tahminler.csv", index=False)

    def scale_of(name):
        base = "Toplam takviye" if name.startswith("Toplam takviye") else name
        return np.mean(np.abs(np.diff(series[base].values[:n_tr])))
    def metr(g):
        e = g.tahmin - g.gercek; nz = g.gercek > 0
        return pd.Series({"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                          "MAPE": 100 * (e[nz].abs() / g.gercek[nz]).mean(),
                          "MASE": e.abs().mean() / scale_of(g.name[0])})
    R = F.groupby(["seri", "model", "h"]).apply(metr).reset_index()
    R["seviye"] = R.seri.map(lambda s: "1-Toplam" if s.startswith("Toplam") else level.get(s, ""))
    R.to_csv(f"{out}/metrikler.csv", index=False)
    pd.DataFrame(info).to_csv(f"{out}/model_secimleri.csv", index=False)
    return R, F


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="sonuc")
    a = ap.parse_args()
    R, _ = run(a.raw, a.out)
    pd.set_option("display.width", 200)
    print(R[R.h == 1].pivot_table(index="seri", columns="model", values="MASE").round(2))
