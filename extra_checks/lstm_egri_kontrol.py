"""
LSTM eğitim eğrisi ek koşuları (22 Aralık 2026). Protokol dışıdır; model seçiminde ve ana sonuçlarda kullanılmadı.

  python lstm_egri_kontrol.py egri                                   # Amazon, son dönem: eğitim eğrisi (tohum 0, erken durdurmasız)
  python lstm_egri_kontrol.py tohum --veri amazon                    # erken durdurmasız, farklı başlangıçlar
  python lstm_egri_kontrol.py tohum --veri irpd --raw <sales_raw.csv>
"""
import argparse, os, sys
KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"); sys.path.insert(0, KOK)
import numpy as np, pandas as pd
import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("is_", choices=["egri", "tohum"]); ap.add_argument("--veri", choices=["amazon", "irpd"], default="amazon")
ap.add_argument("--raw"); ap.add_argument("--tohum", type=int, default=5); ap.add_argument("--epoch", type=int, default=400)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuc"))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

if a.veri == "irpd":
    w, S, _, _ = P.build_series(a.raw); X = P.exog(w).values; n = len(w) - 13      # son dönemin eğitim + doğrulaması: 143 hafta
else:
    from amazon_analiz import build, amazon_exog
    w, S, _ = build(os.path.join(KOK, "amazon_ozet")); X = amazon_exog(w).values; n = len(w) - 26      # 298 hafta
y = S["Toplam takviye"].values.astype(float)[:n]; y = y / y.mean(); X = X[:n]
i = np.arange(P.LAGS - 1, n - 1); tr, va = i[i < n - P.VAL_WEEKS - 1], i[i >= n - P.VAL_WEEKS - 1]
L = P.LSTM(); A, b = L._xy(y, X, tr); C, d = L._xy(y, X, va)
print(a.veri, "hafta", n, "eğitim satırı", len(tr), "doğrulama", len(va))
ozet, egri = [], []
for q in range(1 if a.is_ == "egri" else a.tohum):
    h = L._net(A.shape[2], q).fit(A, b, validation_data=(C, d), epochs=a.epoch, batch_size=16, verbose=0).history
    v = np.array(h["val_loss"])
    ozet.append({"seri": a.veri, "tohum": q, "en_iyi": int(v.argmin()) + 1, "min": v.min(), "son20": np.median(v[-20:]), "egitim_son": h["loss"][-1]})
    egri += [{"tohum": q, "epoch": e + 1, "egitim_mse": u, "dogrulama_mse": t} for e, (u, t) in enumerate(zip(h["loss"], v))]
print(pd.DataFrame(ozet).round(4).to_string(index=False))
if a.is_ == "egri":
    pd.DataFrame(egri).to_csv(f"{a.out}/{a.veri}_egri.csv", index=False)
else:
    pd.DataFrame(ozet).to_csv(f"{a.out}/{a.veri}_tohum.csv", index=False)
