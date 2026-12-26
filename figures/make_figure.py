"""WAPE of the total series, drawn from analysis/sonuc2/ozet_metrik.csv."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd

root = Path(__file__).resolve().parents[1]
d = pd.read_csv(root / "analysis/sonuc2/ozet_metrik.csv"); d = d[d.seri == "Toplam takviye"]
models = {"Naive": "Naive", "Holt (ETS)": "Holt", "SARIMAX": "SARIMAX", "MLP (YSA)": "MLP", "LSTM": "LSTM"}
fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharex="row")
for r, (v, name) in enumerate([("irpd", "Pharmacy sales (IRPD)"), ("amazon", "Amazon review counts")]):
    for ax, h in zip(axes[r], (1, 4)):
        q = d[(d.veri == v) & (d.h == h)].set_index("model").WAPE.reindex(list(models)); q.index = list(models.values())
        b = ax.barh(q.index, q, color=["#9a9a9a", "#2a6fbb", "#2a6fbb", "#d9822b", "#d9822b"], height=.65)
        ax.bar_label(b, fmt="%.1f", padding=3, fontsize=9); ax.invert_yaxis(); ax.margins(x=.14)
        ax.set_title(f"{name}, {h} week{'s' if h > 1 else ''} ahead", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False); ax.set_xlabel("WAPE (%), lower is better", fontsize=8)
fig.tight_layout(); fig.savefig(root / "figures/wape.png", dpi=160)
