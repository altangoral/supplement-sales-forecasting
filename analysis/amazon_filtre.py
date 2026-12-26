"""
Amazon Reviews 2023 (McAuley Lab, UCSD) -> haftalık takviye yorum serileri

Ne yapar:
  1) Health_and_Household ürün bilgilerini (meta) indirir, takviye ürünlerini seçer ve gruplar
     (protein, kreatin, amino asit, pre-workout, C vitamini, D vitamini, multivitamin, ...).
  2) Yorum dosyasını akış hâlinde okur (diske tamamını açmaz), haftalık sayıları toplar.
  3) Küçük CSV'ler üretir ve hepsini amazon_ozet.zip içine koyar.

Gereksinim: Python 3.9+ (ek paket gerekmez). İnternet bağlantısı.
Çalıştırma:   python amazon_filtre.py
Süre: bağlantıya göre 30-90 dk (indirme ~ birkaç GB, akış hâlinde işlenir).
2014 sürümü (snap.stanford.edu) de desteklenir:
   python amazon_filtre.py --meta meta_Health_and_Personal_Care.json.gz --reviews ratings_Health_and_Personal_Care.csv
İstersen önce dosyaları kendin indirip yolunu ver:
   python amazon_filtre.py --meta meta_Health_and_Household.jsonl.gz --reviews Health_and_Household.jsonl.gz
(.jsonl.gz ya da açılmış .jsonl dosyası olabilir; Hugging Face kopyası .jsonl'dir.)
"""
import argparse, ast, csv, datetime as dt, gzip, io, json, os, re, sys, time, urllib.request, zipfile
from collections import Counter, defaultdict

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
META_URL = f"{BASE}/meta_categories/meta_Health_and_Household.jsonl.gz"
REV_URL = f"{BASE}/review_categories/Health_and_Household.jsonl.gz"
TOP_N = 100          # haftalık seri çıkarılacak en çok değerlendirilen takviye ürün sayısı
START_YEAR = 2010    # bu yıldan önceki yorumları atla

# Amazon kategori ağacında takviyeler bu iki ana dalda: vitamin/mineral/takviye ve diyet & spor beslenmesi
SUPP_TOP = {"Vitamins, Minerals & Supplements", "Diet & Sports Nutrition"}
SUPP_EXCL = ("Nutrition Bars & Drinks", "Healthy Snacks")  # bar/atıştırmalık: takviye değil, gıda
GROUPS = [  # (grup, kategori yolu + başlıkta aranacak desen); ilk eşleşen kazanır
    ("Protein", r"\bprotein\b|whey|casein|\bisolate\b"),
    ("Kreatin", r"creatine"),
    ("Amino asit / BCAA", r"\bamino|bcaa|\beaa\b|glutamine|l-arginine|citrulline|beta[- ]alanine"),
    ("Pre-workout / enerji", r"pre[- ]?workout|nitric oxide|endurance|energy|caffeine|electrolyte"),
    ("Kilo yönetimi", r"weight loss|fat burn|appetite|garcinia|keto|meal replacement"),
    ("Kolajen", r"collagen"),
    ("Probiyotik", r"probiotic|prebiotic|acidophilus"),
    ("Omega-3 / balık yağı", r"omega|fish oil|krill|\bdha\b|\bepa\b"),
    ("Melatonin / uyku", r"melatonin|\bsleep\b"),
    ("C vitamini", r"vitamin c\b|ascorbic"),
    ("D vitamini", r"vitamin d\b|vitamin d3|\bd3\b"),
    ("B vitaminleri", r"vitamin b|\bb12\b|\bb6\b|biotin|b[- ]complex|folate|folic"),
    ("Multivitamin", r"multivitamin|multi-vitamin|multiple vitamin|blended vitamin|prenatal|gummy vitamin"),
    ("Mineraller", r"magnesium|\bzinc\b|\biron\b|calcium|potassium|selenium|mineral"),
    ("Bitkisel", r"herbal|ashwagandha|turmeric|curcumin|elderberry|echinacea|ginseng|ginkgo|mushroom|apple cider|berberine|saw palmetto|milk thistle"),
    ("Diğer takviye", r"."),
]


def open_stream(path_or_url):
    gz = path_or_url.endswith(".gz")
    if os.path.exists(path_or_url):
        return gzip.open(path_or_url, "rt", encoding="utf-8") if gz else open(path_or_url, encoding="utf-8")
    print(f"İndiriliyor (akış): {path_or_url}", flush=True)
    req = urllib.request.Request(path_or_url, headers={"User-Agent": "Mozilla/5.0"})
    resp = urllib.request.urlopen(req, timeout=120)
    return io.TextIOWrapper(gzip.GzipFile(fileobj=resp) if gz else resp, encoding="utf-8")


def parse(line):
    try:
        return json.loads(line)
    except json.JSONDecodeError:          # 2014 sürümü Python-dict biçiminde ("loose JSON")
        return ast.literal_eval(line)


def norm_meta(m):
    """2023 ve 2014 meta biçimlerini ortak alanlara çevir."""
    if "parent_asin" in m:
        return m["parent_asin"], m.get("categories") or [], m.get("title"), m.get("store"), m.get("price"), m.get("rating_number") or 0
    cats = [c for path in (m.get("categories") or []) for c in path]   # 2014: liste listesi
    return m.get("asin"), cats, m.get("title"), m.get("brand"), m.get("price"), 0


def iter_reviews(f, path):
    """(asin, zaman_ms, puan, dogrulanmis) üretir. 2014 ratings CSV: kullanıcı,ürün,puan,unix_saniye."""
    if path.endswith(".csv"):
        for line in f:
            u, a, r, t = line.rstrip("\n").split(",")
            yield a, int(t) * 1000, float(r), False
        return
    for line in f:
        r = parse(line)
        if "parent_asin" in r:
            yield r["parent_asin"], r["timestamp"], float(r.get("rating") or 0), bool(r.get("verified_purchase"))
        else:
            yield r.get("asin"), int(r["unixReviewTime"]) * 1000, float(r.get("overall") or 0), False


def week_of(ms):
    d = dt.datetime.utcfromtimestamp(ms / 1000).date()
    return d - dt.timedelta(days=d.weekday())  # pazartesi


GENERIC = re.compile(r"health & household|vitamins, minerals & supplements|diet & sports nutrition|sports nutrition|"
                     r"vitamins & dietary supplements|supplements", re.I)


def assign_group(cats, title):
    # genel üst kategori adlarını (ör. "Vitamins, Minerals & Supplements") çıkar; yoksa her şey "Mineraller"e düşer
    text = " ".join(GENERIC.sub(" ", c) for c in cats) + " " + (title or "")
    for g, pat in GROUPS:
        if re.search(pat, text, re.I):
            return g
    return "Diğer takviye"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=META_URL)
    ap.add_argument("--reviews", default=REV_URL)
    ap.add_argument("--out", default="amazon_ozet")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- 1. Meta: takviye ürünlerini seç
    t0 = time.time(); items = {}; paths = Counter(); n = 0
    with open_stream(a.meta) as f:
        for line in f:
            n += 1
            asin, cats, title, brand, price, nrat = norm_meta(parse(line))
            path = " > ".join(cats)
            paths[path] += 1
            if len(cats) < 2 or cats[1] not in SUPP_TOP or any(x in path for x in SUPP_EXCL):
                continue
            items[asin] = {
                "grup": assign_group(cats, title),
                "baslik": (title or "")[:200],
                "kategori_yolu": path,
                "marka": brand or "",
                "fiyat": price if price not in (None, "None") else "",
                "toplam_degerlendirme": nrat,
            }
            if n % 200000 == 0:
                print(f"  meta {n:,} satır, takviye {len(items):,}", flush=True)
    print(f"Meta bitti: {n:,} ürün, {len(items):,} takviye ({time.time()-t0:.0f} sn)", flush=True)
    top = set(sorted(items, key=lambda k: -int(items[k]["toplam_degerlendirme"] or 0))[:TOP_N])
    if not any(int(v["toplam_degerlendirme"] or 0) for v in items.values()):
        top = None                           # 2014: ürün başına toplam yok -> yorumlardan sayılacak

    # ---- 2. Yorumlar: haftalık topla
    g_cnt, g_ver, g_rat = Counter(), Counter(), Counter()
    p_cnt, all_cnt = Counter(), Counter()
    n = kept = 0; t0 = time.time()
    with open_stream(a.reviews) as f:
        for asin, ms, rating, verified in iter_reviews(f, a.reviews):
            n += 1
            w = week_of(ms)
            if w.year < START_YEAR:
                continue
            all_cnt[w] += 1                      # kategorideki tüm yorumlar (platform büyümesi için)
            it = items.get(asin)
            if it is None:
                continue
            kept += 1
            key = (w, it["grup"])
            g_cnt[key] += 1
            g_rat[key] += rating
            if verified:
                g_ver[key] += 1
            if top is None or asin in top:
                p_cnt[(w, asin)] += 1
            if n % 1000000 == 0:
                print(f"  yorum {n:,} satır, takviye {kept:,} ({time.time()-t0:.0f} sn)", flush=True)
    print(f"Yorumlar bitti: {n:,} satır, {kept:,} takviye yorumu", flush=True)

    if top is None:                          # 2014: en çok yorum alan 100 ürünü tut
        tot = Counter()
        for (w, p), c in p_cnt.items():
            tot[p] += c
        top = {p for p, _ in tot.most_common(TOP_N)}
        p_cnt = Counter({k: v for k, v in p_cnt.items() if k[1] in top})

    # ---- 3. Çıktılar
    def write(name, header, rows):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh); wr.writerow(header); wr.writerows(rows)

    write("haftalik_gruplar.csv", ["hafta", "grup", "yorum", "dogrulanmis_alim", "ort_puan"],
          [(w, g, c, g_ver[(w, g)], round(g_rat[(w, g)] / c, 3)) for (w, g), c in sorted(g_cnt.items())])
    write("haftalik_urunler.csv", ["hafta", "parent_asin", "yorum"],
          [(w, p, c) for (w, p), c in sorted(p_cnt.items())])
    write("haftalik_kategori_toplam.csv", ["hafta", "tum_health_household_yorum"], sorted(all_cnt.items()))
    write("urunler.csv", ["parent_asin", "grup", "baslik", "marka", "fiyat", "toplam_degerlendirme", "top100", "kategori_yolu"],
          [(k, v["grup"], v["baslik"], v["marka"], v["fiyat"], v["toplam_degerlendirme"], int(k in top), v["kategori_yolu"])
           for k, v in items.items()])
    write("kategori_yollari.csv", ["kategori_yolu", "urun_sayisi"], paths.most_common())

    zp = "amazon_ozet.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in os.listdir(a.out):
            z.write(os.path.join(a.out, fn), fn)
    print(f"\nTamam. Bu dosyayı gönder: {os.path.abspath(zp)} ({os.path.getsize(zp)/1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
