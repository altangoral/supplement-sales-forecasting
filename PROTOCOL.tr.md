# Değerlendirme protokolü

Sabitlenme: 19 Aralık 2026, yeniden çalıştırmadan önce. Bu dosyadaki seçimler sonuçlar görüldükten sonra değiştirilmez.
İlk tur (tek test dönemi, 26 hafta) keşif amaçlıydı; raporda asıl sonuç olarak bu protokolün çıktıları kullanılır.
Bu depo beş modeli kapsar. Amazon verisi ve haftalık gerçek değerleri içeren tahmin dosyaları lisans belirsizliği nedeniyle depoda yoktur.

## Ortak kurallar

- **Hedef:** IRPD'de haftalık ciro (milyon IDR); Amazon'da haftalık yorum sayısı (satışın dolaylı göstergesi).
- **Ufuk:** 1 ve 4 hafta ileri.
- **Sızıntı önlemi:** Ölçekleme, model seçimi ve tüm parametreler yalnızca ilgili dönemin eğitim verisinden. Rastgele karıştırma yok.
- **Birincil metrik:** MASE (ölçek = o dönemin eğitim verisinde "geçen haftayı tekrarla" hatası). İkincil: WAPE ve sapma (toplam tahmin / toplam gerçek − 1).
- **Veri düzeltmesi:** IRPD'nin son haftası (29–31 Aralık 2025, 3 gün) eksik olduğu için çıkarıldı. Seri: 2 Ocak 2023 – 28 Aralık 2025, 156 hafta.
- Amazon: 2 Ocak 2017 – 19 Mart 2023, 324 hafta. Veri toplama Mart 2023 sonundan itibaren seyreliyor (27 Mart haftasında tüm kategoride yorumlar bir önceki haftalara göre ~%20 düşük, sonra hızla azalıyor); bu yüzden 20 Mart ve sonrası kullanılmaz. İlk turda 27 Mart haftası test dönemine girmişti; bu da düzeltildi.

## Adım 1: aynı 5 model, çok dönem

- **Seriler:** toplam + grup serileri (IRPD 1 + 7, Amazon 1 + 16).
- **Dönemler (genişleyen pencere, her dönemde yeniden eğitim):**
  - IRPD: 4 × 13 hafta = son 52 hafta (30 Aralık 2024 – 28 Aralık 2025). İlk dönemde eğitim 104 hafta.
  - Amazon: 4 × 26 hafta = son 104 hafta.
- **Modeller ve ayar bütçesi (ilk turla aynı, değiştirilmedi):**
  Naive; Holt (sönümlü trend, ETS);
  SARIMAX (18 aday derece, AIC ile; takvim değişkenleri); MLP (4 yapı, eğitimin son 20 haftasıyla seçim, 5 tekrar ortalaması);
  LSTM (16 hücre, sabit yapı, erken durdurma, 3 tekrar ortalaması). Çok adımlı tahmin yinelemeli.
- **Takvim değişkenleri (gelecekte bilinen):** IRPD: Ramazan oranı, bayram haftası, yıllık Fourier (2 çift).
  Amazon: Prime Day ve Black Friday sonrası 3 hafta, yıllık Fourier (2 çift).
- **Önceden belirlenmiş karşılaştırmalar:** MLP–Holt, LSTM–Holt, SARIMAX–Holt, Holt–Naive.
  - Seri bazında Diebold–Mariano (mutlak hata; Harvey–Leybourne–Newbold düzeltmesi; Bartlett çekirdeği, h−1 gecikme).
  - Aynı karşılaştırmada seriler arası Holm düzeltmesi.
  - Seriler arası: Friedman testi ve ortalama sıra (grup serilerinin MASE değerleri üzerinden).

## Adım 2: öğrenme eğrisi (yalnız Amazon)

- **Soru:** YSA'nın klasik yönteme göre kazancı eğitim süresi uzadıkça artıyor mu?
- **Kurgu:** toplam + 16 grup; son iki dönem (son 52 hafta); eğitim penceresi son 52 / 104 / 208 hafta ve tüm geçmiş.
  Modeller ve ayarlar Adım 1 ile aynı. "Tüm geçmiş" sonuçları Adım 1'in son iki döneminden alınır.
- **Ölçü:** YSA kazancı = (MASE_Holt − MASE_YSA) / MASE_Holt; seriler üzerinden medyan. MASE ölçeği tüm pencere uzunluklarında aynı (tam geçmişten).

## Bilerek yapılmayanlar

Kantil (olasılıksal) tahmin, stok tükenmesi düzeltmesi, sabit fiyatlı hedef, LSTM için yapı araması, TFT/PatchTST/GNN ve hazır temel modeller.
Gerekçe: her biri ayrı bir soru; aynı anda eklenirse sonucun nedeni ayrıştırılamaz.

## Yeniden üretim

```
pip install -r requirements.txt
python amazon_filtre.py                                   # Amazon ham verisini indirir, amazon_ozet/ üretir (birkaç GB indirme)
python deney.py --veri irpd   --raw raw_dataset/sales_raw.csv --out sonuc2/irpd.csv
python deney.py --veri amazon --ozet amazon_ozet --out sonuc2/amazon_p0.csv
python deney.py --veri amazon --ozet amazon_ozet --donemler 2,3 --egitim 52  --out sonuc2/ogrenme_52_p0.csv
python deney.py --veri amazon --ozet amazon_ozet --donemler 2,3 --egitim 104 --out sonuc2/ogrenme_104_p0.csv
python deney.py --veri amazon --ozet amazon_ozet --donemler 2,3 --egitim 208 --out sonuc2/ogrenme_208_p0.csv
python degerlendir.py --dir sonuc2
```
Süre: 2 çekirdekli bir makinede toplam yaklaşık 50 dakika (çoğu LSTM eğitimi).

## Ek analizler (21 Aralık 2026; sonuçlar görüldükten sonra yapıldı, keşif amaçlıdır)

Amaç: "parametreler neden böyle seçildi?" sorularına veriyle cevap vermek. Bu analizlerin hiçbiri model seçiminde kullanılmadı;
asıl sonuçlar yukarıdaki protokolle üretilenlerdir. Kod: `ek_analiz.py` ve `ek_ozet.py`; çıktılar: `ek/` (özet tablo: `ek/duyarlilik_ozet.csv`).

1. **Eğitim eğrileri** (`ek_analiz.py egri`): IRPD, son dönem, "Toplam takviye" ve "C vitamini / bağışıklık". LSTM için 3 başlangıç
   (protokoldeki erken durdurma ile) ve erken durdurmasız 400 epoch'luk tek koşu; MLP için yapı ızgarasının eğitim ve doğrulama hataları;
   LSTM, MLP, Holt ve naive için eğitim / doğrulama / test hatası.
2. **SARIMAX dereceleri ve takvim katsayıları** (`ek_analiz.py sarimax`): 8 seri x 4 dönem.
3. **Duyarlılık** (`ek_analiz.py duyarlilik`): IRPD'nin 8 serisi (toplam + 7 grup), 4 dönem. Her seferinde tek bir ayar değiştirildi:
   girdi penceresi, LSTM hücre sayısı, takvim girdileri, LSTM öğrenme oranı. "MLP, protokol" satırı kayıtlı asıl sonuçla birebir aynıdır
   (en büyük fark 0). Holt'a karşı test: Diebold–Mariano (HLN düzeltmeli), Holm düzeltmesi her ayar ve ufuk için 8 seri üzerinden.

| Ayar | Medyan MASE (1 hf) | Holt'a göre medyan fark % | Holt'tan iyi | Anlamlı iyi / kötü | Medyan MASE (4 hf) | Holt'a göre medyan fark % | Holt'tan iyi | Anlamlı iyi / kötü |
|---|---|---|---|---|---|---|---|---|
| MLP, protokol | 0,895 | +5,5 | 2/8 | 0 / 0 | 0,971 | +8,6 | 3/8 | 0 / 0 |
| MLP, pencere 4 hafta | 0,869 | +6,0 | 1/8 | 0 / 1 | 0,954 | +11,7 | 3/8 | 0 / 1 |
| MLP, pencere 12 hafta | 0,809 | +3,8 | 2/8 | 0 / 1 | 0,817 | +2,1 | 3/8 | 0 / 0 |
| MLP, pencere 26 hafta | 0,883 | +13,7 | 1/8 | 0 / 0 | 0,926 | +7,1 | 0/8 | 0 / 0 |
| MLP, takvim girdisi yok | 0,830 | +3,0 | 1/8 | 0 / 1 | 0,823 | +0,1 | 4/8 | 0 / 0 |
| LSTM, protokol | 0,851 | +10,1 | 2/8 | 0 / 2 | 0,886 | +6,5 | 2/8 | 0 / 0 |
| LSTM, pencere 4 hafta | 0,818 | −0,6 | 4/8 | 0 / 0 | 0,829 | −2,6 | 5/8 | 0 / 0 |
| LSTM, pencere 12 hafta | 0,887 | +10,4 | 2/8 | 0 / 1 | 0,964 | +6,4 | 2/8 | 0 / 1 |
| LSTM, 8 hücre | 0,884 | +4,3 | 2/8 | 0 / 0 | 0,900 | +3,2 | 3/8 | 0 / 0 |
| LSTM, 32 hücre | 0,851 | +5,2 | 3/8 | 0 / 0 | 0,885 | +6,5 | 2/8 | 0 / 0 |
| LSTM, takvim girdisi yok | 0,759 | −2,2 | 6/8 | 1 / 0 | 0,751 | −2,9 | 5/8 | 0 / 0 |
| LSTM, öğrenme oranı 0,02 | 0,904 | +19,1 | 1/8 | 0 / 2 | 0,982 | +20,6 | 1/8 | 0 / 1 |

Holt'un medyan MASE'si: 1 hafta 0,799, 4 hafta 0,821.
Öğrenme oranı 0,001 süre nedeniyle yalnızca iki seride denendi (Toplam takviye, C vitamini / bağışıklık): 1 hafta ileri MASE 0,914 ve 1,018
(0,005 ile 0,922 ve 1,093; Holt 0,871 ve 0,739). 0,005'ten biraz iyi, Holt'un gerisinde. Tablodaki 0,02 satırı 8 serinin tamamı içindir.

**Dikkat edilmesi gereken bulgu:** takvim girdileri çıkarıldığında LSTM, IRPD'de medyanda Holt'un biraz önüne geçiyor ve 16 testin
birinde (1 hafta, "Kalsiyum / eklem / D") fark anlamlı. 4 haftalık pencere de LSTM'i Holt düzeyine getiriyor. Bu ayarlar test sonuçları
görüldükten sonra denendiği için içlerinden en iyisini seçmek iyimser sonuç verir; bulgu Amazon verisinde ve yeni dönemde sınanmadan
asıl sonuç olarak raporlanmamalıdır.

Yeniden üretim:
```
python ek_analiz.py egri    --raw raw_dataset/sales_raw.csv --out ek
python ek_analiz.py sarimax --raw raw_dataset/sales_raw.csv --out ek
python ek_analiz.py duyarlilik --raw raw_dataset/sales_raw.csv --out ek --model MLP  --pencere 8  --etiket "MLP temel"
python ek_analiz.py duyarlilik --raw raw_dataset/sales_raw.csv --out ek --model LSTM --takvimsiz --etiket "LSTM takvimsiz"   # diğer ayarlar: --pencere, --hucre, --lr
python ek_ozet.py
```

## Protokol 2: takvim girdileri seçimlik (21 Aralık 2026, saat 19:17; koşulardan ÖNCE yazıldı)

**Neden.** Yukarıdaki duyarlılık analizinde takvim girdilerinin (Ramazan oranı, bayram haftası, yıllık sinüs/kosinüs) IRPD'de iki ağa da
zarar verdiği görüldü. Bu gözlem test sonuçlarından geldiği için "takvimsiz" ayarı doğrudan asıl model yapmak, test verisiyle model seçmek
olurdu. Bunun yerine seçim kuralı değiştirildi; seçim yine yalnızca eğitim penceresindeki bilgiyle yapılır.

**Kural (tek değişiklik).** Takvim girdilerini kullanan üç modelde bu girdiler seçimliktir. Her seri ve her dönemde model takvimli ve
takvimsiz kurulur:
- MLP: 2 girdi seti x 4 yapı = 8 aday; eğitimin son 20 haftasındaki doğrulama MAE'si en düşük olan seçilir. Sonra Protokol 1'deki gibi
  eğitim + doğrulama haftalarıyla 5 başlangıçla yeniden eğitilir.
- LSTM: 2 girdi seti; her biri 3 başlangıç ve Protokol 1'deki erken durdurma ile eğitilir. 3 başlangıcın en düşük doğrulama kayıplarının
  ortalaması küçük olan girdi seti seçilir.
- SARIMAX: 18 derece x {takvimli, takvimsiz} = 36 aday; AIC'si en düşük olan seçilir.
Eşitlikte takvimli (Protokol 1) tercih edilir. Test haftaları hiçbir seçime girmez.

**Değişmeyenler.** Seriler, dönemler, ufuklar, ölçekleme, girdi penceresi (8 hafta), LSTM hücre sayısı (16), öğrenme oranı (0,005), yığın (16),
metrikler ve testler Protokol 1 ile aynıdır. Naive ve Holt değişmez; sonuçları Protokol 1'den alınır.
Duyarlılık analizinde pencere (4 hafta) ve öğrenme oranı (0,001) da fark gösterdi; bunlar BİLEREK değiştirilmedi: her yeni seçenek
20 haftalık doğrulama kümesine yük bindirir ve sonuç görüldükten sonra eklenen her serbestlik sonucu iyimser kılar.

**Raporlama.** (a) Protokol 2'de beş modelin sıralaması ve Holt'a karşı DM-HLN + Holm (Protokol 1'deki karşılaştırmaların aynısı);
(b) ablasyon: her zaman takvimsiz MLP ve LSTM'in iki veri setindeki sonucu.

**Bağımsız sınama.** Bu satırlar yazılırken Amazon'da takvimsiz hiçbir sonuç görülmedi. "Takvim girdileri ağlara zarar veriyor" hipotezi
IRPD'de oluştu; Amazon sonucu bu hipotezin bağımsız sınamasıdır.

**Sınır.** Protokolü değiştirme kararı IRPD test sonuçlarından sonra verildi; bu yüzden IRPD'deki Protokol 2 sonucu tam anlamıyla ön
kayıtlı sayılmaz. Protokol 1 sonuçları raporda kalır; ikisi yan yana sunulur.

Kod: `deney_v2.py` (çıktı `sonuc3/`), `degerlendir_v2.py`.
```
python deney_v2.py --veri irpd   --raw raw_dataset/sales_raw.csv --out sonuc3/irpd.csv
python deney_v2.py --veri amazon --ozet amazon_ozet --out sonuc3/amazon.csv
python degerlendir_v2.py
```

## Protokol 2: koşu ortamları ve sonuç dosyaları

IRPD iki çekirdekli bir bulut sunucusunda koşuldu (TensorFlow 2.22.0, scikit-learn 1.9.1, numpy 2.5.3).
Amazon Google Colab'de koşuldu: CPU, 8 çekirdek, 51 GB RAM (TensorFlow 2.22.0, scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3, statsmodels 0.15.0).

Sonuç dosyaları: IRPD için `sonuc3/ozet_p2_*.csv`, Amazon için `sonuc3/amazon_yon_colab.csv` ve `sonuc3/amazon_ozet_colab.txt`.
Amazon'un hafta hafta tahminleri pakette yoktur; bu yüzden Amazon'da Protokol 2 için ortalama sıra tablosu verilmemiştir.
