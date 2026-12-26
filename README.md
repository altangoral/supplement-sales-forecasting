# Neural networks vs classical methods for weekly supplement sales forecasting

**Question:** do an MLP and an LSTM forecast weekly dietary supplement demand better than simple classical methods?

**Answer:** not in general, at this amount of data. On two datasets, methods with few parameters (Holt, SARIMAX) were at least as accurate in most cases, and the gap narrowed as the training history grew.

![WAPE of five models on two datasets](figures/wape.png)

## Results

Error of the total series (WAPE, %, lower is better):

| Model | IRPD, 1 week | IRPD, 4 weeks | Amazon, 1 week | Amazon, 4 weeks |
|---|---|---|---|---|
| Naive | 13.0 | 14.8 | 5.2 | 8.2 |
| Holt (damped trend) | **10.6** | 11.0 | 5.3 | 8.0 |
| SARIMAX | 10.7 | **10.5** | **4.8** | 8.0 |
| MLP | 11.3 | 12.0 | 6.1 | **7.5** |
| LSTM | 11.2 | 12.1 | 7.9 | 10.2 |

- **Differences are often not significant.** The MLP lead at 4 weeks on Amazon is not significant against Holt (Diebold-Mariano, p = 0.66).
- **More history helps the networks.** On Amazon, 4 weeks ahead, the median LSTM gap to Holt shrinks from 68% with 1 year of training data to 3% with about 5.5 years.
- **Calendar inputs hurt the LSTM.** Removing them cuts its median 1-week gap to Holt on Amazon from 18% to 4%.

## Data

| | IRPD | Amazon Reviews 2023 |
|---|---|---|
| Target | Weekly supplement revenue of one Indonesian pharmacy | Weekly number of supplement reviews (indirect proxy for sales) |
| Length | 156 weeks (2023 to 2025) | 324 weeks (2017 to March 2023) |
| Series | Total + 7 product groups | Total + 16 product groups |
| Source | [Mendeley Data, 10.17632/w6zjtdjk9m](https://doi.org/10.17632/w6zjtdjk9m), CC BY 4.0 | [McAuley Lab, UCSD](https://amazon-reviews-2023.github.io/) |

**No raw data is included.** The publishers of the Amazon dataset state that they [cannot assign it a license](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1), so neither the data nor weekly values derived from it are redistributed here. `amazon_filtre.py` rebuilds the weekly counts from the original source. Only model scores are published. The IRPD prediction files contain weekly totals aggregated from the original CC BY 4.0 data.

## Method

- Expanding window with 4 test periods (IRPD 4 x 13 weeks, Amazon 4 x 26 weeks); every model is refitted in each period.
- Horizons of 1 and 4 weeks; multi-step forecasts are recursive.
- All tuning uses the training window only; the last 20 training weeks are the validation set.
- MLP: 14 inputs, 4 candidate architectures, average of 5 seeds. LSTM: 8 steps x 7 features, 16 units, 1,553 parameters, early stopping, average of 3 seeds.
- Metrics: MASE and WAPE. Tests: Friedman, Diebold-Mariano with small-sample correction, Holm adjustment.

The full protocol, including which analyses were exploratory, is in [PROTOCOL.tr.md](PROTOCOL.tr.md) (Turkish). Code comments and column names are also in Turkish.

## Run it

```bash
cd analysis
pip install -r requirements.txt

# IRPD: put sales_raw.csv from Mendeley Data under analysis/raw_dataset/
mkdir yeni
python deney.py --veri irpd --raw raw_dataset/sales_raw.csv --out yeni/irpd.csv
python degerlendir.py --dir yeni

# Amazon: streams several GB and writes amazon_ozet/
python amazon_filtre.py
python deney.py --veri amazon --ozet amazon_ozet --out yeni/amazon_p0.csv
python degerlendir.py --dir yeni
```

Network results vary slightly with library versions and hardware.

| Path | Content |
|---|---|
| `analysis/pipeline.py` | Series construction and the five models |
| `analysis/deney.py`, `deney_v2.py` | Experiments: protocol 1, and protocol 2 with optional calendar inputs |
| `analysis/degerlendir.py`, `degerlendir_v2.py` | Metrics and significance tests |
| `analysis/sonuc2/`, `sonuc3/`, `ek/` | Saved results: protocol 1, protocol 2, sensitivity analysis |
| `extra_checks/` | Seed sensitivity of the LSTM, inflation adjustment |
| `figures/` | The chart above and its script |

## Limitations

- One pharmacy and one review dataset; the result should not be generalized to all retail.
- Review counts are only a proxy for sales.
- Price and promotion data are not used.
- Only small networks were tested; no pretrained or global models are included.

## License and citation

Code: MIT, see [LICENSE](LICENSE). To cite, see [CITATION.cff](CITATION.cff). Please also cite the original datasets:

- Nugroho, D.P., Sudargo, E.R., Liong, E.C.E., Sutoyo, R. (2026). *IRPD: Indonesian retail pharmacy sales and stock transaction dataset (2023-2025)*. Mendeley Data.
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation*. arXiv:2403.03952.

## Türkçe özet

MLP ve LSTM, haftalık gıda takviyesi talebinin tahmininde Naive, Holt ve SARIMAX ile iki veri setinde karşılaştırıldı. Bu veri miktarında az parametreli klasik yöntemler genel olarak en az ağlar kadar iyi sonuç verdi; eğitim verisi uzadıkça fark daraldı.
