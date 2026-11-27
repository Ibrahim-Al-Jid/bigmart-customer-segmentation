# BigMart Customer Segmentation

**English** | [العربية](README.ar.md)

Unsupervised segmentation of 8,523 BigMart item-in-outlet sales records with PCA, K-Means and DBSCAN. The result is five segments with a clear business meaning, built on a cleaning pipeline that drops no rows.

![Segment profiles](results/segment_profiles.png)

## Key results

| Segment | Share of rows | Avg sales | Share of revenue |
|---|---|---|---|
| Core food range (Type 1 supermarkets) | 44.4% | 2,321 | 47.3% |
| Flagship (Type 3) stores | 17.8% | 3,025 | 24.6% |
| Household and non-food (Type 1) | 16.4% | 2,405 | 18.1% |
| Newest (Type 2) stores | 8.9% | 2,000 | 8.1% |
| Grocery-store items | 12.6% | 333 | 1.9% |

- Outlet type drives sales far more than price. Average price is about 140 in every segment.
- Type 3 stores earn about 39% more per row than the overall average (3,025 vs 2,181).
- Grocery stores hold 12.6% of rows but only 1.9% of revenue.

| Model | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|
| K-Means (k = 5) | 5 | 0.280 | 1.46 | 1,703 |
| DBSCAN (eps 3.0, min_samples 36) | 15 | 0.330 | 1.15 | 1,108 |

DBSCAN scores higher but splits the mostly categorical data into 15 small blobs. K-Means is used for the final segments because they are easier to act on. Scores exclude DBSCAN noise points.

## Method

1. **Audit.** 1,463 missing weights, 2,410 missing outlet sizes, 526 impossible zero visibilities, 5 spellings of 2 fat labels.
2. **Clean without deleting rows.** Weight is filled from the same item in other outlets, outlet size from the outlet type, zero visibility is treated as missing. Heavy skew is handled with log transforms instead of removing outliers.
3. **Features.** Outlet age, ordinal outlet size and location tier, units-sold proxy, one-hot outlet type, item category and fat content. All standardised.
4. **Choose k** with the elbow and silhouette scores (k = 2 to 10).
5. **Cluster and evaluate** with K-Means and DBSCAN (k-distance plot for eps), then profile each segment.

More detail in [docs/methodology.md](docs/methodology.md).

![Choosing k](results/choosing_k.png)

## Quick start

```bash
git clone https://github.com/Ibrahim-Al-Jid/bigmart-customer-segmentation.git
cd bigmart-customer-segmentation
pip install -r requirements.txt

python src/segmentation.py            # prints metrics and segment profiles
cd src && python make_figures.py      # rebuilds the figures in results/
jupyter notebook notebooks/01_bigmart_segmentation.ipynb
```

## Project structure

```
.
├── data/bigmart_sales.csv              raw dataset (8,523 rows)
├── notebooks/01_bigmart_segmentation.ipynb   full analysis with outputs
├── src/
│   ├── segmentation.py                 cleaning, features, clustering, metrics
│   └── make_figures.py                 figures for the README
├── results/                            figures and segment_profiles.csv
├── docs/methodology.md
├── requirements.txt
└── LICENSE
```

## Limits and next steps

- Silhouette around 0.28 means overlapping segments, not sharply separated ones.
- Two PCA components keep 32% of the variance, so 2D plots are a rough view.
- The data is a single-year snapshot (2013), so trends cannot be studied.
- Next: Gaussian mixtures, hierarchical clustering, Item_Type encoding, stability across seeds.

## Tech

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter.

## License

MIT, see [LICENSE](LICENSE).
