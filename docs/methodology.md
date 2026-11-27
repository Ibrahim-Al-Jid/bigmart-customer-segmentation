# Methodology

## Data

`data/bigmart_sales.csv`: 8,523 rows, one per item sold in one outlet. Columns: item id, weight, fat content, visibility (share of shelf display), item type, MRP (price), outlet id, establishment year, outlet size, location tier, outlet type, and `Item_Outlet_Sales`.

## Cleaning decisions

| Issue | Count | Decision |
|---|---|---|
| Missing `Item_Weight` | 1,463 | Mean of the same `Item_Identifier` in other outlets, then item-type median. Only two outlets (OUT019, OUT027) lack weights entirely, and their items are sold elsewhere. |
| Missing `Outlet_Size` | 2,410 | Most common size of the same `Outlet_Type`. Type2 and Type3 are always Medium, grocery stores are Small. |
| `Item_Visibility` = 0 | 526 | Impossible for an item on sale. Treated as missing and filled with the item's mean elsewhere. |
| Fat labels | 5 spellings | `LF`, `low fat` to `Low Fat`; `reg` to `Regular`. |
| Non-consumables marked Low Fat | `NC` items | Relabelled `Non-Edible`. |
| Outliers | 330 rows by IQR | Kept. High sellers are real. Log transform for sales and visibility. |

## Features (18 after one-hot)

`Item_Weight`, `Log_Visibility`, `Item_MRP`, `Log_Sales`, `Outlet_Age` (2013 minus year), `Outlet_Size` (ordinal), `Location_Tier` (ordinal), `Sales_per_MRP`, one-hot `Outlet_Type`, `Item_Category` (Food, Drinks, Non-Consumable from the id prefix) and `Item_Fat_Content`. Everything goes through `StandardScaler`.

## Model selection

- K-Means, `n_init=10`, `random_state=42`, k from 2 to 10. Silhouette (sampled at 4,000 points) is highest at k = 5 before the range of over-fragmented solutions.
- DBSCAN: `min_samples = 2 x features = 36`, eps from the k-distance plot (3.0). Scores ignore noise points.
- PCA is used only to draw 2D plots. Clustering runs on all features.

## Changes from the first version

The first notebook had these problems, all fixed here: alphabetical label encoding of the ordered price bands, boolean one-hot columns skipped by the scaler, categorical features dropped silently, a duplicated year feature with a hardcoded 2025, outlier removal that deleted 330 rows, a "PCA variance" cell that ran silhouette code, DBSCAN scores that counted noise as a cluster, and a conclusion with no numbers.
