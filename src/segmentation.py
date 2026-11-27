"""BigMart sales segmentation: cleaning, features, clustering and evaluation.

Run from the repository root:
    python src/segmentation.py

The notebook in notebooks/ imports the same functions, so the notebook and the
script always give the same numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bigmart_sales.csv"
RESULTS = ROOT / "results"

RANDOM_STATE = 42
# The BigMart data was collected in 2013, so outlet age is measured to 2013.
REFERENCE_YEAR = 2013

SIZE_ORDER = {"Small": 0, "Medium": 1, "High": 2}
TIER_ORDER = {"Tier 3": 0, "Tier 2": 1, "Tier 1": 2}
FAT_FIX = {"LF": "Low Fat", "low fat": "Low Fat", "reg": "Regular"}


def load(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix labels and fill missing values without dropping any row."""
    df = raw.copy()

    # Same label written four ways (LF, low fat, reg ...).
    df["Item_Fat_Content"] = df["Item_Fat_Content"].replace(FAT_FIX)
    # Non-consumables (NC..) cannot be "Low Fat".
    df["Item_Category"] = df["Item_Identifier"].str[:2].map(
        {"FD": "Food", "DR": "Drinks", "NC": "Non-Consumable"})
    df.loc[df["Item_Category"] == "Non-Consumable", "Item_Fat_Content"] = "Non-Edible"

    # A visibility of exactly 0 is impossible for an item on a shelf: treat as missing.
    df["Item_Visibility"] = df["Item_Visibility"].replace(0, np.nan)
    df["Item_Visibility"] = df["Item_Visibility"].fillna(
        df.groupby("Item_Identifier")["Item_Visibility"].transform("mean"))
    df["Item_Visibility"] = df["Item_Visibility"].fillna(df["Item_Visibility"].median())

    # Weight is a property of the item, so fill it from the same item in other outlets.
    df["Item_Weight"] = df["Item_Weight"].fillna(
        df.groupby("Item_Identifier")["Item_Weight"].transform("mean"))
    df["Item_Weight"] = df["Item_Weight"].fillna(
        df.groupby("Item_Type")["Item_Weight"].transform("median"))

    # Outlet size follows outlet type (every Type2/Type3 store is Medium, groceries Small).
    mode_by_type = df.groupby("Outlet_Type")["Outlet_Size"].agg(
        lambda s: s.mode().iat[0])
    df["Outlet_Size"] = df["Outlet_Size"].fillna(df["Outlet_Type"].map(mode_by_type))
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Create the model features (still unscaled)."""
    X = pd.DataFrame(index=df.index)
    X["Item_Weight"] = df["Item_Weight"]
    X["Log_Visibility"] = np.log(df["Item_Visibility"])
    X["Item_MRP"] = df["Item_MRP"]
    X["Log_Sales"] = np.log1p(df["Item_Outlet_Sales"])
    X["Outlet_Age"] = REFERENCE_YEAR - df["Outlet_Establishment_Year"]
    X["Outlet_Size"] = df["Outlet_Size"].map(SIZE_ORDER)
    X["Location_Tier"] = df["Outlet_Location_Type"].map(TIER_ORDER)
    X["Sales_per_MRP"] = df["Item_Outlet_Sales"] / df["Item_MRP"]  # units sold, roughly
    dummies = pd.get_dummies(
        df[["Outlet_Type", "Item_Category", "Item_Fat_Content"]], dtype=float)
    return pd.concat([X, dummies], axis=1)


def scale(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)


def k_search(Z: pd.DataFrame, ks=range(2, 11)) -> pd.DataFrame:
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Z, km.labels_, sample_size=4000,
                                                    random_state=RANDOM_STATE),
                     "davies_bouldin": davies_bouldin_score(Z, km.labels_)})
    return pd.DataFrame(rows)


def kdistance(Z: pd.DataFrame, k: int) -> np.ndarray:
    d, _ = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(Z)
    return np.sort(d[:, -1])


def metrics(Z: pd.DataFrame, labels: np.ndarray) -> dict:
    """Scores computed on clustered points only (DBSCAN noise, label -1, is excluded)."""
    mask = labels != -1
    n = len(set(labels[mask]))
    out = {"clusters": n, "noise_pct": round(100 * (~mask).mean(), 2)}
    if n > 1:
        out["silhouette"] = silhouette_score(Z[mask], labels[mask], sample_size=4000,
                                             random_state=RANDOM_STATE)
        out["davies_bouldin"] = davies_bouldin_score(Z[mask], labels[mask])
        out["calinski_harabasz"] = calinski_harabasz_score(Z[mask], labels[mask])
    return out


def profile(df: pd.DataFrame, labels) -> pd.DataFrame:
    d = df.assign(Segment=labels)
    g = d.groupby("Segment")
    prof = pd.DataFrame({
        "items": g.size(),
        "share_pct": (g.size() / len(d) * 100).round(1),
        "avg_sales": g["Item_Outlet_Sales"].mean().round(0),
        "avg_mrp": g["Item_MRP"].mean().round(1),
        "avg_visibility": g["Item_Visibility"].mean().round(3),
        "avg_outlet_age": (REFERENCE_YEAR - g["Outlet_Establishment_Year"].mean()).round(1),
        "top_outlet_type": g["Outlet_Type"].agg(lambda s: s.mode().iat[0]),
        "top_item_category": g["Item_Category"].agg(lambda s: s.mode().iat[0]),
        "top_item_type": g["Item_Type"].agg(lambda s: s.mode().iat[0]),
    })
    prof["revenue_share_pct"] = (g["Item_Outlet_Sales"].sum() /
                                 d["Item_Outlet_Sales"].sum() * 100).round(1)
    return prof


def name_segments(prof: pd.DataFrame) -> dict:
    """Business names for KMeans segments, derived from each segment's profile."""
    names = {}
    for seg, r in prof.iterrows():
        if r.top_outlet_type == "Grocery Store":
            names[seg] = "Grocery-store items"
        elif r.top_outlet_type == "Supermarket Type3":
            names[seg] = "Flagship (Type 3) stores"
        elif r.top_outlet_type == "Supermarket Type2":
            names[seg] = "Newest (Type 2) stores"
        elif r.top_item_category == "Non-Consumable":
            names[seg] = "Household and non-food (Type 1)"
        else:
            names[seg] = "Core food range (Type 1)"
    return names


def dbscan_grid(Z, eps_values=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0), min_samples=(10, 36)):
    rows = []
    for ms in min_samples:
        for eps in eps_values:
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(Z)
            rows.append({"eps": eps, "min_samples": ms, **metrics(Z, lab)})
    return pd.DataFrame(rows)


def main(k: int = 5) -> None:
    RESULTS.mkdir(exist_ok=True)
    df = clean(load())
    Z = scale(engineer(df))
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
    print("KMeans", metrics(Z, km.labels_))
    prof = profile(df, km.labels_)
    prof.insert(0, "name", pd.Series(name_segments(prof)))
    prof.to_csv(RESULTS / "segment_profiles.csv")
    print(prof.T)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    print("PCA variance (2 comps):", pca.explained_variance_ratio_.sum().round(3))


if __name__ == "__main__":
    main()
