"""Build the figures in results/ used by the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import segmentation as s

sns.set_theme(style="whitegrid", context="notebook")
K = 5

df = s.clean(s.load())
Z = s.scale(s.engineer(df))
search = s.k_search(Z)
km = KMeans(K, n_init=10, random_state=s.RANDOM_STATE).fit(Z)
prof = s.profile(df, km.labels_)
names = s.name_segments(prof)
seg = pd.Series(km.labels_, index=df.index).map(names)
COL = dict(zip(sorted(names.values()), sns.color_palette("Set2", 5)))

# 1. choosing k
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(search.k, search.inertia, "o-"); ax[0].set(title="Elbow (inertia)", xlabel="k")
ax[1].plot(search.k, search.silhouette, "o-", color="C1")
ax[1].axvline(K, ls="--", color="gray"); ax[1].set(title="Silhouette score", xlabel="k")
fig.tight_layout(); fig.savefig(s.RESULTS / "choosing_k.png", dpi=150); plt.close(fig)

# 2. PCA scatter
pca = PCA(2, random_state=s.RANDOM_STATE).fit(Z)
P = pca.transform(Z)
fig, ax = plt.subplots(figsize=(8, 6))
for n in sorted(seg.unique()):
    m = (seg == n).values
    ax.scatter(P[m, 0], P[m, 1], s=7, alpha=.55, label=n, color=COL[n])
ax.set(title=f"Segments in PCA space ({pca.explained_variance_ratio_.sum():.0%} of variance)",
       xlabel="PC1", ylabel="PC2")
ax.legend(markerscale=3, fontsize=8)
fig.tight_layout(); fig.savefig(s.RESULTS / "segments_pca.png", dpi=150); plt.close(fig)

# 3. profile: sales and revenue share
p = prof.assign(name=pd.Series(names)).sort_values("avg_sales")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].barh(p.name, p.avg_sales, color=[COL[n] for n in p.name]); ax[0].set(title="Average sales per item-outlet row")
ax[1].barh(p.name, p.revenue_share_pct, color=[COL[n] for n in p.name]); ax[1].set(title="Share of total revenue (%)")
ax[1].set_yticklabels([])
fig.tight_layout(); fig.savefig(s.RESULTS / "segment_profiles.png", dpi=150); plt.close(fig)

# 4. DBSCAN k-distance
kd = s.kdistance(Z, 2 * Z.shape[1])
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(kd); ax.axhline(3.0, ls="--", color="gray")
ax.set(title="DBSCAN k-distance plot (k = 2 x features)", xlabel="Points sorted", ylabel="Distance")
fig.tight_layout(); fig.savefig(s.RESULTS / "dbscan_kdistance.png", dpi=150); plt.close(fig)

# 5. data quality before / after
raw = s.load()
miss = raw.isna().sum()[lambda x: x > 0]
print("missing before:", miss.to_dict(), "zero visibility:", int((raw.Item_Visibility == 0).sum()))
