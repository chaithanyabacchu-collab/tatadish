import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("data/clean/subscribers.csv")
cols = ["tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"]
print("Rows:", len(df))
print("Missing:\n", df[cols].isna().sum())

X = StandardScaler().fit_transform(df[cols])

rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10,
                random_state=42)
    labels = km.fit_predict(X)
    rows.append({
        "K": k,
        "inertia": round(km.inertia_, 1),
        "silhouette": round(
            silhouette_score(X, labels), 3)
    })

table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("outputs/kmeans_k_selection.csv",
             index=False)