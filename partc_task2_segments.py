import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("data/clean/subscribers.csv")
cols = ["tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"]

scaler = StandardScaler()
X = scaler.fit_transform(df[cols])
km = KMeans(n_clusters=4, n_init=10,
            random_state=42)
df["segment_id"] = km.fit_predict(X)

profile = df.groupby("segment_id").agg(
    size=("segment_id", "size"),
    tenure=("tenure_months", "mean"),
    hours=("hours_watched_per_week", "mean"),
    recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"))
print(profile.round(3).to_string())

premium = profile["recharge"].idxmax()
risk = profile["churn_rate"].idxmax()
rest = profile.drop([premium, risk])
high = rest["hours"].idxmax()
low = rest["hours"].idxmin()
names = {premium: "Premium",
         risk: "At-Risk",
         high: "Engaged Viewers",
         low: "Light Viewers"}
print(names)

# New subscriber, by hand
new = pd.DataFrame([[4, 15, 520]], columns=cols)
z = (new.values - scaler.mean_) / scaler.scale_
dist = np.sqrt(
    ((km.cluster_centers_ - z) ** 2).sum(axis=1))
for i, d in enumerate(dist):
    print(i, names[i], round(d, 3))
print("Scaled:", z.round(3))
print("By hand:", dist.argmin())
print("predict:",
      km.predict(scaler.transform(new))[0])

df["segment_name"] = df["segment_id"].map(names)
df[["subscriber_id", "segment_id",
    "segment_name"]].to_csv(
    "outputs/segments.csv", index=False)
print("Saved", len(df), "rows")