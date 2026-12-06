import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso)
from sklearn.model_selection import (
    train_test_split, GridSearchCV, cross_val_score)
from sklearn.metrics import (r2_score,
    mean_absolute_error, mean_squared_error)

df = pd.read_csv("data/clean/subscribers.csv")
usage = ["hours_watched_per_week",
         "hd_hours_per_week",
         "sports_hours_per_week",
         "channels_watched"]
corr = df[usage].corr()
print(corr.round(3).to_string())
for i, a in enumerate(usage):
    for b in usage[i+1:]:
        if abs(corr.loc[a, b]) > 0.9:
            print(a, b, round(corr.loc[a, b], 3))

feats = ["monthly_recharge_inr", "tenure_months",
         *usage, "support_calls_90d"]
d = df[df["churned"] == 0]
X_tr, X_te, y_tr, y_te = train_test_split(
    d[feats], d["next_cycle_recharge_inr"],
    test_size=0.2, random_state=42)
print(len(X_tr), len(X_te))

alphas = [0.001,0.01,0.1,0.5,1,2,3,10,30,100]
models = {"Linear": LinearRegression(),
          "Ridge": Ridge(),
          "Lasso": Lasso(max_iter=10000)}
for name, m in models.items():
    pipe = Pipeline([("sc", StandardScaler()),
                     ("m", m)])
    if name == "Linear":
        best = pipe.fit(X_tr, y_tr)
        cv = cross_val_score(pipe, X_tr, y_tr,
                             cv=5, scoring="r2").mean()
        alpha = None
    else:
        g = GridSearchCV(pipe, {"m__alpha": alphas},
                         cv=5, scoring="r2")
        g.fit(X_tr, y_tr)
        best, cv = g.best_estimator_, g.best_score_
        alpha = g.best_params_["m__alpha"]
    p = best.predict(X_te)
    print(name, "alpha", alpha,
          "CV", round(cv, 4),
          "R2", round(r2_score(y_te, p), 4),
          "MAE", round(mean_absolute_error(y_te, p), 2),
          "RMSE", round(
              mean_squared_error(y_te, p)**0.5, 2))
    coef = pd.Series(best["m"].coef_, index=feats)
    print(coef.round(3).to_string())
    if name == "Lasso":
        print("Zero:", list(coef[coef == 0].index))
        print("\n3(d) Stability")
i = feats.index("hours_watched_per_week")
for name, m in [("Linear", LinearRegression()),
                ("Ridge30", Ridge(alpha=30))]:
    vals = []
    for k in range(5):
        Xs = X_tr.sample(frac=0.8, random_state=k)
        pipe = Pipeline([("sc", StandardScaler()),
                         ("m", m)])
        pipe.fit(Xs, y_tr.loc[Xs.index])
        vals.append(pipe["m"].coef_[i])
    s = pd.Series(vals)
    print(name, s.round(3).tolist(),
          "std", round(s.std(ddof=0), 3))