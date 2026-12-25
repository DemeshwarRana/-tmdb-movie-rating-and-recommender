"""Bootstrap confidence intervals: is XGBoost really better than Ridge / the mean baseline?"""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from movie_features import DATA_CSV, RAW_COLS, build_pipeline, clean_training_data
d = clean_training_data(pd.read_csv(DATA_CSV)); X, y = d[RAW_COLS], d.vote_average
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
bp = {k.replace("reg__", ""): v for k, v in json.load(open("model_card.json"))["best_params"].items()}
xgb = build_pipeline(XGBRegressor(subsample=.8, colsample_bytree=.8, random_state=42, **bp)).fit(Xtr, ytr)
rdg = build_pipeline(Ridge(1.0), scale=True).fit(Xtr, ytr)
e = {"xgb": (yte - xgb.predict(Xte).clip(0, 10)).values, "ridge": (yte - rdg.predict(Xte).clip(0, 10)).values, "mean": (yte - ytr.mean()).values}
rng = np.random.default_rng(0); n = len(yte); R = {k: [] for k in ["xgb", "ridge", "mean", "ridge-xgb", "mean-xgb"]}
for _ in range(2000):
    i = rng.integers(0, n, n); r = {k: np.sqrt((v[i] ** 2).mean()) for k, v in e.items()}
    for k in e: R[k].append(r[k])
    R["ridge-xgb"].append(r["ridge"] - r["xgb"]); R["mean-xgb"].append(r["mean"] - r["xgb"])
out = {k: [round(float(np.mean(v)), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in R.items()}
print(out); json.dump(out, open("report/significance.json", "w"))
