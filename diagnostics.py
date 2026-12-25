"""Overfitting / loss / error diagnostics + recommender sanity checks. Writes report/figs/*.png and report/metrics.json"""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, seaborn as sns, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, learning_curve, train_test_split
from xgboost import XGBRegressor
from movie_features import DATA_CSV, RAW_COLS, build_pipeline, clean_training_data, NUM_COLS, FeatureBuilder
from recommend import Recommender

sns.set_theme(style="whitegrid"); F = "report/figs/"; M = {}
raw = pd.read_csv(DATA_CSV); data = clean_training_data(raw)
X, y = data[RAW_COLS], data.vote_average
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
card = json.load(open("model_card.json")); bp = {k.replace("reg__", ""): v for k, v in card["best_params"].items()}
def xgb(**kw): return XGBRegressor(**{**dict(subsample=.8, colsample_bytree=.8, random_state=42), **bp, **kw})
best = build_pipeline(xgb())
sc = lambda m, a, b: dict(RMSE=root_mean_squared_error(b, m.predict(a).clip(0, 10)), MAE=mean_absolute_error(b, m.predict(a).clip(0, 10)), R2=r2_score(b, m.predict(a).clip(0, 10)))

# 1 train vs test, 3 models of different complexity -> classic over/under-fit picture
cands = {"Ridge (simple)": build_pipeline(Ridge(10), scale=True), "XGBoost tuned (ours)": best,
         "XGBoost overgrown (depth12, 1500 trees)": build_pipeline(xgb(max_depth=12, n_estimators=1500, learning_rate=.1, min_child_weight=1))}
rows = []
for n, m in cands.items():
    m.fit(Xtr, ytr); a, b = sc(m, Xtr, ytr), sc(m, Xte, yte)
    rows.append(dict(model=n, train_RMSE=a["RMSE"], test_RMSE=b["RMSE"], train_R2=a["R2"], test_R2=b["R2"], gap_RMSE=b["RMSE"] - a["RMSE"]))
fit = pd.DataFrame(rows).round(3); M["train_vs_test"] = fit.to_dict("records"); print(fit.to_string())
fig, ax = plt.subplots(figsize=(8, 4)); w = .35; i = np.arange(len(fit))
ax.bar(i - w/2, fit.train_RMSE, w, label="train RMSE", color="#4c9"); ax.bar(i + w/2, fit.test_RMSE, w, label="test RMSE", color="#e74")
ax.set_xticks(i); ax.set_xticklabels([s.replace(" (", "\n(") for s in fit.model], fontsize=8); ax.legend(); ax.set_title("Train vs test error (big gap = overfitting)")
plt.tight_layout(); plt.savefig(F + "fit_gap.png", dpi=130); plt.close()

# 2 loss curve: train/validation RMSE per boosting round (validation carved from TRAIN, test untouched)
Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=.2, random_state=1)
pre = clone(best[:-1]).fit(Xa, ya); curves = {}
for name, kw in [("tuned (ours)", {}), ("overgrown", dict(max_depth=12, n_estimators=1500, learning_rate=.1, min_child_weight=1))]:
    r = xgb(eval_metric="rmse", **kw).fit(pre.transform(Xa), ya, eval_set=[(pre.transform(Xa), ya), (pre.transform(Xv), yv)], verbose=False)
    curves[name] = r.evals_result()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a_, (name, ev) in zip(ax, curves.items()):
    tr, va = ev["validation_0"]["rmse"], ev["validation_1"]["rmse"]
    a_.plot(tr, label="train loss"); a_.plot(va, label="validation loss"); a_.axvline(int(np.argmin(va)), ls="--", c="gray")
    a_.set(title=f"Loss curve - {name}", xlabel="boosting round", ylabel="RMSE"); a_.legend()
    M[f"loss_{name}"] = dict(final_train=tr[-1], final_val=va[-1], best_val=min(va), best_round=int(np.argmin(va)), rounds=len(va))
plt.tight_layout(); plt.savefig(F + "loss_curve.png", dpi=130); plt.close()

# 3 learning curve: does more data help?
sizes, trs, vas = learning_curve(best, Xtr, ytr, cv=KFold(5, shuffle=True, random_state=42), train_sizes=np.linspace(.2, 1, 6), scoring="neg_root_mean_squared_error", n_jobs=-1)
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.plot(sizes, -trs.mean(1), "o-", label="train"); ax.plot(sizes, -vas.mean(1), "o-", label="CV validation")
ax.set(xlabel="training rows", ylabel="RMSE", title="Learning curve (does more data help?)"); ax.legend(); plt.tight_layout(); plt.savefig(F + "learning_curve.png", dpi=130); plt.close()
M["learning_curve"] = dict(sizes=sizes.tolist(), train=(-trs.mean(1)).round(3).tolist(), val=(-vas.mean(1)).round(3).tolist())

# 4 CV folds vs test (stability)
cvr = cross_validate(best, Xtr, ytr, cv=KFold(5, shuffle=True, random_state=42), scoring=["neg_root_mean_squared_error", "r2"])
M["cv_rmse_folds"] = (-cvr["test_neg_root_mean_squared_error"]).round(3).tolist(); M["cv_r2_folds"] = cvr["test_r2"].round(3).tolist()
best.fit(Xtr, ytr); pred = best.predict(Xte).clip(0, 10); M["test"] = sc(best, Xte, yte)
M["baseline_RMSE"] = root_mean_squared_error(yte, np.full(len(yte), ytr.mean()))

# 5 where does it fail?  error by vote-count band & rating band, residual plots
e = pd.DataFrame(dict(act=yte.values, pred=pred, votes=Xte.vote_count.values)); e["res"] = e.act - e.pred
e["votes_band"] = pd.cut(e.votes, [9, 50, 200, 1000, 5000, 1e6], labels=["10-50", "50-200", "200-1k", "1k-5k", "5k+"])
e["rating_band"] = pd.cut(e.act, [0, 5, 6, 7, 8, 10], labels=["<5", "5-6", "6-7", "7-8", "8+"])
vb = e.groupby("votes_band", observed=True).res.apply(lambda r: np.sqrt((r**2).mean())).round(3); rb = e.groupby("rating_band", observed=True).res.mean().round(3)
M["rmse_by_votes"] = vb.to_dict(); M["bias_by_rating"] = rb.to_dict()
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
ax[0].scatter(e.act, e.pred, alpha=.3, s=12); ax[0].plot([0, 10], [0, 10], "r--"); ax[0].set(xlabel="actual", ylabel="predicted", title="Actual vs predicted")
sns.histplot(e.res, kde=True, ax=ax[1]).set_title("Residuals"); vb.plot.bar(ax=ax[2], title="RMSE by number of votes"); rb.plot.bar(ax=ax[3], title="Mean error by true rating (bias)")
plt.tight_layout(); plt.savefig(F + "errors.png", dpi=130); plt.close()

# 6 importance (grouped raw inputs)
imp = permutation_importance(best, Xte, yte, n_repeats=10, random_state=42, scoring="neg_root_mean_squared_error")
s = pd.Series(imp.importances_mean, index=Xte.columns).sort_values(); M["importance"] = s.round(4).to_dict()
fig, ax = plt.subplots(figsize=(6, 3.5)); s.plot.barh(ax=ax, color="#58a"); ax.set_title("Permutation importance (RMSE increase when shuffled)"); plt.tight_layout(); plt.savefig(F + "importance.png", dpi=130); plt.close()

# 7 ablation: what does text / date / language add?
def ablate(drop):
    class FB(FeatureBuilder):
        def transform(s, X_):
            o = super().transform(X_)
            for c in drop:
                if c != "text": o[c] = 0
            return o
    p = build_pipeline(xgb()); p.steps[0] = ("feat", FB())
    if "text" in drop: p.set_params(prep__txt="drop")
    p.fit(Xtr, ytr); return root_mean_squared_error(yte, p.predict(Xte).clip(0, 10))
ab = {"all features": M["test"]["RMSE"], "without overview text": ablate(["text"]), "without release date": ablate(["release_year", "release_month", "has_date"]),
      "without popularity & votes": ablate(["log_popularity", "log_vote_count"]), "without language": ablate(["language"])}
for k in ab: ab[k] = round(float(ab[k]), 3)
M["ablation_rmse"] = ab
fig, ax = plt.subplots(figsize=(6.5, 3.2)); pd.Series(ab).sort_values().plot.barh(ax=ax, color="#c85"); ax.set_xlim(.6, max(ab.values()) + .05); ax.set_title("Test RMSE when a feature group is removed"); plt.tight_layout(); plt.savefig(F + "ablation.png", dpi=130); plt.close()

# 8 recommender sanity (proxy metrics; there is no ground truth for 'good recommendation' in this data)
R = Recommender(); n = 400; rng = np.random.default_rng(0); idx = rng.choice(len(R.df), n, replace=False); same, nbr, own, lang_base = [], [], [], R.df.original_language.value_counts(normalize=True)
from sklearn.metrics.pairwise import linear_kernel
for i in idx:
    s_ = linear_kernel(R.M[i], R.M).ravel(); s_[i] = -1; top = np.argsort(-s_)[:5]
    same.append((R.df.original_language.values[top] == R.df.original_language.values[i]).mean()); nbr.append(R.df.vote_average.values[top].mean()); own.append(R.df.vote_average.values[i])
M["recommender"] = dict(same_language_top5=round(float(np.mean(same)), 3), random_same_language=round(float((lang_base**2).sum()), 3),
                        rating_corr_with_neighbours=round(float(np.corrcoef(own, nbr)[0, 1]), 3), n_checked=n)
ex = {t: R.similar_to(t, 5).reset_index(drop=True).to_dict("records") for t in ["The Lion King", "Inception", "Dune"]}
M["examples"] = ex; json.dump(M, open("report/metrics.json", "w"), indent=1, default=float); print(json.dumps({k: v for k, v in M.items() if k != "examples"}, indent=1, default=float)[:3500])
