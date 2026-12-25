"""Train, compare, tune, evaluate and save the model.   python train.py [path_to_csv]"""
import json, sys, warnings, datetime as dt
import joblib, numpy as np, pandas as pd, sklearn, xgboost
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from xgboost import XGBRegressor
from movie_features import DATA_CSV, RAW_COLS, build_pipeline, clean_training_data

warnings.filterwarnings("ignore")
SEED = 42
CSV = sys.argv[1] if len(sys.argv) > 1 else DATA_CSV

data = clean_training_data(pd.read_csv(CSV))
X, y = data[RAW_COLS], data["vote_average"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
print(f"rows used: {len(data)}  train {len(X_tr)}  test {len(X_te)}")

models = {
    "Ridge": (build_pipeline(Ridge(alpha=1.0), scale=True), {"reg__alpha": [0.1, 1, 10, 100]}),
    "RandomForest": (build_pipeline(RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED)),
                     {"reg__max_depth": [8, 12, None], "reg__min_samples_leaf": [2, 5, 10], "reg__max_features": [0.5, 0.8, 1.0]}),
    "HistGradBoosting": (build_pipeline(HistGradientBoostingRegressor(random_state=SEED)),
                         {"reg__learning_rate": [.03, .05, .1], "reg__max_depth": [3, 5, None], "reg__min_samples_leaf": [10, 20, 40], "reg__l2_regularization": [0, 1, 5]}),
    "XGBoost": (build_pipeline(XGBRegressor(n_estimators=300, learning_rate=.05, max_depth=4, subsample=.8, colsample_bytree=.8, random_state=SEED)),
                {"reg__n_estimators": [200, 400], "reg__max_depth": [3, 4, 6], "reg__learning_rate": [.03, .05, .1], "reg__min_child_weight": [1, 5, 10]}),
}
cv = KFold(5, shuffle=True, random_state=SEED)
scores = {}
for name, (pipe, _) in models.items():
    r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error")
    scores[name] = -r["test_score"].mean()
    print(f"CV RMSE {name:17s} {scores[name]:.3f}")
best = min(scores, key=scores.get)
print("best model:", best)

search = RandomizedSearchCV(models[best][0], models[best][1], n_iter=15, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1)
search.fit(X_tr, y_tr)
pred = search.best_estimator_.predict(X_te).clip(0, 10)
metrics = {"MAE": mean_absolute_error(y_te, pred), "RMSE": root_mean_squared_error(y_te, pred), "R2": r2_score(y_te, pred),
           "baseline_RMSE": root_mean_squared_error(y_te, np.full(len(y_te), y_tr.mean()))}
print({k: round(v, 3) for k, v in metrics.items()})

final = search.best_estimator_.fit(X, y)  # refit on all data for deployment
joblib.dump(final, "movie_rating_model.joblib")
card = {"model": best, "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in search.best_params_.items()},
        "cv_rmse_all_models": scores, "test_metrics": metrics, "n_rows": len(data), "input_columns": RAW_COLS,
        "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
        "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "pandas": pd.__version__}}
json.dump(card, open("model_card.json", "w"), indent=2, default=float)
print("saved movie_rating_model.joblib + model_card.json")
