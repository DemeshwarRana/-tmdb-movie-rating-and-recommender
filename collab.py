"""Personalised recommender: collaborative filtering with ALS matrix factorisation on MovieLens ratings.
   Data: put ratings.csv, movies.csv, links.csv from ml-latest-small.zip into data/movielens/  (https://grouplens.org/datasets/movielens/)
   python collab.py           -> tunes, evaluates against baselines, prints results
   from collab import Collab  -> Collab.from_movielens().recommend({'Toy Story (1995)': 5, 'Heat (1995)': 2})"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data" / "movielens"


class Collab:
    """rating ~ mu + user_bias + item_bias + user_vec . item_vec   (vectors learned by Alternating Least Squares)."""

    def __init__(self, k=20, lam=10.0, bias_lam=10.0, iters=15, seed=0):
        self.k, self.lam, self.bias_lam, self.iters, self.seed = k, lam, bias_lam, iters, seed

    def fit(self, ratings, movies=None):
        r = ratings[["userId", "movieId", "rating"]]
        self.users, self.items = np.sort(r.userId.unique()), np.sort(r.movieId.unique())
        self.uix, self.iix = {u: i for i, u in enumerate(self.users)}, {m: i for i, m in enumerate(self.items)}
        u, i, y = r.userId.map(self.uix).values, r.movieId.map(self.iix).values, r.rating.values.astype(float)
        self.mu = y.mean()
        # shrunk biases (few ratings -> pulled to 0, avoids over-trusting tiny samples)
        self.bi = np.bincount(i, y - self.mu, len(self.items)) / (np.bincount(i, minlength=len(self.items)) + self.bias_lam)
        res = y - self.mu - self.bi[i]
        self.bu = np.bincount(u, res, len(self.users)) / (np.bincount(u, minlength=len(self.users)) + self.bias_lam)
        res = res - self.bu[u]
        rng = np.random.default_rng(self.seed)
        self.P = rng.normal(0, .1, (len(self.users), self.k)); self.Q = rng.normal(0, .1, (len(self.items), self.k))
        by_u = [np.where(u == x)[0] for x in range(len(self.users))]; by_i = [np.where(i == x)[0] for x in range(len(self.items))]
        I = np.eye(self.k) * self.lam
        for _ in range(self.iters):  # alternate: fix items solve users, fix users solve items
            for x, idx in enumerate(by_u):
                if len(idx): Qi = self.Q[i[idx]]; self.P[x] = np.linalg.solve(Qi.T @ Qi + I, Qi.T @ res[idx])
            for x, idx in enumerate(by_i):
                if len(idx): Pu = self.P[u[idx]]; self.Q[x] = np.linalg.solve(Pu.T @ Pu + I, Pu.T @ res[idx])
        self.counts = np.bincount(i, minlength=len(self.items))
        self.movies = movies
        return self

    def predict(self, userId, movieId):
        """Rating prediction for known user & movie; falls back gracefully for unknown ids."""
        ui, ii = self.uix.get(userId), self.iix.get(movieId)
        p = self.mu + (self.bi[ii] if ii is not None else 0) + (self.bu[ui] if ui is not None else 0)
        if ui is not None and ii is not None: p += self.P[ui] @ self.Q[ii]
        return float(np.clip(p, .5, 5))

    def fold_in(self, my_ratings):
        """NEW user (not in training): learn their bias + taste vector from just their own ratings. {movieId: rating}."""
        known = {m: r for m, r in my_ratings.items() if m in self.iix}
        if not known: return 0.0, np.zeros(self.k)
        idx = np.array([self.iix[m] for m in known]); y = np.array(list(known.values()), float)
        res = y - self.mu - self.bi[idx]; bu = res.sum() / (len(res) + self.bias_lam); res = res - bu
        Qi = self.Q[idx]; p = np.linalg.solve(Qi.T @ Qi + np.eye(self.k) * self.lam, Qi.T @ res)
        return bu, p

    def recommend(self, my_ratings, n=10, min_ratings=20):
        """my_ratings: {movieId: rating 0.5-5}. Returns top-n unseen movies (with >= min_ratings votes in training)."""
        bu, p = self.fold_in(my_ratings)
        score = self.mu + self.bi + bu + self.Q @ p
        score[self.counts < min_ratings] = -np.inf
        for m in my_ratings:
            if m in self.iix: score[self.iix[m]] = -np.inf
        top = np.argsort(-score)[:n]
        out = pd.DataFrame({"movieId": self.items[top], "predicted_rating": np.clip(score[top], .5, 5).round(2)})
        return out.merge(self.movies, on="movieId", how="left") if self.movies is not None else out

    @classmethod
    def from_movielens(cls, **kw):
        r, m = pd.read_csv(DATA / "ratings.csv"), pd.read_csv(DATA / "movies.csv")
        return cls(**kw).fit(r, m)


def split(ratings, seed=0):
    """per-user random 70/10/20 split -> train / validation (for tuning) / test (final, touched once)."""
    rng = np.random.default_rng(seed); g = rng.random(len(ratings))
    return ratings[g < .7], ratings[(g >= .7) & (g < .8)], ratings[g >= .8]


def rmse(model, df): return float(np.sqrt(np.mean([(model.predict(u, m) - r) ** 2 for u, m, r in zip(df.userId, df.movieId, df.rating)])))


def precision_at_k(rank_fn, train, test, k=10, like=4.0, users=None):
    """Of the k movies recommended to a user, how many did they really like (rating >= like) in the hidden test set?
       Recall is relative to the user's hidden liked movies."""
    P, R, n = [], [], 0
    for u in (users if users is not None else test.userId.unique()):
        liked = set(test[(test.userId == u) & (test.rating >= like)].movieId)
        if not liked: continue
        seen = set(train[train.userId == u].movieId); rec = [m for m in rank_fn(u, seen) if m not in seen][:k]
        hit = len(set(rec) & liked); P.append(hit / k); R.append(hit / len(liked)); n += 1
    return float(np.mean(P)), float(np.mean(R)), n


if __name__ == "__main__":
    ratings = pd.read_csv(DATA / "ratings.csv"); tr, va, te = split(ratings)
    print(f"users {ratings.userId.nunique()}, movies {ratings.movieId.nunique()}, ratings {len(ratings):,}; train/val/test {len(tr)}/{len(va)}/{len(te)}")
    # tune on VALIDATION only
    best = None
    for k in (10, 20, 40):
        for lam in (5, 10, 20):
            m = Collab(k=k, lam=lam).fit(tr); s = rmse(m, va); print(f"k={k:2d} lam={lam:2d}  val RMSE {s:.4f}")
            if best is None or s < best[0]: best = (s, k, lam)
    _, k, lam = best; print("chosen:", dict(k=k, lam=lam))
    full = pd.concat([tr, va])  # retrain on train+val, evaluate once on test
    model = Collab(k=k, lam=lam).fit(full)
    mu = full.rating.mean(); item_mean = full.groupby("movieId").rating.mean(); user_mean = full.groupby("userId").rating.mean()
    bias_only = Collab(k=1, lam=1e9).fit(full)  # factors forced ~0 -> only mu + biases
    res = {"global_mean_RMSE": float(np.sqrt(((te.rating - mu) ** 2).mean())), "bias_only_RMSE": rmse(bias_only, te), "ALS_RMSE": rmse(model, te)}
    # ranking vs popularity baseline (>=20 ratings; popularity = number of train ratings * mean)
    pop = full.groupby("movieId").rating.agg(["count", "mean"]); pop = pop[pop["count"] >= 20]
    pop_rank = list(pop.assign(s=pop["mean"] * np.log1p(pop["count"])).sort_values("s", ascending=False).index)
    def als_rank(u, seen):
        ui = model.uix.get(u)
        if ui is None: return pop_rank
        s = model.mu + model.bi + model.bu[ui] + model.Q @ model.P[ui]; s[model.counts < 20] = -np.inf
        return list(model.items[np.argsort(-s)[:200]])
    res["precision@10_popularity"], res["recall@10_popularity"], n = precision_at_k(lambda u, s: pop_rank, full, te)
    res["precision@10_ALS"], res["recall@10_ALS"], _ = precision_at_k(als_rank, full, te)
    res["users_evaluated"] = n; res["params"] = dict(k=k, lam=lam)
    print(json.dumps(res, indent=1)); json.dump(res, open(HERE / "report" / "collab_metrics.json", "w"), indent=1)
