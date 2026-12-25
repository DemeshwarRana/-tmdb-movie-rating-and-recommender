"""Shared feature engineering + pipeline builder (used by notebook, train.py, predict.py, app.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# columns the deployed model needs as input
RAW_COLS = ["title", "original_language", "overview", "popularity", "release_date", "vote_count"]
NUM_COLS = ["log_popularity", "log_vote_count", "release_year", "release_month",
            "overview_words", "title_words", "has_overview", "has_date"]
CAT_COLS = ["language"]
TEXT_COL = "text"
DATA_CSV = Path(__file__).parent / "data" / "tmdb_trending_movies.csv"  # put the TMDB csv here
MIN_VOTES = 10  # ratings with fewer votes are noise


def clean_training_data(df):
    """Drop duplicate ids and unrated / barely-rated movies (target = 0 with 0 votes is not a real rating)."""
    return df.drop_duplicates("id").query("vote_count >= @MIN_VOTES").reset_index(drop=True)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw TMDB columns -> model features. Everything it learns (languages, caps) comes from train data only."""

    def __init__(self, top_langs=8, clip_q=(0.01, 0.99)):
        self.top_langs = top_langs
        self.clip_q = clip_q

    @staticmethod
    def _logs(X):
        pop = pd.to_numeric(X["popularity"], errors="coerce").clip(lower=0)
        vc = pd.to_numeric(X["vote_count"], errors="coerce").clip(lower=0)
        return pd.DataFrame({"log_popularity": np.log1p(pop), "log_vote_count": np.log1p(vc)})

    def fit(self, X, y=None):
        self.langs_ = X["original_language"].value_counts().head(self.top_langs).index.tolist()
        logs = self._logs(X)
        self.caps_ = {c: tuple(logs[c].quantile(self.clip_q)) for c in logs}  # outlier caps (winsorizing)
        return self

    def transform(self, X):
        out = self._logs(X)
        for c, (lo, hi) in self.caps_.items():
            out[c] = out[c].clip(lo, hi)
        d = pd.to_datetime(X["release_date"], errors="coerce")  # bad dates -> NaT -> imputed later
        out["release_year"] = d.dt.year.clip(1950, 2030)
        out["release_month"] = d.dt.month
        ov = X["overview"].fillna("").astype(str)
        out["overview_words"] = ov.str.split().str.len().clip(upper=150)
        out["title_words"] = X["title"].fillna("").astype(str).str.split().str.len().clip(upper=15)
        out["has_overview"] = (ov.str.len() > 0).astype(int)
        out["has_date"] = d.notna().astype(int)
        lang = X["original_language"]
        out["language"] = lang.where(lang.isin(self.langs_), "other").fillna("other")  # unseen language -> other
        out[TEXT_COL] = ov
        return out[NUM_COLS + CAT_COLS + [TEXT_COL]]


def build_pipeline(reg, scale=False, svd_components=30):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    prep = ColumnTransformer([
        ("num", Pipeline(num), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("txt", Pipeline([("tfidf", TfidfVectorizer(max_features=5000, stop_words="english", min_df=3, ngram_range=(1, 2))),
                          ("svd", TruncatedSVD(svd_components, random_state=0))]), TEXT_COL),
    ])
    return Pipeline([("feat", FeatureBuilder()), ("prep", prep), ("reg", reg)])
