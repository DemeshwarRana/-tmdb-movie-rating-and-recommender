# TMDB Movie Rating Prediction & Recommender

End-to-end machine-learning pipeline that **predicts a movie's TMDB rating** (`vote_average`, 0-10) and **recommends similar movies**, built on the TMDB trending-movies dataset. It covers data cleaning, outlier handling, text features (TF-IDF), model comparison, tuning, overfitting diagnostics, a prediction API, tests and a written report.

> **Main file:** [`movie_recommendation_pipeline.ipynb`](movie_recommendation_pipeline.ipynb) - the full walkthrough with a "why" for every step.
> **Report:** [`report/Movie_Rating_Report.pdf`](report/Movie_Rating_Report.pdf) (10 pages: data problems, TF-IDF, model choice, overfitting checks, recommender, what data would improve it).

## Results (held-out 20% test set)

| Model | 5-fold CV RMSE |
|---|---|
| **XGBoost (best, tuned)** | **0.710** |
| RandomForest | 0.719 |
| HistGradientBoosting | 0.719 |
| Ridge (baseline) | 0.735 |

| Final XGBoost on test | Value |
|---|---|
| MAE | 0.52 rating points |
| RMSE | 0.692 (always predicting the mean: 0.845) |
| R² | 0.33 |

- XGBoost beats Ridge by 0.031 RMSE (bootstrap 95% interval 0.017 to 0.044) and the mean baseline by 0.153 (0.126 to 0.180).
- **Overfitting is mild:** train RMSE 0.613 vs test 0.692; validation loss still falling at the last round; CV folds agree (0.68-0.73). A deliberately overgrown model reaches train RMSE 0.000 and is *worse* on test (0.714).
- Moderate accuracy: about 0.5 rating points off. The data has no genre, cast, director or budget, which caps R².

## What the pipeline does

| Problem in the data | Fix | Why |
|---|---|---|
| `vote_average = 0` for movies with 0 votes | drop them | 0 means "unrated", not a real rating |
| ratings from fewer than 10 votes | keep `vote_count >= 10` | tiny samples are noise |
| skewed `popularity` / `vote_count` with outliers | `log1p` + cap at 1st/99th percentile | stops a few blockbusters dominating |
| missing overview / release date | impute + `has_overview` / `has_date` flags | models cannot take NaN; missingness can be informative |
| 71 languages | top 8, rest `other` | rare categories are too sparse; handles unseen languages |
| cleaning before splitting | everything learned lives inside one `Pipeline` | prevents train/test leakage |

**Features:** log popularity and votes, release year/month, language, word counts, and the overview text as **TF-IDF -> SVD (30 components)**. TF-IDF scores words that are frequent in one overview but rare overall; SVD compresses thousands of columns into 30 topics so a tree model with about 4,000 rows does not overfit. (Honest finding: text adds only about 0.006 RMSE.)

## Recommenders

- **`recommend.py` - content-based:** movies with similar plot text (TF-IDF + cosine similarity), ranked 75% similarity + 25% rating. `similar_to("The Lion King")`, `from_description("a detective hunts a serial killer")`.
- **Not personal by default:** everyone gets the same list for the same title. **`for_user(liked, disliked)`** builds a taste profile from the titles *you* like and dislike.
- **`collab.py` - collaborative filtering (ALS matrix factorisation) on MovieLens ratings,** for "people with your taste also liked...". **Status: verified only on synthetic data so far; it has not yet been evaluated on real MovieLens ratings.** Run `python collab.py` after downloading the data to get real numbers.
- Recommender checks are proxies only (there are no user ratings in the TMDB file): top-5 neighbours share a movie's language 57% of the time vs 49% by chance.

## Quick start

```bash
pip install -r requirements.txt            # plus: pytest httpx matplotlib seaborn nbconvert reportlab (dev)
# put tmdb_trending_movies.csv in data/  (see "Data")
python train.py                            # compare, tune, evaluate, save model + model_card.json
python predict.py movies.csv               # batch predictions
uvicorn app:app --port 8000                # API, docs at /docs
python recommend.py "The Lion King"        # recommendations
python -m pytest                           # 9 tests (edge cases + API)
python diagnostics.py && python make_report.py   # diagnostics + PDF report
```

API example:
```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '[{"title":"Hero","original_language":"en","overview":"A hero saves the world.","popularity":25,"release_date":"2025-06-01","vote_count":800}]'
```

## Files

| File | Purpose |
|---|---|
| `movie_recommendation_pipeline.ipynb` | Explained walkthrough with charts |
| `movie_features.py` | Feature engineering + pipeline builder (single source of truth) |
| `train.py` | Reproducible training; writes `movie_rating_model.joblib`, `model_card.json` |
| `predict.py`, `app.py` | Validated batch prediction; FastAPI service |
| `recommend.py`, `collab.py` | Content-based and collaborative recommenders |
| `diagnostics.py`, `significance.py`, `make_report.py` | Overfitting/error analysis, bootstrap significance, PDF report |
| `test_pipeline.py` | Tests: missing values, bad dates, unseen language, extreme outliers, API |
| `report/` | PDF report, figures, metrics |

## Data (not included)

The datasets are **not** redistributed here (TMDB / MovieLens terms).
- Put `tmdb_trending_movies.csv` (TMDB trending movies export with `id, title, original_language, overview, popularity, release_date, vote_average, vote_count`) in `data/`.
- Optional, for `collab.py`: download `ml-latest-small.zip` from https://grouplens.org/datasets/movielens/ and copy `ratings.csv`, `movies.csv`, `links.csv` into `data/movielens/`. MovieLens is licensed for research use only.
- `catalog.csv` is rebuilt automatically by `recommend.py`.

## Limitations

1. No genre, cast, director, budget or runtime, so R² is capped near 0.33.
2. Only "trending" movies at one point in time (sampling bias).
3. The model estimates a rating **from engagement** (votes, popularity); it cannot predict the rating of a movie before release, and it was trained only on movies with at least 10 votes.
4. Ratings are noisy, especially with few votes (RMSE 0.88 for 10-50 votes vs 0.47 for 5,000+).
5. Small data, one random split; the test RMSE 95% interval is wide (0.65 to 0.74). A time-based split was not tested.
6. TF-IDF uses English stop-words; sentence embeddings would likely handle other languages better.
7. The API has no authentication, rate limiting or monitoring. Popularity drifts, so the model needs periodic retraining.
8. The saved `.joblib` model is tied to scikit-learn 1.8.0 (`predict.py` warns on a mismatch). Only load pickles from sources you trust; you can regenerate it with `python train.py`.

## Next improvements

Add genres, director/cast, budget, runtime and franchise from the TMDB API (likely the biggest gain); use sentence embeddings for the overview; widen the sample beyond trending movies; time-based validation and drift monitoring; user-rating data (MovieLens) for real personalisation.
