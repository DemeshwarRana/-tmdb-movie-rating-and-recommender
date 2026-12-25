import pandas as pd, pytest
from fastapi.testclient import TestClient
from predict import predict_rating
from app import app

BASE = dict(title="Hero", original_language="en", overview="A hero saves the world.", popularity=25.0, release_date="2025-06-01", vote_count=800)

def row(**kw): return pd.DataFrame([{**BASE, **kw}])

def test_normal(): assert 0 <= predict_rating(row())[0] <= 10
def test_missing_overview_and_date(): assert 0 <= predict_rating(row(overview=None, release_date=None))[0] <= 10
def test_bad_date(): assert 0 <= predict_rating(row(release_date="not a date"))[0] <= 10
def test_unseen_language(): assert 0 <= predict_rating(row(original_language="xx"))[0] <= 10
def test_extreme_outlier(): assert 0 <= predict_rating(row(popularity=1e7, vote_count=10**9))[0] <= 10
def test_zero_values(): assert 0 <= predict_rating(row(popularity=0, vote_count=0))[0] <= 10
def test_batch_order(): assert len(predict_rating(pd.concat([row(), row(popularity=1)]))) == 2
def test_missing_column():
    with pytest.raises(ValueError): predict_rating(row().drop(columns=["title"]))

def test_api():
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok"}
        r = c.post("/predict", json=[{"popularity": 25, "vote_count": 800, "overview": "x"}])
        assert r.status_code == 200 and 0 <= r.json()["predictions"][0] <= 10
        assert c.post("/predict", json=[{"popularity": -5, "vote_count": 1}]).status_code == 422
