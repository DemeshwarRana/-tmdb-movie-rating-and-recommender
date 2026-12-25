"""Prediction module.  CLI: python predict.py movies.csv   |   import: from predict import predict_rating"""
import json, logging, sys
from functools import lru_cache
from pathlib import Path
import joblib, pandas as pd
from movie_features import RAW_COLS

HERE = Path(__file__).parent
log = logging.getLogger("movie_model")


@lru_cache(maxsize=1)
def load_model():
    """Load once, and warn if library versions differ from training (pickles can break across versions)."""
    import sklearn
    model = joblib.load(HERE / "movie_rating_model.joblib")
    card_path = HERE / "model_card.json"
    if card_path.exists():
        trained = json.loads(card_path.read_text())["versions"]["sklearn"]
        if trained != sklearn.__version__:
            log.warning("sklearn %s now, model trained with %s", sklearn.__version__, trained)
    return model


def predict_rating(df: pd.DataFrame):
    """DataFrame with RAW_COLS (extra cols ignored; missing values OK) -> ratings clipped to 0-10."""
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty:
        return []
    return load_model().predict(df[RAW_COLS]).clip(0, 10).round(2)


if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1])
    d["predicted_vote_average"] = predict_rating(d)
    print(d[["title", "predicted_vote_average"]].to_string(index=False))
