"""REST API.   uvicorn app:app --port 8000      docs at http://localhost:8000/docs"""
from contextlib import asynccontextmanager
from typing import Optional
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from predict import load_model, predict_rating


@asynccontextmanager
async def lifespan(_):
    load_model()  # fail fast if the model file is broken
    yield


app = FastAPI(title="Movie rating predictor", lifespan=lifespan)


class Movie(BaseModel):
    title: str = ""
    original_language: str = "en"
    overview: Optional[str] = None
    popularity: float = Field(ge=0)
    release_date: Optional[str] = None
    vote_count: int = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(movies: list[Movie]):
    df = pd.DataFrame([m.model_dump() for m in movies])
    return {"predictions": [float(p) for p in predict_rating(df)]}
