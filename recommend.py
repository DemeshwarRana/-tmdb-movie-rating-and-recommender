"""Content-based movie recommender (overview text similarity + rating quality).
   python recommend.py "Inception"        |     from recommend import Recommender
Uses catalog.csv (cleaned data saved next to this file). Rating shown = real TMDB rating; 'model_pred' = our model's estimate."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from movie_features import DATA_CSV, clean_training_data

HERE = Path(__file__).parent


class Recommender:
    def __init__(self, catalog=None, w_sim=0.75):
        if catalog is None:
            p = HERE / "catalog.csv"
            if not p.exists():  # build once from the raw csv
                clean_training_data(pd.read_csv(DATA_CSV)).to_csv(p, index=False)
            catalog = pd.read_csv(p)
        self.df = catalog.dropna(subset=["overview"]).drop_duplicates("title").reset_index(drop=True)
        self.w_sim = w_sim  # weight of text similarity vs rating quality
        self.tfidf = TfidfVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
        self.M = self.tfidf.fit_transform(self.df["title"] + ". " + self.df["overview"])

    def _rank(self, sims, n, min_rating, exclude=None):
        d = self.df.assign(similarity=sims)
        d["score"] = self.w_sim * d["similarity"] / max(d["similarity"].max(), 1e-9) + (1 - self.w_sim) * d["vote_average"] / 10
        d = d[d.vote_average >= min_rating]
        if exclude is not None:
            d = d.drop(index=exclude)
        return d.sort_values("score", ascending=False).head(n)[["title", "original_language", "release_date", "vote_average", "vote_count", "similarity", "score"]].round(3)

    def similar_to(self, title, n=5, min_rating=6.0):
        m = self.df[self.df.title.str.lower() == title.lower()]
        if m.empty:
            m = self.df[self.df.title.str.contains(title, case=False, regex=False)].sort_values("vote_count", ascending=False)
        if m.empty:
            raise KeyError(f"'{title}' not in catalog (needs >= 10 votes)")
        i = m.index[0]
        return self._rank(linear_kernel(self.M[i], self.M).ravel(), n, min_rating, exclude=i)

    def _idx(self, title):
        m = self.df[self.df.title.str.lower() == title.lower()]
        if m.empty:
            m = self.df[self.df.title.str.contains(title, case=False, regex=False)].sort_values("vote_count", ascending=False)
        if m.empty:
            raise KeyError(f"'{title}' not in catalog (needs >= 10 votes)")
        return m.index[0]

    def for_user(self, liked, disliked=(), n=5, min_rating=6.0):
        """PERSONAL recommendations from the user's own taste: movies they liked pull results toward similar plots,
        movies they disliked push away. Needs only a list of titles, no big user database."""
        import numpy as np
        L = [self._idx(t) for t in liked]; D = [self._idx(t) for t in disliked]
        profile = np.asarray(self.M[L].mean(axis=0))
        if D:
            profile = profile - 0.5 * np.asarray(self.M[D].mean(axis=0))
        return self._rank(linear_kernel(profile, self.M).ravel(), n, min_rating, exclude=L + D)

    def from_description(self, text, n=5, min_rating=6.0):
        return self._rank(linear_kernel(self.tfidf.transform([text]), self.M).ravel(), n, min_rating)


if __name__ == "__main__":
    print(Recommender().similar_to(" ".join(sys.argv[1:]) or "Inception").to_string(index=False))
