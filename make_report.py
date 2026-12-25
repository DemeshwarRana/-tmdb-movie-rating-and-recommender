"""Builds report/Movie_Rating_Report.pdf from report/metrics.json (run diagnostics.py first)."""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, seaborn as sns, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from movie_features import DATA_CSV, clean_training_data, FeatureBuilder, NUM_COLS

M = json.load(open("report/metrics.json")); card = json.load(open("model_card.json")); F = "report/figs/"
raw = pd.read_csv(DATA_CSV); data = clean_training_data(raw); sns.set_theme(style="whitegrid")

# ---- extra EDA figures
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
sns.histplot(raw.vote_average, bins=40, ax=ax[0], color="#e74").set_title("Rating BEFORE cleaning\n(spike at 0 = unrated)")
sns.histplot(data.vote_average, bins=40, kde=True, ax=ax[1], color="#4a9").set_title("Rating AFTER cleaning")
sns.scatterplot(data=raw, x="vote_count", y="vote_average", alpha=.25, s=10, ax=ax[2]).set_title("Few votes = unreliable rating"); ax[2].set_xscale("symlog")
plt.tight_layout(); plt.savefig(F + "eda_target.png", dpi=130); plt.close()
fig, ax = plt.subplots(2, 2, figsize=(10, 4.8))
for j, c in enumerate(["popularity", "vote_count"]):
    sns.boxplot(x=data[c], ax=ax[0, j], color="#e98").set_title(f"{c}  (raw, skew {data[c].skew():.1f})")
    sns.boxplot(x=np.log1p(data[c]), ax=ax[1, j], color="#8c9").set_title(f"log1p({c})  (skew {np.log1p(data[c]).skew():.1f})")
plt.tight_layout(); plt.savefig(F + "eda_outliers.png", dpi=130); plt.close()
feats = FeatureBuilder().fit(data).transform(data)
plt.figure(figsize=(6.5, 5)); sns.heatmap(feats[NUM_COLS].assign(vote_average=data.vote_average).corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 7})
plt.title("Spearman correlation of engineered features"); plt.tight_layout(); plt.savefig(F + "eda_corr.png", dpi=130); plt.close()
cv = pd.Series(card["cv_rmse_all_models"]).sort_values(); fig, ax = plt.subplots(figsize=(6, 2.8)); cv.plot.barh(ax=ax, color="#58a"); ax.set_xlim(.65, .78); ax.invert_yaxis(); ax.set_title("5-fold CV RMSE by model (lower = better)")
plt.tight_layout(); plt.savefig(F + "models.png", dpi=130); plt.close()

# ---- document helpers
ss = getSampleStyleSheet(); B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, textColor=colors.HexColor("#1f3b63"), spaceBefore=6)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, textColor=colors.HexColor("#2d5a8c"))
WHY = ParagraphStyle("why", parent=B, backColor=colors.HexColor("#eef5fb"), borderPadding=5, leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=9)
S = ParagraphStyle("s", parent=B, fontSize=8, leading=10)
P = lambda t, s=B: Paragraph(t, s); W = 17 * cm
def img(f, w=W):
    from PIL import Image as PI; a, b = PI.open(F + f).size; return Image(F + f, width=w, height=w * b / a)
def table(rows, widths=None, head=True):
    t = Table([[Paragraph(str(c), S) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), .3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    if head: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe7f3"))]
    t.setStyle(TableStyle(st)); return t
why = lambda t: P("<b>Why:</b> " + t, WHY)

t, tr = M["test"], {r["model"]: r for r in M["train_vs_test"]}; ours = tr["XGBoost tuned (ours)"]; lo = M["loss_tuned (ours)"]; lg = M["loss_overgrown"]; rc = M["recommender"]
E = []
E += [P("Movie Rating Prediction &amp; Recommendation", ParagraphStyle("t", parent=ss["Title"], fontSize=22, textColor=colors.HexColor("#1f3b63"))),
      P("TMDB trending-movies dataset: what we did, why we did it, how well it works, and what data would improve it", ss["Italic"]), Spacer(1, 8)]
E += [P("1. Summary", H1), table([["Item", "Result"],
      ["Task", "Predict a movie's TMDB rating (<i>vote_average</i>, 0-10) from title, language, overview, popularity, release date, vote count. Plus a content-based movie recommender."],
      ["Data", f"{len(raw):,} movies; {len(data):,} usable after cleaning (unrated / &lt;10 votes removed)."],
      ["Best model", f"XGBoost (won 5-fold CV against Ridge, Random Forest, HistGradientBoosting), tuned by randomized search."],
      ["Test accuracy", f"MAE <b>{t['MAE']:.2f}</b> rating points, RMSE <b>{t['RMSE']:.3f}</b>, R<super>2</super> <b>{t['R2']:.2f}</b>. Predicting the average for everyone gives RMSE {M['baseline_RMSE']:.3f}, so the model is ~{(1-t['RMSE']/M['baseline_RMSE'])*100:.0f}% better."],
      ["Overfitting?", f"Mild. Train RMSE {ours['train_RMSE']:.3f} vs test {ours['test_RMSE']:.3f} (gap {ours['gap_RMSE']:.3f}); validation loss still falling at the last round; 5 CV folds agree ({min(M['cv_rmse_folds']):.2f}-{max(M['cv_rmse_folds']):.2f}). An over-grown model, shown for contrast, memorises (train RMSE 0.00)."],
      ["Main limitation", "The data describes <i>popularity</i>, not <i>quality</i>. No genre, cast, director, budget or runtime, so R<super>2</super> is capped around 0.3. Section 8 lists what to add."]],
      [3.2 * cm, 13.8 * cm])]

E += [P("2. The dataset and the problems in it", H1),
      P("Columns: id, title, original_title, original_language, overview, adult, popularity, release_date, vote_average (<b>target</b>), vote_count. 'adult' is constant (all False) and ids / original_title carry no signal, so they are not used."),
      table([["Problem found", "Evidence", "Fix", "Why"],
             ["Unrated movies stored as rating 0", f"{(raw.vote_average==0).sum():,} rows with rating 0; {(raw.vote_count==0).sum():,} have 0 votes", "Drop them", "0 here means 'nobody voted', not 'terrible'. Keeping them teaches the model a false rule (new movie = 0)."],
             ["Ratings from very few votes", "10.0 average from 1 vote exists", "Keep vote_count &gt;= 10", "Average of 1-9 votes is mostly luck. Noise in the target cannot be learned, only memorised."],
             ["Outliers / heavy skew", f"popularity skew {data.popularity.skew():.1f}, vote_count skew {data.vote_count.skew():.1f}; ~6% / 9% IQR outliers", "log1p, then cap at 1st/99th percentile", "A few blockbusters (40,000 votes) would dominate scaling and linear models. Log makes gaps proportional (100 vs 200 votes matters like 10,000 vs 20,000). Capping limits the leverage of extreme values. Outliers are real movies, so they are shrunk, not deleted."],
             ["Missing overview (3.5%), release date (5%)", "NaN", "Fill with empty text / median, plus has_overview, has_date flags", "Models cannot take NaN. The flag keeps the fact that it was missing, which can itself be informative."],
             ["71 languages", "en = 61%, long tail of rare ones", "Keep top 8, rest = 'other'", "Rare categories have too few rows to learn; it also makes unseen languages safe in production."],
             ["Duplicates", "0 duplicate rows / ids", "drop_duplicates('id') as a guard", "Cheap safety for future data pulls."],
             ["Leakage risk", "Original notebook cleaned before splitting", "All learned steps inside one Pipeline", "Anything computed on all data (caps, imputer values, language list, TF-IDF vocabulary) leaks test info and makes scores too optimistic."]],
            [3.4 * cm, 3.6 * cm, 3.6 * cm, 6.4 * cm]), Spacer(1, 6), img("eda_target.png"), P("<b>Figure 1.</b> Left: the false zeros. Middle: target after cleaning (roughly bell-shaped, centred near 6.8). Right: ratings with few votes are scattered; they stabilise as votes grow.", S),
      img("eda_outliers.png", 14 * cm), P("<b>Figure 2.</b> Boxplots before / after log1p. Skew falls from ~10 to ~0.", S)]

E += [PageBreak(), P("3. Features and why (including TF-IDF)", H1), table([["Feature", "How built", "Why it helps"],
      ["log_popularity, log_vote_count", "log1p, capped", "Strongest signals. Heavily voted movies have more reliable averages, and widely seen movies tend to differ in rating from obscure ones."],
      ["release_year, release_month", "from release_date", "Older movies that are still watched are probably survivors (rated higher); possible season/year trends. Importance shows it is a mid-strength signal."],
      ["language (top 8 + other)", "one-hot", "Audience and rating habits differ by language/region."],
      ["overview_words, title_words, has_overview, has_date", "counts / flags", "Cheap proxies for how much metadata a movie has (obscure films have less)."],
      ["Overview text, 30 numbers", "TF-IDF then SVD", "See below."]], [4.5 * cm, 3.5 * cm, 9 * cm]), Spacer(1, 6),
      P("<b>What is TF-IDF?</b> Models need numbers, not sentences. TF-IDF scores every word in every overview as <i>term frequency x inverse document frequency</i>: a word counts more when it appears often in <i>this</i> overview (TF) but in <i>few</i> other overviews (IDF). So 'the' and 'movie' get ~0, while 'heist', 'vampire', 'orphan' get high scores. Simple counting would let common words dominate."),
      P("<b>Settings:</b> English stop-words removed; 1-2 word phrases ('serial killer'); words must appear in at least 3 movies (ignores typos/names); top 5,000 terms. <b>SVD</b> then compresses 5,000 columns into 30 'topic' numbers. This avoids feeding thousands of sparse columns to a tree model with ~4,000 rows (overfitting) and merges synonyms into topics."),
      why("overviews carry theme information (war, romance, kids, horror) that the numeric columns lack. The same TF-IDF vectors are also what the recommender uses to find similar plots."),
      P(f"<b>Honest result:</b> removing the text lowers accuracy only slightly (test RMSE {M['ablation_rmse']['without overview text']} vs {M['ablation_rmse']['all features']}). Short, generic overviews hold little quality information; section 8 explains what works better."),
      img("eda_corr.png", 10.5 * cm), P("<b>Figure 3.</b> Popularity and vote count correlate strongly with each other (~0.8) and moderately with rating. Tree models cope with this correlation; Ridge is less stable with it.", S)]

E += [PageBreak(), P("4. Model choice and why", H1),
      P("Four models were compared with the <b>same</b> preprocessing and 5-fold cross-validation on the training set only (the 20% test set stays locked):"),
      table([["Model", "Idea", "CV RMSE"]] + [[n, d, f"{card['cv_rmse_all_models'][n]:.3f}"] for n, d in
             [("Ridge", "Linear baseline with L2 penalty. Simple, hard to overfit, but only straight-line effects."), ("RandomForest", "Many independent deep trees averaged. Robust, little tuning."),
              ("HistGradBoosting", "Trees built one after another, each fixing earlier errors (fast, scikit-learn)."), ("XGBoost", "Boosted trees with regularisation, shrinkage, row/column subsampling.")]], [3.5 * cm, 10.5 * cm, 3 * cm]),
      img("models.png", 10 * cm),
      why("Rating depends non-linearly on popularity, votes and date (e.g. flat then rising), which trees capture and Ridge cannot. XGBoost's built-in regularisation (shallow depth, min_child_weight, subsampling) suits a small noisy dataset, and it won CV. All four are close (0.710-0.735), so the data, not the algorithm, is the bottleneck."),
      P(f"<b>Tuning:</b> randomized search over depth, learning rate, trees, min_child_weight (15 combos x 5 folds). Chosen: {card['best_params']}. Shallow trees (depth 3) with a slow learning rate is the regularised, anti-overfitting choice.")]

E += [PageBreak(), P("5. Overfitting, loss and validation checks", H1),
      P("Overfitting means the model memorises training rows and fails on new ones. We checked it five ways."),
      table([["Model", "Train RMSE", "Test RMSE", "Gap", "Train R2", "Test R2", "Verdict"]] + [[r["model"], r["train_RMSE"], r["test_RMSE"], r["gap_RMSE"], r["train_R2"], r["test_R2"],
             "Underfits slightly (too simple)" if r["gap_RMSE"] < .02 else ("<b>Healthy: small gap</b>" if r["gap_RMSE"] < .15 else "<b>Overfits badly</b>")] for r in M["train_vs_test"]],
            [5 * cm, 1.8 * cm, 1.8 * cm, 1.4 * cm, 1.6 * cm, 1.6 * cm, 3.8 * cm]), Spacer(1, 4), img("fit_gap.png", 10 * cm),
      P(f"<b>Check 1 - train vs test:</b> our model is {ours['gap_RMSE']:.3f} RMSE better on training data than on test, an acceptable gap for boosted trees. The over-grown model (depth 12, 1,500 trees) hits <b>0.000</b> train error and 0.714 test error: the textbook overfit, and worse on test than ours despite being far more complex."),
      img("loss_curve.png"),
      P(f"<b>Check 2 - loss curves</b> (validation split taken from training data, test untouched). Ours: train loss {lo['final_train']:.3f}, validation {lo['final_val']:.3f}, validation still decreasing at round {lo['rounds']} so training stopped before overfitting began. Overgrown: validation bottoms out at round {lg['best_round']} ({lg['best_val']:.3f}) then stays flat while train loss collapses to 0, which means everything after is memorisation."),
      img("learning_curve.png", 9 * cm),
      P(f"<b>Check 3 - learning curve:</b> validation error {M['learning_curve']['val'][0]} with {M['learning_curve']['sizes'][0]} rows falls to {M['learning_curve']['val'][-1]} with {M['learning_curve']['sizes'][-1]}, and flattens at the end. The train/validation gap remains (variance), so <b>more rows help only a little</b>; more informative <i>columns</i> would help much more."),
      P(f"<b>Check 4 - stability:</b> CV RMSE per fold {M['cv_rmse_folds']}; R2 per fold {M['cv_r2_folds']}. Test RMSE {t['RMSE']:.3f} sits inside this range, so the test score is not a lucky split. <b>Check 5 - leakage:</b> every learned step is inside the Pipeline and fit on training folds only."),
      P("<b>Loss function:</b> models minimise squared error (RMSE is its square root). RMSE punishes big misses; MAE is the typical miss in rating points and is easier to explain.")]

E += [P("6. Where the model is wrong", H1), img("errors.png"),
      P(f"<b>Regression to the mean:</b> bad movies are predicted too high (true &lt;5: average error {M['bias_by_rating']['<5']:+.1f}) and great ones too low (true 8+: {M['bias_by_rating']['8+']:+.1f}). Without quality signals the safest guess is near the average. <b>Noise:</b> RMSE is {M['rmse_by_votes']['10-50']} for movies with 10-50 votes but {M['rmse_by_votes']['5k+']} with 5,000+, because small-sample ratings are random; this is irreducible error. Overall the model is unbiased (residuals centred on 0)."),
      img("importance.png", 9 * cm), img("ablation.png", 9 * cm),
      P(f"<b>What drives predictions:</b> vote_count, language and popularity matter most (permutation importance); removing popularity &amp; votes hurts most (RMSE {M['ablation_rmse']['without popularity & votes']}), then language ({M['ablation_rmse']['without language']}) and release date ({M['ablation_rmse']['without release date']}). Text adds little (0.006).")]

E += [P("7. Recommendation", H1),
      P("<b>Yes, the pipeline can recommend.</b> <font face='Courier'>recommend.py</font> is a <i>content-based</i> recommender built on the same TF-IDF idea: each movie's title + overview becomes a TF-IDF vector; <b>cosine similarity</b> (angle between vectors) says how alike two plots are. The final score is <b>75% plot similarity + 25% rating quality</b>, so results are similar <i>and</i> well rated (minimum rating 6.0, configurable)."),
      P("<font face='Courier'>Recommender().similar_to('The Lion King')</font> or <font face='Courier'>.from_description('a detective hunts a serial killer')</font>. The rating model is a separate tool (it is not part of the ranking): it predicts the rating for a movie from its metadata, and only for movies that already have some votes."),
      why("content-based needs no user history, which this dataset does not have (no user-movie ratings), so collaborative filtering is impossible here."),
      P("<b>What it returns and why it is not personal.</b> The list is the movies whose plot text is closest to the title or description you give. Everyone who enters 'The Lion King' gets the same list: it knows the movie, not the person. It also does not use the rating model, because every catalog movie already has a real rating. Personal recommendation needs information about the person, which this data does not contain."),
      P("<b>Making it personal.</b> <font face='Courier'>for_user(liked, disliked)</font> averages the text vectors of the movies a user liked (minus half the disliked ones) and returns the nearest movies. It works now from a list of titles. For stronger results: (1) <b>now</b>, collect liked/disliked titles; (2) <b>for experiments</b>, use MovieLens (free, millions of user ratings) for collaborative filtering; (3) <b>after publishing</b>, store ratings users give in the app; new users have no history (cold start), so begin with the content-based method and blend in collaborative filtering as ratings accumulate.")]
for title in ["The Lion King", "Dune"]:
    r = pd.DataFrame(M["examples"][title])[["title", "release_date", "vote_average", "similarity"]]
    E += [P(f"<b>Example: because you liked '{title}'</b>", B), table([["Recommended", "Released", "Rating", "Similarity"]] + [[a, b, f"{c:.1f}", f"{d:.2f}"] for a, b, c, d in r.values], [8 * cm, 3 * cm, 2.5 * cm, 3 * cm])]
E += [Spacer(1, 6), P(f"<b>How good is it? (honest check, 400 random movies):</b> top-5 neighbours share the movie's language {rc['same_language_top5']:.0%} of the time vs {rc['random_same_language']:.0%} by chance, and neighbour ratings correlate only {rc['rating_corr_with_neighbours']:.2f} with the movie's own rating. Sequels and franchises are found well (Lion King -> Lion King II, Mufasa) but themes can drift (Inception has no close text match). There is no ground truth for 'good recommendation' in this data, so these are sanity checks, not accuracy. Genres and cast would raise quality the most.")]

E += [PageBreak(), P("8. What data would improve the results", H1), table([["Missing data", "Why it would help", "Where to get it"],
      ["<b>Genres</b>", "Single biggest gap. Genre typically sets the base rating level (e.g. documentaries and animation tend to rate higher than horror) and makes recommendations far better.", "TMDB /movie/{id} genres"],
      ["<b>Cast, director, writer</b>", "Director track record and star power are classic quality predictors; enables 'same director' recommendations.", "TMDB /movie/{id}/credits"],
      ["Budget, revenue, runtime", "Runtime and budget correlate with production quality and audience; revenue shows reach.", "TMDB /movie/{id}"],
      ["Keywords, collection / franchise, production company", "Franchise membership and studios carry strong priors; keywords are cleaner than free text.", "TMDB keywords, collection"],
      ["Content rating, certification, countries", "Audience size and taste.", "TMDB release_dates"],
      ["Rating distribution (count per star), time of ratings", "Lets you weight or de-noise the average, and detect review bombing.", "IMDb / TMDB (limited)"],
      ["User-movie ratings (MovieLens etc.)", "Needed for true personalised recommendation (collaborative filtering); 'users who liked A also liked B'.", "MovieLens, own app logs"],
      ["Better text", "Replace TF-IDF by sentence embeddings (e.g. MiniLM) of overview + tagline; richer overviews/tagline.", "sentence-transformers, TMDB tagline"],
      ["More rows", "Learning curve flattens, so modest gain; but more rows reduce variance and allow deeper models.", "Pull popular + top-rated + by-year lists, not only 'trending'"],
      ["Less biased sample", "'Trending' skews to current hits; including old and low-profile films makes the model generalise.", "TMDB discover endpoint"]],
      [4 * cm, 9 * cm, 4 * cm]),
      P("Expected effect: genres + director + budget/runtime are likely to move R<super>2</super> clearly above 0.33 (a reasonable target is 0.45-0.55; this is an estimate, not measured here). Rating prediction from metadata alone has a ceiling because taste is subjective."),
      P("9. Production readiness", H1), table([["Practice", "Where"], ["No leakage; raw input to prediction in one saved Pipeline", "movie_features.py, movie_rating_model.joblib"], ["Reproducible training, fixed seeds, model card with metrics and library versions", "train.py, model_card.json"],
      ["Input validation, safe handling of missing / bad / unseen values, outputs clipped to 0-10", "predict.py"], ["REST API with schema validation", "app.py (/predict, /health)"], ["Automated tests (9) incl. outliers and API", "test_pipeline.py"],
      ["Overfitting and error diagnostics, recommender checks", "diagnostics.py, make_report.py"], ["Recommender", "recommend.py"]], [11 * cm, 6 * cm]),
      P("<b>Operate:</b> retrain periodically (popularity drifts), monitor the share of predictions for movies with &lt;10 votes (outside training scope), pin library versions. <b>Do not</b> use the model to judge brand-new unrated movies: it was trained only on movies with at least 10 votes.")]

SG = json.load(open("report/significance.json"))
E += [PageBreak(), P("10. Discussion", H1),
      P(f"<b>Model comparison.</b> The four models are close (CV RMSE 0.710-0.735). XGBoost is best. A bootstrap of the test set (2,000 resamples) shows it beats Ridge by {SG['ridge-xgb'][0]} RMSE (95% interval {SG['ridge-xgb'][1]} to {SG['ridge-xgb'][2]}) and the mean baseline by {SG['mean-xgb'][0]} ({SG['mean-xgb'][1]} to {SG['mean-xgb'][2]}). Both intervals exclude zero, so the wins are real, but the gain over Ridge is small: the data limits the result more than the algorithm."),
      P("<b>Drivers.</b> Vote count, language and popularity matter most; removing popularity and votes raises RMSE to 0.804. Overview text adds only about 0.006."),
      P("<b>Ridge vs XGBoost.</b> Ridge: train 0.725, test 0.722 (no gap, but both high, so it underfits because it can only draw straight lines). XGBoost: train 0.613, test 0.692 (small gap, lower test error). Test error decides, so XGBoost wins; a small gap alone does not mean a good model."),
      P("<b>Errors.</b> The model regresses to the mean (bad movies too high, great movies too low) and is least accurate where ratings come from few votes. This is mostly noise in the target, not a modelling fault."),
      P("<b>Recommender.</b> Works for sequels and franchises; drifts otherwise because it sees only plot text."),
      P("11. Limitations", H1)]
for item in ["<b>Missing information.</b> No genre, cast, director, budget or runtime, so R<super>2</super> is capped near 0.33.",
          "<b>Sampling bias.</b> Only 'trending' movies at one moment in time; older and obscure films are under-represented.",
          "<b>Not a forecaster.</b> vote_count and popularity are consequences of a movie's success, so the model estimates a rating from engagement; it cannot predict a movie's rating before release, and it was trained only on movies with at least 10 votes.",
          "<b>Noisy target.</b> Averages come from self-selected voters; low-vote averages are mostly luck, an error no model can remove.",
          f"<b>Small data, one split.</b> 4,918 movies and one random 80/20 split. The bootstrap interval for test RMSE is wide ({SG['xgb'][1]} to {SG['xgb'][2]}). A time-based split was not tested.",
          "<b>Text features.</b> TF-IDF uses English stop-words, so non-English overviews are handled poorly; embeddings would likely do better.",
          "<b>Recommender evaluation.</b> No user ratings exist, so only proxy checks were possible; real satisfaction was not measured.",
          "<b>Operations.</b> Popularity drifts, so retraining is needed; the API has no authentication, rate limiting or monitoring."]:
    E.append(P("- " + item))
E += [P("12. Conclusion and verdict", H1),
      P(f"We built a leak-free pipeline: clean the target, treat outliers by log and capping, add TF-IDF text features, compare four models with cross-validation, tune the best, check overfitting, then save and serve it. XGBoost reached <b>test MAE {t['MAE']:.2f}, RMSE {t['RMSE']:.3f}, R<super>2</super> {t['R2']:.2f}</b>, against RMSE {M['baseline_RMSE']:.3f} for always predicting the average."),
      table([["Question", "Verdict", "Evidence"],
             ["Best of the models tested?", "<b>Yes</b>", "Lowest CV and test error; bootstrap interval vs Ridge excludes 0."],
             ["Pipeline sound?", "<b>Yes</b>", "No leakage, mild overfitting, stable across folds, edge cases tested."],
             ["Accurate enough?", "<b>Moderate</b>", "About 0.5 rating points off; fine for rough estimates, weak for single movies (R<super>2</super> 0.33)."],
             ["Needs improvement?", "<b>Yes: the data, not the model</b>", "All four models land within 0.025 RMSE of each other."]], [4.5 * cm, 3.5 * cm, 9 * cm]),
      P("<b>Priority improvements:</b> (1) add genres, director/cast, budget, runtime and franchise from the TMDB API; (2) sentence embeddings for the overview; (3) a wider sample than trending movies; (4) time-based validation and drift monitoring; (5) user-rating data (e.g. MovieLens) for real recommendation quality.", WHY)]

def foot(c, d): c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey); c.drawString(2 * cm, 1.1 * cm, "Movie rating prediction and recommendation - TMDB"); c.drawRightString(19 * cm, 1.1 * cm, f"Page {d.page}"); c.restoreState()
SimpleDocTemplate("report/Movie_Rating_Report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.8 * cm, title="Movie Rating Prediction and Recommendation").build(E, onFirstPage=foot, onLaterPages=foot)
print("done")
