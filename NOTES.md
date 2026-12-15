# GTA VI Review Sentiment: Learning Notes

My step-by-step notes, questions and key points for this project.
Repo: gta6-review-sentiment | Package: `gta_review_intelligence`

---

## Project at a glance

**Goal:** read a GTA VI Metacritic review and predict **negative / mixed / positive**.

```
review text → numbers (TF-IDF) → model → prediction
```

**Levels**
1. Classic ML: TF-IDF + sklearn (DONE)
2. Review-bomb detector: score vs text mismatch (NEXT)
3. Fine-tuned multilingual transformer (learn from zero first)

**Data:** 51,385 reviews, 5 columns: `platform`, `review_id`, `published_date`, `score` (0-10), `review_text`.

---

## Folder structure

```
gta-review-intelligence/
├── data/
│   ├── raw/          reviews.csv (never edit)
│   ├── interim/      reviews_en.csv (English only)
│   └── processed/    reviews_clean.csv
├── notebooks/        01_eda, 02_cleaning, 03_baseline_model
├── src/gta_review_intelligence/
│   ├── config.py     paths, seed, label rules
│   ├── data.py       clean_text, make_label
│   ├── train.py      rebuilds + saves the model
│   └── predict.py    loads model, predicts new reviews
├── models/           baseline_lr.joblib
├── reports/figures/
├── .gitignore        data/, models/, .venv/, __pycache__/, .ipynb_checkpoints/
├── pyproject.toml
└── README.md
```

Flow: `data/raw → cleaning → data/interim → features → model → models/ → evaluation`

---

## Setup (uv)

```powershell
uv init gta-review-intelligence
cd gta-review-intelligence
uv venv
uv add pandas numpy matplotlib seaborn scikit-learn joblib
uv add langdetect vaderSentiment
uv add --dev ipykernel
```

- Use VS Code notebooks: select the `.venv` kernel. `ipykernel` is enough, no `jupyter lab` needed.
- `uv remove --dev jupyter` removes the extra package.
- `uv sync` re-installs the project if an import fails.

**Q: Why do we select the `.venv` kernel and not the system Python?**
So the notebook uses the libraries installed for this project, not whatever is on the system.

---

## Level 1: Classic ML

### Step 1: Load the data
```python
df = pd.read_csv("../data/raw/reviews.csv")
```
- `../` means "go one folder up" (the notebook is inside `notebooks/`).
- Result: 51,385 rows, no missing values.

### Step 2: Score distribution
- `df["score"].value_counts().sort_index()` and `sns.countplot`.
- Scores are **U-shaped**: most are 0 (14,956) or 10 (18,097), few in the middle.

**Key point:** accuracy alone is a bad metric when classes are imbalanced. A model that always says the big class gets a high accuracy while learning nothing.

### Step 3: Duplicates
- `df.duplicated()` = 0 (checks ALL columns together).
- `df.duplicated(subset="review_id")` = 1,156 (checks only that column).

**Q: How can one be 0 and the other 1,156?**
`duplicated()` needs every column to match. The same `review_id` appeared twice but with a different `platform`, so no full-row copy exists.

**Q: How do we know the same `review_id` is the same person?**
We **inferred** it, the dataset page doesn't say. Evidence: the ID starts with `mc-profile-`, it is the same across platforms while the text differs (so it isn't made from the text), and it never repeats on the same platform (0 repeats), as expected for one account. Treat it as a safe assumption, not a proven fact.

**Q: Could two different people write the same words?**
Yes, but only for short reviews like "Trash". Different people would have different IDs anyway.

Numbers found:
| Check | Count |
|---|---|
| Same ID on same platform | 0 |
| IDs on both platforms | 1,156 |
| Same ID + same text | 543 |
| Same ID + same text but different score | 41 |

### Step 4: Drop duplicates and conflicts
```python
key = ["review_id", "review_text"]
n_scores = df.groupby(key)["score"].transform("nunique")
df = df[n_scores == 1]
df = df.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
```
- Removes the 41 conflicting people (same text, two scores) entirely, then keeps the first copy of each exact duplicate.
- 51,385 → **50,801** rows.

**Q: Don't we lose the person's opinion?**
No. We keep one copy, only the extra copy goes.

**Q: Why is dropping rows OK before the split, but imputer/scaler must be fitted on train only?**
`drop_duplicates` follows a rule and learns nothing from the data. An imputer, scaler or TF-IDF **learns a number** (mean, vocabulary) from the data, so computing it on all data leaks test information.

**Key point (data leakage):** if one copy of a review is in train and the other in test, the model sees the answer during training and the test score looks better than it really is.

### Step 5: Labels
```python
df["label"] = pd.cut(df["score"], bins=[-1, 3, 6, 10],
                     labels=["negative", "mixed", "positive"])
```
- **My choice:** negative 0-3, mixed 4-6, positive 7-10 (symmetric around 5). I rejected the first suggestion (0-4 / 5-7 / 8-10) because it was lopsided.
- `pd.cut` bins are `(left, right]`: left edge excluded, right included. The first edge is -1 so that 0 is included.
- Result: negative 46.4%, positive 43.9%, mixed **9.7%**.

### Step 6: Review length
- Median 39 words, mean 74.7 (a few huge reviews pull the mean up).
- Mixed reviews are longest (median 66 words): people write more when they have good and bad things to say.

### Step 7-8: Language
```python
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0
```
- English 77%, Spanish 11%, Portuguese 5.7%.
- `try/except` inside `get_lang` so one bad review doesn't crash the run.

| Language | Negative | Mixed | Positive |
|---|---|---|---|
| English | 49.9% | 10.0% | 40.1% |
| Spanish | 41.9% | 10.5% | 47.5% |
| Portuguese | 21.9% | 6.7% | 71.4% |

**Decision:** baseline uses **English only** (39,097 reviews). If we kept all languages, the model could learn "Portuguese words → positive" instead of real sentiment (a shortcut). A multi-language run comes later (Level 3).

### Step 9: Save English data
`df_en.to_csv("../data/interim/reviews_en.csv", index=False)`
Never overwrite `data/raw/`: it is the source of truth, and a bug in cleaning can always be redone from it.

### Step 10-11: Text cleaning
Looked at real reviews first, then decided:
| Found | Decision |
|---|---|
| Newlines (8,786), double spaces (8,559) | collapse to one space |
| Curly quotes `’` | convert to `'` |
| Links (12) | replace with a space |
| `!!!`, CAPS, `10/10` | **keep**, they carry sentiment |

```python
def clean_text(text):
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
```
Regex: `\S+` = one or more non-space characters, `\s+` = a run of whitespace. Cleaning is rule-based and learns nothing, so it is safe before the split.

### Step 12: TF-IDF
- **TF** = how often a word appears in this review. **IDF** = how rare the word is across all reviews. Score = TF × IDF.
- Common words ("the") get low scores, rare meaningful words ("FPS") get high ones.
- `fit` learns vocabulary and rarity, `transform` converts text to numbers.
- Each row is scaled so its squares add to 1, so long and short reviews are comparable.

Toy example: "great" scored higher than "story" in review 1 because it appeared twice (TF), not because it was rarer.

### Step 13: Grouped train/test split
```python
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df["review_id"]))
```
- Keeps one reviewer's reviews on the same side. Train 31,273, test 7,824.
- Sanity check: people in both sets must be **0**.

**Q: Why only `clean_text` and `platform` in X?**
X = inputs known before the answer and useful. Left out: `score` and `label` (the answer, would be cheating), `review_id` (only for grouping), `review_text` (replaced by clean_text), `lang` (all "en"), `n_words`/`n_chars` (derived from text), `published_date` (only 6 days).

### Step 14: First pipeline
```python
text_recipe = TfidfVectorizer(ngram_range=(1, 2), min_df=3)
categorical_recipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("text", text_recipe, "clean_text"),
    ("cat", categorical_recipe, ["platform"]),
])
model = Pipeline([("prep", preprocessor),
                  ("clf", LogisticRegression(max_iter=1000))])
```
- `ngram_range=(1, 2)`: single words and word pairs ("not good" is its own feature).
- `min_df=3`: ignore words in fewer than 3 reviews (typos, one-offs).
- `"clean_text"` is a plain string (TF-IDF needs one column of text), `["platform"]` is a list (OneHotEncoder needs a table).
- **Why SimpleImputer with no missing data?** Not needed here. It is a safety net for future data and keeps my usual recipe style.
- **Why one-hot?** Writing 1 and 2 for platforms would imply Xbox is "bigger" than PlayStation. Separate 0/1 columns avoid a false order.
- Result: train accuracy 0.904, test 0.843 (mild overfitting).

### Step 15: Metrics
| Metric | Meaning |
|---|---|
| Precision | of the reviews predicted as X, how many really are X |
| Recall | of the true X reviews, how many we found |
| F1 | balance of both, low if either is low |
| Support | number of true reviews of that class in test |
| Accuracy | share of all reviews right, big classes dominate |
| Macro avg | simple average over classes, every class equal |
| Weighted avg | average weighted by class size, hides weak small classes |

**Main metric for this project: macro F1.** Focus class: **mixed**.

Baseline result: accuracy 0.843, macro F1 0.640, mixed F1 0.141 (only 66 of 774 mixed found).

### Step 16: `class_weight="balanced"`
Mistakes on small classes cost more. Mixed F1 0.141 → 0.377, macro F1 0.640 → **0.706**, accuracy 0.843 → 0.808.
Trade-off: mixed recall up (0.457), mixed precision down (0.321).

### Step 17: Linear SVM
`LinearSVC(class_weight="balanced")`: macro F1 0.692, mixed F1 0.300. Compared models with the **same preprocessing** so only the model differs.

| | LR plain | LR balanced | SVM balanced |
|---|---|---|---|
| Accuracy | 0.843 | 0.808 | 0.838 |
| Mixed F1 | 0.141 | 0.377 | 0.300 |
| Macro F1 | 0.640 | 0.706 | 0.692 |

### Step 18: Tune `C` with grouped cross-validation
```python
grid = GridSearchCV(model_bal, param_grid={"clf__C": [0.1, 0.3, 1, 3, 10]},
                    cv=GroupKFold(n_splits=5), scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train, groups=groups_train)
```
- Small C = strong control (underfit), large C = weak control (overfit). Best **C = 3** (CV macro F1 0.713).
- `groups_train` is needed because GridSearchCV makes its **own second split** inside train and cannot see `review_id` (we kept it out of X).
- Always tune on train only. The test set is used **once** at the end.

**GridSearchCV parameters:** `estimator`, `param_grid`, `scoring`, `n_jobs`, `refit`, `cv`, `verbose`, `pre_dispatch`, `error_score`, `return_train_score`. After fitting: `best_params_`, `best_score_`, `best_estimator_`, `cv_results_`, `n_splits_`.
Trainings = combinations × folds (5 × 3 values × 5 folds = 75).

### Step 19: Final test check
Tuned model on test: accuracy 0.820, macro F1 **0.703**, mixed F1 0.352. No real gain over untuned balanced LR (0.706): the classic approach hit its ceiling around 0.70.

### Step 20-21: Error analysis
- 1,405 of 7,824 wrong (18%). Read mixed→negative errors: scores 4-5 but the text sounds negative.
- Accuracy by original score: 0.89 (score 0), 0.95 (score 10), but only **0.29 at score 4** and **0.34 at score 7**.
- The model's confidence changes smoothly across scores, there is no sharp jump at our label cuts.

**Key point:** errors come mainly from **noisy class borders** (a 3 and a 4 are written almost the same), not only from the model.

### Step 22: Ridge regression experiment (failed)
Predict the 0-10 score, then cut at 3.5 and 6.5 (halfway between 3|4 and 6|7).
Result: MAE 1.9, macro F1 0.662, mixed F1 0.277: worse than LR.
Why: scores are U-shaped, a smooth regression pulls predictions to the middle and hurts the extremes.

**Q: Why not just re-arrange the labels?**
Changing label cuts changes the task, so macro F1 values are no longer comparable. Mixed would also become tiny, and choosing labels by looking at the test results is a small leak.

### Step 23-24: More imbalance handling
- Custom mixed weight (1, 2, 3, 4, 6, 8): best 6, CV macro F1 0.710. Not better than `balanced` (0.713).
- Probability threshold: multiply only the mixed probability by a factor (0.6 to 2.0). Best factor **1.0**, so no gain.
- Multiplying all three probabilities by the same number changes nothing. Only the **gap** between classes matters, so we scale only mixed.
- Tuned with `cross_val_predict` on train (fair, test untouched).

**Conclusion:** imbalance is handled. Mixed stays weak (F1 about 0.35) because of label noise, not imbalance.

### Step 25: Save and load the model
```python
joblib.dump(best_model, "../models/baseline_lr.joblib")
loaded = joblib.load("../models/baseline_lr.joblib")
```
- `predict_proba` columns follow `classes_` = [mixed, negative, positive]; each row sums to 1.
- New data must use the same column names as X_train (`clean_text`, `platform`).

### Step 26: Package (`src/`)
- `uv init` made the layout `src/gta_review_intelligence/`. Import as `from gta_review_intelligence.data import clean_text`.
- Error I hit: `No module named 'src.data'`. Fix: use the real package name, set `parents[2]` in config.py (two folders below project root), restart the kernel.
- One copy of each rule means no mismatch between notebooks, training and the future app.

### Step 27: `train.py`
`uv run python -m gta_review_intelligence.train` rebuilds the model. Result matched the notebook exactly (accuracy 0.820, macro F1 0.703), so the work is **reproducible**.

**Q: If `train.py` doesn't load the model, how does it predict?**
The trained model is already in memory while the script runs. `joblib.dump` saves a copy for later. A new program (app, predict script) must `joblib.load` it.

### Step 28: README and git
- README tells the story: data, method, results table, what failed, how to run.
- `.gitignore` does **not** affect files already tracked. Fix: `git rm -r --cached models` and `git rm -r --cached data`, then commit.
- Old commits still contain those files. Never commit passwords or API keys.

### Step 28c: `predict.py`
Loads the saved model, cleans new text with the same `clean_text`, returns label and probabilities.


### Step 28d: train.py vs predict.py (my question)

**Q: If predict.py loads the model and predicts new reviews, why do we need train.py?**
`train.py` is the school where the model learns. `predict.py` is the job where the trained model is used.

| | `train.py` | `predict.py` |
|---|---|---|
| Needs data with answers (labels)? | Yes | No |
| Does the model learn? | Yes (`fit`) | No, only predicts |
| Speed | Slow (about a minute) | Fast (instant) |
| Runs how often? | Rarely: new data or new settings | Every time someone wants a prediction |
| Output | `baseline_lr.joblib` | label + confidence |

```
train.py:    data + answers → fit → save .joblib
predict.py:  load .joblib → new review → label
```
Without `train.py` there would be no `.joblib` file for `predict.py` to load.
Output note: `np.float64(0.63)` is just how numpy prints a number; use `float(p)` to show a plain `0.63`.
Test result: "Great graphics but the story is weak and it has bugs." → mixed (0.63), negative 0.30, positive 0.07.

---

## Final results (test set)

| Model | Accuracy | Mixed F1 | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.843 | 0.141 | 0.640 |
| + balanced weights | 0.808 | 0.377 | 0.706 |
| Linear SVM (balanced) | 0.838 | 0.300 | 0.692 |
| **LR balanced, C=3 (final)** | 0.820 | 0.352 | 0.703 |
| Ridge + cut points | 0.767 | 0.277 | 0.662 |

---

## Important points to remember

1. Accuracy hides weak classes. Use macro F1 when classes are imbalanced.
2. Split first, then learn anything from data (imputer, scaler, TF-IDF) on train only. Rule-based cleaning is safe before the split.
3. If the same person can appear twice, split by group so they never sit in both train and test.
4. Look at the data and at the errors before deciding what to clean or fix.
5. The test set is used once. Tune on train with cross-validation.
6. Failed experiments belong in the README: they show honest analysis.
7. Noisy labels set a ceiling that no tuning can break.

---

## Practice questions (with answers)

1. Why do we write `../` before `data/raw`? *Go one folder up from `notebooks/`.*
2. Why can't raw text go straight into Logistic Regression? *It needs numbers; TF-IDF converts text.*
3. If 70% of reviews were positive, why is accuracy a bad metric? *Always saying "positive" would give 70% without learning.*
4. Why is it dangerous if one review is in both train and test? *The model remembers it, so the test score looks too good (leakage).*
5. Difference between `df.duplicated()` and `df.duplicated(subset="review_id")`? *First needs all columns equal, second checks only that column.*
6. Why does a same-ID pair with different text prove the ID is not made from the text? *Different text would give a different ID.*
7. Why do we keep the 613 same-person reviews with different text? *They are different content, so they add information.*
8. Why must TF-IDF learn its vocabulary from train only? *Using test would leak information about test reviews.*
9. Why is `drop_duplicates` safe before the split but `SimpleImputer` is not? *Dedup follows a rule and learns nothing; the imputer learns a number from the data.*
10. Why `-1` as the first bin edge? *Bins exclude the left edge, so `0` would become NaN.*
11. With `bins=[-1, 3, 6, 10]`, which label does 6 get? *Mixed, because the right edge is included.*
12. Why is the median better than the mean for review length? *A few very long reviews pull the mean up.*
13. Why use `try/except` in `get_lang`? *One failing review would crash the whole run.*
14. Why is it risky to keep all languages together? *The model may learn language as a shortcut for sentiment.*
15. Why save to `data/interim/` and not overwrite `raw/`? *Raw is the source of truth, we can always redo cleaning.*
16. Why might removing "!!!" hurt? *It carries emotion the model could use.*
17. Why can `clean_text` run before the split? *Rule-based, learns nothing from data.*
18. Why does "the" get a low TF-IDF score? *It appears in almost every review, so IDF is tiny.*
19. Why `GroupShuffleSplit` and not `train_test_split`? *It keeps one reviewer's reviews together, avoiding leakage.*
20. Why `"clean_text"` as a string but `["platform"]` as a list? *TF-IDF needs one column of text, OneHotEncoder needs a table.*
21. Why one-hot instead of 1 and 2 for platform? *Avoids a false order between categories.*
22. If a model never predicts "mixed", why does F1 catch it? *Mixed recall and F1 would be 0 and macro F1 drops, while accuracy stays high.*
23. Overfit or underfit with train 0.904 and test 0.843? *Overfit: it memorised some train details.*
24. If mixed recall goes up but precision goes down, what does it mean? *More mixed found, but more false alarms.*
25. Why change only the model when comparing models? *So only one thing differs and we know the cause.*
26. Why tune `C` with cross-validation on train, not on test? *Tuning on test makes the test score dishonest.*
27. Trainings for 5 × 3 values × 5 folds? *75 (plus one refit).*
28. Why can't we change `C` after seeing the test score? *The test set would no longer be a fair exam.*
29. Why does `GridSearchCV` need `groups=` after a grouped split? *It makes its own second split inside train and can't see `review_id`.*
30. Why accuracy by score is high at 0 and 10 but low at 4 and 7? *Errors sit at the class borders where text is similar.*
31. Why does Ridge keep more information than the 3-class model? *It keeps order and distance between scores.*
32. Prediction 6.6 with cuts 3.5 / 6.5? *Positive. With a 7.0 cut it would be mixed.*
33. Why is the mixed weight 8 worse than 6? *Too many reviews get called mixed, precision collapses.*
34. Why tune the factor with `cross_val_predict` on train? *Test stays untouched for an honest final score.*
35. Why does factor 1.3 not change review B (mixed 0.10, positive 0.70)? *Mixed is far below positive even after the boost.*
36. What happens if only negative is multiplied by 2? *More "negative" predictions, fewer mixed and positive.*
37. Why must `new_reviews` use the same column names? *The pipeline picks columns by name.*
38. Why keep `LABEL_BINS` in `config.py`? *One change updates every notebook and script.*
39. Why `parents[2]` in `config.py`? *The file is two folders below the project root.*
40. Why do `train.py` and the notebook share the same `SEED` and split? *Same test reviews, so the scores compare fairly.*
41. Why show failed experiments in the README? *Shows honest analysis and what not to try.*
42. Why doesn't `.gitignore` remove already committed files? *It only affects untracked files; use `git rm --cached`.*
43. Why is VADER a good second opinion? *It never saw our scores, so its disagreement is informative.*
44. If cleaning rules change in `data.py`, why retrain? *The model learned from text cleaned the old way.*
45. Why call `clean_text` in `predict.py`? *The model was trained on cleaned text, so new text must be cleaned the same way.*

---

## Level 2: Review-bomb detector (notebook 04_review_bomb.ipynb)

**Question:** can we find reviews where the score doesn't tell the truth about the game?
I wrote my own thoughts first: "how would I find them?" and "how could I be wrong?"

### Step 29-30: VADER as a second opinion
- VADER gives a compound score from -1 to +1 from a word dictionary plus rules ("not", "!!!", CAPS). It learns nothing from our data, so it's independent of the scores.
- `df["vader"] = df["clean_text"].apply(lambda t: sia.polarity_scores(t)["compound"])`
- Average VADER: negative -0.09, mixed 0.18, positive 0.58 (goes the right way).
- Flag rule 1: score <= 1 and VADER >= 0.5 -> 3,618 flagged (9.25%). Reading 10 flags: only about 1 was a real mismatch.
- VADER was fooled by complaints with positive words ("waited 13 years") and sarcasm ("10 out of 10... boring").
- **Lesson:** my first definition (score and text disagree) was too narrow. A weak clue is still useful when combined with others.
- My idea (count positive and negative words with weights) is exactly how VADER works.

### Step 31: "Didn't play" reviews
- Version 1 pattern found 643 (1.6%), average score 7.12, with 362 tens: it caught fans writing about haters, not the writer's own status.
- Version 2: first-person only, `\bi haven't played` ... `\bi never played(?! again)`. Found 98 (0.25%), about 3-4 of 10 samples real.
- Regex notes: `|` = or, `\b` = word start/end, `?` = optional, `(?! again)` = not followed by " again" (negative lookahead).
- `str.contains(pat, case=False, regex=True)`: `.str` applies text functions to every row, `case=False` ignores capitals, `regex=True` reads the pattern (otherwise it searches the exact characters).
- I found myself that "I never played again" would be a false match.
- **Lesson:** word rules match words, not meaning. Even a perfect rule covers under 1% of the data. Know when to stop polishing.

### Step 32: What did Level 1 learn?
Top words of the model (`clf.coef_`): negative: worst, boring, trash, refund, simulator, woke, feminist; positive: masterpiece, amazing, haters, complaining; mixed: but, mid, average.
I spotted off-topic words myself: refund, feminist, haters, complaining. My guess "pc" was NOT in the top 20, so always check with data.

### Step 33: Word groups (culture, platform, about reviewers)
| Group | Reviews | Avg score |
|---|---|---|
| culture (woke, feminist, agenda) | 4,317 (11%) | 2.22 (but 443 tens: defenders use the same words) |
| platform_purchase (refund, pc port) | 1,700 (4.4%) | 1.90 |
| about_reviewers (haters, review bomb) | 2,433 (6.2%) | 8.57 (fans writing about haters) |

**Understanding the 4 lines:** `m = str.contains(...)` makes a True/False list; `df[name] = m` saves it as a column; `m.sum()` = number of matches; `m.mean()` = share (True=1, False=0); `df.loc[m, "score"].value_counts().sort_index().to_dict()` = "score: how many reviews" for matched rows only. The scores are the reviewers' own, we never assign them.

### Step 34: Combine clues (hater side, score <= 1)
- Clues: vader_mismatch, not_played, culture, platform_purchase; `df[clues].sum(axis=1)` counts them per review.
- Table covers only the 15,513 low-score reviews (9,027 with 0 clues, 5,459 with 1, 960 with 2, 66 with 3, 1 with 4). The other 23,584 reviews (score 2-10) are not in it by design. Suspicious = low score + 1 or more clues = 6,486 (16.6% of all).
- Clue frequency in low-score reviews: vader 23.3%, culture 18.3%, platform 7.1%, not_played 0.2%.
- 0-clue reviews looked like honest gameplay complaints. 1-clue was noisy ("refund requested" inside an honest review = false positive). A culture-war review with no listed words was missed (false negative).

### Step 35: Fan side (score >= 9)
- 14,004 reviews; 2,958 (21%) had 1+ clues, mostly `about_reviewers` (1,971).
- Samples showed real fans who also mention haters, so these are **reactive** reviews, not dishonest scores. The fan side is smaller and cleaner than the hater side.

### Step 36: Does removing suspicious reviews help? (experiment)
Same split, same test set, train with and without the 5,157 suspicious hater-side reviews:
| Train | Rows | Accuracy | Mixed F1 | Macro F1 |
|---|---|---|---|---|
| All | 31,273 | 0.820 | 0.352 | **0.703** |
| Without suspicious | 26,116 | 0.795 | 0.351 | 0.690 |

**Result:** removing them did NOT help (slightly worse). The clue columns come from fixed rules, so using them before the split is safe.

### Level 2 conclusions
1. A "score vs text mismatch" definition is too narrow.
2. The clues find interesting reviews (culture words, platform anger, defenders), but removing them does not improve the model.
3. The detector only covers one definition of review-bomb; rules miss meaning (sarcasm, context).
4. This points to Level 3: a model that understands context.
5. Limits to mention in the README: rule-based clues, English only, noisy flags (about 1 real in 10 for VADER).

**Terms:** false positive = flagged but honest; false negative = real case missed; precision = of flagged, how many are real; recall = of real cases, how many found.

**Questions I asked in Level 2:** what do count 39097 and 3618 mean? why only low-score reviews in the clue table? how does `{0: 2264, ...}` come? what does each parameter of `str.contains` do? should we do both sides?

---

## Level 3: Transformers (notebooks 05, 06, 07_final_test)

### Topic 1: Embedding
- A word becomes a list of numbers = a position on a map; similar words sit close, different words far.
- TF-IDF gives every word its own column (strangers); an embedding makes "amazing" a neighbour of "great", so what is learned about one carries over.
- Toy code: positions in a dict, distance = `np.sqrt(((a - b) ** 2).sum())`. great-amazing 0.14, great-awful 2.34.

### Topic 2: How positions are learned
- Words used in similar surroundings get similar positions ("the company it keeps"). Hide a word, predict it from its neighbours: plain text gives free labels.
- `range(max(0, i - 2), min(len(words), i + 3))` = up to 2 words before and after position i (max/min keep it inside the sentence).
- A fixed window of 2 misses far clues ("hate" far from the blank in "this is a ___ game"). The model must look at the whole sentence: attention.

### Topic 3: Attention and softmax
- Steps: dot product (similarity) -> softmax (percentages) -> weighted mix of vectors.
- Softmax: `exp(score_i) / sum(exp(scores))`. exp makes everything positive and rewards the leader; scores [2,1,0] -> 66.5%, 24.5%, 9%. Equal scores [1,1,1] -> 33.3% each. Multiplying all scores by the same number does not change the winner.
- "boring" in "the story is boring" focuses 14% the, 24% story, 16% is, 46% itself (toy numbers).

### Topic 4: Same word, different meaning (contextual embedding)
- "bank" = [0.5, 0.5]. Looking at river [1,0] gives [0.75, 0.25]; looking at loan [0,1] gives [0.25, 0.75]. The word moves towards the neighbour it looks at.
- If river = [2,0], weights become 0.62 / 0.38 and bank moves to [1.43, 0.19].

### Topic 5: Transformer = attention stacked
- `S = X @ X.T` (every word vs every word), softmax per row, `W @ X`; repeat in layers.
- My toy collapsed: after 2 layers all four words were the same point [-0.17, 0.49], because repeated averaging pulls everything to the mean (paint mixing). Real transformers add skip connections (`X + W @ X`), learned query/key/value projections and more parts.
- Why: each layer only averages; a skip connection keeps each word's own identity.

### Topic 6: Pre-training vs fine-tuning
- Pre-training (others, huge text) = the graduate who already knows English. Fine-tuning (us, our reviews) = two weeks of job training. Much cheaper than training from zero.

### Step 37: Install
- `uv add torch` with the CUDA index in pyproject.toml (`[[tool.uv.index]]` cu128, `[tool.uv.sources]`), then `uv add transformers accelerate`.
- Test: `torch.__version__` = 2.11.0+cu128 (the `+cu128` means GPU build; `+cpu` would be CPU only), `torch.cuda.is_available()` = True, RTX 4050 6 GB.
- `nvidia-smi` shows the driver's maximum CUDA version (13.4); older CUDA builds still run.

### Topic 7-8: Tokens and length
- A tokenizer cuts text into pieces (`unplayable` = `un` + `##play` + `##able`; `!!!` = 3 tokens) and gives each an ID; `[CLS]` and `[SEP]` mark start and end. Handles misspellings and new words better than TF-IDF.
- Reviews average about 1.6 tokens per word (median 61 tokens vs 39 words). Share longer than 64 / 128 / 256 / 512 tokens: 47% / 24% / 9.5% / 2.8%.
- At 128 tokens, 40% of mixed reviews are cut (negative 23%, positive 21%); at 256: 20% / 9% / 8%.
- Attention memory grows with length squared (the n x n table): 4 tokens = 16 cells, 400 tokens = 160,000. Candidate lengths are powers of 2; the real limit is found by testing and watching `nvidia-smi`.

### Topic 9: Body + head
- `AutoModelForSequenceClassification` = pre-trained body + a new random head (`pre_classifier`, `classifier`). DistilBERT multilingual has 135.3M parameters, most of them the embedding table.
- Untrained output is about 33% each. Logits = raw scores, softmax turns them into percentages.
- LOAD REPORT: UNEXPECTED = leftover pre-training parts (ignore); MISSING = our new head (expected). The Windows symlink warning is harmless.

### Topic 10: Data for fine-tuning
- Same grouped split as Level 1 (seed 42): train 31,273, test 7,824, 0 reviewers in both.
- A `Dataset` class needs `__init__`, `__len__`, `__getitem__`. Tokenize once, pad later per batch (`DataCollatorWithPadding`) to save memory. Items hold `input_ids`, `attention_mask`, `labels`.
- `GroupShuffleSplit` picks reviewers, so a person's PS5 and Xbox reviews always go to the same side.

### Topic 11: How a model learns
- Loop: guess -> loss -> adjust. Learning rate = step size, batch = reviews per step, epoch = one pass over all training reviews (31,273 / 16 = about 1,955 steps).
- Toy: `loss = (w - 3)**2`, `grad = 2*(w - 3)`, `w = w - lr*grad`. Each step multiplies the distance to the goal by (1 - 2 lr): lr 0.5 lands in one step, lr 1.1 diverges (-15.6, loss 239). Fine-tuning uses a tiny lr (2e-5) so it does not wreck what the model already knows.

### Step 38-39: Smoke test and first full run
- Smoke test: 2,000 reviews, 125 steps, 13 s, macro F1 0.484. It proves the pipeline works; initial loss of a 3-class guess is ln 3 = 1.10.
- Full run (28,145 fit + 3,128 validation by reviewer, 3 epochs, 9.5 min): validation macro F1 0.639 -> 0.713 -> 0.711; training loss fell, validation loss rose after epoch 1 (mild overfitting).
- Validation set is carved from train (grouped), so the test set stays untouched. Validation and test scores are on different sets and cannot be compared directly.

### Step 40-41: Per-class check and weighted loss
- Without weights: mixed recall 0.290, precision 0.440, F1 0.349; 190 of 314 mixed called negative.
- Weighted `CrossEntropyLoss` (weights = len / (3 x class count) = [0.67, 3.33, 0.83]) through a `WeightedTrainer` that overrides `compute_loss`: macro F1 0.711 -> 0.729, mixed recall 0.290 -> 0.583, mixed F1 0.349 -> 0.440; accuracy 0.844 -> 0.813. Same trade-off as Level 1.
- Change only one thing per experiment so the cause is clear.

### Step 42: max_length 256 and the slow-GPU lesson
- 256 tokens: macro F1 0.733, mixed F1 0.437, 12 min; 128 tokens: 0.729-0.733, mixed F1 0.440, 8 min. No gain, so the hypothesis "cut-off text hurts mixed" was wrong. Decision: 128 tokens.
- First 256 attempt ran at 0.35 it/s (est. 4 h). `nvidia-smi` showed 5,123 MiB of 6,141 used at GPU-Util 0%: old models still held in notebook variables, plus Ollama running on the GPU. Windows spills to RAM when GPU memory is full, so it slows instead of crashing.
- Fix: restart the kernel (memory drops to 0 MiB), stop Ollama (`ollama ps`, `ollama stop`), close games/launchers, check `nvidia-smi` before every run. Long runs are safer as scripts, which free memory when they end.
- The blue progress bar comes from `tqdm`, drawn automatically by the Trainer.

### Step 43: Final run
- `save_strategy="epoch"`, `save_total_limit=1`, `load_best_model_at_end=True`, `metric_for_best_model="macro_f1"`, then `trainer.save_model` and `tok.save_pretrained` to `models/finetune_128`. Epoch 2 was best (validation macro F1 0.733, lowest validation loss 0.566).
- Load later with `AutoModelForSequenceClassification.from_pretrained("../models/finetune_128")`, no retraining needed.

### Step 44: The one-time test (7,824 reviews, same as Level 1)
| | Level 1 | Level 3 |
|---|---|---|
| Accuracy | 0.820 | 0.803 |
| Macro F1 | 0.703 | 0.701 |
| Mixed recall / precision / F1 | 0.370 / 0.336 / 0.352 | 0.461 / 0.303 / 0.366 |
| Negative F1 | 0.847 | 0.834 |
| Positive F1 | 0.909 | 0.903 |
- The transformer did not beat TF-IDF; it is a tie. Validation macro F1 (0.733) overestimated the test score (0.701): small validation set (314 mixed) and the best epoch was picked on it.

### Step 45: Where the two models disagree
- Both right 5,803; only transformer 479; only Level 1 616; both wrong 926 (sums to 7,824). They agree on 86%; the 926 shared errors are likely noisy-border labels.
- Samples that only the transformer got right: some real "good then bad" structure, some mostly negative text called mixed because of the weighted loss.

### Step 46-47: Code cleanup
- Moved `ReviewDataset`, `make_ds(df, tok, max_length)`, `compute_metrics`, `balanced_weights(y)` and `WeightedTrainer(class_weights=...)` into `src/gta_review_intelligence/transformer.py`. Anything a function needs should come in as an argument, not a hidden global.
- `balanced_weights([0,0,1,2,2,2])` = [1.0, 2.0, 0.667] (counts [2,1,3], 6 / (3 x count)).
- Keep markdown notes in notebooks when tidying; delete only repeated code cells.

### Git lessons
- `.gitignore` does not affect files already tracked; `git rm -r --cached` stops tracking but keeps the file on disk.
- Commit a snapshot before deleting or merging; `git rm` refuses files with uncommitted changes (do not use `-f`).
- Get one old file back: `git log --oneline -- <file>`, then `git show <id>:<file> > old.ipynb` or `git checkout <id> -- <file>`. Only committed work can be recovered.
- Order for the merge: `git rm` the old 07 first, then `git mv` 08_final_test to 07_final_test.

---

## More important points (Levels 2-3)
1. A hypothesis that sounds logical can be wrong; test it (256 tokens, removing suspicious reviews, "pc" not in top words).
2. A weak clue is still useful when combined with others, but measure how often it is wrong by reading samples.
3. Check `nvidia-smi` before every GPU run: who uses the memory, and is GPU-Util 0% while memory is full?
4. Validation is for choosing; the test set is for one final honest number. Choosing the best epoch on a small validation set makes it optimistic.
5. A bigger model is not automatically better; report cost (time, parameters) next to the score.
6. Change one setting per experiment.
7. Honest negative results belong in the README.

---

## Practice questions, Levels 2-3 (with answers)

46. Why is VADER a good second opinion? *It never saw our scores, so its disagreement is informative.*
47. Why does removing "suspicious" reviews lower negative recall? *Many removed reviews were honest negatives, so the model lost examples and words like "refund".*
48. Why does TF-IDF fail to see that "amazing" and "great" are similar, but an embedding does not? *TF-IDF gives each word its own column; an embedding gives positions where similar words are close.*
49. Why can a model learn word meaning from plain text? *The surrounding words act as free labels.*
50. In "this is a ___ game", why can't the model choose between good and awful? *The neighbours carry no feeling; a clue further away is needed.*
51. Why do we need softmax in attention? *It turns similarity scores into percentages that add to 100%.*
52. If all scores are equal, what does softmax give? *Equal shares (33% for three words): nothing stands out.*
53. Why does "bank" end in two places? *It mixes in different neighbours (river or loan).*
54. Why does repeated averaging make every word identical? *Averages sit between the originals, so words move closer every round.*
55. Pre-training vs fine-tuning? *Learning language from huge text vs learning our task from our labelled reviews.*
56. What does `+cu128` mean? *A torch build with CUDA 12.8 GPU support.*
57. Why is "unplayable" split into pieces? *Known pieces give meaning even to new or misspelled words.*
58. Why does longer input use so much more memory? *Attention builds an n x n table.*
59. Why are the head's first outputs random? *The head is new and has never seen a label.*
60. Why must the test set be the same reviews as Level 1? *So any score difference comes from the model, not an easier test.*
61. Why a very small learning rate in fine-tuning? *Big steps would wreck the pre-trained weights.*
62. Why not check the test set after every epoch? *It would be used to choose settings and stop being honest.*
63. Why did negative recall fall when mixed was weighted more? *The model got braver about "mixed", so close negatives moved there.*
64. Why can Ollama and training both slow down? *They share the same 6 GB GPU memory and compute.*
65. Why choose the best epoch by validation, not test? *Test must stay untouched for one honest final number.*
66. Why did validation (0.733) look better than test (0.701)? *Small validation set and the best epoch was chosen on it.*
67. Why pass the tokenizer into `make_ds`? *No hidden globals: a function should get what it needs as arguments.*
68. Why commit before deleting? *Only committed work can be restored.*


---

## Optional part: all languages (notebook 08_all_languages.ipynb)

**Question:** Level 1 dropped Spanish, Portuguese and others (23%). Does a multilingual transformer help on all languages?

### Step 50: Rebuild all languages from raw
- `data/raw` was never changed, so we rebuilt from it: dedup + conflict removal (51,385 -> 50,801), `get_lang`, `clean_text`, `make_label` imported from the package, saved to `ALL_PATH` (added to config.py). English count 39,097 matched Level 1 exactly. Languages: en 39,097, es 5,627, pt 2,871, fr 977, de 398, ru 328, tr 275.
- `n_scores = df.groupby(key)["score"].transform("nunique")`: for every row, how many different scores its (review_id, review_text) group has. `transform` writes it on every row (same length as df); `agg` would give one number per group. `df[n_scores == 1]` keeps only reviews whose copies agree (or that have no copy); groups with different scores (the 41 conflicts) disappear.

### Step 51: TF-IDF baseline on all languages
- New grouped split: 40,645 train / 10,156 test, 0 reviewers in both. The test set differs from Level 1, so scores are only compared on this test set.
- Overall macro F1 0.693; en 0.705, es 0.626, other 0.632, pt 0.706 (pt has only 38 mixed reviews, so it is noisy).

### Step 52: Fine-tune on all languages
- 36,587 fit / 4,058 validation, 17 min (6,861 steps), validation macro F1 0.678 -> 0.699 -> 0.702 (best epoch 3), validation loss rose at epoch 3 (0.616 -> 0.699). Saved in `models/finetune_all_128` so the English model is not overwritten.
- DistilBERT = smaller student copy of BERT (6 vs 12 layers), about 40% smaller and 60% faster; "multilingual-cased" = about 100 languages, keeps capitals.
- TrainingArguments: epochs, batch sizes, learning rate, fp16, `eval_strategy` and `save_strategy` both "epoch" (needed so a score exists for every saved checkpoint), `load_best_model_at_end`, `metric_for_best_model="macro_f1"`.
- `map(LABEL2ID)` turns label words into 0/1/2. `id2label={v: k for k, v in LABEL2ID.items()}` flips the dictionary.

### Step 53: One-time test per language
| Group | n | Mixed | Lazy | TF-IDF | Transformer |
|---|---|---|---|---|---|
| all | 10,156 | 983 | 0.339 | 0.693 | 0.704 |
| en | 7,819 | 779 | 0.221 | 0.705 | 0.708 |
| es | 1,106 | 117 | 0.218 | 0.626 | 0.687 |
| other | 626 | 49 | 0.246 | 0.632 | 0.637 |
| pt | 605 | 38 | 0.283 | 0.706 | 0.702 |
- Transformer overall: accuracy 0.806, macro F1 0.704, mixed recall 0.474 / precision 0.320 / F1 0.382.
- Lazy baseline = each language's most common train label, ignoring the text. Both models far above it, so they read the text.

### Step 54: Bootstrap (is the Spanish gain real?)
- Redraw the test reviews with replacement 1,000 times and recompute (transformer F1 - TF-IDF F1). Without replacement, a same-size sample would be the same reviews reshuffled, so the score would never change.
- Output per group = (mean difference, (2.5%, 97.5% range), share of redraws the transformer wins):
  es +0.062 (0.028 to 0.097) 100%; en +0.004 (-0.009 to 0.016) 73%; pt -0.005 (-0.073 to 0.054) 44%; other +0.006 (-0.049 to 0.060) 59%; all +0.010 (-0.001 to 0.022) 95.5%.
- Only Spanish has a range above 0. Overall is borderline. Caveats: one split and seed, 117 Spanish mixed reviews, reviewers not independent.
- The array style in the output is just how numpy prints (np.float64 and arrays); `float(x)` or `.tolist()` prints plain numbers.

### Conclusion of the optional part
The multilingual transformer clearly helps Spanish (+0.06 macro F1), is borderline overall (+0.01) and ties elsewhere. It supports the idea that a multilingual model shares knowledge across languages where TF-IDF has little data.

### Practice questions
69. Why can we rebuild the all-language data? *`data/raw` was never changed.*
70. Why does a review with no copy pass `n_scores == 1`? *Its group has one row and one score.*
71. Why compare models on the same new test set and not with Level 1's 0.703? *The data and split changed, so the test reviews differ.*
72. Why save to a new folder (`finetune_all_128`)? *Keep the English model that produced the Level 3 result.*
73. Why must save and eval strategy match with `load_best_model_at_end`? *Each saved checkpoint needs a score from the same moment.*
74. Why a lazy baseline? *It shows how much of the score comes from language alone, not from reading text.*
75. Why resample with replacement in a bootstrap? *It makes each sample different; without replacement we would get the same reviews every time.*