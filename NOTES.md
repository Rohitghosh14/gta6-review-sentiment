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

## Next: Level 2, review-bomb detector

Idea: score says 0 but the text sounds positive about the game → suspicious.
Plan: VADER sentiment (compound score -1 to +1) → compare with score → flag mismatches → read them.
VADER misses sarcasm and gaming slang, so it is a clue, not a verdict.