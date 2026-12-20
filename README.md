# GTA VI Review Sentiment

**A fine-tuned transformer matched a simple TF-IDF + Logistic Regression baseline on 50K GTA VI user reviews (macro F1 0.701 vs 0.703). Both hit the same ceiling around 0.70, caused by noisy class borders in the labels, not by the model.**

## In 2 minutes

**Review Reader** is the interactive companion app for this project: paste any GTA VI Metacritic review, choose `PS5` or `Xbox Series X`, pick any of the three saved models, and press **Analyse** to inspect class probabilities, TF-IDF top words, and honest failure warnings.

From `51,385` scraped Metacritic rows (`50,801` cleaned across negative `0-3`, mixed `4-6`, positive `7-10`), DistilBERT (`0.701` macro F1) matched TF-IDF + Logistic Regression (`0.703`) on the English test set (`7,824` reviews), while multilingual DistilBERT lifted Spanish on the all-language test set (`10,156` reviews) from **0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097)** (`0.704` vs `0.693` overall).

Demo video:

https://github.com/user-attachments/assets/5a9f6778-33f2-418d-b9d3-8fd2f55d2453



```powershell
uv sync --group app
npm --prefix app/frontend ci
.\app\start.ps1
```

Classifying Metacritic user reviews of Grand Theft Auto VI (PS5 and Xbox Series X) as negative, mixed or positive, with sklearn Pipelines (Level 1), a rule-based review-bomb analysis (Level 2) and a fine-tuned DistilBERT (Level 3).

## Data
- 51,385 reviews (platform, date, score 0-10, text); source: [dataset link]
- Scores are U-shaped: most reviews are 0 or 10
- Labels: negative (0-3), mixed (4-6), positive (7-10); mixed is only about 10%
- Cleaning: removed 41 reviewers who posted the same text with different scores, and exact duplicates (51,385 -> 50,801)
- `review_id` is a reviewer profile ID: some people posted on both platforms, so every split is **grouped by reviewer** (no reviewer appears in both train and test)
- English reviews only (39,097): Portuguese reviews are 71% positive vs 40% in English, so mixing languages would let a model learn language as a shortcut for sentiment

## Level 1: TF-IDF + classical ML
- ColumnTransformer: TF-IDF (1-2 grams, `min_df=3`) for text, imputer + one-hot for platform
- Logistic Regression, `class_weight="balanced"`, C=3 (tuned with grouped 5-fold CV)
- Main metric: macro F1, because accuracy hides the small mixed class

| Model (test set, 7,824 reviews) | Accuracy | Mixed F1 | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.843 | 0.141 | 0.640 |
| + balanced weights | 0.808 | 0.377 | 0.706 |
| Linear SVM (balanced) | 0.838 | 0.300 | 0.692 |
| **LR balanced, C=3 (final)** | 0.820 | 0.352 | 0.703 |
| Ridge regression + cut points | 0.767 | 0.277 | 0.662 |

What I learned:
- The best-accuracy model had the worst macro F1
- Negative and positive are easy (F1 about 0.85 and 0.91); mixed is hard
- Accuracy by original score is 0.89-0.95 at scores 0, 1, 9, 10 but only 0.29 at score 4 and 0.34 at score 7: errors come mostly from noisy class borders
- Tried and dropped: Ridge regression, a custom mixed-class weight, probability thresholds. None beat balanced Logistic Regression

## Level 2: Review-bomb analysis
**Question:** can we find reviews where the score does not tell the truth about the game?

Clues tried (all rule-based):
- **VADER mismatch:** score <= 1 but VADER sentiment >= 0.5. Flagged 3,618 reviews (9.25%); reading 10 of them, only about 1 was a real mismatch. VADER was fooled by complaints with positive words and by sarcasm
- **"Didn't play" phrases:** a first search found 643 reviews, but mostly fans writing about haters. A stricter first-person pattern found 98 (0.25%), still noisy (about 3-4 of 10 real)
- **Culture words** (11% of reviews, avg score 2.2), **platform/purchase words** (4.4%, avg 1.9), and fans writing about haters (6.2%, avg 8.6)
- Combined, 6,486 low-score reviews (16.6% of all) had at least one clue

**Experiment:** train Level 1 without the 5,157 suspicious train reviews. Macro F1 went from 0.703 to 0.690 and negative recall dropped, so the flagged reviews are mostly honest opinions and removing them hurts.

Limits: rules match words, not meaning (sarcasm, "good but..."); English only; the detector sees only low scores, so fans reacting to haters with 9-10 scores are not covered.

## Level 3: Fine-tuned transformer
- Model: `distilbert-base-multilingual-cased` (135M parameters) with a new 3-class head, fine-tuned on an RTX 4050 (6 GB) in about 8.5 minutes
- Settings: max length 128 tokens, batch 16, learning rate 2e-5, 3 epochs, fp16, best epoch chosen by **validation** macro F1 (validation = 10% of train, grouped by reviewer)
- Weighted cross-entropy loss (class weights 0.67 / 3.33 / 0.83 for negative / mixed / positive), the same idea as `class_weight="balanced"`

| Experiment (validation set, 3,124 reviews) | Macro F1 | Mixed F1 |
|---|---|---|
| No class weights | 0.711 | 0.349 |
| Weighted loss, 128 tokens | 0.729-0.733 | 0.440 |
| Weighted loss, 256 tokens | 0.733 | 0.437 |

Doubling the length changed almost nothing, even though 40% of mixed reviews are cut at 128 tokens, so the cut-off text was not what limited the mixed class.

**Final test (run once, same 7,824 test reviews as Level 1):**

| | Level 1 (TF-IDF + LR) | Level 3 (DistilBERT) |
|---|---|---|
| Accuracy | **0.820** | 0.803 |
| Macro F1 | **0.703** | 0.701 |
| Mixed recall | 0.370 | **0.461** |
| Mixed precision | **0.336** | 0.303 |
| Mixed F1 | 0.352 | **0.366** |
| Negative F1 | **0.847** | 0.834 |
| Positive F1 | **0.909** | 0.903 |

**Conclusion:** the transformer found more mixed reviews but with more false alarms, and overall it is a tie with the baseline. It costs about 10 minutes of GPU time and 135M parameters, against a model that trains in seconds on a CPU. On this data, a bigger model adds almost nothing.

Further findings:
- Validation macro F1 (0.733) overestimated the test score (0.701): the validation set is small (314 mixed reviews) and the best epoch was picked on it
- The two models agree on 86% of test reviews (both right 5,803; only transformer 479; only Level 1 616; both wrong 926). The 926 shared errors are likely noisy-border labels
- Part of the transformer's mixed gain comes from the weighted loss (more "mixed" predictions), not only from reading context

## All languages: does a multilingual model help?
Level 1 used English only. I rebuilt the dataset with all languages (50,801 reviews), made a new grouped split (40,645 train / 10,156 test) and compared TF-IDF + Logistic Regression with the multilingual DistilBERT (same settings as Level 3: weighted loss, 128 tokens, best epoch by validation macro F1, 17 min). Test set used once.

| Test macro F1 | Reviews | Mixed | Language-only baseline | TF-IDF | DistilBERT | Gain (95% bootstrap range) |
|---|---|---|---|---|---|---|
| All | 10,156 | 983 | 0.339 | 0.693 | **0.704** | +0.010 (-0.001 to +0.022) |
| English | 7,819 | 779 | 0.221 | 0.705 | 0.708 | +0.004 (-0.009 to +0.016) |
| Spanish | 1,106 | 117 | 0.218 | 0.626 | **0.687** | **+0.062 (+0.028 to +0.097)** |
| Portuguese | 605 | 38 | 0.283 | 0.706 | 0.702 | -0.005 (-0.073 to +0.054) |
| Other | 626 | 49 | 0.246 | 0.632 | 0.637 | +0.006 (-0.049 to +0.060) |

- The "language-only baseline" predicts each language's most common label and ignores the text; both models score far above it, so they read the text and do not just use "Portuguese reviews are mostly positive"
- Only **Spanish** shows a clear gain: the bootstrap range stays above 0 and the transformer won in 100% of 1,000 resamples. Everywhere else the ranges include 0, so those are ties
- Caveats: one split and one seed; Spanish has only 117 mixed reviews; the bootstrap treats reviews as independent although some reviewers posted twice, so the ranges are slightly too narrow

## What I would do next
- Repeat the Spanish comparison with several seeds, and with more Spanish data if available
- Test a simple ensemble of the two models, since they disagree on 14% of reviews
- Relabel by a less arbitrary rule, or predict the score as an ordered target, to reduce border noise

## Project structure
    data/raw, data/interim, data/processed   (not in the repo)
    notebooks/   01_eda, 02_cleaning, 03_baseline_model, 04_review_bomb,
                 05_transformers_intro, 06_finetune, 07_final_test
    src/gta_review_intelligence/
        config.py        paths, seed, label rules
        data.py          clean_text, make_label
        train.py         rebuilds the Level 1 model
        predict.py       loads the saved model and predicts a review
        transformer.py   dataset, weighted trainer and metrics for Level 3
    models/                                   (not in the repo)

## Run it
Put `reviews.csv` in `data/raw/` first. Data and models are not stored in the repo.

    uv sync
    uv run python -m gta_review_intelligence.train
    uv run python -m gta_review_intelligence.predict

The transformer is trained in `notebooks/06_finetune.ipynb` (needs an NVIDIA GPU) and evaluated once in `notebooks/07_final_test.ipynb`.
