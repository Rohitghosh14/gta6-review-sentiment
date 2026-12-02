# GTA VI Review Sentiment

Classifying 50K+ Metacritic user reviews of Grand Theft Auto VI (PS5 and Xbox Series X)
as negative, mixed or positive, using TF-IDF and classical ML with sklearn Pipelines.

## Data
- 51,385 reviews (platform, date, score 0-10, text); source: [dataset link]
- Scores are U-shaped: most reviews are 0 or 10
- Labels: negative (0-3), mixed (4-6), positive (7-10)
- Cleaning: removed 41 reviewers who posted the same text with different scores
  and the exact duplicate reviews (51,385 -> 50,801)
- Baseline uses English reviews only (39,097); Portuguese reviews are 71% positive
  versus 40% in English, so mixing languages would let the model learn language as a shortcut

## Method
- Grouped train/test split by reviewer ID (no reviewer in both sets)
- ColumnTransformer: TF-IDF (1-2 grams) for text, imputer + one-hot for platform
- Logistic Regression, class_weight balanced, C=3 (tuned with grouped 5-fold CV)
- Main metric: macro F1, because mixed is only 10% of the data

## Results (test set)
| Model | Accuracy | Mixed F1 | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.843 | 0.141 | 0.640 |
| + balanced weights | 0.808 | 0.377 | 0.706 |
| Linear SVM (balanced) | 0.838 | 0.300 | 0.692 |
| LR balanced, tuned C=3 (final) | 0.820 | 0.352 | 0.703 |
| Ridge regression + cut points | 0.767 | 0.277 | 0.662 |

## What I learned
- Accuracy was misleading: the best-accuracy model had the worst macro F1
- Negative and positive are easy (F1 about 0.85 and 0.91); mixed is hard
- Error analysis: accuracy is 0.89-0.95 at scores 0, 1, 9, 10 but only 0.29 at score 4
  and 0.34 at score 7, so errors come mostly from noisy class borders
- Tried and dropped: Ridge regression, custom mixed weight, probability thresholds.
  None beat balanced Logistic Regression, so the ceiling is about 0.70

## Run it
    uv sync
    uv run python -m gta_review_intelligence.train

Put `reviews.csv` in `data/raw/` first. Data and models are not stored in the repo.

## Next
- Review-bomb detector (score vs text mismatch)
- Fine-tuned multilingual transformer, compared against this baseline