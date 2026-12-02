import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from gta_review_intelligence.config import INTERIM_PATH, MODEL_PATH, SEED
from gta_review_intelligence.data import clean_text, make_label


def build_pipeline():
    text_recipe = TfidfVectorizer(ngram_range=(1, 2), min_df=3)
    categorical_recipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("text", text_recipe, "clean_text"),
        ("cat", categorical_recipe, ["platform"]),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(C=3, class_weight="balanced", max_iter=1000)),
    ])


def main():
    df = pd.read_csv(INTERIM_PATH)
    df["clean_text"] = df["review_text"].apply(clean_text)
    df["label"] = make_label(df["score"])

    X = df[["clean_text", "platform"]]
    y = df["label"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(X, y, groups=df["review_id"]))

    model = build_pipeline()
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    print(classification_report(y.iloc[test_idx], model.predict(X.iloc[test_idx]), digits=3))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("saved:", MODEL_PATH)


if __name__ == "__main__":
    main()