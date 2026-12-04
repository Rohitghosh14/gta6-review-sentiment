import joblib
import pandas as pd

from gta_review_intelligence.config import MODEL_PATH
from gta_review_intelligence.data import clean_text


def predict_review(text, platform="playstation-5"):
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame({"clean_text": [clean_text(text)], "platform": [platform]})
    label = model.predict(row)[0]
    proba = dict(zip(model.classes_, model.predict_proba(row)[0].round(2)))
    return label, proba


if __name__ == "__main__":
    print(predict_review("Great graphics but the story is weak and it has bugs."))