import re
import pandas as pd
from gta_review_intelligence.config import LABEL_BINS, LABELS


def clean_text(text):
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_label(score):
    return pd.cut(score, bins=LABEL_BINS, labels=LABELS)