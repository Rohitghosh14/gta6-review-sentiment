import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import Trainer

MODEL_NAME = "distilbert-base-multilingual-cased"
LABEL2ID = {"negative": 0, "mixed": 1, "positive": 2}
NAMES = ["negative", "mixed", "positive"]


class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok, max_length):
        self.enc = tok(texts, truncation=True, max_length=max_length)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


def make_ds(df, tok, max_length=128):
    return ReviewDataset(df["clean_text"].tolist(), df["y"].tolist(), tok, max_length)


def compute_metrics(p):
    pred = p.predictions.argmax(axis=1)
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro")}


def balanced_weights(y):
    counts = np.bincount(y, minlength=3)
    return torch.tensor(len(y) / (3 * counts), dtype=torch.float)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device)
        loss = nn.CrossEntropyLoss(weight=w)(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss