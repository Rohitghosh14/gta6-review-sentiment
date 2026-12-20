"""Lazy model loader and inference engine wrapping gta_review_intelligence."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

from gta_review_intelligence.config import ROOT
from gta_review_intelligence.data import clean_text

from app.api.schemas import (
    ModelIdType,
    ModelInfo,
    ModelStateType,
    PlatformType,
    PredictResponse,
    Probabilities,
    SentimentType,
    SignalContribution,
)

DetectorFactory.seed = 0

SENTIMENT_ORDER: tuple[SentimentType, ...] = ("negative", "mixed", "positive")
MAX_TRANSFORMER_TOKENS = 128

MODEL_SPECS: dict[ModelIdType, dict[str, Any]] = {
    "tfidf": {
        "name": "TF-IDF + Logistic Regression",
        "description": "Fast linear baseline on CPU using word 1-2 grams and platform.",
        "languages": "English (trained on 31,273 EN reviews)",
        "test_set": "English test set (7,824 reviews)",
        "macro_f1": 0.703,
        "baseline_macro_f1": None,
    },
    "distilbert_en": {
        "name": "DistilBERT (English)",
        "description": "135M multilingual DistilBERT fine-tuned on English reviews.",
        "languages": "English (trained on 31,273 EN reviews)",
        "test_set": "English test set (7,824 reviews)",
        "macro_f1": 0.701,
        "baseline_macro_f1": 0.703,
    },
    "distilbert_multi": {
        "name": "DistilBERT (Multilingual)",
        "description": "Multilingual DistilBERT lifts Spanish F1 from 0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097).",
        "languages": "All languages (40,645 train reviews)",
        "test_set": "All-language test set (10,156 reviews)",
        "macro_f1": 0.704,
        "baseline_macro_f1": 0.693,
    },
}


class ModelUnavailableError(RuntimeError):
    """Raised when a requested model artifact is missing on disk."""


class EmptyAfterCleaningError(ValueError):
    """Raised when cleaning removes all content from the review text."""


@dataclass
class LoadedTransformer:
    tokenizer: Any
    model: Any
    device: str


def _detect_language(text: str) -> str:
    try:
        lang = str(detect(text))
    except LangDetectException:
        return "unknown"
    # langdetect is unreliable on short (< 40 char) pure-ASCII fragments such as
    # "Masterpiece. Best open world ever made." (which triggers a false 'nl' hit)
    if lang != "en" and len(text) < 40 and text.isascii():
        return "unknown"
    return lang


def _has_hf_weights(model_dir: Path) -> bool:
    if not (model_dir / "config.json").is_file():
        return False
    has_weights = (model_dir / "model.safetensors").is_file() or (
        model_dir / "pytorch_model.bin"
    ).is_file()
    has_tokenizer = (model_dir / "tokenizer.json").is_file() or (
        model_dir / "tokenizer_config.json"
    ).is_file()
    return has_weights and has_tokenizer


class ModelRegistry:
    """Thread-safe lazy loader and predictor for the three saved models."""

    def __init__(
        self,
        models_dir: Path | None = None,
        force_cpu: bool | None = None,
    ) -> None:
        self.models_dir = models_dir if models_dir is not None else ROOT / "models"
        env_force_cpu = os.getenv("FORCE_CPU", "").strip().lower() in {"1", "true", "yes"}
        self.force_cpu = env_force_cpu if force_cpu is None else force_cpu
        self._cache: dict[ModelIdType, Any] = {}
        self._locks: dict[ModelIdType, threading.Lock] = {
            "tfidf": threading.Lock(),
            "distilbert_en": threading.Lock(),
            "distilbert_multi": threading.Lock(),
        }
        self._lang_lock = threading.Lock()

    def _artifact_path(self, model_id: ModelIdType) -> Path:
        if model_id == "tfidf":
            return self.models_dir / "baseline_lr.joblib"
        if model_id == "distilbert_en":
            return self.models_dir / "finetune_128"
        return self.models_dir / "finetune_all_128"

    def is_available(self, model_id: ModelIdType) -> bool:
        path = self._artifact_path(model_id)
        if model_id == "tfidf":
            return path.is_file()
        return path.is_dir() and _has_hf_weights(path)

    def status_for(self, model_id: ModelIdType) -> ModelStateType:
        if model_id in self._cache:
            return "loaded"
        if self.is_available(model_id):
            return "available"
        return "missing"

    def health_map(self) -> dict[ModelIdType, ModelStateType]:
        return {
            "tfidf": self.status_for("tfidf"),
            "distilbert_en": self.status_for("distilbert_en"),
            "distilbert_multi": self.status_for("distilbert_multi"),
        }

    def list_models(self) -> list[ModelInfo]:
        items: list[ModelInfo] = []
        for model_id in ("tfidf", "distilbert_en", "distilbert_multi"):
            spec = MODEL_SPECS[model_id]
            status = self.status_for(model_id)
            items.append(
                ModelInfo(
                    id=model_id,
                    name=spec["name"],
                    description=spec["description"],
                    available=status != "missing",
                    status=status,
                    languages=spec["languages"],
                    test_set=spec["test_set"],
                    macro_f1=spec["macro_f1"],
                    baseline_macro_f1=spec["baseline_macro_f1"],
                )
            )
        return items

    def _get_tfidf(self) -> Any:
        if "tfidf" in self._cache:
            return self._cache["tfidf"]
        with self._locks["tfidf"]:
            if "tfidf" in self._cache:
                return self._cache["tfidf"]
            path = self._artifact_path("tfidf")
            if not path.is_file():
                raise ModelUnavailableError("Saved model 'tfidf' was not found on disk.")
            self._cache["tfidf"] = joblib.load(path)
            return self._cache["tfidf"]

    def _use_cuda(self) -> bool:
        if self.force_cpu:
            return False
        import torch

        return bool(torch.cuda.is_available())

    def _get_transformer(self, model_id: ModelIdType) -> LoadedTransformer:
        if model_id in self._cache:
            return self._cache[model_id]
        with self._locks[model_id]:
            if model_id in self._cache:
                return self._cache[model_id]
            model_dir = self._artifact_path(model_id)
            if not (model_dir.is_dir() and _has_hf_weights(model_dir)):
                raise ModelUnavailableError(f"Saved model '{model_id}' was not found on disk.")
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_dir, local_files_only=True
            )
            model.eval()
            device = "cuda" if self._use_cuda() else "cpu"
            if device == "cuda":
                try:
                    model = model.to("cuda")
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()
                        model = model.to("cpu")
                        device = "cpu"
                    else:
                        raise
            loaded = LoadedTransformer(tokenizer=tokenizer, model=model, device=device)
            self._cache[model_id] = loaded
            return loaded

    def _tfidf_why(
        self, pipeline: Any, cleaned_text: str, predicted_label: SentimentType
    ) -> list[SignalContribution] | None:
        try:
            prep = pipeline.named_steps["prep"]
            clf = pipeline.named_steps["clf"]
            tfidf_vec = prep.named_transformers_["text"]
            feature_names = tfidf_vec.get_feature_names_out()
            class_idx = list(pipeline.classes_).index(predicted_label)
            coefs = clf.coef_[class_idx, : len(feature_names)]
            row_vec = tfidf_vec.transform([cleaned_text])
            contributions: list[tuple[str, float]] = []
            for feat_idx, val in zip(row_vec.indices, row_vec.data):
                score = float(val * coefs[feat_idx])
                if score > 0.0:
                    contributions.append((str(feature_names[feat_idx]), score))
            contributions.sort(key=lambda item: item[1], reverse=True)
            if not contributions:
                return None
            return [
                SignalContribution(term=term, score=round(score, 4))
                for term, score in contributions[:5]
            ]
        except Exception:
            return None

    def _run_tfidf(
        self, cleaned_text: str, platform: PlatformType
    ) -> tuple[SentimentType, dict[SentimentType, float], list[SignalContribution] | None]:
        pipeline = self._get_tfidf()
        row = pd.DataFrame({"clean_text": [cleaned_text], "platform": [platform]})
        raw_probs = pipeline.predict_proba(row)[0]
        raw_map = {str(cls_name): float(p) for cls_name, p in zip(pipeline.classes_, raw_probs)}
        ordered: dict[SentimentType, float] = {cls_name: raw_map[cls_name] for cls_name in SENTIMENT_ORDER}
        label: SentimentType = max(SENTIMENT_ORDER, key=lambda name: ordered[name])
        why = self._tfidf_why(pipeline, cleaned_text, label)
        return label, ordered, why

    def _run_transformer(
        self, model_id: ModelIdType, cleaned_text: str
    ) -> tuple[SentimentType, dict[SentimentType, float], bool, list[str]]:
        import torch

        loaded = self._get_transformer(model_id)
        warnings: list[str] = []

        check_ids = loaded.tokenizer(
            cleaned_text,
            truncation=True,
            max_length=MAX_TRANSFORMER_TOKENS + 1,
            add_special_tokens=True,
        )["input_ids"]
        truncated = len(check_ids) > MAX_TRANSFORMER_TOKENS

        enc = loaded.tokenizer(
            cleaned_text,
            truncation=True,
            max_length=MAX_TRANSFORMER_TOKENS,
            return_tensors="pt",
        )

        with self._locks[model_id]:
            with torch.no_grad():
                try:
                    inputs = {k: v.to(loaded.device) for k, v in enc.items()}
                    if loaded.device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            logits = loaded.model(**inputs).logits[0]
                    else:
                        logits = loaded.model(**inputs).logits[0]
                except RuntimeError as exc:
                    if loaded.device == "cuda" and "out of memory" in str(exc).lower():
                        loaded.model.to("cpu")
                        loaded.device = "cpu"
                        torch.cuda.empty_cache()
                        cpu_inputs = {k: v.to("cpu") for k, v in enc.items()}
                        logits = loaded.model(**cpu_inputs).logits[0]
                        warnings.append("GPU out of memory; fell back to CPU inference.")
                    else:
                        raise

        probs_list = torch.softmax(logits.float(), dim=-1).cpu().tolist()
        id2label = {int(k): str(v) for k, v in loaded.model.config.id2label.items()}
        mapped = {id2label[idx]: float(prob) for idx, prob in enumerate(probs_list)}
        ordered: dict[SentimentType, float] = {cls_name: mapped[cls_name] for cls_name in SENTIMENT_ORDER}
        label: SentimentType = max(SENTIMENT_ORDER, key=lambda name: ordered[name])
        return label, ordered, truncated, warnings

    def predict(
        self, text: str, platform: PlatformType, model_id: ModelIdType
    ) -> PredictResponse:
        t0 = time.perf_counter()
        cleaned = clean_text(text)
        if not cleaned:
            raise EmptyAfterCleaningError(
                "Review text is empty after removing URLs and whitespace."
            )

        with self._lang_lock:
            detected_language = _detect_language(cleaned)

        warnings: list[str] = []
        why: list[SignalContribution] | None = None
        truncated = False

        if model_id == "tfidf":
            label, ordered, why = self._run_tfidf(cleaned, platform)
        else:
            label, ordered, truncated, runtime_warnings = self._run_transformer(
                model_id, cleaned
            )
            warnings.extend(runtime_warnings)

        if detected_language not in ("en", "unknown") and model_id in (
            "tfidf",
            "distilbert_en",
        ):
            warnings.append(
                f"Detected non-English text ({detected_language}). "
                "Try DistilBERT (Multilingual) for non-English reviews."
            )

        if len(cleaned.split()) < 3:
            warnings.append(
                "Review has fewer than 3 words; prediction may be unreliable."
            )

        if truncated:
            warnings.append(
                "Review exceeded 128 tokens and was truncated for transformer inference."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            label=label,
            probabilities=Probabilities(**ordered),
            model=model_id,
            latency_ms=latency_ms,
            truncated=truncated,
            detected_language=detected_language,
            warnings=warnings,
            why=why,
        )
