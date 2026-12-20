"""Comprehensive backend and model-parity tests for the Review Reader API."""

from __future__ import annotations

import gc
import logging
import math
import tracemalloc
from typing import Any

import joblib
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from gta_review_intelligence.config import MODEL_PATH, ROOT
from gta_review_intelligence.data import clean_text

from app.api.main import create_app
from app.api.models import ModelRegistry

PARITY_CASES: list[tuple[str, str]] = [
    ("Masterpiece. Best open world ever made.", "playstation-5"),
    ("30 FPS after 13 years? Boring story, total waste of money.", "playstation-5"),
    ("Great graphics but the story is weak and it has bugs.", "playstation-5"),
    ("Los gráficos son increíbles, pero la historia es aburrida.", "xbox-series-x"),
    ("Melhor jogo da geração, Vice City está viva demais!", "playstation-5"),
    ("Unplayable frame drops in downtown chases on Xbox Series X.", "xbox-series-x"),
    ("Incredible soundtrack and map detail, though mission pacing drags.", "playstation-5"),
    ("I waited over a decade for this and the combat still feels clunky.", "xbox-series-x"),
    ("Solid 8/10 open world, worth the upgrade for online co-op alone.", "playstation-5"),
    ("Broken physics and constant crashes on launch night.", "xbox-series-x"),
    ("Looks stunning at sunset, driving physics are fun, plot is predictable.", "playstation-5"),
    ("El mapa es enorme pero las misiones secundarias se sienten repetitivas.", "playstation-5"),
    ("Zero innovation since GTA V, feels like an overpriced expansion.", "xbox-series-x"),
    ("Lucia and Jason carry the whole campaign. Easily my game of the year.", "playstation-5"),
    ("Good visuals, terrible UI menus, mixed feelings overall.", "xbox-series-x"),
    ("Check my stream at https://example.com/clip — amazing lighting!", "playstation-5"),
    ("Meh. Fun for two hours then uninstalled.", "xbox-series-x"),
    ("Not perfect, occasional pop-in, yet the city feels genuinely alive.", "playstation-5"),
    ("Gráficos de locura y una ciudad llena de detalles, me encantó.", "xbox-series-x"),
    ("Terrible optimization, microtransactions everywhere, avoid this mess.", "playstation-5"),
]


@pytest.fixture(scope="module")
def shared_client() -> TestClient:
    app = create_app(rate_limit_per_min=500)
    return TestClient(app)


def test_health_lazy_loading_and_models_endpoint() -> None:
    fresh_app = create_app(rate_limit_per_min=100)
    client = TestClient(fresh_app)

    health_before = client.get("/health")
    assert health_before.status_code == 200
    body_before = health_before.json()
    assert body_before["status"] == "ok"
    assert body_before["models"] == {
        "tfidf": "available",
        "distilbert_en": "available",
        "distilbert_multi": "available",
    }

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    models_data = {m["id"]: m for m in models_resp.json()["models"]}
    assert set(models_data.keys()) == {"tfidf", "distilbert_en", "distilbert_multi"}
    assert models_data["tfidf"]["macro_f1"] == pytest.approx(0.703)
    assert models_data["distilbert_en"]["macro_f1"] == pytest.approx(0.701)
    assert models_data["distilbert_multi"]["macro_f1"] == pytest.approx(0.704)
    assert models_data["distilbert_multi"]["baseline_macro_f1"] == pytest.approx(0.693)
    assert all(m["available"] is True for m in models_data.values())

    pred = client.post(
        "/predict",
        json={
            "text": "Masterpiece. Best open world ever made.",
            "platform": "playstation-5",
            "model": "tfidf",
        },
    )
    assert pred.status_code == 200

    health_after = client.get("/health").json()
    assert health_after["models"]["tfidf"] == "loaded"
    assert health_after["models"]["distilbert_en"] == "available"


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "", "platform": "playstation-5", "model": "tfidf"},
        {"text": "   \n\t   ", "platform": "playstation-5", "model": "tfidf"},
        {"text": "https://example.com/only-link", "platform": "playstation-5", "model": "tfidf"},
        {"text": "a" * 5001, "platform": "playstation-5", "model": "tfidf"},
        {"text": "a" * 6000, "platform": "playstation-5", "model": "tfidf"},
        {"text": "Great game", "platform": "playstation-5", "model": "unknown_model"},
        {"text": "Great game", "platform": "pc-steam", "model": "tfidf"},
    ],
)
def test_validation_errors_return_422(shared_client: TestClient, payload: dict[str, Any]) -> None:
    resp = shared_client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_smoke_sentiments_warnings_and_probability_invariants(shared_client: TestClient) -> None:
    cases = [
        ("Masterpiece. Best open world ever made.", "tfidf", "positive"),
        ("30 FPS after 13 years? Boring story, total waste of money.", "tfidf", "negative"),
        ("Great graphics but the story is weak and it has bugs.", "tfidf", "mixed"),
        ("Masterpiece. Best open world ever made.", "distilbert_en", "positive"),
        ("30 FPS after 13 years? Boring story, total waste of money.", "distilbert_en", "negative"),
    ]
    for text, model_id, expected_label in cases:
        resp = shared_client.post(
            "/predict",
            json={"text": text, "platform": "playstation-5", "model": model_id},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["label"] == expected_label
        assert data["warnings"] == []
        probs = data["probabilities"]
        assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-6)
        assert data["label"] == max(probs, key=probs.get)
        if model_id == "tfidf":
            assert data["why"] is not None
            assert 1 <= len(data["why"]) <= 5

    # Spanish text should trigger non-English suggestion on English models, not multilingual
    es_text = "Los gráficos son increíbles, pero la historia es aburrida."
    en_resp = shared_client.post(
        "/predict",
        json={"text": es_text, "platform": "xbox-series-x", "model": "distilbert_en"},
    ).json()
    assert en_resp["detected_language"] == "es"
    assert any("Multilingual" in w for w in en_resp["warnings"])

    multi_resp = shared_client.post(
        "/predict",
        json={"text": es_text, "platform": "xbox-series-x", "model": "distilbert_multi"},
    ).json()
    assert multi_resp["detected_language"] == "es"
    assert not any("Multilingual" in w for w in multi_resp["warnings"])

    # Short text warning (< 3 words)
    short_resp = shared_client.post(
        "/predict",
        json={"text": "Good game", "platform": "playstation-5", "model": "tfidf"},
    ).json()
    assert any("fewer than 3 words" in w for w in short_resp["warnings"])

    # Long text truncation warning (> 128 tokens)
    long_text = " ".join(["great graphics and story"] * 60)
    assert len(long_text) <= 5000
    trunc_resp = shared_client.post(
        "/predict",
        json={"text": long_text, "platform": "playstation-5", "model": "distilbert_en"},
    ).json()
    assert trunc_resp["truncated"] is True
    assert any("128 tokens" in w for w in trunc_resp["warnings"])


def test_parity_20_reviews_against_direct_models(shared_client: TestClient) -> None:
    assert len(PARITY_CASES) == 20
    max_deltas: dict[str, float] = {"tfidf": 0.0, "distilbert_en": 0.0, "distilbert_multi": 0.0}

    print("\n--- 20 PARITY REVIEWS ---")
    for idx, (text, platform) in enumerate(PARITY_CASES, start=1):
        print(f"  {idx:02d}. [{platform}] {text}")

    # 1. Direct TF-IDF baseline parity (<= 1e-6)
    lr = joblib.load(MODEL_PATH)
    lr_classes = [str(c) for c in lr.classes_]
    for text, platform in PARITY_CASES:
        row = pd.DataFrame({"clean_text": [clean_text(text)], "platform": [platform]})
        direct_raw = lr.predict_proba(row)[0]
        direct_probs = {c: float(p) for c, p in zip(lr_classes, direct_raw)}
        direct_label = str(lr.predict(row)[0])

        api = shared_client.post(
            "/predict", json={"text": text, "platform": platform, "model": "tfidf"}
        )
        assert api.status_code == 200
        data = api.json()
        assert data["label"] == direct_label
        for cls_name in ("negative", "mixed", "positive"):
            diff = abs(float(data["probabilities"][cls_name]) - direct_probs[cls_name])
            max_deltas["tfidf"] = max(max_deltas["tfidf"], diff)
            assert data["probabilities"][cls_name] == pytest.approx(
                direct_probs[cls_name], abs=1e-6
            )

    # 2. Direct DistilBERT parity (<= 1e-3) for both English and Multilingual checkpoints
    for model_id, folder_name in (
        ("distilbert_en", "finetune_128"),
        ("distilbert_multi", "finetune_all_128"),
    ):
        model_dir = ROOT / "models" / folder_name
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        hf_model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        )
        hf_model.eval()
        id2label = {int(k): str(v) for k, v in hf_model.config.id2label.items()}

        with torch.no_grad():
            for text, platform in PARITY_CASES:
                enc = tok(
                    clean_text(text), truncation=True, max_length=128, return_tensors="pt"
                )
                logits = hf_model(**enc).logits[0]
                probs = torch.softmax(logits, dim=-1).tolist()
                direct_probs = {id2label[i]: float(p) for i, p in enumerate(probs)}
                direct_label = max(direct_probs, key=direct_probs.get)

                api = shared_client.post(
                    "/predict",
                    json={"text": text, "platform": platform, "model": model_id},
                )
                assert api.status_code == 200
                data = api.json()
                assert data["label"] == direct_label
                for cls_name in ("negative", "mixed", "positive"):
                    diff = abs(float(data["probabilities"][cls_name]) - direct_probs[cls_name])
                    max_deltas[model_id] = max(max_deltas[model_id], diff)
                    assert data["probabilities"][cls_name] == pytest.approx(
                        direct_probs[cls_name], abs=1e-3
                    )

    print("--- PARITY MAX PROBABILITY DELTAS (20 REVIEWS EACH) ---")
    for model_id in ("tfidf", "distilbert_en", "distilbert_multi"):
        print(f"  {model_id}: max |api - direct| = {max_deltas[model_id]:.8f}")


def test_missing_model_returns_503_and_degraded_health(tmp_path) -> None:
    empty_registry = ModelRegistry(models_dir=tmp_path)
    client = TestClient(create_app(registry=empty_registry))

    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert all(v == "missing" for v in health["models"].values())

    resp = client.post(
        "/predict",
        json={"text": "Great game", "platform": "playstation-5", "model": "tfidf"},
    )
    assert resp.status_code == 503
    assert "not found" in resp.json()["detail"]


def test_cpu_fallback_and_oom_recovery() -> None:
    cpu_registry = ModelRegistry(force_cpu=True)
    cpu_client = TestClient(create_app(registry=cpu_registry))
    resp = cpu_client.post(
        "/predict",
        json={
            "text": "Masterpiece. Best open world ever made.",
            "platform": "playstation-5",
            "model": "distilbert_en",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["label"] == "positive"
    assert cpu_registry._cache["distilbert_en"].device == "cpu"

    # Simulate GPU OOM fallback path cleanly
    loaded = cpu_registry._get_transformer("distilbert_en")
    real_model = loaded.model
    loaded.device = "cuda"

    class OomOnceWrapper:
        def __init__(self, inner: Any) -> None:
            self.inner = inner
            self.calls = 0

        def to(self, *args: Any, **kwargs: Any) -> Any:
            return self.inner.to(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.inner, name)

        def __call__(self, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB")
            return self.inner(**kwargs)

    loaded.model = OomOnceWrapper(real_model)
    try:
        oom_resp = cpu_client.post(
            "/predict",
            json={
                "text": "Masterpiece. Best open world ever made.",
                "platform": "playstation-5",
                "model": "distilbert_en",
            },
        )
        assert oom_resp.status_code == 200
        assert oom_resp.json()["label"] == "positive"
        assert any("fell back to CPU" in w for w in oom_resp.json()["warnings"])
    finally:
        loaded.model = real_model


def test_security_cors_size_cap_rate_limit_and_no_text_logging(
    shared_client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    # CORS allows localhost:5173 and rejects untrusted origin
    ok_cors = shared_client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert ok_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"

    bad_cors = shared_client.options(
        "/predict",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in bad_cors.headers

    # Oversized JSON payload (> 32 KB) returns 413
    oversized_body = '{"text":"' + ("x" * 34000) + '","platform":"playstation-5","model":"tfidf"}'
    too_big = shared_client.post(
        "/predict",
        content=oversized_body,
        headers={"Content-Type": "application/json"},
    )
    assert too_big.status_code == 413

    # Rate limiter returns 429 cleanly
    tight_client = TestClient(create_app(rate_limit_per_min=3))
    for _ in range(3):
        r = tight_client.post(
            "/predict",
            json={"text": "Great game", "platform": "playstation-5", "model": "tfidf"},
        )
        assert r.status_code == 200
    blocked = tight_client.post(
        "/predict",
        json={"text": "Great game", "platform": "playstation-5", "model": "tfidf"},
    )
    assert blocked.status_code == 429

    # Review text must never appear in logs
    sentinel = "UNIQUE_SECRET_REVIEW_SENTINEL_94721"
    with caplog.at_level(logging.DEBUG):
        res = shared_client.post(
            "/predict",
            json={
                "text": f"Great open world {sentinel}",
                "platform": "playstation-5",
                "model": "tfidf",
            },
        )
        assert res.status_code == 200
    assert sentinel not in caplog.text


def test_50_requests_memory_stability(shared_client: TestClient) -> None:
    # Warm up TF-IDF and DistilBERT first so lazy load doesn't skew memory delta
    for m in ("tfidf", "distilbert_en"):
        r = shared_client.post(
            "/predict",
            json={
                "text": "Great graphics but the story is weak and it has bugs.",
                "platform": "playstation-5",
                "model": m,
            },
        )
        assert r.status_code == 200

    gc.collect()
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    for i in range(50):
        model_id = "tfidf" if i % 2 == 0 else "distilbert_en"
        text, platform = PARITY_CASES[i % len(PARITY_CASES)]
        r = shared_client.post(
            "/predict",
            json={"text": text, "platform": platform, "model": model_id},
        )
        assert r.status_code == 200
        assert r.json()["latency_ms"] < 2500

    gc.collect()
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    total_diff_bytes = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno"))
    # Steady-state Python memory growth across 50 requests should stay well under 5 MB
    assert total_diff_bytes < 5 * 1024 * 1024


def test_startup_lifespan_preloads_tfidf() -> None:
    app = create_app(rate_limit_per_min=100, preload_tfidf=True)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["models"]["tfidf"] == "loaded"
        assert health["models"]["distilbert_en"] == "available"
        assert health["models"]["distilbert_multi"] == "available"

        res = client.post(
            "/predict",
            json={
                "text": "Masterpiece. Best open world ever made.",
                "platform": "playstation-5",
                "model": "tfidf",
            },
        )
        assert res.status_code == 200
        assert res.json()["latency_ms"] < 500
