"""Generate female Gemini TTS voice-over segments into scratch/demo_audio/ without logging secrets."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import wave
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_AUDIO_DIR = Path(
    r"C:\Users\rohit\.gemini\antigravity\brain\421787ec-050d-4e32-862d-7103309c2d5f\scratch\demo_audio"
)

SEGMENTS: list[dict[str, str]] = [
    {
        "id": "seg1",
        "spoken": (
            "Meet Review Reader: a classifier for G T A six Metacritic user reviews across PlayStation 5 and Xbox Series X. "
            "Deduplicating 51,385 collected posts leaves 50,801 reviews labelled negative 0 to 3, mixed 4 to 6, and positive 7 to 10."
        ),
        "caption": (
            "Meet Review Reader: GTA VI Metacritic sentiment across PS5 & Xbox Series X. "
            "50,801 cleaned reviews: negative (0-3), mixed (4-6), positive (7-10)."
        ),
    },
    {
        "id": "seg2",
        "spoken": (
            "Every split groups by reviewer I D. Level one trains T F I D F plus Logistic Regression, reaching 0.703 macro F one on 7,824 English reviews. "
            "Level two tests review-bomb rules and shows dropping flagged posts cuts F one to 0.690. "
            "Level three fine-tunes Distill-BERT, reaching 0.701. "
            "On 10,156 multilingual reviews, Spanish alone improves clearly: 0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097)."
        ),
        "caption": (
            "TF-IDF (0.703 F1) tied DistilBERT (0.701 F1). Spanish gain across 10,156 reviews: "
            "0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097)."
        ),
    },
    {
        "id": "seg3",
        "spoken": (
            "Select Open the analyser to test the three saved models interactively. "
            "Let us pick a mixed English review, select PlayStation 5 or Xbox Series X, and keep T F I D F chosen. "
            "Clicking Analyse returns Mixed, calibrated class probabilities, runtime latency, a brief mixed-tier note, "
            "and the top words driving T F I D F. "
            "Now compare against Distill-BERT English on CUDA fp16, with automatic CPU fallback when V-RAM is full. "
            "Next, click the Spanish review. English models display a warning recommending the multilingual model. "
            "Switching the radio button to Distill-BERT Multilingual activates the loading orb while the transformer executes, "
            "updates probabilities for Spanish text, and clears the warning cleanly."
        ),
        "caption": (
            "Live Analyser: sample chips, PS5 / Xbox Series X toggle, TF-IDF top words, "
            "ThinkingOrb loading indicator, and Multilingual support for Spanish."
        ),
    },
    {
        "id": "seg4",
        "spoken": (
            "Mixed reviews remain hardest at zero point three five two T F I D F and zero point three six six Distill-BERT F one, "
            "because adjacent scores such as three and four overlap in wording. "
            "This tool classifies review sentiment on one launch snapshot, rather than detecting review bombing."
        ),
        "caption": (
            "Mixed reviews stay weakest (0.352 TF-IDF, 0.366 DistilBERT F1) due to overlapping 3 vs 4 borders; "
            "sentiment classifier only, not a review-bomb detector."
        ),
    },
    {
        "id": "seg5",
        "spoken": (
            "Run locally on Windows with u-v sync group app, n-p-m c-i, and app start dot P S one. "
            "Backend code sits in app A P I and the React U I lives in app frontend."
        ),
        "caption": (
            "Run locally: uv sync --group app, npm --prefix app/frontend ci, .\\app\\start.ps1. "
            "Code: app/api/ & app/frontend/."
        ),
    },
]


def _load_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    raise RuntimeError("GEMINI_API_KEY was not found in environment or .env")


def _extract_audio_bytes(resp_json: dict) -> tuple[bytes, str]:
    candidates = resp_json.get("candidates") or []
    for cand in candidates:
        parts = (cand.get("content") or {}).get("parts") or []
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                raw = base64.b64decode(inline["data"])
                mime = str(inline.get("mimeType") or inline.get("mime_type") or "audio/L16")
                return raw, mime

    for step in resp_json.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for item in step.get("content") or []:
            if item.get("type") == "audio" and item.get("data"):
                raw = base64.b64decode(item["data"])
                mime = str(item.get("mime_type") or "audio/wav")
                return raw, mime

    raise RuntimeError(f"No audio payload found in Gemini response keys: {list(resp_json.keys())}")


def _write_wav(path: Path, raw_bytes: bytes, mime_type: str) -> float:
    if raw_bytes[:4] == b"RIFF":
        path.write_bytes(raw_bytes)
    else:
        rate = 24000
        if "rate=" in mime_type:
            try:
                rate = int(mime_type.split("rate=", 1)[1].split(";", 1)[0])
            except ValueError:
                rate = 24000
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(raw_bytes)
    return _wav_duration(path)


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return round(wf.getnframes() / float(wf.getframerate()), 3)


def _retry_delay_seconds(err_text: str) -> float:
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_text, re.IGNORECASE)
    if m:
        return min(90.0, float(m.group(1)) + 2.0)
    return 25.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", nargs="*", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    SCRATCH_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    target_ids = set(args.segments) if args.segments else {s["id"] for s in SEGMENTS}
    need_api = any(args.force or not (SCRATCH_AUDIO_DIR / f"{s['id']}.wav").is_file() for s in SEGMENTS if s["id"] in target_ids)
    api_key = _load_api_key() if need_api else ""
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash-tts:generateContent"

    results = []
    with httpx.Client(timeout=120.0) as client:
        api_calls = 0
        for seg in SEGMENTS:
            wav_path = SCRATCH_AUDIO_DIR / f"{seg['id']}.wav"
            should_regen = (seg["id"] in target_ids) and (args.force or not wav_path.is_file())
            if should_regen:
                if api_calls > 0:
                    time.sleep(22.0)
                payload = {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "text": seg["spoken"],
                                    "speechMetadata": {
                                        "style": "clear, warm, natural female portfolio narrator, fluent brisk technical pacing"
                                    },
                                }
                            ],
                        }
                    ],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {
                                    "voiceName": "Aoede",
                                }
                            }
                        },
                    },
                }
                for attempt in range(4):
                    resp = client.post(
                        url,
                        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                        json=payload,
                    )
                    api_calls += 1
                    if resp.status_code == 200:
                        audio_bytes, mime = _extract_audio_bytes(resp.json())
                        duration_s = _write_wav(wav_path, audio_bytes, mime)
                        print(f"{seg['id']}: {duration_s:.3f}s ({mime}) -> {wav_path.name}")
                        break
                    if resp.status_code == 429 and attempt < 3:
                        wait_s = _retry_delay_seconds(resp.text)
                        print(f"{seg['id']}: HTTP 429, waiting {wait_s:.1f}s before retry...")
                        time.sleep(wait_s)
                        continue
                    raise RuntimeError(
                        f"TTS request failed for {seg['id']} with HTTP {resp.status_code}: {resp.text[:1200]}"
                    )
            else:
                duration_s = _wav_duration(wav_path)
                print(f"{seg['id']}: {duration_s:.3f}s (cached) -> {wav_path.name}")

            results.append(
                {
                    "id": seg["id"],
                    "wav_path": str(wav_path),
                    "duration_s": duration_s,
                    "caption": seg["caption"],
                }
            )

    meta_path = SCRATCH_AUDIO_DIR / "segments_meta.json"
    meta_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    total = sum(r["duration_s"] for r in results)
    print(f"Total raw speech duration: {total:.3f}s -> {meta_path}")


if __name__ == "__main__":
    main()
