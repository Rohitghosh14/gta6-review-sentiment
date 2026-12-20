# Demo Voice-Over Script (`docs/demo/voiceover.md`)

**Voice:** Female prebuilt Gemini TTS (`Aoede`, clear, calm, natural presenter cadence, model `gemini-3.8-flash-tts`)  
**Pronunciation Hints:** `"GTA VI"` -> `"G-T-A six"` | `"TF-IDF"` -> `"T-F-I-D-F"` | `"DistilBERT"` -> `"Distill-BERT"` | `"F1"` -> `"F-one"`  
**Target duration:** ~115 to 125 seconds (~265–285 words)

---

### Segment 1: Project and data (0:00 to 0:15)
Meet Review Reader: a classifier for G-T-A six Metacritic user reviews across PlayStation 5 and Xbox Series X. Deduplicating 51,385 collected posts leaves 50,801 reviews labelled negative 0 to 3, mixed 4 to 6, and positive 7 to 10.

### Segment 2: Three levels and honest results (0:15 to 0:42)
Every split groups by reviewer ID. Level one trains T-F-I-D-F plus Logistic Regression, reaching 0.703 macro F1 on 7,824 English reviews. Level two tests review-bomb rules and shows dropping flagged posts cuts F1 to 0.690. Level three fine-tunes DistilBERT, reaching 0.701. On 10,156 multilingual reviews, Spanish alone improves clearly: 0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097).

### Segment 3: Live analyser walkthrough (0:42 to 1:32)
Select Open the analyser to test the three saved models interactively. Let us pick a mixed English review, select PlayStation 5 or Xbox Series X, and keep TF-IDF chosen. Clicking Analyse returns Mixed, calibrated class probabilities, runtime latency, a brief mixed-tier note, and the top words driving TF-IDF. Now compare against DistilBERT English on CUDA fp16, with automatic CPU fallback when VRAM is full. Next, click the Spanish review. English models display a warning recommending the multilingual model. Switching the radio button to DistilBERT Multilingual activates the loading orb while the transformer executes, updates probabilities for Spanish text, and clears the warning cleanly.

### Segment 4: Limits and scope (1:32 to 1:52)
Mixed reviews remain hardest at 0.352 TF-IDF and 0.366 DistilBERT F1, because adjacent scores such as three and four overlap in wording. This tool classifies review sentiment on one launch snapshot, rather than detecting review bombing.

### Segment 5: Run locally and code layout (1:52 to 2:02)
Run locally on Windows with `uv sync --group app`, `npm ci`, and `app/start.ps1`. Backend code sits in `app/api/` and the React interface lives in `app/frontend/`.
