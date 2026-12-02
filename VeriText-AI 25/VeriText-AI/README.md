# VeriText AI – Intelligent AI-Generated Text Detection and Analysis System

VeriText AI estimates whether a piece of writing is **human-written** or **AI-generated**.
Paste text or upload a PDF / DOCX / TXT file; a Hugging Face RoBERTa classifier
(`Hello-SimpleAI/chatgpt-detector-roberta`) scores the whole document and every sentence, and the
dashboard shows probabilities, a certainty meter, text statistics, a sentence heat-strip and a
downloadable PDF report.

> **All percentages are model estimates, not proof of authorship.** AI detectors produce false
> positives and false negatives, especially on short, edited, translated or mixed-origin text.
> No accuracy figure is claimed anywhere in this project — measure it yourself with `ml/evaluate.py`.

## Architecture

```
VeriText-AI/
├── frontend/            HTML + CSS + vanilla JS (no build step)
│   ├── index.html       single-page app: Home, AI Detector, How It Works, About, Contact, History
│   ├── css/styles.css   dark-navy/blue/purple theme with light & dark mode
│   └── js/              config.js · api.js · charts.js · app.js
├── backend/             FastAPI service
│   └── app/
│       ├── main.py, config.py, errors.py
│       ├── api/routes.py
│       ├── schemas/     request.py, response.py (Pydantic)
│       └── services/    ml_detector.py (HF model) · detector.py (pipeline) · preprocessing.py (spaCy)
│                        parser.py (PDF/DOCX/TXT) · statistics.py · history.py (SQLite) · report.py (PDF)
├── ml/                  prepare_hc3.py · train_tfidf.py · evaluate.py
├── data/  models/  uploads/
└── tests/               test_api.py · test_preprocessing.py · test_detector.py
```

Pipeline: *validate → extract (in memory) → normalise & segment (spaCy) → chunk to ≤512 tokens →
RoBERTa softmax → aggregate → classify → statistics/summary → JSON.*

### How the model is used
* Loaded with `AutoTokenizer` + `AutoModelForSequenceClassification` (PyTorch); downloaded on first use and cached by Hugging Face.
* **Label order is never assumed.** The Human and ChatGPT class indices are resolved from `model.config.id2label`. If labels are ambiguous (e.g. `LABEL_0/1`) the backend refuses to run rather than guess (override with `HUMAN_LABEL_INDEX` / `AI_LABEL_INDEX`).
* **Long documents:** split on sentence boundaries into chunks that fit the context window; document probability = **token-count-weighted mean** of chunk probabilities.
* **Sentence level:** each sentence is scored independently (less context ⇒ less reliable; sentences under 8 words are flagged).
* **Classification:** AI ≥ 60% → *Likely AI-generated*; ≤ 40% → *Likely human-written*; otherwise *Inconclusive* (thresholds configurable). "Certainty" = the larger of the two probabilities — how decisive the model is, **not** accuracy.
* If the model cannot be downloaded/loaded the API returns **503 with a clear error** — never a fake result.

## Setup

Requirements: Python 3.10+, ~2 GB free disk (PyTorch + model), internet on first run.

### 1. Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm     # recommended (falls back to a rule-based splitter if absent)
cp .env.example .env                 # Windows: copy .env.example .env
uvicorn app.main:app --reload
```
* API: http://127.0.0.1:8000 · Docs: http://127.0.0.1:8000/docs · Health: http://127.0.0.1:8000/api/health
* The model downloads in the background at startup (`PRELOAD_MODEL=true`). The navbar badge shows *Model loading… → Model ready*.

### 2. Frontend
No Node.js or build is needed. From the project root:
```bash
cd frontend
python -m http.server 5173
```
Open **http://localhost:5173**. The backend URL is set in `frontend/js/config.js` (`API_BASE_URL`, default `http://127.0.0.1:8000`). Set `CONTACT_EMAIL` there too — the Contact form opens the visitor's email app addressed to it.

CORS allows `localhost`/`127.0.0.1` on ports 5173 and 8080; change `ALLOWED_ORIGINS` in `backend/.env` for other origins.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Backend + model status (`?load=true` triggers loading) |
| POST | `/api/analyze/text` | `{ "text": "...", "filename": null }` → full analysis |
| POST | `/api/analyze/file` | multipart `file` (PDF/DOCX/TXT) → extract + analyze |
| POST | `/api/analyze/sentence` | `{ "sentences": [...] }` or `{ "text": "..." }` → per-sentence scores |
| POST | `/api/report` | analysis JSON → PDF report |
| GET/DELETE | `/api/history`, `/api/history/{id}`, `/api/history/{id}/report` | history list / delete / summary report |

Errors use `{ "success": false, "error": { "code", "message" } }`.

## HC3 dataset, baseline and evaluation

```bash
pip install -r backend/requirements.txt         # if not already installed
python ml/prepare_hc3.py                        # downloads HC3 all.jsonl from the Hub -> data/hc3_{train,val,test}.csv
python ml/train_tfidf.py                        # TF-IDF + Logistic Regression -> models/*.joblib
python ml/evaluate.py --model tfidf --split test
python ml/evaluate.py --model transformer --split test --limit 500   # slow on CPU; random subset
```
* Labels: `0` = human, `1` = AI. Splits (default 80/10/10) are made **by question**, so answers to the same question never appear in different splits; duplicate texts across splits are removed.
* Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix → printed and saved to `models/eval_*.json`.
* The TF-IDF baseline and the transformer are **separate models**; their outputs are never combined.
* ⚠ `chatgpt-detector-roberta` was itself trained on HC3. Its HC3 test scores likely **overstate** real-world performance — test on your own data too.
* The web app uses the transformer. The TF-IDF model is an academic baseline for comparison.

## Tests
```bash
pip install -r backend/requirements.txt
pytest tests -q                              # fast tests (API plumbing uses a clearly-marked stub detector)
RUN_MODEL_TESTS=1 pytest tests -q            # also runs real-model tests (downloads the model)
```
Covered: health, text/file/sentence endpoints, empty/short/oversized input, unsupported/mismatched/corrupted files, long documents, model-load failure (503), PDF report, history, label mapping, probability validity, chunking.

## Security & privacy
Input and upload validation (extension, MIME, magic bytes, size, page limit), bounded reads, request-size middleware, CORS allow-list, safe error messages, configuration via environment variables. Uploads are parsed **in memory** — nothing is executed or written to disk. History stores only metadata (never the submitted text); report sentence details exist only for the analysis you just ran.

## Known limitations
* Scanned/image-only PDFs are rejected (no OCR).
* The detector targets ChatGPT-style English text; other languages and other AI systems are less reliable.
* CPU inference on long documents can take a while; a GPU is used automatically if available.
* Analysis history has no authentication (intended for local/demo use).
* The frontend is plain HTML/CSS/JS rather than React/Tailwind, by request.
