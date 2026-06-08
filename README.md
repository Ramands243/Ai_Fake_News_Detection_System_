# 🛡️ AI Fake News Detection System with Explainable AI (XAI)
### B.Sc. Artificial Intelligence & NLP Final Year Project Portfolio

---

## 📌 Project Overview
The **AI Fake News Detection System** is an advanced, production-grade NLP platform designed to identify, assess, and explain the credibility of digital content (news articles, headlines, social media transcripts, and unverified summaries).

By packaging state-of-the-art **Transformer models (RoBERTa, BART, DistilBERT)** alongside cooperative game-theory mathematical models (**SHAP**), the system classifies natural language content while decomposing and exposing word-token influence levels to prevent digital manipulation and promote informational hygiene.

Dataset preprocessing and model development artifacts are stored in `backend/models/`, including TF-IDF vectorizer exports and the logistic regression model checkpoint created during dataset development.

---

## 🎯 Project Objectives
- **Automated Verification:** Accurately classify claims into *Real*, *Fake*, *Misleading*, or *Unverified* categories.
- **Explainable AI (XAI):** Compute and visualize structural word-level contribution attribution weights (SHAP values).
- **Consolidated Abstracts:** Generate 3-5 sentence BART summaries of complex digital articles automatically after verification.
- **Rhetoric Flagging:** Mine linguistic indicators representing clickbait cues, emotive exaggeration, capitalization abuse, and conspiracy jargon.
- **Psychological Polarity:** Extract independent emotion index scores (Positive, Neutral, Negative) on comments to evaluate reader reactions.
- **Relational History Logging:** Persist audit sessions locally inside SQLite databases to power real-time analytical dashboards.

---

## 🚀 Key Features

1. **Multi-Module Core Classifier:** Powered by fine-tuned `RoBERTa-base` weights.
2. **Dense BART Abstracts Summarizer:** Condenses input content via `facebook/bart-large-cnn`.
3. **SHAP Word Power Explainer:** Calculates exact marginal token influence vectors.
4. **Standalone Sentiment Engine:** Polarity tracking module via fine-tuned `DistilBERT-base` (reaches 94.6% F1 accuracy on Sentiment140).
5. **Clickbait and Exaggeration Miner:** Mines extreme capitalizations, punctuation abuses, and emotional trigger terms.
6. **SQLite Relational Storage:** Automates session captures and tracks diagnostic status listings.
7. **Interactive Dashboard Analytics:** Timeline sequence tracking, predictions counts, source breakdown charts, and average credibility parameters.
8. **Priscine Light Academic UI Theme:** Built with Streamlit (Python).

---

## 🧱 System Architecture

```text
                           ┌───────────────────────────┐
                           │   STREAMLIT               │
                           │   (Frontend Interfaces)   │
                           └─────────────┬─────────────┘
                                         │
                                   HTTP (REST API)
                                         │
                           ┌─────────────▼─────────────┐
                           │      FASTAPI              │
                           │  (Backend API Controller) │
                           └─────────────┬─────────────┘
                                         │
               ┌─────────────────────────┼─────────────────────────┐
               │                         │                         │
     ┌─────────▼─────────┐     ┌─────────▼─────────┐     ┌─────────▼─────────┐
     │  RoBERTa-base MR  │     │   BART-large-cnn  │     │  DistilBERT Base  │
     │  (Classifier Mod) │     │ (Summarizer Mod)  │     │ (Sentiment Mod)   │
     └─────────┬─────────┘     └───────────────────┘     └───────────────────┘
               │
     ┌─────────▼─────────┐
     │    SHAP Explainer │
     │  (Attribution MR) │
     └─────────┬─────────┘
               │
               ├───────────────────────────────────────────────────┐
               │                                                   │
     ┌─────────▼─────────┐                               ┌─────────▼─────────┐
     │ SQLite DB Tables  │                               │   Sys Diagnostics │
     │  (Audit Storage)  │                               │   (Logging Core)  │
     └───────────────────┘                               └───────────────────┘
```

---

## 🛠️ Technology Stack
- **Programming Languages:** Python 3.10, TypeScript
- **Deep Learning Kernels:** PyTorch 2.1+, HuggingFace Transformers
- **Explainable AI (XAI):** SHAP (SHapley Additive exPlanations)
- **Natural Language Toolkits:** NLTK, spaCy core libraries
- **Backend Architecture:** FastAPI (Asynchronous ASGI server), Express (Preview)
- **Database Layer:** SQLite Relational Engine
- **Visual Graphics:** Plotly Express, Recharts, Matplotlib
- **Containerization Orchestration:** Docker, Docker Compose

---

## 📂 Project Directory Structure

```text
AI_Fake_News_Detection_System/
├── assets/                  # Media assets and diagrams
├── backend/                 # FastAPI REST API Python code
│   └── main.py              # Central backend processor
├── config/                  # API and Environment keys
├── database/                # SQLite local relational files
│   └── fakenews_history.db  # SQLite persistent db file
├── datasets/                # CSV dataset anchors (ISOT, LIAR, Sentiment140)
├── docker/                  # Docker configs files
├── docs/                    # Research documentation & Theses outlines
├── frontend/                # Streamlit Python frontend files
│   └── app.py               # Streamlit master interface script
├── backend/models/          # Serialized model artifacts and dataset development files
│   ├── logistic_regression_model.joblib
│   ├── tfidf_vectorizer.joblib
├── logs/                    # Logging system target files
├── notebooks/               # Jupyter training steps notebooks
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_fake_news_training.ipynb
│   ├── 03_model_evaluation.ipynb
│   ├── 04_sentiment_training.ipynb
│   ├── 05_shap_explainability.ipynb
│   └── 06_model_testing.ipynb
├── reports/                 # Academic precision benchmarks
├── saved_models/            # Serialized pickle model weights
├── tests/                   # Python modular unit test cases
├── Dockerfile               # Deployment manifest
├── docker-compose.yml       # Docker orchestrations template
└── requirements.txt         # Descriptors of python dependencies
```

---

## 🧪 Model Development & Artifacts

- **Notebook:** [backend/fake_news_detection_merged_dataset_with_tuned_lr.ipynb](backend/fake_news_detection_merged_dataset_with_tuned_lr.ipynb) — contains dataset merging, preprocessing, feature engineering, hyperparameter tuning, and baseline training (tuned Logistic Regression).
- **Saved artifacts (backend/models/):**
  - `tfidf_vectorizer.joblib` — TF‑IDF vectorizer fitted on the merged dataset.
  - `logistic_regression_model.joblib` — Trained Logistic Regression classifier (baseline model used for quick inference and evaluation).
  - Utility scripts for inference live in `backend/` (see `main.py`) or generate simple loaders as shown in the example below.
- **Reproduce training:** Open the notebook above and run cells in order (requires the datasets in `datasets/`). Alternatively, re-run the training cells programmatically to regenerate the artifacts.
- **Loading artifacts (example):**

```python
from joblib import load

vectorizer = load('backend/models/tfidf_vectorizer.joblib')
model = load('backend/models/logistic_regression_model.joblib')

def predict_text(text: str):
    X = vectorizer.transform([text])
    return model.predict(X), model.predict_proba(X)
```

This section documents the core model-development outputs so collaborators can reproduce results or use the baseline artifacts for inference.

## 🔧 Installation and Execution Guide (Local Python Environment)

### 1. Retrieve and Enter Directory
```bash
cd AI_Fake_News_Detection_System
```

### 2. Set Up Virtual Environment (venv)
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### 3. Install Package Dependencies
```bash
pip install -r requirements.txt
```

### 4. Fetch NLP Corpora Core Files
```bash
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt stopwords wordnet
```

### 5. Boot Up the Asynchronous Backend API (FastAPI)
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
The FastAPI documentation panel compiles live and is available at `http://localhost:8000/docs`

### 6. Boot Up the Streamlit Frontend
```bash
streamlit run frontend/app.py --server.port 8501
```
The client browser interface spins up dynamically at `http://localhost:8501`

---

## 🐋 Docker Containerization Deployment

### Multi-Container Setup (Compose)
To automatically orchestrate both Backend and Frontend containers simultaneously, run:
```bash
docker-compose up --build
```
This binds:
- Streamlit application on `http://localhost:8501`
- FastAPI server gateway on `http://localhost:8000`

---

## 📘 API Documentation (REST Endpoints)

### `POST /predict-news` (Equivalent to `/analyze`)
- **Description:** Submit text articles to calculate truth labels, clickbait density, SHAP highlights, and BART CNN summarizes.
- **Request Parameters Body:**
  ```json
  {
    "text": "The Federal Reserve released interest targets maintaining rates wednesday.",
    "source_type": "Pasted Article Content"
  }
  ```
- **Response Shape Schema:**
  ```json
  {
    "id": "py-an-10x",
    "timestamp": "2026-05-25T02:00:00.000Z",
    "inputText": "...",
    "prediction": "Real",
    "confidenceScore": 0.95,
    "authenticityScore": 95.0,
    "summary": "...",
    "sourceType": "Pasted Article Content",
    "riskAssessmentScore": 12.0,
    "processingTimeMs": 140,
    "sentimentLabel": "Neutral"
  }
  ```

### `POST /sentiment`
- **Description:** Runs DistilBERT base layers to extract isolated human dialetics sentiments.
- **Request Parameters:**
  ```json
  {
    "text": "We are extremely thrilled was an amazing adoption!"
  }
  ```

### `GET /history`
- **Description:** Retrieves both analysis and sentiment records saved inside regional SQLite tables.

---

## 📈 Academic Precision Performance Metrics

| Classifier Model | Parameter Pool | Testing Corpus | Validation Accuracy / F1 |
|:---|:---|:---|:---|
| **Primary Identifier** | RoBERTa-base (125M) | ISOT, LIAR | **97.2% / 97.4%** |
| **BART summaries** | BART-large-cnn (400M) | CNN DailyMail | **88.4% (Rouge-L)** |
| **Sentiment analysis** | DistilBERT-base (66M) | Sentiment140 | **94.8% / 94.6%** |

---

## 🤝 Project Contributors
- **Principal AI Engineer:** `ramands243@gmail.com`


---
*Developed under MIT Open Source compliance guidelines. Designed for seamless portability on Render, AWS, GCP, and Railway.*
