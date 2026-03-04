# STOFS-2D-Global Mini Chatbot

A lightweight Python chatbot with a basic RAG pipeline for exploring NOAA STOFS-2D-Global
storm surge and water level forecast data.

---

## Tech Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| LLM | Gemini 2.0 Flash (via LangChain) |
| Data | NOAA GESTOFS Public S3 (`noaa-gestofs-pds`) |
| Data fetch | boto3 (anonymous / unsigned) |
| DataFrame | pandas |
| Plot | matplotlib |
| Env | python-dotenv |

---

## Setup

### 1. Clone / copy the project

```bash
cd stofs_chatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your API key

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
```

Get a free Gemini API key at: https://aistudio.google.com/app/apikey

### 4. Run

```bash
streamlit run app.py
```

---

## How it works (RAG pipeline)

```
User Query
  → Sidebar: pick date + station name
  → Click "Fetch Data"
      → data_loader.py: list S3 keys for stofs_2d_glo.<date>/
      → Try to fetch + parse NetCDF station file
      → Fallback: generate realistic mock tidal data
  → Plot time series (matplotlib)
  → User types a question in the chat box
      → rag_pipeline.py: build_context(df) → plain-text water level readings
      → generate_response(question, context) → Gemini via LangChain
      → Display AI summary
  → Save message to chat_history/<username>_history.json
```

---

## Project Structure

```
stofs_chatbot/
├── app.py            # Streamlit UI + orchestration
├── data_loader.py    # S3 fetch + station extraction + mock fallback
├── rag_pipeline.py   # Context builder + Gemini LangChain chain
├── requirements.txt
├── .env.example      # Copy to .env and add your key
├── .env              # (git-ignored) actual secrets
└── chat_history/     # Per-user JSON conversation logs
```

---

## Example queries

- `What is the water level pattern for station 8638610 on 2026-01-25`
- `Show me the skill for station 8638610 on 2026-01-25`
- `Give a summary for station Newport on 2026-01-25`
- `What is the tidal range and peak water level?`
- `Are there any anomalies in today's forecast?`

---

## Notes

- If the NOAA S3 bucket has no data for the chosen date, the app falls back to
  realistic semi-diurnal mock tidal data so the full pipeline can still be demonstrated.
- NetCDF parsing requires `netCDF4` (optional). Install with `pip install netCDF4`
  if you want to attempt parsing real model output files.
- Chat history is stored locally in `chat_history/` as JSON files, one per user.
