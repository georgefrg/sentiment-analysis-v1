# Sentiment Analysis

A small Python sentiment classifier backed by Groq's OpenAI-compatible API.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`, then run:

```powershell
python sentiment_analysis.py
```

Keep API keys out of source control. Rotate any key that has previously been committed.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```
