# CustomerPulse AI

CustomerPulse AI analyzes customer feedback with a locally run transformer sentiment model. It includes a Streamlit dashboard, an authenticated FastAPI service, CSV uploads, CSV-backed history, and a small labeled sample dataset.

## Requirements

- Python 3.10+

## Setup

From this directory, create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set the access token required to authenticate to the API and dashboard:

```powershell
$env:CUSTOMERPULSE_ACCESS_TOKEN = "choose-a-long-random-access-token"
```

CustomerPulse runs `cardiffnlp/twitter-roberta-base-sentiment-latest` locally on the CPU. The model files download from Hugging Face the first time sentiment analysis runs, then are cached locally for subsequent runs. No Hugging Face login, token, hosted inference access, or cloud credentials are required. `CUSTOMERPULSE_DATA_FILE` optionally changes the feedback CSV path; by default it is `data/processed/feedback.csv`.

## Run

Start the REST API in one terminal:

```powershell
uvicorn app.api:app --reload
```

Start the dashboard in another terminal:

```powershell
streamlit run app/streamlit_app.py
```

Open the Streamlit URL shown in the terminal and sign in with the configured `CUSTOMERPULSE_ACCESS_TOKEN`. The dashboard supports single-feedback analysis, CSV uploads, sentiment counts, confidence averages, and recent analyzed feedback.

## API

- `GET /health` — public health check
- `POST /feedback` — analyze and save one feedback item
- `POST /feedback/upload` — analyze and save a CSV (`text` or `feedback` column; maximum 500 non-empty rows and 5 MB)
- `GET /feedback?limit=100` — list recent records
- `GET /analytics` — sentiment counts and average confidence

Protected endpoints require `Authorization: Bearer <CUSTOMERPULSE_ACCESS_TOKEN>`. Interactive API documentation is available at `/docs`.

Example:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/feedback `
  -Headers @{ Authorization = "Bearer $env:CUSTOMERPULSE_ACCESS_TOKEN" } `
  -ContentType "application/json" `
  -Body '{"text":"The support team was helpful and quick."}'
```

## Tests

```powershell
python -m pytest
```

Tests mock the local transformer pipeline and do not download the model or require a Hugging Face token or network access.

## Evaluation notebook

`notebooks/sentiment_model_evaluation.ipynb` demonstrates evaluation against the labeled sample CSV using the same locally cached model.
