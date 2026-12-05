# CustomerPulse AI

**A local-first capstone prototype for analyzing customer feedback with transformer-based sentiment classification.**

## Executive summary

CustomerPulse AI is a Python application that analyzes individual feedback or CSV batches and assigns each item a positive, neutral, or negative sentiment label with a confidence score. It provides a Streamlit dashboard and a FastAPI service, both using the same locally executed Hugging Face transformer model. Feedback history is stored in a CSV file by default.

The project demonstrates a complete local workflow—from input validation and model inference to persisted results and aggregate dashboard metrics. It is a prototype, not a production deployment or a claim of production-level accuracy.

## Business problem

Organizations can receive more written feedback than teams can review efficiently. Sorting comments by sentiment can help people explore feedback, but automated labels can be wrong or miss context. CustomerPulse AI demonstrates how a local sentiment-analysis workflow can help organize feedback for human review.

## Project objectives

- Demonstrate local transformer inference for customer feedback.
- Provide both an interactive dashboard and a programmatic API.
- Support single-item analysis and CSV batch processing.
- Store predictions and confidence scores for later review.
- Evaluate the classifier against a small manually labelled sample and report its limitations.

## Core features

- Analyze one feedback message in the Streamlit dashboard.
- Upload CSV feedback using a `text` or `feedback` column.
- Classify feedback as **positive**, **neutral**, or **negative**, with a confidence score.
- View sentiment counts, average confidence, and recent analyzed feedback.
- Download feedback history as CSV.
- Access the same local inference and history through authenticated FastAPI endpoints.
- Run a notebook evaluation and save metrics, charts, and misclassified examples under `reports/`.

## Application architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit dashboard]
    C[API client] --> A[FastAPI service]
    S --> SS[Streamlit service]
    A --> P[Input preprocessing]
    SS --> P
    P --> M[Shared model service]
    M --> T[Transformers pipeline on PyTorch CPU]
    A --> D[CSV feedback store]
    SS --> D
    D --> G[Analytics and history]
    G --> S
    H[Hugging Face model files] -. first-use download .-> T
```

The dashboard calls the application services directly; it does not require the FastAPI server. The API and dashboard share the local model service and CSV-backed persistence. Model files are downloaded and cached locally on first use; inference runs locally rather than through hosted Hugging Face inference.

## Technology stack

| Area | Technologies |
| --- | --- |
| Language | Python |
| User interface | Streamlit |
| API | FastAPI, Uvicorn |
| Sentiment inference | Hugging Face Transformers, PyTorch |
| Data handling and persistence | pandas, CSV |
| Evaluation | scikit-learn, pandas, matplotlib, seaborn |
| Automated tests | pytest |

Dependency ranges are listed in [`requirements.txt`](requirements.txt).

## Repository structure

```text
.
├── app/
│   ├── analytics.py            # Aggregated sentiment and confidence metrics
│   ├── api.py                  # FastAPI application and endpoints
│   ├── database.py             # CSV-backed feedback history
│   ├── model_service.py        # Cached local transformer inference
│   ├── preprocessing.py        # Text normalization and CSV validation
│   ├── streamlit_app.py        # Main Streamlit entry point
│   └── streamlit_service.py    # Dashboard services and access-token handling
├── data/
│   ├── sample_customer_feedback.csv
│   └── processed/              # Default location for feedback history
├── models/                      # Placeholder; model files use the local Hugging Face cache
├── notebooks/
│   └── sentiment_model_evaluation.ipynb
├── reports/
│   ├── figures/
│   │   ├── class_distribution.png
│   │   └── confusion_matrix.png
│   ├── misclassified_examples.csv
│   └── model_metrics.csv
├── tests/
│   ├── test_analytics.py
│   ├── test_api.py
│   ├── test_database.py
│   ├── test_model_service.py
│   ├── test_preprocessing.py
│   └── test_streamlit_service.py
├── README.md
└── requirements.txt
```

## Local installation on Windows

Open PowerShell in the repository root. Python 3.10 or later and the Python launcher (`py`) should be available.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents activation because of its execution policy, use a terminal where script activation is permitted or activate the environment with the appropriate policy for your machine. Keep the environment active while running the commands below.

## Virtual-environment activation

Activate the environment from the repository root whenever you open a new PowerShell session:

```powershell
.\.venv\Scripts\Activate.ps1
```

The prompt should show `(.venv)`. The environment must be active in each terminal used to start the dashboard, API, or tests.

## Required environment variable setup

The dashboard and protected API endpoints require `CUSTOMERPULSE_ACCESS_TOKEN`. Set a strong, private value in each PowerShell session used to run the application:

```powershell
$env:CUSTOMERPULSE_ACCESS_TOKEN = "replace-with-a-strong-token"
```

This is a placeholder, not a usable credential. Replace it locally with a strong value; do not commit a real token or put it in screenshots or shared output. The dashboard checks Streamlit secrets first and then falls back to the environment variable. The FastAPI service reads the environment variable.

`CUSTOMERPULSE_DATA_FILE` is optional. Set it to use a different CSV path for feedback history; otherwise, the default is `data/processed/feedback.csv`.

No `HF_TOKEN`, Hugging Face login, or hosted inference access is required. Internet access is needed for the initial download of the model files; subsequent runs use the local cache.

## Running the Streamlit dashboard

From the repository root, with the virtual environment active and the access token set:

```powershell
streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit and sign in using the configured access token. The dashboard supports single-feedback analysis, CSV uploads, sentiment summaries, recent history, and CSV downloads. It runs without starting the FastAPI server.

## Running the FastAPI backend

Open a separate PowerShell session, activate the virtual environment, set `CUSTOMERPULSE_ACCESS_TOKEN` in that session, and run from the repository root:

```powershell
uvicorn app.api:app --reload
```

The local API is available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Running automated tests

From the repository root, with the virtual environment active:

```powershell
python -m pytest
```

The current test suite has **28 passing tests**. Model-service tests mock the transformer pipeline, so the test run does not download the model or require a Hugging Face token.

## Model and inference approach

The application uses [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) through the Transformers sentiment-analysis pipeline. The pipeline uses PyTorch and is configured for CPU inference. Its label mapping produces **positive**, **neutral**, and **negative** results along with the model's confidence score.

The model is loaded lazily and cached for reuse by the running process. Input is truncated to the model service's configured maximum sequence length of 512 tokens. Model files are fetched from Hugging Face on first use and cached locally; customer feedback is analyzed by the local pipeline rather than sent to a hosted inference endpoint.

## Model evaluation results

The evaluation notebook uses **9 manually labelled examples**: 3 negative, 3 neutral, and 3 positive. The current report records:

| Metric | Score |
| --- | ---: |
| Accuracy | 1.00 |
| Macro precision | 1.00 |
| Macro recall | 1.00 |
| Macro F1 | 1.00 |
| Weighted precision | 1.00 |
| Weighted recall | 1.00 |
| Weighted F1 | 1.00 |

There were **0 misclassifications** in this 9-record sample. The evaluation artifacts are under `reports/`:

- [Metrics CSV](reports/model_metrics.csv)
- [Misclassified examples CSV](reports/misclassified_examples.csv)
- [Confusion matrix](reports/figures/confusion_matrix.png)
- [True-class distribution](reports/figures/class_distribution.png)

## Evaluation limitations

The evaluation sample is very small and manually labelled. These results validate that the evaluation pipeline runs and produces outputs for the sample; they **do not demonstrate production-level generalization or accuracy**. The sample does not establish performance across different customer populations, channels, writing styles, or time periods. A larger, representative, independently labelled test set is needed before drawing broader conclusions.

## API endpoints

The `/health` endpoint is public. All other endpoints require `Authorization: Bearer <CUSTOMERPULSE_ACCESS_TOKEN>`.

| Method | Path | Access | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Returns the service health status. |
| `POST` | `/feedback` | Bearer token | Analyzes and saves one feedback item. The JSON body contains `text`. |
| `POST` | `/feedback/upload` | Bearer token | Analyzes and saves a CSV upload. The multipart file field is `file`; the CSV must have a `text` or `feedback` column. Uploads are limited to 5 MB and 500 non-empty rows. |
| `GET` | `/feedback?limit=100` | Bearer token | Lists recent records; `limit` can be from 1 to 1000 and defaults to 100. |
| `GET` | `/analytics` | Bearer token | Returns feedback counts by sentiment and average confidence. |

## Responsible AI, privacy, and human oversight

- Treat sentiment labels and confidence scores as assistive signals, not ground truth. Have a person review feedback before making consequential decisions.
- The application has three sentiment categories and does not provide a rationale for each classification.
- When run locally, model inference occurs on the local machine. The initial model download contacts Hugging Face, but the application does not require hosted inference.
- Feedback history is written to a local CSV file by default. Protect that file and any backups according to the sensitivity of the data; the repository does not add encryption or data-retention controls.
- Access-token authentication is a shared-token mechanism, not per-user identity or role-based access control. Keep the token secret and do not commit it.

## Known limitations

- The reported evaluation is based on only nine manually labelled examples and is not representative evidence of general performance.
- The application maps results to positive, neutral, and negative labels; it is not a comprehensive feedback-understanding or issue-triage system.
- Inference is configured for CPU execution, and model files must be downloaded and cached before first use.
- Feedback history uses CSV-backed local persistence rather than a managed database.
- The API and dashboard use one configured access token rather than individual user accounts.

## Future enhancements

Potential next steps include expanding evaluation with a larger representative dataset, adding human review and correction workflows, measuring performance across customer segments, improving data-retention and access controls, and assessing operational needs before any deployment.

## Author

This repository does not identify an author in its project files. Add the project author's preferred name and attribution here.

## License status

No project `LICENSE` file is present in the repository. The project's reuse and redistribution terms are therefore unspecified; add a license before distributing the project.
## Live demonstration

The deployed CustomerPulse AI dashboard is available at:

https://customerpulse-ai-tarun.streamlit.app

> The demonstration dashboard requires an access token supplied separately by the project owner.