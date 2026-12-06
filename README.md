# Tata Play Subscriber Retention & Support Copilot

An end-to-end data science and AI-assisted customer retention project built using Python, SQLite, Scikit-learn, ChromaDB, TF-IDF, and a deterministic mock LLM.

## 1. Project Overview

This project develops a subscriber retention and support copilot for a fictional Tata Play business scenario.

It combines:
- Data auditing, cleaning, and relational database construction.
- Subscriber churn prediction.
- Customer segmentation using K-Means.
- Recharge spend prediction and revenue-at-risk estimation.
- Support ticket classification and structured information extraction.
- Policy-based Retrieval-Augmented Generation (RAG).
- Retention prioritization and policy-checked retention briefs.

**Data disclaimer:** All data used in this project is synthetic and fictional. It is generated locally using `generate_data.py`. It is not actual Tata Play customer data, and the project does not represent an official Tata Play system.

## 2. Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Database | SQLite |
| Data visualization | Matplotlib |
| Statistical analysis | Statsmodels |
| Model persistence | Joblib |
| Structured validation | Pydantic |
| Vector database | ChromaDB |
| Retrieval representation | TF-IDF |
| Testing | Pytest |
| Development environment | VS Code |

## 3. Project Structure

```text
tata-play-retention-copilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── policies/
│   ├── chroma_db/              # Rebuilt locally; ignored by Git
│   └── tataplay.db
│
├── outputs/
│   ├── churn_model.joblib
│   ├── cv_model_comparison.csv
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── kmeans_evaluation.csv
│   ├── kmeans_silhouette.png
│   ├── spend_model_comparison.csv
│   ├── revenue_at_risk.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   ├── retention_priority.csv
│   └── retention_briefs.jsonl
│
├── sql/
│   └── queries.sql
│
├── tests/
│   └── test_project_outputs.py
│
├── generate_data.py
├── mock_llm.py
├── audit_raw.py
├── clean_subscribers.py
├── clean_recharges.py
├── create_database.py
├── run_sql_queries.py
├── build_features.py
├── split_data.py
├── train_model.py
├── customer_segmentation.py
├── assign_new_subscriber.py
├── spend_and_revenue.py
├── classify_tickets.py
├── extract_tickets.py
├── build_rag.py
├── evaluate_rag.py
├── create_retention_priority.py
├── generate_retention_briefs.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Setup and Installation

### Prerequisites

- Python 3.12
- Git
- Visual Studio Code

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/tata-play-retention-copilot.git
cd tata-play-retention-copilot
```

### Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 5. Execution Order

Run the scripts from the project root directory, with the virtual environment activated.

### Part A — Data Foundation

```powershell
python generate_data.py
python audit_raw.py
python clean_subscribers.py
python clean_recharges.py
python create_database.py
python run_sql_queries.py
```

This stage generates synthetic source data, audits data quality, cleans subscriber and recharge records, creates the SQLite database, and executes four analytical SQL queries.

### Part B — Churn Prediction

```powershell
python build_features.py
python split_data.py
python train_model.py
```

The churn pipeline uses numerical and categorical preprocessing, cross-validation, model comparison, and a training-only threshold selection process.

### Part C — Segmentation and Revenue Analysis

```powershell
python customer_segmentation.py
python assign_new_subscriber.py
python spend_and_revenue.py
```

This stage performs K-Means clustering, assigns a sample subscriber to a segment, compares Ridge and Lasso regression, and estimates revenue at risk.

### Part D — Support Copilot

```powershell
python classify_tickets.py
python extract_tickets.py
python build_rag.py
python evaluate_rag.py
python create_retention_priority.py
python generate_retention_briefs.py
```

This stage classifies support tickets, extracts structured information, builds and evaluates policy retrieval, prioritizes subscribers, and generates retention briefs.

### Run tests

```powershell
python -m pytest tests -v
```

The tests validate key project outputs and data integrity.

## 6. Key Results

### Churn Prediction

The Logistic Regression pipeline was selected based on cross-validation ROC-AUC.

| Metric | Test result |
|---|---:|
| Accuracy | 0.6521 |
| Precision | 0.3730 |
| Recall | 0.9126 |
| F1-score | 0.5296 |
| F2-score | 0.7078 |
| ROC-AUC | 0.8600 |

The selected classification threshold was 0.34.

The model identified 94 of the 103 actual churners in the test set. Its high recall comes with lower precision and additional false positives, which is an important operational trade-off for retention campaigns.

### Customer Segmentation

K-Means was evaluated for cluster counts from 2 to 8. K=2 produced the highest silhouette score of approximately 0.2445.

The two segments broadly represented:
- Higher-spend subscribers with longer tenure and lower observed churn.
- Lower-spend subscribers with shorter tenure and higher observed churn.

The silhouette score indicates limited cluster separation, so these segments should be treated as exploratory rather than definitive customer categories.

### Spend Prediction and Revenue at Risk

Lasso Regression achieved:

| Metric | Result |
|---|---:|
| MAE | ₹19.44 |
| RMSE | ₹24.49 |
| R² | 0.9936 |

Estimated expected revenue at risk across the 480 test subscribers was approximately ₹113,079.44.

This estimate uses predicted spend multiplied by churn probability. It is an estimate, not realized or guaranteed lost revenue.

### Support Ticket Classification

- 150 tickets processed.
- 126 correctly classified.
- Classification accuracy: 84%.
- Three prompt strategies were compared; all achieved the same accuracy in this deterministic mock environment.

### Structured Ticket Extraction

- 150 tickets processed.
- 146 successful extractions.
- 4 unreadable tickets.
- 28 validation retries.
- 100% successful extraction among readable tickets.

Pydantic validation was used to enforce the expected structured output.

### Policy Retrieval Evaluation

The 150-word chunk configuration achieved the better evaluation result.

| Metric | Result |
|---|---:|
| Overall accuracy | 87.5% |
| Retrieval accuracy | 83.33% |
| Answer accuracy | 83.33% |
| Abstention accuracy | 100% |

The system correctly abstained on the unanswerable evaluation questions using the required fallback:

`I don't have enough information to answer that.`

Two answerable questions were not answered correctly, so retrieval and answer generation are not perfect.

### Retention Briefs

- 252 unique subscriber briefs generated.
- All 252 passed the implemented policy-action validation checks.
- Retention desk approval remains pending.
- Previous-offer history and coupon-conflict checks remain pending verification.

A successful policy validation check does not mean that an offer has been approved or that subscriber eligibility has been fully verified.

## 7. Important Implementation Notes and Limitations

1. **Synthetic data:** The dataset is generated for demonstration and evaluation. Results should not be interpreted as real-world Tata Play performance.

2. **Mock LLM:** `mock_llm.py` is a deterministic offline simulation. No real language model API is called, and no API key or network access is required.

3. **Churn threshold:** The threshold was selected using training out-of-fold predictions rather than the test set.

4. **Spend prediction:** Next-cycle recharge values are unavailable for churned subscribers. The spend model is trained using records with known targets. Predictions for churned subscribers represent hypothetical spend if they were retained.

5. **Segmentation:** The selected K-Means solution has a relatively low silhouette score. Segment profiles are descriptive and do not establish causal relationships.

6. **RAG:** Retrieval uses TF-IDF representations with ChromaDB. The evaluation includes a lightweight evidence-overlap safeguard; it is not a full semantic entailment or factuality guarantee.

7. **Retention offers:** Offer-history, coupon-conflict, and approval checks must be completed before any real offer is issued.

8. **Vector database:** The local ChromaDB directory is excluded from Git and can be rebuilt by running `python build_rag.py`.

## 8. Reproducibility

The synthetic data generator uses a fixed random seed. Running `python generate_data.py` regenerates the raw datasets and may overwrite existing generated data.

Run the pipeline in the execution order described above to recreate the cleaned data, database, models, evaluations, retrieval index, and retention outputs.

## 9. License and Usage

This repository is an academic project created for educational and demonstration purposes. It is not an official Tata Play product or production-ready customer retention system.
