# Ticket_Triage

Support Ticket Triage API

A REST API that reads a customer support message, predicts its category
(billing, technical, account, delivery), stores it, and flags unsure predictions
for human review.

**Stack:** Python 3.10+, FastAPI, scikit-learn (TF-IDF + Logistic Regression), SQLite, pytest

## Run
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload    # open http://127.0.0.1:8000/docs

## Test and evaluate
    pytest -q
    python evaluate.py

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| POST | /tickets | Classify and save a ticket: `{"text": "I was charged twice"}` |
| GET | /tickets?category=billing | List tickets, optionally filtered |
| GET | /stats | Count per category |

## Results
5-fold cross-validation on 80 example tickets (20 per class): **70% accuracy**
(random guessing would be about 25%).

## Limitations
- The dataset is small, synthetic (AI-generated) and English only.
- The model often over-predicts `technical` (precision 0.56).
- The 0.5 review threshold is a starting guess and has not been tuned.
- No authentication or pagination.

## Next steps
Larger real dataset, compare against Naive Bayes / SVM / sentence embeddings,
tune the threshold, add Docker.
