# Amazon Reviews Sentiment Classifier

This repository turns the exploratory notebooks in this project into a
portfolio-ready machine learning project that you can easily run locally or
deploy behind a lightweight HTTP API. The goal is to provide a fully
reproducible workflow for training, evaluating, and serving a text sentiment
classifier built on top of the pre-cleaned Amazon reviews dataset contained in
`amazon_reviews.csv`.

## Project structure

```
.
├── amazon_reviews.csv          # Cleaned dataset used for training/inference
├── models/                     # Stores trained model artifacts
├── notebooks/                  # Original exploratory analysis (optional)
├── scripts/                    # CLI tools to train and query the model
├── server.py                   # Minimal HTTP server exposing `/predict`
└── src/amazon_reviews/         # Python package with reusable utilities
```

> ℹ️  The original notebooks are kept for reference as `amazon_reviews_analysis.ipynb`
> and `preprocessing_and_modelling.ipynb`. They are not required to run the code
> shipped in `src/`.

## Getting started

The project is intentionally dependency-free so that it can run in restricted
environments (such as this challenge) and be deployed in minimal containers.
Everything relies exclusively on Python's standard library.

1. **Create a virtual environment (optional but recommended)**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install the package in editable mode** (uses `pyproject.toml`):

   ```bash
   pip install -e .
   ```

3. **Train the classifier**

   ```bash
   python scripts/train_model.py --data-path amazon_reviews.csv --model-path models/naive_bayes.json
   ```

   The script performs an 80/20 train/test split, prints evaluation metrics, and
   stores the model parameters under `models/` for later reuse.

4. **Run predictions from the command line**

   ```bash
   python scripts/predict.py "I love how sturdy this stand is for my laptop!"
   ```

   Add `--proba` to return the class probabilities instead of just the most
   likely label.

5. **Serve the model over HTTP**

   ```bash
   python server.py --model-path models/naive_bayes.json --port 8000
   ```

   The server exposes two endpoints:

   - `GET /health` — basic readiness probe that returns `{"status": "ok"}`
   - `POST /predict` — expects a JSON body like `{"text": "..."}` and returns
     the predicted label alongside the probability distribution

   Example request:

   ```bash
   curl -X POST \
        -H "Content-Type: application/json" \
        -d '{"text": "The keyboard is comfortable but the battery life is short"}' \
        http://localhost:8000/predict
   ```

## Evaluation metrics

The training script prints a JSON-formatted report with precision, recall, and
F1-score per class as well as aggregated accuracy and macro-F1 values. You can
parse this JSON in dashboards or CI pipelines to monitor model quality.

## Testing

The repository includes lightweight unit tests that exercise the tokenisation,
training, and serialization logic. Run them with:

```bash
python -m unittest discover -s tests -t .
```

## Deploying to your portfolio

- Commit the trained `models/naive_bayes.json` artifact or host it in object
  storage and update `server.py` to fetch it during startup.
- Containerise the project by basing an image on `python:3.11-slim`, copying the
  repository, running `pip install -e .`, and exposing the HTTP server via the
  `run-amazon-reviews-server` console script defined in `pyproject.toml`.
- Hook the `/predict` endpoint into your web portfolio or a simple frontend
  that submits review text and displays the predicted sentiment in real time.

This setup ensures the project is easy to showcase and deploy while keeping the
codebase concise and fully reproducible.
