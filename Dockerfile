# Production image: trains once at build time, then serves precomputed forecasts.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# system deps for prophet/cmdstanpy and scientific wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Train models and write artifacts into the image so the API starts instantly.
# Comment this out if you prefer to ship pre-generated artifacts from the repo.
RUN python run_pipeline.py

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
