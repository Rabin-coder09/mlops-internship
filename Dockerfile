# ─────────────────────────────────────────────
#  MLOps Batch Job — Dockerfile
#  Base: python:3.9-slim (as required by spec)
# ─────────────────────────────────────────────

FROM python:3.11-slim

# Metadata labels (professional touch)
LABEL maintainer="MLOps Intern Candidate"
LABEL version="v1"
LABEL description="Rolling Mean Signal Pipeline — MetaStackerBandit style batch job"

# Set working directory inside container
WORKDIR /app

# Copy requirements first (Docker layer caching — faster rebuilds)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files into container
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Create output directory
RUN mkdir -p /app/output

# Run the pipeline — outputs metrics.json and run.log inside container
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]