# MLOps Batch Job — Rolling Mean Signal Pipeline

> A production-style MLOps batch job that generates binary trading signals from OHLCV price data using a rolling mean crossover strategy. Mirrors MetaStackerBandit-style trading-signal pipelines.

---

## 📁 Project Structure

```
mlops-internship/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows, Bitcoin 1-min data)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Docker build instructions
├── metrics.json      # Sample output from successful run
├── run.log           # Sample log from successful run
└── README.md         # This file
```

---

## ⚙️ What It Does

| Step | Description |
|------|-------------|
| 1 | Loads and validates `config.yaml` (seed, window, version) |
| 2 | Loads and validates `data.csv` — handles missing files, bad formats, missing columns |
| 3 | Sets `numpy.random.seed(seed)` for full reproducibility |
| 4 | Computes rolling mean on `close` price with configurable window |
| 5 | Generates binary signal: `1` if `close > rolling_mean`, else `0` |
| 6 | Writes structured `metrics.json` + detailed `run.log` |

---

## 🚀 Local Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### 3. Check outputs

```bash
# View metrics
cat metrics.json

# View logs
cat run.log
```

---

## 🐳 Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container will:
- Run the full pipeline using the bundled `data.csv` and `config.yaml`
- Print final `metrics.json` to stdout
- Exit with code `0` on success, non-zero on failure

### Extract output files from container (optional)

```bash
# Run and copy outputs to your local machine
docker run --name mlops-run mlops-task
docker cp mlops-run:/app/metrics.json ./metrics_docker.json
docker cp mlops-run:/app/run.log ./run_docker.log
docker rm mlops-run
```

---

## 🔧 Configuration (`config.yaml`)

```yaml
seed: 42        # Random seed for reproducibility
window: 5       # Rolling mean window size
version: "v1"   # Pipeline version tag
```

You can change `window` to any positive integer to adjust signal sensitivity.

---

## 📊 Example `metrics.json` (Success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 51.126,
  "seed": 42,
  "status": "success",
  "diagnostics": {
    "close_mean": 46028.67738,
    "close_std": 2410.691737,
    "close_min": 41939.28,
    "close_max": 50949.16,
    "rolling_mean_min": 41967.85,
    "rolling_mean_max": 50852.2,
    "signal_transitions": 2778,
    "max_signal_streak": 26,
    "warmup_rows_excluded": 4
  }
}
```

### Key Fields

| Field | Description |
|-------|-------------|
| `version` | Pipeline version from config |
| `rows_processed` | Valid rows used for signal (excludes warm-up NaNs) |
| `metric` | Metric name (`signal_rate`) |
| `value` | Fraction of rows where `signal=1` |
| `latency_ms` | Total end-to-end runtime in milliseconds |
| `seed` | Seed used — guarantees reproducibility |
| `status` | `"success"` or `"error"` |
| `diagnostics` | Extra observability: price stats, crossover count, streaks |

---

## ❌ Error Output Example

If something goes wrong (missing file, bad config, etc.), `metrics.json` is still written:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "FileNotFoundError: Input CSV not found: data.csv"
}
```

---

## 🔁 Reproducibility

Running the pipeline multiple times with the same `config.yaml` and `data.csv` always produces **identical output**:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
# value: 0.4991 ✅

python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
# value: 0.4991 ✅ (always the same)
```

This is guaranteed by `numpy.random.seed(42)` set at the start of every run.

---

## 📋 CLI Reference

```
python run.py --input <csv> --config <yaml> --output <json> --log-file <log>

Arguments:
  --input      Path to input CSV file (OHLCV data, must contain 'close' column)
  --config     Path to YAML config file (must contain seed, window, version)
  --output     Path to write metrics JSON output
  --log-file   Path to write detailed run log
```

---

## 🧪 Signal Logic

```
For each row (after warm-up period):
  rolling_mean = mean(close[i-window+1 : i+1])
  signal = 1  if close > rolling_mean
  signal = 0  otherwise

Warm-up rows (first window-1 rows) → NaN → excluded from metrics
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | 2.3.5 | Numerical operations, random seed |
| pandas | 2.3.3 | DataFrame processing, rolling mean |
| PyYAML | 6.0.3 | Config file parsing |

---

## 🏗️ Design Decisions

- **NaN handling**: First `window-1` rows have no full window — set to NaN and excluded from `rows_processed` and `signal_rate`. This is documented and consistent.
- **CSV robustness**: Handles outer-quoted CSV format (each row wrapped in `"..."`) automatically.
- **Structured logging**: All logs include UTC timestamp, level, and step context — ready for log aggregators (ELK, CloudWatch).
- **Exit codes**: `0` = success, `1` = any failure — compatible with CI/CD pipelines.
- **Diagnostics**: Extra fields (price stats, signal transitions, streak analysis) added for observability without breaking the required output schema.