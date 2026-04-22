"""
MLOps Batch Job - Trading Signal Pipeline
MetaStackerBandit-style rolling mean crossover signal generator.
Author  : Intern Candidate
Version : v1
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

# ─────────────────────────────────────────────
#  LOGGING SETUP
# ─────────────────────────────────────────────

def setup_logging(log_file: str, level_str: str = "DEBUG") -> logging.Logger:
    """Configure root logger with both file and console handlers."""
    level = getattr(logging, level_str.upper(), logging.DEBUG)

    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(level)
    logger.handlers.clear()          # avoid duplicate handlers on re-runs

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (stderr so stdout stays clean for metrics JSON)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate YAML config. Raises on missing keys or bad types."""
    logger.debug(f"Loading config from: {config_path}")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping (key: value) structure.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise KeyError(f"Config missing required keys: {missing}")

    # Type validation
    if not isinstance(cfg["seed"], int):
        raise TypeError(f"'seed' must be an integer, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise TypeError(f"'window' must be a positive integer, got {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise TypeError("'version' must be a non-empty string")

    logger.info(
        f"Config loaded — version={cfg['version']} | seed={cfg['seed']} | window={cfg['window']}"
    )
    logger.debug(f"Full config: {cfg}")
    return cfg


# ─────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load CSV, validate structure, return cleaned DataFrame."""
    logger.debug(f"Loading dataset from: {input_path}")

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    if os.path.getsize(input_path) == 0:
        raise ValueError("Input CSV is empty (0 bytes).")

    try:
      # Handle CSVs where each row is wrapped in outer quotes
      import io, csv
      with open(input_path, "r", encoding="utf-8") as f:
          raw = f.read()
      # Strip outer quotes from each line if present
      lines = raw.splitlines()
      cleaned_lines = []
      for line in lines:
          line = line.strip()
          if line.startswith('"') and line.endswith('"'):
              line = line[1:-1]
          cleaned_lines.append(line)
      cleaned_csv = "\n".join(cleaned_lines)
      df = pd.read_csv(io.StringIO(cleaned_csv))
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("CSV parsed successfully but contains no data rows.")

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    if "close" not in df.columns:
        raise KeyError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    original_len = len(df)

    # Coerce close to numeric; drop unparseable rows
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    bad_rows = df["close"].isna().sum()
    if bad_rows:
        logger.warning(f"Dropping {bad_rows} rows where 'close' could not be parsed as numeric.")
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid numeric 'close' values found after cleaning.")

    logger.info(f"Dataset loaded — rows={len(df)} (dropped {original_len - len(df)} bad rows)")
    logger.debug(f"Columns: {list(df.columns)}")
    logger.debug(f"Close price range: min={df['close'].min():.4f}, max={df['close'].max():.4f}")

    return df


# ─────────────────────────────────────────────
#  PROCESSING
# ─────────────────────────────────────────────

def compute_rolling_mean(
    series: pd.Series, window: int, logger: logging.Logger
) -> pd.Series:
    """
    Compute rolling mean with min_periods=window.
    First (window-1) rows will be NaN — these rows are excluded from signal
    computation so the result is well-defined and deterministic.
    """
    logger.debug(f"Computing rolling mean — window={window}, min_periods={window}")
    rolling = series.rolling(window=window, min_periods=window).mean()
    nan_count = rolling.isna().sum()
    logger.info(
        f"Rolling mean computed — {nan_count} warm-up rows (NaN) excluded from signal"
    )
    return rolling


def generate_signal(
    close: pd.Series,
    rolling_mean: pd.Series,
    threshold: float,
    logger: logging.Logger,
) -> pd.Series:
    """
    Binary signal:
      1  if close > rolling_mean + threshold
      0  otherwise
    Rows where rolling_mean is NaN are set to NaN (excluded from metrics).
    """
    logger.debug(f"Generating signal — threshold offset={threshold}")
    signal = pd.Series(np.nan, index=close.index)
    valid = rolling_mean.notna()
    signal[valid] = (close[valid] > rolling_mean[valid] + threshold).astype(int)
    ones  = int((signal == 1).sum())
    zeros = int((signal == 0).sum())
    logger.info(f"Signal generated — signal=1: {ones}, signal=0: {zeros}, excluded NaN: {signal.isna().sum()}")
    return signal


# ─────────────────────────────────────────────
#  DIAGNOSTICS  (extra observability)
# ─────────────────────────────────────────────

def compute_diagnostics(
    df: pd.DataFrame,
    signal: pd.Series,
    rolling_mean: pd.Series,
) -> dict:
    """Extra diagnostic metrics written to metrics.json for transparency."""
    valid_signal = signal.dropna()
    close = df["close"]

    # Consecutive signal runs (streak analysis)
    streaks = valid_signal.groupby((valid_signal != valid_signal.shift()).cumsum()).count()
    max_streak = int(streaks.max()) if not streaks.empty else 0

    # Signal transition count (number of crossovers)
    transitions = int((valid_signal.diff().fillna(0) != 0).sum())

    return {
        "close_mean":        round(float(close.mean()), 6),
        "close_std":         round(float(close.std()),  6),
        "close_min":         round(float(close.min()),  6),
        "close_max":         round(float(close.max()),  6),
        "rolling_mean_min":  round(float(rolling_mean.dropna().min()), 6),
        "rolling_mean_max":  round(float(rolling_mean.dropna().max()), 6),
        "signal_transitions": transitions,
        "max_signal_streak":  max_streak,
        "warmup_rows_excluded": int(rolling_mean.isna().sum()),
    }


# ─────────────────────────────────────────────
#  OUTPUT
# ─────────────────────────────────────────────

def write_metrics(
    output_path: str,
    payload: dict,
    pretty: bool,
    logger: logging.Logger,
) -> None:
    """Write metrics dict to JSON file and print to stdout."""
    indent = 2 if pretty else None
    json_str = json.dumps(payload, indent=indent)

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json_str)
        fh.write("\n")

    logger.info(f"Metrics written to: {output_path}")
    # Print to stdout as required by Docker spec
    print(json_str)


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace) -> int:
    """
    Orchestrate the full pipeline.
    Returns exit code: 0 = success, 1 = failure.
    """
    job_start = time.perf_counter()
    job_start_utc = datetime.now(timezone.utc).isoformat()

    # ── Bootstrap logger with a temp file so we can log even before config ──
    logger = setup_logging(args.log_file, level_str="DEBUG")
    logger.info("=" * 60)
    logger.info("MLOps Batch Job — START")
    logger.info(f"Timestamp (UTC): {job_start_utc}")
    logger.info(f"Arguments: input={args.input} | config={args.config} | "
                f"output={args.output} | log_file={args.log_file}")
    logger.info("=" * 60)

    # Skeleton error payload (overwritten on success)
    error_payload: dict = {"version": "unknown", "status": "error", "error_message": ""}

    try:
        # ── 1. Config ──────────────────────────────────────────────────────
        logger.info("STEP 1/4 — Load & validate config")
        cfg = load_config(args.config, logger)

        error_payload["version"] = cfg["version"]   # update version for error case

        # Re-init logger with config-specified level
        log_level = cfg.get("logging", {}).get("level", "DEBUG")
        logger = setup_logging(args.log_file, level_str=log_level)

        pretty_print  = cfg.get("output", {}).get("pretty_print", True)
        include_diag  = cfg.get("output", {}).get("include_diagnostics", True)
        threshold     = float(cfg.get("signal", {}).get("threshold", 0.0))

        # ── 2. Seed ────────────────────────────────────────────────────────
        np.random.seed(cfg["seed"])
        logger.info(f"NumPy random seed set to {cfg['seed']} — run is reproducible")

        # ── 3. Dataset ────────────────────────────────────────────────────
        logger.info("STEP 2/4 — Load & validate dataset")
        df = load_dataset(args.input, logger)

        # ── 4. Rolling mean ───────────────────────────────────────────────
        logger.info("STEP 3/4 — Compute rolling mean & generate signal")
        rolling_mean = compute_rolling_mean(df["close"], cfg["window"], logger)

        # ── 5. Signal ─────────────────────────────────────────────────────
        signal = generate_signal(df["close"], rolling_mean, threshold, logger)

        # ── 6. Metrics ────────────────────────────────────────────────────
        logger.info("STEP 4/4 — Compute metrics & write output")

        valid_signal   = signal.dropna()
        rows_processed = int(len(valid_signal))
        signal_rate    = round(float(valid_signal.mean()), 6)

        job_end        = time.perf_counter()
        latency_ms     = round((job_end - job_start) * 1000, 3)

        success_payload: dict = {
            "version":        cfg["version"],
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           cfg["seed"],
            "status":         "success",
        }

        if include_diag:
            success_payload["diagnostics"] = compute_diagnostics(df, signal, rolling_mean)

        logger.info(
            f"Metrics summary — rows_processed={rows_processed} | "
            f"signal_rate={signal_rate:.6f} | latency_ms={latency_ms}"
        )

        write_metrics(args.output, success_payload, pretty_print, logger)

        logger.info("=" * 60)
        logger.info(f"MLOps Batch Job — END | status=success | latency_ms={latency_ms}")
        logger.info("=" * 60)

        return 0   # ✅ success

    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        # Known validation / IO errors
        logger.error(f"Pipeline failed: {type(exc).__name__}: {exc}")
        error_payload["error_message"] = f"{type(exc).__name__}: {exc}"

    except Exception as exc:
        # Unexpected errors
        logger.exception(f"Unexpected error: {exc}")
        error_payload["error_message"] = f"UnexpectedError: {exc}"

    # Write error metrics
    try:
        write_metrics(args.output, error_payload, True, logger)
    except Exception as write_exc:
        logger.error(f"Could not write error metrics: {write_exc}")

    logger.info("=" * 60)
    logger.info("MLOps Batch Job — END | status=error")
    logger.info("=" * 60)

    return 1   # ❌ failure


# ─────────────────────────────────────────────
#  CLI ENTRY POINT
# ─────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps Batch Job — Rolling Mean Signal Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",    required=True,  help="Path to input CSV (OHLCV data)")
    parser.add_argument("--config",   required=True,  help="Path to YAML config file")
    parser.add_argument("--output",   required=True,  help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True,  dest="log_file",
                        help="Path to write log file")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(run_pipeline(parse_args()))