"""Shared helpers: config, paths, run log, HTTP with retries."""
from __future__ import annotations

import datetime as dt
import json
import os
import time
import warnings
from pathlib import Path

import requests
import yaml

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def run_date() -> str:
    """Date stamp for raw pulls. Override with RUN_DATE=YYYY-MM-DD to reuse an earlier pull."""
    return os.environ.get("RUN_DATE") or dt.date.today().isoformat()


def as_of_date(cfg: dict) -> dt.date:
    v = cfg["candidate"].get("as_of_date")
    return dt.date.fromisoformat(v) if v else dt.date.fromisoformat(run_date())


def raw_dir() -> Path:
    p = ROOT / "data" / "raw" / run_date()
    p.mkdir(parents=True, exist_ok=True)
    return p


def interim_dir() -> Path:
    p = ROOT / "data" / "interim" / run_date()
    p.mkdir(parents=True, exist_ok=True)
    return p


def out_dir(cfg: dict, private: bool = False) -> Path:
    key = "private_dir" if private else "public_dir"
    p = ROOT / cfg["outputs"][key] / run_date()
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- run log
def log_path() -> Path:
    p = ROOT / "logs"
    p.mkdir(exist_ok=True)
    return p / f"run_{run_date()}.jsonl"


def log(step: str, metric: str, value, note: str = "") -> None:
    rec = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "step": step,
        "metric": metric,
        "value": value,
        "note": note,
    }
    with open(log_path(), "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[{step}] {metric}: {value} {note}".rstrip())


# ---------------------------------------------------------------- HTTP
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "landlord-map-research/1.0 (public data reproduction script)"


def get_json(url: str, params: dict | None = None, retries: int = 5, sleep: float = 0.2,
             method: str = "GET") -> dict | list:
    last = None
    for attempt in range(retries):
        try:
            if method == "POST":
                r = SESSION.post(url, data=params, timeout=120)
            else:
                r = SESSION.get(url, params=params, timeout=120)
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"ArcGIS error: {data['error']}")
            time.sleep(sleep)
            return data
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Request failed after {retries} tries: {url} {params} -> {last}")
