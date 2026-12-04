"""Load raw rental license pulls keyed by parcel number."""
from __future__ import annotations

import gzip
import json

import pandas as pd

from lib.common import raw_dir

BUILDING_TYPES = {
    "SINGLE FAMILY DWELLING": "single_family", "CONDOMINIUM": "condo",
    "TOWNHOME": "townhome", "DUPLEX": "two_to_four",
}


def load(src: dict) -> pd.DataFrame:
    path = raw_dir() / f"rental_licenses_{src['city']}_{src['kind']}.jsonl.gz"
    if not path.exists():
        return pd.DataFrame()
    with gzip.open(path, "rt") as f:
        df = pd.DataFrame([json.loads(x) for x in f])
    pid = df[src["parcel_field"]]
    if src.get("parcel_zfill"):
        pid = pd.to_numeric(pid, errors="coerce").dropna().astype("int64").astype(str).str.zfill(
            src["parcel_zfill"]).reindex(df.index)
    df["parcel_key"] = pid.astype(str).str.strip()
    df = df[~df.parcel_key.isin(["", "None", "nan"])]
    return df
