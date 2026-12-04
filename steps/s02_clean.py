"""Step 02: clean and normalize parcels into one standard table.

- Maps raw layer fields to standard columns (config.yaml field_map).
- Adds county assessor fill files for any county missing from the state layer
  (inputs/county_fill/<County>.csv plus <County>.yaml column map).
- Classifies property type from land use code/description.
- Normalizes owner names, mailing and situs addresses.
Missing values stay missing. Nothing is estimated here.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import re

import pandas as pd
import yaml

from lib.common import ROOT, interim_dir, load_config, log, raw_dir
from lib.normalize import norm_addr, norm_name, owner_type, street_core, zip5

STEP = "02_clean"


def _read_layer(cfg: dict) -> pd.DataFrame:
    fm = {k: v for k, v in cfg["field_map"].items() if v}
    inv = {v: k for k, v in fm.items()}
    frames = []
    for p in sorted((raw_dir() / "parcels").glob("*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            rows = [json.loads(line) for line in f]
        df = pd.DataFrame(rows)
        keep = [c for c in df.columns if c in inv or c in ("_lat", "_lon")]
        df = df[keep].rename(columns=inv)
        df["source"] = "OIT public parcels"
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _read_fills() -> pd.DataFrame:
    frames = []
    for y in sorted((ROOT / "inputs" / "county_fill").glob("*.yaml")):
        spec = yaml.safe_load(y.read_text())
        df = pd.read_csv(y.with_suffix(".csv"), dtype=str)
        df = df.rename(columns={v: k for k, v in spec["columns"].items()})
        df["county"] = spec["county"]
        df["source"] = spec["source"]
        frames.append(df)
        log(STEP, f"county_fill_{spec['county']}", len(df), spec["source"])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _to_date(v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
        return pd.NaT
    if isinstance(v, (int, float)) or (isinstance(v, str) and re.fullmatch(r"-?\d{10,13}", v)):
        ms = int(float(v))
        return pd.Timestamp(dt.datetime.utcfromtimestamp(ms / 1000 if abs(ms) > 1e11 else ms))
    return pd.to_datetime(v, errors="coerce")


def _umap(series: pd.Series, fn) -> pd.Series:
    """Apply fn once per distinct value (much faster on millions of rows)."""
    u = series.dropna().unique()
    return series.map(dict(zip(u, map(fn, u)))).fillna(fn(None))


def _classify(cfg: dict, code, desc) -> str:
    code = "" if code is None or pd.isna(code) else str(code).strip()
    desc = "" if desc is None or pd.isna(desc) else str(desc).upper().strip()
    if not code and not desc:
        return "unknown"
    for rule in cfg["land_use_rules"]:
        if code and code in rule["codes"]:
            return rule["type"]
    for rule in cfg["land_use_rules"]:
        if desc and rule["desc_regex"] and re.search(rule["desc_regex"], desc):
            return rule["type"]
    return "other"


def main() -> None:
    cfg = load_config()
    df = pd.concat([_read_layer(cfg), _read_fills()], ignore_index=True)
    log(STEP, "parcels_loaded", len(df))

    for col in ["owner_name", "owner_name2", "mail_country", "mail_addr1", "mail_city", "mail_state", "mail_zip",
                "situs_addr", "situs_city", "situs_zip", "land_use_code", "land_use_desc",
                "sale_date", "sale_price", "actual_value", "parcel_id", "account", "_lat", "_lon"]:
        if col not in df:
            df[col] = None
    df = df.rename(columns={"_lat": "lat", "_lon": "lon"})

    df["county"] = df["county"].astype(str).str.strip().str.title()
    before = len(df)
    df["parcel_id"] = df["parcel_id"].astype(str).str.strip()
    df["account"] = df["account"].astype(str).str.strip().replace({"None": None, "nan": None, "": None})
    # Some counties list a parcel once per owner (Boulder); condo units can share one parcel_id
    # under separate accounts (Douglas, Jefferson). Keep one row per account, or per parcel_id
    # when the county gives no account.
    key = df["account"].fillna("PID:" + df["parcel_id"])
    has_id = ~df["parcel_id"].isin(["", "None", "nan"]) | df["account"].notna()
    dup = has_id & pd.DataFrame({"c": df.county, "k": key}).duplicated(keep="first")
    df = df[~dup].reset_index(drop=True)
    log(STEP, "duplicate_parcel_rows_dropped", before - len(df),
        "same account (or parcel_id when no account) listed more than once; first row kept")
    df["uid"] = df.county + "|" + df["account"].fillna("") + "|" + df["parcel_id"]
    df["metro"] = df["county"].isin(cfg["metro_counties"])

    # property type
    df["land_use_code"] = df["land_use_code"].fillna("")
    df["land_use_desc"] = df["land_use_desc"].fillna("")
    combos = df[["land_use_code", "land_use_desc"]].drop_duplicates()
    combos["ptype"] = [_classify(cfg, c, d) for c, d in zip(combos.land_use_code, combos.land_use_desc)]
    df = df.merge(combos, on=["land_use_code", "land_use_desc"], how="left")
    # County assessor fills (step 01b): property type where the state layer has none or only
    # "Residential", and sale date/price where the state layer has none (Douglas).
    df["ptype_source"] = "State parcel layer land use"
    fp = interim_dir() / "county_fill.parquet"
    if fp.exists():
        fill = pd.read_parquet(fp)
        cols = ["fill_ptype", "fill_sale_date", "fill_sale_price", "fill_source"]
        for c in cols:
            if c not in fill:
                fill[c] = None
        by_acct = fill[fill.account.notna()].drop_duplicates(["county", "account"])
        by_pid = fill[fill.account.isna()].drop_duplicates(["county", "parcel_id"])
        a = df[["county", "account"]].merge(by_acct[["county", "account"] + cols], on=["county", "account"], how="left")
        b = df[["county", "parcel_id"]].merge(by_pid[["county", "parcel_id"] + cols], on=["county", "parcel_id"], how="left")
        for c in cols:
            df[c] = a[c].values
            df[c] = df[c].where(df[c].notna(), b[c].values)
        m = df.ptype.isin(["unknown", "residential_unspecified"]) & df.fill_ptype.notna()
        df.loc[m, "ptype"] = df.loc[m, "fill_ptype"]
        df.loc[m, "ptype_source"] = df.loc[m, "fill_source"]
        log(STEP, "ptype_filled_from_county_assessor", int(m.sum()))
        if "fill_sale_date" in df:
            ms = df.sale_date.isna() & df.fill_sale_date.notna()
            df.loc[ms, "sale_date"] = pd.to_datetime(df.loc[ms, "fill_sale_date"]).dt.strftime("%m/%d/%Y")
            df.loc[ms, "sale_price"] = df.loc[ms, "fill_sale_price"]
            log(STEP, "sales_filled_from_county_assessor", int(ms.sum()))
        df = df.drop(columns=[c for c in ["fill_ptype", "fill_sale_date", "fill_sale_price", "fill_source"] if c in df])
    else:
        log(STEP, "county_fill", "no county_fill.parquet; state layer only")
    # Boulder has no land use values: use the rental license building type where one exists.
    from lib import licenses
    for src in cfg["sources"]["rental_licenses"]:
        lic = licenses.load(src)
        if lic.empty or "BUILDINGTYPE" not in lic:
            continue
        bt = lic.drop_duplicates("parcel_key").set_index("parcel_key").BUILDINGTYPE.str.upper().map(
            licenses.BUILDING_TYPES).dropna()
        m = (df.county == src["county"]) & (df.ptype == "unknown") & df.parcel_id.isin(bt.index)
        df.loc[m, "ptype"] = df.loc[m, "parcel_id"].map(bt)
        log(STEP, f"ptype_filled_from_licenses_{src['city']}", int(m.sum()))
    (df.groupby(["county", "land_use_desc", "ptype"]).size().rename("parcels").reset_index()
     .to_csv(interim_dir() / "land_use_classification.csv", index=False))

    # owner
    df["owner_raw"] = df["owner_name"].fillna("").astype(str).str.strip()
    df["owner_norm"] = _umap(df["owner_raw"], norm_name)
    df["owner_type"] = _umap(df["owner_norm"], owner_type)

    # addresses
    df["mail_norm"] = _umap(df["mail_addr1"], norm_addr)
    df["mail_zip5"] = df["mail_zip"].map(zip5)
    df["mail_state"] = df["mail_state"].fillna("").astype(str).str.upper().str.strip()
    df["mail_city"] = df["mail_city"].fillna("").astype(str).str.upper().str.strip()
    df["situs_norm"] = _umap(df["situs_addr"], norm_addr)
    df["situs_zip5"] = df["situs_zip"].map(zip5)

    # numbers and dates
    sd = df["sale_date"].astype(str).str.strip()
    parsed = pd.to_datetime(sd, format="%m/%d/%Y", errors="coerce")
    other = parsed.isna() & df["sale_date"].notna() & (sd != "") & (sd != "None")
    if other.any():
        parsed[other] = df.loc[other, "sale_date"].map(_to_date)
    df["sale_date"] = parsed
    df["sale_price"] = pd.to_numeric(df["sale_price"], errors="coerce")
    df["actual_value"] = pd.to_numeric(df["actual_value"], errors="coerce")

    # data gaps, counted not filled
    for col in ["owner_raw", "mail_norm", "situs_norm", "sale_date", "sale_price", "actual_value"]:
        miss = df[col].isna() | (df[col].astype(str) == "")
        log(STEP, f"missing_{col}_metro", int((miss & df.metro).sum()))
    log(STEP, "missing_location_metro", int((df.metro & df["lat"].isna()).sum()))

    for t, n in df[df.metro].ptype.value_counts().items():
        log(STEP, f"metro_ptype_{t}", int(n))

    df.drop(columns=["owner_name"]).to_parquet(interim_dir() / "parcels_clean.parquet", index=False)
    log(STEP, "parcels_clean", len(df))


if __name__ == "__main__":
    main()
