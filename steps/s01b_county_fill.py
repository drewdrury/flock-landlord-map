"""Step 01b: fill county gaps in the state parcel layer from county assessor public data.

Gaps found in the April 2026 state load and the county source that fills each:
- Douglas: no sale date or price  -> Douglas County OpenData (ArcGIS) sales history (latest deed)
- Douglas: land use only "Residential" -> Douglas County OpenData building improvements
- Adams:   land use only "Residential" -> Adams County Property_Improvements (ArcGIS)
- Boulder: no land use at all          -> Boulder County Assessor Buildings.csv + Account_Parcels.csv

Output: data/raw/<date>/county_fill/<county>_*.csv raw pulls, then
data/interim/<date>/county_fill.parquet with one row per county account
(Douglas, Boulder) or state parcel_id (Adams): county, account, parcel_id, fill_ptype,
fill_sale_date, fill_sale_price, fill_source.
Step 02 applies fill_ptype where the state layer type is unknown or unspecified, and the sale
fields where the state layer has none. Nothing is estimated.
"""
from __future__ import annotations

import io
import sys

import pandas as pd

from lib.common import load_config, SESSION, get_json, interim_dir, log, raw_dir

STEP = "01b_county_fill"
DOUGLAS = "https://services.arcgis.com/seTexOicoRXDvRsJ/arcgis/rest/services/OpenData/FeatureServer"
ADAMS_IMPS = "https://services3.arcgis.com/4PNQOtAivErR7nbT/ArcGIS/rest/services/Property_Improvements/FeatureServer/0"
BOULDER = "https://assessor.boco.solutions/ASR_PublicDataFiles"

IMPROVEMENT_TYPES = {  # Adams proptype and Douglas PROPERTY_TYPE_CODE
    "RESIDENTIAL": "single_family", "TOWNHOUSE": "townhome", "CONDO": "condo",
    "DUPLEX": "two_to_four", "TRIPLEX": "two_to_four", "MULTIPLE UNIT": "multifamily_5plus",
    "MOBILE HOME": "manufactured", "COMMERCIAL": "commercial",
}
TYPE_RANK = ["multifamily_5plus", "two_to_four", "condo", "townhome", "single_family",
             "manufactured", "commercial"]  # when a parcel has several buildings, first wins


def arcgis_table(url: str, fields: str, name: str) -> pd.DataFrame:
    path = raw_dir() / "county_fill" / f"{name}.csv.gz"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        log(STEP, name, "reused existing raw file")
        return pd.read_csv(path, dtype=str)
    meta = get_json(url, {"f": "json"})
    oid = meta.get("objectIdField") or "OBJECTID"
    page = int(meta.get("maxRecordCount") or 1000)
    rows, offset = [], 0
    while True:
        data = get_json(f"{url}/query", {"where": "1=1", "outFields": fields, "returnGeometry": "false",
                                         "orderByFields": oid, "resultOffset": offset,
                                         "resultRecordCount": page, "f": "json"})
        feats = data.get("features", [])
        rows += [f["attributes"] for f in feats]
        offset += len(feats)
        if offset % 50000 < page:
            print(f"  {name}: {offset:,}", file=sys.stderr)
        if not feats or not data.get("exceededTransferLimit", len(feats) == page):
            break
    df = pd.DataFrame(rows).astype(str)
    df.to_csv(path, index=False)
    log(STEP, name, len(df), url)
    return df


def csv_file(url: str, name: str, usecols) -> pd.DataFrame:
    path = raw_dir() / "county_fill" / f"{name}.csv.gz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        r = SESSION.get(url, timeout=900)
        r.raise_for_status()
        pd.read_csv(io.BytesIO(r.content), dtype=str, usecols=usecols).to_csv(path, index=False)
    df = pd.read_csv(path, dtype=str)
    log(STEP, name, len(df), url)
    return df


def pick_type(types: pd.Series) -> str | None:
    t = [x for x in types if isinstance(x, str)]
    for k in TYPE_RANK:
        if k in t:
            return k
    return None


def douglas(min_price: float | None = None) -> pd.DataFrame:
    loc = arcgis_table(f"{DOUGLAS}/5", "ACCOUNT_NO,STATE_PARCEL_NO", "douglas_location")
    sales = arcgis_table(f"{DOUGLAS}/7", "ACCOUNT_NO,SALE_DATE,SALE_PRICE,DEED_TYPE", "douglas_sales")
    imps = arcgis_table(f"{DOUGLAS}/8", "ACCOUNT_NO,PROPERTY_TYPE_CODE", "douglas_improvements")
    loc = loc[loc.STATE_PARCEL_NO.notna() & (loc.STATE_PARCEL_NO != "None")].drop_duplicates("ACCOUNT_NO")
    # Default: latest recorded deed of any price, the same meaning as "last sale" in the state layer.
    # With candidate.douglas_hold_min_price set, the latest deed at or above that price is used,
    # so a $0 transfer (e.g. into the owner's own LLC or trust) does not reset years held.
    # Accounts with no such deed fall back to the latest deed of any price.
    sales["d"] = pd.to_datetime(pd.to_numeric(sales.SALE_DATE, errors="coerce"), unit="ms")
    sales["p"] = pd.to_numeric(sales.SALE_PRICE, errors="coerce")
    sales = sales.dropna(subset=["d"]).sort_values("d")
    s = sales.groupby("ACCOUNT_NO").tail(1).set_index("ACCOUNT_NO")
    if min_price:
        q = sales[sales.p >= min_price].groupby("ACCOUNT_NO").tail(1).set_index("ACCOUNT_NO")
        log(STEP, "douglas_accounts_hold_from_priced_sale", int(q.index.isin(s.index).sum()),
            f"latest deed >= {min_price:,.0f}; others keep latest deed")
        s = pd.concat([q, s[~s.index.isin(q.index)]])
    imps["t"] = imps.PROPERTY_TYPE_CODE.str.upper().str.strip().map(IMPROVEMENT_TYPES)
    t = imps.groupby("ACCOUNT_NO").t.agg(pick_type)
    out = loc.rename(columns={"ACCOUNT_NO": "account", "STATE_PARCEL_NO": "parcel_id"})
    out["fill_sale_date"] = out.account.map(s.d)
    out["fill_sale_price"] = out.account.map(s.p)
    out["fill_ptype"] = out.account.map(t)
    out["county"] = "Douglas"
    out["fill_source"] = "Douglas County Assessor OpenData (sales, improvements)"
    return out


def adams() -> pd.DataFrame:
    imps = arcgis_table(ADAMS_IMPS, "parcelnb,proptype", "adams_improvements")
    imps["t"] = imps.proptype.str.upper().str.strip().map(IMPROVEMENT_TYPES)
    t = imps.groupby("parcelnb").t.agg(pick_type).dropna()
    return pd.DataFrame({"parcel_id": t.index, "account": None, "fill_ptype": t.values, "county": "Adams",
                         "fill_source": "Adams County Assessor Property_Improvements"})


def boulder_type(cls: str, design: str, units) -> str | None:
    design = (design or "").upper()
    try:
        u = int(float(units))
    except (TypeError, ValueError):
        u = None
    if cls == "1212":
        return "townhome" if ("TOWNH" in design or "TWNHM" in design) else "single_family"
    if cls == "1230":
        return "condo"
    if cls == "1215":
        return "two_to_four"
    if cls == "1220":
        return "two_to_four" if (u is not None and u <= 4) else "multifamily_5plus"
    if cls == "1225":
        return "multifamily_5plus"
    if cls == "1235":
        return "manufactured"
    return None


def boulder() -> pd.DataFrame:
    acct = csv_file(f"{BOULDER}/Account_Parcels.csv", "boulder_account_parcels", ["strap", "Parcelno"])
    bld = csv_file(f"{BOULDER}/Buildings.csv", "boulder_buildings",
                   lambda c: c in {"strap", "bldgClass", "designCodeDscr", "UnitCount", "status_cd"})
    bld["t"] = [boulder_type(str(c).strip(), d, u) for c, d, u in zip(bld.bldgClass, bld.designCodeDscr, bld.UnitCount)]
    t = bld.groupby("strap").t.agg(pick_type)
    out = acct.drop_duplicates("strap").rename(columns={"strap": "account", "Parcelno": "parcel_id"})
    out["fill_ptype"] = out.account.map(t)
    out = out[out.fill_ptype.notna()]
    out["county"] = "Boulder"
    out["fill_source"] = "Boulder County Assessor Buildings.csv"
    return out


def main() -> None:
    cfg = load_config()
    min_price = cfg["candidate"].get("douglas_hold_min_price")
    frames = []
    for fn in (douglas, adams, boulder):
        try:
            f = fn(min_price) if fn is douglas else fn()
            frames.append(f)
            log(STEP, f"fill_rows_{fn.__name__}", len(f))
        except Exception as e:  # noqa: BLE001  a failed fill is logged, never guessed
            log(STEP, f"fill_failed_{fn.__name__}", str(e)[:300])
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out["parcel_id"] = out.parcel_id.astype(str).str.strip()
        out["account"] = out.account.where(out.account.notna(), None)
        out.to_parquet(interim_dir() / "county_fill.parquet", index=False)


if __name__ == "__main__":
    main()
