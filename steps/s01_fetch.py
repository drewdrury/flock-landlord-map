"""Step 01: fetch every public source and save the raw pull under data/raw/<date>/.

Re-running with the same RUN_DATE reuses files already on disk, so a run can be repeated on
identical data. A new date pulls fresh data.

Sources
- Colorado OIT public parcels composite (ArcGIS REST), paged with resultOffset.
  Metro counties are pulled with a point location; other counties without geometry.
- Colorado Secretary of State business entities (Socrata API), paged.
- Census ACS 5-year county tables (Census API).
- Rental license bulk files listed in config.yaml.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys

from lib.common import get_json, load_config, log, raw_dir, SESSION

STEP = "01_fetch"


# ------------------------------------------------------------------ parcels
def _centroid(geom: dict | None):
    """Mean of the outer ring vertices. Good enough for a map pin on a parcel."""
    if not geom:
        return None, None
    if "x" in geom:
        return geom["y"], geom["x"]
    rings = geom.get("rings") or []
    if not rings or not rings[0]:
        return None, None
    ring = rings[0]
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return round(sum(ys) / len(ys), 6), round(sum(xs) / len(xs), 6)


def fetch_county_parcels(cfg: dict, county_value: str, with_geom: bool) -> int:
    src = cfg["sources"]["oit_parcels"]
    layer = src["layer_url"]
    fm = cfg["field_map"]
    fields = sorted({v for v in fm.values() if v} | {"OBJECTID"})
    path = raw_dir() / "parcels" / f"{county_value.replace(' ', '_')}.jsonl.gz"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        n = sum(1 for _ in gzip.open(path, "rt"))
        log(STEP, f"parcels_{county_value}", n, "reused existing raw file")
        return n

    tmp = path.with_suffix(".partial")
    n, offset = 0, 0
    with gzip.open(tmp, "wt") as f:
        while True:
            params = {
                "where": f"{fm['county']}='{county_value}'",
                "outFields": ",".join(fields),
                "orderByFields": "OBJECTID",
                "resultOffset": offset,
                "resultRecordCount": src["page_size"],
                "returnGeometry": "true" if with_geom else "false",
                "f": "json",
            }
            if with_geom:
                params.update({"returnGeometry": "false", "returnCentroid": "true",
                               "outSR": 4326})
            data = get_json(f"{layer}/query", params, retries=src["max_retries"],
                            sleep=src["sleep_seconds"])
            feats = data.get("features", [])
            for ft in feats:
                rec = ft["attributes"]
                if with_geom:
                    rec["_lat"], rec["_lon"] = _centroid(ft.get("centroid") or ft.get("geometry"))
                f.write(json.dumps(rec) + "\n")
            n += len(feats)
            offset += len(feats)
            if not feats or not data.get("exceededTransferLimit", len(feats) == src["page_size"]):
                break
            if n % 20000 < src["page_size"]:
                print(f"  {county_value}: {n:,}", file=sys.stderr)
    tmp.rename(path)
    log(STEP, f"parcels_{county_value}", n)
    return n


def fetch_parcels(cfg: dict) -> None:
    counts = json.loads((raw_dir() / "probe" / "parcel_counts_by_county.json").read_text())
    metro = {c.lower() for c in cfg["metro_counties"]}
    total = 0
    counts = sorted(counts, key=lambda r: (str(r["county"]).strip().lower() not in metro, str(r["county"])))
    for row in counts:
        cv = row["county"]
        if cv is None:
            continue
        total += fetch_county_parcels(cfg, cv, with_geom=str(cv).strip().lower() in metro)
    log(STEP, "parcels_total_statewide", total)


# ------------------------------------------------------------------ SOS
def fetch_sos(cfg: dict) -> None:
    sos = cfg["sources"]["sos_entities"]
    path = raw_dir() / "sos_entities.csv.gz"
    if path.exists():
        log(STEP, "sos_entities", "reused existing raw file")
        return
    url = f"https://{sos['domain']}/resource/{sos['dataset_id']}.csv"
    tmp = path.with_suffix(".partial")
    n, offset, header_written = 0, 0, False
    with gzip.open(tmp, "wt", newline="") as f:
        while True:
            r = SESSION.get(url, params={"$limit": sos["page_size"], "$offset": offset,
                                         "$order": ":id"}, timeout=300)
            r.raise_for_status()
            lines = r.text.splitlines(keepends=True)
            if len(lines) <= 1:
                break
            if not header_written:
                f.write(lines[0])
                header_written = True
            f.writelines(lines[1:])
            rows = sum(1 for _ in csv.reader(lines[1:]))
            n += rows
            offset += sos["page_size"]
            print(f"  SOS: {n:,}", file=sys.stderr)
            if rows < sos["page_size"]:
                break
    tmp.rename(path)
    log(STEP, "sos_entities", n)


# ------------------------------------------------------------------ Census
def fetch_census(cfg: dict) -> None:
    """ACS 5-year table-based summary files. National files, filtered to Colorado counties."""
    c = cfg["sources"]["census"]
    for table in c["tables"]:
        path = raw_dir() / f"acs5_{c['acs_year']}_{table}_colorado_counties.csv"
        if path.exists():
            log(STEP, f"census_{table}", "reused existing raw file")
            continue
        url = c["table_url"].format(year=c["acs_year"], table=table)
        r = SESSION.get(url, timeout=600, stream=True)
        r.raise_for_status()
        r.encoding = r.encoding or "utf-8"  # server sends no charset; iter_lines would yield bytes
        keep, header = [], None
        prefix = f"0500000US{c['state_fips']}"
        for line in r.iter_lines(decode_unicode=True):
            if header is None:
                header = line
                continue
            if line.startswith(prefix):
                keep.append(line)
        path.write_text("\n".join([header] + keep).replace("|", ",") + "\n")
        log(STEP, f"census_{table}", len(keep), url)


# ------------------------------------------------------------------ rental licenses
def fetch_rental_licenses(cfg: dict) -> None:
    for src in cfg["sources"]["rental_licenses"]:
        path = raw_dir() / f"rental_licenses_{src['city']}_{src['kind']}.jsonl.gz"
        if path.exists():
            log(STEP, f"licenses_{src['city']}_{src['kind']}", "reused existing raw file")
            continue
        meta = get_json(src["url"], {"f": "json"})
        oid = meta.get("objectIdField") or next(
            (fl["name"] for fl in meta.get("fields", []) if fl["type"] == "esriFieldTypeOID"), "OBJECTID")
        n, offset = 0, 0
        tmp = path.with_suffix(".partial")
        with gzip.open(tmp, "wt") as f:
            while True:
                data = get_json(f"{src['url']}/query", {
                    "where": "1=1", "outFields": "*", "returnGeometry": "false",
                    "orderByFields": oid, "resultOffset": offset,
                    "resultRecordCount": 1000, "f": "json"})
                feats = data.get("features", [])
                for ft in feats:
                    f.write(json.dumps(ft["attributes"]) + "\n")
                n += len(feats)
                offset += len(feats)
                if not feats or not data.get("exceededTransferLimit", len(feats) == 1000):
                    break
        tmp.rename(path)
        log(STEP, f"licenses_{src['city']}_{src['kind']}", n, src["url"])


def main() -> None:
    cfg = load_config()
    only = set(sys.argv[1:])  # optional: census licenses parcels sos
    if not only or "census" in only:
        fetch_census(cfg)
    if not only or "licenses" in only:
        fetch_rental_licenses(cfg)
    if not only or "sos" in only:
        fetch_sos(cfg)
    if not only or "parcels" in only:
        fetch_parcels(cfg)


if __name__ == "__main__":
    main()
