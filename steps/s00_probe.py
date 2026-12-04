"""Step 00 (diagnostic): describe every source before pulling it.

Writes data/raw/<date>/probe/*.json: the parcel layer schema, parcel counts by county
(count-only statistics query, no records downloaded), land use values per metro county,
the SOS dataset columns and row count, and a Census API check.
"""
from __future__ import annotations

import json

from lib.common import SESSION, get_json, load_config, log, raw_dir

STEP = "00_probe"


def parcel_counts_by_county(layer: str, county_field: str) -> list[dict]:
    stats = json.dumps([{"statisticType": "count", "onStatisticField": "OBJECTID",
                         "outStatisticFieldName": "n"}])
    data = get_json(f"{layer}/query", {
        "where": "1=1", "groupByFieldsForStatistics": county_field,
        "outStatistics": stats, "f": "json"})
    return sorted(({"county": f["attributes"][county_field], "parcels": f["attributes"]["n"]}
                   for f in data["features"]), key=lambda r: str(r["county"]))


def land_use_values(layer: str, county_field: str, county: str, code_f: str, desc_f: str) -> list:
    stats = json.dumps([{"statisticType": "count", "onStatisticField": "OBJECTID",
                         "outStatisticFieldName": "n"}])
    group = ",".join(f for f in [code_f, desc_f] if f)
    data = get_json(f"{layer}/query", {
        "where": f"{county_field}='{county}'", "groupByFieldsForStatistics": group,
        "outStatistics": stats, "f": "json"})
    return sorted((f["attributes"] for f in data["features"]), key=lambda a: -a["n"])


def main() -> None:
    cfg = load_config()
    out = raw_dir() / "probe"
    out.mkdir(exist_ok=True)
    layer = cfg["sources"]["oit_parcels"]["layer_url"]
    fm = cfg["field_map"]

    meta = get_json(layer, {"f": "json"})
    (out / "parcel_layer_schema.json").write_text(json.dumps(meta, indent=1))
    log(STEP, "parcel_layer_maxRecordCount", meta.get("maxRecordCount"))
    log(STEP, "parcel_layer_fields", len(meta.get("fields", [])))

    counts = parcel_counts_by_county(layer, fm["county"])
    (out / "parcel_counts_by_county.json").write_text(json.dumps(counts, indent=1))
    present = {str(c["county"]).strip().title() for c in counts}
    log(STEP, "counties_in_layer", len(present))
    missing = [c for c in cfg["metro_counties"] if c not in present]
    log(STEP, "metro_counties_missing", missing)

    lu = {}
    for c in cfg["metro_counties"]:
        if c in present:
            match = next(x["county"] for x in counts if str(x["county"]).strip().title() == c)
            lu[c] = land_use_values(layer, fm["county"], match, fm["land_use_code"], fm["land_use_desc"])
    (out / "land_use_values_metro.json").write_text(json.dumps(lu, indent=1))

    sos = cfg["sources"]["sos_entities"]
    cols = get_json(f"https://{sos['domain']}/api/views/{sos['dataset_id']}.json")
    (out / "sos_dataset_meta.json").write_text(json.dumps(cols, indent=1)[:200000])
    n = get_json(f"https://{sos['domain']}/resource/{sos['dataset_id']}.json", {"$select": "count(*)"})
    log(STEP, "sos_rows", n)

    c = cfg["sources"]["census"]
    for t in c["tables"]:
        url = c["table_url"].format(year=c["acs_year"], table=t)
        h = SESSION.head(url, timeout=60)
        log(STEP, f"census_{t}_reachable", h.status_code, url)


if __name__ == "__main__":
    main()
