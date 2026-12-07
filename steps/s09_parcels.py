"""Step 09: lot outlines for the homes on the map (wayfinding only; nothing here is scored).

Pulls the parcel polygon for every home in outputs/public/<date>/map_data.json from the Colorado
OIT public parcels layer, simplifies it, and writes one file per 0.25-degree tile to
outputs/public/<date>/parcels/<x>_<y>.json, so the map loads them only at street zoom.
Each file is a list of [[home indexes], flat delta-encoded ring coordinates x 1e6]. Condo units
that share one parcel share one outline. The files hold geometry and map row numbers only:
no owner names or addresses.
"""
from __future__ import annotations

import gzip
import json
import math

import pandas as pd

from lib.common import get_json, interim_dir, load_config, log, out_dir, raw_dir
from steps.s08_basemap import TILE, _rdp

STEP = "09_parcels"
BATCH = 150


def _county_values(cfg: dict) -> dict:
    """Map each metro county name to the exact value the parcel layer uses."""
    counts = json.loads((raw_dir() / "probe" / "parcel_counts_by_county.json").read_text())
    vals = {str(r["county"]).strip().lower(): r["county"] for r in counts if r["county"] is not None}
    return {c: vals.get(c.lower(), c) for c in cfg["metro_counties"]}


def _fetch(cfg: dict, county_value: str, pids: list[str]) -> list:
    """Polygons for a list of parcel ids in one county, cached under data/raw/<date>/parcel_shapes/."""
    src = cfg["sources"]["oit_parcels"]
    fm = cfg["field_map"]
    path = raw_dir() / "parcel_shapes" / f"{str(county_value).replace(' ', '_')}.jsonl.gz"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return [json.loads(l) for l in gzip.open(path, "rt")]
    out = []
    for i in range(0, len(pids), BATCH):
        chunk = pids[i:i + BATCH]
        ids = ",".join("'" + p.replace("'", "''") + "'" for p in chunk)
        data = get_json(f"{src['layer_url']}/query", {
            "where": f"{fm['county']}='{county_value}' AND {fm['parcel_id']} IN ({ids})",
            "outFields": fm["parcel_id"], "returnGeometry": "true", "outSR": 4326, "f": "json",
        }, retries=src["max_retries"], sleep=src["sleep_seconds"])
        for ft in data.get("features", []):
            rings = (ft.get("geometry") or {}).get("rings") or []
            if rings:
                out.append([str(ft["attributes"][fm["parcel_id"]]).strip(), rings])
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    tmp.rename(path)
    return out


def _ring_rdp(ring: list, tol: float) -> list:
    """Simplify a closed ring. Plain Douglas-Peucker sees a closed ring as a zero-length line
    (first point == last point) and drops every vertex, so split it at the vertex farthest
    from the start and simplify the two halves."""
    if ring and ring[0] == ring[-1]:
        ring = ring[:-1]
    if len(ring) < 3:
        return []
    x0, y0 = ring[0]
    k = max(range(len(ring)), key=lambda i: (ring[i][0] - x0) ** 2 + (ring[i][1] - y0) ** 2)
    out = _rdp(ring[:k + 1], tol) + _rdp(ring[k:] + [ring[0]], tol)[1:]
    return out  # closed: ends on ring[0]


def main() -> None:
    cfg = load_config()
    tol = cfg.get("basemap", {}).get("parcel_simplify_degrees", 0.000005)
    df = pd.read_parquet(interim_dir() / "parcels_scored.parquet")
    show = df[(df.f5_portfolio | (df.flag_flock & df.metro & df.is_home))].reset_index(drop=True)  # same rows, same order as 07_export
    show["pid"] = show["parcel_id"].astype(str).str.strip()
    ok = ~show.pid.isin(["", "None", "nan"])
    log(STEP, "map_homes", len(show))
    log(STEP, "map_homes_without_parcel_id", int((~ok).sum()))

    tiles: dict = {}
    matched_homes, shapes = 0, 0
    for county, cv in _county_values(cfg).items():
        sub = show[ok & (show.county == county)]
        if sub.empty:
            continue
        homes_by_pid = sub.groupby("pid").apply(lambda g: [int(i) for i in g.index]).to_dict()
        got = _fetch(cfg, cv, sorted(homes_by_pid))
        seen = set()
        for pid, rings in got:
            if pid not in homes_by_pid or pid in seen:
                continue
            seen.add(pid)
            ring = _ring_rdp([tuple(p[:2]) for p in max(rings, key=len)], tol)
            if len(ring) < 4:
                continue
            q = [(round(x * 1e6), round(y * 1e6)) for x, y in ring]
            flat, px, py = [], 0, 0
            for x, y in q:
                flat += [x - px, y - py]
                px, py = x, y
            x0, y0 = ring[0]
            key = f"{math.floor(x0 / TILE)}_{math.floor(y0 / TILE)}"
            tiles.setdefault(key, []).append([homes_by_pid[pid], flat])
            shapes += 1
            matched_homes += len(homes_by_pid[pid])
        log(STEP, f"parcels_{county}", f"{len(seen)} of {len(homes_by_pid)} parcel ids matched")

    d = out_dir(cfg) / "parcels"
    d.mkdir(exist_ok=True)
    total = 0
    for k, v in tiles.items():
        p = d / f"{k}.json"
        p.write_text(json.dumps(v, separators=(",", ":")))
        total += p.stat().st_size
    (out_dir(cfg) / "parcels_index.json").write_text(json.dumps({"tile": TILE, "tiles": sorted(tiles)}))
    log(STEP, "parcel_outlines", shapes)
    log(STEP, "map_homes_with_outline", matched_homes)
    log(STEP, "parcel_tile_bytes", total)


if __name__ == "__main__":
    main()
