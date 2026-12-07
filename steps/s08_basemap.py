"""Step 08: basemap for the map page (wayfinding only; no data from this step is scored).

Downloads US Census TIGER/Line primary and secondary roads and incorporated places for
Colorado, clips them to the metro bounding box, simplifies the lines, and writes one compact
file, outputs/public/<date>/basemap.json:
    roads:  [[name, class, [[lon, lat], ...]], ...]   class 1 = interstate/freeway, 2 = highway
    places: [[name, lat, lon, land_area_km2], ...]    city and town labels
Local streets for the metro counties go to outputs/public/<date>/streets/<x>_<y>.json, one file
per 0.25-degree tile, so the map loads them only when zoomed in. Each file is a list of
[name, flat delta-encoded coordinates x 1e5]. The artifact page cannot load map tiles from other
hosts, so the basemap ships beside the data.
"""
from __future__ import annotations

import io
import json
import zipfile

import shapefile  # pyshp

from lib.common import SESSION, load_config, log, out_dir, raw_dir

STEP = "08_basemap"
TIGER = "https://www2.census.gov/geo/tiger/TIGER{y}/{layer}/tl_{y}_08_{name}.zip"
LAYERS = {"roads": ("PRISECROADS", "prisecroads"), "places": ("PLACE", "place")}
COUNTY_ROADS = "https://www2.census.gov/geo/tiger/TIGER{y}/ROADS/tl_{y}_08{fips}_roads.zip"
STREET_CLASSES = {"S1400", "S1630", "S1640"}  # local streets, ramps, service roads
TILE = 0.25


def _download(url: str, path) -> None:
    """Fetch a zip, keeping it only if it really is one. Census sometimes answers repeated
    downloads with a small HTML "Request Rejected" page; wait and retry a few times."""
    import time
    for i in range(4):
        r = SESSION.get(url, timeout=300)
        if r.ok and r.content[:2] == b"PK":
            path.write_bytes(r.content)
            return
        time.sleep(30 * (i + 1))
    raise RuntimeError(f"{url} did not return a zip file after 4 tries; rerun this step later")


def _county_roads(fips: str, year: int) -> shapefile.Reader:
    path = raw_dir() / "tiger" / f"tl_{year}_08{fips}_roads.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _download(COUNTY_ROADS.format(y=year, fips=fips), path)
    z = zipfile.ZipFile(path)
    stem = f"tl_{year}_08{fips}_roads"
    return shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")))


def streets(cfg: dict, year: int, tol: float) -> tuple[int, int]:
    """Write tiled local streets for the metro counties. Returns (segments, bytes)."""
    import math
    fips = cfg.get("basemap", {}).get("street_county_fips", ["001", "005", "013", "014", "031", "035", "059"])
    tiles: dict = {}
    for f in fips:
        rd = _county_roads(f, year)
        names = [x[0] for x in rd.fields[1:]]
        for sr in rd.iterShapeRecords():
            rec = dict(zip(names, sr.record))
            if rec.get("MTFCC") not in STREET_CLASSES:
                continue
            seg = _rdp(list(sr.shape.points), tol)
            if len(seg) < 2:
                continue
            q = [(round(x * 1e5), round(y * 1e5)) for x, y in seg]
            flat, px, py = [], 0, 0
            for x, y in q:
                flat += [x - px, y - py]
                px, py = x, y
            x0, y0 = seg[0]
            key = f"{math.floor(x0 / TILE)}_{math.floor(y0 / TILE)}"
            tiles.setdefault(key, []).append([rec.get("FULLNAME") or "", flat])
    d = out_dir(cfg) / "streets"
    d.mkdir(exist_ok=True)
    total, n = 0, 0
    for k, v in tiles.items():
        p = d / f"{k}.json"
        p.write_text(json.dumps(v, separators=(",", ":")))
        total += p.stat().st_size
        n += len(v)
    (out_dir(cfg) / "streets_index.json").write_text(json.dumps({"tile": TILE, "tiles": sorted(tiles)}))
    return n, total


def _shp(kind: str, year: int) -> shapefile.Reader:
    layer, name = LAYERS[kind]
    path = raw_dir() / "tiger" / f"tl_{year}_08_{name}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _download(TIGER.format(y=year, layer=layer, name=name), path)
    z = zipfile.ZipFile(path)
    stem = f"tl_{year}_08_{name}"
    return shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")))


def _rdp(pts: list, tol: float) -> list:
    """Douglas-Peucker line simplification (iterative)."""
    if len(pts) < 3:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        (x1, y1), (x2, y2) = pts[a], pts[b]
        dx, dy = x2 - x1, y2 - y1
        L = (dx * dx + dy * dy) ** .5 or 1e-12
        best, idx = 0.0, None
        for i in range(a + 1, b):
            x, y = pts[i]
            d = abs(dy * x - dx * y + x2 * y1 - y2 * x1) / L
            if d > best:
                best, idx = d, i
        if idx is not None and best > tol:
            keep[idx] = True
            stack += [(a, idx), (idx, b)]
    return [p for p, k in zip(pts, keep) if k]


def main() -> None:
    cfg = load_config()
    bm = cfg.get("basemap", {})
    year = bm.get("tiger_year", 2023)
    w, s, e, n = bm.get("bbox", [-105.75, 39.10, -103.70, 40.30])
    tol = bm.get("simplify_degrees", 0.0002)
    inside = lambda x, y: w <= x <= e and s <= y <= n  # noqa: E731

    roads = []
    rd = _shp("roads", year)
    f = [x[0] for x in rd.fields[1:]]
    for sr in rd.iterShapeRecords():
        rec = dict(zip(f, sr.record))
        cls = 1 if rec.get("MTFCC") == "S1100" else 2
        pts = sr.shape.points
        parts = list(sr.shape.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            seg = [p for p in pts[a:b]]
            if not any(inside(x, y) for x, y in seg):
                continue
            seg = _rdp(seg, tol)
            roads.append([rec.get("FULLNAME") or "", cls, [[round(x, 5), round(y, 5)] for x, y in seg]])

    places = []
    pl = _shp("places", year)
    f = [x[0] for x in pl.fields[1:]]
    for rec in pl.iterRecords():
        r = dict(zip(f, rec))
        lat, lon = float(r["INTPTLAT"]), float(r["INTPTLON"])
        if inside(lon, lat) and r.get("LSAD") in ("25", "43", "47", "57"):  # city, town, village, CDP
            places.append([r["NAME"], round(lat, 5), round(lon, 5), round(int(r["ALAND"]) / 1e6, 1)])
    places.sort(key=lambda p: -p[3])

    out = out_dir(cfg) / "basemap.json"
    syear = bm.get("street_tiger_year", year)
    src = f"US Census Bureau TIGER/Line {year}: primary and secondary roads, places (Colorado); {syear}: local streets"
    out.write_text(json.dumps({"source": src, "roads": roads, "places": places}, separators=(",", ":")))
    log(STEP, "basemap_road_segments", len(roads))
    log(STEP, "basemap_places", len(places))
    log(STEP, "basemap_bytes", out.stat().st_size)
    n, b = streets(cfg, bm.get("street_tiger_year", year), bm.get("street_simplify_degrees", 0.00003))
    log(STEP, "street_segments", n)
    log(STEP, "street_tile_bytes", b)


if __name__ == "__main__":
    main()
