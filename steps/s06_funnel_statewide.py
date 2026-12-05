"""Step 06: Denver metro funnel (exact) and Colorado statewide range (Estimate).

Metro funnel: one row per step, with homes, unique owners (after LLC linking) and total
assessor value; Confirmed and Likely shown separately from the rental row down.

Statewide (Estimate):
- Residential parcels by county come from the statewide parcel layer. Counties missing from
  the layer use Census housing units times the metro ratio of residential parcels per housing unit.
- Ratio method (as specified): metro headline ratio (headline homes / residential parcels)
  applied county by county.
- Direct method (cross-check): the same rules run on each county's own parcel records.
  No rental license data outside license cities, so outside counties are Likely only.
- Resort counties (listed in config or ACS seasonal vacancy share above threshold) are
  excluded from base and low, included in high.
- Low applies the measured license rate among absentee homes (where license data exists) to
  every Likely rental. Base excludes resort counties. High includes them.
- ACS cross-check: renter-occupied 1 to 4 unit homes by county vs tagged rentals.
"""
from __future__ import annotations

import json

import pandas as pd

from lib.common import ROOT, interim_dir, load_config, log, out_dir, raw_dir

STEP = "06_funnel"

ROWS = [
    ("f1_residential", "All residential parcels"),
    ("f2_flock_type", "Homes matching Flock's property criteria"),
    ("f3_rental", "Confirmed or Likely rentals"),
    ("f4_absentee", "Absentee owners"),
    ("f4b_one_plus", "Owners with 1 to 25 homes"),
    ("f5_portfolio", "Owners with 2 to 25 homes (headline)"),
    ("f6_long_hold", "Priority tier: held 10+ years"),
    ("f7_top_tier", "Priority tier: top Fit Score"),
]


def funnel(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for i, (col, label) in enumerate(ROWS, 1):
        m = df[col]
        row = {"step": i, "label": label, "homes": int(m.sum()),
               "owners": int(df.loc[m, "group_key"].nunique()),
               "assessor_value": float(df.loc[m, "actual_value"].sum())}
        if i >= 3:
            for s in ["Confirmed", "Likely"]:
                mm = m & (df.rental_status == s)
                row[f"homes_{s.lower()}"] = int(mm.sum())
                row[f"owners_{s.lower()}"] = int(df.loc[mm, "group_key"].nunique())
                row[f"value_{s.lower()}"] = float(df.loc[mm, "actual_value"].sum())
        out.append(row)
    return pd.DataFrame(out)


ACS_VARS = {
    "B25001_E001": "housing_units",
    "B25004_E006": "vacant_seasonal",
    "B25032_E013": "renter_occ_total",
    "B25032_E014": "renter_occ_1_detached",
    "B25032_E015": "renter_occ_1_attached",
    "B25032_E016": "renter_occ_2",
    "B25032_E017": "renter_occ_3_4",
}


def load_acs(cfg: dict) -> pd.DataFrame:
    c = cfg["sources"]["census"]
    names = pd.read_csv(ROOT / "inputs" / "colorado_counties.csv", dtype=str).set_index("county_fips").county
    out = pd.DataFrame(index=names.values)
    for t in c["tables"]:
        d = pd.read_csv(raw_dir() / f"acs5_{c['acs_year']}_{t}_colorado_counties.csv", dtype=str)
        d["county"] = d.GEO_ID.str[-3:].map(names)
        d = d.set_index("county")
        for k, v in ACS_VARS.items():
            if k in d.columns:
                out[v] = pd.to_numeric(d[k], errors="coerce")
    out["renter_1_4"] = out[["renter_occ_1_detached", "renter_occ_1_attached", "renter_occ_2", "renter_occ_3_4"]].sum(axis=1)
    out["seasonal_share"] = out.vacant_seasonal / out.housing_units
    out.index.name = "county"
    return out


def statewide_flags(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c = cfg["candidate"]
    pc = cfg["property_criteria"]
    d = pd.DataFrame({"county": df.county})
    d["residential"] = df.ptype.isin(pc["residential_types"])
    d["home"] = df.is_home
    d["rental"] = d.home & df.rental_status.notna()
    d["headline"] = (d.rental & (df.absentee == True)  # noqa: E712
                     & df.homes_owned_statewide.between(c["min_homes"], c["max_homes"])
                     & ~df.flag_institution & ~df.flag_flock & ~df.flag_non_landlord)
    d["headline_confirmed"] = d.headline & (df.rental_status == "Confirmed")
    d["headline_value"] = df.actual_value.where(d.headline, 0)
    return d.groupby("county").sum(numeric_only=True)


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(interim_dir() / "parcels_scored.parquet")
    pub = out_dir(cfg)

    f = funnel(df)
    f.to_csv(pub / "metro_funnel.csv", index=False)
    for r in f.itertuples():
        log(STEP, f"funnel_{r.step}", {"homes": r.homes, "owners": r.owners,
                                       "assessor_value": round(r.assessor_value)}, r.label)

    hl = df[df.f5_portfolio]
    by_c = hl.groupby("county").agg(homes=("parcel_id", "size"), owners=("group_key", "nunique"),
                                    assessor_value=("actual_value", "sum"),
                                    confirmed=("rental_status", lambda s: int((s == "Confirmed").sum())),
                                    likely=("rental_status", lambda s: int((s == "Likely").sum())))
    by_c = by_c.reindex(cfg["metro_counties"]).fillna(0)
    by_c.to_csv(pub / "metro_headline_by_county.csv")

    # ---------------- statewide
    a = load_acs(cfg)
    sw = statewide_flags(df, cfg).reindex(a.index)
    st = a[["housing_units", "seasonal_share", "renter_1_4"]].join(sw)
    st["in_layer"] = st.residential.notna()
    st["metro"] = st.index.isin(cfg["metro_counties"])
    thr = cfg["statewide"]["resort_seasonal_share_threshold"]
    st["resort"] = st.index.isin(cfg["statewide"]["resort_counties_always"]) | (st.seasonal_share > thr)

    metro = st[st.metro & st.in_layer]
    parcels_per_hu = metro.residential.sum() / metro.housing_units.sum()
    headline_ratio = metro.headline.sum() / metro.residential.sum()
    st["residential_used"] = st.residential.where(st.in_layer, (st.housing_units * parcels_per_hu).round())
    st["residential_source"] = st.in_layer.map({True: "State parcel layer", False: "Census housing units x metro parcel ratio"})
    st["est_ratio"] = (st.residential_used * headline_ratio).round()
    st["est_direct"] = st.headline.where(st.in_layer, st.est_ratio)
    st["acs_gap"] = (st.rental / st.renter_1_4).round(2)

    lic = [r for r in _log_values("04_tag_rentals") if r["metric"].startswith("license_rate_among_absentee_")]
    p = float(lic[-1]["value"]) if lic else None  # latest run; the log appends across reruns

    non_metro = st[~st.metro]
    exact_metro = int(metro.headline.sum())
    exact_metro_conf = int(metro.headline_confirmed.sum())
    base = exact_metro + int(non_metro.loc[~non_metro.resort, "est_direct"].sum())
    high = exact_metro + int(non_metro.est_direct.sum())
    if p is not None:
        low = exact_metro_conf + round((exact_metro - exact_metro_conf) * p) + round(
            non_metro.loc[~non_metro.resort, "est_direct"].sum() * p)
    else:
        low = exact_metro + int(non_metro.loc[~non_metro.resort, "est_ratio"].sum() * 0.5)
    summary = {
        "label": "Estimate",
        "metro_exact_headline_homes": exact_metro,
        "metro_exact_confirmed": exact_metro_conf,
        "metro_headline_ratio": round(headline_ratio, 5),
        "metro_parcels_per_housing_unit": round(parcels_per_hu, 4),
        "license_rate_among_absentee": p,
        "statewide_low": int(low), "statewide_base": int(base), "statewide_high": int(high),
        "statewide_ratio_method_total": int(exact_metro + non_metro.est_ratio.sum()),
        "resort_counties": sorted(st[st.resort].index.tolist()),
        "counties_missing_from_layer": sorted(st[~st.in_layer].index.tolist()),
    }
    st.to_csv(pub / "statewide_by_county.csv")
    (pub / "statewide_summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        log(STEP, k, v)


def _log_values(step: str) -> list[dict]:
    from lib.common import log_path
    out = []
    if log_path().exists():
        for line in log_path().read_text().splitlines():
            r = json.loads(line)
            if r["step"] == step:
                out.append(r)
    return out


if __name__ == "__main__":
    main()
