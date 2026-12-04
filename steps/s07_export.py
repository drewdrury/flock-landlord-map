"""Step 07: export map data, Salesforce-ready lead CSV and summary tables.

Public outputs (outputs/public/<date>/) mask individual owners as "Individual owner #NNNN"
and drop their mailing street. Trusts and entities show as recorded.
Private outputs (outputs/private/<date>/, git-ignored) are the same files unmasked.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from lib.common import as_of_date, interim_dir, load_config, log, out_dir

STEP = "07_export"


def mask_table(df: pd.DataFrame, cfg: dict) -> dict:
    groups = df.loc[df.group_type == "individual", "group_key"].dropna().unique()
    order = sorted(groups, key=lambda g: hashlib.sha1(g.encode()).hexdigest())
    return {g: cfg["privacy"]["mask_label"].format(n=i + 1) for i, g in enumerate(order)}


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, pd.Timestamp):
        return v.date().isoformat()
    return v


def map_records(df: pd.DataFrame, masks: dict, masked: bool) -> list[dict]:
    recs = []
    for r in df.itertuples():
        indiv = r.group_type == "individual"
        name = masks.get(r.group_key, r.group_name) if (masked and indiv) else r.group_name
        recs.append({k: _clean(v) for k, v in {
            "id": r.parcel_id, "lat": r.lat, "lon": r.lon, "county": r.county,
            "addr": r.situs_addr, "city": r.situs_city, "type": r.ptype,
            "owner": name, "owner_type": r.group_type, "group": r.group_key_id,
            "mail_city": r.mail_city, "mail_state": r.mail_state,
            "homes": r.homes_owned_statewide, "homes_metro": r.homes_owned_metro,
            "sale_date": r.sale_date, "sale_price": r.sale_price, "years_held": r.years_held,
            "value": r.actual_value, "equity_proxy": r.equity_proxy, "equity_note": r.equity_proxy_note,
            "rental": r.rental_status, "absentee": r.absentee_type, "high_value": bool(r.high_value_flag),
            "score": r.fit_score, "s_rental": r.score_rental, "s_absentee": r.score_absentee,
            "s_hold": r.score_hold, "s_portfolio": r.score_portfolio, "s_equity": r.score_equity,
            "long_hold": bool(r.f6_long_hold), "top_tier": bool(r.f7_top_tier),
            "flock": bool(r.flag_flock), "linked": r.link_reason or None,
        }.items()})
    return recs


def leads(df: pd.DataFrame, masks: dict, masked: bool, asof: str) -> pd.DataFrame:
    hl = df[df.f5_portfolio].copy()
    hl["valid_sale_price"] = hl.sale_price.where(hl.equity_proxy.notna())
    hl["valid_value"] = hl.actual_value.where(hl.equity_proxy.notna())
    g = hl.groupby("group_key")
    out = pd.DataFrame({
        "group_name": g.group_name.first(), "group_type": g.group_type.first(),
        "Street": g.mail_addr1.first(), "City": g.mail_city.first(), "State": g.mail_state.first(),
        "PostalCode": g.mail_zip5.first(),
        "Fit_Score__c": g.fit_score.max(),
        "Homes_Owned__c": g.homes_owned_statewide.first(),
        "Homes_Owned_Metro__c": g.homes_owned_metro.first(),
        "Headline_Homes__c": g.size(),
        "Confirmed_Rental_Homes__c": g.rental_status.apply(lambda s: int((s == "Confirmed").sum())),
        "Likely_Rental_Homes__c": g.rental_status.apply(lambda s: int((s == "Likely").sum())),
        "Long_Hold_Homes__c": g.f6_long_hold.sum(),
        "Top_Tier_Homes__c": g.f7_top_tier.sum(),
        "Years_Held__c": g.years_held.max(),
        "Headline_Assessor_Value__c": g.actual_value.sum(),
        "Equity_Proxy__c": (g.valid_value.sum() / g.valid_sale_price.sum()).round(2),
        "Counties__c": g.county.apply(lambda s: "; ".join(sorted(set(s)))),
        "Linked_By__c": g.link_reason.apply(lambda s: "; ".join(sorted({x for x in s if x}))),
    })
    out["Rental_Status__c"] = np.where(out.Confirmed_Rental_Homes__c > 0, "Confirmed", "Likely")
    out["Equity_Proxy__c"] = out.Equity_Proxy__c.replace([np.inf, -np.inf], np.nan)
    out["LTV__c"] = ""
    out["Equity_Proxy_Note__c"] = "Equity proxy, not a loan balance"
    out["Absentee_Type__c"] = g.absentee_type.agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")
    out["Owner_Type__c"] = out.group_type
    out["LeadSource"] = "Public records prospecting map"
    out["Data_As_Of__c"] = asof
    indiv = out.group_type == "individual"
    out["Company"] = out.group_name
    out["LastName"] = np.select([indiv, out.group_type == "trust"], ["Owner", "Trustee"], "Entity contact")
    if masked:
        out.loc[indiv, "Company"] = [masks[k] for k in out.index[indiv]]
        out.loc[indiv, "Street"] = ""
    cols = ["Company", "LastName", "Street", "City", "State", "PostalCode", "LeadSource",
            "Fit_Score__c", "Homes_Owned__c", "Homes_Owned_Metro__c", "Headline_Homes__c",
            "Confirmed_Rental_Homes__c", "Likely_Rental_Homes__c", "Long_Hold_Homes__c",
            "Top_Tier_Homes__c", "Years_Held__c", "Rental_Status__c", "Absentee_Type__c",
            "Equity_Proxy__c", "Equity_Proxy_Note__c", "LTV__c", "Headline_Assessor_Value__c",
            "Counties__c", "Owner_Type__c", "Linked_By__c", "Data_As_Of__c"]
    out = out[cols].sort_values(["Fit_Score__c", "Headline_Homes__c"], ascending=False)
    out.insert(0, "Rank", range(1, len(out) + 1))
    return out


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(interim_dir() / "parcels_scored.parquet")
    asof = as_of_date(cfg).isoformat()

    show = df[(df.f5_portfolio | (df.flag_flock & df.metro & df.is_home))].copy()
    ids = {g: i for i, g in enumerate(sorted(show.group_key.dropna().unique()))}
    show["group_key_id"] = show.group_key.map(ids)
    masks = mask_table(df, cfg)

    for masked, private in [(True, False), (False, True)]:
        d = out_dir(cfg, private=private)
        recs = map_records(show, masks, masked)
        (d / "map_data.json").write_text(json.dumps({"as_of": asof, "homes": recs}, separators=(",", ":")))
        ld = leads(df, masks, masked, asof)
        ld.to_csv(d / "salesforce_leads.csv", index=False)
        tag = "private" if private else "public"
        log(STEP, f"{tag}_map_homes", len(recs))
        log(STEP, f"{tag}_leads", len(ld))

    log(STEP, "flock_owned_homes_metro", int((df.flag_flock & df.metro & df.is_home).sum()))
    log(STEP, "flock_owned_homes_statewide", int((df.flag_flock & df.is_home).sum()))
    log(STEP, "individual_owner_groups_masked", len(masks))


if __name__ == "__main__":
    main()
