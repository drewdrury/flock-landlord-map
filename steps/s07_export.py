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
    """Stable masked labels for individual owners (and personal trusts when configured)."""
    pv = cfg["privacy"]
    out = {}
    kinds = [("individual", pv["mask_label"])]
    if pv.get("mask_trusts"):
        kinds.append(("trust", pv.get("trust_mask_label", "Personal trust #{n:04d}")))
    for gtype, label in kinds:
        groups = df.loc[df.group_type == gtype, "group_key"].dropna().unique()
        order = sorted(groups, key=lambda g: hashlib.sha1(g.encode()).hexdigest())
        out.update({g: label.format(n=i + 1) for i, g in enumerate(order)})
    return out


def rep_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One representative row per owner group: the mailing address used on the most of
    its homes (ties go to the higher Fit Score). Lead address, city, state and absentee
    type all come from this one row, so they always describe the same address."""
    d = df.assign(_mk=df.mail_norm.fillna("") + "|" + df.mail_zip5.fillna(""))
    d["_n"] = d.groupby(["group_key", "_mk"])._mk.transform("size")
    d = d.sort_values(["group_key", "_n", "fit_score"], ascending=[True, False, False])
    return d.drop_duplicates("group_key").set_index("group_key")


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


TYPES = ["single_family", "townhome", "condo", "two_to_four", "residential_unspecified"]
ABS = ["out_of_state", "colorado_outside_metro", "in_metro_elsewhere"]


def map_payload(df: pd.DataFrame, masks: dict, masked: bool, cfg: dict, asof: str) -> dict:
    """Compact map data: an owner table plus one array per home (see FIELDS)."""
    counties = list(cfg["metro_counties"])
    owners, oidx = [], {}
    rep = rep_rows(df)
    for g, sub in df.groupby("group_key", sort=True):
        r = rep.loc[g]
        hide = masked and g in masks
        name = masks[g] if hide else r.group_name
        oidx[g] = len(owners)
        members = sorted({m for m in sub.owner_raw if m}) if not (hide or r.group_type == "individual") else []
        owners.append([name, r.group_type, r.mail_city or "", r.mail_state or "",
                       int(r.homes_owned_statewide), int(r.homes_owned_metro),
                       _clean(sub.fit_score.max()), r.link_reason or "",
                       members if len(members) > 1 else [], bool(sub.flag_flock.any())])
    homes = []
    for r in df.itertuples():
        flags = (1 if r.high_value_flag else 0) | (2 if r.f6_long_hold else 0) | (
            4 if r.f7_top_tier else 0) | (8 if r.ptype == "residential_unspecified" else 0) | (
            16 if r.flag_flock else 0) | (32 if r.f8_call_first else 0)
        rental = {"Confirmed": 0, "Likely": 1}.get(r.rental_status, 2)
        homes.append([
            _clean(round(r.lat, 5)) if r.lat == r.lat else None,
            _clean(round(r.lon, 5)) if r.lon == r.lon else None,
            oidx[r.group_key], counties.index(r.county),
            TYPES.index(r.ptype) if r.ptype in TYPES else -1,
            r.situs_addr or "", r.situs_city or "",
            r.sale_date.strftime("%Y-%m-%d") if isinstance(r.sale_date, pd.Timestamp) and not pd.isna(r.sale_date) else None,
            _clean(r.sale_price), _clean(r.years_held), _clean(r.actual_value), _clean(r.equity_proxy),
            rental, ABS.index(r.absentee_type) if r.absentee_type in ABS else -1,
            _clean(r.fit_score), _clean(r.score_rental), _clean(r.score_absentee), _clean(r.score_hold),
            _clean(r.score_portfolio), _clean(r.score_equity), flags, _clean(r.score_estate),
        ])
    return {
        "as_of": asof, "masked": masked, "counties": counties, "types": TYPES, "absentee": ABS,
        "owner_fields": ["name", "type", "mail_city", "mail_state", "homes_statewide", "homes_metro",
                         "best_score", "linked_by", "linked_entities", "flock"],
        "home_fields": ["lat", "lon", "owner", "county", "type", "addr", "city", "sale_date",
                        "sale_price", "years_held", "value", "equity_proxy", "rental", "absentee",
                        "score", "s_rental", "s_absentee", "s_hold", "s_portfolio", "s_equity", "flags",
                        "s_estate"],
        "flag_bits": {"high_value": 1, "long_hold": 2, "top_tier": 4, "type_unverified": 8, "flock": 16, "call_first": 32},
        "weights": cfg["fit_score"],
        "owners": owners, "homes": homes,
    }


def leads(df: pd.DataFrame, masks: dict, masked: bool, asof: str) -> pd.DataFrame:
    hl = df[df.f5_portfolio].copy()
    hl["valid_sale_price"] = hl.sale_price.where(hl.equity_proxy.notna())
    hl["valid_value"] = hl.actual_value.where(hl.equity_proxy.notna())
    g = hl.groupby("group_key")
    rep = rep_rows(hl)
    out = pd.DataFrame({
        "group_name": g.group_name.first(), "group_type": g.group_type.first(),
        "Street": rep.mail_addr1, "City": rep.mail_city, "State": rep.mail_state,
        "PostalCode": rep.mail_zip5,
        "Fit_Score__c": g.fit_score.max(),
        "Homes_Owned__c": g.homes_owned_statewide.first(),
        "Homes_Owned_Metro__c": g.homes_owned_metro.first(),
        "Headline_Homes__c": g.size(),
        "Confirmed_Rental_Homes__c": g.rental_status.apply(lambda s: int((s == "Confirmed").sum())),
        "Likely_Rental_Homes__c": g.rental_status.apply(lambda s: int((s == "Likely").sum())),
        "Long_Hold_Homes__c": g.f6_long_hold.sum(),
        "Top_Tier_Homes__c": g.f7_top_tier.sum(),
        "Call_First_Homes__c": g.f8_call_first.sum(),
        "Estate_Signal__c": g.estate_signal.first(),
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
    out["Absentee_Type__c"] = rep.absentee_type.fillna("")
    out["Owner_Type__c"] = out.group_type
    out["LeadSource"] = "Public records prospecting map"
    out["Data_As_Of__c"] = asof
    indiv = out.group_type == "individual"
    out["Company"] = out.group_name
    out["LastName"] = np.select([indiv, out.group_type == "trust"], ["Owner", "Trustee"], "Entity contact")
    if masked:
        hide = out.index.isin(list(masks))
        out.loc[hide, "Company"] = [masks[k] for k in out.index[hide]]
        out.loc[hide, "Street"] = ""
    cols = ["Company", "LastName", "Street", "City", "State", "PostalCode", "LeadSource",
            "Fit_Score__c", "Homes_Owned__c", "Homes_Owned_Metro__c", "Headline_Homes__c",
            "Confirmed_Rental_Homes__c", "Likely_Rental_Homes__c", "Long_Hold_Homes__c",
            "Top_Tier_Homes__c", "Call_First_Homes__c", "Estate_Signal__c", "Years_Held__c", "Rental_Status__c", "Absentee_Type__c",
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
        payload = map_payload(show, masks, masked, cfg, asof)
        recs = payload["homes"]
        (d / "map_data.json").write_text(json.dumps(payload, separators=(",", ":"), default=str))
        ld = leads(df, masks, masked, asof)
        ld.to_csv(d / "salesforce_leads.csv", index=False)
        tag = "private" if private else "public"
        log(STEP, f"{tag}_map_homes", len(recs))
        log(STEP, f"{tag}_leads", len(ld))

    log(STEP, "flock_owned_homes_metro", int((df.flag_flock & df.metro & df.is_home).sum()))
    log(STEP, "flock_owned_homes_statewide", int((df.flag_flock & df.is_home).sum()))
    log(STEP, "owner_groups_masked", len(masks))


if __name__ == "__main__":
    main()
