"""Step 04: tag rental status and absentee type.

Confirmed rental: the parcel number matches an active long-term rental license
                  (Denver citywide, City of Boulder).
Likely rental:    owner mailing address differs from the property address, with no long-term
                  license match and no Denver
                  short-term rental license (Denver STRs must be the host's primary residence).
                  The parcel layer has no owner-occupant field, so these are the only signals.
                  Addresses are compared on house number plus the first word of the street
                  name (directionals, street type and unit ignored), and the ZIP when both
                  sides have one. This is deliberately conservative: an owner who lives in
                  another unit of the same building is treated as owner-occupant.
                  A parcel with no property address has unknown absentee status (not Likely).
Absentee type:    out_of_state, colorado_outside_metro, in_metro_elsewhere, by mailing address.
                  Metro ZIPs are derived from the parcel data itself: a ZIP is "metro" when most
                  parcels using it, as the property ZIP or as the mailing ZIP of an
                  owner-occupied home, sit in a metro county. The second rule covers counties
                  whose parcels carry no property ZIP (Adams, Boulder, Broomfield).
"""
from __future__ import annotations

import pandas as pd

from lib.common import interim_dir, load_config, log, raw_dir
from lib import licenses
from lib.normalize import street_core

STEP = "04_tag_rentals"


NAME_SUBS = {"ST": "SAINT", "STE": "SAINT", "MT": "MOUNT", "FT": "FORT"}


def _cmp(addr_norm: str) -> str:
    """Comparison key: house number plus the first word of the street name.
    Drops directionals, street type and unit, so "1 W ELM DR 80", "1 ELM DR #80" and
    "1 ELM DRIVE" all match. Returns "" when there is no house number (PO boxes etc.)."""
    toks = [t for t in street_core(addr_norm).split(" ") if t and t not in DIRS]
    if len(toks) < 2 or not any(c.isdigit() for c in toks[0]) or toks[0] == "PO":
        return ""
    name = toks[1]
    if name in NAME_SUBS and len(toks) > 2:
        name = NAME_SUBS[name]
    return toks[0] + " " + name


DIRS = {"N", "S", "E", "W", "NE", "NW", "SE", "SW", "NORTH", "SOUTH", "EAST", "WEST"}


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(interim_dir() / "parcels_linked.parquet")

    u = pd.unique(pd.concat([df.situs_norm, df.mail_norm]).dropna())
    cmap = dict(zip(u, map(_cmp, u)))
    situs_core = df.situs_norm.map(cmap).fillna("")
    mail_core = df.mail_norm.map(cmap).fillna("")
    has_mail = df.mail_norm.fillna("") != ""
    has_situs = df.situs_norm.fillna("") != ""
    zip_ok = (df.mail_zip5 == df.situs_zip5) | (df.situs_zip5 == "") | (df.mail_zip5 == "")
    same = (situs_core != "") & (situs_core == mail_core) & zip_ok
    known = has_mail & has_situs
    df["absentee"] = [bool(a) if k else None for a, k in zip(has_mail & ~same, known)]
    log(STEP, "parcels_no_situs_address_absentee_unknown", int((has_mail & ~has_situs).sum()))

    z1 = df.loc[df.situs_zip5 != "", ["situs_zip5", "metro"]].rename(columns={"situs_zip5": "z"})
    z2 = df.loc[(df.absentee == False) & (df.mail_zip5 != ""), ["mail_zip5", "metro"]]  # noqa: E712
    z2 = z2.rename(columns={"mail_zip5": "z"})
    zip_county = pd.concat([z1, z2]).groupby("z").metro.mean()
    metro_zips = set(zip_county[zip_county > 0.5].index)
    log(STEP, "metro_zips_derived", len(metro_zips))

    def a_type(row):
        if row.absentee is not True:
            return None
        country = str(row.mail_country or "").upper().strip()
        if country not in ("", "US", "USA", "UNITED STATES", "NONE", "NAN"):
            return "out_of_state"
        if row.mail_state and row.mail_state not in ("CO", "COLORADO"):
            return "out_of_state"
        return "in_metro_elsewhere" if row.mail_zip5 in metro_zips else "colorado_outside_metro"

    df["absentee_type"] = [a_type(r) for r in df[["absentee", "mail_state", "mail_zip5", "mail_country"]].itertuples()]

    df["rental_license_match"] = False
    df["str_license"] = False
    covered = set()
    for src in cfg["sources"]["rental_licenses"]:
        lic = licenses.load(src)
        if lic.empty:
            log(STEP, f"licenses_{src['city']}_{src['kind']}", 0, "no raw file")
            continue
        keys = set(lic.parcel_key)
        m = (df.county == src["county"]) & df.parcel_id.isin(keys)
        col = "rental_license_match" if src["kind"] == "long_term" else "str_license"
        df.loc[m, col] = True
        matched = int(df.loc[df.county == src["county"], "parcel_id"].isin(keys).sum())
        log(STEP, f"licenses_{src['city']}_{src['kind']}_parcels", len(keys),
            f"{matched} matched to parcel layer")
        if src["kind"] == "long_term":
            covered.add(src["county"])
    # Long-term license coverage is city-wide, not county-wide (Boulder city inside Boulder County).
    df["rental_status"] = None
    likely = (df.absentee == True) & ~df.str_license  # noqa: E712
    df.loc[likely, "rental_status"] = "Likely"
    df.loc[df.rental_license_match, "rental_status"] = "Confirmed"
    hm = df.metro & df.is_home
    log(STEP, "metro_homes_absentee_removed_by_str_license",
        int((hm & (df.absentee == True) & df.str_license & ~df.rental_license_match).sum()))  # noqa: E712
    df["license_coverage"] = df.county.isin(covered)

    log(STEP, "metro_homes_absentee", int((hm & (df.absentee == True)).sum()))  # noqa: E712
    log(STEP, "metro_homes_mail_missing", int((hm & df.absentee.isna()).sum()))
    for s in ["Confirmed", "Likely"]:
        log(STEP, f"metro_homes_{s}", int((hm & (df.rental_status == s)).sum()))
    for t, n in df[hm].absentee_type.value_counts().items():
        log(STEP, f"metro_homes_absentee_{t}", int(n))
    # Precision check, Denver only (its license rule covers every rental citywide since 2024):
    # share of absentee homes that hold a long-term license.
    m = hm & (df.county == "Denver") & (df.absentee == True) & ~df.str_license  # noqa: E712
    if m.sum() and "Denver" in covered:
        log(STEP, "license_rate_among_absentee_Denver", round(float(df.loc[m, "rental_license_match"].mean()), 4))

    df.to_parquet(interim_dir() / "parcels_tagged.parquet", index=False)


if __name__ == "__main__":
    main()
