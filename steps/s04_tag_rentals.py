"""Step 04: tag rental status and absentee type.

Confirmed rental: the parcel number matches an active long-term rental license
                  (Denver citywide, City of Boulder).
Likely rental:    owner mailing address differs from the property address (directionals and
                  unit numbers ignored), with no long-term license match and no Denver
                  short-term rental license (Denver STRs must be the host's primary residence).
                  The parcel layer has no owner-occupant field, so these are the only signals.
Absentee type:    out_of_state, colorado_outside_metro, in_metro_elsewhere, by mailing address.
                  Metro ZIPs are derived from the parcel data itself: a ZIP is "metro" when most
                  parcels with that situs ZIP sit in a metro county.
"""
from __future__ import annotations

import pandas as pd

from lib.common import interim_dir, load_config, log, raw_dir
from lib import licenses
from lib.normalize import street_core

STEP = "04_tag_rentals"


def _cmp(addr_norm: str) -> str:
    """Comparison key: street core with single-letter directionals removed.
    Situs addresses carry "N"/"S" that owner mailing addresses often drop."""
    toks = street_core(addr_norm).split(" ")
    return " ".join(t for t in toks if t not in DIRS)


DIRS = {"N", "S", "E", "W", "NE", "NW", "SE", "SW"}


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(interim_dir() / "parcels_linked.parquet")

    u = pd.unique(pd.concat([df.situs_norm, df.mail_norm]).dropna())
    cmap = dict(zip(u, map(_cmp, u)))
    situs_core = df.situs_norm.map(cmap).fillna("")
    mail_core = df.mail_norm.map(cmap).fillna("")
    has_mail = mail_core != ""
    same = (situs_core == mail_core) & ((df.mail_zip5 == df.situs_zip5) | (df.situs_zip5 == ""))
    df["absentee"] = [bool(a) if m else None for a, m in zip(has_mail & ~same, has_mail)]

    zip_county = df[df.situs_zip5 != ""].groupby("situs_zip5").metro.mean()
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
