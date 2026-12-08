"""Step 05: hold length, equity proxy, eligibility and the Flock Fit Score.

Equity proxy = current assessor value / last sale price. It is NOT a loan balance.
Sales under candidate.min_valid_sale_price are deed transfers, so the proxy is left empty
and flagged "no usable sale price". The LTV column is left empty for v2 mortgage data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib.common import as_of_date, interim_dir, load_config, log

STEP = "05_score"


def band(value, bands):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    for threshold, pts in bands:
        if value >= threshold:
            return pts
    return 0


def main() -> None:
    cfg = load_config()
    c = cfg["candidate"]
    w = cfg["fit_score"]
    df = pd.read_parquet(interim_dir() / "parcels_tagged.parquet")
    asof = pd.Timestamp(as_of_date(cfg))

    df["years_held"] = ((asof - df.sale_date).dt.days / 365.25).round(1)
    valid_sale = df.sale_price >= c["min_valid_sale_price"]
    df["equity_proxy"] = (df.actual_value / df.sale_price).where(valid_sale).round(2)
    df["equity_proxy_note"] = np.where(valid_sale, "", "No usable sale price")
    df["appreciation_dollars"] = (df.actual_value - df.sale_price).where(valid_sale)
    df["ltv"] = np.nan  # v2: real mortgage data
    df["high_value_flag"] = df.actual_value > cfg["property_criteria"]["high_value_flag_over"]

    # funnel stage flags (each one includes the previous)
    df["f1_residential"] = df.metro & df.ptype.isin(cfg["property_criteria"]["residential_types"])
    df["f2_flock_type"] = df.metro & df.is_home
    df["f3_rental"] = df.f2_flock_type & df.rental_status.notna()
    df["f4_absentee"] = df.f3_rental & (df.absentee == True)  # noqa: E712
    df["f4b_one_plus"] = (df.f4_absentee
                          & df.homes_owned_statewide.between(1, c["max_homes"])
                          & ~df.flag_institution & ~df.flag_flock & ~df.flag_non_landlord)
    df["f5_portfolio"] = (df.f4_absentee
                          & df.homes_owned_statewide.between(c["min_homes"], c["max_homes"])
                          & ~df.flag_institution & ~df.flag_flock & ~df.flag_non_landlord)
    df["f6_long_hold"] = df.f5_portfolio & (df.years_held >= c["long_hold_years"])

    # Fit Score, only for headline (f5) homes
    s_rent = df.rental_status.map(w["rental_status"]).fillna(0)
    s_abs = df.absentee_type.map(w["absentee"]).fillna(0)
    s_hold = df.years_held.map(lambda v: band(v, w["hold_years"]))
    s_port = df.homes_owned_statewide.map(lambda v: band(v, w["portfolio_size"]))
    s_eq = df.equity_proxy.map(lambda v: band(v, w["equity_proxy"]))
    # Estate signal: the owner is a trust, or an estate/heirs by name. Public records carry no owner
    # ages, so this stands in for the estate-planning moment (step-up in basis, succession).
    es = w.get("estate_signal", {})
    is_estate = (df.group_type != "entity") & df.group_name.fillna("").str.upper().str.strip().str.contains(
        w.get("estate_name_pattern", r"$^"), regex=True)
    df["estate_signal"] = np.select([is_estate, df.group_type == "trust"], ["estate", "trust"], "")
    s_est = df.estate_signal.map(lambda k: es.get(k, 0) if k else 0)
    for name, s in [("rental", s_rent), ("absentee", s_abs), ("hold", s_hold),
                    ("portfolio", s_port), ("equity", s_eq), ("estate", s_est)]:
        df[f"score_{name}"] = s.where(df.f5_portfolio).astype("Int64")
    df["fit_score"] = (s_rent + s_abs + s_hold + s_port + s_eq + s_est).where(df.f5_portfolio).astype("Int64")
    df["f7_top_tier"] = df.f6_long_hold & (df.fit_score >= w["top_tier_min"]).fillna(False)
    df["f8_call_first"] = df.f7_top_tier & (df.fit_score >= w["call_first_min"]).fillna(False)

    # owner-level score = best home score (used for owner ranking)
    owner_score = df[df.f5_portfolio].groupby("group_key").fit_score.max().rename("owner_fit_score")
    df = df.merge(owner_score, left_on="group_key", right_index=True, how="left")

    sc = df.loc[df.f5_portfolio, "fit_score"].astype(float)
    if len(sc):
        log(STEP, "score_distribution", {
            "n": int(len(sc)), "min": float(sc.min()), "p25": float(sc.quantile(.25)),
            "median": float(sc.median()), "p75": float(sc.quantile(.75)),
            "p90": float(sc.quantile(.9)), "max": float(sc.max()),
            "at_or_above_cutoff": int((sc >= w["top_tier_min"]).sum())})
        hist = sc.value_counts(bins=range(0, 105, 5), sort=False)
        log(STEP, "score_histogram", {str(k): int(v) for k, v in hist.items()})
    for k in ("trust", "estate"):
        m = df.f5_portfolio & (df.estate_signal == k)
        log(STEP, f"headline_{k}_signal", {"homes": int(m.sum()), "owners": int(df.loc[m, "group_key"].nunique())})
    log(STEP, "headline_homes_no_usable_sale_price",
        int((df.f5_portfolio & (df.equity_proxy_note != "")).sum()))
    log(STEP, "headline_homes_missing_sale_date", int((df.f5_portfolio & df.sale_date.isna()).sum()))

    df.to_parquet(interim_dir() / "parcels_scored.parquet", index=False)


if __name__ == "__main__":
    main()
