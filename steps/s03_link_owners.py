"""Step 03: build owner portfolios and link related LLCs.

1. Base owner key
   - Entities (LLC, Inc, LP...): normalized name. Colorado entity names are unique statewide.
   - Individuals and trusts: normalized name + mailing street + mailing ZIP.
2. LLC linking with Secretary of State records
   - Entities sharing a principal office address, or sharing an individual registered agent
     (same agent name and agent ZIP), are joined into one owner group.
   - Commercial registered agent services and high-volume addresses never link
     (config.yaml entity_linking).
3. Flags: Flock-owned, institutional, non-landlord (government, HOA, church...).
Portfolio size counts homes of the included property types across every county in the layer.
"""
from __future__ import annotations

import re

import pandas as pd

from lib.common import ROOT, interim_dir, load_config, log, raw_dir
from lib.normalize import norm_addr, norm_name, street_core, zip5

STEP = "03_link_owners"

# Socrata column names for the SOS business entities dataset (checked by 00_probe).
SOS_COLS = {
    "name": "entityname", "id": "entityid", "status": "entitystatus", "type": "entitytype",
    "p_addr": "principaladdress1", "p_zip": "principalzipcode",
    "a_first": "agentfirstname", "a_last": "agentlastname", "a_org": "agentorganizationname",
    "a_zip": "agentprincipalzipcode",
}


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(interim_dir() / "parcels_clean.parquet")
    incl = set(cfg["property_criteria"]["include_types"])
    df["is_home"] = df.ptype.isin(incl)

    mail_key = df.mail_norm.map(street_core) + "|" + df.mail_zip5
    df["owner_key"] = df.owner_norm.where(df.owner_type == "entity",
                                          df.owner_norm + "|" + mail_key)
    df.loc[df.owner_norm == "", "owner_key"] = None
    log(STEP, "base_owner_keys", int(df.owner_key.nunique()))

    # ---------------- SOS linking
    uf = UF()
    link_reason: dict[str, set] = {}
    sos_path = raw_dir() / "sos_entities.csv.gz"
    entity_names = set(df.loc[df.owner_type == "entity", "owner_norm"].unique())
    if sos_path.exists():
        sos = pd.read_csv(sos_path, dtype=str, usecols=lambda c: c in SOS_COLS.values())
        sos = sos.rename(columns={v: k for k, v in SOS_COLS.items()})
        log(STEP, "sos_entities_loaded", len(sos))
        sos["name_norm"] = sos["name"].map(norm_name)
        sos["p_key"] = sos.p_addr.map(norm_addr).map(street_core) + "|" + sos.p_zip.map(zip5)
        indiv_agent = sos.a_org.isna() | (sos.a_org.fillna("") == "")
        agent_name = (sos.a_first.fillna("") + " " + sos.a_last.fillna("")).str.upper().str.strip()
        sos["a_key"] = (agent_name + "|" + sos.a_zip.map(zip5)).where(indiv_agent & (agent_name != ""))

        # never link on commercial agents or busy addresses (counted over the whole state file)
        comm = re.compile("|".join(cfg["entity_linking"]["commercial_agent_patterns"]))
        a_counts = sos.a_key.value_counts()
        p_counts = sos.p_key.value_counts()
        max_a = cfg["entity_linking"]["max_entities_per_agent"]
        max_p = cfg["entity_linking"]["max_entities_per_principal_address"]
        bad_a = set(a_counts[a_counts > max_a].index) | {k for k in a_counts.index if comm.search(k)}
        bad_p = set(p_counts[p_counts > max_p].index) | {k for k in p_counts.index if k.startswith("|") or k.endswith("|")}
        log(STEP, "agents_excluded_as_commercial_or_busy", len(bad_a))
        log(STEP, "principal_addresses_excluded_as_busy", len(bad_p))

        matched = sos[sos.name_norm.isin(entity_names)].drop_duplicates("name_norm")
        log(STEP, "parcel_entities_matched_to_sos", len(matched),
            f"of {len(entity_names)} entity owner names")
        if cfg["entity_linking"]["link_on_principal_address"]:
            for k, g in matched[~matched.p_key.isin(bad_p)].groupby("p_key"):
                names = list(g.name_norm)
                for n in names[1:]:
                    uf.union(names[0], n)
                if len(names) > 1:
                    for n in names:
                        link_reason.setdefault(n, set()).add("shared principal address")
        if cfg["entity_linking"]["link_on_registered_agent"]:
            ok = matched[matched.a_key.notna() & ~matched.a_key.isin(bad_a)]
            for k, g in ok.groupby("a_key"):
                names = list(g.name_norm)
                for n in names[1:]:
                    uf.union(names[0], n)
                if len(names) > 1:
                    for n in names:
                        link_reason.setdefault(n, set()).add("shared registered agent")
        flock_p = set(matched.loc[matched.name_norm.str.contains("FLOCK"), "p_key"]) - bad_p
        flock_linked = set(matched.loc[matched.p_key.isin(flock_p), "name_norm"])
    else:
        log(STEP, "sos_entities_loaded", 0, "SOS file missing: no LLC linking this run")
        flock_linked = set()

    df["group_key"] = df.owner_key.map(lambda k: uf.find(k) if isinstance(k, str) else None)
    df["link_reason"] = df.owner_norm.map(lambda n: "; ".join(sorted(link_reason.get(n, []))))
    log(STEP, "owner_groups", int(df.group_key.nunique()))
    log(STEP, "entities_joined_by_sos_links", len(link_reason))

    # ---------------- flags
    inst = pd.read_csv(ROOT / cfg["excluded_institutions_file"])
    inst_re = re.compile("|".join(inst["pattern"]))
    flock_re = re.compile("|".join(cfg["flock_owner_patterns"]))
    nonl_re = re.compile("|".join(cfg["non_landlord_patterns"]))
    df["flag_institution"] = df.owner_norm.str.contains(inst_re)
    df["flag_flock"] = df.owner_norm.str.contains(flock_re) | df.owner_norm.isin(flock_linked)
    df["flag_non_landlord"] = df.owner_norm.str.contains(nonl_re)
    grp_flags = df.groupby("group_key")[["flag_institution", "flag_flock", "flag_non_landlord"]].any()
    df = df.drop(columns=["flag_institution", "flag_flock", "flag_non_landlord"]).merge(
        grp_flags, left_on="group_key", right_index=True, how="left")
    for c in ["flag_institution", "flag_flock", "flag_non_landlord"]:
        df[c] = df[c].fillna(False).astype(bool)
        log(STEP, f"{c}_homes_metro", int((df[c] & df.metro & df.is_home).sum()))

    # ---------------- portfolio size (homes of included types, every county in the layer)
    homes = df[df.is_home & df.group_key.notna()]
    size = homes.groupby("group_key").size().rename("homes_owned_statewide")
    metro_size = homes[homes.metro].groupby("group_key").size().rename("homes_owned_metro")
    df = df.merge(size, left_on="group_key", right_index=True, how="left").merge(
        metro_size, left_on="group_key", right_index=True, how="left")
    df[["homes_owned_statewide", "homes_owned_metro"]] = df[
        ["homes_owned_statewide", "homes_owned_metro"]].fillna(0).astype(int)

    # display name of the group: the member name holding the most homes
    top = (homes.groupby(["group_key", "owner_raw", "owner_type"]).size().reset_index(name="n")
           .sort_values(["group_key", "n"], ascending=[True, False]).drop_duplicates("group_key"))
    df = df.merge(top[["group_key", "owner_raw", "owner_type"]].rename(
        columns={"owner_raw": "group_name", "owner_type": "group_type"}), on="group_key", how="left")
    members = homes.groupby("group_key").owner_raw.nunique().rename("group_member_names")
    df = df.merge(members, left_on="group_key", right_index=True, how="left")

    df.to_parquet(interim_dir() / "parcels_linked.parquet", index=False)
    log(STEP, "parcels_linked", len(df))


if __name__ == "__main__":
    main()
