"""Run the whole pipeline in order with one command.

    python run.py                 # steps 00 to 09
    python run.py --from 03       # resume from a step
    python run.py --only 06       # one step (01b is the county fill step)
    RUN_DATE=2026-12-04 python run.py   # rerun on an earlier raw pull
"""
from __future__ import annotations

import argparse
import importlib
import time

from lib.common import log, run_date

STEPS = ["00_probe", "01_fetch", "01b_county_fill", "02_clean", "03_link_owners", "04_tag_rentals",
         "05_score", "06_funnel_statewide", "07_export", "08_basemap", "09_parcels"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="00")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    todo = [s for s in STEPS if (s.split("_")[0] == a.only if a.only else s.split("_")[0] >= a.start)]
    log("run", "start", todo, f"RUN_DATE={run_date()}")
    for s in todo:
        t = time.time()
        importlib.import_module(f"steps.s{s}").main()
        log("run", f"done_{s}", round(time.time() - t, 1), "seconds")


if __name__ == "__main__":
    main()
