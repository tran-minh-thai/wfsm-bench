r"""Does a discount rho chosen on one group of graphs hold on other groups?

The discount rho of the discounted weighting is calibrated on a collection's first 200 graphs
(scripts/run_degeneracy.py --calibrate-rho). This repeats the calibration on random graph subsets
(scripts/make_random_subsets.py): rho is chosen on the calibration group (100 graphs) and then
checked on three test subsets (200 graphs each, none sharing a graph with the calibration group).

    python scripts/run_rho_transfer.py run --collection BZR_bond --group cal    # one calibration sweep
    python scripts/run_rho_transfer.py summarize                                 # all of them
    python scripts/run_rho_transfer.py rules                                     # two rules for choosing rho

``run`` calls run_degeneracy.py's calibration with its output redirected to
results-invariant/revision-2026-12-09/rho-transfer/ (nothing is written to results/, whose
degeneracy_rho*.csv files are the study's own calibration). ``summarize`` writes rho_transfer.csv:
per collection, the largest stable rho on the calibration group, the stable values on each test
group, and whether the calibration group's rho is stable on that group. Counts only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "results-invariant" / "revision-2026-12-09" / "rho-transfer"
COLLECTIONS = ["BZR_bond", "COX2_bond", "DHFR_bond", "QM9_bond", "alchemy_full_bond"]
LIMITS = {"cal": 100, "rs1": 200, "rs2": 200, "rs3": 200,
          "cal200": 200, "rs4": 200, "rs5": 200, "rs6": 200}   # the last four: QM9_bond, alchemy_full_bond only
STUDY = ROOT / "results"


def study_rho(collection: str) -> str:
    """The largest stable rho of the study's own calibration (results/degeneracy_rho*.csv, whatever
    the file is called), or "none stable" when the collection was swept and none was stable."""
    swept, stable = False, []
    for path in sorted(STUDY.glob("degeneracy_rho*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                if r["dataset"] == collection:
                    swept = True
                    if r["stable"] == "1":
                        stable.append(float(r["rho"]))
    if not swept:
        return "never swept"
    return f"{max(stable):g}" if stable else "none stable"


def stable_rhos(path: Path) -> list[float]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return sorted(float(r["rho"]) for r in csv.DictReader(handle) if r["stable"] == "1")


def swept_rhos(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def run(collection: str, group: str) -> int:
    import run_degeneracy as D
    OUT.mkdir(parents=True, exist_ok=True)
    D.RESULTS = OUT
    stem = f"{collection}_{group}"
    return D.main(["--dataset", stem, "--limit", str(LIMITS[group]), "--sizes", "4,5",
                   "--supports", "2", "--calibrate-rho", "--suffix", f"_{stem}"])


def summarize() -> int:
    rows = []
    for collection in COLLECTIONS:
        cal = stable_rhos(OUT / f"degeneracy_rho_{collection}_cal.csv")
        chosen = max(cal) if cal else None
        row = {"collection": collection,
               "study_rho_first200": study_rho(collection),
               "calibration_rho": chosen if chosen is not None else "",
               "calibration_stable_values": "|".join(f"{v:g}" for v in cal)}
        holds = 0
        tested = 0
        common = set(cal)
        for group in ("rs1", "rs2", "rs3"):
            path = OUT / f"degeneracy_rho_{collection}_{group}.csv"
            values = stable_rhos(path)
            common &= set(values)
            row[f"{group}_stable_values"] = "|".join(f"{v:g}" for v in values)
            row[f"{group}_swept"] = swept_rhos(path)
            ok = (chosen in values) if (chosen is not None and swept_rhos(path)) else ""
            row[f"{group}_calibration_rho_stable"] = int(ok) if ok != "" else ""
            if ok != "":
                tested += 1
                holds += int(ok)
        row["groups_tested"], row["groups_holding"] = tested, holds
        row["stable_on_every_group"] = "|".join(f"{v:g}" for v in sorted(common)) if tested == 3 else ""
        rows.append(row)
    if not any(r["calibration_rho"] != "" or r["groups_tested"] for r in rows):
        raise SystemExit("[refused] no calibration artefacts under " + str(OUT))
    path = OUT.parent / "rho_transfer.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
    print(f"[done] {path.relative_to(ROOT).as_posix()}")
    return 0


FRESH = ("rs4", "rs5", "rs6")      # drawn after the two rules were fixed (docs/RHO_RULES.md)


def rules() -> int:
    """Two rules for choosing rho from a calibration group's stable set -- the largest value (the
    paper's rule) and the smallest -- on two calibration groups (100 and 200 graphs), each checked on
    test groups. cal200 is checked on the fresh groups only (rs1-rs3 may share a graph with it)."""
    rows = []
    for collection in COLLECTIONS:
        for calibration, tests in (("cal", ("rs1", "rs2", "rs3", *FRESH)), ("cal200", FRESH)):
            stable = stable_rhos(OUT / f"degeneracy_rho_{collection}_{calibration}.csv")
            if not stable:
                continue
            for rule, chosen in (("largest", max(stable)), ("smallest", min(stable))):
                for group in tests:
                    path = OUT / f"degeneracy_rho_{collection}_{group}.csv"
                    if not swept_rhos(path):
                        continue
                    values = stable_rhos(path)
                    rows.append({"collection": collection, "calibration_group": calibration,
                                 "rule": rule, "chosen_rho": f"{chosen:g}", "test_group": group,
                                 "fresh": int(group in FRESH), "test_stable_values": "|".join(f"{v:g}" for v in values),
                                 "holds": int(chosen in values)})
    if not rows:
        raise SystemExit("[refused] no calibration artefacts under " + str(OUT))
    path = OUT.parent / "rho_rules.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    keys = sorted({(r["collection"], r["calibration_group"], r["rule"]) for r in rows})
    for k in keys:
        mine = [r for r in rows if (r["collection"], r["calibration_group"], r["rule"]) == k]
        fresh = [r for r in mine if r["fresh"]]
        print(f"{k[0]:18s} {k[1]:7s} {k[2]:9s} rho {mine[0]['chosen_rho']:>4s}: holds on "
              f"{sum(r['holds'] for r in mine)}/{len(mine)} test groups, "
              f"{sum(r['holds'] for r in fresh)}/{len(fresh)} of them fresh")
    print(f"[done] {path.relative_to(ROOT).as_posix()}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("--collection", required=True, choices=COLLECTIONS)
    one.add_argument("--group", required=True, choices=sorted(LIMITS))
    sub.add_parser("summarize")
    sub.add_parser("rules")
    args = ap.parse_args(argv)
    if args.command == "run":
        return run(args.collection, args.group)
    if args.command == "rules":
        return rules()
    return summarize()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
