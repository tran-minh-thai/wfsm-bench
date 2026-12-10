# Two rules for choosing the discount rho, and the subset race

Written before the runs below were made. It fixes what is compared and how a result is read.

## What is decided

The discount rho of the discounted weighting is chosen on a calibration group of graphs: the stable
set is the values of the grid (13 values) for which the optimum stays interior on the same pattern at
size bounds 4 and 5 (support 2). The paper takes the largest stable value. This compares two rules and
two group sizes:

| | rule | calibration group |
|---|---|---|
| A | largest stable value (the paper's rule) | 100 graphs (`cal`) |
| B | smallest stable value | 100 graphs (`cal`) |
| A200 | largest stable value | 200 graphs (`cal200`) |
| B200 | smallest stable value | 200 graphs (`cal200`) |

A chosen rho **holds** on a test group when it is in that group's stable set.

## Why two groups of fresh tests

Rules A and B on `cal` can be read off the groups rs1 to rs3, but those groups were seen before the
rules were stated, so that reading is **not an independent test**. The independent test is on three
groups drawn afterwards (rs4 to rs6, 200 graphs each, none sharing a graph with `cal` or `cal200`),
which exist only for QM9_bond and alchemy_full_bond; BZR_bond (405 graphs), COX2_bond (467) and
DHFR_bond (756) are too small to leave a fresh pool, so they get the already-seen reading and are
reported as such. `cal200` is checked on the fresh groups only.

## Reading

- A rule is preferred only if it holds on at least as many fresh groups as the other on both
  collections and on strictly more on one. Equal counts are reported as equal.
- Nothing is chosen from the stable sets after seeing them: the two rules and the group sizes are
  the four above.
- Whatever the outcome, it is reported with the number of fresh groups behind it (at most 3 per
  collection and rule).

## Subset race

The racing selector is run on rs1 to rs3 of each collection, with the design in the header of
`scripts/run_subset_race.py`: sum and discounted weighting (rho of rule A on `cal`), max size 5,
support 2, budgets 60 and 240, 40 seeds, eight methods, the optimum of the subset by exhaustive
enumeration. The study's own first-200 cells are the reference.
