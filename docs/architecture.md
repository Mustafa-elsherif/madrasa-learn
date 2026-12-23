# Architecture

```
28 pinned Parquet files ──► data.py ──► locked in-memory DuckDB
 (SHA-256, row counts)                        │
                         ┌────────────────────┴─────────────────────┐
                         ▼                                          ▼
                   features.py                                sequences.py
            one row per student per                       29 weeks per enrolment,
            checkpoint day (30 facts)                     13 facts a week
                         │                                          │
              model.py: trees, linear,                      deep.py: GRU reader
              isotonic calibration                          (optional torch)
                         └──────────────┬───────────────────────────┘
                                        ▼
                        scripts/evaluate.py: choose on 2014B,
                        test on 2014J, fairness, capacity, lead time
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
      trees.py → model.json     reasons.py (plain words)   scripts/export.py → docs/
      cli.py: list, risk                                   the glass dashboard
```

| Module | Job |
|---|---|
| `data.py` | Downloads the 28 pinned files, refuses any whose hash differs, loads them into DuckDB and then turns off all access to files |
| `features.py` | One SQL query: for each checkpoint day, every student still enrolled, with only the clicks and work known by that day |
| `sequences.py` | The same facts week by week; week 2 ends on day 14, so the network's checkpoints line up with the table's |
| `model.py` | Gradient-boosted trees and logistic regression, each calibrated on out-of-fold predictions by term |
| `deep.py` | A GRU that reads one week at a time and forecasts after every week |
| `metrics.py` | AUC with intervals, calibration error, and what a tutor team calling one in ten would reach |
| `reasons.py` | Moves each fact to the module's typical value and names the ones that lower the risk most |
| `trees.py` | The calibrated trees as JSON, including category splits and scikit-learn's reordered columns |
| `cli.py` | `fetch`, `check`, `list`, `risk` |

## Choices

- **Checkpoints, not a stream.** Eight fixed days make every model comparable and match how tutors work: a weekly or fortnightly review.
- **Only students still enrolled.** Someone who has already unregistered cannot be helped by a call, and including them would make every model look better.
- **Split by term.** Training on earlier terms and testing on a later one is how the model would be used.
- **Two kinds of model, averaged.** The trees use cohort-relative facts such as a student's click percentile in the module; the network sees the shape of each week. Averaged they were best on the validation term.
- **No demographics as inputs.** They add almost nothing and are used only to audit.
- **JSON, not pickles.** The shipped trees hold only numbers and are checked before use.
