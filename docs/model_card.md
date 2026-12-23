# Model card

**What it does.** For a student still enrolled on day 14, 28, 56, 84, 112, 140, 168 or 196 of an Open University module, estimates the chance that they will fail or withdraw, and names the facts that raise it most.

**Models.** The dashboard uses the average of two models. (1) Histogram gradient-boosted trees (400 trees of up to 31 leaves), calibrated by isotonic regression on out-of-fold predictions. (2) A one-layer GRU with 64 units that reads 13 facts a week plus 12 fixed ones, trained for 11 passes, averaged over three seeds. The command line ships the calibrated trees alone, as JSON, so it needs no torch.

**Inputs.** The day; module and term; registration date, earlier attempts, credits being studied and highest prior education; clicks so far, in the last 7 and 14 days, by kind of material and before the start; active days and days since last active; click trend and percentile in the module; assessments due, handed in and missing, mean and last score, and lateness. Never gender, disability, age, region or area deprivation.

**Training data.** OULAD terms 2013B, 2013J and 2014B: 135,881 student-days.

**Results on 2014J** (67,909 student-days, 9,361 students). AUC 0.72 on day 14, 0.80 on day 56, 0.93 on day 196, against 0.65, 0.71 and 0.83 for calling the longest-silent students. Calling one in ten, 75% of those called on day 14 went on to fail or withdraw. See [evaluation](evaluation.md) and [fairness](fairness.md).

**Known weaknesses.** Women are ranked less well than men (AUC 0.82 against 0.87). Students with a declared disability are under-forecast. One university and one platform from 2013–14.

**Intended use.** Ordering a tutor team's calls. Not for grading, admissions, or any decision about a student without a person in the loop.
