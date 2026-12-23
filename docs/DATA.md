# Data

## Source

The Open University Learning Analytics Dataset (OULAD): Kuzilek, J., Hlosta, M. and Zdrahal, Z. (2017), *Open University Learning Analytics dataset*, Scientific Data 4, 170171. CC BY 4.0. It describes 32,593 enrolments on 22 presentations of seven modules in 2013 and 2014: who the students were, when they registered and left, every assessment they handed in, and their daily clicks on the course website (10,655,280 rows).

The files are taken as Parquet from the `data-edu/oulad` mirror on GitHub at commit `6dbdeded51af7fc8fb3d6ea765553c7cd3c9ada4`. All 28 files are listed with their SHA-256 hashes in [`src/madrasa/files.sha256`](../src/madrasa/files.sha256), and `madrasa check` confirms that every table has exactly the row count the paper publishes:

| Table | Rows |
|---|---|
| courses | 22 |
| assessments | 206 |
| vle (course pages) | 6,364 |
| studentInfo | 32,593 |
| studentRegistration | 32,593 |
| studentAssessment | 173,912 |
| studentVle (daily clicks) | 10,655,280 |

## Outcomes

| Final result | Enrolments |
|---|---|
| Pass | 12,361 |
| Distinction | 3,024 |
| Fail | 7,052 |
| Withdrawn | 10,156 |

"At risk" means Fail or Withdrawn. 3,097 students unregistered on or before the first day; they are never in the tables, because there is no one left to call.

## Things to know

- 45 registrations have no date and 1,111 students have no deprivation band. Both are kept, as missing.
- 3,365 enrolments have no clicks at all. They are the clearest cases, and the top of most contact lists.
- 173 submissions have no score; 1,909 are "banked" from an earlier attempt.
- Module CCC exists only in 2014. It is in the training data through 2014B.
- The data is anonymised and generalised for k-anonymity by the Open University. Student numbers are the dataset's own identifiers, not real ones.

## Splits

| | Presentations | Rows (students × checkpoint days) |
|---|---|---|
| Development | 2013B, 2013J, 2014B | 135,881 |
| Test | 2014J | 67,909, from 9,361 students still enrolled on day 14 |

Training on earlier terms and testing on a later one is how the model would be used: trained on past students, applied to the next intake.
