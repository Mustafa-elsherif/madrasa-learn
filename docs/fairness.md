# Fairness

A list of students to call is only useful if it does not quietly favour or ignore some of them. Gender, declared disability, age, region and the deprivation band of the student's area are never model inputs; they are kept to check the model afterwards. All figures are for the shipped model (trees and network averaged) on the 2014J test term, over all eight checkpoint days, with tutors calling one student in ten in each module on each day.

| Group | Failed or withdrew | Mean forecast | AUC | Called | Of those who failed or withdrew, called |
|---|---|---|---|---|---|
| Women | 34% | 36% | 0.817 | 9.3% | 25% |
| Men | 37% | 35% | 0.866 | 10.5% | 27% |
| No declared disability | 35% | 35% | 0.843 | 9.6% | 26% |
| Declared disability | 47% | 42% | 0.859 | 13.7% | 28% |
| Under 35 | 37% | 37% | 0.852 | 11.1% | 28% |
| 35 to 55 | 33% | 31% | 0.831 | 7.7% | 22% |
| Over 55 | 30% | 25% | 0.872 | 6.4% | 18% |
| Most deprived 30% of areas | 42% | 39% | 0.853 | 12.6% | 28% |
| Least deprived 30% | 31% | 32% | 0.843 | 7.8% | 23% |

## What this shows

- **Women are ranked less well** (AUC 0.82 against 0.87), and their risk is slightly over-forecast (36% against 34% actual). Their at-risk share is close to men's, so the gap is in how their activity relates to their outcome, not in how many are at risk. This is the largest disparity and the first thing to investigate.
- **Students with a declared disability are under-forecast** (42% against 47% actual), yet called more often and reached slightly more. A tutor team should not read a middling score for them as reassurance.
- **Older students are called less** and reached less (18% of those at risk over 55, against 28% under 35). There are only 641 rows over 55, so this is uncertain.
- **Deprived areas are called more often**, in line with their higher rate of failing or withdrawing; the share of their at-risk students reached is the highest of any group.

## What to do with it

The list ranks by behaviour, so it reflects whatever makes some groups study differently online. It should guide who gets a call first, never who gets less help. Before relying on it, a school should repeat this table on its own students, and review calls for the groups the table shows are ranked less well.
