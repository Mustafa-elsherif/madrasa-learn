# Evaluation

Everything here is on the October 2014 term (2014J), which no choice was made on. Models were trained on 2013B, 2013J and 2014B. Each of eight checkpoint days, from day 14 to day 196, ranks the students still enrolled on that day. Run `python scripts/evaluate.py` to repeat it (about three minutes on two cores); the CI does, and compares the result within 2%.

## Choosing the model

Before touching the test term, each candidate was trained on 2013 and scored on 2014B. The mean AUC over the eight days was 0.859 for gradient-boosted trees, 0.846 for the recurrent network and 0.862 for their average, so the average was chosen. The network's number of training passes (11) was chosen the same way.

## Ranking

AUC, with 95% intervals from resampling students:

| Day | Trees and network | Trees | Network | Linear | Days since last active |
|---|---|---|---|---|---|
| 14 | **0.724** [0.713–0.733] | 0.711 | 0.724 | 0.673 | 0.645 |
| 56 | **0.804** [0.794–0.813] | 0.796 | 0.803 | 0.785 | 0.712 |
| 112 | **0.867** [0.859–0.875] | 0.857 | 0.868 | 0.855 | 0.754 |
| 196 | **0.931** [0.924–0.937] | 0.923 | 0.930 | 0.919 | 0.832 |

On the test term the network did slightly better than the trees, the reverse of 2014B; averaging them was the safer choice either way. All models beat the common rule of calling the students who have been silent longest, by 0.08 to 0.12 AUC. The linear model is close to the trees after the first two months, but 0.05 behind on day 14, when there is least to go on.

![Ranking quality and reach by day](results.png)

## Calibration

The trees are calibrated by isotonic regression fitted on out-of-fold predictions (each development term predicted by a model trained on the other two). The averaged forecasts are off by 1.1 percentage points on day 14 and 0.9 on day 112 on average (expected calibration error), so a forecast of 60% means about 60%.

## One call in ten

If a tutor team calls the 10% of students with the highest risk in each module on each checkpoint day:

| Day | Of those called, failed or withdrew | Of all who failed or withdrew, called |
|---|---|---|
| 14 | 75% | 18% |
| 56 | 93% | 24% |
| 196 | 99.7% | 35% |

Calling the students silent longest gives 71%, 86% and 97%. The gap is largest early, when the list matters most. Calling one in ten cannot reach most of the students at risk, who are 29–42% of the students still enrolled; the list says who to call first, not that the others are safe.

## How early

Of 1,840 students who withdrew after day 14, 35% were on a call list before they left, a median of 47 days before, and 30% at least two weeks before. The other 65% were never in the top tenth of their module before leaving.

## Demographics

Adding gender, disability, age, region and area deprivation as inputs raises the trees' AUC by at most 0.007 on any day (0.749 against 0.742 on day 28), and by about 0.001 after day 56. They are left out: the gain is within the noise, and a model that ranks students by who they are rather than what they do is harder to defend. See [fairness](fairness.md) for how the shipped model treats each group.

## Limits

- One university, one way of teaching at a distance, and 2013–14. Click patterns on another platform will differ.
- Clicks are counted, not understood: a student who studies from printed material looks inactive.
- The outcome bundles failing and withdrawing, which may need different help.
- A call list is a prompt for a person, not a verdict. No student should be treated differently because of a score alone.
