# Madrasa · مدرسة

Tells a tutor team which students to call first, week by week, and why, before they fail or drop out. Checked on a term it never saw, against the rule schools often use, and audited for fairness.

[![ci](https://github.com/Mustafa-elsherif/madrasa-learn/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-elsherif/madrasa-learn/actions/workflows/ci.yml)
[![security](https://github.com/Mustafa-elsherif/madrasa-learn/actions/workflows/security.yml/badge.svg)](https://github.com/Mustafa-elsherif/madrasa-learn/actions/workflows/security.yml)
[![licence](https://img.shields.io/badge/licence-MIT-f8d47a)](LICENSE)

Built on the Open University Learning Analytics Dataset: 32,593 enrolments, 173,912 assessments and 10.6 million days of clicks. Gradient-boosted trees and a recurrent network that reads the course one week at a time are trained on three terms and tested on the fourth.

[**Open the dashboard**](https://mustafa-elsherif.github.io/madrasa-learn/) · [Evaluation](docs/evaluation.md) · [Model card](docs/model_card.md)

![The dashboard over the Open University campus: module BBB on day 56, the students to call first with the reasons, the spread of risk and the fairness audit](docs/images/dashboard.webp)

*Madrasa* (مدرسة) is Arabic for a school. The dashboard is glass over the university the data comes from: Walton Hall on the Open University's campus in Milton Keynes, sharp in the header and a blur of brick, hedge and sky behind every panel. Headings and figures are set in Crimson Pro, a book face, with Source Sans 3 for the text.

<p align="center"><img src="docs/images/phone.webp" width="300" alt="The dashboard on a phone"></p>

## Results

On the October 2014 term, which no choice was made on:

![Better than calling whoever has been silent longest. AUC on a term it never saw.](docs/diagrams/results.webp)

| | Day 14 | Day 56 | Day 196 |
|---|---|---|---|
| AUC, trees and network | **0.724** | **0.804** | **0.931** |
| AUC, students silent longest | 0.645 | 0.712 | 0.832 |
| Calling one in ten: share who went on to fail or withdraw | 75% | 93% | 99.7% |

- Of students who withdrew after day 14, 35% were on a call list first, a median of 47 days before they left.
- Forecasts are calibrated: a 60% forecast means about 60%.
- Gender, disability, age, region and area deprivation are never inputs. Adding them would raise AUC by at most 0.007.
- The audit shows the model ranks women less well than men (AUC 0.82 against 0.87). [Fairness](docs/fairness.md) explains it and what a school should do about it.

![Ranking quality and reach by day](docs/results.png)

## Run it

```bash
git clone https://github.com/Mustafa-elsherif/madrasa-learn && cd madrasa-learn
pip install .
madrasa fetch                              # 28 pinned files, checked by SHA-256
madrasa check                              # row counts against the dataset's paper
madrasa list BBB 2014J --day 56 --top 10   # who to call first, and why
madrasa risk BBB 2014J 651778 --day 56     # one student's risk, rank and reasons
python -m http.server --directory docs 8000
```

To repeat the evaluation, including the recurrent network:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python scripts/evaluate.py   # about three minutes on two cores
python scripts/export.py
pytest
```

## How it works

![How it works. Four terms: 32,593 enrolments. Three to learn from, one to be tested on. What was known: Facts about each student as of the checkpoint day. Two readers: Boosted trees, and a network that reads week by week. Reasons: In words that a tutor would use. Call list: As many as the team can call.](docs/diagrams/how-it-works.webp)

| Step | File |
|---|---|
| Pinned files in a locked in-memory database | [`data.py`](src/madrasa/data.py) |
| What was known about each student on each checkpoint day | [`features.py`](src/madrasa/features.py) |
| The course week by week | [`sequences.py`](src/madrasa/sequences.py) |
| Calibrated trees and a linear baseline | [`model.py`](src/madrasa/model.py) |
| A GRU that reads one week at a time | [`deep.py`](src/madrasa/deep.py) |
| Reasons in plain words | [`reasons.py`](src/madrasa/reasons.py) |
| What a tutor team calling one in ten would reach | [`metrics.py`](src/madrasa/metrics.py) |

See [data](docs/DATA.md), [evaluation](docs/evaluation.md), [fairness](docs/fairness.md), [architecture](docs/architecture.md), the [model card](docs/model_card.md) and [security](SECURITY.md).

## بالعربية

مدرسة يرتب الطلاب حسب احتمال رسوبهم أو انسحابهم، أسبوعا بأسبوع، ليعرف فريق المرشدين بمن يتصل أولا ولماذا. تدرب النموذج على ثلاثة فصول دراسية من بيانات الجامعة المفتوحة البريطانية واختُبر على فصل رابع لم يره. في اليوم السادس والخمسين من المقرر، 93% ممن اختارهم للاتصال انتهى بهم الأمر إلى الرسوب أو الانسحاب. لا يستخدم النموذج الجنس أو الإعاقة أو العمر أو المنطقة، ونتائج فحص العدالة منشورة بصراحة، ومنها أنه يرتب الطالبات بدقة أقل من الطلاب.

## Credits

Data: Kuzilek, Hlosta and Zdrahal, Open University Learning Analytics Dataset, Scientific Data (2017), CC BY 4.0, via the data-edu/oulad mirror. Photograph: Walton Hall, Open University, by mattbuck, CC BY-SA 3.0. Typefaces: Crimson Pro and Source Sans 3, SIL Open Font License. See [CREDITS.md](CREDITS.md). Code: MIT, Mustafa ElSherif.
