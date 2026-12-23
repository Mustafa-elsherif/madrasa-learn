# Contributing

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # for the network
pip install -e ".[dev]"
madrasa fetch
pytest
ruff check . && ruff format --check .
python tests/browser_smoke.py      # needs Playwright and Chrome
```

Choose between changes on 2014B with models trained on 2013, as `scripts/evaluate.py` does. The 2014J term is for the final report; the CI repeats the evaluation and fails if a number moves by more than 2%.

A change to the features must keep the guarantee tested in `tests/test_features.py`: nothing known after the checkpoint day may reach a row for that day. A change to the model must be re-run through the fairness audit, and its table updated in `docs/fairness.md`.
