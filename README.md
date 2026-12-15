# ML CI/CD Demo

Every push to `main` runs the unit tests and the ML pipeline on GitHub
Actions. The (simulated) deploy job runs only if both pass.

| File | Purpose |
|---|---|
| `pipeline.py` | Validate data, train, quality gate, compare to production |
| `tests/` | Unit tests for the pipeline code |
| `.github/workflows/ml.yml` | Tells GitHub Actions what to run on each push |

## Run it locally

```
pip install -r requirements.txt
python -m pytest -v
python pipeline.py
```

## See it fail

Change `MIN_F1` in `pipeline.py` to `0.95`, commit and push. The run turns
red and the deploy job is skipped. Change it back to `0.55` to fix it.
