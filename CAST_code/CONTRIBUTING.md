# Contributing

Thanks for your interest in CAST. This is a research code release, so the
scope is intentionally narrow, but bug reports and reproducibility fixes are
welcome.

## Reporting an issue

Please include:

- the command you ran and the stage (`prepare`, `train`, `infer`),
- the Python, PyTorch and Transformers versions (`pip freeze` output),
- the full traceback,
- whether you are using a local backbone or a Hugging Face model ID.

Before opening an issue, run:

```bash
python scripts/smoke_test.py
python run_cast.py --help
```

## Submitting a change

1. Open an issue first for anything beyond a small fix.
2. Keep the change focused; do not reformat unrelated files.
3. Match the existing style: plain Python, no new runtime dependencies unless
   strictly necessary.
4. Verify that `python -m compileall .` and `python scripts/smoke_test.py` pass.
5. Describe in the pull request what behaviour changed and how you verified it.

## Scope

The repository contains code only. Training data, backbone weights and the
trained regressors referenced in `configs/models.json` are not distributed
here; please do not add them to a pull request.

## Security

Never commit credentials, API keys, private paths or internal hostnames.
Report suspected leaks privately rather than in a public issue.