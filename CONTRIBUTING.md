# Contributing

Thanks for your interest in CAST. This is a research code release, so the
scope is intentionally narrow, but bug reports and reproducibility fixes are
welcome.

## Reporting an issue

Please include:

- the command you ran and the stage (`prepare`, `train`, `infer`),
- the Python, PyTorch and Transformers versions,
- the relevant traceback with credentials and private paths removed,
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

Keep contributions focused on the CAST code, documentation, and small
synthetic fixtures. Leave training data, model weights, trained regressors,
and generated experiment artifacts outside pull requests.

## Security

Keep credentials, private paths, internal hostnames, and unpublished materials
out of commits and issue attachments. See the [security policy](SECURITY.md)
for private reporting.
