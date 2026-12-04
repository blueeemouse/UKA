# Re-scoring saved results

The December 2026 re-scoring scripts reproduce the lexical scoring protocol from
saved predictions and answer simplifications. They do not regenerate answers.
Set `UKA_RESULTS_ROOT` once to the directory containing the artifact registries,
predictions and reports, or pass `--results-root` where supported:

```bash
export UKA_RESULTS_ROOT=/path/to/results
python scripts/rescore_msrs_story_all_gold.py --dry-run
python scripts/rescore_tcr_rsr_ssr.py --dry-run
```

Without the environment variable, scripts default to the repository's `results/`
directory. The original artifact registries and prediction files are required;
these are not bundled with the code. Output and overwrite behavior differs by
script: inspect `--help` before running without `--dry-run` or with `--write`.
Scripts named `apply_*`, `finalize_*`, and `fix_*` update manuscript or registry
files and should be run only on a copy of the relevant artifacts.

MSRS-Story re-scoring evaluates each prediction against all available gold
answers and takes the maximum independently for each metric. The LoCoMo and
MAB-LME scripts use the saved simplified answers and the repository's normalized
exact match and count-based token F1. See the method notes for coverage and
provenance of reported values.
