<sub>[← Back to the README](../README.md)</sub>

# Provenance

A 2023–24 team project for CSU33014 Concurrent Systems I at Trinity College Dublin, by **Faith Olopade, Darius Pop and Leah Weldon**.

## Sources

- **`src/conv-harness.c`:** the test harness and the scalar reference are by **Dr David Gregg** (March 2022, up to version 1.7). `student_conv()` is our team's implementation. Our email addresses and student numbers have been removed from the file's header.
- **`docs/original-group-report-public.pdf`:** our report, with only the contact details and student numbers on the title page removed.
- **`results/historical-benchmarks.csv`:** the 13 timings from the report and its runtime screenshot. The speed-ups are calculated from the recorded times and rounded to two decimal places.

## Added in 2026

- `Makefile`, `scripts/smoke-test.sh`, `scripts/benchmark.sh` and `scripts/plot_results.py`
- `results/benchmark-2-core.csv`: new measurements on a 2-core Intel Xeon (median of three runs)
- The charts in `docs/figures/`, the GitHub Actions workflow and this documentation
