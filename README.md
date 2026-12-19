# Recursive benchmark editing

Reproduction package for **Can a Benchmark Improve Its Own Rankings? A Controlled Study of Recursive Test Selection**. This is a closed-pool study of benchmark-side recursive self-improvement (RSI). Classifiers are fixed during editing. At each step a class-preserving swap reduces response mismatch on builder models. Three unseen classifier families and a separate audit set measure transfer.

## Run

Tested with Python 3.14.9 and NumPy 2.5.4 on Windows. From this directory, in a fresh Python environment, run

```sh
python -m pip install -r requirements.txt
python check.py
python run.py
python summarize.py
python diagnostics.py
python check.py
```

The first check works offline with the included matrices. The full run downloads the two UCI archives into an ignored cache, verifies SHA-256 for all four data files, fits the models and overwrites the distributed results. Use a fresh clone to preserve a comparison copy. Numerical libraries may resolve nearly tied distances differently. For a quick smoke test use `python run.py --seeds 1 --out smoke`. Aggregation assumes all 12 seeds. No model credentials or GPUs are needed.

## Results

| Dataset | Random agreement | Edited agreement | Paired gain, 95% interval | Raw MAE, random → edited |
|---|---:|---:|---:|---:|
| Optdigits | 82.19% | 87.59% | +5.39 [2.47, 8.70] pp | 3.26 → 11.68 pp |
| Pendigits | 85.50% | 88.99% | +3.49 [1.27, 5.79] pp | 3.79 → 11.26 pp |

These are 50-item results. The edit advantage over greedy construction is inconclusive. Intervals resample 12 seeds after averaging all 20 family splits. They do not cover population or dataset uncertainty. See [the protocol](PROTOCOL.md), [all means](results/summary.csv), [paired comparisons](results/paired.csv) and [exploratory diagnostics](results/diagnostic_means.csv).

## Files and units

- `run.py` implements all models, controls, scoring and integrity checks. Families 0–5 are centroid, 1-NN, linear ridge, Gaussian kernel ridge, random ReLU ridge and regularized LDA. Within each family the columns correspond to 5, 10, 20, 40 and 80 training examples per digit.
- `results/*.npz` holds a Boolean 10 × 60 × 30 pool response tensor, zero-based official test row indices and 30 disjoint-audit macro accuracies per task and seed. No source images or raw records are included.
- `results/scores.csv` has 24,480 rows. Builders is a three-character family code (preserve leading zeros). Each budget has the initial balanced sample, ten edits and six final controls. Round 10 denotes the terminal comparison for static controls. Agreement, ties, MAE and agreement on pairs at least two points apart (wide) are fractions. Loss is mean squared builder discrepancy to the variant's own target, with the mixed target used for static controls.
- `summarize.py` converts fractions to percentages and scales loss by 10,000. The paired table subtracts other methods from the final edit. Positive splits count family partitions with positive seed-mean differences.
- `diagnostics.py` measures pair transitions, within- and cross-family orderings, and a shared additive calibration offset after the primary analysis. Introduced win/loss columns denote ties introduced from a previously correct/reversed pair. The offset is unbounded, with no clipping.
- `check.py` independently scores every 50-item editing checkpoint using explicit pair comparisons.

## Data attribution

UCI Machine Learning Repository, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak (1998), and [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K), E. Alpaydin and F. Alimoglu (1996). See UCI for [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms. Input features are scaled by their nominal maxima and converted to classifier response indicators.

Research workflow assisted by [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep). No ARIS installation is needed to reproduce the measurements.
