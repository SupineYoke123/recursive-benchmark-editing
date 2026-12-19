# Recursive benchmark editing

Experiments on benchmark-side recursive self-improvement (RSI). The editor exchanges items within each digit class or subject using the response patterns of a fixed builder panel. Separate model groups and disjoint audit questions measure transfer.

## MMLU-Pro replay

We align **16 actual five-shot model runs, 8,615 questions, 14 subjects and 137,840 response entries** from the [official MMLU-Pro archives](https://github.com/TIGER-AI-Lab/MMLU-Pro/tree/f418b116db00b065c2aea046518d8fcf74d39872/eval_results). The data are historical. No inference API, LLM subscription or local weights are required. These are scores on a filtered intersection using subject-macro accuracy. The original leaderboard uses its own evaluation conventions.

| Questions | Random agreement | Mixed editing | Difference in percentage points (paired 95% interval) |
|---:|---:|---:|---:|
| 28 | 90.93% | 90.24% | −0.69 [−1.98, 0.71] |
| 70 | 93.78% | 93.58% | −0.20 [−0.74, 0.28] |
| 140 | 94.50% | 94.65% | +0.15 [−0.16, 0.44] |

At 70 questions the editor improves on greedy construction by 1.67 points [0.78, 2.64]. No clear advantage over random sampling is established. The intervals use twelve random item partitions, conditional on the model panel. See the [extension protocol](LLM_PROTOCOL.md), [model coverage](llm_results/sources.csv), [summary](llm_results/summary.csv), [paired comparisons](llm_results/paired.csv) and [gap analysis](llm_results/gap.csv).

### Reproduce from the included matrix

Use Python 3.14.9 and NumPy 2.5.4. Run from the repository root in a fresh environment. The commands overwrite the generated CSVs, so use a separate checkout to compare outputs. After NumPy is installed the following experiments work offline.

```sh
python -m pip install -r requirements.txt
python run_llm.py --workers 4
python summarize_llm.py
python transfer.py
```

To rebuild the matrix first, run `python prepare_llm.py` with network access. The script checks each download against the upstream Git blob ID in [mmlu_sources.json](mmlu_sources.json). It discards malformed entries and repeated stems within each file, verifies key indices, intersects the subject, trimmed stem, ordered options and answer key, and sorts the remaining tuples. The [derived response matrix](llm_results/responses.npz) encodes 1 for correct, 0 for incorrect and −1 for missing or invalid letters. It contains no question text, options, gold letters, prompts or generated explanations. Archived outputs are cached locally in the ignored data directory. Use `python prepare_llm.py --offline` to verify a populated cache.

In [scores.csv](llm_results/scores.csv) rates are fractions, loss is builder mean squared discrepancy, and each four-character builders code uses zero-based group indices in source-file order. Retain leading zeros. The 71,400 rows span 12 seeds, all 70 partitions, three main budgets and two 70-item sensitivity settings. Main uses 60 candidates per subject. Small and valid use 20. Valid requires all models to have a valid prediction and therefore conditions on the evaluation panel. Unparseable predictions otherwise count as wrong. Static controls are labeled round 10 for the final comparison. Summary rates are percentages and contrasts are percentage points.

The transfer script also uses the bundled digit responses. It replays the same edit routine, independently recomputes pair credit at 14,520 primary checkpoints across all three tasks, and produces pooled gap, standardized and exchange diagnostics. Repeated pair occurrences are dependent. These checks are exploratory.

**Source** — Yubo Wang et al., [MMLU-Pro, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ad236edc564f3e3156e1b2feafb99a24-Abstract-Datasets_and_Benchmarks_Track.html). See the [original repository and license](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/f418b116db00b065c2aea046518d8fcf74d39872/LICENSE). The filtering and ranking analyses are our own.

## Handwriting experiments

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

### Handwriting results

| Dataset | Random agreement | Edited agreement | Paired gain, 95% interval | Raw MAE, random → edited |
|---|---:|---:|---:|---:|
| Optdigits | 82.19% | 87.59% | +5.39 [2.47, 8.70] pp | 3.26 → 11.68 pp |
| Pendigits | 85.50% | 88.99% | +3.49 [1.27, 5.79] pp | 3.79 → 11.26 pp |

These are 50-item results. The edit advantage over greedy construction is inconclusive. Intervals resample 12 seeds after averaging all 20 family splits. They do not cover population or dataset uncertainty. See [the protocol](PROTOCOL.md), [all means](results/summary.csv), [paired comparisons](results/paired.csv) and [exploratory diagnostics](results/diagnostic_means.csv).

### Handwriting files and units

- `run.py` implements all models, controls, scoring and integrity checks. Families 0–5 are centroid, 1-NN, linear ridge, Gaussian kernel ridge, random ReLU ridge and regularized LDA. Within each family the columns correspond to 5, 10, 20, 40 and 80 training examples per digit.
- `results/*.npz` holds a Boolean 10 × 60 × 30 pool response tensor, zero-based official test row indices and 30 disjoint-audit macro accuracies per task and seed. No source images or raw records are included.
- `results/scores.csv` has 24,480 rows. Builders is a three-character family code (preserve leading zeros). Each budget has the initial balanced sample, ten edits and six final controls. Round 10 denotes the terminal comparison for static controls. Agreement, ties, MAE and agreement on pairs at least two points apart (wide) are fractions. Loss is mean squared builder discrepancy to the variant's own target, with the mixed target used for static controls.
- `summarize.py` converts fractions to percentages and scales loss by 10,000. The paired table subtracts other methods from the final edit. Positive splits count family partitions with positive seed-mean differences.
- `diagnostics.py` measures pair transitions, within- and cross-family orderings, and a shared additive calibration offset after the primary analysis. Introduced win/loss columns denote ties introduced from a previously correct/reversed pair. The offset is unbounded, with no clipping.
- `check.py` independently scores every 50-item editing checkpoint using explicit pair comparisons.

### Handwriting data attribution

UCI Machine Learning Repository, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak (1998), and [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K), E. Alpaydin and F. Alimoglu (1996). See UCI for [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms. Input features are scaled by their nominal maxima and converted to classifier response indicators.

Research workflow assisted by [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep). No ARIS installation is needed to reproduce the measurements.
