# Hard Examples or Wrong Labels?

**A Reference-Dependent Diagnostic Study of Noisy Intent Classification**

This repository accompanies the 12-page, five-seed paper. It contains the numeric inputs, run records and Python code for reproducing all ten tables and the data in Figures 2 and 3. Figure 1 describes the experimental design.

![Experimental design](figures/figure01.png)

## Run the analysis

Use Python 3.12 in an isolated environment. The analysis runs on CPU and has no network dependency after installation. From the repository root, run

```bash
python -m pip install -r requirements.txt
python reproduce.py --bootstrap
```

The script writes 36 CSV files to `rebuilt/` and compares them with the frozen CSV files in [results](results/). It checks 60 corrupted label vectors and 710 test prediction vectors. It stops on missing data or a disagreement. Omit `--bootstrap` to reuse the saved Figure 2 confidence limits. The full command resamples the two groups separately 1,000 times per point.

If you also have the corresponding LaTeX source, the following optional command checks 606 displayed numeric results at their printed precision. It expects the supplied table layout and row order.

```bash
python check_tables.py /path/to/main.tex --results rebuilt
```

## Find a result

| Paper | Output | What to look for |
|---|---|---|
| Table 1 | [Ranking](results/table01_ranking.csv) | M/H, M/C and M/O AUROC, mean and sample SD |
| Table 2 | [Paired contrasts](results/table02_paired.csv) | Within-seed differences at 40% structured noise |
| Table 3 | [Review budgets](results/table03_review.csv) | Queue, precision, recall and flag rates in percent |
| Table 4 | [Reference sensitivity](results/table04_references.csv) | Jaccard before masking and AUROC after masking |
| Table 5 | [Class maps](results/table05_maps.csv) | Range over five permutation means and the two-target variant |
| Table 6 | [Fixed budget](results/table06_fixed.csv) | Matched CE, T, S and TSD comparisons. The CSV also preserves unmatched GCE runs |
| Table 7 | [Weights](results/table07_weights.csv) | Raw weights and realized loss coefficients |
| Table 8 | [Assignment controls](results/table08_controls.csv) | Macro-F1 differences from CE in percentage points |
| Table 9 | [Validation selection](results/table09_selection.csv) | Separate five-epoch runs and validation-selected checkpoints |
| Table 10 | [Difficulty cutoffs](results/table10_cutoffs.csv) | T and S at three cutoffs with and without the progress filter |
| Figure 2 | [Seed estimates](results/figure02_seeds.csv) | Conditional M/H bootstrap intervals |
| Figure 3 | [Learning curves](results/figure03_epochs.csv) | Cumulative and current scores on the ten-epoch schedule |

The [seed files](results/seed/) retain the individual runs. Other outputs cover [error decomposition](results/error_decomposition.csv), [difficulty cutoffs](results/quantile_sensitivity.csv), [Spearman correlations](results/spearman.csv), [map means](results/map_means.csv) and [paired changes from CE](results/fixed_vs_CE.csv). See the [data dictionary](DATA.md) for input keys and scoring details.

## Checks behind the revised analysis

- [Nested masks](results/nested_uniform_masks.csv) distinguish upper tails for each complete mask from the conditional tail for the extra rows. For CLINC150 seed 52 the additional 2,999 draws contain 594 reference members. The conditional tail is 0.1765. The smaller 0.000994 tail belongs to all 5,999 draws.
- [Confidence variability](results/confidence_variability.csv) ranks higher population standard deviation over three epochs first. Its sign is fixed across all conditions.
- [Validation controls](results/validation_controls.csv) separate epoch five of the five-epoch schedule, epoch five of the longer schedule and checkpoint selection on that longer schedule. Individual selected epochs appear in [comparison.csv](results/seed/comparison.csv).
- [Training settings](SETTINGS.md) identify the scope of the frozen inputs and the provenance of each configuration.

## Why the S columns differ in Tables 6 and 9

The two five-epoch comparisons use the same five seeds but separate training jobs. The [fixed-budget worker](training/m145/train.py) restores the shared CE checkpoint for each weighting arm. The [comparison worker](training/m6/worker.py) initializes its own BERT model and branches into CE and S after epoch three. Both sets of test predictions are included. The two implementations also differ in how they normalize weights. These records do not isolate the numerical contribution of any one implementation detail.

[Five-seed means](results/table06_vs_09_S.csv) differ most on Banking77 under 40% symmetric noise. The means are 84.05059 and 84.08590, printed as 84.05 and 84.09. The 0.04-point bound applies to condition means. [Individual seeds](results/seed/S_check.csv) can differ by more. The validation-selected columns are excluded from that comparison.

## Interpretation and scope

The positive class M consists of injected changes. H contains unchanged requests classified as difficult by a specified reference. O contains the remaining unchanged requests and C is the union of H and O. Original labels have not been independently adjudicated. Instance-dependent noise uses the same original BERT difficulty as the primary reference. Treat it as a dependent stress test.

The CPU analysis starts from saved model outputs, reference predictions and frozen neighbor graphs. It reconstructs corruption, scores, test metrics and statistics. The archived worker sources and settings document the GPU runs. This compact package omits utterance text, model checkpoints and the full GPU launch environment. It supports numerical reproduction of the results without refitting the encoders or classifier.

## Data attribution

- Banking77, Casanueva et al. (2020). [PolyAI banking_data](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data), [CC BY 4.0](licenses/POLYAI_LICENSE.txt).
- CLINC150, Larson et al. (2019). [CLINC oos-eval](https://github.com/clinc/oos-eval), [CC BY 3.0](licenses/CLINC_LICENSE.txt).

The prepared arrays use integer label IDs, filtered rows, synthetic changes and derived scores. The benchmark licenses apply to their respective data. The training workers use BERT-base-uncased. No pretrained model weights are redistributed.
